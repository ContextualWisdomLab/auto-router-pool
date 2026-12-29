"""Opt-in native strategy adapter; imports LiteLLM only when explicitly built.

Install the returned strategy through the runtime owner's strategy registration
API. This module never patches installed classes or global callbacks. The owner
must invoke ``dispatch_params`` again for each fallback target before dispatch;
without that leaf hook, enable no cross-group fallbacks on the adapted router.
"""
from .effort_consumer import UnsupportedEffort


def dispatch_params(consumer, tier, model, params, *, override=False, hard_allowed):
    """Revalidate an entire certificate, never renormalize after a rung is lost.

    ``hard_allowed`` is the caller's measured per-request hard-floor proof, not
    the expected mixture floor: an expectation cannot prove a per-request bound.
    """
    result = dict(params)
    weights = consumer.mixtures.get(tier, {}).get(model)
    supported = consumer.supported.get(model, set())
    if not weights or any(e not in supported or e not in hard_allowed for e, w in weights if w > 0):
        raise UnsupportedEffort(f"uncertified effort dispatch: {tier}/{model}")
    if override:
        effort = result.get("reasoning_effort")
        if effort not in supported or effort not in hard_allowed:
            raise UnsupportedEffort(f"caller effort violates hard floor: {tier}/{model}")
    else:
        effort = consumer.select_effort(tier, model)
        if effort is None:
            raise UnsupportedEffort(f"missing supported mixture: {tier}/{model}")
        result["reasoning_effort"] = effort
    return result


def native_strategy(consumer, hard_allowed):
    """Return a native subclass; delegate classification and model choice unchanged.

    ``hard_allowed(tier, model)`` must consult fresh capability/floor evidence.
    This is a tested owner integration artifact, not automatic registration.
    """
    from litellm.router_strategy.complexity_router.complexity_router import ComplexityRouter

    class MixtureStrategy(ComplexityRouter):
        async def async_pre_routing_hook(self, model, request_kwargs, **kwargs):
            response = await super().async_pre_routing_hook(
                model=model, request_kwargs=request_kwargs, **kwargs
            )
            if response is None:
                raise UnsupportedEffort("native decision is missing")
            tier = (response.routing_decision or {}).get("tier")
            if tier is None:
                raise UnsupportedEffort("native decision has no certified tier")
            params = dict(response.litellm_params or {})
            if "reasoning_effort" in request_kwargs:
                params["reasoning_effort"] = request_kwargs["reasoning_effort"]
            return response.model_copy(update={"litellm_params": dispatch_params(
                consumer, tier, response.model, params,
                override="reasoning_effort" in request_kwargs,
                hard_allowed=hard_allowed(tier, response.model),
            )})

    return MixtureStrategy
