"""Opt-in per-request effort selection from a published effort mixture.

The planner (``assign.effort_mixture`` / ``assign.members``) computes a
per-request effort distribution ``[(effort, weight)]`` whose expected index
clears a tier floor without inventing an unmeasured rung. That distribution
cannot be sent upstream to the installed LiteLLM: ``tier_model_configs``
carries a single ``reasoning_effort`` per ``(tier, model)``, duplicate model
names collapse to the first entry, and model choice inside a tier is uniform
``random.choice``. There is no weight field.

This module is therefore the *consumer* side of the mixture: given the
mixture document produced by the planner, it selects a supported discrete
effort for each request according to the mixture weights and applies it at
the provider boundary. It is deliberately opt-in and is not wired into any
running installation. Activation requires integrating it into the request
path (or a LiteLLM release that honors effort weights); until then the
previous single-effort behavior is preserved unchanged.

Weights are never sent upstream: only a single discrete effort is attached
to a request, exactly as a deployment that natively offers that rung would
receive.
"""

from __future__ import annotations

import random

from .capabilities import EFFORT_ORDER
from .assign import effort_ordinal


class UnsupportedEffort(ValueError):
    """The requested effort is not supported by the target deployment."""


class EffortConsumer:
    """Select and apply a discrete effort per request from a mixture.

    ``mixtures`` maps ``tier -> model -> [(effort, weight), ...]`` exactly as
    ``assign.members`` records it (and ``assign.effort_mixture`` returns it).
    ``supported`` maps ``model -> set(efforts)`` and is the per-deployment
    provider evidence: an effort not in the set is never sent to that model.

    ``rng`` is a ``random.Random`` for deterministic tests; when omitted a
    fresh unseeded generator is used. ``default_effort`` is the effort used
    when no mixture is published for a ``(tier, model)`` -- this preserves
    the previous single-effort behavior.
    """

    def __init__(
        self,
        mixtures: dict | None = None,
        supported: dict | None = None,
        rng: random.Random | None = None,
        default_effort: str | None = None,
    ) -> None:
        self.mixtures: dict = {}
        if mixtures:
            for tier, by_model in mixtures.items():
                if not isinstance(by_model, dict):
                    continue
                self.mixtures[tier] = {
                    model: [(_coerce(entry) if isinstance(entry, (list, tuple)) else entry)
                            for entry in entries]
                    for model, entries in by_model.items()
                    if isinstance(entries, (list, tuple)) and entries
                }
        self.supported: dict = {
            model: {str(e) for e in efforts}
            for model, efforts in (supported or {}).items()
        }
        self.rng = rng if rng is not None else random.Random()
        self.default_effort = default_effort

    def mixture_for(self, tier: str, model: str) -> list[tuple] | None:
        """The published mixture for ``(tier, model)``, or ``None``."""
        return self.mixtures.get(tier, {}).get(model)

    def select_effort(self, tier: str, model: str) -> str | None:
        """Sample one supported discrete effort from the mixture weights.

        Returns ``None`` when there is no published mixture for
        ``(tier, model)``, the mixture is empty, or none of its efforts are
        supported by the deployment. Never returns an unsupported effort.
        The caller selects ``model`` using the existing tier/fallback policy
        first; this sampler does not choose or weight models.
        """
        mixture = self.mixture_for(tier, model)
        if not mixture:
            return None
        supported = self.supported.get(model)
        if supported is None or any(
            effort not in supported for effort, weight in mixture if weight > 0
        ):
            # Reweighting after a deployment loses a rung invalidates the
            # expected quality floor; retain the fixed-effort route instead.
            return None
        candidates = [
            (effort, weight)
            for effort, weight in mixture
            if isinstance(effort, str)
            and isinstance(weight, (int, float))
            and not isinstance(weight, bool)
            and weight > 0
            and effort in supported
        ]
        if not candidates:
            return None
        total = sum(weight for _, weight in candidates)
        if total <= 0:
            return None
        draw = self.rng.random() * total
        accumulator = 0.0
        for effort, weight in candidates:
            accumulator += weight
            if draw < accumulator:
                return effort
        # Floating-point residue: return the last candidate.
        return candidates[-1][0]

    def effort_for(self, tier: str, model: str) -> str | None:
        """The effort to use for ``(tier, model)`` on this request.

        Uses the mixture when published, otherwise ``default_effort``. The
        returned effort is always supported by the deployment (or ``None``
        when nothing is supported / published).
        """
        chosen = self.select_effort(tier, model)
        if chosen is not None:
            return chosen
        if self.default_effort is not None:
            supported = self.supported.get(model)
            if supported is not None and self.default_effort in supported:
                return self.default_effort
        return None

    def apply_effort(
        self, params: dict, tier: str, model: str
    ) -> tuple[dict, str | None]:
        """Return ``(params, effort)`` with effort applied at the boundary.

        ``params`` is copied and ``reasoning_effort`` is set on the copy only
        when a supported effort is selected. The original is never mutated.
        The returned effort is the discrete value actually applied (or
        ``None`` when no effort is applied). This is the provider-boundary
        point: nothing but a single discrete effort ever leaves this module.

        An existing caller-provided effort wins if the provider supports it;
        an unsupported explicit effort is rejected rather than replaced by a
        silently sampled value.
        """
        out = dict(params)
        explicit = out.get("reasoning_effort")
        supported = self.supported.get(model)
        if explicit is not None:
            if supported is None or explicit not in supported:
                raise UnsupportedEffort(
                    f"effort {explicit!r} is unsupported or unmeasured by {model!r}"
                )
            return out, str(explicit)
        effort = self.effort_for(tier, model)
        if effort is not None:
            out["reasoning_effort"] = effort
        return out, effort


def _coerce(entry: tuple) -> tuple:
    effort, weight = entry
    return (str(effort), float(weight))


def supported_efforts(model: str, stated: list[str] | None) -> set[str]:
    """The efforts a deployment actually accepts, intersected with the ladder.

    ``stated`` is the deployment's declared effort levels (catalogue or
    probe). An empty or missing declaration means the deployment accepts no
    effort parameter at all, which is distinct from ``None`` (not measured
    yet).
    """
    if not stated:
        return set()
    return {effort for effort in stated if effort in EFFORT_ORDER}


def effort_position(effort: str) -> float:
    """Position of an effort on the ladder for tie-breaks (``assign`` ordinal)."""
    return effort_ordinal(effort)
