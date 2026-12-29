"""Fail refusal and empty 200 responses so LiteLLM can fall back.

This module is copied verbatim into the gateway's ``advisor_boundary.py``
by ``auto_router_pool.response_guard``.  It therefore cannot import the
package.  LiteLLM maps an Anthropic ``stop_reason: refusal`` to
``finish_reason: content_filter`` on the chat surface, but a refusal can
also arrive as message/delta ``refusal`` text, a Responses ``refusal``
content part, or an Anthropic-native refusal.  An empty final answer is
the same operational failure: HTTP 200, no answer, and no error for the
router's ordinary fallback walk to act on.

The deployment hook raises ``ContentPolicyViolationError`` for both
verdicts.  That is LiteLLM's blocked-response routing signal: it enters
``content_policy_fallbacks`` when configured and the ordinary fallback
list otherwise, without first retrying the same deployment.  The error
message keeps refusal and empty counts separable in SpendLogs.

For chat streaming, ``CustomStreamWrapper`` is wrapped only until the
first client-visible output.  Pre-output chunks are held; a refusal or
an empty terminal chunk raises ``MidStreamFallbackError`` before any of
them are yielded, so the router can still take a fallback.  Once content,
a tool call, reasoning, or another visible part has been yielded, the
stream is committed and passes through unchanged.
"""

from __future__ import annotations

import logging as _rg_logging

_RG_LOG = _rg_logging.getLogger("auto_router_pool.response_guard")
_RG_REFUSAL_FINISH = {"content_filter", "refusal", "guardrail_intervened"}
_RG_OUTPUT_KEYS = (
    "tool_calls",
    "function_call",
    "reasoning_content",
    "thinking_blocks",
    "reasoning_items",
    "audio",
    "images",
    "annotations",
)


def _rg_field(obj, name):
    if isinstance(obj, dict):
        return obj.get(name)
    value = getattr(obj, name, None)
    if value is not None:
        return value
    extra = getattr(obj, "model_extra", None)
    return extra.get(name) if isinstance(extra, dict) else None


def _rg_text(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _rg_content_has_output(content) -> bool:
    if _rg_text(content):
        return True
    if isinstance(content, (list, tuple)):
        return any(_rg_block_has_output(block) for block in content)
    return False


def _rg_block_has_output(block) -> bool:
    if _rg_text(block):
        return True
    block_type = _rg_field(block, "type")
    if block_type in ("refusal",):
        return False
    for key in ("text", "content", "input", "arguments", "thinking", "summary"):
        value = _rg_field(block, key)
        if _rg_text(value) or _rg_content_has_output(value):
            return True
    # Tool use, images, audio, citations and other typed blocks are an
    # answer even when they carry no text field this guard recognises.
    return bool(block_type) and block_type not in ("text", "output_text", "thinking")


def _rg_message_has_output(message) -> bool:
    if message is None:
        return False
    if _rg_content_has_output(_rg_field(message, "content")):
        return True
    return any(_rg_field(message, key) for key in _RG_OUTPUT_KEYS)


def _rg_provider_stop_reason(message):
    fields = _rg_field(message, "provider_specific_fields")
    return _rg_field(fields, "stop_reason") if fields is not None else None


def _rg_chat_verdict(response):
    choices = _rg_field(response, "choices")
    if not choices:
        return "empty"
    choice = choices[0]
    message = _rg_field(choice, "message")
    if message is None:
        message = _rg_field(choice, "delta")
    finish = _rg_field(choice, "finish_reason")
    if (
        finish in _RG_REFUSAL_FINISH
        or _rg_text(_rg_field(message, "refusal"))
        or _rg_provider_stop_reason(message) == "refusal"
    ):
        return "refusal"
    if not _rg_message_has_output(message):
        return "empty"
    return None


def _rg_anthropic_verdict(response):
    if _rg_field(response, "stop_reason") == "refusal":
        return "refusal"
    content = _rg_field(response, "content")
    if isinstance(content, (list, tuple)) and any(
        _rg_field(block, "type") == "refusal" for block in content
    ):
        return "refusal"
    if not _rg_content_has_output(content):
        return "empty"
    return None


def _rg_responses_verdict(response):
    output = _rg_field(response, "output")
    if not isinstance(output, (list, tuple)) or not output:
        return "empty"
    has_output = False
    for item in output:
        item_type = _rg_field(item, "type")
        if item_type == "refusal":
            return "refusal"
        content = _rg_field(item, "content")
        if isinstance(content, (list, tuple)):
            for part in content:
                if _rg_field(part, "type") == "refusal":
                    return "refusal"
                if _rg_block_has_output(part):
                    has_output = True
        if item_type not in (None, "message", "reasoning"):
            # function_call, web_search_call, file_search_call, etc.
            has_output = True
        elif _rg_content_has_output(content):
            has_output = True
    return None if has_output else "empty"


def response_guard_verdict(response, call_type=None):
    """Return ``refusal``, ``empty`` or ``None`` for a completed response."""
    name = getattr(call_type, "value", call_type)
    if name in ("anthropic_messages", "aanthropic_messages"):
        # LiteLLM may already have translated the response to chat shape.
        if _rg_field(response, "choices"):
            return _rg_chat_verdict(response)
        return _rg_anthropic_verdict(response)
    if name in ("responses", "aresponses"):
        if _rg_field(response, "choices"):
            return _rg_chat_verdict(response)
        return _rg_responses_verdict(response)
    if name in ("completion", "acompletion", "chat_completion", None):
        if _rg_field(response, "choices") is not None:
            return _rg_chat_verdict(response)
        if _rg_field(response, "stop_reason") is not None:
            return _rg_anthropic_verdict(response)
        if _rg_field(response, "output") is not None:
            return _rg_responses_verdict(response)
    return None


def _rg_chunk_verdict(chunk):
    """``(verdict, committed)`` for one chat streaming chunk."""
    choices = _rg_field(chunk, "choices")
    if not choices:
        return None, False
    choice = choices[0]
    delta = _rg_field(choice, "delta")
    finish = _rg_field(choice, "finish_reason")
    if (
        finish in _RG_REFUSAL_FINISH
        or _rg_text(_rg_field(delta, "refusal"))
        or _rg_provider_stop_reason(delta) == "refusal"
    ):
        return "refusal", False
    if _rg_message_has_output(delta):
        return None, True
    if finish is not None:
        return "empty", False
    return None, False


try:
    import litellm as _rg_litellm
    from litellm.exceptions import MidStreamFallbackError as _RgMidStreamFallbackError
    from litellm.integrations.custom_guardrail import CustomGuardrail as _RgCustomGuardrail
except Exception:  # pragma: no cover - exercised only outside the gateway
    _rg_litellm = None
    _RgCustomGuardrail = object
    _RgMidStreamFallbackError = RuntimeError


def _rg_blocked_error(verdict, model):
    message = (
        "auto-router-pool response guard: refusal response blocked for fallback"
        if verdict == "refusal"
        else "auto-router-pool response guard: empty response blocked for fallback"
    )
    _RG_LOG.warning("%s model=%s", message, model)
    return _rg_litellm.ContentPolicyViolationError(
        message=message,
        model=str(model or ""),
        llm_provider="",
    )


class ResponseGuard(_RgCustomGuardrail):
    """Deployment-level guard; exceptions must reach the router.

    A plain ``CustomLogger`` deployment hook has its exceptions swallowed
    by LiteLLM.  ``CustomGuardrail`` is the documented exception to that
    rule, so this guard subclasses it and always runs.
    """

    def runs_post_call_deployment_hook(self, request_data):
        return True

    async def async_post_call_success_deployment_hook(
        self, request_data, response, call_type
    ):
        verdict = response_guard_verdict(response, call_type)
        if verdict is not None:
            model = (
                request_data.get("model")
                if isinstance(request_data, dict)
                else None
            ) or _rg_field(response, "model")
            raise _rg_blocked_error(verdict, model)
        return response


def _rg_install_stream_guard():
    if _rg_litellm is None:
        return False
    try:
        from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
    except Exception:
        return False
    if getattr(CustomStreamWrapper, "_response_guard_installed", False):
        return True

    original_anext = CustomStreamWrapper.__anext__
    original_next = CustomStreamWrapper.__next__

    def state(wrapper):
        current = getattr(wrapper, "_response_guard_state", None)
        if current is None:
            current = {"held": [], "committed": False, "done": False}
            wrapper._response_guard_state = current
        return current

    def blocked(wrapper, verdict):
        model = getattr(wrapper, "model", "") or ""
        original = _rg_blocked_error(verdict, model)
        return _RgMidStreamFallbackError(
            message=original.message,
            model=str(model),
            llm_provider=getattr(wrapper, "custom_llm_provider", "") or "",
            original_exception=original,
            generated_content="",
            is_pre_first_chunk=True,
        )

    async def guarded_anext(wrapper):
        current = state(wrapper)
        if current["held"]:
            return current["held"].pop(0)
        if current["committed"] or current["done"]:
            return await original_anext(wrapper)
        while True:
            try:
                chunk = await original_anext(wrapper)
            except StopAsyncIteration:
                current["done"] = True
                raise blocked(wrapper, "empty") from None
            verdict, committed = _rg_chunk_verdict(chunk)
            if verdict is not None:
                current["done"] = True
                raise blocked(wrapper, verdict)
            if committed:
                current["committed"] = True
                current["held"].append(chunk)
                return current["held"].pop(0)
            current["held"].append(chunk)
            if len(current["held"]) >= 64:
                # A long preamble with no recognised output must not be
                # buffered without bound; commit rather than stall it.
                current["committed"] = True
                return current["held"].pop(0)

    def guarded_next(wrapper):
        current = state(wrapper)
        if current["held"]:
            return current["held"].pop(0)
        if current["committed"] or current["done"]:
            return original_next(wrapper)
        while True:
            try:
                chunk = original_next(wrapper)
            except StopIteration:
                current["done"] = True
                raise blocked(wrapper, "empty") from None
            verdict, committed = _rg_chunk_verdict(chunk)
            if verdict is not None:
                current["done"] = True
                raise blocked(wrapper, verdict)
            if committed:
                current["committed"] = True
                current["held"].append(chunk)
                return current["held"].pop(0)
            current["held"].append(chunk)
            if len(current["held"]) >= 64:
                current["committed"] = True
                return current["held"].pop(0)

    CustomStreamWrapper.__anext__ = guarded_anext
    CustomStreamWrapper.__next__ = guarded_next
    CustomStreamWrapper._response_guard_installed = True
    return True


_rg_install_stream_guard()
response_guard = ResponseGuard(guardrail_name="auto_router_pool_response_guard") if _rg_litellm is not None else None
