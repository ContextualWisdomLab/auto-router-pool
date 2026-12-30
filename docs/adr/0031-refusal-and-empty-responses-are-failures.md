# 0031. Refusal and empty responses are failures

Date: 2026-12-29

## Context

A refusal can return as HTTP 200: Anthropic `stop_reason: refusal` is
mapped to chat `finish_reason: content_filter`, refusal text can ride in
message or delta `refusal`, and a Responses answer can carry a `refusal`
content part. An empty final answer is also HTTP 200. Neither reaches
LiteLLM's error fallback walk, so the client receives the refusal or the
blank answer as a success.

Measured on s1 SpendLogs for the seven days ending 2026-12-29 evening
KST: 224,612 chat successes, of which 11 logged successes carried
`stop_reason: refusal` / `finish_reason: content_filter`, all on `auto`.
Among 161,426 logged chat responses, 17,040 had no final content, tool
call or refusal text; 7,496 of those also had no reasoning content.
Message logging is off, so these are lower bounds: 63,140 chat successes
in the window have no logged body, including all 26,968 in the last
24 hours. The guard's own error messages are therefore the ongoing
counter: `auto-router-pool response guard: refusal` and
`auto-router-pool response guard: empty` in failure rows.

## Decision

A deployment-level `CustomGuardrail` runs after every successful
deployment call. It raises `ContentPolicyViolationError` — LiteLLM's
blocked-response routing signal — for a refusal in any of the shapes
above and for an empty final answer (no content, tool call, reasoning,
or other visible output; a Responses answer with only reasoning counts
as empty). The router then takes `content_policy_fallbacks` when
configured and the ordinary fallback list otherwise, without retrying
the same deployment.

For chat streaming, chunks are held only until the first visible
output. A refusal or an empty terminal chunk before that point raises
`MidStreamFallbackError` with `is_pre_first_chunk`, so the router can
still fall back. Once output has been yielded the stream is committed
and passes through unchanged; restarting it would duplicate output.

The guard source is copied verbatim into the mounted
`advisor_boundary.py` between markers on every apply tick and
registered as `advisor_boundary.response_guard`, preserving existing
callbacks. A changed file requires recreating the LiteLLM replicas;
the tick reports `restart_required` instead of claiming live effect.

## Consequences

Refusals and empty answers now cost a fallback attempt instead of
reaching the client as success. Reasoning-only chat answers still pass,
because reasoning content is visible output on this gateway; a
reasoning-only Responses answer does not, because it carries no final
message. Failure rows with the guard prefix count refusals and empty
answers separately from the ordinary error rate.
