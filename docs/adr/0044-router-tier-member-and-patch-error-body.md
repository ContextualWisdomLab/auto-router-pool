# ADR 0044 — A router is not a tier member, and a patch failure keeps the gateway's reason

- Status: accepted
- Date: 2026-12-31

## Context

The scraping classifier prompt (ADR 0043, #287) merged but did not publish:
two refresh ticks ended `apply_incomplete` with
`forward patch failed: patch failed for auto: error_400; rolled back`, and
`/model/info` kept the old prompt. The planned config passed
`/auto_router/validate_complexity_router_config` (`{"valid": true}`), so the
rejection came from the model-update dependency check, not config shape.

The backup receipt named the cause: the planned vision tier's members were
`['auto', 'auto-advisor']`. Routers declare vision once `supports_vision` is
published, so the vision fallback fill picked routers themselves. LiteLLM's
dependency authorization rejects a strategy-router target with HTTP 400
("Auto-router target ... must be a configured model"), and one such member
rolls back every router in the batch. #291 excluded the known router labels
from the fill; an operator-named router would still slip through, and the
apply error discarded `error_body`, so the tick report named no cause.

## Decision

- `contracts.deployment` records `router` from the route identity
  (`litellm_params.model` under `auto_router/`), and `_vision_fill` skips
  groups whose evidence carries it, whatever the group is named.
- `apply.plan` refuses a router whose tier map names a router member
  (`router_tier_member`, members named) so the other routers still publish
  instead of the whole batch rolling back at the gateway.
- A forward patch failure keeps the gateway's rejection detail from
  `error_body` in the reported reason, truncated to 500 characters.

## Consequences

A fill or solver regression that names a router as a member is refused at
plan time with the member named, and any future gateway rejection reports
its own reason instead of a bare status code.
