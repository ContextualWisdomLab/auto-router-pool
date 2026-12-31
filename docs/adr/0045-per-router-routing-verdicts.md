# ADR 0045: Routing verdicts are per router, partial failure is named

## Context

On 2026-12-31 Seongho pointed at the #276 completion report: the tick
result was `routing_failed` because the `auto-advisor` routing check
returned `unavailable_429`, even though the `auto` apply and its live
image measurement had succeeded (issue #296).

The probes already ran per router, one thread each
(`ROUTING_WORKERS = 4` in `apply.routing_check`), and each router kept
its own entry in `routing.routers`. The aggregation erased that:
`routing.ok` was the all-pass verdict and the tick result was the
single string `routing_failed`, so one router's 429 read as the whole
tick failing and the proven routers disappeared from the verdict.

## Decision

- `apply.routing_check` returns `status` (`ok`, `partial`, `failed`),
  `ok_routers`, and `failed_routers` (router plus reason) beside the
  per-router entries. `ok` stays the all-pass verdict: a partial
  failure is never reported as success.
- `cli.routing_result` maps that to the tick result:
  `routing_partial_failed` when some routers passed and some failed,
  `routing_failed` when none passed, no failure result when all
  passed. The tick output also carries `routing_ok_routers` and
  `routing_failed_routers` at the top level so the log line names
  which router failed and why without opening the nested routing dict.
- Partial failure still fails the tick: exit code 1 and the pending
  marker stay, so the next tick re-checks every router independently.
  Fail-closed is unchanged; an unobserved router is a failed router.
- No extra probes and no retry loop were added. The check already runs
  one probe per router in parallel, so wall time is the slowest
  router's probe, not the sum; the aggregation change adds no calls.

## Consequences

A tick where `auto` is proven and `auto-advisor` is rate-limited now
reports `routing_partial_failed` with
`routing_failed_routers=[{"router": "auto-advisor", "reason":
"unavailable_429"}]` and `routing_ok_routers=["auto", ...]`, instead
of a bare `routing_failed`. Consumers matching the exact result
string must learn the new value; the exit code and pending-marker
behavior are unchanged.
