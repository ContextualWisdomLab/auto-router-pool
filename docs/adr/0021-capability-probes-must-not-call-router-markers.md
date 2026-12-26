# ADR 0021 — Capability probes must not call router markers

- Status: accepted
- Date: 2026-12-24

## Context

LiteLLM spend logs held 15 rows of `400 strategy router marker, not a callable
model` for `model=auto`, `auto-classify` and `auto-advisor` on
`/v1/embeddings`, at the hourly catalog-sync cadence.

The path:

1. The catalogue-sync row list in `cli.py` (`catalog_rows`) removes group aliases
   only, so complexity-router rows reach `catalog.sync`.
2. A router row carries `mode=chat` and none of the capability keys, so
   `capabilities.missing` reports it as unanswered on every tick. No probe can
   ever write an answer for it, so it stays pending.
3. `probe_missing_capabilities` admitted the row, and `probe_new_deployments`
   passed its public name to `_measure_capabilities`.
4. `client.supported_endpoints` POSTs `/v1/embeddings` with that name. A router
   is a strategy marker with no deployment behind it, so the gateway answers 400.

The probe judges a deployment. A router has none of its own (see "A group alias
is a redirect, not a model" and "A router name is an operator label" in
`AGENTS.md`).

## Decision

Both catalog capability entry points skip a row for which `limits.is_router(row)`
is true: `probe_missing_capabilities` (so the row never enters the pending
window and never uses one of its `limit` slots) and `probe_new_deployments` (so
a caller that names a router directly is also safe).

`limits.is_router` is the structural test the rest of the pool already uses: a
known router label, a `complexity_router_config`, or an `auto_router/` upstream
model. An operator-named router is therefore skipped by its configuration, not
by the string `auto`.

## Consequences

- Positive: the hourly sync stops sending `/v1/embeddings` requests that can
  only fail, and the 400s leave the spend log.
- Positive: router rows no longer occupy probe-window slots, so real pending
  deployments are reached sooner.
- Negative: a router row no longer gets `supported_endpoints` or `tool_calling`
  records written by this probe. The probe could never have measured them
  (the gateway rejects the marker name), so the loss is only the repeated
  failed attempt.

## Alternatives considered

- **Filter in the `cli.py` row list**: rejected because `probe_new_deployments`
  and `probe_missing_capabilities` are public entry points with other callers,
  and the guard belongs where the network call is made.
- **Suppress the 400 in `client.supported_endpoints`**: rejected because it
  would still send the request and hide the cause.
- **Match the router by the names `auto*`**: rejected because a router label is
  an operator choice; `limits.is_router` already decides this structurally.

## Verification

`tests.test_catalog.RouterMarkerProbeTest` uses an in-memory gateway and rows
only. For a label-named router, an `auto_router/complexity_router` marker and a
`complexity_router_config` row, neither entry point POSTs the router name or
patches it, while a real chat deployment with missing capabilities is still
probed. The tests fail on `origin/main` (6 of 6 subtests) and pass with the fix.

### Malformed registry rows

A row whose `litellm_params` was truthy but not a dict made `limits.is_router`
raise `AttributeError`, which aborted both probes for every later row.
`limits.is_router` now reads such a field as empty, so a known router label
remains a router and all of its callers are covered. Both probes also skip a row
whose `litellm_params` or `model_info` is not a dict, because the probe reads
both fields. `RouterMarkerProbeTest.test_a_malformed_row_does_not_stop_probing_the_rows_after_it`
puts malformed rows and a router row ahead of a real deployment. Only the real
deployment is probed. Before the fix the test raised the `AttributeError`.
