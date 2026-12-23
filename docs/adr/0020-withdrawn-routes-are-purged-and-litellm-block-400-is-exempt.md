# ADR 0020. Withdrawn routes are purged from the pool; LiteLLM's block 400 is exempt (2026-12-21)

- Status: accepted
- Date: 2026-12-21
- Extends: ADR 0004 (a 404 withdraws the deployment), ADR 0008 (suffixes are
  stripped), ADR 0007 points 2-4

## Context

The operator restated three standing items:

1. A routing suffix is not an identity. No model or provider is told apart by
   its suffix.
2. A model that answers 400 or 404 is removed from the pool. A 400 that
   LiteLLM itself produces as a model-block condition is not a deletion
   target.
3. A model that was already removed but is still registered in the auto router
   pool is detected and removed.

An audit of the current code (base `d7ae400`) found:

- Item 1 already holds. `tiers.build()` publishes only canonical names,
  `maintenance.routing_suffix_pass` renames suffixed groups through
  `PATCH /model/{id}/update` (wired in `--maintenance`), the `extra_catalogs`
  planners strip a reused previous name, and `apply.suffix_drift` keeps
  `--watch` from skipping a router that still names a suffix. Each path has a
  test (`test_build_strips_routing_suffix_from_existing_tier_entries`,
  `RoutingSuffixPassTest`, `SuffixDriftTest`,
  `test_a_routing_suffix_is_not_part_of_the_public_name`).
- Item 2 held only for 404. A pinned tool probe that got a 400 whose body
  rejects the model id (`unknown provider for model`, `model_not_found`,
  `does not exist`, ...) was stored as a verified `unsupported (http_400)` tool
  verdict, so the dead route stayed registered and was only excluded from tool
  tiers. LiteLLM's own `400 ... There are no healthy deployments for this
  model` was stored the same way, which wrongly records a router state as a
  capability denial.
- Item 3 did not hold. The removal ledger only kept discovery from
  re-registering a group, and `cli.active_excluded_models` excluded a ledgered
  group only when it was absent from `/model/info`. A row still registered
  (a delete that failed, or a route another catalogue sync re-registered; only
  Experiential discovery reads the ledger) stayed routable.

## Decision

1. **A model-gone 400/422 is a withdrawal.** `client.probe_tool_roundtrip` reads
   a 400/422 body: if it names a missing model (`MODEL_GONE_MARKERS` or the
   model-subject `does not exist` pattern) the answer is `unknown` with
   `reason: http_400` or `http_422` (preserving the HTTP status) and
   `cause: model_not_found`, never a tool denial. `tool_verify._missing` treats
   both exactly like `http_404`: confirm with a second pinned probe, delete,
   read back with bounded retries, and write the ledger (`tool_probe_404`).
2. **LiteLLM's block 400 is exempt.** A body containing `no healthy
   deployments for this model` (`client.LITELLM_BLOCK_CONDITION`) is
   `unknown / litellm_block_condition`. It is neither a tool verdict nor a
   withdrawal, so it never deletes and never reaches the ledger.
3. **The ledger records per-route withdrawal timestamps.**
   `catalog.record_removed` takes `routes` (`catalog.route_identity` per group:
   the upstream model plus endpoint, credential name and provider; the endpoint
   drops userinfo, query and fragment and hashes its path, so no URL secret is
   stored) and stores each route's timestamp in `route_at` (while keeping `routes` for
   backward compatibility and pruning routes whose own 24-hour TTL expired).
   Both tool-probe and discovery deletions pass the route they deleted. A
   catalogue update that answers 404 never reaches the ledger: the gateway lost
   the row, which is no evidence against the upstream route, so the next tick
   re-creates it and the post-create probe judges the upstream.
4. **A tick purges withdrawn routes still inside their route TTL.**
   `catalog.purge_removed` runs on every refresh before discovery and planning.
   It deletes a row only when its route is still inside its own 24-hour
   `route_at` window (falling back to the group's `at` for legacy entries that
   have `routes` without `route_at`). A sibling on another route, or a route
   whose own 24-hour window expired even after a sibling was withdrawn later,
   stays. A legacy entry with no routes is reported as `unverified` and never
   deleted on a name alone. Routers are never touched. A preview reports
   `would_remove`; a failed delete is reported, not raised, and a delete that a
   bounded `/model/info` readback cannot confirm is `failed`, not `removed`. The ledger entry is
   kept so discovery still cannot re-add the route. The result is
   `purge_removed` in the plan output.

## Consequences

- A route that answers a structural 400 leaves the pool after two pinned
  probes, the same as a 404; a 429, 5xx, timeout, behavioural miss, budget
  error or LiteLLM block condition never deletes anything.
- A withdrawn route that some other sync re-registers is deleted again on the
  next tick while its ledger entry is active.
- A structural 400 on a deployment that already holds a verified tool record
  is not re-probed by the tool pass; `quarantine.verify_deployments` still
  blocks it (not deletes) on its health answer. Converting that block into a
  deletion is not part of this change.

## Reversal

Drop the `MODEL_GONE_MARKERS` branch and the `http_400`/`http_422` clause of
`tool_verify._missing`, and remove the `purge_removed` call in `cli.run`.
Ledger entries with `routes` and `route_at` stay readable by the old code,
which ignores the extra keys.
