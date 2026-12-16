# ADR 0015 — Router metadata, lowercase groups, task-scale relaxation, and live discovery

- Status: accepted
- Date: 2026-12-16
- Extends: ADR 0003, ADR 0007, ADR 0008, ADR 0011, ADR 0012

## Decision

1. Model group names are lowercase at discovery and on every live registry:
   `catalog.plan` lowercases `public_slug`, matches existing groups case-insensitively,
   and `maintenance.case_normalize_pass` renames mixed-case rows and merges an existing
   lowercase group. The pass runs in applied refresh as well as maintenance; `--watch`
   treats a mixed-case row as drift and re-plans. Router names and aliases are skipped.
2. A router carries no other model's directory claims or parameter sources:
   `tool_claims.record`, `tool_sources.plan`, and `parameter_sources.enrich` skip
   `limits.is_router` rows. `maintenance.router_metadata_pass` overwrites stored foreign
   fields with neutral router values (LiteLLM merge-patch cannot delete keys), maximizes
   `rpm`/`tpm` over the router's tier members, and keeps `max_tokens` equal to
   `max_output_tokens`. `apply` also includes `max_tokens` in context caps and drift.
3. `task_relaxed` checks key membership (`router_name not in task_ladders`) so an empty
   task ladder for a router relaxes to the measured aggregate ladder instead of leaving
   every text tier empty.
4. The Bytez list request retries the trailing-slash path after the upstream HTTP 500
   `Expected parameter(s): modelId`; the endpoint currently returns an empty catalogue,
   reported as `empty_catalog` rather than a fake zero-model success.
5. `dedupe` never deletes a router row: routers are updated configuration, not duplicate
   deployments to delete and re-register.

## Verification

Focused tests cover the lowercase merge, router metadata neutralization/maximization,
and existing maintenance/catalog/apply/tool tests. Live `auto` row readback confirms:
lowercase groups only, neutral router tool metadata, `max_tokens == max_output_tokens`,
and `rpm`/`tpm` maximized over tier members. Full 100% coverage and docstring coverage
remain open items reported separately.
