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

6. Wrong model bans come from two misattributions found in the live spend log:
   a missing-provider fallback (`unknown provider for model grok-3`) and pre-call
   `Context Window exceeded` rejections were counted as that deployment's permanent
   failures, so `live_failure_sweep` blocked five healthy `k-exaone*` deployments for
   24 hours. The spend query now excludes those routing/request-shape errors, and
   `blocked_recovery_sweep` lifts a live-failure block when a direct health probe
   proves the deployment answers (clearing the marker fields). A fallback edge whose
   source or target group has no deployment is pruned by `ensure_tier_fallbacks`.
7. Credential discovery applies the registry ceiling to the credential's own owned
   rows, not the whole registry: with 1038 rows the old check rejected every
   credential with `invalid registry or registry exceeds its ceiling` and the new
   API key discovered nothing. `plan_credential_models` now plans new models while
   the global registry exceeds the per-family limit.
8. Live recovery: auto tiers were moved back to verified `k-exaone` /
   `k-exaone_v2.5` after unblocking the five healthy deployments and blocking the
   dead `grok-3-mini` fallback; `kimi-k3.1-pro` was appended to the complex and
   highest-difficulty tiers after a live HTTP 200 probe. The LLM classifier was
   moved from `k-exaone` (repeated 15s timeout) to `qwen4-35b-a3b` with a 3s
   timeout, and the `command-r7b-12-2024` / `deepseek-chat` OpenRouter fallback
   tails returning HTTP 402 (insufficient credits) were removed from router
   settings. The two crash-looping headroom replicas (exit 137, no published
   port) were stopped while headroom-3 stays healthy on 8689.

## Verification

Focused tests cover the lowercase merge, router metadata neutralization/maximization,
and existing maintenance/catalog/apply/tool tests. Live `auto` row readback confirms:
lowercase groups only, neutral router tool metadata, `max_tokens == max_output_tokens`,
and `rpm`/`tpm` maximized over tier members. Full 100% coverage and docstring coverage
remain open items reported separately.
