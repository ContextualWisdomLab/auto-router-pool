# ADR 0038: Credential discovery isolates one bad route, never the catalogue

## Context

Adding an API key as a LiteLLM credential is supposed to register every
addable model on that credential automatically
(`extra_catalogs.sync_unused_credentials`, hourly `--sync-catalogs` and the
five-minute watch tick). On 2026-12-30 five credentials
(Gemini-SeonghoDev, GoogleAIStudio-9000mhz, OpenAI-API-me-seonghobae-me,
OpenAI-API-seongho-iopsy, OpenRouter) registered nothing at all: each run
ended with `ambiguous auto-synced route for <credential>/<model>`.

The duplicates were not deployments. A `model_group_alias` repeats its
target's deployment under the alias name, so `/model/info` lists one
deployment id under several names (live: 1,176 rows, 1,018 unique ids).
`plan_credential_models` counted alias rows as separate owned routes for
the same upstream id and raised, and the raise discarded the credential's
whole plan, including models nobody had registered yet. The watch tick's
catalogue sync already filtered alias names out; the credential sync did
not.

## Decision

- `plan_credential_models` collapses rows sharing one deployment id to a
  single representative, preferring the name discovery itself derived.
  Alias rows are one route, never ambiguity, and never inflate the owned
  count against the registry ceiling.
- Distinct owned deployments claiming one upstream id are handled per
  model. Exact duplicates (same public name, route, base, credential and
  order, every row auto-owned) converge by deleting the extras. Anything
  else is unproven identity: every row is kept, only that model is
  skipped, and the skip is reported with its deployment ids.
- A malformed sibling order or a static credential in a planned route
  likewise skips only that model, with the reason recorded in
  `skipped_models`.
- Discovery errors stay on their credential's record with an
  `error_kind`: provider 5xx, 408/429 and connection failures are
  `retryable`; other 4xx and a missing api_base are `permanent`. One
  credential's error never blocks another credential.
- Manual routes are never deleted or overwritten by this path. The
  registry ceiling remains a hard constraint, not a truncation reason.

## Consequences

A credential with an aliased deployment registers its remaining catalogue
again, and replanning is idempotent: the owned model plans once as
update/unchanged and no second create appears. Partial failure is visible
per credential and per model instead of silently discarding a plan.
