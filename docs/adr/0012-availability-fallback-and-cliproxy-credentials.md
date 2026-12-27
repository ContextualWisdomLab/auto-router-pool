# ADR 0012 — Availability, fallback reconciliation, and CLIProxy credentials

- Status: accepted
- Date: 2026-12-15
- Extends: ADR 0001 (pool objectives and router availability), ADR 0003 (tool evidence and identity), ADR 0011 (measured tier membership and isolated exploration)

## Context

Three observed behaviors came from separate boundaries in the refresh path:

1. Blocked or cooling groups could still be selected by the tier compiler because availability was computed by the CLI but not passed to placement and growth. A later publication check could not repair a tier that had already been compiled with that model.
2. Fallback edges were reconciled before applying the tier map, so the pass saw stale membership. A watch tick could also return early when the model fingerprint matched, even if the fallback graph drifted. In addition, a failed fallback write could still return success and save the new tier ownership, making retry/pruning ambiguous.
3. CLIProxyAPI had a dedicated route sync and a generic unused-credential sync, but the generic pass could also claim the shared CLIProxy credential. The route registration must explicitly bind the LiteLLM-saved credential; a missing or ambiguous credential must never result in a manual/static-key registration.

The first implementation pass had only local test evidence. Subsequent read-only checks on 2026-12-15 found exactly one saved CLIProxy credential and four `gpt-6.2-sol` deployments on other credentials, with none on that proxy credential. The saved credential's authenticated upstream catalogue advertised 128 IDs, including the missing target. The legacy dedicated sync processed only one explicitly configured model while the generic sync excluded the entire credential, leaving the rest of the catalogue unmanaged.

## Decision

- Availability is an explicit zero-availability constraint throughout tier placement and growth. Blocked or cooling groups cannot become measured production members, defaults, or fallback targets; their exclusion reason remains in the plan receipt.
- The fallback graph is derived from the same acyclic, family-aware `live.tier_handoffs` compiler used by resort planning. On apply, reconcile it against the planned tiers after router configuration is applied and read back. Watch/no-change paths must also reconcile drift that the model fingerprint cannot see. Preserve unrelated operator edges, prune obsolete managed edges, and return a nonzero status while retaining the pending marker and previous ownership state when reconciliation fails.
- CLIProxyAPI has one dedicated sync owner. The shared CLIProxy credential is excluded from generic credential discovery. The dedicated sync requires exactly one saved LiteLLM credential, uses its credential name in `litellm_params.litellm_credential_name`, and requires an explicit trusted local transport and provider configuration. Missing or ambiguous credentials produce a skipped result and no `/model/new` request. Static API keys or headers are not copied into the model registration.

## Consequences

- A blocked candidate cannot re-enter during tier growth after initial admission has excluded it.
- Fallback state is repaired even when the catalogue and router models did not change. Failed writes remain visible and retryable rather than being reported as a successful refresh.
- CLIProxy route creation has one source of credential identity, and generic catalog sync cannot create a parallel manual route for the same saved credential.
- The full catalogue remains preview-only in this implementation stage. One explicitly targeted deployment was created and verified on 2026-12-16; gateway code, other catalogues and the new router plan were not applied.

## Alternatives considered

- Filter blocked groups before tier planning: rejected because it hides the availability constraint and its reason from the membership program.
- Reconcile fallback edges only after a model change: rejected because fallback drift is independent of the model fingerprint and stale edges change actual routing.
- Keep the bespoke planned-tier handoff implementation: rejected because it could drift from the canonical family and cycle rules in `live.tier_handoffs`.
- Let the generic credential sync manage the CLIProxy credential: rejected because that creates a second writer with different ownership and route semantics, including the observed manual-registration failure mode.
- Fall back to an inline API key when a named credential is missing: rejected because it bypasses LiteLLM's credential identity and risks writing a secret into a model row.

## Verification

An earlier local baseline passed 1,174 tests and 27 subtests before the broader evidence integration. Branch-inclusive source coverage was 81.17% and AST module/class/function docstring coverage was 97.52%; neither met the requested 100%. These are baseline measurements, not verification of subsequent edits.

Initial read-only inspection used the configured admin credential without exporting it. The authenticated direct upstream smoke returned HTTP 200, matched the requested output and used 13 input and 7 output tokens. That was upstream-only proof.

After a full 1,243-test/63-subtest pass, Ruff and whitespace checks, a targeted preview and a secret-free before-state backup, the authorized one-model operation created the missing CLIProxy deployment on 2026-12-16. Unique `gpt-6.2-sol` deployment count increased from four to five, and the shared CLIProxy credential count from zero to one. The immediate create readback reported `deployment_readback_mismatch`, so the operation correctly returned failure rather than claiming verified success. A later exact-ID readback matched the saved route, provider, base, credential reference and ownership metadata. The ID-specific health check and no-cache direct request succeeded with the matching serving-ID header. Repeated preview planned zero creates with no errors. A bounded additional readback was added locally so a temporarily stale registry view never triggers a duplicate create.

A separate probe of the unchanged live `auto` router passed tier integrity with zero issues and dispatched to `gpt-6.2-sol` within its code/data/tool tier. This proves one current dispatch, not that the new CLIProxy deployment served that router request or that every task/cost objective is satisfied. The full catalogue preview advertised 137 models, planned a bounded 32 creates and left 105 pending, with no errors; it was not applied. No blocks, cooldowns, operator settings, credentials, balances or gateway code were modified by the targeted registration. Later independent-evidence/statistical work is governed by ADR 0013 and remains partly incomplete.
