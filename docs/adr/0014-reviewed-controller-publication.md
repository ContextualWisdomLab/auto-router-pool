# ADR 0014 — Reviewed controller publication and effective routing state

- Status: accepted
- Date: 2026-12-16
- Extends: ADR 0012 and ADR 0013

## Context

The operator explicitly authorized controller deployment, new router-plan application, necessary credential/block changes, commits, pushes and PR updates, and requested continued work on the remaining evidence and coverage requirements. Earlier publication restrictions therefore no longer apply. No payment supplier or amount was specified; this authorization does not define a credit purchase. Credentials are still private and operator-owned settings remain protected.

Production cron invokes this repository's main-only, clean-tree wrapper. It reads state under the gateway configuration home. The controller is not installed inside the LiteLLM serving containers, so restarting those images does not deploy this repository's changes. Code publication, controller activation and a feasible router-map application are separate gates.

A production-state preview refused all role assignments. One confirmed cause was that `base_model` metadata naming a model's own canonical benchmark identity was treated as borrowed evidence. After that defect was corrected, the refreshed task-vector role program still reported infeasibility. Its runner-up constraints had no candidate satisfying the complete quality/capability vector. No new map was applied and no measurements or constraints were fabricated to force a deployment.

Review also found that a refused map could be used as fallback ownership, exact effort evidence could be invalidated during serialization, error text could reveal legacy guest secrets, unsupported-effort failures were subtracted twice from permanent failures, versioned CLIProxy bases produced duplicate model-list paths, and catalogue reconciliation could recreate banned or retired routes.

## Decision

- Normalize self-referential benchmark identities before treating an explicitly different source as borrowed. Keep real borrowed evidence ineligible under the existing contract.
- Publish exact solved efforts unchanged. Refuse unsupported choices, canonical-name collisions that change solved membership, or serialized maps without usable text tiers. Do not clamp a certified rung to an unmeasured one.
- Compile declared group effort support into role, membership and frontier programs before choosing rungs, and preserve it during growth. Keep every measured rung as a solver column. Unsupported efforts and missing required measurements fix their columns unavailable; floors, ceilings and price ratios remain linear constraints. Solve split expected USD first, then ordered quality coordinates and effort without dominance pruning. A solver failure returns a structured refusal, preserves validated state and marks the plan for retry, including the earlier descriptive frontier calculation.
- Reconcile fallbacks and persist ownership from the effective map: accepted serialized changes plus actual live tiers for unchanged or refused routers. Proposed but unapplied maps have no ownership.
- Retain aggregate benchmark quality when independent evaluations add dimensions, and distinguish independent dimensions from linked task constructs. Independent evaluation is additional evidence, not a signal that an unavailable task scale exists.
- Preserve explicitly empty task cost ceilings during membership compilation and growth. An empty task ceiling is not a request to inherit an aggregate USD/index ratio from a different measurement scale. Expected USD remains the task program's objective; task floors and other explicit constraints remain unchanged.
- Use the SQL permanent-failure category directly; its unsupported-effort exclusion is already applied in the query.
- Report invalid guest fields without echoing the guest object or any authentication data.
- Construct CLIProxy model discovery independently of a serving `/v1` or `/v1beta` suffix. Read bans and effective retirements before discovery and report omitted canonical identities; do not create them or consume the bounded create allowance.
- Catalogue reconciliation reads the gateway alias map once before discovery. Alias-projected rows must not define a deployment's canonical public name or make a live model inherit a retired redirect's ban. Shared-ID projection detection also protects pure planner callers. Unreadable alias settings refuse discovery rather than guessing. A redirect does not authorize deleting its target deployment.
- Do not reuse a batch or other non-chat public group as the canonical chat group merely because its upstream ID matches. An ID-only discovery listing does not prove chat support, so registration must not invent `mode=chat`. Preserve an explicitly declared supported card operation when available. Saved-credential discovery exports only upstream ID and an allowlisted operation, stripping arbitrary provider fields before leaving the container and validating that shape again on the host. Full catalogue reconciliation requests these cards; configured-route and recovery callers retain their ID-list contract. An absent or unrecognized operation remains unmeasured, never inferred from a name. An owned exact deployment with no operation can receive that observed field through a metadata-only PATCH within the same per-run bound. Preserve blocks and other metadata; do not rewrite declared or incompatible sibling operations or operator-owned deployments. Report those conflicts. Exact readback must include any requested operation before a create or update counts as applied. Verifying new routes remains a separate measurement before production tier admission.
- Store only verified, nonsecret CLIProxy transport settings in runtime configuration. Retain the saved credential as the secret authority. Preserve a restrictive-permission before-state backup when changing secret-bearing configuration files.
- Publish only inspected source, tests and documentation. Do not commit coverage databases, nested checkouts, gateway state or credentials. Activate the reviewed controller through the existing clean-main deployment path only after validation and review.
- A new router map remains gated on a feasible measured program. Deployment authorization does not waive evidence, capability, ownership or rollback requirements.
- A failed role program reports solver-backed per-role quality diagnostics. With admission/capability bounds fixed and capacity deliberately omitted for diagnosis, solve `min 0` and remove a quality row only if the remaining subset is proven infeasible. Report an irreducible subset, not a minimum-cardinality claim. Numerical solver failures remain unresolved. This diagnostic never authorizes a relaxed routing assignment or changes the failed program.
- A completed answer after `classifier_fallback` proves dispatch only, not a working classification path. Routing verification records those two outcomes separately and refuses to certify the router as healthy on that evidence.
- Owned CLIProxy recovery uses bounded parallel health reads through the existing deployment-health helper. Direct identity verification, unblocking, marker updates and readback remain ordered and unchanged. One slow endpoint must not serialize every independent health timeout while holding the controller lock.
- Any refused deployed router returns `routing_plan_infeasible` and EXIT 1 before verification, fallback reconciliation, router writes or ownership/fingerprint persistence. A healthy incumbent cannot certify a refused proposal; a feasible sibling cannot authorize partial application of an incomplete required program. An undeployed specialist's evidence gaps remain diagnostics, not required-router refusals. A separate retry marker prevents the next watch tick from caching the refusal as unchanged success, even if the catalogue fingerprint matches. Clear that marker only after a complete successful refresh.

## Consequences

The controller can be published without claiming that all statistical/data acquisition requirements are complete. Unsupported provider effort settings can now refuse a plan rather than silently degrading its quality. Refused routers retain their actual fallback paths. Unowned blocks remain unchanged until evidence and ownership establish an authorized recovery. Credit purchases require a defined transaction.

## Alternatives considered

- Restart the gateway image to deploy a host-side controller: rejected because the controller source is absent from the image.
- Treat all `base_model` metadata as borrowed: rejected because normal canonical self-identities then remove valid candidates.
- Serialize to a nearby supported effort: rejected because the new rung did not pass the exact-rung quality contract.
- Reconcile from a refused proposed map: rejected because it changes fallback behavior for a router whose live tier map did not change.
- Clear every block or rotate every credential after broad authorization: rejected because neither establishes the cause of failure or ownership.
- Lower vector floors until the live preview passes: rejected because it would substitute an easier objective for the operator's measured quality requirements.

## Verification

The publication checkpoint passed 1,288 tests and 90 subtests, Ruff and whitespace checks. Whole-source/test Pyright analyzed 95 files with zero errors and zero warnings. The two credential-boundary modules reached 100% statement and branch coverage before lifecycle exclusion tests were added; the lifecycle extension was independently checked at 100% too. These scoped results are not whole-project 100% coverage.

The source docstring pass replaced placeholder descriptions with inspected contracts and left no empty or exact placeholder docstrings. This is a presence/content inspection, not an automatic proof of scientific completeness or the remaining coverage target.

Runtime preview initially refused CLIProxy discovery because no provider was configured. After adding the previously verified nonsecret endpoint/provider/container settings, the target preview completed with zero creates and zero errors. The current catalogue advertised 136 models. The 34 blocked CLIProxy deployments carried none of this automation's quarantine ownership markers, so none was unblocked by this step. Gateway liveness and readiness both returned HTTP 200.

Publication, merge, scheduled activation and live router-map application outcomes must be reported from their actual operations; this ADR does not assert those future gates passed.

### Operation-card discovery verification on 2026-12-16

The authenticated discovery regression reproduced loss of an explicitly declared operation. Discovery now keeps only `id` and an allowlisted `mode`, with a second host-side shape check. Secret-bearing and arbitrary card fields are stripped before process output. Existing ID-only callers keep their return shape. The related suite passed 120 tests and 21 subtests; whole-source/test Pyright reported zero errors and warnings, and Ruff passed.

A read-only live CLI preview advertised 136 IDs and planned 32 registrations with 52 pending. It returned no errors. All 32 planned operations were unmeasured because this listing did not supply a recognized operation. No model was registered by this preview, and no operation was fabricated to fill those blanks. A later final-lifecycle preview advertised 135 IDs, planned 32 creates with 19 pending, and reported zero operation conflicts or errors. All 32 planned operations still lacked a declared mode. These are timestamped discovery snapshots, not a stable catalogue size or proof that another controller did not reconcile between previews.

### Follow-up verification on 2026-12-16

Reviewed atomic changes through PR #135 were merged and the clean production main checkout reached `2d3ab80`. This deploys the host controller, not a new router map. The targeted production wrapper preview for the original CLIProxy route reported zero creates and no errors. Registry readback still showed five distinct `gpt-6.2-sol` deployments, one on the saved CLIProxy credential.

A narrowly targeted `kimi-k3` registration was attempted because its full-population agentic task measurement was an anchor. Creation returned deployment `22d4aae4-88e4-4dbc-9c38-60755802d983`, but immediate catalogue readback lagged and the apply report correctly returned failure. Later exact-ID readback matched the plan. Health and direct request verification failed; the latter returned HTTP 503 without proving the serving ID. A subsequent nonempty provider catalogue no longer advertised that target. No second create, block override, deletion or tier admission followed. Registration existence is not route availability, and neither failure justified permanent removal.

A later non-applying role preview captured 66 candidate/rung columns per role. Under the exact admission/capability bounds and with capacity omitted only for diagnosis, the premium role had no jointly feasible quality vector. Solver-backed deletion identified an irreducible conflict between `agentic >= 96.23456790123456` and `reasoning >= 96.38888888888889`. Each dimension alone was feasible. The other three roles were individually quality-feasible under that same diagnostic scope; this does not establish joint pool feasibility. No floor or production routing assignment was changed.

The corrected task-cost and provider-effort previews remained infeasible for all four routers. No floor was lowered and no replacement map was applied. The anchor diagnostics showed real observed reversals: the current `minimax-m3` code and broad observations moved above older reference anchors, and the `glm-5-3` operations observation moved above five older anchors. The immutable reference was not overwritten to hide those changes.

An incumbent routing smoke returned a completed answer with `classifier_fallback`, which the old check called healthy because the served model was a tier member. Verification now preserves dispatch evidence but reports classification as degraded. A later real request returned `llm_classifier`, `gpt-6.2-sol`, zero retries and zero fallbacks. That is one verified healthy request, not evidence of continuous reliability or of the new plan's feasibility.

The latest reviewed role-program checkpoint passed 1,320 tests and 104 subtests under the project-local Python, Ruff and Pyright 1.1.414 with the project interpreter explicitly selected. Pyright analyzed 95 files with zero errors or warnings. Branch-inclusive whole-source coverage was 84.2421%, with 1,716 uncovered statements and 1,249 uncovered branches; 18 pre-existing exclusions were unchanged. The independent-quality importer reached 100% across its 130 statements and 58 branches with no exclusions. Those scoped figures do not meet the requested whole-project 100% target. Local AST-only Graphify extracted 1,726 nodes and 3,537 edges. Statistical certification, a complete measurement census, real independent evaluation runs, admissible non-AA coefficients and finer task coverage remain unfinished.
