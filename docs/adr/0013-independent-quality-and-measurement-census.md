# ADR 0013 — Independent quality constraints and measurement census

- Status: accepted for the implemented boundaries below; statistical and population certification remain incomplete
- Date: 2026-12-16
- Extends: ADR 0009 (offline evidence), ADR 0011 (measured membership), ADR 0012 (availability and credential identity)

## Context

The operator requires expected USD per answered request to remain the primary objective. Response suitability, task completion and instruction adherence must be separate measurements, not a blended quality score or a concision preference. They also require task anchors from the highest measured model/rung for each task, complete numerical population linking, validated SEM/FIML estimates, reproducible non-AA evidence and finer task coverage.

These are distinct evidence contracts. A routing shortlist is not a measurement census. A numerical source field has no implied unit or score orientation. A publisher's task result for an agent system is not an isolated model evaluation. A successful fitted likelihood does not establish measurement invariance or acceptable missing-not-at-random sensitivity. None of those gaps can be repaired by assigning missing observations zero.

## Decision

### Independent quality and cost

Import a frozen, independently digest-pinned Lens-compatible export. Require exact model, deployment and effort identity, dataset/rubric revisions, positive sample counts and finite uncertainty bounds. The general importer enforces those numerical boundaries too: NaN, infinity, unrepresentable oversized integers, boolean sample counts, malformed identities and intervals that do not contain the score produce controlled evidence refusals before either ladder attachment or independent-metric compilation. Require the three independent quality dimensions and reject concision as a routing metric.

A public model group receives a coefficient only when every live deployment has evidence at that exact effort. Its conservative coefficient is the minimum lower confidence bound across those deployments. Missing evidence remains absent and produces an explicit ineligibility constraint; it is not filled from another deployment.

Required independent floors enter role, default, classifier and tier programs. Tier growth must preserve them. Infeasibility refuses the new plan and preserves the prior live router. Default and classifier selection minimize split input/output/reasoning USD; ordered tie objectives preserve the primary optimum. A decision-only classifier benchmark is not substituted for the independent chat-quality contract.

### Task anchors and coverage

For each available task dimension, solve the measurement program `max sum(score[i] * x[i])`, subject to `sum(x) = 1` and `0 <= x <= 1`. Report every tied highest model/rung. The measurement objective is not a dollar cost. The subsequent assignment minimizes expected USD subject to quality constraints; measurement resolution comes from distinct adjacent observations.

The anchor population is the supplied pre-selection measurement population, including cached unroutable entries. The present cache is not certified complete. The coverage matrix records overlapping constructs and unmapped benchmarks and explicitly reports that MECE coverage is not established. Legacy model-level equating remains the refresh path; it must not create a new base merely because the cache is nonempty.

### All-rung census

Provide a separate immutable offline census with every supplied model/rung, raw values, source receipts, units and score orientation. Read finite fields from both task measurements and the full numerical inventory. Refuse ambiguous repeated field values. Require an independent expected-sample manifest and withhold capture if actual sample identities differ. Reject ambiguous model/rung identities.

A content digest detects accidental changes to saved census data; it is not a signature or external authorization. Existing files are not silently overwritten. Current linking requires its own manifest, units and orientation, checks compatibility with the base and withholds missing or reversed anchors. Unknown units/orientation are not guessed. An unreadable or empty publisher sitemap preserves the prior known model-page index; an empty refresh is not evidence that every published model was withdrawn. Nested provider and benchmark URLs are not model identity pages and are excluded from fresh and cached URL resolution. The existing creator-index disambiguation rule is unchanged; this path correction alone does not establish complete source acquisition.

An AA comparison-page numerical snapshot retains every row's finite numerical leaves and field inventory, including rows without an aggregate score, model slug or explicit effort. Each retained measurement carries its source UUID when present, source row and payload digest. Only explicitly identified model/rung rows enter the routing-shaped population; unresolved rows remain raw observations, not guessed `max` efforts. It reports unresolved identities and explicitly does not certify catalogue completeness. Source acquisition, a verified complete manifest, per-field semantics and refresh integration remain unfinished. This offline census must not be described as completed production all-field equating.

### SEM boundary

The experimental fixed-loading Gaussian model fits observed-data likelihood and returns conditional factor/missing-indicator estimates separately from raw observations. Masked-target diagnostics must not reconstruct a target from itself.

Every result remains `validation_not_certified`, regardless of caller assertions. No SEM estimate may enter routing until identification, convergence, fitted-parameter uncertainty, held-out validation, empirical invariance and prespecified MNAR sensitivity establish safe floor eligibility. The current implementation does not satisfy that certification.

The offline fit now reports the full-rank observed-information inverse, parameter covariance and standard errors in explicitly named log-variance/mean coordinates. A first-order delta-method correction propagates parameter covariance through conditional factor and missing-indicator means. Conditional residual variance, parameter-mean variance and their sum remain distinct. This is an asymptotic approximation, not calibrated interval coverage, a correction for all same-sample dependence, or an integration over parameter uncertainty in the conditional variance. A synthetic MAR recovery test and positive covariance checks support this implementation boundary only; they do not establish invariance, MNAR robustness or routing certification.

## Consequences

- Independent quality cannot be traded for a cheaper price through a weighted composite, and one measured deployment cannot stand in for an unknown sibling.
- Configured evidence can make a plan infeasible. This is reported rather than repaired with a hand-picked model or a hidden scalar fallback.
- Different task dimensions can have different winning models; no single strongest model is invented for a vector of unrelated constructs.
- Missing manifests and unknown semantics stop census certification. More numerical fields alone do not make the evidence comparable.
- Statistical estimates remain offline. This prevents an experimental fit from becoming an unearned production quality claim, but leaves the operator's full SEM requirement unfinished.
- The same complete linked vector is not yet enforced across every legacy selection path. Independent quality is propagated, but task/default/classifier scale design and remaining ranking-based helpers need further work.
- Complete source acquisition, real independent evaluation runs, admissible non-AA benchmark imports, finer task coverage and 100% meaningful test/docstring coverage remain open requirements.

## Alternatives considered

- Average suitability, completion and adherence: rejected because independent weaknesses would disappear inside a composite.
- Use concision as a quality proxy: rejected by the operator and because output length is not task success.
- Copy a sibling deployment's score: rejected because transport and deployment identity are part of the evidence contract.
- Treat a nonempty cache as a full population: rejected because routing history determines what was fetched.
- Infer field orientation from its name or silently inherit current units from the base: rejected because either could certify incomparable scales.
- Activate SEM after a successful optimizer exit or caller-provided validation flags: rejected because neither is empirical validation.
- Import an agent leaderboard as isolated model quality: rejected without model/rung matching, dataset denominator, license and uncertainty evidence.

## Verification

Regression tests cover independent dimensions, lower bounds across every live sibling, tied task anchors, cheaper qualifying choices, tier growth, invalid pins, manifest mismatch, modified census content, current receipt mismatch, unindexed numerical rows and the unconditional SEM certification refusal.

The latest measured full-suite checkpoint before the final census-receipt and alias-recovery additions passed 1,251 tests and 65 subtests. Branch-inclusive source coverage was 83.3441%, with 1,788 uncovered statements and 1,301 uncovered branches. An AST scan found nonempty docstrings on all 846 module/class/function nodes, but 162 were exact placeholder descriptions; nonplaceholder presence was only 80.8511% and is not proof of meaningful coverage. These measurements do not satisfy the requested 100%.

After the census-receipt and alias-recovery additions, the full suite passed 1,253 tests and 69 subtests, Ruff passed and `git diff --check` was clean. Branch-inclusive coverage was 83.3575%, with 1,792 uncovered statements and 1,303 uncovered branches. The final whole-source/test Pyright check analyzed 95 files with zero errors and zero warnings. Local AST-only Graphify extracted 1,717 nodes and 3,514 edges across 44 source files; CodeGraph was synchronized. No gateway code, new router plan, credential or provider balance is deployed by this decision.

A live AA comparison-page snapshot contained 31 rows, of which 24 had explicit model/effort identity and seven were unresolved; it exposed 187 distinct finite numeric paths. That snapshot is not a complete measurement population. Its content digest was `f09835b1b0a8d4c33760410a0f0bc00319d1e1d0414f1295de47986fab39bd86`.

A later public leaderboard snapshot contained 299 source UUID rows and 6,245 finite numerical leaves. It supplied no explicit model/rung identities. Those observations are now retained rather than discarded. A bounded two-worker acquisition of 212 discovered page paths returned 211 model pages and one non-model path error (`/models/opengraph-image`). The acquired comparison arrays covered all 299 frozen leaderboard UUIDs, with zero missing or unexpected UUIDs and no conflicting slug/effort identities. Of those identities, 180 lacked an explicit effort. This establishes coverage of that frozen public snapshot only, not the publisher's complete historical catalogue, compatible per-field semantics or certified all-rung equating. No routing coefficient was derived from the unresolved efforts. The leaderboard payload digest was `84d0bedd9f20e72bd6c5875ee13832704f8ef65e60925fe863b6be3446c79ed8`.

A non-AA acquisition candidate was inspected at `https://github.com/SWE-bench/experiments/tree/40f164d5b8f1d249bf95a6df8b74b577fd8e519d/evaluation/verified/20240402_sweagent_gpt4`. Its result file digest was `26971f1a55d711fd7c5f585443ce6945ff612f7ced94b3bca70268d2d030f65a`. Metadata identifies SWE-agent plus `gpt-4-1106-preview`, not an isolated model/rung. The result has 112 distinct resolved IDs and 472 generated IDs, but the no-generation list repeats IDs and overlaps generated outcomes; the union is 495 unique IDs, not an established dataset denominator. Repository license lookup returned 404. No completion rate, uncertainty interval or routing coefficient was derived from this unresolved evidence. Dataset/license/agent-contract reconciliation is required before an admissible import.
