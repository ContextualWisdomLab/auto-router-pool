# ADR 0002 — Task-construct constrained routing

- Status: accepted; the taxonomy, the fixed-form link, the MECE coverage audit
  and the open-weight population are implemented. The plan release receipt is
  ADR 0001's generation CAS
- Date: 2026-12-03 (revised 2026-12-04)
- Supersedes: ADR 0001's scalar quality index and any rules-based replacement
  for optimization. ADR 0001 as amended already solves one cost objective with
  per-construct floor constraints (no staging), so the remaining work here is
  the task-construct taxonomy, the fixed-form link and the plan receipt.
  Transport, availability and supply-chain decisions remain separate.

## Decision

The router must solve one multidimensional, constrained assignment over
measured task constructs. Never average benchmark scores across constructs.
Never rank roles by an aggregate score or pin successive objective optima.
Treat quality, reliability, capacity and eligibility as independent constraints.
Use the expected cost in USD as the objective, with measured input, output,
reasoning and cache usage and their corresponding prices. Use the provider's
billed, non-overlapping usage classes. Do not count reasoning included in billed
output twice or add cached input on top of total billed input. These are monetary
components of the same bill, not weights on benchmark scores.

For task category `t`, assignment slot `r` (primary or fallback), deployment
`m` and effort `e`, use binary `x[t,r,m,e]`. Use binary `y[t,r]` for slot
activation. Require `y[t,primary] = 1`; represent optional fallbacks in the
same program. Keep measured and unavailable candidates in the decision receipt.

- Require `Σ x[t,r,m,e] = y[t,r]` for each slot. Express distinctness,
  fallback eligibility and capacity across shared deployments as constraints
  in the same program.
- For **each** slot `r` and required construct `c`, constrain
  `Σ score[t,c,m,e] × x[t,r,m,e] ≥ floor[t,c] × y[t,r]`.
  Never add scores across slots: a strong primary cannot admit a below-floor
  fallback. Apply reliability, input/output limits, TPM, RPM and policy
  eligibility separately. A high score on one
  construct cannot compensate for a missing or below-floor score on another.
- Record the evidence and version for every threshold and coefficient. Learn
  demand from recorded requests. Do not substitute a hand-picked model, a
  default weighted score, or a roster-derived artificial band.
- An unavailable solver, infeasible program, or incomparable required score
  produces no new assignment. Record its reason and affected constraint.
  Preserve the last applied configuration and distinguish it from a new
  solution. Protect any later publish with an exact plan identity and readback.
  Never publish a heuristic result under the optimizer's name.
- Report equivalent optima when they exist. Retain an incumbent only if it
  still satisfies every constraint and belongs to the same minimum-cost
  solution set. Do not invent a quality or price margin to justify keeping it.

## Define the task categories before optimizing

Role assignment callers may provide an explicit ``required_constructs`` contract.
When they do, a rung is eligible only if it has a finite measurement for every
named construct; the same construct set is used for anchor ranking, derived
floors and resolution. The aggregate ``index`` is not required: the objective
uses measured prices, quality constraints use the required raw coordinates,
and the chosen rung reports its aggregate index as unmeasured (`None`). An
empty contract or the aggregate ``intel`` coordinate is invalid, and no complete
finite vector is an explicit infeasibility rather than a fallback to an
aggregate score. Callers without a contract retain the all-measured-dimensions
behavior until their workload taxonomy supplies the required set; their legacy
rung extraction continues to require an aggregate index.
A contract rung whose input or output price is missing, non-finite or
negative is unmeasured rather than free: it stays out of the program and of the
population that derives floors, is reported as `unmeasured: price`, and a
contract with no priced complete rung fails as
`role_assignment_unpriced_constructs`. An explicit `0` remains a free route.
Explicit `quality_floors` outside the contract remain constraints on each
rung's measured coordinates without affecting anchors or derived floors.

Inventory the work that arrives at the router. Store a versioned task-to-
construct mapping with criteria, examples and ambiguous cases. Categories must
cover the in-scope workload and have reproducible, non-overlapping assignment
criteria. Test overlap and uncovered tasks against a held-out sample. If AA
benchmark task categories overlap or leave gaps, reorganize the routing
categories around the work itself. Map benchmark observations to those
categories; different versions of one benchmark are not independent evidence.
Do not hide unmatched requests under a default category.

**Implemented** as `coverage.audit`, run before any construct becomes a routing
coordinate. For every pair of constructs it counts the concordant and discordant
model pairs over the observations both fields report. Because there is no
threshold, a pair is one construct measured twice only when *every* shared pair
agrees -- in the same direction, or in exactly the reverse direction, which is
the same information on a reversed scale. A single discordant pair keeps both
constructs. The surviving set is what a router's dimension vector may use; a
merged construct is published under `coverage.merged` with the direction and the
pair count that merged it.

Coverage is published per construct (`measured`, `missing`) and split by
licence: `open_weight`, `closed`, `unknown_licence`, plus the same split over the
whole population. The split is read from AA's own page, which publishes
`isOpenWeights` and `licenseName` per model; the parser copies both verbatim and
the cache schema was bumped so an entry written before the parser read them is
refetched rather than reported as "no licence". The refetch covers the whole
cache at the start of a tick (`aa.refresh_stale`), because a blocked or retired
model is never handed to `get_variants` and would otherwise keep answering for
itself forever. A model whose page omits the
flag counts as `unknown_licence` -- never as closed, because the open-weight
claim is the one being checked and guessing it would make the check vacuous.

## Preserve measurements and validate score linking

Keep immutable raw benchmark observations before filtering, with source,
benchmark and form versions, model/version/effort, timestamp, scoring method
and an integrity digest. Retain partial rows and unknown fields. Preserve
license and publication boundaries when storing inputs. Do not discard a row
because an aggregate score is absent.

Include open-weight and closed models. Add open-weight benchmark sources where
AA coverage is incomplete. Record measurement coverage by task, benchmark,
model and effort. A missing measure stays missing; a model may compete only on
tasks whose required measures are comparable. Never convert missing to zero.

Evaluate the **full in-scope model population** before applying any routing
candidate filters. Version the population and include open-weight, closed,
currently unroutable and unmeasured models in its inventory. Publish coverage
and missingness; the observed subset is not a census. Keep the routing roster
separate from the measurement population. Link the population's scores to the
fixed reference form by construct, then give those linked scores to the
multidimensional routing program. Never recompute a scale from a routing shortlist.

Do not call roster-relative percentiles equipercentile equating. For comparable
forms X and Y, derive the X-to-Y transformation from their score distributions
in the same target population, using the percentile rank on X and its
corresponding score on the observed reference form Y. Before linking, fix the
reference form and choose a defensible data-collection design: single-group,
random/equivalent groups, or common-item nonequivalent groups as applicable.
Record anchors, sample sizes, score direction, construct comparability,
distribution and uncertainty.

That design is now implemented as a **common-item nonequivalent-groups** design
(`psychometrics`). The reference form is the first complete capture of the
in-scope population, written once with a version and a digest and never
rewritten. The common items are **anchor lineages discovered from the data**:
deployments of one model share a slug lineage (`gpt-6-luna` and
`gpt-6-luna-decision` measure one model), a slug that extends another slug is
its derivative, and every lineage observed in both forms is an anchor. No model
name, suffix list or CLI flag is involved, so recognition is automatic. The
transform is the piecewise-linear relation between the two forms' percentile
scales through the anchor points, with the identification status (`slope`,
`shift`, `none`) and the inversion count published per construct. An inversion
larger than one base-form step withholds the construct instead of certifying a
floor from it. See Kolen & Brennan, *Test Equating, Scaling, and
Linking*, 3rd ed. (2014), §§1.3.4, 1.4, 2.5. Test
anchor stability and validate on held-out links. The same observation must
keep its linked score when unrelated candidates enter or leave the roster.
When these conditions fail, retain raw or within-form results and mark
cross-form comparisons unavailable. Do not claim a linked scale or use it
to certify the routing floor.

## Boundaries and acceptance

Separate ingestion, measurement/linking, optimization, plan validation and
publication behind reusable interfaces. Keep ingestion append-only and
publication atomic per verified plan. Stage and validate the entire plan,
then activate it using one generation-checked compare-and-swap. A stale
base generation or concurrent writer loses without changing live routing.
If the gateway cannot commit the whole plan atomically, leave live routing
unchanged. Confirm the exact active generation and content on readback.

Before accepting an implementation, require tests that prove:

1. A cheap candidate below one construct floor loses even if every other
   score is high. A below-floor fallback loses even with a qualifying primary.
   A cheaper qualifying candidate wins. Test that reasoning included in billed
   output is not counted twice.
2. Missing solver, infeasible floor, incomparable scores and unclassified tasks
   cannot write a new assignment or quietly switch to a rule.
3. Changing routing eligibility cannot move a fixed-form linked score. Every
   in-scope model appears in the coverage report. Open-weight rows and raw
   fields survive ingestion without aggregate scores.
4. Overlap and missing category coverage surface in the audit.
5. A stale or concurrent publish loses without changing the active plan. A
   rejected partial write preserves the prior configuration. An exact successful
   plan has a generation receipt and readback. Every detected leakage between components
   needs a regression test; do not claim 100% from a coverage number alone.

Use one reviewed PR per independently testable change. Record the remote
commit, tests, review fixes and merge status. Do not treat this ADR or a source
merge as evidence of live routing behavior.
