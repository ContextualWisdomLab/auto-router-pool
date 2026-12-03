# ADR 0002 — Task-construct constrained routing

- Status: proposed; implementation and measurement validation remain open
- Date: 2026-12-03
- Intended to supersede: ADR 0001's scalar quality index, staged
  lexicographic objectives, and any rules-based replacement for optimization.
  Transport, availability and supply-chain decisions remain separate.

## Decision

The router must solve one multidimensional, constrained assignment over
measured task constructs. Never average benchmark scores across constructs.
Never rank roles by an aggregate score or pin successive objective optima.
Treat quality, reliability, capacity and eligibility as independent constraints.
Use the expected cost in USD as the objective, with measured input, output,
reasoning and cache usage and their corresponding prices. These are monetary
components of the same bill, not weights on benchmark scores.

For each task category (t), model/deployment (m) and effort (e), use a
binary variable (x_{t,m,e}). Include every measured or explicitly unavailable
candidate in the model or decision receipt; do not silently prune a name.

- Choose one eligible primary assignment for each required task. Express
  distinctness, capacity across shared deployments and admissible fallback
  assignments as constraints in the same program.
- For **each** required construct (c), independently constrain
  `Σ score[t,c,m,e] × x[t,m,e] ≥ floor[t,c]`. Apply reliability, input/output
  limits, TPM, RPM and policy eligibility separately. A high score on one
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

Inventory the work that arrives at the router. Store a versioned task-to-
construct mapping with criteria, examples and ambiguous cases. Categories must
cover the in-scope workload and have reproducible, non-overlapping assignment
criteria. Test overlap and uncovered tasks against a held-out sample. If AA
benchmark task categories overlap or leave gaps, reorganize the routing
categories around the work itself. Map benchmark observations to those
categories; different versions of one benchmark are not independent evidence.
Do not hide unmatched requests under a default category.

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

Do not call roster-relative percentiles equipercentile equating. Before
equating, fix the reference form and population, choose a defensible linking
design (common items or equivalent groups), and record anchors, sample sizes,
score direction, construct comparability, distribution and uncertainty. Test
anchor stability and validate on held-out links. The same observation must
keep its linked score when unrelated candidates enter or leave the roster.
When these conditions fail, retain raw or within-form results and mark
cross-form comparisons unavailable. Do not claim a linked scale or use it
to certify the routing floor.

## Boundaries and acceptance

Separate ingestion, measurement/linking, optimization, plan validation and
publication behind reusable interfaces. Keep ingestion append-only and
publication atomic per verified plan. A stale snapshot, rejected partial
write or mismatched readback must not replace the previous live routing state.

Before accepting an implementation, require tests that prove:

1. A cheap candidate below one construct floor loses even if every other
   score is high. A cheaper candidate meeting all floors wins.
2. Missing solver, infeasible floor, incomparable scores and unclassified tasks
   cannot write a new assignment or quietly switch to a rule.
3. Adding an unrelated candidate cannot move a fixed-form linked score.
   Open-weight rows and raw fields survive ingestion without aggregate scores.
4. Overlap and missing category coverage surface in the audit.
5. Failed publication preserves the prior configuration. An exact successful
   plan has a receipt and readback. Every detected leakage between components
   needs a regression test; do not claim 100% from a coverage number alone.

Use one reviewed PR per independently testable change. Record the remote
commit, tests, review fixes and merge status. Do not treat this ADR or a source
merge as evidence of live routing behavior.
