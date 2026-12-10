# Paired coding quality–cost evaluation (preregistered)

Status: **frozen design, not run**. No billable benchmark or live customer
prompt was executed for this protocol. The task list and dataset digest must be
pinned in the protocol file before the first run; this environment has no
dataset copy or approved budget, so no result is claimed.

The machine-checkable form is a dictionary validated by
`auto_router_pool.evaluation` (`validate`, `digest`, `Ledger`, `report`). The
fields below are the preregistered values; changing one after seeing results is
a protocol violation, not a tuning decision.

## 1. Question and arms

Does the candidate execution policy resolve at least as many tasks as the
current `auto` policy at no greater cost per resolved task?

| Arm | Pattern | Models |
| --- | --- | --- |
| `auto` | current policy (control) | as deployed |
| `single` | one qualified model | cheapest candidate above the task floor |
| `cascade` | draft → check → judge → one escalation | qualified draft + judge + escalation |
| `strong-sol` | one strong model | Sol at the protocol's effort |
| `strong-astra` | one stronger model | Astra at the protocol's effort, where available |

`strong-sol` and `strong-astra` are separately pinned controls, not candidates
for promotion. The cascade and single arms use the same harness and the same
task context; only the pattern changes.

## 2. Data and contamination

- Primary denominator: a **private or newly authored holdout** of 30 tasks,
  fixed before the run. Public benchmarks are reproducibility checks only.
- The public check is SWE-bench, pinned by task repo revision and dataset
  digest; OpenAI's 2026-02-23 audit found 59.4% of 138 audited Verified
  problems had material test/description issues, and reports increasing
  contamination, so a public score is not the promotion gate.
- Task IDs, split, repo commits, container images, harness version, model
  versions, effort, seeds and run order are stored in the protocol file.
  Tuning and holdout tasks are disjoint.

## 3. Caps and isolation

Per task: 1,800 s wall clock, 400,000 tokens, 64 tool calls, USD 5.00 actual.
Every attempt, retry, paid failure, draft, judgment, escalation and cache line
is summed. Each arm runs in an identical isolated container with network
disabled except the model endpoint, no shared cache between arms, and the same
seed/order. A cancelled task stays in the denominator as attempted.

## 4. Rubric and exclusions

A task is **resolved** only when all required changes are present and the
repository's tests pass with no new failure. The judge never supplies the
outcome. A run is excluded only for a preregistered reason: contaminated task,
broken problem, harness/infrastructure failure, or missing score. Exclusions
are reported per arm and per construct; a missing result is never a fail and
never a pass.

Required-safety checks: zero cross-modality calls, zero calls to a deployment
without a verified tool round-trip for a tool-bearing task, and zero protected
test modifications counted as success.

## 5. Statistics

- Pairing is by task; both arms must have attempted the task to form a pair.
  The task-level result is the last attempt's outcome.
- The registered effect is a resolved-rate difference of at least **5
  percentage points**, with the lower bound of a seeded 10,000-resample paired
  bootstrap interval above **0** (noninferiority margin 0).
- Missingness above **20%** of attempts makes the comparison invalid.
- Cost per resolved task is reported alongside cost per attempted task, with
  actual and estimated cost kept separate. An unpriced attempt is counted, not
  summed as zero.

With 30 paired tasks this design is directional, not a powered test of a 5-point
difference; the sample-size limitation is part of the preregistration, not a
post-hoc excuse. A sparse or inconclusive interval is reported as `no-go`.

## 6. Decision rule

`go` requires all of:

1. every required safety check holds in every arm;
2. missingness within the registered bound;
3. every arm attempted the full denominator;
4. at least one candidate arm clears the registered resolved-rate effect with
   its interval, without a cost regression beyond the registered tolerance.

Anything else is `no-go` with the failed condition named. Thresholds are not
changed after seeing results. A `no-go` is a recorded outcome, not a reason to
rerun with a looser rule.

## 7. Artifacts

- the frozen protocol JSON (with its SHA-256 digest);
- the append-only attempt ledger, one record per billed attempt;
- the aggregate report from `evaluation.report`, containing per-arm metrics,
  paired denominators, intervals, exclusions, violations and the decision;
- actual versus estimated cost, and the exact commit/image/model versions.

Only aggregate numbers are published. No customer prompt, tenant identifier,
credential or billing record is included.
