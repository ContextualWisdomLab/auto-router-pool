# 0024. Name the constraints behind an infeasible refresh

- Status: accepted
- Date: 2026-12-28

## Context

Of the last 400 records in `auto-pool-refresh.log`, 104 were `applied`, 83
`routing_failed`, 40 `routing_plan_infeasible` and 8 `rejected`. Every
infeasible record named no constraint: 26 carried only
`role_assignment_no_solution:*` with `admission_or_capability` for all four
roles, and 14 carried `refused_routers` with no top-level field.

Replaying the planner offline (preview, a read-only snapshot, no writes)
reproduced the 14: with Claude groups blocked the only live default candidates
were low-rung gpt-6 and nemotron groups. `pick_default` serves a model at its
lowest measured rung, but its floor is the budget role's index at *another*
model's rung (24.4 against a best of 12.5). The slot was infeasible, the
classifier slot likewise (`classifier_infeasible`, PR #189), and all four
routers were refused.

## Decision

- Keep the cost-first selection in [ADR 0022](0022-classifier-and-default-relax-to-cheapest-sufficient.md).
  The classifier first tries the budget floor at serving effort, then at the
  best measured rung, then without that floor, all while enforcing measured
  RPM demand. It retries without the demand only if those solves fail.
  Unavailable models and unmet operator floors remain barred. The report names
  any relaxation used by the winning solve.
- For a failed assignment, record every attempted relaxation in order. Report
  the initial and final model counts separately. A model counts as admissible
  when at least one rung meets the role's bounds, quality and capability rows;
  joint rows and measured capacity demand are reported as attempted relaxations.
- Every `routing_plan_infeasible` record carries `constraints`. Tier evidence
  gaps name the tier, role and missing measurements rather than printing the
  whole record as a tier name.

## Consequences

A failed refresh keeps the last valid plan and explains what was tried. Index
relaxation can reduce the quality of the serving rung, but it neither adds an
unavailable route nor lowers an operator-specified floor.

## Alternatives considered

- Report the initial candidate counts only: this can blame a rule that was
  already released by the last attempt.
- Drop RPM before retrying the budget floor: this can select a classifier that
  cannot keep up when a live alternative could.

## Not code-owned (not changed)

- `rejected: patch failed for auto: error_500; rolled back` (gateway PATCH).
- 95+ groups answering `unavailable_unreachable` in one tick, `all_blocked`
  groups, `unavailable_402/429`.
