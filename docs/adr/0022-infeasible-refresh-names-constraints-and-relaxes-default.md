# 0022. An infeasible refresh names its constraints; the default and classifier relax

Status: accepted (Orca item 127)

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

- `pool.pick_default` / `select_classifier` accept `relax=True` (the refresh
  passes it). An unreachable index floor is lowered to the highest index an
  admissible candidate offers, then cost decides. The relaxation is reported as
  `relaxed: [{constraint: index_floor, requested, applied}]`. Operator
  dimension floors are never relaxed; unavailable or unmeasured candidates stay
  barred, so an empty roster is still infeasible.
- `assign.roles` records, for an unsolved program, how many candidates each role
  had, how many were admissible, why the rest were barred, and which
  relaxations had been tried.
- Every `routing_plan_infeasible` record carries `constraints`, a list of
  `<scope>:<constraint>[:<detail>]` strings.

## Not code-owned (not changed)

- `rejected: patch failed for auto: error_500; rolled back` (gateway PATCH).
- 95+ groups answering `unavailable_unreachable` in one tick, `all_blocked`
  groups, `unavailable_402/429`.
