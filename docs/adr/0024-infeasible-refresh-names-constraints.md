# ADR 0024 — An infeasible refresh names its constraints

- Status: accepted
- Date: 2026-12-28

## Context

Of the last 400 records in `auto-pool-refresh.log` examined for Orca
item 127, 104 were `applied`, 83 `routing_failed`, 40
`routing_plan_infeasible` and 8 `rejected`. Every infeasible record
named no constraint: 26 carried only `role_assignment_no_solution:*`
with `admission_or_capability` for all four roles, and 14 carried
`refused_routers` with no top-level field. A reader of the log could
not say which row of the program had failed.

The unreachable default/classifier floor behind 14 of those records is
handled by ADR 0022: the classifier and the default relax to the
cheapest sufficient model, never the highest index. This ADR covers
only the diagnostics that make a still-infeasible refresh explain
itself.

## Decision

- `assign.roles` records, for an unsolved program, how many candidates
  each role had, how many were admissible, why the rest were barred
  (`barred`), and which relaxations had been tried before giving up
  (`attempted`, in order; a failed solve used to drop them with its
  notes).
- Every `routing_plan_infeasible` record carries `constraints`, a
  list of `<scope>:<constraint>[:<detail>]` strings built by
  `cli.infeasible_constraints` from the solver error, the role gaps
  and the refused-router map, so the failing row can be grepped and
  counted.

## Consequences

An infeasible tick now states, per role, how many models were
admissible and what barred the rest, which relaxations already failed,
and per refused router the reason with its violations. Diagnosis no
longer needs an offline replay of a state that may be gone.

## Not code-owned (not changed)

- `rejected: patch failed for auto: error_500; rolled back` (gateway
  PATCH).
- 95+ groups answering `unavailable_unreachable` in one tick,
  `all_blocked` groups, `unavailable_402/429`.
