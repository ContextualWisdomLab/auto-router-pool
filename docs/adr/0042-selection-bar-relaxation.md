# ADR 0042: The selection-bar relaxation lifts the bans it names

## Context

On 2026-12-31 the s1 watch tick reported
`routing_plan_infeasible: role_assignment_no_solution:budget+premium+primary+runner_up`
on every completed tick from 10:45 KST onward, so the previous `auto`
tier map stayed live and the vision-tier fix of ADR 0041 could not
publish. The tick record showed a seven-model pool with six or seven
models banned per role and zero admissible candidates. The surviving
candidates were free routes whose quota is unmeasured, which
`optimize.Goal` bans as `quota is None`.

The relaxation ladder in `assign.roles` was supposed to end at the
selection bar, lifting unproven-capacity and unsupported-effort bans
while keeping excluded and unavailable models barred. It never lifted
anything: `rebuild()` recomputed `banned` from `base_bans` and silently
discarded the explicit `banned` change, so each `selection_bar:<role>`
attempt re-solved the identical infeasible program. The unmeasured
quota ban was not part of the relaxation at all, so a roster whose
only candidates carry unmeasured quota could never become feasible.

## Decision

- `rebuild()` honours an explicit `banned` change as the base ban list,
  still OR-ing the missing-floor-dimension bans for the floors that
  remain active.
- The selection-bar stage also relaxes an unmeasured quota (`None`) to
  the ungoverned multiplier 1.0, for the same candidates whose bans it
  lifts. A measured zero remainder (infinite scarcity) stays barred:
  that is evidence of depletion, not absence of evidence.
- Excluded (zero-success), unavailable and unpriced rungs stay barred
  at every stage, and every relaxation that was active in the
  successful solve is reported as `selection_bar:<role>`.

## Verification

- `tests/test_assign.py::RolesTest::test_unmeasured_quota_relaxes_at_the_selection_bar`
  reproduces the live shape: every candidate quota-unmeasured, roles
  fill, and a `selection_bar:` relaxation is reported.
- `test_measured_zero_quota_stays_barred` proves infinite scarcity
  still fails the program.
- Live proof is the next applied watch tick on s1 publishing the
  vision tier, followed by an image request through `auto` answered
  with the image's colour.
