# ADR 0036: The partial tier fill is an allocation

Date: 2026-12-30

## Context

ADR 0034 made the membership program minimise cost and maximise
performance. It did not govern the partial fill: when a tier's construct
floor cannot be certified, `fill_missing_tiers` published the tier's role
model with the next stronger role as fallback, at no regard to price.

On 2026-12-30 that path was the allocation. Codex quota reset at
10:38 KST; by 15:13 KST 74 percent was used and by 15:19 KST 83 percent,
about 90 points an hour. Scarcity hit its 100000 cap for every governed
model, the budget role went to a free model with no measured aggregate
ladder, the aggregate tiers were unrelaxable (every candidate excluded by
`floor_limit:intel`), and the partial fill published astra pairs on six
of the seven `auto` tiers, including the conversation tier at
sol plus astra where the measured plan had been luna plus terra. Astra
spend ran at about 1380 USD an hour in the 15:00 hour against 382 USD in
the 14:00 hour and 28 USD an hour from the reset to 14:00. The
membership program never got to decide; the fill decided, cost-blind.

## Decision

The partial fill minimises cost under a performance guard, like every
other allocation in this pool:

- Candidates are the measured aggregate roster with scarcity-adjusted
  run costs. Exhausted or unmeasured-quota models are not candidates.
- A candidate must measure at least half the tier role anchor index at
  the tier effort band (`PARTIAL_FILL_INDEX_FLOOR`). When the role model
  itself is unmeasured, the reference is the weakest measured role model
  index at the band. Below the guard, cheapness is a collapse.
- The cheapest admissible pair above the guard fills the tier. The
  frontier tier is excepted: it is the maximum-performance tier by
  definition and keeps the role pair.
- If fewer than two candidates are admissible, the role-pair fill stands
  as before, and every fill is still reported as a partial plan that
  claims no certified floor.

With the live roster this fills the code and conversation tiers with
terra plus sol (mean list run cost 0.225 USD) instead of sol plus astra
or astra plus astra (0.75 and 1.20 USD), while luna stays below the
guard on the code tiers.

## Consequences

A tick that cannot certify its floors now degrades to the cheapest
measured pair above half the anchor index instead of the dearest role
pair. The guard is relative, not a certified floor, and the gap report
says so. The budget role can still go to an unmeasured free model; that
no longer cascades into premium fills, but anchoring tiers on a measured
ladder remains open work.
