# 0011. Measured production tiers and isolated exploration

- Status: accepted
- Date: 2026-12-14
- Supersedes: ADR 0005's automatic append-to-production-tier and traffic-share decision

## Context

The complexity router selects a tier member randomly. In a live plan, unmeasured free routes were appended to ordinary text tiers and to empty tiers. Their `exploration` receipt described their score status but did not alter dispatch. An unmeasured model therefore received the same tier traffic as a benchmark-qualified member, and could become a fallback target. This was not score equality, and appending it last did not limit its share.

Separately, the CLI discarded a router's entire linked task ladder when any one role anchor lacked a construct. It then built every tier, including tiers with complete task vectors, from aggregate indices. That hid task-specific evidence and made unlike constructs appear interchangeable.

## Decision

1. Production membership is measured membership. A candidate must carry every construct required by its tier and satisfy that tier's LP floor, measured resolution, output/tool/reasoning contract, and availability constraints. Missing coordinates are not zero and are not replaced with an aggregate score.
2. Task evidence is retained at router scope, but each tier selects its own score vector and floor. An incomplete tier is withheld and reported with the missing construct names. Complete tiers continue to use their own linked task vector. A missing viable tier is not filled from a template, exploration candidate, or different measurement scale.
3. Reachable unmeasured free/stealth models remain visible in the plan as bounded `exploration_candidates`, but are not published in ordinary tier maps, defaults, or fallbacks. They remain registered and can be evaluated by an explicit direct-model experiment outside the normal classifier. This repository does not automatically send production traffic to an exploration route.
4. Explicit operator `--micro` selections and leaf routes remain distinct operator choices. This policy does not unregister, ban, or rewrite them. Explicit micro selections apply to the light tier, while leaf routes remain outside the managed classifier; neither is broadened to hard tiers by the exploration report.
5. The last validated live router configuration is retained when the new measured plan is infeasible or lacks safe text-tier coverage. The plan report names the withheld tiers and exploration candidates rather than presenting a partial or aggregate-substituted plan as complete.
6. Fallback and handoff graphs derive only from published measured tier members. An exploration receipt cannot increase redundancy, create a tier handoff, or keep a tier publishable.

## Consequences

- The UI's ordinary tier lists no longer present unmeasured candidates as random peers of scored models.
- A tier whose exact task construct has no anchor may disappear from a new plan. If the remaining map is not publishable under the router contract and minimum tier count, the old map stays live.
- Discovery remains bounded and auditable, but there is no automatic production exploration traffic. A future live exploration cohort needs its own traffic allocation, request isolation, quality promotion threshold, and rollback design.
- Some routers may retain aggregate assignment for role selection, but task tiers do not inherit that aggregate as a substitute floor. Their receipts state the actual floor vector or the missing evidence.

## Alternatives considered

- Appending exploration candidates last was rejected because random selection ignores list order.
- A special exploration tier in the same classifier was rejected because it is still an ordinary random production tier and can become a fallback/default.
- Substituting the aggregate index for a missing task coordinate was rejected because it compares different quantities and defeats the task-construct constraints.
- Removing or banning an unmeasured group was rejected because registration ownership and an operator's leaf route are independent of managed-tier eligibility.

## Verification

The implementation is covered by unit tests for per-tier task vectors, complete-dimension admission, withheld incomplete tiers, exploration receipts without tier membership, no empty-tier seeding, and fallback integrity. Live application is allowed only after the generated plan preserves all required text-tier contracts and `--verify` plus representative requests pass.
