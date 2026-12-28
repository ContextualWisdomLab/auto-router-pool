# ADR 0022 — Classifier and default relax to the cheapest sufficient model, never the highest index

- Status: accepted
- Date: 2026-12-28

## Context

The classifier and the default model share one quality floor: the budget
role's measured index. That index is measured at the budget model's best
effort rung. The serving rung used for selection is the lowest rung when
no effort is declared. When every cheap group was blocked on 2026-12-28,
the budget role became `gpt-6.2-sol` at its max rung (index 53.81), and
no available model's serving rung reached that floor. The relaxation
added that day picked the available model with the highest serving
index, which was `gpt-6.3-astra`, the frontier model. Every `auto`
request then paid for a frontier classification, and every request the
classifier could not place defaulted to the frontier model as well.

Classification is a simple task that runs on every request. The default
path is the fallback for unplaced requests. Neither slot may be filled
by ranking quality alone.

## Decision

When the floor is unreachable at serving effort, the relaxed programme
keeps the floor as a capability constraint judged at each model's best
rung and still minimises serving cost. The cheapest model that proves
the floor at any rung serves. When no available model proves the floor
at any rung, the floor is dropped deliberately, the relaxation is
reported, and the cheapest available model serves. Relaxing to the
highest index is prohibited for the classifier and the default model.

## Consequences

With the 2026-12-28 roster, `gpt-6.2-sol` proves the 53.81 floor at its
max rung and is far cheaper than `gpt-6.3-astra`, so it classifies and
defaults until a cheap group returns. The relaxation stays explicit in
the tick report (`relaxed_constraint: quality_floor`).

## Alternatives

Refusing every router was the previous behaviour and left a stale live
configuration serving. Picking the highest serving index restored
service at frontier prices. Lowering the floor by a written-down band
would encode today's prices into policy. Judging capability at the best
rung reuses the same measured floor the budget role already promises.
