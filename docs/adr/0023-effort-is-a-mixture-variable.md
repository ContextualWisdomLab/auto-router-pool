# ADR 0023 — Effort is a mixture variable, not only a rung choice

- Status: accepted
- Date: 2026-12-28

## Context

Provider reasoning-effort rungs are coarse and differ per model. The
catalogue declares which rungs a model supports (`minimal`, `low`,
`medium`, `high`, `xhigh`, `max`), and the benchmark ladder measures
only some of them per model. On 2026-12-28 the live ladder held `max`
for 58 models, `high` for 44, `xhigh` for 37, `low` for 33, and
`medium` for 31. Adjacent measured rungs can sit far apart in index, so
a tier floor between two rungs forces the whole tier onto the upper
rung at full price. There is no finer provider rung to ask for, and
interpolating an index for an unmeasured rung would fabricate a
measurement.

## Decision

Effort enters the program as a mixture variable. Routing a share of
requests at each adjacent measured rung makes the expected index
continuous:

    minimise   sum(w[r] * run_cost[r])
    s.t.       sum(w[r] * index[r]) >= floor
               sum(w[r]) = 1,  w[r] >= 0

`assign.effort_mixture` solves this programme. The optimum uses at
most two rungs. Every index and price in it is measured; the only new
quantity is the weight, which is a routing share, not a score.

## Consequences

A floor between rungs no longer overshoots to the upper rung for every
request. Tier publication can realise weights as repeated entries or
weighted selection where the router supports it. Until publication
carries weights, the mixture is the measured optimum the tier choice
is compared against, and the overshoot is reported rather than hidden.

## Alternatives

Asking providers for finer rungs is not available: the supported set
is declared per model and already read from the catalogue. A thinking
token budget is continuous on some providers but unmeasured on this
ladder, so pricing it would guess the index curve. Interpolating the
index between rungs makes the same guess. The mixture needs neither.
