# ADR 0025 — Remaining quota is a dimension of the program

- Status: accepted
- Date: 2026-12-28

## Context

The ChatGPT Pro subscription behind the Codex OAuth deployments reached
96% of its window with 6.6 days left until reset, because every allocation
program priced those models at list price (or free) and knew nothing about
the remaining quota. The existing quota evidence was binary and late:
`provider_risk_from_quota` marks a group weak only after spend-log failures
name an exhausted cap, and `oauth_exhausted_deployment_ids` bars a group
only at zero. Between plentiful and dead there was no dimension, so the
frontier model kept winning roles, tiers, the classifier and the default
until the window was spent.

## Decision

Remaining quota enters every allocation program as a measured dimension
(`quota.py`), not as a filter:

    pace     = (time to reset / window) / remaining
    scarcity = max(1, pace)
    objective coefficient = expected USD * scarcity

`time to reset / window` is the share that would remain under even
spending; dividing by what actually remains compares the sustainable burn
rate with the window average. Pace above 1 means the quota drains faster
than the remaining period allows, so conservation starts now. As remaining
approaches zero the multiplier grows without bound (measured zero is the
bound `x = 0`), and a surplus never discounts below list price, so
cheapest-sufficient, the floor-near minimum cost, and the adjacent-rung
effort mixture (one multiplier per model, identical across its rungs) are
unchanged.

The reading comes from the live OAuth probe already run each tick
(`probe_cliproxy_oauth_quotas`): Codex `used_percent`/`reset_at`/
`limit_window_seconds` per window, Claude window utilization and
`resets_at`. `cli.quota_scarcity` maps governed groups (live CLIProxy
deployments whose upstream owner is a subscription provider) to the best
account's tightest window. The multiplier is charged in `assign.roles`,
tier membership and fallback order (`members`, `place`, `grow`,
`relax_members`, `_cheap_first`), the classifier, the default and micro.
Each tick reports `quota_scarcity` per governed group.

A governed model with no measurement is never assumed unlimited: it is
charged the largest measured scarcity in the pool, and when nothing is
measured it is ineligible (`quota_unmeasured`). A provider with no account
governs nothing; a model no quota governs keeps multiplier 1 because
metered pricing already charges it. A reading whose reset already passed
is stale and unmeasured, not a full window.

## Consequences

A draining subscription model is reserved for the roles only it can fill
and priced out of high-volume roles, the classifier, the default and the
head of fallback lists, in proportion to how fast it is draining relative
to its reset. When the window refills, the measured pace returns to 1 and
the model competes at list price again with no operator action.

## Amendment 2026-12-29 — measured burn rate

Pace alone priced a window draining right now at the calendar share.
The Pro window reset and reached 68% used in 87 minutes of a
seven-day window: pace about 3x, measured burn more than 200x the
rate the remaining 32% allows over 6.9 days. Scarcity is now
`max(1, pace, burn)` with
`burn = (used / elapsed) / (remaining / time to reset)`, the elapsed
share floored at one percent of the window so a reading in the first
minutes after a reset does not ban a model on rounding. See ADR 0027.

## Amendment 2026-12-30 — the daily allowance is a bound, and membership is allocation

The burn amendment priced a draining window correctly and still lost
the week in a day, for three measured reasons. First, at the reset the
formula returned exactly 1 (used 0, pace 1), so the frontier
subscription model competed at list price in every tier on the morning
it had the most to lose. Second, a finite multiplier is a price the
solver may still pay: charged 200x, a model still wins every floor
nothing else clears, and between 30-minute ticks it spends several
daily budgets before the next reading prices it. Third, tier
membership admitted every model clearing the floor whatever its
scarcity; scarcity only ordered the fallback list, while LiteLLM's
usage-based routing shares a tier's traffic among its deployments, so
membership itself was the allocation and ordering conserved nothing.

Pace is now charged in daily budgets: `scarcity = max(1, pace *
window_days, burn)`, `window_days` floored at 1. A run spending a
share `x` of a seven-day window spends `7x` of today's 1/7 budget, so
a full window and an on-pace window both charge 7, and only a surplus
near reset returns to list price. Cumulative use past the daily
allowance -- `(days elapsed + 1) / window_days`, 1/7 on day one, 2/7
by day two -- is infinite scarcity, the bound `x = 0`, until the next
day's allowance opens. And a model charged above list price is
reserved out of any tier two sustainable models already fill
(`assign._reserve_scarce`, reported as `quota_pace_reserved`, applied
in `members` and again in `grow`); below that count it is kept,
because reservation must not empty a tier or strip its fallback. The
subscription model therefore serves the tiers only it can fill, at a
daily rate the allowance bounds, instead of every tier at list price
until the window is gone.
