# 0035. The reset horizon is the worst case, not the expectation

Date: 2026-12-30

## Context

ADR 0033 shortened the quota distribution period to the expected
time to reset, E[min(T, horizon)], from the composite public reset
outlook. At p24 = 11.0% and p48 = 20.9% over a 7.0-day account
window the arithmetic is correct: survival through (0, 1),
(1d, 0.890), (2d, 0.791), then flat to 7d integrates to
0.945 + 0.841 + 3.955 = 5.74 days.

The concept is wrong. Distributing the remaining quota over
5.74 days instead of 7.0 raises the daily budget by 22%, on a reset
that does not arrive within 48 hours with probability 79.1% on the
same numbers. If the reset does not come, the quota is exhausted
before the account window ends and every tier the allowance was
protecting is stranded. An expectation is a mean over worlds;
allocation is spent in one world, and it must survive the world
where the reset does not come. "It will probably reset in five
days, so allocate more" is exactly the failure shape.

## Decision

`quota.effective_horizon` returns the account horizon -- the worst
case, and every quantile of min(T, horizon) up to the survival
level at the horizon -- unless an explicit scheduled reset sooner
than the account reset is announced, in which case that scheduled
time is the period. Reset probabilities remain on the reading for
reporting and buy no allocation. A passed scheduled time still
does not imply completion.

## Consequences

The sustainable burn rate no longer rises on a forecast. When a
public reset actually happens, the next quota reading measures the
refilled window and allocation follows the measurement, one tick
later, instead of spending the refill in advance at 79% risk.
