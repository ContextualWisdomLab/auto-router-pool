# ADR 0046: A sub-day quota window gets an allowance bound, not only a price

## Context

On 2027-01-01 Seongho showed the Claude usage screen: the current
session window was 100% used, resetting 23:00 KST, while the weekly
window was 84% used. The s1 quota history agrees: the five-hour
window (18:00-23:00 KST) was 67% used at 20:04, 98% at 20:30 and
100% at 20:50, and the tiers published at 20:37 still placed Claude
Sonnet in most tiers (issue #300).

`quota.py` gave weekly windows an allowance curve and stated that
sub-day windows have no intraday curve; their allowance was the
whole window. A five-hour window therefore only received pace/burn
pricing. A price cannot change membership in a tier only governed
models clear, and when weekly scarcity already saturates the
multiplier cap the five-hour signal is masked in the max over
windows. The result is a mid-window lockout: the subscription is
dead until reset even though the weekly window still has room, and
direct use of the same subscription is locked out with it.

## Decision

- A sub-day window (`window < 86400`) gets an allowance bound in
  `quota.allowance_curve`: cumulative use may not exceed the
  elapsed share of the window plus `SUBDAY_HEADROOM_SECONDS`
  (0.35 hours of sustainable burn, the same headroom constant the
  weekly curve uses, scaled to an hour) divided by the window.
- Past the bound, `quota.scarcity` returns infinity: the same
  `x = 0` row as a measured zero remaining, compiled by the
  existing programs as `quota_exhausted`. No new state, flag or
  filter is added; the bound is a constraint of the same program.
- The bound releases continuously as the elapsed share catches up,
  and reaches the whole window before reset. Quota is paced across
  the window, never confiscated at the end of it.
- Weekly windows keep elastic overshoot pricing (ADR 0033). The
  distinction is the release horizon: a weekly hard block strands
  tiers for up to a day while quota sits unusable, which is why it
  was softened; a sub-day bound strands them for the overshoot
  share of a few hours and preserves the remainder for later in
  the window and for direct use.

## Consequences

At the 20:04 reading (67% used, 41% elapsed, bound 48%) Claude
models leave every tier at the next tick and the partial-fill
allocation serves those tiers with sustainable models; the
remaining 33% of the session window is still there when the bound
catches up around 21:00 and for direct use meanwhile. A window
burning on trajectory is unaffected: pace and burn price it as
before, and a surplus near reset stays usable.

The bound is only as fresh as the tick probe. A drain that crosses
the bound between ticks is caught at the next tick, not instantly;
that lag is the existing tick cadence, unchanged here.
