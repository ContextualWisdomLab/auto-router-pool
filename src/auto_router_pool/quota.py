"""Remaining subscription quota as a dimension of every allocation program.

A subscription model is not free and it is not priced by the token: it is
priced by the share of a fixed window one run consumes. The pool therefore
receives, per quota-governed model, a measured reading

    remaining   fraction of the window still unused, in [0, 1]
    reset_at    epoch seconds when the window refills
    window      length of the window in seconds

and compiles it into a scarcity multiplier on the model's run cost, plus
one hard bound:

    pace        = (time to reset / window) / remaining
    burn        = (used / elapsed) / (remaining / time to reset)
    scarcity    = max(1, pace * window_days, burn)
    used > allowance curve   =>   scarcity *= exp(2.5 * overshoot)  (soft)

``time to reset / window`` is the share of the window that would still be
unused if consumption had been spread evenly; dividing by what actually
remains compares the sustainable burn rate (``remaining / time to reset``)
with the window's average rate (``1 / window``). ``pace > 1`` means the
quota is being spent faster than the remaining period allows.

Pace is charged in daily budgets, not in window shares. A seven-day
window holds seven daily budgets of 1/7 each, and a run that spends a
share ``x`` of the window spends ``7x`` of today's budget, so the
multiplier is ``pace * window_days`` (``window_days`` floored at 1: a
sub-day window has no daily budget to spread). At the reset itself the
old formula returned exactly 1 -- used 0, pace 1 -- so the frontier
subscription model competed at list price in every tier on the one
morning it had the most to lose, and the week was spent in a day
(2026-12-29). A full window now charges 7, an on-pace window charges 7,
and only a surplus near reset (pace well under 1/7) returns to list
price. The multiplier alone still does not conserve a tier: membership
is allocation under usage-based routing, so ``assign.members`` reserves
a model charged above list price out of any tier two sustainable models
already fill.

Pace alone understates a window that is being drained right now: on
2026-12-29 the ChatGPT Pro window reset and reached 68% used in 87 minutes
of a seven-day window, which pace priced at only about 3x while the measured
burn rate was more than two hundred times the rate the remaining 32% allows
over the 6.9 days left. ``burn`` is that measured rate ratio -- what the
window actually spent per elapsed second over what it may spend per
remaining second -- so a quota draining at its current speed is charged in
proportion to the overshoot, not to the calendar share.

Amendment 2026-12-30 (elastic control): the allowance curve is a
target trajectory, not a cliff. Past it the multiplier grows
exponentially in daily budgets overspent (capped), so allocation
shrinks smoothly and the remainder is spread over the remaining
period; the hard block until tomorrow stranded tiers on stale
configurations while the quota sat unusable. Only measured zero
remaining is ``x = 0``. The forecast behind the curve is a fitted
time series model (``demand.py``: harmonic regression with weekday,
holiday and an EWMA residual level, refit per tick on SpendLogs
hourly tokens, 80% prediction interval) with the fixed profile below
as fallback when a week of hours is unavailable. A scheduled or
probable earlier public reset (``codex_resets.py``, composite of
codex-resets.com and codex-reset.com forecast/status-history) shortens the distribution
period itself through ``effective_horizon``; it is not a relaxation
rule and never lengthens the period.

A price, however large, is not a cap: a model charged 200x still wins
every floor nothing else clears, and between 30-minute ticks it can
spend several daily budgets before the next reading prices it. The
daily allowance is therefore a bound, not a price. On day ``k`` of the
window (counting from the reset) cumulative use may not exceed
``(k + 1) / window_days`` -- 1/7 on the first day of a weekly window,
2/7 by the second -- and past it scarcity is infinite, the same
``x = 0`` bound as a measured zero remaining, until the next day's
allowance opens. That is the statement "a week's quota is not spent in
a day" as a constraint of the program. As ``remaining -> 0`` the
multiplier also grows without bound. A surplus never discounts below
list price, so cheapest-sufficient is preserved.

The daily allowance alone still lets the whole 1/7 go before noon: the
bound opens fully at the day boundary, so a morning drain spends the
budget the evening peak needed. The allowance therefore opens along a
forecast demand curve, not evenly and not all at once. Demand is not
uniform over the clock: measured on s1 SpendLogs for the 28 days ending
2026-12-30 (1,159,768 successful calls, USD 28,483 at list prices), the
hour-of-day spend share in KST peaks at 22:00 (8.4%), 17:00 (7.3%) and
23:00 (6.5%), with a morning shoulder at 09:00-10:00 (6.0% each), and
troughs at 06:00 (1.6%) and 07:00 (2.1%). ``DEMAND_PROFILE_KST`` is that
measured profile. On day ``k`` the cumulative bound is

    used <= (k + min(1, forecast_share + headroom)) / window_days

where ``forecast_share`` is the profile mass between the day's start
clock time and now, and ``headroom`` is 0.35 of a daily budget: the
forecast may be wrong by a third of a day before the bound binds, but
no forecast error lets cumulative use pass the daily cap, because the
curve bound never exceeds it. Inside the bound, spending ahead of the
forecast is priced: the pace multiplier is raised by the ratio of
today's spent share to the forecast share (floored forecast, capped
factor), so a model burning its budget in a trough hour is charged for
the peak hour it is starving, and the charge relaxes as the forecast
catches up.

Amendment 2027-01-01 (sub-day windows): a window shorter than a day
-- Claude's five-hour session window is the measured case -- used to
have no allowance curve at all; its allowance was the whole window,
so only pace/burn pricing applied. On 2027-01-01 the five-hour
window (18:00-23:00 KST) went 67% used at 20:04, 98% at 20:30 and
100% at 20:50 while the weekly window still had 16% left: a
mid-window lockout the weekly curve cannot see, and a price cannot
prevent it in tiers only governed models clear, least of all when
weekly scarcity already saturates the multiplier cap and masks the
sub-day signal in the max over windows. A sub-day window therefore
gets an allowance bound of its own: cumulative use may not exceed
the elapsed share of the window plus a burst headroom of
SUBDAY_HEADROOM_SECONDS of sustainable burn. Past the bound
scarcity is infinite, the same x = 0 row as a measured zero
remaining, until the elapsed share catches up or the window resets.
Unlike the weekly hard block this replaced, the bound releases
continuously within hours, and what it preserves is the remainder
of the window -- for the evening peak and for direct use of the
same subscription -- instead of a lockout until reset. The bound
reaches the whole window before reset, so no quota is confiscated;
it is paced, not withheld. Weekly windows keep elastic pricing.

A governed model with no measurement is never assumed unlimited. It is
charged the largest measured scarcity in the pool; when nothing in the pool
is measured it is ineligible (``None``), because an unmeasured quota passing
as unlimited is exactly how a subscription gets spent blind. A model absent
from the map is not quota-governed at all (metered API pricing already
charges it) and keeps multiplier 1.

A free deployment is quota-governed by its free tier even when no probe can
read the remaining share. On 2026-12-28 a free model with an unmeasured quota
kept multiplier 1, led every fallback list as free, and took every tier while
its measured capacity was a fraction of the classifier demand. Free models
therefore enter the same compilation: an unmeasured free quota is charged
the largest measured scarcity in the pool, and when the caller measured the
demand against the free deployment's bounded capacity, at least that
demand-to-capacity ratio. When neither measurement exists the free model is
ineligible for a priced role rather than assumed unlimited, exactly like an
unmeasured subscription.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class QuotaReading:
    """One measured quota window: remaining fraction, reset, window length.

    ``demand`` is a fitted ``demand.DemandModel`` (or None for the
    fixed profile fallback). ``scheduled_reset_at`` /
    ``reset_probability_24h`` / ``reset_probability_48h`` are the
    composite public reset outlook (``codex_resets``): only an
    explicit scheduled reset shortens the period the remaining quota
    must be distributed over; probabilities are reporting only and
    buy no allocation (ADR 0035).
    """

    remaining: float
    reset_at: float | None = None
    window: float | None = None
    demand: object | None = None
    scheduled_reset_at: float | None = None
    reset_probability_24h: float | None = None
    reset_probability_48h: float | None = None
    # Share of this group's measured consumption that arrived via a
    # fallback path (attempted fallbacks, classifier/health fallback)
    # rather than tier membership. That draw continues even when the
    # group is reserved out of every tier, so the allowance curve
    # reserves capacity for it (see allowance_curve).
    fallback_share: float = 0.0


def effective_horizon(reading: QuotaReading, now: float) -> float | None:
    """Seconds the remaining quota must be distributed over.

    Worst case, not expectation (ADR 0035). The account own reset is
    the distribution period; only an explicit scheduled reset sooner
    than that replaces it. A probable earlier reset never shortens
    the period: with p24 = 0.110 and p48 = 0.209 the expected time
    E[min(T, 7d)] is indeed 5.74 days -- survival (0, 1), (1d, 0.890),
    (2d, 0.791), flat to 7d integrates to 0.945 + 0.841 + 3.955 -- but
    spending as if the period were 5.74 days raises the daily budget
    by 22% on a reset that, on those same numbers, does not arrive
    within 48 hours with probability 79.1%. The expectation is a
    mean over worlds; allocation must survive the world where the
    reset does not come, so the period is the account horizon (the
    worst case, and every quantile of min(T, horizon) up to the
    survival level at the horizon) until a reset is scheduled or
    measured. The probabilities stay on the reading for reporting;
    they buy no allocation.
    """
    if reading.reset_at is None:
        return None
    horizon = float(reading.reset_at) - now
    if horizon <= 0:
        return None
    scheduled = reading.scheduled_reset_at
    if scheduled is not None and now < float(scheduled) < float(reading.reset_at):
        return float(scheduled) - now
    return horizon

# Measured hour-of-day demand profile (KST), s1 SpendLogs, 28 days
# ending 2026-12-30: share of successful-call spend by clock hour.
# Peaks 22:00/17:00/23:00, morning shoulder 09:00-10:00, trough
# 06:00-07:00. Re-measure before trusting it past a season; the bound
# below carries headroom precisely so a stale profile cannot starve a
# legitimate peak, only price and cap a trough-hour drain.
DEMAND_PROFILE_KST = (
    0.0413, 0.0427, 0.0302, 0.0255, 0.0274, 0.0241, 0.0163, 0.0206,
    0.0315, 0.0602, 0.0595, 0.0412, 0.0338, 0.0304, 0.0476, 0.0536,
    0.0520, 0.0734, 0.0512, 0.0229, 0.0316, 0.0344, 0.0838, 0.0649,
)
_KST_OFFSET = 9 * 3600.0
# Forecast error the bound tolerates, as a share of one daily budget.
INTRADAY_HEADROOM = 0.35
# Burst allowance ahead of the elapsed share in a sub-day window, in
# seconds of sustainable burn (0.35 hours): a tick measures, plans and
# publishes over tens of minutes, so the bound tolerates that much
# drain ahead of trajectory before it binds, and no more.
SUBDAY_HEADROOM_SECONDS = INTRADAY_HEADROOM * 3600.0
# The ahead-of-forecast price factor never exceeds this: burn already
# prices a sustained drain, and an unbounded factor would double-count.
INTRADAY_FACTOR_CAP = 8.0
# Spending within this multiple of forecast is on forecast: the
# profile is an average, and pricing every wobble above it would
# charge an even burn for the shape of the day it already follows.
INTRADAY_FORECAST_TOLERANCE = 1.25
# Floor under the prediction-interval opening, as a share of one
# daily budget, so a confident model still tolerates a small spike.
INTRADAY_INTERVAL_FLOOR = 0.10
# Soft overshoot pricing: past the allowance curve the multiplier
# grows exponentially in daily budgets overspent, capped here. The
# group is priced out of every tier sustainable models fill and kept
# only where nothing else clears the floor, spreading what remains
# over the remaining period instead of a hard block until tomorrow.
OVERSHOOT_RATE = 2.5
OVERSHOOT_FACTOR_CAP = 5000.0


def demand_cdf(clock_seconds: float) -> float:
    """Forecast share of a day's demand before a KST clock time.

    Linear inside the hour: the profile is hourly, and a step function
    would open a whole peak hour's allowance at its first minute.
    """
    total = sum(DEMAND_PROFILE_KST)
    clock = float(clock_seconds) % 86400.0
    hour = int(clock // 3600)
    within = (clock - hour * 3600) / 3600.0
    before = sum(DEMAND_PROFILE_KST[:hour])
    return (before + DEMAND_PROFILE_KST[hour] * within) / total


def allowance_curve(reading: QuotaReading | None,
                    now: float | None = None) -> dict | None:
    """The cumulative allowance bound at ``now``, with its forecast.

    ``bound`` is the hard cumulative cap on used share right now: the
    daily cap opened along the forecast demand curve plus headroom.
    ``forecast_share`` is the profile mass elapsed in the current
    allowance day; ``daily_cap`` is where the bound ends the day.
    ``None`` when the reading carries no usable clock.
    """
    if reading is None or reading.reset_at is None or not reading.window:
        return None
    moment = time.time() if now is None else float(now)
    horizon = effective_horizon(reading, moment)
    if horizon is None or horizon <= 0:
        return None
    # Effective distribution period: elapsed is unchanged, the
    # remaining period follows the nearer scheduled/probable reset.
    elapsed = float(reading.window) - (float(reading.reset_at) - moment)
    window = elapsed + horizon
    if window <= 0:
        return None
    day = 86400.0
    if window < day:
        # Sub-day allowance bound: elapsed share plus burst headroom.
        # forecast_share is the elapsed share itself; demand inside
        # a five-hour window is not forecast separately.
        return {"day_index": 0, "daily_budget": 1.0,
                "forecast_share": min(1.0, max(0.0, elapsed / window)),
                "bound": min(1.0, (max(0.0, elapsed)
                                   + SUBDAY_HEADROOM_SECONDS) / window),
                "daily_cap": 1.0}
    day_index = int(math.floor(max(elapsed, 0.0) / day))
    daily_budget = day / window
    day_start = (float(reading.reset_at) - float(reading.window)
                 + day_index * day)
    forecast = None
    if reading.demand is not None:
        try:
            forecast = reading.demand.forecast_share(day_start, moment)
        except Exception:
            forecast = None
    if forecast is not None:
        # Elastic forecast: weekday, holiday, trend and the recent
        # residual level are in the share, and the bound opens along
        # the upper end of the 80% prediction interval plus a small
        # floor, replacing the fixed headroom constant. A day the
        # model reads poorly opens softer than a day it reads well.
        share = forecast["share"]
        opened = min(1.0, forecast["upper"] + INTRADAY_INTERVAL_FLOOR)
        interval = (forecast["lower"], forecast["upper"])
    else:
        share = (demand_cdf(moment + _KST_OFFSET)
                 - demand_cdf(day_start + _KST_OFFSET)) % 1.0
        # At the exact day boundary the modulo reads 0 while a full
        # day of profile has elapsed; the day index already advanced,
        # so 0 is the new day's share and is correct.
        opened = min(1.0, share + INTRADAY_HEADROOM)
        interval = None
    # Fallback capacity reserve: the share of consumption that
    # arrives via fallback paths is not controlled by tier
    # membership, so the curve sets aside the expected fallback draw
    # for the rest of the day before tier allocation may spend.
    # Without this, reserving a group out of every tier still lets
    # classifier/health fallback and fallback chains drain the quota
    # the cap was protecting (2026-12-30: gpt-6.3-astra fallback
    # share about 17% of tokens over 7 days).
    fallback_share = min(0.9, max(0.0, float(reading.fallback_share or 0.0)))
    reserve = fallback_share * daily_budget * (1.0 - share)
    bound = min(1.0, (day_index + opened) * daily_budget)
    bound = max(day_index * daily_budget, bound - reserve)
    return {
        "day_index": day_index,
        "daily_budget": daily_budget,
        "forecast_share": share,
        "forecast_interval": interval,
        "fallback_share": fallback_share,
        "fallback_reserve": reserve,
        "bound": bound,
        "daily_cap": min(1.0, (day_index + 1) * daily_budget),
    }


def scarcity(reading: QuotaReading | None, now: float | None = None) -> float | None:
    """Pace-adjusted cost multiplier for one reading; ``None`` is unmeasured.

    A reading whose reset already passed is stale, not a full window: the
    probe must re-measure before the model is charged as plentiful.
    """
    if reading is None:
        return None
    remaining = reading.remaining
    if not isinstance(remaining, (int, float)) or isinstance(remaining, bool):
        return None
    remaining = float(remaining)
    if not math.isfinite(remaining) or remaining < 0.0 or remaining > 1.0:
        return None
    if remaining == 0.0:
        return math.inf
    moment = time.time() if now is None else float(now)
    if reading.reset_at is not None and reading.window:
        horizon = effective_horizon(reading, moment)
        if horizon is None or horizon <= 0:
            return None
        # The distribution period is elapsed plus the effective
        # horizon: a scheduled or probable earlier reset shortens
        # both, so daily budgets and pace follow the nearer reset.
        window = float(reading.window) - (
            float(reading.reset_at) - moment - horizon)
        if window <= 0:
            return None
        elapsed = window - horizon
        used = 1.0 - remaining
        # The allowance is a bound, not a price: cumulative use past
        # the curve is out until the curve catches up, however the
        # floors are set. Weekly windows price the overshoot
        # elastically (below); a sub-day window binds hard, because
        # its bound releases within hours and a finite price cannot
        # stop a mid-window lockout in a tier nothing else clears.
        day = 86400.0
        # The allowance opens along the forecast demand curve: the
        # bound is the daily cap scaled by the profile mass elapsed
        # today plus headroom, never above the daily cap itself, so a
        # wrong forecast cannot spend tomorrow's budget today.
        curve = allowance_curve(reading, now=moment)
        allowance = curve["bound"] if curve else min(
            1.0, (math.floor(max(elapsed, 0.0) / day) + 1) * day / window)
        if used > allowance + 1e-9 and window < day:
            return math.inf
        overshoot_factor = 1.0
        if used > allowance + 1e-9 and window >= day:
            # Elastic control past the curve: no hard block. The price
            # rises exponentially with daily budgets overspent, so
            # allocation shrinks smoothly and what remains is spread
            # over the remaining period; only a measured zero
            # remaining is x = 0.
            overshoot = (used - allowance) / (day / window)
            overshoot_factor = min(
                math.exp(OVERSHOOT_RATE * overshoot),
                OVERSHOOT_FACTOR_CAP)
        pace = (horizon / window) / remaining * max(1.0, window / day)
        if curve and window >= day:
            # Ahead of forecast is priced, not only capped: today's
            # spent share over the forecast share raises the multiplier
            # until the peak the budget was saved for arrives. The
            # forecast floor keeps the first minutes of a day, when
            # the profile mass is near zero, from pricing rounding.
            spent_today = max(
                0.0, used - curve["day_index"] * curve["daily_budget"])
            spent_share = spent_today / curve["daily_budget"]
            ratio = spent_share / max(curve["forecast_share"], 0.05)
            pace *= min(max(ratio / INTRADAY_FORECAST_TOLERANCE, 1.0),
                        INTRADAY_FACTOR_CAP)
        if elapsed > 0 and used > 0:
            # Measured burn over allowed burn. The elapsed share is floored
            # at one percent of the window: a reading taken in the first
            # minutes after a reset divides by a near-zero elapsed time and
            # would ban the model on rounding, while a real drain (68% in
            # 87 minutes of a week) still prices in the hundreds.
            burn = (used / max(elapsed, window / 100.0)) / (remaining / horizon)
            pace = max(pace, burn)
        pace = min(pace * overshoot_factor, 100000.0)
    else:
        # No clock: the remaining share alone bounds the pace from below.
        pace = 1.0 / remaining
    return max(1.0, pace)


def scarcity_map(readings: dict, now: float | None = None) -> dict:
    """``{model: multiplier | None}`` for every quota-governed model.

    Unmeasured governed models inherit the largest measured scarcity; with
    no measured model at all they stay ``None`` (ineligible), never 1.
    An infinite scarcity (measured zero remaining) stays infinite here and
    is compiled to a ban by the programs, since an infinite coefficient is
    not a linear program.
    """
    measured = {}
    for name, reading in (readings or {}).items():
        value = scarcity(reading, now=now)
        if value is not None:
            measured[name] = value
    return compile_scarcity(measured, (readings or {}).keys())


def compile_scarcity(measured: dict, governed, free=(),
                     demand_ratios: dict | None = None) -> dict:
    """Apply the unmeasured rule to already-compiled multipliers.

    ``measured`` maps a governed model to its scarcity; every name in
    ``governed`` appears in the result, unmeasured ones at the largest
    measured scarcity, or ``None`` when nothing was measured. ``free`` names
    free-tier models whose quota no probe measured: they are governed by
    that unmeasured quota and take the same fallback, raised to their
    measured demand-to-capacity ratio when the caller supplied one. A free
    model that already has a measured scarcity keeps it.
    """
    finite = [value for value in measured.values() if math.isfinite(value)]
    fallback = max(finite) if finite else None
    out = {name: measured.get(name, fallback) for name in governed}
    for name in free or ():
        if name in measured:
            out[name] = measured[name]
            continue
        ratio = (demand_ratios or {}).get(name)
        candidates = [value for value in (fallback, ratio)
                      if isinstance(value, (int, float))
                      and not isinstance(value, bool)
                      and math.isfinite(float(value))]
        out[name] = max(candidates) if candidates else None
    return out
