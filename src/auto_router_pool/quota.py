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
    used > daily allowance   =>   scarcity = inf   (the bound x = 0)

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
    """One measured quota window: remaining fraction, reset, window length."""

    remaining: float
    reset_at: float | None = None
    window: float | None = None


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
        horizon = float(reading.reset_at) - moment
        if horizon <= 0:
            return None
        window = float(reading.window)
        if window <= 0:
            return None
        elapsed = window - horizon
        used = 1.0 - remaining
        # The daily allowance is a bound, not a price: cumulative use
        # past (days elapsed + 1) daily budgets is out until the next
        # day opens, however the floors are set. A sub-day window's
        # allowance is the whole window, so only zero remaining binds.
        day = 86400.0
        allowance = min(
            1.0, (math.floor(max(elapsed, 0.0) / day) + 1) * day / window)
        if used > allowance + 1e-9:
            return math.inf
        pace = (horizon / window) / remaining * max(1.0, window / day)
        if elapsed > 0 and used > 0:
            # Measured burn over allowed burn. The elapsed share is floored
            # at one percent of the window: a reading taken in the first
            # minutes after a reset divides by a near-zero elapsed time and
            # would ban the model on rounding, while a real drain (68% in
            # 87 minutes of a week) still prices in the hundreds.
            burn = (used / max(elapsed, window / 100.0)) / (remaining / horizon)
            pace = max(pace, burn)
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
