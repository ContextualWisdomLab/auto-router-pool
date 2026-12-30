"""Elastic demand forecast for the intraday quota allowance.

The fixed hour-of-day profile (ADR 0032) cannot react when today is not
an average day: it has no weekday, no holiday, no trend and no memory
of the last few hours. This module replaces it with a small time
series model fitted per tick on the gateway's own SpendLogs:

    log(normalised hourly tokens) ~ trend
        + Fourier(24h, K=4)          intraday shape
        + weekday dummies            weekly shape
        + holiday dummy              Korean public holidays
        + weekend-evening term
        + EWMA level of the last 24h residuals, decaying over 6h

Normalising by each calendar day's total makes the target the
within-day demand share, which is what the allowance curve distributes;
absolute spend level is model-mix noise (daily totals on s1 ranged
from USD 49 to USD 4,988 in the 28 days ending 2026-12-30 while the
share shape stayed comparatively stable). Ridge regression on 18
features over ~700 hourly points is the whole model: no new
dependency, closed form, refit in milliseconds each tick.

Why not a heavier model: measured on s1 SpendLogs (35 days, hourly
tokens), a 7-day holdout share MAE was 0.0256 for this model against
0.0289 for the fixed hour-of-day profile, and 0.0323 against 0.0351
on a 3-day holdout -- an 8-11% improvement from weekday/holiday/level
terms. The residual sigma is about 1.1 in log space: hourly demand is
dominated by individual long agent runs, so a gradient-boosted or
neural model would mostly fit that noise on 700 points. The honest
gain is elasticity (today's level, weekday, holiday) and a prediction
interval, not point accuracy. The interval is therefore part of the
output: the allowance opens along the upper end of an 80% interval
instead of a fixed headroom constant, so a day the model is unsure
about is priced softer than a day it reads well.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

KST = timezone(timedelta(hours=9))

# Korean public holidays, feature use only: a wrong or missing
# substitute-holiday entry moves one dummy on one day, and the
# prediction interval absorbs it. Extend yearly.
KR_HOLIDAYS = frozenset({
    "2026-01-01", "2026-02-16", "2026-02-17", "2026-02-18",
    "2026-03-01", "2026-03-02", "2026-05-05", "2026-05-24",
    "2026-05-25", "2026-06-06", "2026-08-15", "2026-08-17",
    "2026-09-24", "2026-09-25", "2026-09-26", "2026-10-03",
    "2026-10-05", "2026-10-09", "2026-12-25",
    "2027-01-01", "2027-02-05", "2027-02-06", "2027-02-07",
    "2027-02-08", "2027-03-01", "2027-05-05", "2027-05-13",
    "2027-06-06", "2027-08-15", "2027-08-16", "2027-09-14",
    "2027-09-15", "2027-09-16", "2027-10-03", "2027-10-04",
    "2027-10-09", "2027-12-25",
})

_RIDGE = 3.0
_CLIP = 2.0          # winsorise log share: one run is not a regime
_LEVEL_ALPHA = 0.15  # EWMA weight per hour on residuals
_LEVEL_CAP = 0.4     # log units; the level nudges, never replaces
_LEVEL_DECAY_HOURS = 6.0
_Z80 = 1.2816


def _features(moment: datetime, origin: datetime) -> list[float]:
    hour = moment.hour + moment.minute / 60.0
    out = [1.0, (moment - origin).total_seconds() / (7 * 86400.0)]
    for k in (1, 2, 3, 4):
        out.append(math.sin(2 * math.pi * k * hour / 24.0))
        out.append(math.cos(2 * math.pi * k * hour / 24.0))
    for weekday in range(1, 7):
        out.append(1.0 if moment.weekday() == weekday else 0.0)
    out.append(1.0 if moment.strftime("%Y-%m-%d") in KR_HOLIDAYS else 0.0)
    out.append(1.0 if moment.weekday() >= 5 and 18 <= moment.hour <= 23
               else 0.0)
    return out


def _solve(matrix: list[list[float]], vector: list[float]) -> list[float]:
    n = len(vector)
    rows = [row[:] + [vector[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(rows[r][col]))
        rows[col], rows[pivot] = rows[pivot], rows[col]
        scale = rows[col][col]
        if abs(scale) < 1e-12:
            continue
        for r in range(n):
            if r != col and rows[r][col]:
                factor = rows[r][col] / scale
                for j in range(col, n + 1):
                    rows[r][j] -= factor * rows[col][j]
    return [rows[i][n] / rows[i][i] if abs(rows[i][i]) > 1e-12 else 0.0
            for i in range(n)]


@dataclass(frozen=True)
class DemandModel:
    """Fitted harmonic regression with an EWMA residual level."""

    beta: tuple
    origin: datetime
    sigma: float        # residual std-dev in log space, last 14 days
    level: float        # EWMA of the last 24h residuals, capped
    points: int
    trained_until: float  # epoch seconds of the last training hour

    def _rate(self, moment: datetime, now: datetime) -> float:
        """Predicted normalised demand rate at ``moment``.

        The recent level applies at full strength now and decays over
        the next hours: a hot morning raises the near-term forecast
        (so the elapsed share reads smaller and the allowance opens
        slower), without pretending the whole day is hot.
        """
        base = sum(f * b for f, b in zip(_features(moment, self.origin),
                                         self.beta))
        ahead = max(0.0, (moment - now).total_seconds() / 3600.0)
        level = self.level * math.exp(-ahead / _LEVEL_DECAY_HOURS)
        return max(0.001, math.exp(base + level) - 0.02)

    def forecast_share(self, day_start: float, now: float) -> dict:
        """Elapsed demand share of the allowance day, with interval.

        Integrates the predicted rate over ``[day_start, day_start +
        86400)`` in quarter hours. ``share`` is the elapsed fraction;
        ``lower``/``upper`` are the 80% prediction interval for that
        fraction, from the residual sigma applied to the elapsed mass
        against the remaining mass.
        """
        start = datetime.fromtimestamp(day_start, tz=KST)
        moment = datetime.fromtimestamp(now, tz=KST)
        step = timedelta(minutes=15)
        elapsed = total = 0.0
        cursor = start
        end = start + timedelta(days=1)
        while cursor < end:
            rate = self._rate(cursor + step / 2, moment)
            total += rate
            if cursor + step <= moment:
                elapsed += rate
            elif cursor < moment:
                elapsed += rate * (moment - cursor) / step
            cursor += step
        if total <= 0:
            return {"share": 0.0, "lower": 0.0, "upper": 0.0,
                    "sigma": self.sigma, "level": self.level}
        share = min(1.0, max(0.0, elapsed / total))
        spread = math.exp(_Z80 * self.sigma)
        upper = share * spread / (share * spread + (1.0 - share)) \
            if share > 0 else 0.0
        lower = share / (share + (1.0 - share) * spread) \
            if share < 1 else 1.0
        return {"share": share, "lower": lower, "upper": upper,
                "sigma": self.sigma, "level": self.level}


def fit_demand(points) -> DemandModel | None:
    """Fit on ``[(epoch_seconds, tokens), ...]`` hourly observations.

    ``None`` when there is not at least a week of usable hours: the
    caller falls back to the fixed profile rather than trusting a
    model fitted on noise. Days whose total is under a fifth of the
    median day are dropped (gateway down, partial first/last day):
    their shares are not demand shape.
    """
    hourly: dict[datetime, float] = {}
    for epoch, tokens in points or ():
        try:
            moment = datetime.fromtimestamp(float(epoch), tz=KST)
            value = float(tokens)
        except (TypeError, ValueError, OverflowError, OSError):
            continue
        if not math.isfinite(value) or value < 0:
            continue
        bucket = moment.replace(minute=0, second=0, microsecond=0)
        hourly[bucket] = hourly.get(bucket, 0.0) + value
    if len(hourly) < 168:
        return None
    daily: dict = {}
    for moment, value in hourly.items():
        daily[moment.date()] = daily.get(moment.date(), 0.0) + value
    totals = sorted(daily.values())
    median = totals[len(totals) // 2]
    if median <= 0:
        return None
    series = sorted(
        (moment, value / daily[moment.date()] * 24.0)
        for moment, value in hourly.items()
        if daily[moment.date()] >= 0.2 * median)
    if len(series) < 168:
        return None
    origin = series[0][0]
    design = [_features(moment, origin) for moment, _ in series]
    target = [max(-_CLIP, min(_CLIP, math.log(value + 0.02)))
              for _, value in series]
    width = len(design[0])
    matrix = [[sum(design[r][i] * design[r][j] for r in range(len(design)))
               + (_RIDGE if i == j and i > 0 else 0.0)
               for j in range(width)] for i in range(width)]
    vector = [sum(design[r][i] * target[r] for r in range(len(design)))
              for i in range(width)]
    beta = _solve(matrix, vector)
    residuals = [target[r] - sum(design[r][i] * beta[i] for i in range(width))
                 for r in range(len(design))]
    recent = residuals[-336:]
    sigma = math.sqrt(sum(r * r for r in recent) / len(recent))
    level = 0.0
    for residual in residuals[-24:]:
        level = (1 - _LEVEL_ALPHA) * level + _LEVEL_ALPHA * residual
    level = max(-_LEVEL_CAP, min(_LEVEL_CAP, level))
    return DemandModel(
        beta=tuple(beta), origin=origin, sigma=sigma, level=level,
        points=len(series), trained_until=series[-1][0].timestamp())
