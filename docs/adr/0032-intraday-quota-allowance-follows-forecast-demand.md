# 0032. The intraday quota allowance follows forecast demand

Date: 2026-12-30

## Context

ADR 0025 and its 2026-12-30 amendment made the daily allowance a hard
bound: on day k of a weekly window cumulative use may not exceed
(k + 1) / 7, and scarcity charges pace times window_days and the
measured burn. The bound still opens in full at the day boundary.
The whole 1/7 daily budget (14.28% of the Codex Pro window) can
therefore be spent in the first morning hours, before the evening
demand it was saved for, and the price only reacts after the burn is
measured. On 2026-12-30 the window reset at 10:38 KST and reached
3% used within about three hours, against a forecast share of about
12% of one daily budget by then.

Demand over the clock is not uniform. Measured on s1 SpendLogs for
the 28 days ending 2026-12-30 (1,159,768 successful calls, USD
28,483 at list prices), hour-of-day spend share in KST peaks at
22:00 (8.4%), 17:00 (7.3%) and 23:00 (6.5%), has a morning shoulder
at 09:00-10:00 (6.0% each), and troughs at 06:00 (1.6%) and 07:00
(2.1%). An even distribution would under-serve the peak by design;
the full-at-boundary distribution starves it by accident.

## Decision

The daily allowance opens along the forecast demand curve
(`quota.allowance_curve`). `DEMAND_PROFILE_KST` is the measured
hourly profile. On day k the cumulative bound is

    used <= (k + min(1, forecast_share + 0.35)) / window_days

where `forecast_share` is the profile mass between the allowance
day's start clock time and now (KST), interpolated inside the hour,
and 0.35 of a daily budget is headroom for forecast error. The bound
is capped by the daily allowance, so no forecast error, stale
profile or demand spike lets cumulative use pass (k + 1) / window_days:
the curve distributes the cap, it never raises it.

Inside the bound, spending ahead of forecast is priced. The pace
multiplier is raised by today's spent share over the forecast share
(forecast floored at 0.05, factor capped at 8), so a trough-hour
drain is charged for the peak hour it starves and the charge relaxes
as the forecast catches up. Burn and the daily cap keep their
existing meanings. Sub-day windows have no intraday curve.

## Consequences

At the 2026-12-30 reset (10:38 KST) the bound opens at 5.0% of the
window, reaches 6.7% by 13:38, 11.0% by 19:38 and 12.8% by the
22:38 peak, against a daily cap of 14.28%. The observed 3% used in
the morning prices at about 30x scarcity instead of about 7x, and
relaxes to about 7x by the peak if no more is spent. A legitimate
early spike can pull forward at most the headroom plus the forecast
mass; past that the group waits for the curve, exactly as it waits
for the next day past the daily cap. The profile is a measurement
with a date: re-measure it from SpendLogs before trusting it past a
season, and never replace it with a uniform profile.
