# 0033. Elastic quota control: fitted demand forecast, soft overshoot, composite reset horizon

Date: 2026-12-30

## Context

ADR 0032 opened the daily quota allowance along a fixed hour-of-day
profile measured over 28 days, with a fixed 0.35 headroom and a hard
block past the curve. On 2026-12-30 the Codex Pro window reset at
10:38 KST, reached 16% used by 13:46 KST against a 14.28% daily cap,
and the group was blocked outright: tiers that had published with GPT
members were refused or left stale, while the quota sat unusable
until the next day. Three defects: the profile cannot react when
today is not an average day (no weekday, no holiday, no recent
level); a fixed headroom cannot express how unsure the forecast is;
and a cliff-edge block is the wrong control shape for a resource
that should be spread over the remaining period.

Separately, public reset announcements mean the account's own reset
is not always the horizon: OpenAI sometimes resets Codex windows
early (the 2026-12-29/30 early resets). Three public API reads track this:
codex-resets.com (`GET /api/v1/status`: explicit `scheduled_reset`,
AI-classified `active_watch`), codex-reset.com
(`GET /api/forecast`: 24h/48h reset probabilities) and
codex-reset.com (`GET /api/status-history`: Codex incidents and
resets explicitly linked to outages). Data from Codex
Resets (https://codex-resets.com); Data: codex-reset.com
(https://codex-reset.com/).

## Decision

1. **Fitted demand model** (`demand.py`). Per tick, hourly success
   tokens from SpendLogs (35 days, aggregated in PostgreSQL) are
   normalised by calendar-day totals and fitted by ridge regression:
   log share ~ trend + Fourier(24h, K=4) + weekday dummies + Korean
   holiday dummy + weekend-evening term, plus an EWMA level of the
   last 24h residuals decaying over 6 hours. The allowance curve
   opens along the upper end of the 80% prediction interval plus a
   0.10 floor, replacing the fixed headroom. Under a week of usable
   hours the fixed profile remains the fallback.

   Model size is justified by measurement, not taste: on s1
   SpendLogs hourly tokens, 7-day holdout share MAE was 0.0256 for
   this model against 0.0289 for the fixed profile (3-day: 0.0323
   against 0.0351), an 8-11% gain from weekday, holiday and level
   terms. Residual sigma is about 1.1 in log space because hourly
   demand is dominated by individual long agent runs; on ~700 points
   a heavier model would fit that noise. The gain is elasticity and
   an interval, not point accuracy.

2. **Soft overshoot** (`quota.scarcity`). Past the allowance curve
   the multiplier grows as `exp(2.5 * daily budgets overspent)`,
   capped, instead of `inf`. Allocation shrinks smoothly to tiers
   nothing else fills and the remainder spreads over the remaining
   period. Only measured zero remaining is `x = 0`.

3. **Composite reset horizon** (`codex_resets.py`,
   `quota.effective_horizon`). Both APIs are read each tick and
   composited, not substituted: an explicit scheduled regular reset
   sets the horizon directly; otherwise the watch probability and
   the 24h/48h forecast, which estimate the same event from
   overlapping evidence, are averaged and the expected time to
   reset E[min(T, horizon)] integrates the survival curve. This is
   not a relaxation rule: a nearer reset shortens the distribution
   period, so the sustainable burn rate rises through the same pace
   arithmetic. The outlook never lengthens the period, a passed
   `scheduled_for` does not imply completion, banked credits do not
   move the window, and any API failing leaves the others; all
   failing leaves the account horizon unchanged. Claude windows get
   the same treatment from clauderesets.com (Data from Claude Resets,
   https://clauderesets.com/): its API publishes no forecast, so an
   announced future reset sets the horizon and otherwise the
   empirical cadence of past usage resets in feed.json gives the
   conditional 24h/48h probability; redeemable credit offers never
   shorten the horizon, and an age beyond every observed interval
   (116 days on 2026-12-30, longest gap 47.6) is unmeasured, not
   extrapolated.

## Consequences

At the 2026-12-30 state (16% used, daily cap 14.28%) the group is
priced steeply instead of blocked, and the price relaxes as the
evening peak arrives and as tomorrow's allowance opens. A hot
morning raises the near-term forecast level, so the elapsed share
reads smaller and the curve opens slower. The composite outlook at
implementation time read 11% (24h) / 21% (48h) from codex-reset.com
with no scheduled reset or watch from codex-resets.com, shortening
the expected horizon from 7.0 to about 5.6 days. External API reads
are three small GETs per 30-minute tick, inside both sources' polling
terms, with attribution recorded here and in `codex_resets.py`.

Fallback capacity is reserved in the curve, not only priced in
tiers: each governed group's measured fallback token share over
7 days (attempted fallbacks or a fallback routing cause in
SpendLogs; gpt-6.3-astra about 17% on 2026-12-30, gpt-6.1-terra
about 93%) sets aside the expected fallback draw for the rest of
the day inside `allowance_curve`, because classifier/health
fallback and fallback chains drain quota even when the group is
reserved out of every tier.
