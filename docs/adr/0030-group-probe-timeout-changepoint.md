# ADR 0030 — Group probe timeout 75 s, changepoint check

Date: 2026-12-29. `GROUP_PROBE_TIMEOUT = 75` was set in #227 from the knee
of cumulative determinations (of 28 groups recorded unreachable at 30 s,
re-probed with a 120 s cap: 8 determined by 45 s, 9 by 60 s, 14 by 75 s,
14 by 90 s, 14 by 120 s; 14 right-censored at 120 s). The operator asked
for a changepoint analysis instead of eyeballing the knee. This records it.
Raw re-measurement: `~/.config/agent-gateway/probe-changepoint-20261229.json`
on s1.

## The determination process is a mixture, so one hazard changepoint is the
## wrong estimand

Re-probing the same 28 groups at 17:05 KST (terminal fallback had changed
from k-exaone to k-exaone_v2.5 in between) gave determinations at 0.5, 0.5,
1.3, 61.9 and 77.6 s, with 23 right-censored at 120 s. A piecewise-constant
hazard model with one changepoint and censoring in the likelihood puts the
changepoint at 1.5 s (LR 19.1 against constant hazard; bootstrap median
1.5 s, 97.5th percentile 61.5 s). That is the fast/slow mixture split —
fast responders, then a retry cluster around 62-78 s, then hangers — not
the timeout knee. Cutting at that changepoint would discard exactly the
retry-cluster verdicts the longer timeout exists to collect. A two-
changepoint hazard fit finds 1.5 s and 61.5 s (retry-cluster onset); past
77.6 s there were 0 events in 968 subject-seconds of exposure.

Ignoring censoring distorts this badly: dropping the censored groups
inflates the tail hazard about twenty-fold (0.0146/s against 0.0007/s),
and counting censored groups as events at the cap puts a spurious
changepoint at 119 s.

## Changepoint in determination intensity

The timeout question is where the determination rate over clock time drops,
so the changepoint was also fit as a Poisson intensity change on binned
determination counts (bins 0-45, 45-60, 60-75, 75-90, 90-120 s):

| Sample | Bins | Censored | Changepoint | LR vs constant |
| --- | --- | --- | --- | --- |
| Original (#227) | 8, 1, 5, 0, 0 | 14 | 75 s | 13.2 |
| Re-measurement | 3, 0, 1, 1, 0 | 23 | 90 s | 2.9 |
| Pooled | 11, 1, 6, 1, 0 | 37 | 75 s | 11.1 |

Pooled log-likelihood at 75 s is -48.49 against -48.55 at 90 s, a near tie;
subject bootstrap (5,000 resamples) puts the changepoint at 75 s in 55% and
90 s in 42% of resamples. Marginal determinations pooled: 60 to 75 s adds
6 of 56 probes, 75 to 90 s adds 1, 90 to 120 s adds 0. Pooled tail hazard
past 75 s is 1 event in about 1,707 subject-seconds (0.00059/s), so a group
undetermined at 75 s has about a 0.9% chance of determining in the next
15 s. 18 of the 19 groups that ever determined did so by 75 s.

## Decision

Keep 75 s. It is the pooled intensity changepoint and the original
sample's changepoint; the re-measurement alone prefers 90 s on five events
(LR 2.9) taken while the fallback terminal itself was rate-limited, which
is not enough to move it. Limits: the original sample survives only as
binned counts, both samples are small, conditions differed between them,
and the intensity model does not deplete the risk set the way the hazard
model does. Revisit if a tick's probe phase regularly ends with
determinations arriving just past the cap.
