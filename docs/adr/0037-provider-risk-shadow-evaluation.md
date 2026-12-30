# ADR 0037: Graded provider risk is shadow-evaluated before it allocates

Date: 2026-12-30

## Context

Provider risk is measured from the spend log, not written down. The live
reading is binary: `provider_risk_from_quota` assigns 0.0 to a group named by
a quota-exhaustion failure in the last seven days and no reading to any other
group. The role program uses `1 - score` only as a tie-break inside the cost
optimum, and general tiers exclude 0.0 groups (`risk_cap=0.0`) while security
routers do not.

A graded candidate was proposed: per deployment, failure probability
`(k + alpha) / (n + alpha + beta)` over seven days of attempts `n` and
quota-exhaustion failures `k`, score `1 - mean`. A backtest on s1 SpendLogs
(daily 09:00 KST evaluation points, prior seven days predicting the next 24
hours; fair common sample 2026-12-17 to 2026-12-29, 1,855 deployment-days,
411,373 attempts, 2,212 quota-exhaustion failures, actual failure rate
0.538%) found the graded score ranks risk better than the binary rule
(PR AUC 0.160 against 0.073) and excludes fewer attempts for the same caught
failures (3.71% against 5.85% at 99.37% caught), but its probabilities are
miscalibrated: mean predicted 1.082% against actual 0.538%, about 2.01x
overprediction, with prior strength `alpha + beta` median 1.259. Folding
current exhaustion in as probability 1 made calibration worse (Brier score
0.024004 against 0.011437); deployment-days with no success after the last
quota failure failed at 13.906%, not 100%. The label and attribution data are
also incomplete: 28.76% of future attempts had no `model_id`, and 2,305
failure rows contained "quota" without matching `QUOTA_WORDS`, against 2,390
matched rows.

## Decision

The graded score is shadow-evaluated only. It is computed, recorded, and
reported; it changes no allocation, role tie-break, general-tier exclusion,
or security-router behaviour. The binary reading remains the only live
provider-risk input until a later decision, on shadow evidence, replaces it.

- Per deployment over seven days: attempts, raw quota failures, hourly-capped
  quota failures (at most one per clock hour, so one exhausted window under
  retries is not hundreds of independent failures), last quota failure, last
  success, and current exhaustion as a separate boolean state. Current
  exhaustion is a state, not a probability, and is never folded into the
  score as 0 or 1.
- Failure probability mean and Beta-posterior 95% upper bound are recorded
  with the score. A deployment with no attempts is unmeasured and carries no
  score; absence of evidence is not strength.
- Prior strength is chosen by a nested time split inside the window (first
  five days fit the prior mean, last two days score candidate strengths by
  beta-binomial predictive likelihood), never by beta-binomial maximum
  likelihood alone and never with rows after the evaluation instant.
- Candidate exclusion is recorded in shadow only, judged on the 95% upper
  bound exceeding 0.3%, not on the mean. The 0.3% bound was observed in the
  same backtest that proposed it, so it is a shadow candidate, not an
  operating threshold, until shadow records confirm it.
- Group values are attempt-weighted over the window with that limitation
  recorded; the candidate flag uses any deployment over the bound, because a
  small-share exhausted deployment can hide in a weighted mean.
- Each tick appends one record to `provider-risk-shadow.jsonl` in the state
  directory: evaluation time in KST, window bounds, model version, prior
  method and strength, threshold, deployment and group values, the binary
  rule beside the candidate flag with their difference counts, and label and
  attribution audit counts (missing `model_id`, unmatched quota-word
  failures). No raw error message text is recorded.
- A shadow recording failure is reported in the run summary and never breaks
  the allocation it observes.

## Consequences

The pool keeps allocating on the binary rule while accumulating the evidence
needed to judge the graded score on live traffic: calibration of the upper
bound, candidate-versus-binary exclusion differences, and the size of the
unattributed and unmatched-label residue. Promoting the graded score to an
allocation input requires a new decision that names the shadow evidence, the
exclusion bound, and what happens to the binary rule; this ADR does not
authorize that promotion.
