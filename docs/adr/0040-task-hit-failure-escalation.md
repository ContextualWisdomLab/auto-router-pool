# ADR 0040 — A failed (model, effort) combination promotes one measured band up

Date: 2026-12-31.

## Problem

The complexity router classifies every request by the task's intrinsic
difficulty. It does not ask whether the thread already *hit* the task:
a request that was already routed once and failed comes back as a fresh
classification, so the same (model, reasoning effort) combination is
re-selected, fails again, and the task never reaches a stronger band.
The failure is visible to nobody: the LP's only reliability input was
the measured success rate charged as `run / success`, which prices a
retry as a *re-run on the failed rung itself*. A cheap model sitting
below a dear escalation band therefore looked cheaper than it is.

## Design

Three pieces, each measured, none a constant:

1. **Escalation order (tier granularity for failure).**
   `tiers.ESCALATION_ORDER` fixes the published text-tier order a failed
   request walks: `simple → chat → code_low → code → ops → frontier_low →
   frontier`. A tier is a task kind at an effort band, so promoting one
   step up this order is promoting one measured band up — not a new
   taxonomy. Media tiers (`vision`, `image`, `video`) are separate task
   kinds, not strengths, and never appear in a path.
   `tiers.escalation_path(published, failed)` returns the live
   (published-only) tiers strictly above the failed one; the top of the
   order is the retry cap.

2. **Decision-layer instructions.** `classifier_prompt` now carries an
   escalation clause with explicit criteria:
   - *hit*: the thread already contains an attempt at this task (same
     deliverable, same constraints);
   - *failure*: the previous attempt ended in an error or missed the
     completion condition and the user re-asks; a style complaint is not
     a failure;
   - *promotion*: one tier step per failure, never re-selecting the
     failed (model, effort) combination;
   - *promotion width*: one tier per failure;
   - *retry cap*: 2 same-tier retries, then the top published band; the
     top band failing again stays there.

3. **Failure signal in the LP objective.** `assign.escalation_targets`
   reads the measured ladder and, for every candidate rung, finds the
   cheapest rung that measures strictly above it — every construct
   coordinate at least as strong, at least one stronger by that
   coordinate's own measured resolution (`assign.dimensional_resolution`).
   A rung with nothing above it is its own target. The target's bill is
   passed to the role program as the new `escalation_usd` column, and
   `optimize.Goal.expected()` prices a candidate as

       run + (1 - success) * escalation_target

   instead of `run / success`. The column is the failure signal's path
   into the LP: a group the log measured as failing is charged for the
   *promotion its failures actually buy*, so a reliable rung one band up
   wins on measured money. Without the column the legacy form is kept
   byte for byte.

Every quantity is measured: the promotion step from the ladder, the
resolution from the roster's own adjacent-rung gaps, the failure share
from the spend log. No constant decides which model looks cheap.

## Measurement (unit level, this change)

`tests/test_optimize.py::ExpectedWithEscalationTest` pins the arithmetic:
a rung priced 2.0 USD at a measured 50% success rate with a 8.0 USD
escalation target reads 6.0 USD per answered request, where the legacy
form read 4.0 USD. `EscalationTargetSelectionTest` pins target selection:
the cheapest strictly-above rung wins, an equal rung is not a target,
and a step inside the measured resolution is not "above".

## Live verification

Not yet run. The change lands behind the ordinary refresh: the next
production tick re-solves the roles with the escalation column and
publishes whatever assignment the program returns. Verifying the live
`/model/info` rows after that tick is the remaining operator step.
