# ADR 0048 — A failed (model, effort) combination promotes one measured band up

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
   - *retry cap*: the top published tier. A failure there holds the
     request on that tier; nothing above it is invented.  The prompt
     clause is the decision-layer instruction, not runtime enforcement:
     the only failure signal this change implements is the LP's pricing
     of the promotion band (`escalation_targets`). No request-path
     recording or propagation of failed (model, effort) combinations
     exists yet, so the exclusion is advisory at the decision layer and
     priced at the LP; a later change may enforce it at the request path.
   Scope note: `tiers.contract()` builds one static prompt per router and
   therefore never passes the per-request `failed` argument — the
   `failed`-aware hold branches of `classifier_prompt` serve callers that
   build a per-request prompt with a known failed tier, and the static
   contract carries the promotion/hold rule in prose instead.

3. **Failure signal in the LP objective.** `assign.escalation_targets`
   reads the measured ladder and, for every candidate rung, finds the
   cheapest rung that measures strictly above it — every construct
   coordinate at least as strong, at least one stronger by that
   coordinate's own measured resolution (`assign.dimensional_resolution`).
   A rung with nothing above it holds the `None` self-retry marker. The
   column is passed to the role program as `escalation_usd`, and
   `optimize.Goal.expected()` prices a candidate as

       run + (1 - success) * escalation_target

   instead of `run / success`. The column is the failure signal's path
   into the LP: a group the log measured as failing is charged for the
   *promotion its failures actually buy*, so a reliable rung one band up
   wins on measured money. Without the column the legacy form is kept
   byte for byte.

   The marker is a marker, never a price. A `None` cell tells the
   objective that the retry is re-served on the rung itself, so the retry
   bill is the rung's own quota-governed run cost (`run * quota`) — the
   same scarcity governs a re-run of the failed rung. Billing the
   self-retry at a bare price (the fallback the first draft used) made a
   rung under a draining quota read cheaper than any governed price of
   its own re-run; and a float cell equal to the run bill is still a
   real target bill, so the objective never infers the self-retry from
   price equality. The marker also keeps the column finite: the
   quota-barred eligibility marker can no longer leak in as `inf` and
   turn the objective into `(1 - success) * inf` (`nan` when the rung
   never failed).

Every quantity is measured: the promotion step from the ladder, the
resolution from the roster's own adjacent-rung gaps, the failure share
from the spend log. No constant decides which model looks cheap.

## Measurement (unit level, this change)

`tests/test_optimize.py::ExpectedWithEscalationTest` pins the arithmetic:
a rung priced 2.0 USD at a measured 50% success rate with a 8.0 USD
escalation target reads 6.0 USD per answered request, where the legacy
form read 4.0 USD. `EscalationTargetSelectionTest` pins target selection:
the cheapest strictly-above rung wins, an equal rung is not a target,
a step inside the measured resolution is not "above", and a dearer
promotion band is never collapsed onto the failed rung's own bill.
`EscalationPathTest` pins the order: media tiers never appear in a path,
a media failure escalates nowhere, and an unknown failed tier fails
closed. `EscalationPromptTest` pins the decision-layer clause.

Two defects were found and fixed while verifying the implementation:

- `escalation_targets` collapsed the target onto the failed rung's own
  bill whenever the own bill was cheaper (`min(own, above)`), which
  silently removed the penalty the column exists to add. The target is
  now the cheapest strictly-above rung; the own bill is used only when
  nothing measures above the rung (the pool's top band).
- the padded cells of a short `escalation_usd` column were filled with
  `0.0` and then conflated with a *measured* zero target (a free
  promoted band) via the truthiness test. Padding now uses the explicit
  `None` self-retry marker, so a measured 0.0 target stays 0.0 and only
  a missing cell is priced as a self-retry.
- selection-bar relaxation re-admitted a rung whose only bar was the
  unmeasured quota without re-pricing the column, so the rebuilt program
  kept pricing failures against the bands that were barred when the
  column was computed. The relaxation now recomputes `escalation_usd`
  with the relaxed weights and the post-relaxation promotion bands
  (only zero-success, unavailable and unpriced rungs stay excluded as
  targets) before `rebuild` runs, on the roster's measured construct
  coordinates — the spec's `floors` may already have been emptied by the
  quality-floor relaxation, and the column compares rung vectors, not
  floor values.

## Operational receipt (end-to-end, `assign.roles`)

The receipt below ran the real `assign.roles` program twice on one
measured roster — spend-log rows through `assign.reliability` (the
production reader), the measured token mix, ladder prices, and the
roster's own adjacent-rung resolution (20, from the top model's two
measured rungs) — once with the escalation column and once with the
column removed (legacy semantics):

| candidate (rung) | run USD | success (log) | escalation target | expected (legacy) | expected (escalation) |
|---|---|---|---|---|---|
| cheap-flaky / medium, index 40 | 0.0020 | 0.50 (50/100) | 0.0100 (top/medium) | 0.0040 | 0.0070 |
| cheap-solid / medium, index 40 | 0.0055 | 1.00 (50/50) | 0.0100 (top/medium) | 0.0055 | 0.0055 |
| top / medium, index 60 | 0.0100 | 1.00 (50/50) | 0.0200 (top/max) | 0.0100 | 0.0100 |
| top / max, index 80 | 0.0200 | 1.00 (50/50) | self-retry (`None`) | 0.0200 | 0.0200 |

The programs returned different pools: with the escalation column the
`primary` role is `cheap-solid` and `budget` is `cheap-solid`; under
the legacy column both roles took the flaky cheap model, whose retried
failures were priced as re-runs on itself. `premium` (`top/medium`) was
unchanged. The flip is exactly the measured failure share (0.5) priced
at the promotion band (0.0100) overwhelming the cheap rung's 0.0035
price advantage.

Pre-existing, unrelated: `tests/test_tiers.py::RedundancyTest::
test_provider_effort_constraints_reach_compilation_and_growth` fails on
the base commit (`ebf4165`) with the same `KeyError`; this change does
not touch that path.

## Live verification

Not yet run. The change lands behind the ordinary refresh: the next
production tick re-solves the roles with the escalation column and
publishes whatever assignment the program returns. Verifying the live
`/model/info` rows after that tick is the remaining operator step.
