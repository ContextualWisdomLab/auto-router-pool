# ADR 0027 — Effort adaptation is the reason auto exists

- Status: accepted
- Date: 2026-12-29

## Context

On 2026-12-29 the ChatGPT Pro window reset and reached 68% used in
87 minutes. The spend log for the preceding hours showed why: of 18,394
`auto` requests in the newest 20,000 rows, 9,814 were
`classifier_fallback` (the unpriced classifier was rate-limited), only
5 were classified by the LLM classifier, and the fallback tier answered
at `medium`/`high` effort on GPT models. The tier map itself published
the same pattern: advanced models at `medium` to `max` on five tiers.

Three mechanisms produced that map. A tier floor was the anchor role's
peak vector (for premium, the population peak assembled from different
models' best coordinates), so only a high rung could clear it. No tier
bounded the effort it published, so the cheapest rung clearing a peak
floor was a high rung. And the quota scarcity multiplier priced the
calendar pace (about 3x) rather than the measured burn rate (more than
200x the rate the remaining share allows).

The operator's principle: effort adaptation is the reason `auto`
exists. An advanced model at `low` is often sufficient; answering an
easy request with an advanced model at `high` effort is a principle
violation, not a quality win. Excess effort is a cost, never a benefit:
the reasoning multiplier already prices it from measured output tokens,
and the floor, not the model's peak, decides what is sufficient.

## Decision

A tier is a task kind at an effort band. The classifier picks the band;
no member answers above it when the model measured a rung inside the
band.

- `tiers.TIER_EFFORT_CAPS` states each tier's band (`low`, `medium`,
  `high`, `max`). `assign.members`, `assign.relax_members` and
  `assign.grow` compile the band as a safety row: a rung above the band
  is banned for a model with a measured, supported rung inside the
  band, and floor relaxation never re-admits it. A model measured only
  above the band keeps its sole measured rung, because there is no
  lower evidence to publish.
- The taxonomy subdivides by effort within the engine's eight-tier
  cap. `auto` gains `코드 작업 낮은 노력` (code at low) and
  `최고난도 추론 낮은 노력` (frontier reasoning at low, the explicit
  advanced-model-low tier) beside the existing medium code tier and
  the high frontier tier.
- A subdivided tier's floor is the anchor model measured at the band
  (`assign.anchor_scores(..., effort_cap="low")`), and role anchors
  are measured at their band (budget/primary at `medium`, premium at
  `high`), never at the population peak. An advanced model at `low`
  therefore sets a floor its own low rung clears, and equivalents at
  that level compete on cost times quota scarcity.
- A partial fill answers at the tier's band, not at the role
  program's peak rung.
- Quota scarcity charges the measured burn rate as well as the
  calendar pace: `scarcity = max(1, pace, burn)` where
  `burn = (used / elapsed) / (remaining / time to reset)`
  (ADR 0025 amendment).
- The frontier boundary is decidable. `최고난도 추론` requires at
  least two of: competing hypotheses that evidence must separate, a
  proof or counterexample search as the deliverable, conflicting
  evidence that changes the conclusion, a long-horizon plan revised
  from intermediate results. Known-procedure execution at scale,
  reproducible-failure debugging, criteria-based code review and
  conflict-free summarisation are explicitly not frontier. Boundary
  cases are named in the definitions: cost SQL debugging is
  `코드 작업 낮은 노력`, GitHub PR/issue comprehension is the code
  tier, incident investigation starts at `최고난도 추론 낮은 노력`
  and reaches the frontier tier when the compromise scope is
  unresolved and the evidence conflicts.
- The classifier reads twelve messages and 32,000 characters
  (was three and 8,000), so a short continuation after a long
  investigation classifies on the task, not on its own length.

Per-request effort inside a tier remains structurally fixed: LiteLLM
publishes `reasoning_effort` per tier member, and the classifier
returns one tier label. The adaptive surface is therefore the
subdivided taxonomy plus the band rows; a request that turns out
harder escalates because classification runs on every request
(`classification_mode: every_request`), including tool-result
continuations.

## Consequences

Easy requests cannot be answered by an advanced model above the band
it measured, and the test suite names that a principle violation
(`tests/test_effort_adaptive.py`). A draining subscription is priced
out of every band where an equivalent exists, in proportion to its
measured overshoot. Tier floors, member rungs, slack and prices stay
in the per-tick constraint receipts, so every published assignment
carries its dimension, floor and cost evidence.
