# ADR 0018 — Derive the classifier prompt from published tiers, measure reliability from an unfiltered slice

- Status: accepted
- Date: 2026-12-20

## Context

The 2026-12-20 read-only assignment audit proved two router-planning bugs.

First, `tiers.contract()` filtered `tier_definitions`, `classification_examples`
and `fallback_tier` to the tiers actually published, but passed the static
`AUTO_PROMPT` through unchanged. Router `auto` published four tiers while its
classification prompt still instructed the classifier to choose the withheld
`복잡한 코딩·시스템 설계·기업 지식 업무` and `최고난도 추론·심층 연구·복잡한 장기 작업`.
LiteLLM constrains the classifier's structured output to the published labels, so
an answer naming a withheld tier failed validation and the request fell to the
fallback (budget) tier instead of a strong one.

Second, `calibrate.calibrate(..., db=True)` fetches in mode `calibrate`, whose
SQL keeps only rows carrying `routing_decision.tier_litellm_params.reasoning_effort`.
Failed requests never carry one. `result["groups"] = assign.reliability(entries)`
was computed from that slice, so the seven-day window's live counts (62,818
successes and 62,733 failures on `auto`) read as 48,836 successes and zero
failures: the refresh reported reliability 1.0, `unreliable()` never fired, and
cost-per-answered-request pricing never saw a failure.

## Decision

Add `tiers.classifier_prompt(published, fallback)`: the decision order (vision,
then code and data, then text, hardest text escalated last) is assembled from
steps that each name only tiers present in the published map. A withheld tier
degrades to the nearest published one — complex code to the code tier, the
hardest text to the strongest published text tier — and the catch-all is named
only when it is published. `contract()` derives the prompt from the published
tiers; `policies()` no longer forwards the static prompt, and `AUTO_PROMPT`
remains only as the full-taxonomy reference. The property test enumerates all
255 non-empty subsets of `AUTO_DEFINITIONS` and requires every tier name the
prompt names to be in the published map.

Add a `reliability` mode to `spend_logs.fetch` that reads no metadata column and
keeps every row in the window. The DB calibration path fetches that slice for
`result["groups"]`; the HTTP payload already contains failures and keeps the
single slice. The calibrate slice remains the effort multipliers' source. The
regression test drives a fake fetch whose calibrate mode returns only successes
and whose reliability mode returns one success plus one failure, and requires
the group rate to be 0.5.

## Consequences

A router's classification prompt can no longer name a tier the router does not
publish, for any subset of the taxonomy. Role assignment, `unreliable()` and
per-answered-request pricing see the failures the gateway logged. The DB path
issues one extra bounded query per calibration; failure rows in the window now
lower a group's measured rate, which can change the LP's choice — that is the
intended measurement, not a regression.

## Alternatives considered

- Keep the static prompt and filter tier names out of it at publish time:
  rejected because the prompt's numbered decision order would keep referencing
  steps whose labels were removed, and the classification failure would be
  hidden rather than fixed.
- Reuse the `limits` or `traffic` mode for the reliability slice: rejected
  because those modes encode other purposes and their bounds can change
  independently; the rate needs a named, auditable complete-request slice.
