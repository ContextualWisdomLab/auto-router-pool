# ADR 0021. CalendarBench remains a measured routing dimension (2026-12-20)

- Status: accepted
- Date: 2026-12-11
- Related: ADR 0002, ADR 0005

## Context

Artificial Analysis now publishes `calendarBench` alongside model effort
scores. Calendar and scheduling work is operational work, but the score is not
available for every model. Treating an absent value as zero would manufacture a
floor failure and would make the benchmark a provider or suffix heuristic.

## Decision

Parse `calendarBench` as a raw AA task observation, bump the score-cache schema
(5 -> 6, so an entry cached before the field existed is refetched),
and map it to the measured `calendar` construct. The `auto` operations tier
requires that construct in the same multidimensional LP as its existing
constructs. A missing score remains absent: the psychometric linker and tier
builder withhold a tier whose required evidence is incomplete, while the
existing exploration slot remains available for otherwise eligible unmeasured
models.

## Consequences

CalendarBench can influence assignment only when the live AA population carries
measured observations. No fallback score, provider name, suffix, or fixed band
is introduced; existing cost objectives and feasibility reporting are reused.

## Reversal

Remove the field and construct mapping, restore score-cache schema 5,
and remove the calendar coordinate from the operations tier.
