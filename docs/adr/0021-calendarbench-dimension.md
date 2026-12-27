# ADR 0021. CalendarBench remains a measured routing dimension (2026-12-20)

- Status: accepted
- Date: 2026-12-11
- Related: ADR 0002, ADR 0005, ADR 0011, ADR 0013, ADR 0020

## Context

Artificial Analysis now publishes `calendarBench` alongside model effort
scores. Calendar and scheduling work is operational work, but the score is not
available for every model. Treating an absent value as zero would manufacture a
floor failure and would make the benchmark a provider or suffix heuristic.

## Decision

Parse `calendarBench` as a raw AA task observation and map it to `calendar`.
The `auto` operations tier requires it alongside code, agentic and knowledge
in the same multidimensional LP. A missing value is not zero. A rung without
it cannot qualify, and a missing anchor coordinate withholds the task tier.
Discovery of unmeasured models does not add them to production tiers.

Schema 6 already covers case-insensitive task names on main. Schema 7 adds
CalendarBench. Recover scores from schema 5 and 6 numeric inventories where
unambiguous, then use the existing bounded refetch queue for omitted rungs.
A 404 needs a current sitemap from the configured host to settle a withdrawal.

A compatible version-1 base gains new constructs only from a complete,
independently measured population with observations for each addition.
Cache freshness alone does not certify that population. Normal refreshes
can use existing observations but cannot migrate the base from a shortlist.

## Consequences

CalendarBench can influence assignment only when the live AA population carries
measured observations on a comparable scale. If a task plan is incomplete,
the existing CLI can report `task_scale_incomplete` and solve separately on
the aggregate scale. No fallback score, provider name, suffix, or fixed band
is introduced; existing cost objectives and feasibility reporting are reused.

## Reversal

Remove the field and construct mapping, restore score-cache schema 6,
and remove the calendar coordinate from the operations tier.
