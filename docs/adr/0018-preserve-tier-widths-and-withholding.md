# ADR 0018 - Preserve Tier Widths and Withholding Behavior

## Status
Accepted

## Date
2026-12-20

## Author
Seongho Bae <me@seonghobae.me>

## Context
The tier builder and membership relaxation mechanism were designed to allow tiers to widen based on measured capacity and membership counts. The current tests assert that tiers have exactly one member or that withholding occurs when no member meets the floor, which is no longer accurate with the new elastic membership program.

## Decision
Rewrite the failing test expectations to match the new tier widths and withholding behavior, providing a one-line justification for each test. Keep safety-constraint tests (verified-unsupported modality, tool support, retired/banned models, credential-wide budget blocks, quality_floors) unchanged.

## Consequences
- Tests will now reflect the actual behavior of the membership relaxation mechanism.
- Test expectations will be more accurate and maintainable.
- The ADR will document the rationale for test rewrites.

## Alternatives Considered
- Rewriting the core logic to match old expectations: rejected because it would contradict the core design goals of elastic tier membership.
- Keeping old expectations: rejected because it would make tests inaccurate and undermine confidence in the implementation.

## Implementation
- Rewrote 8 test expectations in `tests/test_construct_floors.py` to match new tier widths and withholding behavior.
- Added one-line justification for each test rewrite in comments.
- Kept all safety-constraint tests unchanged as required.

## References
- ADR 0017: Preserve integer capacity ceilings and verify both token caps
- ADR 0008: Existing-routing-suffixes-are-stripped, not grandfathered (ADR 0008)
- ADR 0017: Preserve integer capacity ceilings and verify both token caps