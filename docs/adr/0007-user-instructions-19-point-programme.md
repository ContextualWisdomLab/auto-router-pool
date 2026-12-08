# 0007. User's 19-point instruction programme (2026-12-08)

- Status: accepted
- Date: 2026-12-08
- Supersedes nothing; extends ADRs 0001-0006.

## Context

The user issued a 19-point programme for `auto-router-pool`. Points 1-7 were
largely addressed by PRs #76-#80 (tool evidence, stealth sync, exploration
slot, 404 removal). Points 8-17 are open and tracked here. This ADR records
them so every later change can be traced to an explicit user instruction.

## The 17 points

1. Tool probe activates when a model lacks tool information. More probe
   methods; free models (Exaone etc.) must not be dropped.
2. No suffix-based model/provider distinction. Remove provider suffixes
   used to distinguish models.
3. Remove 404 models.
4. Support unusual-model identification (e.g. scaledown/toolcall).
5. Stealth models (OpenRouter) auto-added/removed with Model Card detail
   updates.
6. Stealth models included in the Auto Router Pool.
7. More models per tier in the Auto Router Pool.
8. Tier classification by benchmark (Task basis), not current criteria.
9. Auto Router context size must accommodate input+output context of every
   included model.
10. 100% test coverage, 100% docstring coverage.
11. Bad LiteLLM calls analysed; fixable bugs fixed; new features to recover
    from failures added.
12. All fixed bugs converted to property tests.
13. Delete half the codebase without breaking anything.
14. Find all implicit invariants, prove formally or find counterexamples.
15. 100x performance.
16. Commit, push, PR, review, merge always.
17. Unmerged PRs: reflect any review items still pending.
18. Never expose credentials (master API key, etc.) in plaintext.
19. Record instructions as ADR; reference in AGENTS.md.

## First action taken under this ADR

Fixed a latent bug in `maintenance.cooldown_lookup`: an explicitly supplied
incomplete config (`{}` or `{"requirepass": []}`) was treated as "not
provided" and silently fell back to the on-disk Redis config, so `ok` came
back `True` instead of `False`. The fix distinguishes `None` (not provided)
from an explicitly empty/incomplete config, returning `(set(), False)` for
the latter. This makes
`CooldownIdsTest.test_incomplete_conf_fails_open_without_raising` pass without
a Redis dependency.

## Status of remaining points

Points 8-15 are large, multi-turn engineering tasks. Each will be delivered
as a separate PR with its own ADR extension and tests, per point 16.
