# Agent rules

## Every assignment is an optimisation, not a preference

The pool exists to buy the required quality at the lowest cost. Any choice of a
model, effort rung, tier, classifier, default, or role must therefore be written
as a program and solved, never as a ranking by quality alone.

The canonical form is:

```
minimise   run cost (input and output priced separately)
s.t.       measured index[choice] >= floor
           floor derived from the roster, not from a literal price or model name
```

Applied consistently:

- `assign.roles` picks each role by cheapest model above a roster-derived floor.
- `assign.place` / `assign.schedule` keep a tier's fallbacks score-equal and
  minimise its run cost. The admissible spread is `assign.resolution`, the
  finest gap between measured adjacent rungs, never a written-down band.
- Within a tier, equal cost is broken by the highest measured index. A model is
  never throttled to a rung with a lower index just to fit a cheaper tier:
  `fable-5-1` belongs at xhigh (50.04), not max (49.28).
- Tier members are not named in a template. Each tier's floor is the measured
  index of the LP role for that level (`TIER_FLOORS`), and every model that can
  reach the floor is a member (`assign.members`).
- `pool.pick_default` picks the cheapest model whose serving rung still meets the
  budget-tier floor. The frontier is never the default merely because it scores
  highest.
- `pool.pick_classifier` picks the cheapest model above the same floor for the
  LLM judge, because classification runs on every request.
- `pool.pick_micro` maximises quality per run cost for light tiers.

Rules that follow:

1. Never add a model name, price cap, or tolerance that encodes today's prices.
   Derive every floor and tolerance from the measured roster.
2. When a new assignment is added, write its program in the docstring and a test
   that proves a cheaper qualifying option beats an expensive higher-scoring one.
3. A tie is settled by performance, then effort: cost first, then the highest
   measured index inside the tier's resolution, then the cheaper rung. Never
   pick a lower-index rung to make a model fit a lower tier.
4. If the floor is unreachable, relax the floor explicitly and report it; do not
   silently fall back to the most expensive candidate.
