# 0034. Minimise cost, maximise performance: the objective, not the floor

Date: 2026-12-30

## Context

The pool exists to minimise cost and maximise performance. On
2026-12-30 the Codex window reset at 10:38 KST; after the reset the
astra family took 457 calls (1.75% of calls) and $340.58 of $529.03
total cost (64.38%), with `auto` alone sending 280 calls and $264.41
(49.98%) to astra. The soft quota control of ADR 0033 charged scarcity
116.78 and astra was still selected, and its share rose after 14:00.

Three mechanisms, each measured on the 14:47 KST tick:

1. **The scarcity multiplier was a common factor.** Every governed
   model on the same subscription window carried scarcity 116.78
   (gpt-6.3-astra 116.7797, gpt-6.2-sol 116.7797, gpt-6.1-terra
   116.7797, gpt-6-luna 116.7798) and the Claude models were
   exhausted, so no sustainable (multiplier 1) member existed.
   `_reserve_scarce` therefore never dropped anything, and the
   multiplier cancelled in every relative price. A price that is the
   same for every candidate allocates nothing; quota consumption per
   run is proportional to list cost (astra $1.2002/run at the measured
   token mix, sol $0.3001, terra $0.1500, luna $0.0150), and that
   relative cost is what a resource constraint must bind.
2. **The membership relaxation minimised performance slack before
   money.** `optimize.relax_membership` ordered its lexicographic
   stages floor slack, ceiling slack, member count/capacity, then
   money. Slack-first buys the strongest members at any price: the
   code tiers published sol + astra (mean $0.75/run) although
   terra + sol (mean $0.225/run) was admissible inside the relaxation
   limit, and the price-per-index cap that excluded astra low
   (input price/index 0.207 against the primary anchor cap 0.130) was
   dropped because the uncapped program needed less floor slack.
   Performance was a floor to approach, cost was a tie-break; that is
   the reverse of the stated purpose, and a member admitted merely
   for clearing a floor is a purpose violation.
3. **Membership maximised count, and performance never entered the
   role objective.** `assign.grow` maximised |S| and the relaxation
   maximised member count before money, so an expensive extra member
   sharing tier traffic needed no justification. `choose_pool`
   minimised cost, then risk, incumbency and effort, and returned an
   arbitrary member of the minimum-cost set: performance was only a
   constraint, never maximised.

The decision variable is model x reasoning_effort. Some selected
combinations were Pareto-dominated across that variable space at the
measured token mix: sol max (index 53.81, $0.3001/run) is cheaper and
stronger than astra medium (53.68, $1.2002/run), and terra max
(47.06, $0.1500/run) is cheaper and stronger than astra low (38.63,
$1.2002/run). The effort band (ADR 0027) still bans those rungs from
lower bands, because the reasoning multiplier for low/high/xhigh/max
is unmeasured and effort is not yet priced; dominance inside a tier
is therefore judged on the admissible columns of that tier, and the
band itself remains a safety row until effort cost is measured.

## Decision

1. **Objective in the membership relaxation**
   (`optimize.relax_membership`): minimise
   `money + sum_d lambda[d] * s[d]`, then money, then floor slack,
   then ceiling slack, then capacity, then position. `lambda[d]` is
   the dearest admissible rung average price per score point on
   coordinate `d`, divided by the number of coordinates one run buys
   jointly, with quota scarcity already inside the cost. A dearer
   member must therefore buy slack reduction worth more, at the
   roster own price per point, than its extra scarcity-adjusted run
   cost. Pure money first would collapse a complex tier onto the
   weakest members its relaxation limit admits (luna + terra for the
   code tier); pure slack first bought the strongest at any price.
   The floor and its limit -- relax towards the tier beneath, never
   below it -- remain the performance constraint, and the report
   carries the objective values (scalarised value, point prices,
   money, floor/ceiling slack in resolution steps, member count).
2. **The price-per-index cap is a constraint**
   (`assign.relax_members`): the capped program gives way only when
   it cannot fill the tier, never because an uncapped program needs
   less floor slack.
3. **Quota is a resource constraint, not only a coefficient**
   (`assign._reserve_scarce`): with no sustainable member, a tier
   keeps its redundancy minimum of cheapest members by
   scarcity-adjusted run cost and reserves dearer governed extras.
   Soft overshoot pricing can no longer be an unlimited allowance for
   the dearest model on a shared window, and no cliff-edge block
   returns: the cheapest governed members still fill every tier.
4. **Performance is maximised inside the minimum-cost set**
   (`optimize.choose_pool`): after cost, risk, incumbency and effort
   are fixed at their optima, each construct coordinate is maximised
   in turn. Effort stays ahead of performance, so a stronger rung
   bought with more reasoning at the same measured price is not a
   performance win (ADR 0027: an advanced model at low effort is
   sufficient where low clears the floor, and no member answers above
   its band).
5. **Optimality is proved by an improvement program**
   (`optimize.pareto_improvement`), not by a separate check: over the
   same model-by-effort binaries and safety rows, maximise the
   normalised improvement in money, floor slack and ceiling slack
   subject to being no dearer and no weaker in every coordinate.
   Improvement zero proves the chosen combination is Pareto-optimal
   for (cost, performance); a positive optimum names the dominating
   combination and the chosen solution is wrong by that amount. The
   relaxation report carries this optimum every tick.

## Consequences

A tier whose floor only the frontier model clears (vision multimodal,
frontier reasoning) still publishes that model: the constraint, not
the objective, decides it, and the receipt shows the shortfall of
every alternative. A tier that cheaper members can fill inside its
relaxation limit no longer carries the dearest model for strength the
tier did not ask to buy. When quota is plentiful the same order
applies, because cheapest sufficient with performance maximised at
that money is the purpose in every regime; scarcity only scales the
money coefficient against ungoverned and free candidates and binds
the reserve row. The remaining unpriced quantity is the reasoning
multiplier: until low/high/xhigh/max output is measured, cross-band
dominance (a cheaper model at higher effort) stays inadmissible, and
that limitation is reported rather than priced by invention.
