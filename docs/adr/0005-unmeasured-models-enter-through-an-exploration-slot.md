# 0005. An unmeasured model enters through an exploration slot

- Status: accepted
- Date: 2026-12-08

## Context

Stealth listings and free routes are part of the catalogue but have no
Artificial Analysis page, so they have no measured index. The membership
program's hard coefficient is `index[m,e] >= floor`: a model with no score
cannot satisfy it, and the previous behaviour dropped it entirely. The user's
requirement is that a stealth model is part of the Auto Router Pool, because the
pool is a multidimensional linear program and completeness of the candidate set
matters. The same gap left the published tiers thin: only models with an AA page
could ever be a member.

Fabricating a score would violate the program: a zero loses every tie and a
borrowed score is not a measurement. The repository already has the rule for
this case -- an unmeasurable quantity is reported as unmeasured and handled by an
explicit rule, never filled with a zero.

## Decision

`tiers.add_exploration` appends unmeasured models to each **text** tier through a
bounded exploration slot:

- At most `EXPLORATION_PER_TIER` (2) models per tier.
- Appended last, so they never displace a measured, score-equal member.
- The tier's output/tool contract is still a hard coefficient: a tool tier
  admits only a model whose inventory verdict is empty. With no inventory the
  model is not admitted to a contracted tier.
- Media tiers (`IMAGE`, `VIDEO`) are never an exploration target.
- Each admission is written to `constraints` as an `exploration` receipt, with
  the reason `unmeasured model admitted through the exploration slot; not a
  score-equal member`.
- The plan's candidate list stays unchanged: the slot is a tier membership, not
  a fabricated score, and the next plan can compare the model on real scores
  once traffic has measured it.

The caller (`cli.plan`) supplies stealth groups and unmeasured free groups that
are chat-capable and absent from the AA ladder. `grow` still maximises the
measured membership inside the tier's score cell; the exploration slot is added
after growth, so widening the score band is never the way a tier gets bigger.

## Consequences

- Stealth and unmeasured free models are routable and measurable instead of
  silently absent.
- A tier's member count grows by at most two per plan, and only for models that
  pass the tier's contract.
- The slot's members are not score-equal. They are named in the receipt, and an
  operator reading a plan can tell exploration from membership.
- The first tick routes a share of traffic to an unmeasured model. That is the
  price of measuring it; the slot is bounded and last.
