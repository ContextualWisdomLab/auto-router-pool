# ADR 0026 — Construct measurement counts, and a partial plan publishes

- Status: accepted
- Date: 2026-12-29

## Context

This repository assigns language models to routing roles and tiers. Four
roles are solved together: premium, primary, runner_up and budget. Each
role has a quality floor. The floor comes from an anchor model at a fixed
rank in the measured population, so premium means the strongest measured
model, primary means the next one, and budget means the weakest available
measured model. Tiers are then filled from the solved roles, a classifier
model chooses the tier for each request, and a default model answers when
classification cannot place a request.

On the night of 2026-12-28 the ChatGPT Pro quota behind the subscription
deployments was exhausted. The published plan then put one weak free model,
nemotron-3.5-super-vl-120b-a12b, on every tier of every router, as the
default model and as the classifier. Later ticks found the role program
infeasible and kept the previous live map, so the single-model map stayed
in place without a report that said so plainly.

Four causes combined.

First, most available models had per-construct measurements but no
aggregate index. A construct measurement scores one ability, such as
instruction following. The role program discarded models without an
aggregate index as unrated, even when their construct vector was measured.
The candidate pool shrank to the one indexed model.

Second, anchor ranks clamped to the available roster. When the roster had
fewer models than a role rank required, the floor anchor became the
weakest available model. With one model in the pool, all four floors were
that model's score. The floors stopped distinguishing the roles, and one
model could hold every role. This is a self-referential floor: the thing
being judged also defined the standard.

Third, the free model's quota was unmeasured and its scarcity multiplier
stayed at 1. ADR 0025 charges an unmeasured governed model the largest
measured scarcity, but a free model was not treated as governed. Measured
classifier demand was about 132 requests per minute against about 40
requests per minute of bounded free capacity, and the capacity constraint
was relaxed instead of the model being charged for its scarcity.

Fourth, an infeasible tick published nothing. Keeping the previous map is
only safe when the previous map is sound. After a collapse it preserves
the collapse.

## Decision

A construct measurement is a measurement. A model with a construct vector
and no aggregate index enters the role program, tier membership, frontier
placement, classifier selection, default selection and micro selection on
its construct coordinates. No aggregate score is synthesized from the
constructs. On a floor stated in aggregate index terms, such a model is
reported as missing the aggregate coordinate. It is not reported as
unrated, because unrated means nothing was measured.

Anchor ranks belong to the full measured population. The caller passes
that population to the role program. When the available roster can supply
a rank, the anchor is the available model at that rank, as before. When
the roster is thinner than the rank, the anchor keeps its rank in the full
measured population and the gap record names the role. The floor is never
clamped to the weakest available model. Budget remains the weakest
available measured model, because the light tiers must be fillable by a
model that can answer. A role whose floor no available model can reach
stays unfilled. The remaining roles are solved as a partial assignment,
and the dropped roles are named in the gap record. Floor relaxation still
exists for the cases it was built for, such as a capability bar, and every
relaxation is still reported by name.

Free quota is governed quota. A free deployment has a quota even when the
remaining amount cannot be probed. An unmeasured free model is charged
the larger of the largest measured scarcity in the pool and the measured
demand to capacity ratio when both demand and bounded capacity are known.
When neither measurement exists, the model is ineligible in programs that
compile quota bans, on the same terms as an unmeasured governed model
under ADR 0025. An unmeasured free model therefore cannot beat every
measured model by assuming unlimited quota, and it no longer leads
fallback order automatically, because free-first ordering requires
scarcity exactly 1.

The classifier is selected on an instruction floor. The classifier reads a
rubric and follows it, so the relevant measurement is instruction
following. The floor is the budget tier's measured instruction coordinate,
or the weakest available instruction measurement when the budget anchor
carries only an aggregate index. A model with no instruction measurement
cannot prove classifier suitability from its aggregate index alone. A
construct-measured model with no aggregate index can prove it directly.
The default model uses the same floor. Operator-declared quality floors
stay hard during relaxation. Only the aggregate floor and the instruction
floor relax, and the relaxation is reported. ADR 0022 still holds: the
relaxed choice is the cheapest sufficient model, never the highest index.

An infeasible part publishes a partial plan. Tiers the construct scale
certified are kept. The aggregate scale fills only the tiers the construct
scale could not fill. A text tier neither scale could fill is filled from
the solved role assignment, at the rung the program chose, with the next
role as fallback, when the model is available and satisfies the tier
contract. Every such fill is reported as a partial tier fill. Media tiers
are never filled from chat roles. A router with no publishable text tier
is refused and named, and the other routers still publish. The tick
reports infeasibility only when no router can publish. The summary carries
the missing roles, the partial tier fills and the refused routers, so a
partial plan is visible as partial.

## Consequences

Quota exhaustion now degrades the plan in the open. Strong roles that no
available model can reach stay unfilled or fill from weaker measured
models, the tiers keep distinct models where measurements support
distinction, and the classifier keeps an instruction measurement. The
previous live map is retained only when nothing at all can publish, and
that case is reported as infeasible with the constraints named, as ADR
0024 requires.

The cost is that a partial plan can publish a tier whose construct floor
was not certified. That is a deliberate trade. The alternative observed in
production was a complete-looking map that was one weak model everywhere.
A reported partial fill can be audited and repaired. A silent retention
cannot.

Regression tests live in `tests/test_tier_collapse.py`. They cover
construct-measured models filling distinct roles, tier distinction under
quota exhaustion, full-population anchor ranks on a thin roster, free
quota scarcity, classifier selection on the instruction floor, and
partial tier publication.

## Amendment, 2026-12-29: the fill is not gated on publishability

The first production tick under this ADR published a partial plan with
defined tiers still missing. `auto` published four tiers with the code
and complex-coding tiers absent, `auto-classify` published three with
COMPLEX absent, and `auto-security` published three with COMPLEX absent,
while `auto-advisor` and the strix routers filled every tier. The tier
gaps named the cause per tier: the anchor had not measured a required
construct (`code` for the code and COMPLEX tiers, `code`, `knowledge`
and `calendar` for complex coding), so the construct scale withheld the
tier, and the aggregate scale could not fill it either because the role
models are construct-measured without an aggregate index.

The partial fill existed but the caller gated it on the router
publishing fewer than the minimum tier count. A router with enough
measured tiers to publish kept its withheld tiers withheld. That gate
contradicts the decision above, which fills a text tier neither scale
could fill. The fill now runs for every router in the plan. It still
requires two admissible role models, media tiers are still never
filled from chat roles, and a tier a scale did fill but the redundancy
rule withheld as a single point of failure stays withheld: the fill is
for tiers neither scale could fill, not a way around the redundancy
rule.

The same tick chose an unpriced model as classifier and default. It had
an instruction measurement, so it proved the instruction floor, and it
had no price anywhere, so the serving program priced it at zero and it
beat every priced model that proved the same floor. No price is
infeasible, not free, on the same terms as tier membership: a serving
rung with no measured price is banned in classifier and default
selection unless the caller measured the model as free, and a rung with
no measured price is banned in the role program. A free model enters a
role only with a measured zero price.
