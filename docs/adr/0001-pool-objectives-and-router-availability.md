# ADR 0001 — Pool objectives, router availability, and supply chain

- Status: accepted
- Date: 2026-12-02
- Supersedes: the heuristic role/tier assignment and the group-level `auto`
  fallback that were in the tree before this record.

## Context

The pool exists to buy required quality at the lowest cost while failing as
rarely as possible: minimise input USD, minimise reasoning USD, minimise visible
output USD, maximise measured quality, maximise success rate, then TPM, RPM and
the largest measured turn. Those goals do not share a unit, so every attempt to
collapse them into one number (weighted sum, Pareto front, "quality per dollar")
moved the decision into a weight nobody could defend and made the result
unreadable after the fact.

Quality itself is not one number. Artificial Analysis publishes per-task evals on
incomparable scales, and a task-specific tier needs all of them that define it.
Averaging those evals would be the same mistake in the measurement layer: a rung
strong in code and weak in reasoning would read as "good" by the mean, and the
tier would buy it for work it cannot do. The decision is therefore a
**multidimensional** program: one coordinate per task construct, one inequality
per coordinate, and no stage that sums or averages the coordinates.

Two failure modes were observed live on 2026-12-02 and force the rest of this
record:

1. A tier's cheapest member was answerable and the router still returned 429
   (`No deployments available for selected model … Passed
   model=minimax-m3.1-flash`). The tier's *last* member had no fallback edge, and
   the selected group's cooldown ended the request before the next member was
   tried.
2. A client call failed with `GetModelRequest.name: unexpected model name
   format` because one deployment carried `gemini/devin/gemini-3-8-flash`: the
   catalogue slug kept its supplier route while the transport resolved to the
   native Gemini API. Every group probe passed, because a healthy sibling
   answered them.

## Terms

**LP (linear programming)** is a mathematical program with one linear objective
and a set of linear constraints over decision variables, solved to a provable
optimum. "Solving the LP" therefore means letting the solver pick the variable
values that minimise the objective subject to every constraint — it is not a
ranking, a score, or the best-looking candidate chosen by hand. Every role and
tier decision in this record is one of these programs.

- **Decision variable** — a quantity the solver chooses. Every candidate model
  contributes one column per goal, plus a 0/1 column for "model `m` fills role
  `r`".
- **Objective** — the single linear quantity one LP stage minimises.
- **Constraint** — a linear inequality every feasible solution must satisfy. The
  quality floor (the k-th model's peak vector minus one measured resolution step
  per construct), one-model-per-role and the measured capacity floors are
  constraints, not goals: no price buys a solution that violates them.
- **Measured input, never a written down weight** — the token mix that weights
  the two prices is the mean per-turn prompt/completion of this pool's own
  traffic (`limits.log_mix`, `assign.traffic_mix`). A role is priced at its
  incumbent's measured mix; with nothing measured the run cannot be priced and
  the refresh reports `token_mix_unmeasured` instead of defaulting to a profile.
- **MILP (mixed-integer linear program)** — an LP whose variables include
  integers. Role assignment is one, because the 0/1 fill variables are what make
  "one model per role" an ordinary constraint rather than special-case code.
- **Epsilon constraint** — a quantity optimised in one place is held fixed, as a
  bound, everywhere else. The step a tier admits is the roster's measured
  resolution; the price a rung may cost is the cheapest price of a rung that
  clears the same floors; the capacity a role needs is the rate its incumbent
  already served. A bound derived from the roster is not a weight.
- **Dominance** — candidate `a` dominates `b` when `a` is no dearer and no
  weaker on any construct, and strictly better somewhere. `b` leaves the choice
  set because `a` is always available to the same role. It is a statement about
  interchangeable options, never across models that fill different roles.
- **Lexicographic staging is not used.** An earlier version of this record
  ordered nine goals and solved one LP per goal. That is gone: a quality point
  must not be traded for a price by being asked a second time.
- **Feasibility** — whether any assignment satisfies every constraint. Infeasible
  means the floor is unreachable, which is a reportable outcome: the floor is
  relaxed explicitly and reported, never silently swapped for the nearest model.

## Decisions

### 1. Each role is one program with one objective (Accepted)

There is one quantity the pool minimises, and it has one unit: the expected USD
of a run, divided by the measured success rate so a retried request is charged.

```
minimise   sum over roles of calls[role] * (input + reasoning + output USD) / success
s.t.       sum_c x[r,c] = 1                               one candidate per role
           sum_{c in m} x[r,c] <= 1                        a model holds one role
           sum_c score[c,d] * x[r,c] >= floor[r,d]         every construct, every role
           sum_c tpm[c] * x[r,c] >= need[r,tpm]            capacity the role proved it used
           sum_c rpm[c] * x[r,c] >= need[r,rpm]
           x[r,c] = 0                                      candidates the log measured failing
```

There is no stage order, no weight vector, and no tie-break sequence in which a
quality point is traded for a price by being asked a second time. Money is
additive, so the three bills are summed; they are still reported separately by
`assign.split_cost`, so a saving on one side remains visible.

The floors are the roster's own measurements. Models are ordered by their
*weakest* construct (a maximin order, never a mean), the k-th model's peak vector
sets the k-th role's floor, and the floor sits one measured resolution step below
that peak -- the smallest difference the roster can resolve, taken per construct
from the ladders. The former per-role tolerances (1, 2 and 6 index points) are
deleted: they were written-down banding. `budget` is the pool's measured floor
(the weakest model's peak), and it is also the measurement slot, because it is
the only role an unproven candidate can be given traffic in without demanding
quality no measurement supports.

`calls[role]` is the measured number of requests the role's incumbent served, so
the weight is evidence and not a parameter. Distinctness is a constraint of the
program, written per pair of roles and grouped by priority, so an infeasible
roster gives up its weakest separation (`budget` first, then `runner_up`) instead
of all of them, and the report names the pair that had to share a model.

The image and video tiers are solved by the same programme, one family at a
time, and their order is read off it: solve, take the winner, forbid it, solve
again. They are not ranked by a score-per-price ratio -- that is a weighted sum
with one weight, and it trades quality for price without saying so. Quality is
the constraint (a model one measured resolution step below the family's best is
infeasible) and cost is the objective. A family whose scores nothing measured
has no floor to apply, and the report says `price_only` for it instead of
presenting the cost order as a quality ranking.

A media run is not billed per token, so the family is priced in the unit its
admissible members bill in (per image, per second, per audio second) and a
member billed in another unit is reported, never added to that bill. A candidate
with no price at all is infeasible rather than free.

A capacity floor is only binding on candidates whose capacity was measured. A
newly registered model has a rate of nothing, so it cannot meet the throughput
its predecessor actually served -- and letting it hold that role would delete the
floor for the whole pool rather than just for itself. Such a model enters through
the measurement slot (`budget`), which holds no capacity floor, and competes on
equal terms once its rate is in the log. Only when no candidate has any measured
capacity does the role fall back to the unmeasured ones, and that drop is
reported like any other.

`auto` has no separate fallback model group (ADR: auto에는 fallback group을 따로
지정하지 않음), so its availability has to come from the tiers themselves. A tier
is a fallback list, and a list whose whole capacity rests on one deployment is
not one: when that deployment cools down the group has nothing to route to, which
is the "no healthy deployments for this group" failure. The plan therefore keeps
a tier only when it has at least two independent units, where a unit is a member
or a second deployment of the same member; a tier without one is withheld and
reported, and the router's declared `fallback_tier` serves those requests. This
is counting, not banding: the members are still exactly the models the measured
band admitted. If no tier survives that count, the measured plan is published
anyway with a `*` gap, because an empty router dispatches nothing at all.

Infeasibility is settled in a fixed, reported order: dominance, then the capacity
floors one axis at a time (least-supported first), then distinctness from the
weakest pair outwards. Every drop is appended to `role_gaps`; a role that still
cannot be filled is `None` and the run reports it rather than substituting a
model the program rejected. A candidate is a rung,
not a model: every rung of every model is a column, so the effort level is a
decision of the same program instead of a per-role constant.

### 2. Pareto fronts and weighted sums are rejected (Accepted)

A Pareto front is not a decision: the router must name one model, so the choice
would move to whichever point the caller picked. A weighted sum needs weights
with no unit and no provenance. Both are excluded from the code; the test suite
pins the trade-off order instead (`tests/test_optimize.py`).

### 3. Per-deployment overrides keep a router open (Accepted)

A router deployment is not an upstream. A cooldown there does not shed load, it
removes the pool's only entry point while members are healthy. `maintenance.
exempt_router_cooldowns` writes LiteLLM's per-deployment overrides for router
rows (`allowed_fails`, `cooldown_time`) into `model_info`, verifies the gateway
kept them, and records a backup before writing. Members keep their own cooldowns:
they are real provider deployments and a cooldown there is the correct answer.

### 4. A cooling tier member hands off inside its tier (Accepted)

A tier is a pool, not a chain: LiteLLM 1.108.3's complexity router selects one
entry with `random.choice` (`complexity_router.py:2983-2989`), so the second
entry is never tried after the first fails. The handoff has to be a
router-level fallback edge, which is what `apply.tier_fallback_targets` writes
and what `live.required` now derives from the same tier order — otherwise the
next `live.sanitize` run rewrote every source to the resort chain and the
handoff never survived a tick.

The edge only ever goes *forward* in the tier order: every member points at its
later siblings, and the last member drops to the resort chain. Wrapping the last
member back to the first (an in-tier ring) was tried and removed: it closes a
cycle, so a walk that exhausts a cooling tier retries members it already failed,
and LiteLLM's fallback depth is the only thing that ends it. A handoff to a
score-equal sibling is still what keeps a cooling cheap model from becoming a
premium call.

### 5. Verification is per deployment, not per group (Accepted)

A group probe is answered by whichever deployment the router picks, so a healthy
sibling hides a broken one. `quarantine.verify_deployments` asks every deployment
of every managed group for its own answer and blocks only a *structural*
rejection (the model id itself is refused). A cooldown or a rate limit is a state
the deployment returns from, so it is left alone; the group's last usable
deployment is never blocked.

### 6. Writes are atomic and passes are idempotent (Accepted)

Every state file goes through `jsonstore.write_atomic` (temp file +
`os.replace`). Every pass that writes to the gateway backs up what it is about to
change, re-reads the gateway to verify the write, and reports what it could not
verify instead of assuming success. A preview (`apply=False`) writes nothing, not
even in-memory flags that describe gateway state.

### 7. Dependencies are declared, locked, and inventoried (Accepted)

A library the code imports is declared in `pyproject.toml`, resolved into
`uv.lock` (which pins hashes), and installed into the project virtualenv. No
import may depend on a package that happens to be present.

### 8. Supply chain is gated by an SBOM (Accepted)

`python -m auto_router_pool.sbom` emits a CycloneDX 1.5 document for the running
environment; `--check` exits non-zero when an installed package is missing from
`uv.lock` or has no pinned hash. The gate is the security measure: an inventory
that cannot be checked is documentation, not control.

### 9. Cost concentration is a monitored regression (Accepted)

The pool must not drift toward the most expensive admissible model. Three things
hold it in place: the LP's cost-first order, the budget role's distinct model
(never a model another role already holds), and incumbency (an admissible
incumbent keeps its role, so a tie does not churn traffic onto the newest model).
Incumbency is enforced as a *pin inside the optimal set*: the program is solved
for the minimum cost, then re-solved with `cost <= optimum` and one equality per
role holding it to its incumbent. The pin succeeds only when that incumbent is
part of a minimum-cost assignment; a cheaper pool still wins. Applied as a
pre-filter on a role's candidates instead -- which is what this ADR originally
described -- incumbency removes options before the program can price them, and on
a thin roster that is enough to force two roles onto one model, which is exactly
the distinctness relaxation the pool is supposed to avoid.
Any change to role selection must report the per-role model and its measured run
cost before and after. `scripts/spend-share.py` prints today's ledger split
between the router groups and direct calls: a spike inside `auto` means the pool
is concentrating, a spike elsewhere means a client named an expensive model
itself. On 2026-12-02 the pool ran 179 calls for $0.207 while a single advisor
group (`__advisor_astra`, 7 calls, ~50k-token contexts) took $0.647 — so the
concentration the ADR warns about is measurable and, that day, outside the pool.

### 10. No model name is written into the code (Accepted)

A model name in the source is a policy that outlives its evidence: it keeps an
expensive model in a tier after the roster changed, and it survives a rename as a
silent failure. Every place that used to name models now reads the roster or the
operator's data:

- `live.required` derives each fallback chain from the groups the routers can
  select, ordered by family, then measured price, then liveness; the resort is
  last. Previously four names and their hops were written down.
- `maintenance.repair_cooldowns` clears the cooldown of every pooled deployment
  the host owns, not nine named models.
- `aa.decision_slug` looks a model up under its own slug; the caller supplies the
  alias map as data, and the built-in table is gone.
- The CLIProxyAPI route (`CLIPROXY_PUBLIC_MODEL` / `CLIPROXY_UPSTREAM_MODELS`) is
  operator configuration; with no value the pass does nothing instead of
  registering a guessed model. Its endpoint/provider must be explicitly configured
  or recovered from an owned, trusted local deployment; stored LiteLLM credentials
  remain the credential authority, and secrets never leave the LiteLLM container.
- What is left is naming *grammar* (`live.FAMILIES` maps a prefix to a vendor),
  not a choice of model.

The consequence is intended: a new model joins a tier because the measurements
put it there, and an expensive model leaves one the same way.

### 11. TPM and RPM are solved per deployment, not assumed (Accepted)

A provider's quoted limit is a claim; the pool routes on what an endpoint has
proved. The figure is the optimum of a small program over the spend log, not a
summary statistic:

```
minimise   tpm + rpm
s.t.       tokens(W)   <= tpm * |W| / 60      for every window W
           requests(W) <= rpm * |W| / 60      for every window W
           W in {60s, 120s, 300s}, every alignment
```

Every successful window is a witness that the endpoint served at least that
much, so the minimum is the tightest capacity the log explains, and one window
of every length and alignment contributes its own row against the same two
variables. TPM and RPM are counts, so both are **integer** variables and the
program is a MILP (`scipy.optimize.milp`); a fractional rate is not a rate a
provider would state. Each objective coefficient is divided by its own observed
peak, which cannot move the optimum and keeps a TPM in the millions from
swamping an RPM of tens. Fixed one-minute buckets were the loose special case: a
burst crossing a bucket boundary read as two calm minutes, and the understatement
landed on exactly the deployments with heavy traffic.

The spend log is written per request, so the derived variables come out of the
same rows: a **session** is a run of requests from one client, a **turn** is one
request, **tokens per turn** is the column each row carries, and **turns per
session** is requests over sessions. Only TPM and RPM enter the capacity
program; sessions, turns, tokens per turn, turns per session and the response
time per turn are measured separately and published beside it as the context
that explains a moving rate. The two programs' peaks need not come from the same
burst -- the heaviest token window and the busiest request window can be
different windows -- and the report does not claim they are the same burst.

Scope is the deployment, not the group: a spend row names the `model_id` that
answered it, so a group whose two deployments each answered fifty requests a
minute yields fifty for each of them, not the hundred a group total would claim.
That is what `observed_deployment_limits` writes back, and the estimate is run
per deployment for that reason.

Two consequences of measuring demand are recorded rather than hidden. The figure
is a **lower bound**: an endpoint that was never driven hard measures low. It is
also a function of traffic, so it is a capacity *floor* of the role program and
a reported measurement, never an ordering preference -- and a model that is never
selected keeps measuring low. The pool reports the figures it used for exactly that
reason.

The same rows also answer "how large a turn has this endpoint actually
answered", split the way the bill is: the largest `prompt_tokens` and the largest
`completion_tokens` it served. Those are the last two goals of the program, after
TPM and RPM, so a request that ties on price, score, reliability and rate goes to
the endpoint with the most proven room in the direction it needs.

Being a lower bound decides how the number may be written. `model_info.tpm` and
`model_info.rpm` are ceilings the router enforces, so a measurement may fill a
blank field and may raise a stated value the log has already beaten -- a claim
below served traffic is the stale number -- but it may never lower one. A quiet
hour is not a capacity limit, and writing it as one throttles the endpoint the
pool just measured. Two guards follow: a rate is written only when the sample
carries at least `MIN_TURNS` turns, and a deployment without its own reading is
given the group total spread evenly across the group (`group_share`, rounded up)
instead of nothing, so the shares still add up to what was measured and no
sibling is left reading as unlimited. The scope is the registry, not the scored
shortlist: measuring only the candidates that carry an AA score left every
`:free` and unbanked model unqueried, and an empty row was indistinguishable from
"no ceiling".

## Quality is a vector of MECE task dimensions

AA's task evals do not measure one thing, and several of them measure the same
thing twice: `frontierCode` and `frontierCode20` are two versions of one coding
benchmark, `terminalBench40`/`41`/`21`/`hard` are one agentic construct at four
vintages, and `hle`/`hleDiamond` are nested. Summing or averaging such a set
counts one construct several times and lets a rung's strong evals pay for its
weak ones. `tiers.TASK_DIMENSIONS` therefore fixes a **MECE** vocabulary: one AA
field per construct, versions collapsed to the current form, subsets not counted
twice, and open-weight and closed models read from the same AA index (the roster
is not filtered by creator, so open-weight models are covered by the same
reference form).

| construct | AA eval |
|---|---|
| code | `frontierCode20` |
| agentic | `terminalBench41` |
| science | `terminalBenchScience` |
| reasoning | `hleDiamond` |
| knowledge | `gdpval` |
| broad | `omniscience` |
| instruction | `ifbench` |
| multimodal | `mmmuPro` |
| operations | `itBenchSre` |

A tier declares the constructs its work is defined on (`tiers.TIER_DIMENSIONS`).
Its floor is the LP anchor rung's vector over exactly those dimensions, so a
model must clear **every** coordinate: strength on coding cannot buy a seat in a
tier that also requires hard reasoning. A dimension the anchor did not report is
not imputed -- the constraint does not exist and the omission is reported. If no
coordinate is left, the tier has no measured floor and is withheld.

## Scores are equated onto a fixed base form, and raw values are kept

Raw AA scores are on incommensurable scales (a proportion, a dollar figure, a
net score that can be negative), so each dimension is placed on a common metric
before anything compares two rungs.

A percentile taken over the routing shortlist is not equating and is not used.
Two defects make it unusable: it has no base form, so an observation's linked
value changes whenever an unrelated model joins or leaves the roster, and it
certifies nothing about the construct's published scale.

What the code does (`psychometrics`) is common-item **equipercentile equating to
a fixed base form**:

* **Base form.** The first complete capture of the in-scope population -- every
  model the score cache holds, open-weight and currently unroutable included --
  is written once to `<home>/auto-pool-score-base-form.json`, with a version and
  a digest, and never rewritten. Every later refresh equates *to* it. A file
  written for another version or another construct mapping is not reused: the
  base form is reported unavailable and no scale is certified.
* **Anchors, found automatically.** Deployments of one model share a slug
  lineage (`gpt-6-luna` and `gpt-6-luna-decision` are one measurement), so a
  slug that extends another slug in the population is its derivative, and the
  longest such parent is its lineage. Every lineage observed in both forms is a
  common item. No model name, suffix vocabulary or CLI flag appears in the
  code: a family becomes an anchor the moment its deployments are measured.
* **Equating.** For construct `d` the anchors give the measured pairs
  `(F_current(x), G_base(x))`; the transform between the two percentile scales
  is the piecewise-linear interpolation through those points -- no smoothing
  constant, no assumed distribution, no band. With a single anchor the
  transform is the shift it measures, and the report says `identified: shift`
  instead of claiming a slope. Outside the anchor range the map holds its
  extreme anchor rather than extrapolating.
* **Validation.** Anchors whose order reverses by more than one base-form
  resolution step (`100 / N` percentile points, derived from the form's own
  sample) mean the two forms do not measure the same construct this tick; that
  construct is withheld from the equating and reported under
  `score_link.<router>.anchors`, instead of certifying a floor from it.

A construct measured by the same published field needs no cross-form transform:
its linked value is the midrank of the fixed base form, which is a within-form
comparison of a fixed scale and is reported as `link: fixed_form`. Where anchors
exist the report says `link: anchored` and publishes the anchor count.

`link_d(x) = 100 * (#{X < x} + 0.5 * #{X = x}) / N,   X ~ base form d`

so an observation's linked score depends only on the fixed form, never on the
shortlist. Ties share their average rank; the worst observation stays above 0 and
the best below 100.

True equipercentile equating relates two forms observed in the same population
through `G^-1(F(x))` (Kolen & Brennan, 2014, §§1.3.4, 1.4, 2.5). That is what
the anchor pairs are for: they are the common items of a common-item
equating design, and the transform is the measured relation between the two
form's percentile scales. Where the anchor set is too thin to identify a slope,
or where its order disagrees with the base form, the code says so rather than
presenting a shortlist percentile as an equating.

The raw task values and the published index stay on the rung, so nothing is
discarded: the linked vector is an additional field, not a replacement.

A rung that does not report a dimension carries no key for it. Missing evidence
is not a zero, and it is never imputed; the rung is simply ineligible for tiers
that require that construct. Models that report a subset of the vocabulary still
compete on that subset, which is how the same code covers open-weight and closed
models without dropping either.

## The tier program is multidimensional, in base form

Placement used to be a pairwise scan plus a template. It is now the feasible set
of a vector program whose objective is money. With `score[r,d]` the score of rung
`r` on construct `d`, `floor[d] = max_r score[r,d] - band[d]` -- the best measured
coordinate minus one measured resolution step -- and `c[r]` the run cost:

```
minimise   c[r]                       one variable per model
s.t.       score[r,d] >= floor[d]     for every construct d
           score[r,d] <= ceiling[d]   when the cell has a top
           p[r] <= cap                when the tier is capped
```

The program separates across models, so the optimum of the joint program is the
union of the per-model optima: each model's rung is the cheapest one that clears
every coordinate. That is a property of the constraints, not a routing rule. A
rung that another rung of the *same model* beats on price and on every construct
is removed by dominance, so the cheapest survivor is the answer without a second
objective, and a model is never throttled to a weaker rung to fit a cheaper tier.

The target a tier reports is the per-coordinate minimum of its members, and its
spread is the widest single-coordinate difference, which the floor bounds by one
measured step. `assign.members` solves the same program with a fixed floor vector
(the anchor rung's dimensions), and `assign.grow` reuses it with a ceiling.

There is no template fallback anywhere: a tier the measurements cannot fill is
withheld and reported with the floor vector, the anchor role, the band and the
models it could not place. A tier the band can only hold one member is published
with one member: a single measured fallback is an answer, three unmeasured ones
are a fabrication. `_top` no longer rewrites the frontier to "every role at its
peak effort" when placement fails.

`assign.schedule` is a set-covering MILP rather than a sweep: each measured level
must be covered by at least one chosen tier, and the objective is the number of
tiers. A roster that cannot cover a level raises instead of returning a shorter
list.

## Fallbacks stay inside a model family

A fallback edge is only a retry if the target can answer the request the source
failed. `pool.row_kind` names the family (chat, image, video, audio, embedding,
batch, decision, search) from the registered mode, and both writers use it:

- `live.tier_handoffs` groups a tier by family before chaining it, so a
  mis-built tier cannot create a chat-to-image handoff;
- `live.required` gives each family its own resort terminal and builds every
  chain, including the three-hop tail, from that family's groups only;
- `live.sanitize` strips a target of another family and reports it as
  `strip_blocked_or_cross_family`.

The 128k input floor applies to chat only; image and video groups declare a
small or absent window, and applying the chat floor to them is what made chat
models their terminal. On the live gateway this removed 12 cross-family edges
(every image and video chain ended on `claude-opus-5-5` and three chat models).

A `model_group_alias` is a redirect for a retired name, not a deployment. Both
writers exclude it: `ensure_tier_fallbacks` drops a handoff onto or from one and
prunes an existing edge, and `live.sanitize` removes it as a source and as a
target, never chooses it as a terminal or a hop, and filters it out of the tier
handoff map. On the live gateway that removed 74 edges pointing at the EOL
`gemini-3.1-flash-lite-preview` alias and one alias-sourced chain; the tier
summaries carry no alias member.

Media terminals are chosen from the *last* tier member rather than the first, so
`ensure_tier_fallbacks` and the sanitizer agree on the handoff direction; and
clearing a terminal's own chain is reported like any other change instead of
being emptied before the diff is taken.

## Consequences

- A tie on the objective is a tie: two assignments that cost exactly the same are
  equally optimal. The solver returns a deterministic assignment for the same
  input, so an unchanged roster produces an unchanged pool, and the report names
  the assignment instead of inventing a preference to break it.
- A cooling tier member hands to its later siblings and then to the resort
  chain. The walk is finite (forward-only, one hop per member), so an exhausted
  tier ends at the resort instead of looping, and it never escalates to premium.
- `scipy` is a hard runtime dependency of every decision. `optimize.available()`
  reports its absence and `assign.require_role_optimizer()` raises
  `role_assignment_solver_unavailable` before the refresh reads the gateway, so
  the live assignment survives. A role program with no solution raises
  `role_assignment_no_solution:<roles>` instead of returning a partial pool.
  There is no rule-based path to fall back to: a pool computed by a hand-written
  ranking is not a pool this record accepts.
- Router exemptions are written as `model_info`, which survives the planner's
  own patches, so the pass is a no-op after the first write.

## Open items

- **Review threads on PRs #15–#18** were read on 2026-12-02 over GraphQL (the
  REST core quota was exhausted; `pulls/{n}/comments` still answers
  `core.remaining = 0`). 22 unresolved comments: 17 on #15, 5 on #18, none on
  #16 or #17. Applied: 429-before-budget precedence, alias rows kept out of
  replacement candidates and out of probes (registry-derived when
  `/router/settings` is unreadable), alias decisions persisted before a delete,
  unverified LM Studio models never deleted, bounded discovery probing,
  only-unstated limit fields written, per-deployment rate measurement, a
  24-hour limit window, no tunable shorter than measured latency, and an
  unreadable blocked-deployment lookup aborting the write.
- **The reliability floor and the token-mix profiles are gone.** A group is no
  longer excluded by a written-down success rate: its run bill is divided by its
  measured success rate, so failing calls are paid for in the objective, and the
  only hard exclusion left is a group measured as never answering (`rate == 0`),
  whose expected cost is infinite. The per-tier token profiles (`PROFILES`) are
  replaced by the measured mix above, so no table decides that a tier is a
  "deep" one. The inferential parameters that remain are sample gates and a
  significance level in the *measurement* layer (`limits.MIN_TURNS`,
  `calibrate.MIN_SAMPLES`), and they are reported with the measurements they
  gate rather than used to band candidates.
- **The 22 threads on #15/#18** were re-read on 2026-12-02 and matched against the
  code: 21 already held. Two gaps were closed here — an `auto`/`auto-*` fallback
  edge is now detected without a model change, so an applied tick removes it
  instead of returning `unchanged` (the watch fast path refuses to skip while one
  exists), and the budget role filters reliability before preferring an unused
  model, falling back to the priced pool when the only unused candidate is free
  or failing. The watch fast path still cannot see a pending limit plan, because
  computing one needs the spend-log walk the skip exists to avoid; the applied
  cron path does the write.
- **The 12 unresolved threads on PR #27** were read on 2026-12-02 and fixed in
  one pass: the reverse edge the wrap-around left behind is now pruned before
  the forward handoff is planned (`_reaches` no longer vetoes it), the resort
  tail excludes tier members so `a -> b` and `b -> a` cannot both exist, a
  sibling-first reorder is written while a resort-tail reorder is not, a limit
  plan is applied on its own even when no router changed, the group size for a
  group total comes from every row rather than the unrated ones, a 429 names a
  budget group without retiring the credential and a cost figure containing
  429 is not a rate limit, the LM Studio budget starts before the listing, the
  retry cap compares the reading to the cap, a saved alias target must still be
  alive and a saved successor chain is followed to its end, and a manual route
  sharing an id with an alias row is kept. The spend-log walk is also
  parallelized (24 models: 47.8s -> 26.2s, same rows).
- **A cooling router** is prevented, not recovered: if an operator sets
  `disable_cooldowns=false` and the router cools anyway, the per-deployment
  override is what lifts it on the next applied tick. There is no separate
  alert for "the exemption disappeared".
