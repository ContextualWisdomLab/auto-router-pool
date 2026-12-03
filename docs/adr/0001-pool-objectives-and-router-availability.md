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
  quality floor (`best index − role tolerance`), one-model-per-role and the
  reliability floor are constraints, not goals: no price buys a solution that
  violates them.
- **MILP (mixed-integer linear program)** — an LP whose variables include
  integers. Role assignment is one, because the 0/1 fill variables are what make
  "one model per role" an ordinary constraint rather than special-case code.
- **Lexicographic program** — several LPs solved in a fixed order, each pinning
  its optimum as a constraint on the next. This is how goals in different units
  are used without inventing weights: earlier goals are strictly preferred,
  later goals only break ties the earlier ones left open.
- **Feasibility** — whether any assignment satisfies every constraint. Infeasible
  means the floor is unreachable, which is a reportable outcome: the floor is
  relaxed explicitly and reported, never silently swapped for the nearest model.

## Decisions

### 1. The goals are solved as a lexicographic program (Accepted)

`optimize.py` orders the goals and solves one MILP per goal with
`scipy.optimize.milp`. Each stage pins its optimum as a constraint, so a later
goal only breaks ties the earlier ones left open:

1. minimise input USD
2. minimise reasoning USD -- thinking is billed as output but produced by the
   effort rung (`1 - 1/multiplier` of the completion), so it gets its own line
3. minimise visible output USD
4. maximise measured quality (the `intel` column: AA's published Intelligence
   Index, a published measurement, not a composite this pool forms)
5. maximise measured success rate
6. maximise proven TPM
7. maximise proven RPM
8. maximise the largest measured input turn (prompt tokens)
9. maximise the largest measured output turn (completion tokens)

The role's quality floor (`best index − role tolerance`) is a *constraint*, not a
goal: no price buys a model below it. Each column is divided by its own maximum
before it reaches the solver — a positive scale cannot change which solution is
optimal, and it keeps a TPM in the millions from swamping a dollar price.

Before those stages, `optimize.choose_pool` solves the quality roles
(premium, primary, runner-up) as one program whose first stage minimises the
pool's **total** spend, not each role's run price:

```
minimise   sum over roles of calls[role] * input USD[role, model]
then       sum over roles of calls[role] * output USD[role, model]
s.t.       one model per role, and a model holds only one role
           each role's quality and reliability floors
```

`calls[role]` is the measured number of requests the role's incumbent served, so
the weight is evidence and not a parameter; a role with no log evidence competes
as a single run. The distinction matters because a per-role price is not the
pool's price: two roles want the same cheap model, and the per-role order gives
it to whichever role happens to be solved first, leaving the busy role on the
dear one. Solving the roles together, with distinctness as a constraint of the
program instead of a model removed from the next role's candidate list, lets the
solver give the cheap model to the role that will pay for it the most times. The
budget role keeps its own rule (maximise measured index per run cost) and is not
part of this program: it has no quality floor of its own, so a total-spend
objective would collapse the light tiers it defines.

The same program carries the **effort-dominance** constraint. A rung is a price
and a score together, so a candidate that another candidate beats on both can
never be the answer to any goal: it loses the cost stage to the cheaper rung and
the intelligence stage to the stronger one. A filter on the candidate list would
hide the reason, so it is a constraint of the program:

```
x[role_a, a] + x[role_b, b] <= 1      for every rung a dominated by b
```

A dominated rung may be assigned only while its dominator is not in the pool at
all. The comparison is the role's own two prices separately -- input USD and
output USD, never added together -- not a list price. If the rule leaves no feasible assignment -- the only strong rung is
already spoken for -- the dominance rows are dropped and that is reported,
because an empty pool is worse than a dominated rung. The exploration slot is
exempt: a candidate with no measured capacity is not weaker, it is unmeasured,
and excluding it is the loop that slot exists to break.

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
(never a model another role already holds), and strict incumbency (an admissible
incumbent keeps its role, so a tie does not churn traffic onto the newest model).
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
- The CLIProxyAPI route (`CLIPROXY_ARGON_PUBLIC` / `CLIPROXY_ARGON_UPSTREAMS`) is
  operator configuration; with no value the pass does nothing instead of
  registering a guessed model.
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

The spend log is written per request, so the derived variables the inequality is
really about come out of the same rows: a **session** is a run of requests from
one client, a **turn** is one request, **tokens per turn** is the column each row
carries, and **turns per session** is requests over sessions. Peak turns in a
window and peak tokens in a window are the same burst in two units, and the
sustained rate a client can complete is bounded by total response time per turn;
that is why all six numbers belong to one program rather than six independent
maxima.

Scope is the deployment, not the group: a spend row names the `model_id` that
answered it, so a group whose two deployments each answered fifty requests a
minute yields fifty for each of them, not the hundred a group total would claim.
That is what `observed_deployment_limits` writes back, and the estimate is run
per deployment for that reason.

Two consequences of measuring demand are recorded rather than hidden. The figure
is a **lower bound**: an endpoint that was never driven hard measures low. It is
also a function of traffic, so in `optimize.GOALS` it is the weakest tie-break --
behind every price and every measured score -- and a model that is never selected
keeps measuring low. The pool reports the figures it used for exactly that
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
equating population).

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

## Equipercentile equating is per dimension, and raw scores are kept

Raw AA scores are on incommensurable scales (a proportion, a dollar figure, a
net score that can be negative), so each dimension is equated before anything
compares two rungs. `psychometrics.equate` applies the single-group design of
Kolen & Brennan (2014): the population is the measured rungs of this roster, the
equating function is the midrank percentile rank

    PR(x) = 100 * (#{X < x} + 0.5 * #{X = x}) / N

and the target metric is the percentile scale itself, so `G^-1(F(x))` is the
monotone identity link. Ties share their average rank; the worst rung stays above
0 and the best below 100. There is no smoothing (sparse rungs would be filled
with invented information) and no chaining (a chain of pairwise links would make
the result depend on link order). The raw task values and the published index
stay on the rung, so nothing is discarded: the equated vector is an additional
field, not a replacement.

A rung that does not report a dimension carries no key for it. Missing evidence
is not a zero, and it is never imputed; the rung is simply ineligible for tiers
that require that construct. Models that report a subset of the vocabulary still
compete on that subset, which is how the same code covers open-weight and closed
models without dropping either.

## The tier program is multidimensional, in base form

Placement used to be a pairwise scan: walk every measured index, price each model
inside the band around it, keep the best tuple of (count, target, -spread,
-price). That is why a frontier tier listed every member at `max`: the scan never
compared three vectors, and when a scalar band could not hold all three the
template was published instead. Membership and placement are now one program over
vectors. With `y[m,e]` the binary "model `m` at effort `e`", `t[d]` the target of
dimension `d`, `z` the smallest target, `M_d` a per-dimension big-M, and `s`/`u`
non-negative slacks, the base form is:

```
maximise   1'y                                   fallbacks in the tier
s.t.       sum_{e in m} y[m,e] + s[m]      = 1   one rung per model
then       maximise z                            the weakest coordinate
then       minimise 1' input y                  ADR goal 1
then       minimise 1' reasoning y              ADR goal 2
then       minimise 1' visible output y         ADR goal 3

           score[k,d] - t[d] <= band[d] + M_d (1 - y[k])   upper cell
           t[d] - score[k,d] <= M_d (1 - y[k])             lower cell
           z + u[d] = t[d]                                 maximin target
           y in {0,1},  t, z, s, u >= 0
```

Every inequality is written once per construct, so the cells intersect and no
coordinate is traded against another. The quality stage maximises the *weakest*
coordinate (`z`), a maximin order rather than a sum. The three spend stages run
after it and in the ADR's order, so they may buy a cheaper rung only inside one
measured step of the target -- a step is that dimension's own resolution, taken
from the roster, never a constant. `assign.members` solves the same system as a
feasibility program for a fixed floor vector (maximise the count of admitted
models, then the same three spend stages, then the weakest coordinate).

There is no template fallback anywhere in this path. A tier the measurements
cannot fill is withheld and reported with the floor vector, the anchor role, the
band and the models it could not place. A tier the band can only hold one member
is published with one member: a single measured fallback is an answer, three
unmeasured ones are a fabrication. `_top` no longer rewrites the frontier to
"every role at its peak effort" when placement fails, which is exactly the
behaviour that made three models 2.6 index points apart read as `max` each.

`assign.roles` makes the same statement about the pool: candidates are rungs, not
models, so ``premium`` is no longer pinned to ``xhigh`` by ``ROLE_EFFORT``. The
program picks the rung whose index clears the role's floor for the least money,
and a model still holds only one role because the distinctness rows group the
candidates that share a name.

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

- A tie in every goal is resolved by the candidate order, which is the roster
  order — stable across ticks, so an unchanged roster produces an unchanged pool.
- A cooling tier member hands to its later siblings and then to the resort
  chain. The walk is finite (forward-only, one hop per member), so an exhausted
  tier ends at the resort instead of looping, and it never escalates to premium.
- `scipy` is a hard runtime dependency of role selection. `optimize.available()`
  reports its absence and the previous heuristic stays in charge rather than
  crashing a tick.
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
