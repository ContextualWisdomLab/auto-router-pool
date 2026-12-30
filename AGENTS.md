# Agent rules

## A decision is a linear program, or it is not a decision

"Solve it" means write the program and solve it. Every rule that picks a model,
a rung, a tier or a fallback is expressed as linear constraints and an ordered
objective, then answered by the solver:

- A rule discovered in conversation becomes a **constraint of the same
  program**, not a filter applied to the candidate list beforehand. A filter
  removes the evidence of why an option disappeared, cannot be relaxed
  explicitly, and cannot interact with another role's choice. Dominance, for
  example, is `x[a] + x[b] <= 1` over the same binaries, not a pruned list.
- If the program is infeasible, the failure is the finding: name which
  constraint could not be met, drop the least important one deliberately, and
  report it. Never fall back to a hand-picked answer without saying so.
- An estimate is a program too. A measured rate is the optimum of the
  inequalities the log supports, not an average and not the largest bucket.
- If a quantity cannot be measured, it is reported as unmeasured and handled by
  an explicit rule (the exploration slot), never filled with a zero that quietly
  loses every tie.

## Do the work honestly, and keep doing it

No shortcuts, no luck, no substituting a different level of analysis for the one
that was asked for:

- Build the thing the request describes. If a measurement is wrong, fix the
  measurement; if a constraint is missing, add the constraint; do not exchange
  it for an easier statement that merely looks similar.
- Verify against the live system, not against a plausible narrative. An
  assertion about production is worth only the probe, log line or test that
  produced it.
- A claim without a number is not a result. Cite the measurement, the file and
  line, or say plainly that it was not checked.
- When the first attempt is wrong, correct the cause and say what was wrong.
  Repeatedly restating the intent is not progress.
- Prefer the smallest change that makes the statement true, and keep the change
  atomic: one reason to change, one test that would fail without it.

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
- Within a tier, equal cost is broken by the least effort, then the highest
  measured index. While the reasoning multiplier is unmeasured every rung
  prices the same, and resolving that tie to the strongest rung published
  `max` for every role and tier (2026-12-28): a tier buys the cheapest rung
  near its floor, so the lower rung that clears the floor wins. A model is
  still never throttled to a rung with a lower index just to fit a cheaper
  tier: `fable-5-1` belongs at xhigh (50.04), not max (49.28).
- A tier's floor is its role anchor's measured vector (budget the weakest
  measured model, primary the next). Only premium keeps the
  full-population optimum; the top level is never relaxed. Giving every
  role the peak vector makes the budget tier a frontier tier.
- Tier members are not named in a template. Each tier's floor is the measured
  index of the LP role for that level (`TIER_FLOORS`), and every model that can
  reach the floor is a member (`assign.members`).
- `pool.pick_default` picks the cheapest model whose serving rung still meets the
  budget-tier floor. The frontier is never the default merely because it scores
  highest.
- `pool.pick_classifier` picks the cheapest model above the same floor for the
  LLM judge, because classification runs on every request.
- When that floor is unreachable at serving effort, the classifier and the
  default relax to the cheapest model whose best rung still proves the floor,
  and to the cheapest available model when none proves it. Relaxing to the
  highest index is prohibited (ADR 0022).
- `pool.pick_micro` maximises quality per run cost for light tiers.
- Effort rungs are coarse and provider-declared. A floor between measured
  rungs is met by an effort mixture (`assign.effort_mixture`), never by
  interpolating an unmeasured rung's index (ADR 0023). The mixture computes
  the intended per-request distribution, but it is advisory evidence only:
  the installed LiteLLM cannot represent effort weights in
  `tier_model_configs` (no weight field, duplicate model names are rejected,
  uniform model choice), so tier publication still ships one
  `reasoning_effort` per model per tier and no weights go upstream. An opt-in
  consumer adapter (`auto_router_pool.effort_consumer`) samples a supported
  discrete effort per request from the recorded mixture; it is not wired into
  any running installation until the request path or LiteLLM supports it
  (ADR 0027). Previous single-effort behavior is preserved unchanged.

Rules that follow:

1. Never add a model name, price cap, or tolerance that encodes today's prices.
   Derive every floor and tolerance from the measured roster.
2. When a new assignment is added, write its program in the docstring and a test
   that proves a cheaper qualifying option beats an expensive higher-scoring one.
3. A tie is settled by effort, then performance: cost first, then the least
   effort rung that clears the floor, then the highest measured index inside
   the tier's resolution. Never pick a lower-index rung to make a model fit
   a lower tier.
4. If the floor is unreachable, relax the floor explicitly and report it; do not
   silently fall back to the most expensive candidate.
5. An admissible incumbent keeps its role: the previous role table is passed to
   `assign.roles`, and a model still within its role's tolerance is not swapped
   for a tie. A refresh smaller than `assign.resolution` must not churn the pool
   or concentrate traffic on the model that won the last tie. Incumbency is not
   a price cap: a model below the floor is still replaced.

Provider guidance agrees on the shape of the policy: OpenAI's model-selection
guide starts most work on the mid model (Sol at medium effort) and reserves
Astra for demanding engineering, Anthropic calls its approach
"efficiency-first" (upgrade only for a measured capability gap, compare cost per
completed task), and the AWS Agentic AI Lens recommends mapping each task class
to the smallest model that meets its quality bar with a cascade on failure,
validated on the workload's own distribution. Azure's model router uses a 1-2%
quality band in its balanced mode, wider for cost mode. Long work is not a
reason to start on the frontier model; it is a reason to measure cost per
completed task. The hosted evidence for today's skew is the spend log: the
primary role flipped between two models every few refreshes while the scores
moved less than the roster resolution, which is what `assign.roles(previous=)`
now prevents.

## A measurement fills a blank ceiling and raises a stale one -- never cuts it

TPM and RPM are measured per deployment from the spend log. A measurement is a
**lower bound** of capacity: it proves the endpoint served at least that much.
So it may fill a field the registry leaves empty, and it may raise a stated value
the log has already beaten, but it may never lower one. An endpoint that simply
ran a quiet hour would otherwise be capped at its own quiet hour, and `tpm=12`
on a model that can serve millions is a self-inflicted 429. The value it replaced
is reported, so a raise is auditable and reversible.

- Scope is the registry, not the scored shortlist: coupling the limit measurement
  to the candidates that happen to have an AA score left every `:free` and
  unbanked model unqueried, and an empty row read as "no ceiling". The scope is
  every upstream model in `/model/info`, excluding routers, and the coverage is
  reported (`models_measured` / `models_total`).
- A rate is written only when the sample can carry it: at least `MIN_TURNS`
  turns, otherwise the reading is evidence of use, not of capacity.
- A group's figure is the sum over its deployments, so a deployment without its
  own reading gets the group total spread evenly across the group (`group_share`,
  rounded up). The shares still add up to what was measured, and neither sibling
  is left saying "unlimited".
- Capacity is a count, so the estimate solves an integer program over every
  window of the log at 60, 120 and 300 seconds; it is never an average, and never
  the busiest fixed bucket.
- A model that is never selected measures low and stays unselected, which is why
  one role is reserved for candidates with no evidence until they have some.

## Reliability settings come from the spend log

`tuning.tune` derives retries, cooldowns, timeout and routing strategy from the
gateway's `/spend/logs/v2` rows. The thresholds (minimum sample size, 99% retry
survival, percentile-based timeout) live in `tuning.py` as policy parameters and
are applied only when the measured evidence changes the value. A preview is the
default; `--apply` writes through `/config/update` and reads the settings back.

Rules:

- Never change reliability or routing settings by hand-editing a number without
  a log excerpt that justifies it; the point of the mode is that the log is the
  evidence.
- Tuning never edits the model list, fallbacks, aliases, or budgets.
- A changed routing strategy must be reversible from the report: keep the
  previous value in the proposal and verify the readback.

## An unmeasured model enters through an exploration slot

A stealth listing or a free route with no AA page has no measured index, so it
cannot satisfy `index[m,e] >= floor`. It is never dropped silently and never
given a fabricated score. `tiers.add_exploration` appends it to text tiers last,
bounded by `EXPLORATION_PER_TIER`, after the tier's output/tool contract has
admitted it, and records an `exploration` receipt. The slot is a membership, not
a score: `grow` still maximises measured membership inside the tier's score cell,
and widening the band is never how a tier gets bigger.

The slot is also a reachability decision: only a group that answered this run's
chat probe may take it (`cli.exploration_groups`). The live plan had filled the
slot with a withdrawn stealth listing (`tinsel-alpha`, 401) and free routes whose
keys were exhausted (`ergo-1.0:free` 403, and an `ernie-5.5` group served only by
another model's fallback), so a tier carried a model no request could reach.

## Tool evidence is measured before the contract is compiled

`contracts.verdict` admits a group to a tool-bearing tier only when every live
deployment carries a verified `tool_calling` record; a card claim is information,
not proof. One unverified deployment therefore removes the whole group from
`CODE`, `OPS`, `FRONTIER`, `COMPLEX` and `REASONING` -- which is exactly how a
reachable model disappears from the pool. The tick measures that gap before the
contract inventory exists:

- the plan calls `tool_verify.verify(groups=scored, include_claims=True)` after
the availability probe and re-reads the rows when a record was written, so the
membership program judges the catalogue it just measured;
- the scope is the groups this run can route, not the whole registry: a probe of
an unreachable model only records the outage again;
- `--verify-tool-calling` keeps the ADR 0003 rule (`no claim -> probe`) for the
whole-registry coverage pass, and only that pass writes
`tool-calling-verification.json`;
- a 429/5xx or a behavioural miss stays `unknown` and is reported as unresolved;
it is never written as a verdict, and never blocks the group by itself.

A group still excluded after the pass is a measurement or capacity fact (the
live registry returned `http_429 / credits_exhausted` for both remaining
unverified deployments), and the plan report names it instead of looking like a
model the roster does not carry.

## A group alias is a redirect, not a model

`/model/info` lists every `model_group_alias` source as a row that repeats its
target's deployment, so a name filter that only looks at rows treats one
deployment as two models. The live registry showed the cost: the retired
`claude-opus-4-5` alias was still a tier member on all four routers and was
probed on every run.

Rules:

- Read `router_settings.model_group_alias` once per run and keep its sources out
  of the candidate list, the availability probe, the quarantine sweep and router
  tiers. Probes judge a deployment, and an alias has none of its own.
- A tier that still names an alias is drift: replan it from real groups instead
  of probing the redirect.
- Aliases stay the retirement redirect mechanism; deleting the deployment behind
  one is still governed by ownership markers.

## The auto router carries no group-level fallback

LiteLLM's `fallbacks` is a static map from one model group to another. An edge
from `auto` (or `auto-*`) is a second router outside the LP: it ignores the tier
the request was classified into, so a failed SIMPLE request is retried on a
premium model, and the edge is frozen at replan time while roles move. The live
registry showed the failure mode: the `auto` edge still pointed at models the
roster had already retired.

Rules:

- A complexity router's fallback is its own tiers and `tier_model_configs`,
  which are built score-equal within `assign.resolution`, so a retry stays in the
  same quality class. Never add `auto`/`auto-*` to `router_settings.fallbacks`.
- `apply.clear_auto_fallback` removes such an edge and preserves every other
  edge; the refresh calls it so an existing registry heals.
- Leaf groups keep their own fallbacks (`live.py`'s terminal resort). A group an
  operator pinned to one model is a separate contract and is not rewritten.

## Tool evidence, identity, and shipping

Three standing rules from the operator (ADR 0003):

- **A probe answers a gap.** `--verify-tool-calling` measures only deployments
  with no tool information. The probe tries `forced`, `required`, `auto` and
  `declared` in order; only an explicit `400/422` is `unsupported`. A
  first-turn behavioural miss (`no_tool_call`, `wrong_function`,
  `bad_arguments`) is `unknown`, never a denial. A valid first-turn call proves
  support and stays `supported` when the follow-up is empty or fails (the
  follow-up is stored as `roundtrip`/`followup` diagnostics). A specialist such as `scaledown/toolcall` is identified
  by its documented contract.
- **A suffix is not an identity.** Never include, exclude, merge, price or
  judge a model by a name suffix (`:free`, `-openrouter`, a date). Use the
  canonical id and the model card.
- **A catalogue lifecycle is two-way.** OpenRouter stealth listings are added,
  refreshed from their card, and removed when withdrawn or expired, with
  explicit ownership so an operator route is never deleted. An empty catalogue
  is an outage, not a withdrawal.

Every change is committed, pushed, opened as a PR, reviewed and merged; a
branch that is not merged is unfinished work. Operator directives are recorded
as an ADR before the implementation is called done.

## A 404 withdraws the deployment (ADR 0004)

A confirmed `404` from a pinned probe means the upstream no longer serves the
model, so `--verify-tool-calling --apply` removes the deployment, reads the
registry back, and records the group in the removal ledger
(`tool_probe_404`). Confirm with a second pinned probe first; a confirmation
that recovers becomes the record and is not deleted. `429`, `5xx`,
`unreachable`, `timeout`, budget errors and behavioural misses never remove a
deployment. A failed delete is reported, never raised. Without `--apply` the
404 is listed in `would_remove` only.

## Operator directive programme (ADR 0007)

The 24-point instruction programme of 2026-12-08 is recorded in
`docs/adr/0007.md`. Points are delivered as separate PRs with their own ADR
extensions and tests. This repository implements the tool-probe, suffix,
400/404, removed-model detection, stealth-model, tier-availability, context-cap,
clone-family and credential-safety items addressed in this change.

## Existing routing suffixes are stripped, not grandfathered (ADR 0008)

ADR 0007 point 2 strips the suffix at creation time, but a group already
registered as ``lfm-3-1.7b-openrouter`` kept that public name in every tier and
deployment. That is drift, not a preference: `tiers.build()` never publishes a
routing suffix, the planners strip a reused previous name instead of
republishing it, `maintenance.routing_suffix_pass` renames the deployment's
public `model_name` (never the upstream route, never silently merging two
groups), and `apply.suffix_drift` forces `--watch` to re-plan a live registry
that still names one. An empty tier seeded by `seed_missing_tiers` inherits the
router's dominant effort rather than publishing `{}`.


## A required construct contract names its coordinates

A caller that has a task contract passes its required construct names to
`assign.roles(required_constructs=...)`. Such a rung may lack an aggregate
index: the role objective and quality constraints use its measured prices and
required construct coordinates, while the result reports its index as
unmeasured (`None`). An empty contract or the aggregate `intel` coordinate is
invalid, and a contract with no complete finite vector fails explicitly as
`role_assignment_incomplete_constructs`; it never falls back to an aggregate
score or a hand-picked model. Callers without a construct contract retain the
legacy all-measured-dimensions behavior and continue to reject index-less
rungs.

## A score band is measured per construct, never a constant

`assign.resolution(ladders, dimension)` is the smallest positive gap between
adjacent measured rungs on that coordinate. `assign.bands_for` and
`assign.dimensional_resolution` derive one band per required construct;
production callers leave `band=None` and never pass a written-down tolerance.
A roster with no adjacent rungs has resolution `0.0` and the inequality stays
exact. Tests may pin a band value to exercise a boundary; that value is not a
production default. `tiers._score_spread` uses the same measurement for the
upper bound of a tier cell.

## A role floor is one measured rung, never per-dimension peaks

The live refresh failed every tick with `role_assignment_no_solution` and left
the old `auto` router config live. `assign.roles` had assembled a role floor
from the peak of each construct across different rungs; the anchor model's own
best rung could not meet that stitched floor. `_anchor_rung` selects one real
measured rung (maximin, highest index breaks a tie) and the floor is that
rung's vector minus the measured resolution steps. Every quality floor must be
achievable by at least the anchor it came from, and a change to role floors must
be tested against a ladder whose rungs peak on different constructs.

## An infeasible role program relaxes in a reported order

A refresh must publish a feasible pool when the LP is infeasible. Relaxation is
still part of the same program, never a hand-picked substitute:

- `optimize.choose_pool` drops capacity floors least-supported first, then
  distinctness from the weakest role pair outward, and records each drop.
- `assign.roles` then drops quality floors from `budget` to `runner_up` to
  `primary` to `premium`, then required tool/reasoning constraints, then the
  `selection_bar` (unproven capacity and unsupported effort), recording
  `quality_floors:<role>`, `require_tools:<role>`, `require_reasoning:<role>`
  and `selection_bar:<role>` in the report.
- Zero-success (`excluded`) and unavailable models stay barred. If no admissible
  candidate remains, fail with the named remaining constraints instead of
  claiming a pool.
- The caller must report every relaxation that was active in the successful
  solve, not only the last one attempted.

## A numeric counter is not a model group name

- `cliproxy_catalog._public_name` never appends `-2`/`-3`. Deployments with the
  same canonical model tail join one public group for load balancing; a
  different operation gets an operation qualifier (`-chat`, `-image-generation`),
  and a provider path is a last nonnumeric qualifier.
- Credential auto-sync collisions use a `__`-qualified upstream path, never a
  numeric counter.
- `maintenance.rename_numeric_suffix_groups` repairs existing drift only when an
  owned deployment's canonical upstream id (tail or full path, colon suffix
  removed, normalized) equals the plain base name. Genuine numbered model names
  such as `grok-4-6`, dated snapshots and `claude-opus-5-5` keep their names.
  A mode conflict on the base group gets an operation suffix; operator rows are
  untouched.

## Metadata sync matches normalized spelling and sibling measurements

New Astra deployments were excluded as `context_below_floor` because their
registry rows had `max_input_tokens=None` and zero pricing, while the catalogue
key used a dot (`gpt-6.3-astra`) and the registry used a dash
(`gpt-6-3-astra`). Context and price sync now normalize punctuation, use a
sibling row's measured context/price when the catalogue key is cold, and skip
only deployments that already carry a real cost. After a context update, a
previously zero default cost is filled from the price map; verify the live row
has both `max_input_tokens` and `input_cost_per_token` after maintenance.

## A router name is an operator label, not a gateway built-in

`auto`, `auto-classify`, `auto-security` and `auto-advisor` are names this
software creates as LiteLLM model groups with operator configuration. None is
a built-in gateway router; never cite the label itself as built-in behaviour.
A config with custom `tier_definitions` carries its definitions, examples,
prompt and fallback in the same patch. A config without `tier_definitions` has
no custom `fallback_tier`; a stale one made the gateway reject the update
(`fallback_tier requires tier_definitions`), so `apply.plan` removes it and
detects that removal as a config change. `tiers.policies` chooses the custom
contract from the tier taxonomy, and `tier_contract` falls back by taxonomy for
an arbitrary operator label. Tests use a non-default router label to prove the
decision is structural.

## Live refresh needs the patched checkout and verification of /model/info

Cron runs from the dedicated production checkout
`~/auto-router-pool-production`, never from the development checkout
`~/auto-router-pool`. Edits in a workspace copy or in the development
checkout do not affect cron, and the development checkout may sit on any
branch. `scripts/gateway-task.sh` refuses a production checkout with tracked
modifications, so an uncommitted fix is never picked up by cron. Merge the
change, let the production checkout fast-forward to it, run maintenance and
refresh there with its `.venv`, and read the live `auto` row from
`/model/info` to prove it changed. A full refresh takes many
minutes and maintenance can exceed a short command timeout; run long steps in
background, check exit status, and never treat an interrupted partial write as
a completed apply.

## CLIProxyAPI rate limits are measured against their own reset time

A rate limit that should have cleared must be detected from measurement, not
assumed from the block flag. `quarantine.cliproxy_rate_limit_watch` checks
blocked `cliproxyapi-shared` groups through LiteLLM health; only groups that
report a cooldown are asked directly through CLIProxyAPI
(`/v1/chat/completions`, one-token probe). The direct answer carries
`reset_seconds`, `Retry-After` and `reset_time`, which LiteLLM's health text
does not. A host process rewrites `host.docker.internal` to `127.0.0.1` for the
same listener. State (`cliproxy-rate-limit-state.json`) records the measured
expected release per upstream model; a later run reports `stuck` when the
concrete release time has passed (plus grace), when `reset_seconds` is already
zero while still cooling, or when the remaining seconds do not count down as
elapsed wall time advances. The report (`cliproxy_rate_limit`) is included in
maintenance and refresh quarantine output. The watcher only detects and
reports; it never resets the proxy or unblocks a LiteLLM deployment, and a
preview writes no state.

## Router RPM/TPM are maximized over published tier members after apply

A complexity router has no upstream capacity of its own. `maintenance.router_metadata_pass`
defines its `rpm` and `tpm` as the maximum stated/measured value among its
tier member rows, never the router's summed traffic. Refresh runs the pass
before planning, and must run it again after `apply_changes` because the newly
published tier map has different members; verify the live `/model/info` row
shows the new maximum instead of the stale pre-plan value.

## Graphify and Codegraph accompany every change

Use both `graphify` and `codegraph` in the live checkout: extract or sync the
graph after edits, use `graphify explain`/`path` and `codegraph explore`/
`callers`/`status` to confirm call paths and dependencies, then rerun the
focused tests. Graph output under `/tmp` is evidence only; do not commit it.

## Ship and keep the cron checkout clean

A fix is unfinished until it is committed, pushed, opened as a reviewed PR and
merged. Cron runs only from the dedicated production checkout
`~/auto-router-pool-production`, which nobody edits by hand and which stays
on `main`; `scripts/gateway-task.sh` fails loudly if that checkout is off
`main` or dirty. Never point cron back at the development checkout: on
2026-12-26 a work-branch checkout there stopped every allocation tick for
about 16 hours. Commit and merge the change, then verify the live row after
the next applied refresh or maintenance run from the production checkout.

## Headroom load is balanced across hosts through Traefik

Local Headroom runs three replicas on `127.0.0.1:8687-8689`. A remote replica
runs the same `agent-gateway-headroom:0.43.1` image and environment on
`192.168.68.4:8687` with `--restart unless-stopped` and its own state volume.
`~/.config/agent-gateway/traefik/dynamic.yml` lists local and remote servers in
the `headroom` load balancer; verify traffic reaches both by calling the
Traefik entrypoint repeatedly and comparing replica uptime/health, and check
the remote container health directly. When the replica count changes, update
both the compose/Traefik definition and the remote host so the balance is
explicit and reproducible.

## Blocked proven siblings still contradict a live tool denial

Live `claude-opus-5-5` (`4b006516`, `checked_at: 2026-12-08`) and
`claude-fable-5-2` (`a225e81c`, `checked_at: 2026-12-15`) both carried stale
`tool_calling: unsupported (http_400)` verdicts on their only unblocked
deployments while temporarily blocked siblings (`b18a5d83`, `f28d0791`,
`1b78ac4a`) already carried verified `supported` records. Because
`tool_verify.verify()` built `proven` only from unblocked `items`, it missed
the contradiction and kept excluding both models from every tool-bearing tier,
leaving `claude-opus-5-5-high` as a single deployment so both top tiers of
`auto` were dropped (`one deployment and no fallback`). Always build `proven`
over all non-router, non-alias rows (including blocked siblings) in the scoped
groups, and check direct CLIProxyAPI responses separately when LiteLLM falls
back onto a broken target (e.g. `grok-3-mini` -> `unknown provider for model
grok-3`).

## Remaining router-name checks follow taxonomy or `/model/info`

Do not branch on `name == "auto"` or `source.startswith("auto-")`. In
`tiers.redundant` pass the router label explicitly so `is_media(router, tier)`
checks the actual router; in `tiers.derived_tiers` pick the light tier from
`T_SIMPLE in out`; in `cli.py` derive `min_tiers` from whether the tier map
uses the task taxonomy; and in `apply.auto_fallback_edges` /
`apply.clear_auto_fallback` resolve managed router names from explicit
`routers` or `/model/info` via `limits.is_router` (falling back to `auto*`
only when `/model/info` cannot be read).

## Unit tests must not shell out to the live spend-log database

`tests/test_cli.py`'s `RefreshTest` now stubs both `spend_logs.fetch` (from the
fixture's `/spend/logs/v2` rows) and `cli.spend_failure_report` in `setUp()`.
Before that stub, running `tests.test_cli` invoked `docker exec` against the
live PostgreSQL container and took over 20 minutes while mixing live traffic
into fixture assertions; with the stub, all 110 tests finish in ~5.6 seconds.
Keep any new CLI/refresh test fixture isolated from Redis and PostgreSQL.

## Mixed credentials split budget checks by declared price, not suffix

OpenRouter returned HTTP 402 `Insufficient credits` (`openrouter_credits`) on
paid routes such as `deepseek-chat` and `command-r7b-12-2024`, while zero-cost
routes on the same `OpenRouter` credential continued to answer or 429.
`client.CAUSE_RULES` now classifies `insufficient credits`, `openrouter_credits`
and `spending-limit` as `credits_exhausted` (keeping `budget_exceeded` strictly
for LiteLLM key budgets), `client.deployment_health_detail` surfaces
`credits_exhausted`, and `quarantine.budget_sweep` partitions each credential
by `(credential, _billing_class(row))` derived from `model_info` token prices
(both `0` = `free`, everything else = `paid`, never reading a `:free` suffix).

## Upstream `unknown provider for model` is a structural rejection

CLIProxyAPI answered `HTTP 400 {"error":{"message":"unknown provider for model
grok-3","code":"model_not_found"}}` for `grok-3-mini`'s three unblocked
deployments (`openai/grok-3`), yet `live-fallbacks` chose `grok-3-mini` as the
terminal fallback for 407 groups because `STRUCTURE_ERRORS` lacked
`"unknown provider for model"` and `"model_not_found"`. Keep `NOT ILIKE
'%%unknown provider%%'` in `SPEND_FAILURE_QUERY` (so bare-name caller errors
never ban healthy siblings), but treat those exact upstream strings on a
deployment-scoped health probe as structural rejections in
`quarantine.STRUCTURE_ERRORS`.

## Never put `reasoning_effort` in `allowed_openai_params` on Anthropic

LiteLLM's `AnthropicConfig` already translates `reasoning_effort` into native
`thinking` and `output_config.effort`. When `allowed_openai_params` also
includes `"reasoning_effort"`, `litellm.utils.apply_openai_param_overrides`
additionally copies raw `"reasoning_effort"` verbatim into `optional_params`,
which Anthropic `/v1/messages` rejects with `HTTP 400 reasoning_effort: Extra
inputs are not permitted` (seen live on `claude-sonnet-5-5-high` `4faeb0ae` for
15 consecutive failures). `catalog.reasoning_effort_allowed` now strips
`"reasoning_effort"` from `allowed_openai_params` on native Anthropic
deployments (so `maintenance.prompt_cache_drop_pass` heals existing rows), and
`tiers.build(..., native_reasoning_models=...)` omits it from
`tier_model_configs` for groups backed by Anthropic deployments (`apply.plan`
passes that set from `rows`).

## `none` effort is proven per deployment, never inferred

`claude-sonnet-5-6` deployments declare `minimal..max` with default
`medium` and reject `reasoning_effort: "none"` ("none reasoning effort is
not supported by every deployment"), yet the classifier was pinned to
`none` because a ladder starting at `minimal` -- or no ladder at all on the
live deployment -- was read as proof. Support is now the intersection
across every deployment of the group, blocked ones included
(`apply.effort_supports`, `client_catalog.deployment_efforts`); `none` is
probed like every other rung (`client.REASONING_LEVELS`) and published to
tiers or the client catalogue only when that intersection contains it.
The classifier takes the cheapest proven rung (`none`, else the adjacent
`minimal`), and omits the parameter -- the deployment default -- when
neither is proven. A `none` that is the declared default is labelled
Default in the client catalogue.

## Audit `LiteLLM_SpendLogs` regularly and treat revoked accounts as structural

The last 1,000 failure rows in `LiteLLM_SpendLogs` showed **430+ failures**
from `grok-4-6` (`6d5d677e`, `openai/devin/grok-4-6`) returning `502 devin
upstream error (not_found): This model is no longer available for your account`
(or `503 auth_unavailable` wrapping that same error) after it became the
terminal fallback; probing all 72 unblocked `devin/` rows showed only 1
(`swe-1-6-slow`) answered HTTP 200. Adding `"no longer available for your
account"` to `quarantine.STRUCTURE_ERRORS` lets `verify_deployments` block
revoked upstream deployments before `live-fallbacks` picks them. Separately,
46 failures were `KeyError: 'items'` in LiteLLM's own
`litellm_core_utils/token_counter.py:1124` when a client sends an array tool
parameter schema missing `"items"` (an upstream LiteLLM bug).

## Keep the full unit test suite green

The 6 remaining `RefreshTest` failures were stale fixtures after PR #155
(`task_scale_incomplete` relaxation replaced refusal on incomplete task
scales) and PR #156 (`ensure_tier_fallbacks` prunes edges with missing
deployments). Updating those fixtures brought `python -m unittest discover -s
tests -q` to **1,348/1,348 passing** in ~41 seconds with zero live container
calls.

## Automate EOL model replacement (ADR 0021)

Item 23 "Automate EOL model replacement"의 done-means를 달성한다:

1. `src/auto_router_pool/quarantine.py`: 400(모델 블록 조건 제외)/404/503 구조적 오류를 감지해 배포 행에 `blocked_reason`을 채우고, 해당 모델을 등록·풀·폴백 후보에서 배제한다. LiteLLM model block 조건의 400은 `blocked_reason`을 채우지 않고 기존 동작을 유지한다(SOUL #2 예외).
2. `src/auto_router_pool/retirements.py`: `retirement_replacements()`가 은퇴 공지의 `replacement` 또는 `suggested_replacement`로부터 은퇴 모델→후계자 맵을 구성한다.
3. `src/auto_router_pool/cli.py`: `removed_models`를 `unavailable` 집합에 추가해 LP 역할 할당과 tiers 계산에서 배제한다. tiers 완성 이후 은퇴 모델이 포함된 tier 입력을 floor-clearing 후계자로 교체한다(TIER_FLOORS/TIER_DIMENSIONS로 floor 확인).
4. `docs/adr/0021-automate-eol-model-replacement.md`: ADR 작성. `tests/test_structure_quarantine.py`, `tests/test_retirements.py`, `tests/test_tiers.py`에 회귀·속성 테스트 추가. 전체 pytest suite 통과, ruff 클린.

## Keep Kompress disabled on hosts without `[ml]` or AVX2

`agent-gateway-headroom:0.43.1` installs `headroom-ai[proxy]==0.43.1` (no
`torch`) and sets `HEADROOM_DISABLE_KOMPRESS=1` / `--disable-kompress`. Both
the local host and `192.168.68.4` report `0` CPUs with `avx2` flags (the remote
container already logs `Magika ONNX Runtime backend requires AVX2 on this
platform`). Do not flip Kompress on unless the image carries `headroom-ai[ml]`
and the target CPU supports the required ONNX instructions.

## Close lock handles and keep `ruff check src/ tests/` clean

`cli.run()` now holds `auto-pool-refresh.lock` inside a `with` block around
`_run_locked(args, settings)` so every exit path closes the descriptor with no
`ResourceWarning`. Also removed unused `linked_population` (`F841`), replaced
assigned lambdas in `tests/test_quarantine.py` (`E731`), fixed the regex raw
string in `tests/test_assign.py` (`SyntaxWarning`), and added `"unavailable for
free"` to `quarantine.STRUCTURE_ERRORS`.

## Normalize provider-suffixed groups into their canonical group, never block or leave them suffixed

Provider suffixes (`-openrouter`, `-nim`, `-experiential`, `-experientiallabs`,
`-cliproxy`, `-cliproxyapi`, `-vertex`, `-bedrock`, `-azure`) are routing
labels, not model identity. Previously `maintenance.routing_suffix_pass`
emitted `skipped_collision` whenever the bare canonical group already existed,
which left `particle-1-openrouter` (`682c8da1`) stranded outside `particle-1`
(`362bb8a0`) instead of normalizing it. `routing_suffix_pass` now merges any
same-mode deployment into the existing canonical group (`merged=True`, matching
`case_normalize_pass` and `rename_numeric_suffix_groups`) and skips only a
router collision or an incompatible `mode`.

## Retry multi-replica `/model/info` and `/router/settings` readbacks

LiteLLM runs three replicas behind Traefik with
`PROXY_CONFIG_RELOAD_INTERVAL_SECONDS = 30`. `apply.apply()` previously ignored
`client.patch` error responses and performed a single immediate `GET /model/info`
readback, so a readback landing on a sibling replica before DB reload triggered
false rollbacks (`verification failed; rolled back`) on consecutive live
refreshes (`07:56:34Z` and `08:24:50Z`). The same single-readback race also
affected `/config/update` -> `/router/settings` in `apply.ensure_tier_fallbacks`
(`fallbacks_failed`) and `live._verify_readback` (`--live-fallbacks --apply`).
All three now check write errors immediately and retry readback across
`apply.VERIFY_DELAYS` (31.5s total) on real HTTP clients until replicas
converge, reporting exact `<router>:<field>` drift if failure persists.

## Pick real chat canaries and fall through on inconclusive `unhealthy` in `budget_sweep`

`quarantine.budget_sweep` previously picked one canary per `(credential,
billing_class)` bucket solely by `(mode, blocked, order)`. Because `mistral-ocr-3`
(`400 invalid model`) and `deepgram-nova-2` (`400 does not serve chat`) were
mislabeled `mode=chat` with `max_input_tokens=None`, they returned `unhealthy`
and masked credential-wide exhaustion for 32 Mistral deployments (`402 You need
a subscription to access this API.`) and 173 unblocked `experientiallabs-shared`
deployments (`-5.79` credits). `budget_sweep` now prefers rows declaring
`>= MIN_INPUT_TOKENS` and falls through up to 3 distinct-group canaries whenever
a probe returns an inconclusive `unhealthy`/`unknown` verdict; `client.CAUSE_RULES`
also classifies `"you need a subscription"` / `"subscription to access"` as
`credits_exhausted`.

## Detect routers structurally in `live.py`, `maintenance.py`, and `quarantine.py`

Removed remaining hardcoded `ROUTERS` / `startswith("auto")` checks from
`live.py` (`tier_members`, `tier_handoffs`, `choose_terminal`, `required`,
`sanitize`), `maintenance.py` (`routing_suffix_pass`, `case_normalize_pass`,
`sync_prices`, `exempt_router_cooldowns`), and `quarantine.py`
(`_eligible_live_models`). All now classify complexity routers structurally via
`limits.is_router(row)` (which checks `complexity_router_config` and
`auto_router/` in addition to known labels).

## Never wipe `auto_router/*` deployments before DB awaits in LiteLLM `clear_cache()`

LiteLLM v1.108.3's `model_management_endpoints.clear_cache()` deleted every
`auto_router/*` deployment (`auto`, `auto-classify`, `auto-security`,
`auto-advisor`) and popped its strategy registries *before* awaiting PostgreSQL
inside `proxy_config.add_deployment_locked()`. Because `add_deployment_locked`
takes 1-3 seconds across DB fetches for 1,100+ models, every single
`/model/block`, `/model/unblock`, or `PATCH /model/{id}/update` created a 1-3s
data-plane blackout where concurrent `model=auto` requests hit
`Router._common_checks_available_deployment` and failed with `400 You passed in
model=auto. There are no healthy deployments for this model` (46 hits during a
single `budget_sweep` run). `Router.upsert_deployment` already calls
`_unregister_pre_routing_strategy_for_deployment` and `add_deployment`
synchronously with zero awaits when a router row actually changes.
`~/.config/agent-gateway/db_settings_bootstrap.py` now patches `clear_cache` on
both `model_management_endpoints` and `model_access_group_management_endpoints`
at worker startup so `clear_cache` delegates directly to
`add_deployment_locked` without pre-wiping `auto_router/*` deployments.

## Discover routers via `limits.router_names` everywhere and keep tests warning-free

Remaining `in ROUTERS` / `not in ROUTERS` checks in `apply.py`
(`tier_fallback_targets`, `ensure_tier_fallbacks`, `routing_check`,
`tier_integrity`), `cli.py` (`selected_models`, `effective_router_map`,
`_run_locked`), and `maintenance.py` (`case_normalize_pass`) now discover
complexity routers structurally via `limits.is_router` / `limits.router_names`
so an operator-named router such as `smart-pool` is verified and reconciled
identically to `auto`. Closing caught `urllib.error.HTTPError` responses in
`aa.py` (both `get_decision_scores` and `get_variants`) prevents unclosed HTTP
file handles and eliminates all four Python 3.14 `ResourceWarning: Implicitly
cleaning up <HTTPError>` messages so the full test suite runs warning-free.

## Workstream C: a CLIProxyAPI rate limit that should have cleared but did not

`rate_limit.cliproxy_rate_limit_watch` (ADR 0021) tracks one episode per
CLIProxyAPI deployment in `cliproxy-rate-limit-episodes-v2.json` (schema v2, key
`deployments`): when the limit started, the earliest announced reset, the reset
source (`reset_seconds`, `retry-after` or `reset_time`), a redacted last
upstream error, the newest probes and `probe_count`. A deployment is
`not_recovering` when its announced reset plus `grace_seconds` has passed while
the latest probe is still a rate limit, or when no reset was ever announced and
the episode outlived `unannounced_bound_seconds`. Once a rate limit is observed,
`availability_held` remains true through intervening 402/credit, 5xx and
unmeasured probes; none is reclassified as rate-limit-not-recovering, but none
releases routing eligibility until an `ok` probe clears the episode. A 402/credit
answer is `budget_exhausted`, a 5xx is `upstream_error`; a `hosted_vllm` "Too Many Requests" is an ordinary throttle
outside the `cliproxyapi-shared` credential and is never tracked.

Rules:

- Scope is CLIProxyAPI rows that are blocked or in a LiteLLM cooldown, plus any
  row with an episode. Other credentials are never probed and never tracked.
- The watcher never writes to the registry. Not-recovering deployments are
  compiled as unavailable by the plan (`unavailable_ids` unioned with Redis
  cooldown ids), so their groups leave the tiers until one probe answers; they
  are never deleted and the recovery sweeps restore them on their own evidence.
  A successful episode clear writes `auto-pool-replan-pending` so a maintenance
  run cannot consume the recovery signal before a successful plan publication.
  `plan_drift` includes Redis cooldown IDs, and the v2-aware `live.py` terminal
  fallback picker honors active episodes too.
- Every bound comes from `RateLimitPolicy` with documented environment
  overrides (`AUTO_POOL_RATE_LIMIT_{GRACE,UNANNOUNCED,BACKOFF_BASE,
  BACKOFF_MAX,PROBE_HISTORY}`); defaults reuse existing policy constants. Probe
  timestamps use the injected clock at response receipt, not the start of a
  sequential probe batch.
  Backoff doubles from the base to the cap and never delays the detection
  deadline. A preview writes nothing.
- The v2 state file is the only episode memory and survives restarts; a legacy v1
  file (ADR 0016, per-upstream) is read for migration but never overwritten, so
  rollback cannot destroy v2 history. An unreadable existing v2 file is reported
  and fails closed rather than becoming an empty state. The watcher,
  `--health-report` (read-only snapshot) and the `--watch` no-change line all
  read the same file, so one schema change must keep all three working.
- Absence of evidence is not evidence of absence. An empty `/model/info` read
  (`rows == []`, what `models()` returns on an unreadable registry) is an
  outage: the watcher keeps every saved episode, reports them unprobed with
  `registry_read_empty`, and writes nothing — an empty read must never delete
  episodes as `deployment_gone`, or the next tick would re-admit every throttled
  group without one answering probe. A migrated v1 episode carries the neutral
  `cooldown` scope, never an inferred `blocked`: the v1 record does not say how
  the deployment was held, and claiming blocked would end the episode on the
  first unblocked row without a probe.
- A recovery a sweep verified in this tick outranks the watcher's earlier
  verdict. The sweeps run after the watcher, so `cli.py` collects their
  `unblocked` actions and `rate_limit.reconcile_recovered` drops those
  deployments from the report (recording `recovery_sweep_unblocked` in
  `cleared`) before `unavailable_ids` and `plan_drift` run; `plan_drift`
  counts them as returning groups. Conversely, a healthy run's exclusion
  lists are its own measurements: `rate_limit.overlay_stored` falls back to
  the persisted lists only when the episode save (or read) failed, so a
  preview's fresh `not_recovering` verdict reaches the plan instead of being
  replaced by the stale saved list.

## Never generate `-2`/`-3` counters in `plan_lmstudio`, and verify live terminal fallback health

`extra_catalogs.plan_lmstudio` was the last remaining path that appended numeric
counter suffixes (`-2`/`-3`) on collision; it now disambiguates with `__`
upstream qualification (matching `plan_credential_models`) and an operation
qualifier only if needed, and `maintenance.rename_numeric_suffix_groups` also
covers `lmstudio_sync` rows. Separately, `SpendLogs` showed 145/172 (84%) live
errors hitting terminal fallbacks (`claude-fable-5-1` in a 14,661s Redis
cooldown and `gpt-6-luna` in a 49,093s cooldown) while `cursor-chat-bridge`
unblocked rows returned `auth_unavailable`. `live.py` (`--live-fallbacks`) now
deprioritizes groups whose unblocked deployments are all in Redis cooldown
(`maintenance.cooldown_lookup`) or active `cliproxy-rate-limit-state.json`
cooldowns, and `_probe_live_terminal` verifies the chosen chat terminal answers
`ok` (bounded to 12 probes) before rewriting 400+ fallback chains.

## Verify upstream Codex OAuth quota against CLIProxyAPI's cached cooldowns

CLIProxyAPI caches long `usage_limit_reached` cooldowns in RAM until the
originally reported `resets_at` timestamp (for example, `codex-5f6144b0` hit a
93h limit on 2026-12-18 with `resets_at=2026-12-22T17:51:36+09:00`). When
OpenAI resets the quota early (`chatgpt.com/backend-api/wham/usage` already
returned `allowed=true`, `limit_reached=false`, `used_percent=1%` since
2026-12-20 07:18 KST), CLIProxyAPI's local timer still ticks down smoothly
(`remaining=46h6m`), so timer-only checks report `stuck=false` and every Codex
model stays dark behind synthetic local 429s. `quarantine.probe_codex_oauth_quota`
and `quarantine.cliproxy_model_owners` now cross-check cooling native `openai`
Codex models against live `wham/usage` (requiring a paid account to be open
whenever paid credentials exist so an open free account cannot false-positive
on paid-only models) and flag `upstream_quota_already_reset`. Kept separate
from the pure detector, `quarantine.heal_stuck_cliproxy_cooldowns` resets
CLIProxyAPI once on `--apply` (throttled by `last_reset_at` in
`cliproxy-rate-limit-state.json`, which `cliproxy_rate_limit_watch` preserves)
before `blocked_recovery_sweep` and `cliproxy_recovery_sweep` so recovered
deployments unblock in the same tick; `reset_cliproxy_cooldowns` also injects
`XDG_RUNTIME_DIR` / `DBUS_SESSION_BUS_ADDRESS` so `systemctl --user restart`
works under cron/headless shells.

## Workstream A: recover capacity without alias or label artifacts

- A CLIProxy deployment cannot prove a direct pinned request while LiteLLM
  marks it blocked: the gateway answers `currently paused` before calling the
  upstream. A recovery sweep must health-check first, provisionally unblock,
  retry only the replica-reload `paused` response, require the exact serving-ID
  and a nonempty answer, then clear ownership markers after readback. Any other
  failure re-blocks it. Alias rows can repeat a target's deployment ID, so a
  retired redirect name must not protect the target by ID.
- A group-level probe does not identify which deployment failed. If the group
  answer fails, ask every live deployment separately and block only the
  deployments that fail; if they all answer, preserve them. Keep one when all
  fail, so a transient group answer never empties a route.
- `classification_prompt`, `tier_definitions`, `classification_examples`,
  `fallback_tier`, `tiers`, and `tier_model_configs` describe one compiled map.
  Build prompt sentences from the published tier list and reject any mismatch
  before the first gateway PATCH.
- Generated public model names never gain a numeric collision counter. On a
  collision, preserve the full upstream identity in an escaped qualifier; if
  that identity is itself occupied, refuse the ambiguous create. Keep provider
  suffixes out of public identity and keep already-owned public names stable.
- A router label is an operator choice, not a gateway built-in. Detect router
  rows from their complexity-router configuration or `auto_router/` route, and
  derive watched/excluded router names from those rows. Do not infer managed
  routers from an `auto*` prefix when registry evidence is available.
- An effort-suffixed group (`-high`, `-low`, `-medium`, `-xhigh`, `-max`,
  `-minimal`) is the same role family as its measured base group only when that
  base group exists in the same roster. Apply that identity in both the ranked
  source de-duplication and the role LP; a standalone model whose name ends in
  one of those tokens remains distinct.
## Watch unblocked CLIProxyAPI deployments and Claude OAuth quotas too

Checking only `blocked=True` rows misses stale CLIProxyAPI cooldowns as soon as
deployments are unblocked: LiteLLM routes around them via Redis cooldown while
their DB `blocked` flag stays `false`. `quarantine.cliproxy_rate_limit_watch`
now watches blocked rows, LiteLLM Redis-cooling deployments (`cooldown_lookup`),
already-tracked cooling upstreams, and one unblocked chat canary per native
OAuth owner (`openai`/`anthropic`), and `probe_cliproxy_oauth_quotas` verifies
both Codex (`chatgpt.com/backend-api/wham/usage`) and Claude
(`api.anthropic.com/api/oauth/usage`). When `heal_stuck_cliproxy_cooldowns`
resets CLIProxyAPI, `--maintenance --apply` touches `auto-pool-replan-pending`
and `--watch` bypasses its fingerprint skip so recovered models re-enter the
pool automatically on the very next tick. Cron runs from the dedicated
production checkout `~/auto-router-pool-production` on `main`, so the
development checkout's branch can never stop a tick.

## A published field name is matched by case, not spelling (ADR 0020 addendum)

AA renamed `frontierCode20` to `frontiercode20` without changing the eval, and
the exact-key `TASK_FIELDS` lookup measured `code` 0/73 on every tick, so every
tier that needs `code` was withheld. `aa._task_scores` matches exact case first,
then any case, and stores the canonical name. A cache-shape change that the
cached `numeric` can already answer is upgraded in place (`aa._upgrade`) and
answers at once. It is marked `upgraded_from` and owes one refetch for the rows
the old parser dropped, paid `aa.UPGRADE_REFETCH_PER_TICK` pages per tick,
oldest first: a schema bump that refetches every page in one tick is an AA fetch
storm.

## Workstream B: a short tier widens by a reported relaxation, bounded below

A tier shorter than `policy.tier_min_members` is no longer withheld outright.
`assign.relax_members` restates the tier as one elastic MILP
(`optimize.relax_membership`) and gives way in a fixed, reported order: the
score cell's ceiling first, then the tier's price-per-index cap (cost policy),
then the quality floor. Every relaxation lands in the plan's
`tier_relaxations` with its amount; a shortfall nothing can close is
`unrelaxable` and names the safety rule that caused it.

- **Safety rows are never relaxed.** Contract rejection, `availability_zero`,
  unsupported effort, a missing measurement and an operator `quality_floors`
  value are banned columns. A member the strict program admitted is `fixed`
  and keeps its rung.
- **A floor relaxes only down to the next measured anchor below it.**
  `tiers._cut_floor_below` gives a bound of zero when no anchor is below (the
  budget tier is the pool's bottom). An unbounded slack admitted a 40-point
  model into a 90-point tier in the first draft. The frontier counts an anchor
  *equal* to its floor as the tier beneath (`inclusive=True`): on a two-model
  roster the premium anchor equals the frontier floor, and the strict-below
  rule let the budget model fall through into the frontier.
- **The strict cell is unchanged.** The draft also moved every tier's ceiling
  to the next stronger anchor, which widened tiers that were not short and
  reported nothing. The ceiling stays `floor + _score_spread`; only a short
  tier widens, and only through the relaxation report.
- **Thresholds live in `policy.py`.** `$AUTO_POOL_POLICY` names a JSON file;
  unknown keys and invalid values raise `PolicyError` with the field name.
  `tests/test_policy.py` parses `assign`, `tiers` and `optimize` and fails on a
  numeric threshold literal (module constant, `band=`-style keyword or default,
  or comparison). Binary rounding (`> 0.5`) and the MILP status code are the
  only allowed literals.
- **A deployment's rate may sit on `litellm_params`.** LiteLLM enforces
  `rpm`/`tpm` from either `model_info` or `litellm_params`. Reading only
  `model_info` reported 0 RPM for the live tier members, whose only RPM
  (nemotron, 20 and 40) is on `litellm_params`. `limits.usable_capacity` reads
  both, counts one shared allowance (same credential or endpoint plus the same
  upstream model) once, and names blocked and unmeasured deployments by id.
  The plan reports the figure per router `before` (live map) and `after`
  (planned map).
- **A widened tier gets the normal managed handoff.** With two members,
  `ensure_tier_fallbacks` adds its leaf-group handoff between them; the `auto`
  router itself still carries no group-level fallback.
- **Temperature is never a tier setting.** A deployment inherits it from a
  sibling only through `extra_catalogs.INHERIT_PARAM_FIELDS` and declares
  support through `supported_openai_params`. `tiers.build` emits only
  `reasoning_effort` and `allowed_openai_params`, and a test pins that.

## GitHub CLI check polling

- Do not run `gh run watch` or `gh pr checks --watch` concurrently across agents, shells, or repositories. If a long-running watcher is necessary, serialize it: only one active watcher for the shared GitHub account.
- Prefer spaced one-shot `gh pr checks` calls, or `gh run list` followed by `gh run view <id>` for one run's detail. `gh run view` reports a single workflow run, not the PR's whole check matrix: a single run's success must never be reported as the PR passing all checks. Coordinate polling ownership, avoid tight retry loops, and never report an in-progress check as passed.
- Concurrent watcher traffic can trigger GitHub HTTP 403/secondary rate limits. Stop duplicate watchers, respect `Retry-After` or rate-limit reset and back off before retrying; distinguish rate limiting from authorization failure. Do not log out, rotate credentials, or re-authenticate merely because a poll returned 403.

## A withdrawn route is purged even when it is still registered (ADR 0020)

A pinned tool probe that answers 400 with a body naming a missing model
(`client.MODEL_GONE_MARKERS`: `unknown provider for model`, `model_not_found`,
`does not exist`, ...) is a withdrawal like a 404: `tool_verify._missing`
confirms it with a second pinned probe, deletes, reads back and writes the
removal ledger. LiteLLM's own `400 ... no healthy deployments for this model`
(`client.LITELLM_BLOCK_CONDITION`) is router state, never a tool verdict and
never a deletion. The ledger now stores the withdrawn `litellm_params.model`
routes per group, and every refresh runs `catalog.purge_removed` before
discovery: it deletes only rows whose route the ledger recorded (a sibling on
another route survives), reports legacy name-only entries as `unverified`,
never touches a router, and keeps the ledger entry. The plan output carries
`purge_removed`.

## Workstream D: Headroom balance across hosts (ADR 0019)

- Headroom is the `headroom-ai` compression proxy behind the LiteLLM
  `headroom-compression` guardrail. It is reached through the Traefik `headroom`
  entrypoint, and the Traefik file's `headroom` service is the only inventory of
  instances. Add or remove a host by editing that list through
  `--headroom-servers`, not by hand and not in code.
- `--headroom-servers ... --apply` refuses an added server that does not answer
  `/health` as healthy and ready. It backs the file up beside itself, rewrites
  only the server lines, and reads the list back. A removed server is never
  checked.
- `--headroom-check` reports health of each instance and of the entrypoint, the
  split measured from the Traefik access log, and a `server_without_traffic`
  problem when a listed instance gets no requests while a sibling has at least
  20. Judge balance from this report, not from the server list.
- `/v1/retrieve` is loopback-only in Headroom 0.43.1 and no proxy token is set, so
  CCR retrieval does not reach any instance through Traefik. Do not report a
  retrieval failure as a balancer fault until that is fixed.
- The `retry` middleware is for transport failures only. It is safe here because
  `/v1/compress` is a pure function of its body.
- Never put a host address or a secret in the repository or in the compose
  definition for this service. The remote container's environment holds
  `HEADROOM_*` settings only, with no API key.

## A scheduled readback is judged as a set of exact instants (ADR 0017)

`promotion.scheduled_receipt` is a function of the receipts, never of their
order or of the Python version. `promoted_at` and every scheduled `started_at`
must carry a UTC offset; `validate_plan` rejects an unreadable `promoted_at`
before `promote` touches anything. Instants are compared exactly, with the
fraction parsed as a rational, because `datetime.fromisoformat` truncates past
microseconds on 3.11+ and refuses them on 3.10. A malformed scheduled row fails
closed. Receipts tied at the earliest instant are verified only if all prove the
plan; otherwise the cause is reported as the full set, or `equal_earliest_conflict`
when they disagree, and no single receipt is selected. Do not invent a run id or
sequence tiebreak the receipt contract does not carry.

## Remaining quota is a dimension, not a post-exhaustion signal (ADR 0025)

- Every allocation program (roles, tier membership and fallback order,
  classifier, default, micro) charges a quota-governed model
  `expected USD * scarcity`, where `scarcity = max(1, pace *
  window_days, burn)` from the live OAuth probe (`quota.py`,
  `cli.quota_scarcity`; see the quota bullet below). Pace above 1
  conserves starting now; measured zero and use past the daily
  allowance are `x = 0`; a surplus never discounts below list price.
- A governed model with no measurement is charged the pool maximum
  scarcity, or barred when nothing is measured (`quota_unmeasured`).
  Never treat missing quota as unlimited, and never add a model-name or
  price literal to do quota work: the reading is measured per tick and
  reported as `quota_scarcity`.

## Construct measurement counts, and a partial plan publishes (ADR 0026)

- A model with a construct vector and no aggregate index is measured. It
  enters roles, membership, placement, classifier, default and micro on
  its construct coordinates. Never discard it as unrated, and never
  synthesize an aggregate score from constructs. On an aggregate floor it
  is missing the aggregate coordinate, which is a different report.
- Anchor ranks belong to the full measured population
  (`anchor_ladders` in `assign.roles`, built in `cli.py` from the
  reference population). A thin available roster never clamps a floor to
  its weakest model. Budget stays the weakest available measured model.
  A role whose floor cannot be reached stays unfilled and is named.
- Free quota is governed quota. An unmeasured free model is charged the
  largest measured scarcity or the measured demand to capacity ratio,
  whichever is larger, and is ineligible when neither is measured
  (`quota.compile_scarcity`). The free set is read before the role
  program runs.
- The classifier and the default are selected on the budget tier
  instruction floor (`instruction_floor`). No instruction measurement
  means no proof of rubric following, whatever the aggregate index says.
  Operator quality floors stay hard during relaxation.
- Publish a partial plan instead of retaining the previous live map:
  construct tiers are kept, the aggregate scale fills only missing
  tiers, and `tiers.fill_missing_tiers` fills the rest from the solved
  roles with a `partial_tier_fill` gap record per tier. Refuse the tick
  only when no router can publish. The summary `partial_plan` field names
  missing roles, partial fills and refused routers. The fill runs for
  every router in the plan, not only a router below the minimum tier
  count: gating it on publishability left `auto` without its code and
  complex-coding tiers and `auto-classify` without COMPLEX on
  2026-12-29, while routers below the gate filled every tier.
- A rung with no measured price is banned, not free, in the role
  program and in classifier and default selection. Pricing it at zero
  made an unpriced model the cheapest classifier and default on
  2026-12-29. A model measured as free is the exception in classifier
  and default selection, on the same terms as tier membership; a free
  model enters a role only with a measured zero price.
- The LLM classifier is probed with a real rubric question at its
  published effort before selection is final (ADR 0028). A group that
  fails is banned for that run and the solve runs again; publishing an
  unprobed classifier disabled tiering on 2026-12-29 while the plan
  looked applied.
- Effort adaptation is the reason `auto` exists (ADR 0027). A tier is a
  task kind at an effort band (`tiers.TIER_EFFORT_CAPS`); a model with a
  measured rung inside the band never publishes above it, a partial fill
  answers at the band, and tier floors are the anchor measured at the
  band, never the population peak. An easy request answered by an
  advanced model at high effort is a principle violation
  (`tests/test_effort_adaptive.py`). Excess effort is cost, priced by
  the measured reasoning multiplier, never a benefit.
- Quota scarcity charges the measured burn rate, not only the calendar
  pace, and the daily allowance is a bound, not a price (`quota.py`,
  ADR 0025 amendment 2026-12-30): `scarcity = max(1, pace * window_days,
  burn)` with `burn = (used / elapsed) / (remaining / time to reset)`,
  and cumulative use past `(days elapsed + 1) / window_days` (1/7 on
  day one of a weekly window) is `x = 0` until the next day opens. At
  the reset the old formula returned 1, so astra took every tier at
  list price and the Pro window reached 68% in 87 minutes on
  2026-12-29 (pace about 3x, burn more than 200x, both finite, and
  membership admitted it everywhere anyway). A model charged above
  list price is reserved out of any tier two sustainable models
  already fill (`assign._reserve_scarce`, reason
  `quota_pace_reserved`): usage-based routing shares traffic among a
  tier's deployments, so membership is allocation and fallback order
  conserves nothing.

- The daily quota allowance opens along a forecast demand curve, not
  evenly and not all at the day boundary (`quota.allowance_curve`,
  ADR 0032): cumulative use on day k is bounded by
  `(k + min(1, forecast_share + 0.35)) / window_days`, where
  `forecast_share` is the measured hour-of-day demand profile
  (`DEMAND_PROFILE_KST`, s1 SpendLogs 28 days ending 2026-12-30, peak
  22:00 KST) mass elapsed in the allowance day. The curve bound never
  exceeds the daily cap, so a wrong forecast cannot spend tomorrow's
  budget today; spending ahead of forecast inside the bound raises
  scarcity by the spent-to-forecast ratio (capped), relaxing as the
  peak arrives. Re-measure the profile before trusting it past a
  season; never replace it with a uniform profile, which is the
  morning-drain failure this closes.
- Quota control is elastic, not cliff-edge (ADR 0033): the intraday
  allowance curve follows a per-tick fitted demand model
  (`demand.py`, harmonic regression on SpendLogs hourly tokens with
  weekday, holiday and EWMA residual level; 80% prediction interval
  replaces fixed headroom; fixed profile is fallback only), past the
  curve scarcity grows exponentially in daily budgets overspent
  instead of blocking until tomorrow, and the composite public reset
  outlook (`codex_resets.py`: codex-resets.com scheduled/watch, codex-reset.com
  24h/48h forecast and status-history incident compensation,
  averaged where they speak)
  shortens the distribution period through
  `quota.effective_horizon`. A nearer reset is a shorter horizon,
  never a relaxation rule; it never lengthens the period, and both
  APIs failing leaves the account horizon unchanged. Credit both
  sources where their data is displayed.
- Quota resets and worth are append-only history, not state
  (`quota_history.py`, ADR 0025 amendment 2026-12-30): every applied
  tick appends its OAuth quota observations to
  `oauth-quota-history.jsonl`; a reset line records the actual reset
  instant (new window start, `next_reset_at - window_seconds`), whether
  it was early, the closing window's used share, and its worth in USD
  (`worth_usd`, the LiteLLM spend-log success sum over the closing
  window for the provider's native subscription deployments, plus
  `worth_full_window_usd = worth_usd / used_fraction`). Before this,
  the only persisted quota state was the overwritten exhausted-id list
  and the rate-limit episode file's latest announced reset, so the
  early Pro resets of 2026-12-29/30 left no reset record. Worth is
  measured for the model mix that ran, not a subscription constant; a
  provider with no native deployment or a free account sharing the
  paid deployments records `worth_usd: null` with a reason, never 0.
- Graded provider risk is shadow evidence, not an allocation input
  (`provider_risk_shadow.py`, ADR 0037): every tick appends a candidate
  Beta-smoothed quota-failure score per deployment to
  `provider-risk-shadow.jsonl` beside the live binary rule, and nothing in
  the role, tier, or fallback programs may read it until a later decision
  on shadow evidence promotes it. Current exhaustion is a separate state,
  never a probability of 0 or 1. Candidate exclusion is judged on the
  failure-probability 95% upper bound, not the mean. A deployment with no
  attempts is unmeasured, never strong. Prior strength comes from a nested
  time split inside the window, never from rows after the evaluation
  instant.

## Credential discovery isolates one bad route (ADR 0038)

A `model_group_alias` repeats its target's deployment under the alias name,
so `/model/info` lists one deployment id under several names. Credential
auto-discovery (`plan_credential_models`) collapses alias rows to one
representative before judging owned routes; counting them as duplicates
raised `ambiguous auto-synced route` and discarded a whole credential's
plan, so five credentials registered no new models on 2026-12-30. One bad
route or one credential's discovery error skips only that model or
credential, with the reason reported (`skipped_models`, `error_kind`
retryable/permanent); every other addable model still registers. Exact
owned duplicates converge by deletion, unproven duplicates are kept and
reported, and manual routes are never touched by discovery.
