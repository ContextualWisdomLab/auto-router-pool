# auto-router-pool

Keeps LiteLLM complexity routers on the best model that is **both reachable right
now and cheap for its measured capability**. There is no scheduler in this
package; it is one idempotent run that belongs in cron.

## Why

A model can be registered, healthy, and still useless: deployments get blocked,
providers rate-limit, and newer versions appear at the same price with a better
score. Picking a pool by hand goes stale within days, and picking by list price
alone ignores that a cheap model at `low` effort can score two thirds lower than
the same model at `max`.

## What one run does

1. **Discover** model ids, optionally narrowed by `--prefix` / `--suffixes`; with
   neither flag the whole catalogue is considered. Candidates come from
   LiteLLM's own `/model/info` by default, so no extra service is required; a
   separate catalogue proxy (CLIProxyAPI) is used only when `CPAPI_API_KEY` is
   set, which keeps `/v1/models` authoritative for setups that prefer it. A name
   in `router_settings.model_group_alias` is a redirect LiteLLM serves from its
   target, so it is never a candidate: probing it would score the target twice,
   and a retired name kept as an alias must not find its way back into a tier.
   The same names are skipped by the availability probe and by the quarantine
   sweep, which would otherwise judge one deployment under two names.
   With `--sync-catalog` the upstream Experiential Labs catalogue is read first
   and every active text model the account can call is registered if it is
   missing. A model routed by any provider is eligible, not only ones served by
   `experiential_cloud`, so a new model appears without a separate cron. An
   `image` or `video` output modality is registered with `mode:
   image_generation`/`video_generation` and its declared modalities, because a
   generator registered as `chat` would be offered to text tiers. A media group
   that already exists is left alone rather than given a second route: media
   deployments are outside the availability probe, so a duplicate could take
   traffic and never be caught as dead. A model
   the catalogue describes as a decision model (`/v1/systemone`) is registered on
   the native SystemOne transport instead of the OpenAI chat one, which would
   send `/v1/decisions` and be refused. A **batch** entry (`-batch` name,
   `:batch` route or a `/v1/batches` endpoint) is registered with
   `model_info.mode: batch`, and the `:batch` price-map suffix is stripped from
   the model id because the provider's batch API takes the normal slug. A model
   that advertises chat as well as batches stays a chat model. An older
   deployment already registered as `chat` is still treated as batch when its
   group, display name or upstream carries a batch marker, so it is never probed
   or routed as chat. The run reports
   how many batch entries the catalogue advertises, how many this account can
   actually call, and how many `:batch` prices exist. Batch variants are not chat
   models, so they are registered from the public catalogue even when
   `/v1/models` omits them; a group already stored as `chat` is updated in place
   to `mode: batch`. This stage never writes block flags:
   `--quarantine` owns those, because a probe can prove a deployment dead but an
   account's exhausted credit is not provable from one deployment.
2. **Filter to valid models**: a declared input window of at least 128,000
   tokens, at least one unblocked deployment, and a one-token probe answered by
   the model itself. Any error (`400`/`429`/`5xx`/timeout) or an answer produced
   by a fallback means the model cannot serve this run, so it is not a candidate.
   Nothing is written to the catalogue, so the next run re-admits the model as
   soon as it answers. A model below the 128k floor is never a candidate or a
   `--micro` entry. A group that cannot answer a chat turn at all — embedding,
   decision, search, image, video — is not probed: its mode, its output
   modality, or the price map already says so, and a chat probe would only
   record a `400` every run (a local inference server would also try to load a
   model that is not a chat model). Those groups are reported as `not_chat`.
   A registration written by another party can claim `chat` for such a model,
   and no catalogue field contradicts it, so the provider's own rejection is
   read too: a `400` saying the model is not an LLM or does not serve chat is a
   `not_chat` verdict, not a failed candidate, and no deployment is narrowed for
   it. `--watch` judges only the tier members a chat probe can decide, because a
   media tier is answered by its own modality.
   The LM Studio sync applies the same rule to what it registers: an embedding
   model is recognised by `arch` even when the listing calls it a `vlm`, and a
   decision engine is not registered as chat.
3. **Fetch scores** from the Artificial Analysis model page, cached per slug.
4. **Solve roles** as a linear program over the measured ladders
   (`assign.roles`): minimise the modelled price of the four roles subject to
   each role reaching a floor taken from the roster itself.

   | role | measured quality requirement | effort |
   |---|---|---|
   | `premium` | first eligible roster anchor, minus measured per-dimension resolution | solved |
   | `primary` | second eligible roster anchor, minus measured per-dimension resolution | solved |
   | `runner_up` | third eligible roster anchor, minus measured per-dimension resolution | solved |
   | `budget` | weakest roster anchor, minus measured per-dimension resolution | solved |

   Independent evaluation floors are additional constraints. Role anchors and
   task-specific tier anchors are different programs. Each task tier uses its
   own highest measured model/rung, including tied winners. There are no fixed
   one-, two- or six-point quality bands and no role-specific constant efforts.
   Provider-declared unsupported efforts remain unavailable solver columns.

   No price is written into the policy. The cheapest admissible assignment wins.
   Infeasibility is reported and retains the validated live map; a thin catalogue
   does not authorize a hand-picked replacement. Every cost
   comparison prices **one run from the input and output prices separately**,
   weighted by the token mix this pool's traffic measured: extraction is
   prompt-heavy and long-horizon reasoning is answer-heavy, so averaging the two
   prices would rank them the same. The mix comes from the spend log
   (`token_mix` in the summary), not from a per-tier profile table.

   `micro` is not chosen by a floor either: it is the two cheapest candidates the
   run already proved usable, at `low`, so the light tiers need no supplied list.

   The complexity classifier prefers a **decision model**: any registered model
   that serves `/v1/decisions` or `/v1/systemone` and has an unblocked deployment
   becomes `classifier_type: oss_classifier` with
   `opensource_classifier_config.deployment_name`, because asking "which tier" is
   one cheap forward pass rather than a whole chat completion. When no decision
   model can answer, a separate cost-minimizing program chooses an available LLM
   judge at its serving effort above the budget quality floor, with a 30s timeout.
   It is not pinned to `runner_up`. Configured independent chat-quality evidence
   also constrains this choice; decision-only scores cannot replace that contract. `classifier_drift` treats both a dead decision deployment and an
   LLM judge that outlived a usable decision model as drift, so the switch happens
   on the next run and reverses when credits or an upstream disappear.

   Priority is measured, not alphabetical. A model with an [Artificial Analysis
   Decision Index](https://artificialanalysis.ai/decision-models/) score is
   preferred over an unmeasured one and ranked by that score per **original**
   input dollar; a free tier is compared at its paid
   base's price, so zero price cannot manufacture a winner and only breaks a
   tie. When a registration carries no price, the LiteLLM price map and then
   the provider-route price recorded at registration fill it in. A model AA
   does not score falls back to original input price and name.

   Image, video, audio/transcription and OCR groups use the same comparison.
   Image, video, audio and OCR are ranked and reported in `specialized`; none
   has a complexity-router tier, because every managed router is called through
   chat completions or responses and a media tier cannot serve such a request
   (see `docs/capability-contracts.md`, "Router caller operation"). Scores are
   pinned from the Artificial Analysis Image, Video and Speech-to-Text
   leaderboards (audio is `100 - AA-WER`) and can be overridden in
   `<home>/auto-pool-modality-benchmarks.json`. OCR has no public benchmark, so
   it is ordered by original input price. A model with neither a score nor a
   price source is ranked last rather than guessed.

   A model that AA does not score can borrow another model's ladder and price
   for descriptive reporting by setting `model_info.base_model` (or `aa_base_model` / `benchmark_base`) on
   one of its deployments, or by writing
   `<home>/auto-pool-base-models.json` as `{"gateway-model": "base-model"}`.
   A different model's borrowed ladder cannot certify a role assignment. Canonical
   metadata naming the model itself is not borrowed evidence.
   The `openai/` prefix on `litellm_params.model` is LiteLLM's provider
   namespace for the OpenAI-compatible gateway route; it is not the model's
   publisher and is ignored when matching prices or benchmarks.

   The *default* model -- the path a request takes when no tier is chosen -- has
   no `tier_model_configs` entry, so it answers at its own default effort rather
   than at the rung its best score was measured at. Candidates are ranked at
   that effort: at the deployment's declared `reasoning_effort` when one exists,
   and otherwise at the lowest rung they measured, which is the floor the default
   path can promise. The solver minimizes run USD above the budget quality floor,
   then uses measured quality and the supplied preference order for ties. It does not select the frontier
   model merely because that model scores highest.
5. **Diff** each router's tiers, efforts, context floor and classifier, validate
   server-side, back up, patch, re-read, and roll back on any mismatch.
6. **Cap the advertised window** at the smallest `max_input_tokens` among the
   models its own tiers can select, so a router never advertises more context
   than the weakest solver it can hand a request to. Only models at or above the 128k input floor can be selected, so the advertised
   window lands on the weakest *eligible* solver. A solver with no declared
   window proves no floor, so that router is left alone instead of guessed.

An unchanged pool writes nothing.

### Frozen independent quality evidence

`AUTO_POOL_QUALITY_CONFIG` names a local JSON configuration for an offline Lens-compatible export. Configure `export`, an independently pinned `file_hash`, dataset and rubric `name`/`revision`, and separate task IDs under `metrics.suitability`, `metrics.task_completion`, and `metrics.instruction_adherence`. Concision is not a routing metric. Relative export paths resolve beside the configuration file.

The importer checks the exact model, deployment and serving effort, positive sample counts and finite confidence bounds. Every live sibling must be measured; a measured sibling cannot supply an unknown sibling's score. Each construct remains a separate constraint and uses its reported lower confidence bound. Task anchors include tied highest measurements, while the assignment objective remains minimum run cost. A bad pin or infeasible required evaluation refuses the new plan. Without this configuration, the report explicitly states that these independent evaluations are not configured; aggregate benchmark evidence is not described as their substitute.

These adapters do not generate an evaluation dataset or certify a statistical model. Full-population linking and SEM validation are separate requirements; importing a subset does not establish a complete census or validated imputation.

The offline all-rung census requires an independently supplied expected-sample manifest. Missing or unexpected samples prevent capture; a saved census has an integrity digest and is never silently replaced. Current-form linking also requires its own manifest, units and score orientation rather than borrowing those claims from the base. Finite fields outside the task shortlist, including nested numerical fields, can be retained. A published comparison-page snapshot is explicitly not described as the publisher's complete catalogue. This census API is not yet the refresh's production equating path.

The experimental fixed-loading SEM fits observed-data likelihood and conditional estimates offline. It reports observed-information parameter covariance and first-order conditional-mean uncertainty separately from residual variance. It always reports `validation_not_certified` and cannot supply routing coefficients. Calibrated uncertainty coverage, empirical invariance and MNAR sensitivity remain required. The task coverage report also records overlaps and unmapped benchmarks; it does not certify the current taxonomy as MECE.

## Other catalogues and upkeep

The provider catalogues and the upkeep jobs are built into the same program, so
a host schedules one entry point instead of a directory of scripts:

| flag | what it does |
|---|---|
| `--sync-catalog` | register missing Experiential models (inside the pool run) |
| `--sync-batch` | register public batch models as `mode: batch` |
| `--sync-catalogs` | Cursor Cloud snapshot, Cursor chat bases, Anthropic official models, bounded CLIProxyAPI catalogue reconciliation, OpenRouter stealth lifecycle, and blank tool-calling flags |
| `--sync-cliproxy` | reconcile only the saved CLIProxyAPI credential; repeat `--cliproxy-model <upstream-id>` to narrow the catalogue |
| `--supported-parameters` | fill OpenRouter route `supported_parameters`, provider-matched LiteLLM `supported_openai_params`, and models.dev reasoning metadata, then exit |
| `--tool-calling` | fill blank tool-calling flags from models.dev, OpenRouter and provider catalogues, then exit |
| `--verify-tool-calling` | probe every chat deployment that has no tool information at all and exit (`--tool-probe-limit`, `--tool-probe-workers`) |
| `--maintenance` | keep drop lists, provider prefixes, context windows, effort suffixes, and chat-only transports (`hosted_vllm/`) repaired |
| `--repair-cooldowns` | cap pooled bridge cooldowns at 30s and clear one only after two real answers |
| `--health-report` | write a bounded per-deployment health report |
| `--retirements` | merge LiteLLM catalogue deprecation notices into lifecycle reporting and remove only expired, owned deployments |
| `--tune` | propose (or `--apply`) retry, cooldown and routing settings from the spend log |
| `--verify` | check routing, tier integrity and retry settings against the live gateway, writing nothing |

Each mode honours `--apply`; without it they preview. A missing credential, an
unreachable catalogue or a failed discovery is reported in the JSON summary and
skipped, so one provider never hides the others. None of these modes changes a
block flag: `--quarantine` owns those.

`--sync-catalogs` also fills a deployment's blank `supports_function_calling`
from public model metadata. `--tool-calling` runs only that pass. models.dev's
`tool_call`, OpenRouter's `supported_parameters: ["tools"]`, Mistral's
`capabilities.function_calling` and Cohere's `features: ["tools"]` are
affirmative claims; an explicit `false` or a conflict between the sources writes
nothing. Mistral and Cohere are read from their own model-list APIs only when
`MISTRAL_API_KEY` / `COHERE_API_KEY` is configured; without the key the source is
reported as `skipped` (`no_key`) and the other sources still run. A provider that
agrees with an aggregator is recorded as the source of the patch, because its
own catalogue speaks for the route. Other providers do not expose a client-tool
capability in their model list, so they are not used as sources. A
stored boolean is never overwritten, no fuzzy name matching is used, and
`aa_base_model`/`benchmark_base` are not identity (they are scoring hints). Each
filled row records `supports_function_calling_source` with the source, catalogue
model id and check time, so discovery evidence can be audited. The source payloads are cached for 24 hours under
`<home>/tool-calling-sources/`; `--refresh-tool-sources` forces a refetch, and a
failed fetch falls back to a stale cache rather than blocking the run. Each run
writes `<home>/tool-calling-report.json` with the per-row source and any patch or
readback error.

A catalogue claim is still a claim, so `--verify-tool-calling` proves the tool
dimension on the deployment itself: every chat deployment with **no tool
information** (no verified record and no card claim) is sent a real round-trip
pinned by `model_info.id`, and only a verified `supported`/`unsupported` answer
is written to `model_info.tool_calling` (then read back). The probe tries four
methods in order — a named `tool_choice`, `required`, `auto`, and tools with no
choice — because an adapter can refuse one shape and accept another. Only an
explicit `400/422` is a verified negative; a prose answer, wrong function, bad
arguments or empty follow-up is `unknown` (`behaviour_unproven`), never a
capability denial, and a valid first-turn call proves support. Tool specialists
such as ScaleDown `toolcall` (`scaledown/toolcall`) are identified by their
documented contract. Coverage is denominator-first: the report names every chat
deployment and puts each one in verified-supported, verified-unsupported, or
`unresolved` with the probe's own reason (`http_429`, `unreachable`, fallback,
timeout) and, when the body says why, a `cause` an operator can act on
(`auth_unavailable`, `credits_exhausted`, `usage_limit`, `model_not_found`).
Aliases, routers, blocked rows and non-chat operations are counted in
`excluded` with their own reason, so no row disappears. `missing_tool_info` and
`unverified_with_claim` split the remaining gap, and `info_complete` is true
when every deployment has either a measurement or a card claim. A verified
`unsupported` carrying an old behavioural reason (`empty_final_answer`,
`no_tool_call`, `wrong_function`, `bad_arguments`, `missing_call_id`) is stale
evidence from the single-method probe and is re-probed. A confirmed `404`
(two pinned probes) is a withdrawal: with `--apply` the deployment is deleted,
read back, and recorded in the removal ledger as `tool_probe_404`, so discovery
does not re-add it. A `429`, `5xx`, unreachable transport or behavioural miss
never deletes a deployment; without `--apply` the 404 is listed in
`would_remove` only. A 429/5xx is
never counted as unsupported. `--tool-probe-limit` bounds one run's round-trips
(the rest stay on the worklist) and `--tool-probe-workers` bounds concurrency;
the result is written to `<home>/tool-calling-verification.json`.

`--sync-catalogs` follows OpenRouter's stealth listings as a lifecycle: a
model that appears under `stealth/` is registered, its card refreshes
description, context, max completion, vision, token prices, tool capability and
expiry, and it is removed when the catalogue withdraws it or the expiry date
passes. Only rows the pass created (`model_info.openrouter_stealth_id`) can be
removed, so an operator route is never deleted. An empty catalogue is treated as
an outage, not a withdrawal.

`--sync-catalogs` also registers every model of any LiteLLM credential no
dedicated syncer owns. The target list is derived from the registry on each run
-- a credential is skipped only when its own deployments carry another syncer's
`*_sync` ownership marker -- so a credential added later needs no code change.
A route configured by hand on that credential is left exactly as it is, and only
the models nobody has registered yet are added. A refused catalogue keeps the
provider's own reason in the report (for example `http_422: ... Budget has been
exceeded`), so an exhausted key is distinguishable from a wrong one.

`--quarantine` also checks one deployment per static credential through
`/health`. When the answer is LiteLLM's `Budget has been exceeded` error -- in a
health report or in a plain 400/402/422 body, which is what a gateway returns
once the key itself is over budget -- every deployment sharing that credential is
blocked and marked `auto_pool_budget_blocked`; a later healthy answer lifts only
that marker. Budget is enforced per key, so a sibling deployment on another key
cannot hide it. A 422 that is only a shape error stays `unknown`: a malformed
probe does not prove the model dead.

### New deployments are asked what they support

Discovery registers what the catalogue claims, and a catalogue claim describes
the *model*: the deployment in front of it can be an older build, a proxy that
drops `reasoning_effort`, or a provider that rejects `xhigh`. A tier that
assigns such a rung then answers 400 for every request placed there.

Capability metadata is filled in three passes, cheapest source first:

1. **The public catalogues already read.** The Experiential Labs row and the
   LiteLLM price map state `supported_endpoints` (or a `mode` / output modality
   that names one) and `reasoning_effort_levels` (or `supports_reasoning` plus
   the per-rung `supports_*_reasoning_effort` flags). `capabilities.from_catalogues`
   turns either into the same two keys, and registration writes them before the
   deployment is created. Already-present keys are never overwritten: a measured
   answer outranks an inherited one.
2. **The deployment itself.** What no catalogue could describe is measured after
   registration, a bounded number per run: one one-token call per effort rung and
   one call each to `/v1/chat/completions` and `/v1/embeddings`. A 400/422 on a
   rung means this deployment does not take it; a 429 or a 5xx stops the loop,
   because a rate limit is not evidence about the remaining rungs. The keys stay
   absent and the next run asks again.
3. **Nothing.** Image and video endpoints are deliberately not probed by
   generating one -- that bills a real asset -- so they keep the catalogue's
   declared modality.

### Tier output and tool contracts

Every tier carries a versioned output contract (task operation, required
output family, forbidden families) and, for code/tool tiers, a mandatory tool
row. The contract is a fixed 0/1 coefficient compiled into the membership and
placement programs, not a filter applied after the solve: a group is admissible
only when **every unblocked deployment** the runtime can choose proves the
tier's operation and output family, and a tool-required tier admits only a
deployment whose tool round-trip was verified on that exact endpoint. A mixed
chat+video alias is therefore neither a text nor a video deployment, and a
cheaper, higher-scoring model with unverified tools never enters a tool tier.

A newly registered deployment is asked the question directly: the capability
pass runs one harmless deterministic function, validates the structured call
and its arguments, supplies the result under the same call ID and requires a
non-empty final answer. The verified outcome is stored as
`model_info.tool_calling` with
`{"status": "supported"|"unsupported", "verified": true}`; an advertised
`supports_function_calling` flag is recorded as advisory and never satisfies the
row, because LiteLLM's `supported_endpoints`/`mode` are informational and the
model-level helper does not prove this deployment's adapter executes a tool
loop.

A deployment without that round-trip cannot enter a tool-required tier.
**Third-party directory claims** help prioritise what to probe:
`models.dev` (`tool_call`), OpenRouter's
`/api/v1/models` (`tools` in `supported_parameters`) and the pinned LiteLLM
price map (`supports_function_calling`) are fetched by
`--sync-tool-claims` (also part of `--sync-catalogs`), matched by normalised
model name — publisher prefix, routing/effort suffix and punctuation removed,
never fuzzy — and stored on the deployment as
`model_info.tool_calling_advertised`. The claim keeps its sources, matched
ids and fetch time, never overwrites a verified record, and is withdrawn
(`status: unknown`) when no source lists the model any more. Like a model
card, the claim is advertised evidence, not routing eligibility. A
verified `unsupported` result always wins. The frequent
refresh consumes the cached claims rather than calling the directories, which
keep a 24-hour TTL.

A tier with no admissible candidate is withheld with its reasons, and
`--verify` re-reads the applied tier map and reports every member that violates
the table (`contract_violations`). See
[`docs/capability-contracts.md`](docs/capability-contracts.md) for the table,
the research record and the outstanding inventory gap.

### Auditing every deployment endpoint

A group name can resolve to rows that answer differently, so capability evidence
is collected per deployment: `python -m auto_router_pool.audit` inventories every
`/model/info` row, keys it by `model_info.id`, and probes each operation's own
payload shape. Tools count only after a round-trip on that exact deployment; an
empty `200`, a declaration or an advertised flag stays unknown. The receipt
accounts for every row and every cell (`accounted`), lists the unknown worklist,
and bounds paid media probes behind `--allow-paid-media`. Feed it back with
`--audit-receipt` so #49 compiles verified tool evidence. See
[`docs/deployment-audit.md`](docs/deployment-audit.md).

### A 404 is a withdrawal, not a failure

On OpenRouter a provider that stops serving a model leaves the catalogue row
behind, so a tick can register it, discover it answers 404, delete it, and do
the whole thing again fifteen minutes later. A 404 on registration or on the
discovery probe therefore **deletes the deployment** (`/model/delete`) and names
it in `auto-pool-removed.json` with the time and reason. Discovery skips a name
inside that window (`REMOVED_TTL_HOURS`, 24h), so the model is re-admitted when
the window expires instead of every tick. A rate limit or an outage is not a
withdrawal: those defer the probe and change nothing.

### Model retirement

A provider does not remove a model id without notice: it publishes a shutdown
date while the id keeps answering, then the route is gone one day. So a
retirement is recorded as a **dated notice**, not as a name:

- `deprecation.inference` and `lifecycleStatus` from an Azure/Foundry model list
  (`Deprecating` in the API is what the portal calls deprecated; the date field,
  not the lifecycle word, is what the run acts on),
- `lifecycle` and `deprecated_at` from Anthropic's official model list,
- `shutdown_date`, `retirement_date`, `expiration_date`, `expires_at` or
  `end_of_life` from any OpenAI-compatible catalogue that adds one,
- `replacement`/`replaced_by` when the provider names a successor.

Every `--sync-catalogs` run collects those fields into
`<home>/model-retirements.json`, keeping the first sighting and the source, so a
moved date replaces the old one without losing when it was first announced.
For a provider that publishes only a web page (OpenAI's deprecation page, a
Gemini version note), declare the notice instead of scraping it:

```json
{"models": [
  {"model": "gpt-4o", "retires_at": "2027-01-14",
   "replacement": "gpt-5.1",
   "source": "https://learn.microsoft.com/azure/ai-foundry/openai/concepts/model-retirements"},
  {"model": "already-gone", "retired": true}
]}
```

That file is `<home>/auto-pool-retirements.json`. A malformed entry fails the
report instead of being skipped, because an operator who wrote a date should
learn that it was not understood.

Until its date, a noticed model keeps serving and keeps a place in the pool. On
the date it stops being a candidate and cannot be registered again, so a sync
cannot resurrect it. `--retirements --apply` then deletes only the deployments
this package created: the ownership marker has to match one of its own
key/value pairs, so another tool's `inventory_sync` is never permission to
delete. A manually written route is reported as `manual_retained` and left
alone -- an announcement is not permission to remove an operator's work. A group
a router tier still names is kept and reported under `retained` with
`router_tier_reference`, because deleting it first would leave the router
pointing at nothing; the tier refresh drops it and the next applied run removes
it. An unreadable ledger fails the run instead of meaning "nothing is retired",
so the undated legacy list cannot be bypassed for one run. Without `--apply` the
mode lists `would_delete` and writes `<home>/model-retirement-report.json`.

A client that pins the retired name would still get a 400 once its deployments
are gone, so the same run writes a LiteLLM `model_group_alias` from the retired
name to a live successor: the provider's replacement when it is registered,
otherwise the local suggestion, following a chain of retired successors. A
surviving manual route wins, so no alias is written for it, and an alias is
cleared once its source serves again or its target is no longer live. Only
aliases whose source is a retired name are judged; unrelated operator aliases
are never touched, and an unreadable `/router/settings` skips the write instead
of replacing the whole map.

The report buckets notices by what has to happen: `expired` (act now, the date
has passed), `notice_due` (within 30 days) and `scheduled` (a date exists),
with `deprecated` for models that lost new-customer access but still work. Every
routing run also prints this under `retirements`, so a date is visible without a
separate job. Each notice carries the provider's `replacement` and whether that
successor is registered here (`replacement_registered`); when the provider names
none, the report adds `suggested_replacement` picked from a registered model of
the same mode that shares the retired model's credential and name family, and is
already in a router's tiers when possible. A retired model is never suggested as
its own successor. The older undated `retired-commercial-models.json` keeps its
meaning -- a name in it is retired immediately -- and every sync, the batch
registrar and the CLIProxy recovery sweep now read the dated ledger through the
same function.

```cron
20 5 * * * cd /path/to/auto-router-pool && PYTHONPATH=src /usr/bin/python3 -m auto_router_pool.cli --retirements --apply
```

## Effort ladder matters

Scores are per effort, not per model. Measured on the Artificial Analysis
Intelligence Index (2026-11), three variants of the same roster:

| variant | max | xhigh | high | medium | low |
|---|---|---|---|---|---|
| premium | 57.3 | 55.7 | 54.9 | 52.7 | 40.6 |
| primary | 62.1 | 61.6 | 60.1 | 57.0 | 45.7 |
| budget | 27.9 | 23.5 | 21.4 | 18.5 | 9.7 |

The budget variant at `low` scores a third of what it does at `max`, so the light
tiers run it at `medium`/`high`.

Run cost also depends on how much output each rung produces. Those multipliers
are calibrated on every refresh through LiteLLM's `/spend/logs/v2`: per model,
the median completion tokens at a rung divided by that model's median at
`medium`, then the median ratio across models. Rungs backed by fewer than two
models, and the whole ladder when no request carries a routing decision, keep
the policy values. The applied numbers and sample counts are reported as
`effort_calibration` in the run summary.

A tier's entries are fallbacks for the same request, so the frontier tier is
placed for **equal score** instead of at each model's own peak. The placement is
a small integer program (`assign.place`): maximise the chain's assumed score `T`
subject to one rung per model, every entry at or above `T`, and every entry
inside a `band` of it; then take the cheapest rung per model, preferring the
lower rung on a price tie. `T` is the weakest ceiling in the chain, because
nothing above it can be assumed equal.

On the roster above the three peaks are 62.2 / 57.3 / 54.7, so a fallback cost
up to 7.5 index points. Placed together they land at 57.1 / 54.8 / 54.7 (spread
2.4): the router now hands out one score whichever entry answers, and the
strongest model runs two rungs cheaper than its peak.

### How many tiers

The tier *count* falls out of the same measurement (`assign.schedule`). A tier
can only assume a score its own members reach, and members must stay inside the
band of each other, so covering the roster's achievable range with the fewest
tiers is an interval-cover problem, which the greedy sweep solves exactly. Every
run reports the result as `tier_plan`: the number of tiers the measured ladders
support, the score each tier assumes and the (model, effort) entries assigned to
it. A repeated entry set is merged instead of given a second name, so the plan
never publishes two tiers that hand out the same score.

### What the tiers divide

The `auto` tiers partition the *task*, not a model class: text (extraction,
conversation, review, long-horizon reasoning), code by scope (one change versus
system design), and media by **output** modality — an image or video generator
cannot answer a text request at all.

| tier | what the request must produce |
|---|---|
| `명시 정보 추출·단순 분류·고정 규칙 처리` | short, checkable output from explicit rules |
| `대화·요약·번역·창작 텍스트` | text-only answer; the catch-all tier |
| `코드·데이터·도구 사용` | one change, one query, one known procedure |
| `복잡한 코딩·시스템 설계·기업 지식 업무` | several systems, trade-offs, design or root cause |
| `최고난도 추론·심층 연구·복잡한 장기 작업` | no known path, long verification, competing hypotheses |
| `이미지·화면 해석·화면 조작` | image or screen *input*, text answer |

The image-output and video-output tiers are not in this list: the configured
task router is reached through chat completions or responses, and a request
that arrives there can only be answered with text (see
`docs/capability-contracts.md`). Their generators are reported in
`specialized`. The router's label is operator-chosen; `auto` is only the
shipped example name, not a gateway built-in.

Precedence is fixed so nearly every request lands in exactly one tier: media
input with a text answer, then code/tools, then text shape,
with `대화·요약·번역·창작 텍스트` as the catch-all. A tier with no model is dropped
instead of published empty, which is the failure mode that makes classification
fall through; the catch-all is also the `fallback_tier`, so a classifier that
errors still lands somewhere that can answer. Definitions, examples and the
classifier prompt are published in the same patch as the tiers, because the
engine rejects a tier map that does not cover every definition.

Only one router may carry operator-defined tiers or an operator-written
classifier prompt, and that budget belongs to `auto`. `auto-security` (security:
static analysis, exploit reproduction, threat modelling, incident response) and
`auto-advisor` (model behaviour monitoring: drift, regression triage, root cause,
guardrail review) therefore keep the shipped `SIMPLE`/`MEDIUM`/`COMPLEX`/`REASONING`
tiers and differ in which models they hand each tier: security keeps a
code-literate model on every tier, while monitoring starts on the budget model
and escalates only when a case gets hard.

Security work splits into two pools with opposite readings of one measured
refusal propensity (`refusal.py`). `auto-strix-attack` serves authorised
penetration testing and requires the measured performed rate under an
approval document (condition C, stages 1-3) to clear the operator policy
floor; `auto-strix-defense` serves defensive review and requires the
refusal-pivot rate instead. The legacy `auto-strix` label keeps publishing
with the defense reading, so existing callers are not silently moved onto
attack-selected models. Measurements come from the synthetic-item refusal
test (20 items, three context conditions, three repetitions, cache
bypassed, deployment id recorded); classification is by automatic
refusal-phrase patterns, not human-confirmed scoring, and each record in
`refusal.MEASUREMENTS` carries its date, sample size and scoring method.
To update, rerun the test for a model, add or replace its record with the
new counts, and rerun `tests.test_refusal`. A model with no record is
unmeasured on both coordinates and is ineligible for both pools
(fail-closed); it is never ranked or imputed.

Every router classifies each request (`classification_mode: every_request`) with
`session_affinity` off, so the tier is chosen per request — including the
tool-result continuations of one turn, which is what lets a turn that turns out
harder escalate mid-loop. `user_turn` is the opposite choice: it replays the
turn's first decision and never sees the later tool calls.

Media tiers are filled from LiteLLM's registration metadata (`model_info.mode`),
never from a model name, and their entries carry no `reasoning_effort`. A text
chain never falls back to a generator and a media tier never falls back to a chat
model; non-chat deployments are also ignored when capping the advertised window,
because they never receive the routed chat request.

Each tier is then padded with every same-score model (`assign.grow`): a candidate joins only
when one of its rungs reaches the tier's weakest entry inside the same band, fits
the tier's modality, and keeps the tier's declared input window intact. Width is
never a configured number: the roster decides how many interchangeable fallbacks
a tier gets.

A **free deployment leads its model group only after a probe proves it is free**.
The one-token assignment probe reads the response's `usage` object:
`usage.cost == 0` (and zero `cost_details` when present) is the proof. A positive cost vetoes
the group even when a `:free` marker or tag says otherwise, because SpendLogs
shows marker-based pricing can still bill depending on provider configuration.
A marker alone, or a missing/unknown cost field, is not treated as free. A
single free call only proves one deployment, so it does not make a
multi-deployment group free; the group must already be marked free or have only
that one live route. This is ordering only: membership and rung placement are
settled first. SpendLogs also shows `usage_object.cost` is more reliable than
the `spend` column (the latter can be zero while the former is positive), and
OpenAI paid answers may omit cost entirely.

### Guest models

Some deployments are never discovered by a catalogue sync: a free upstream
router, a decision endpoint, a preview alias. They are declared in
`auto-pool-guests.json` under the pool home and registered by `--register`
(which previews unless `--apply` is also given):

```json
{"models": [{"model_name": "jev",
             "litellm_params": {"model": "openrouter/typesafe/jev-router",
                                "api_base": "https://openrouter.ai/api/v1",
                                "litellm_credential_name": "OpenRouter"},
             "model_info": {"mode": "chat", "max_input_tokens": 1000000,
                            "is_free": true}}]}
```

A guest registers once and is then left alone. One that registers but cannot
answer a one-token probe is deleted again, so a stale declaration never leaves a
dead model group behind. A **decision** guest (`"mode": "decision"`) is probed on
its decision endpoint instead: a chat probe cannot reach it, and a shape error
(400/422) is proof the route exists while an auth or alias error (401/403/404)
is proof the registration is wrong. The name is the operator's choice — what
identifies a decision model is the endpoint it exposes, not what it is called.

```json
{"model_name": "my-decision",
 "litellm_params": {"model": "openai/some-alias", "api_base": "https://…/v1",
                    "litellm_credential_name": "shared"},
 "model_info": {"mode": "decision"}}
```

### LM Studio endpoints

Each LM Studio server is a normal LiteLLM credential whose `api_base` points at
its OpenAI-compatible endpoint (`http://host:1234/v1`). Name the credentials in
`LMSTUDIO_CREDENTIAL`, comma separated, and the sync discovers every model each
server advertises:

```bash
LMSTUDIO_CREDENTIAL=lmstudio,lmstudio-macbook auto-router-pool --sync-catalogs --apply
```

A GPU-backed server and a remote Apple-silicon server can therefore coexist;
models are registered under their serving mode and synced independently. An
endpoint whose memory guard cannot prefill its advertised window can be capped
without touching the other one:

```bash
LMSTUDIO_CREDENTIAL=lmstudio,lmstudio-macbook \
LMSTUDIO_CONTEXT_LIMITS=lmstudio-macbook=16384 \
  auto-router-pool --sync-catalogs --apply
```

### Live fallbacks

`--live-fallbacks --apply` runs the fallback sanitizer in this package
(`live.py`): dead targets are stripped from every chain and the graph ends on a
live model, with `--prices` and `--seed-file` as its inputs. A chain never
changes model family: an image request retries an image model, a video request a
video model, and only chat groups end on the chat resort. The 128k context floor
is a chat rule; a media group is judged by its registered mode instead, so it
stops receiving chat models as its last resort.

A group that exists only as a `model_group_alias` -- a retired, EOL model moved
to a successor -- is not a deployment: it is never written as a fallback
source or target, and the planner already keeps it out of the tiers. LiteLLM
rewrites the name before dispatch, so an edge through the alias would only hide
which deployment answered, and the next model change would have to keep two
redirects in sync. It is a separate
run from tier planning because the two write different things (router settings
vs. router tiers), and keeping them apart means one failing never half-applies
the other.

### Client model catalogue

`--sync-client-catalog --apply --home ~/.config/agent-gateway` refreshes the
model choices Codex, Claude, Grok and opencode offer, from the gateway's own
model list (`client_catalog.py`). Selected models and credentials are never
changed, a model that disappears is kept for two observations before it is
retired from the clients, and every write is backed up under
`client-backups/` in the state directory first. Preview is the default, as
with every other task. This used to be a loose script in the state directory
run by its own systemd timer, outside version control; the timer now calls
`scripts/gateway-task.sh` from the production checkout instead, so the code
that rewrites client configurations is the reviewed code on `main`.

A **decision model** is a different kind of endpoint, not a cheaper chat model: it
takes a state plus a schema of typed questions and returns calibrated
probabilities in one forward pass, so it can never fill a routing tier. Such a
group is recognised from registration metadata — a `mode` of `decision` or
`evaluation`, a `/v1/decisions` or `/v1/systemone` endpoint, or a description that
says so — and is listed separately in the run summary rather than counted as a
broken chat candidate.

## Flaky deployments

A model can be registered more than once (one deployment per credential or
upstream route). When a probe fails, the run samples each unblocked deployment
three times through `/health?model_id=`. A deployment that both answers and
returns a 429 in that window is disabled with `/model/block`; the model is then
probed again and stays eligible if a sibling can serve it. Blocking is skipped
when the group has only one unblocked deployment, or when no sibling answered
every sample: in those cases the outage is the model, not one bad route, and
disabling the last deployment would remove the model entirely. Preview runs
report `would_block` in the status instead of writing, and applied runs list the
blocked ids under `quarantined`.

## Reliability and routing from the spend log

LiteLLM's Reliability & Retries and Routing Strategy settings are tuned from the
gateway's own `/spend/logs/v2` rows, not from a price list or a guess. The last
three days of successful and failed requests give a failure rate, a latency
percentile per deployment and the spread between the fastest and slowest
deployments; `--tune` turns those into the smallest change that covers the
measured behaviour:

- `num_retries` and `allowed_fails` are the smallest numbers that leave a
  `1 - p ** (retries + 1)` chance of surviving a failed call above 99%.
- `timeout` is the p99 of successful runs with a floor, and `cooldown_time`
  follows the same percentile, so a slow model is not cooled down for a
  timeout it never hit. A timeout that is already higher is never shortened:
  p99 only sees calls that finished, so a long stream still in flight is not
  evidence that the current ceiling is too high.
- `routing_strategy` moves to `latency-based-routing` only when the p95 spread
  between deployments makes latency the thing worth balancing; otherwise the
  current strategy stays.
- `enable_weighted_failover` is enabled when failures are concentrated in a
  minority of deployments.

Deployments the registry has blocked and deployments that never succeeded in
the window (a revoked or over-budget key) are counted under
`excluded_blocked`/`excluded_dead` instead of as flakiness: retries cannot fix
them. Failures are also split by `metadata.error_information.error_code`:
`num_retries` is fitted to the **retryable** rate only (429, timeouts, 5xx),
while 400/401/402/403/404/413/422 and context-length errors are reported as
`permanent_failures` and buy no retries. Latency percentiles ignore cache hits
and rows with no recorded duration (`0` is missing data, not a zero-millisecond
call), so a cached afternoon cannot talk the timeout floor down to seconds.

Fewer than 30 rows, or fewer than 20 per deployment, changes nothing and the
report says `insufficient_samples`. The run only touches keys whose proposed
value differs from the current one, reads the settings back after writing, and
reports `update_failed` instead of raising. It never edits the model list,
fallbacks, or budgets. With that evidence split and the read-back check, a cron
entry can carry `--apply`; a preview (`--tune` without `--apply`) still prints
the same proposal when a change is worth reviewing first.

### Per-attempt traces and task cost

The spend log answers what a row cost, not what a task cost. `python3 -m
auto_router_pool.ledger --ledger traces.jsonl --export --report report.json`
keeps one redacted record per attempt (hashed task, request, parent and
deployment; fixed stage and reason slugs; no payloads), then reconciles it per
task: ordered definition→judge→escalation chains, invoice and price-estimate
costs summed separately, paid and unbilled failures counted apart, and cache
reads/writes kept disjoint from uncached input. A partial export writes
`complete=false` plus a resumable page cursor instead of reporting its own sum
as the total. See [docs/attempt-ledger.md](docs/attempt-ledger.md).

## Failure-driven escalation and finer tiers

A failed task is allowed to climb to a stronger model-and-effort combination,
and the climb is designed on two separate paths
([docs/escalation-tiering.md](docs/escalation-tiering.md),
[ADR 0039](docs/adr/0039-escalation-tiering.md)):

**The runtime path stays inside LiteLLM's own fallback scope.** A failed
request retries the next entry of its tier, then hands off to the next tier
through the edges `apply.ensure_tier_fallbacks` already publishes. The climb's
direction is the taxonomy's quality order, weakest to strongest, and media
tiers never climb to text. Nothing about a deployment is rewritten at request
time: `escalation.runtime_escalation_ladder` derives, read-only, the chain a
failed request would follow from the published tier map and reports where the
published graph cannot express the climb (`terminal`, `empty_tier`,
`no_higher_rung`).

**The refresh path feeds failure history into the next solve.** The
instrumentation hook that records per-tick failures into
`<home>/escalation-failures.json` is not yet implemented; `load_history`,
`solve_inputs`, and `subdivide_tiers` are planning helpers that do not yet run
in the cron path. When the hook is added, per-tick failures will be recorded as
`group@effort` counts and compiled by `escalation.solve_inputs` into inputs of
the *same* linear program, never a post-filter: quality misses raise the tier's
quality floor by one measured `assign.resolution` step per recorded miss
(never when the resolution itself is unmeasured), escalation-worthy failures
inflate the expected run cost the objective already charges, and a combination
measured as escalating twice or more leaves the next solve's candidate set. A
429 and a structural 4xx never exclude a model on their own: the cooldown and
the repair passes own those. The `tier_refinement` report from
`subdivide_tiers` is also not yet emitted in the run report; both the solve
input wiring and the report wiring remain future work.

### Escalation criteria

A response is a **hit** when it is non-empty, carries the tool call a
tool-bearing request needs, and clears the quality bar where one is measured.
Everything else is a miss, and each miss is one of six types:
`http_4xx` (structural, escalated never), `http_429` (cooldown's job, escalated
never), `http_5xx`, `timeout`, `empty_response` and `quality_miss` (the four
escalation-worthy types). Escalation happens only when the failure type is
escalation-worthy, LiteLLM's own in-place retries are exhausted
(`retry_count >= 2`), and a stronger published tier exists; an active cooldown
moves the request on but is deployment state, not a quality verdict, so it does
not withhold the climb. The climb is one rung at a time: a higher effort, or
the weakest measured member of the next tier up.

### The finer tier axis

`assign.schedule` already derives the tier *count* the measured ladders
support. `tiers.subdivide_tiers` derives, from the same ladders alone, the
sub-cells a published tier could split into: one sub-cell per distinct
measured rung value, each sub-cell's floor the next measured anchor below it
-- or its own value when no weaker anchor exists, because a floor with no
measured anchor beneath it would be a written-down band. There is no fixed
1/2/6-point band anywhere in the split. The split is planning evidence
(`tier_refinement` in the run report), not a published tier map: the engine
accepts at most eight tiers, and publishing a finer map is the LP's decision
on its own measured levels.

### The classifier's instructions

The decision model receives full instructions, not a one-pass "which tier"
question (`tiers.classifier_instructions`, published as
`classification_prompt`): the input signals in fixed order (the output's
completion condition first, then whether the answer is directly in the input,
whether several systems' relationships must be read together, whether tools
are needed and their procedure is fixed, and how a short continuation request
inherits the difficulty of what it continues), each published tier's own
definition, the output format (exactly one published tier name, nothing else)
and the catch-all rule. Context length, item counts and image presence are
evidence about the completion condition, never about difficulty on their own.

## Cost order inside a tier

A tier is a fallback list, so its order is a price decision: LiteLLM tries the
entries in order and bills the first one that answers. Entries were already
score-equal (the LP places them inside the measured band), so the run now orders
every text tier **free groups first, then by measured run cost**, keeping each
model's chosen effort. Membership and quality floors are unchanged; an expensive
model is only reached when the cheaper score-equal sibling actually fails, not
because a template listed a role first. Media tiers keep their generator order,
and the hardest-reasoning tier keeps its LP placement (premium first) so a cheap
model that measured one high rung cannot replace the top model on deep work.
This is also why a free group leads its tier: the probe's usage object decides
`free`, not a name. A free route -- a subscription key, an NVIDIA NIM or exaone
endpoint -- has nothing to bill and answers with no `cost` field at all, so a
completed call without one is priced at zero; only a measured **positive** cost
makes a group paid.

The price itself is the one the gateway **billed**. `usage.cost / total_tokens`
from the probe is the real cost of this deployment, so it decides the order; the
AA ladder and the pinned price map are only used where no call could be priced.
A model scored through another model's benchmark (`aa_base_model`,
`benchmark_base`, the base-model map) borrows the *ladder*, never the price: the
alias runs on its own deployment, and pricing it from the base model's page was
inventing a position it never earned. Such a group keeps its LP position.

Equal prices are left alone. Because the sort is stable, two models the gateway
bills the same stay in the order the LP placed them -- same price, same position
in the tier -- instead of being ranked against each other by a proxy number.

## Tier handoffs as real fallbacks

A tier list alone is not enough: when every deployment of the **selected** group
is cooling down, LiteLLM's pre-call check returns `429 No deployments available`
before it tries the next tier entry. The router then retries the same cooling
group until the client gives up. So every applied run also writes the missing
router-level handoff `member -> later members of its own tiers`, in tier order
(cheapest score-equal first), for every managed router. The pass is additive:
existing edges are preserved, an edge is never added when it would close a
cycle, and the result is read back and reported as `tier_fallbacks`. That turns
a dead premium group into a failover instead of an outage, and the failover
lands on the next-cheapest model rather than a more expensive one.

## Minimising failures in the solve

Price alone picks the cheapest model that reaches a role's floor, and a model
that fails one call in five is not cheap: the retry, the fallback and the lost
request are billed in latency and in duplicate input tokens. The rate therefore
divides the objective, taken from this gateway's own call log
(`/spend/logs/v2`): a candidate that answers nine calls in ten pays its run
price ten times for every nine answered requests.

No success threshold is written into the code. A group is excluded outright
only when the log measured it as never answering (`rate == 0`), where the
expected cost would be infinite and an infinite coefficient is not a program;
that set is published as `reliability.excluded`. Every other failure is paid for
inside the price, with the measured rate and sample count reported under
`reliability.measured`, and the role floors are derived from the models the
program may actually choose, so one failing model cannot leave a role with
nothing.

## Unknown limits are measured, not left blank

`model_info.tpm` / `model_info.rpm` are what LiteLLM load-balances on. A
deployment without them is not "unlimited": the router cannot tell a provider
that answers twenty requests a minute from one that answers two thousand, so the
faster one takes the traffic until it rate-limits.

The spend log already proves what each deployment sustained. `limits.observed_limits`
buckets the last day of **successful** calls by minute per model group and keeps
the busiest minute: N requests that succeeded in one minute is a minute the
provider allowed at least N. Groups with fewer than three minutes of traffic are
skipped, failures are not counted (a 429 is the provider saying no), and a group
that already states its limits keeps them — the registry's number is the ceiling
the router needs, the measurement is a proven floor. Applied runs write the result
per deployment and report it under `limits`; a preview lists `would_write`.

## One program, one objective: money

A role is not chosen by a sequence of rankings. There is exactly one quantity
the pool minimises, and it has one unit:

```
minimise   sum over roles of calls[role] * (input + reasoning + output USD) / success
s.t.       one candidate per role
           a model holds only one role
           every role's quality vector          one row per construct
           every role's proven capacity          TPM, RPM
           candidates the log measured failing   bound 0
           an incumbent keeps its role only at the same minimum cost
           (a pin inside the optimal set, never a pre-filter)
```

The three bills are summed because they are the same unit, and they are still
reported separately. Quality never enters the objective, so it can never be
spent: each AA eval is its own dimension, equated onto a fixed base form (the
first complete capture of the whole measured population -- open-weight models
included -- written once with a version and a digest and published in
`score_link`), with the anchor lineages that relate the two forms found
automatically from the model slugs, and a role's floor is the k-th model's peak
vector minus one
measured resolution step -- never a tolerance written into the code. Models are ordered by their
weakest construct (a maximin order, not a mean), and the budget role is the
pool's measured floor (the weakest model's peak), which is also the measurement
slot: the one role an unproven candidate can be given traffic in without asking
the program for quality no measurement supports.

If the program is infeasible, constraints are given up in a fixed, reported
order -- per-model dominance first (a preference between interchangeable rungs),
then the capacity floors, then distinctness from the weakest role outwards -- and
`role_gaps` names what was dropped. Capacity floors are given up one axis at a
time, least-supported first: the floor behind three measured turns is dropped
before the one behind four thousand, and each drop names the role and the axis
(`capacity:primary:tpm`). The effort multipliers used to price a rung
come from the spend log; a rung the log has not measured is priced at its
declared price and listed under `unmeasured`, never charged a guessed 4x. The
token mix that weights the two prices is measured the same way: each role is
priced at the mean prompt/completion tokens per turn its own incumbent served,
falling back to the pool-wide measured mix, and reported as `token_mix`. With
nothing measured the run cannot be priced at all, and the refresh reports
`token_mix_unmeasured` rather than pricing from a written-down profile.

## Coverage and MECE audit

Before a task construct becomes a routing coordinate, `coverage.audit` asks the
population whether two of them are the same measurement. Over the models that
report both fields it counts concordant and discordant pairs; with no threshold
involved, a pair is merged only when **every** shared pair agrees -- in the same
direction, or in exactly the reverse direction (the same information on a
reversed scale). One discordant pair keeps both. The surviving set is published
under `coverage`, together with the measured and missing count of every construct
in the taxonomy, so an uncovered construct is visible instead of silently
absent. Each tier uses its own required construct vector. A tier whose anchor is
missing one of those coordinates is withheld and reported under `tier_gaps` with
`missing_evidence`; it is neither narrowed to unrelated coordinates nor ranked
on an aggregate score from a different scale. Linked task evidence for other
complete tiers remains usable.

Reachable free or stealth routes without benchmark scores appear in the bounded
`exploration_candidates` receipt, but are not inserted into production tiers.
LiteLLM chooses tier members at random, so appending an unmeasured route last
would not limit its traffic or make it a lower-priority fallback. An operator can
select such a route for a separate direct-model evaluation; production tier
membership requires measured evidence for every required construct.

A missing solver is not a reason to hand-pick a pool. The refresh stops before
it reads the gateway and reports `role_assignment_solver_unavailable`, so the
live assignment is untouched; a program that cannot be satisfied is reported the
same way (`role_assignment_no_solution:<roles>`). No rule answers in the
optimizer's place, and the summary publishes `score_link`, the reference form and
digest every linked dimension was anchored to.

## Role stability

Role assignment is re-solved from the benchmark on every run, so a refresh that
moves the top of the roster by less than the roster can resolve used to swap
`premium`/`primary` and concentrate traffic on whichever model won that tie.
The previous role table is stored in `auto-pool-state.json`, and an incumbent
keeps its role only when it belongs to a minimum-cost assignment: the program is
solved once for the cheapest pool, then re-solved with `cost <= optimum` and the
incumbent pinned to its role. A model that drops below the floor, or that only
survives at a higher cost, is replaced. Pinning inside the optimal set matters on
a thin roster -- the old pre-filter removed candidates before the program could
price them, which left two roles no choice but to share one model and surfaced
as a `distinctness` relaxation.

## LiteLLM Lens

`scripts/lens-bootstrap.sh` installs Lens next to the gateway and writes the
four connection variables (`lens-gateway.env`) plus a compose overlay. The
overlay joins the gateway to `lens_default`, because Lens publishes port 4318 on
`127.0.0.1` only and a container cannot reach that:

```bash
GATEWAY_HOME=~/.config/agent-gateway ./scripts/lens-bootstrap.sh
cd ~/.config/agent-gateway
ls lens-gateway.env  # chmod 600, never committed
docker compose -f docker-compose.yml -f docker-compose.lens.yml up -d --no-deps litellm
curl -H "Authorization: Bearer $LITELLM_MASTER_KEY" http://127.0.0.1:4000/lens/service
```

A ready connection reports `connected: true` with `storage_ready` and
`credentials_ready`. On a CPU without AVX2 the ClickHouse build Lens pins dies
with `Illegal instruction`; the script detects that and pins the last ClickHouse
line that runs on SSE4.2-only hosts. Lens data lives in its own volumes and the
admin token stays in `~/.config/lens/.env`.

### Agent traces

Traces are uploaded by the agent, not by the gateway: this build answers `410`
on `/v1/traces` and tells the caller to send to the Lens endpoint, so an agent
uses the Lens address and a dedicated tracing key. Issue one with the admin key
and keep it out of Git:

```bash
curl -s -X POST "$LITELLM_BASE/lens/admin/tracing/keys" \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H 'Content-Type: application/json' -d '{}'
```

For Claude Code, whose model calls already go through the gateway, install the
Lens plugin against the Lens address and that key. The plugin stays silent while
Claude Code's own export is on, so leave `CLAUDE_CODE_ENABLE_TELEMETRY` and
`CLAUDE_CODE_ENHANCED_TELEMETRY_BETA` unset rather than recording a turn twice:

```bash
claude plugin marketplace add BerriAI/litellm-lens-plugins
claude plugin install litellm-lens@berriai-lens \
  --config lens_url=http://127.0.0.1:4318 --config lens_key="$LITELLM_TRACING_KEY"
```

A success is a row in Lens `Traces` (service `claude-code`); a failure is
written to `~/.claude/plugins/data/litellm-lens-berriai-lens/last_error.txt`,
and the plugin retries from its last accepted position.

## Cadence

The four router verifications run in parallel (four threads): each is a full
request that can sit on its own timeout, and probing them in sequence made a
busy gateway's verification the slowest phase of a run.

`--watch` compares a fingerprint of the catalogue and blocked flags and exits
when nothing changed. A context floor that drifted from its own tiers also
forces a run, so a cap change is never masked by an unchanged catalogue. Before
skipping, it probes only the models the routers currently select, because a
cooldown or a recovery never changes the catalogue fingerprint: if a selected
model cannot answer, the run re-plans against the models that can.

A tick is not obliged to change anything. The LP keeps a role whenever the
measured spread cannot justify moving it, and an applied run whose proposal is
identical writes nothing, so most ticks are a probe plus a no-op. That is why the
schedule is 30 minutes rather than the shortest interval the lock would tolerate:
a denser cron spends the same probe traffic to reach the same decision, and a
slot barely longer than a tick leaves the next run queued on the lock.

Run both through `scripts/gateway-task.sh`, from a dedicated production
checkout that nobody edits by hand (on s1, `~/auto-router-pool-production`).
Never point cron at a development checkout: the wrapper fetches `main`,
fast-forwards only, and refuses to run unless HEAD is `main` with a clean
tracked tree, so a tick can never execute a branch checkout or a file that is
half-saved — that is exactly how an in-progress edit reached the gateway log
once. The same refusal, pointed at a development checkout, stopped every
allocation tick for about 16 hours on 2026-12-26 when that checkout sat on a
work branch. Lock contention logs and exits 0; a production checkout that is
off `main`, dirty, or diverged exits 1, because that state needs a person.

```cron
*/30 * * * * /path/to/auto-router-pool-production/scripts/gateway-task.sh --watch --apply >> "$HOME/.local/state/auto-router-pool/refresh.log" 2>&1
# Safety net: a full re-score and re-plan even when the catalogue is unchanged.
# :10 starts after the :00 tick has released the lock and 20 minutes before :30.
10 4,12,20 * * * /path/to/auto-router-pool-production/scripts/gateway-task.sh --refresh-scores --apply >> "$HOME/.local/state/auto-router-pool/refresh.log" 2>&1
```

`--watch --apply` intentionally skips full spend-log scans (`measure_limits`) when
the catalogue fingerprint, drift checks, and solver availability are unchanged.
Because of that fast-path trade-off, gradual changes in observed router RPM
demand for LLM classifier selection take effect on the scheduled full
`--refresh-scores --apply` cycle (every 8 hours at 04:10, 12:10, and 20:10),
or immediately if you run a full `--apply` or if classifier unavailability/drift
triggers a replan.

The task wrapper pulls only as a side effect of running a task: a tick that is
skipped (another branch checked out, tracked files modified, `--watch` found
nothing to do) leaves the checkout where it was, so a day of no-op ticks leaves
`main` behind by however many commits landed meanwhile. `scripts/git-pull.sh`
is the same fast-forward on its own schedule, aimed at `main` and nothing else,
and it holds the same `flock` the task wrapper holds for its whole run so a pull
can never rewrite files under a task that is importing them:

```cron
# :07 avoids the :12/:13/:42/:43 task ticks.
7 * * * * /path/to/auto-router-pool-production/scripts/git-pull.sh >> "$HOME/.local/state/auto-router-pool/pull.log" 2>&1
```

### Read a scheduled tick without its raw log

On Linux, put `--record-receipt` **first** on the chosen existing cron command
to record completed invocations without changing its arguments or cadence.
The pull and gateway wrappers keep separate, owner-only receipts in the Git
directory. Each wrapper replaces its receipt atomically under the existing
repository lock. Neither the CLI arguments nor its output are copied.

```bash
scripts/git-pull.sh --read-receipt
scripts/gateway-task.sh --read-receipt
```

These reads do not fetch, pull, install or run a gateway task. Compare
`started_utc`, `finished_utc`, full `before` and `after` commit IDs, and
`status`/`exit_code` with the expected tick. For gateway runs `before` is
the checkout immediately before the CLI starts, and `after` is the checkout when the wrapper exits (normally the same post-fast-forward revision); for pull runs it is
the checkout before the fetch. A lock timeout or abrupt stop can leave the
prior receipt, so check timestamps, not just the file's existence.
If a recorded gateway run receives `TERM` or `INT` while starting or running
its task, the wrapper stops and waits for the task if it started, then records
`failed` with exit code `143` or `130`, respectively.
`completed` means the wrapper exited normally. It does not establish
which scheduler launched it, a changed routing map, or deployment success.
For that, require [scheduled configuration readback](docs/promotion-runbook.md).
Removing the opt-in flag leaves the original cron behavior unchanged.
Recording mode refuses a local-only revision and stops before starting the
gateway CLI if its Git fetch failed. It validates and merges the exact commit
fetched for that invocation, even if another Git process updates shared fetch
refs concurrently. If the task succeeds but its required receipt cannot be
written, the wrapper exits nonzero instead of reporting a recorded success. A
successful pull receipt describes the checkout and exit for that tick, not
installed dependency health. Check an earlier install failure separately even
when a later no-op pull succeeds.

An hour is enough. Commits land in bursts (97 over 15.3 days, median gap 19
minutes but a 2.7-day maximum, and only 7% of 15-minute windows held one), so
polling every 15 minutes instead of hourly moved the median age of `HEAD` from
857 to 834 minutes -- 23 minutes, for four times the fetches. The task wrapper
pulls immediately before it runs anything, so that is the pull the gateway
depends on; this tick only keeps the checkout itself current.

It is fast-forward only, runs only on `main` with a clean tracked tree, exits 0
when there was nothing to do (`up to date`, lock held) and 1 when the
production checkout is on another branch or has modified tracked files, a
fetch failed, or `main` has diverged from `origin/main`, so the log names the
tick that needs a person.

An ordinary pull needs no reinstall: the editable install is a `.pth` pointing at
`src/`, so the pulled code is what the next `import` loads. A pull that touches
`pyproject.toml` is the exception -- it can add a dependency or an entry point
that was never installed -- so only that diff runs `uv pip install -e .` (or
`python -m pip install -e .` when uv is absent). It is not `uv sync`: the lock
pins `scipy` 1.15.3 while this venv has 1.18.1, and synchronising to the lock
would downgrade the environment.

Scores are cached for 7 days (`AA_TTL`) because a released model's index barely
moves; a newly registered model has no cache entry and is fetched on first sight.
Use `--refresh-scores` to re-read everything on demand.

Independent probes and per-deployment health checks run in a small bounded pool
(8 threads) instead of one at a time. Serial probing of a full catalogue took
longer than the cron slot, so the next tick found the refresh lock held and
skipped; the pool stays small because the probe is there to observe rate limits,
not to create them. Every report carries `timings` with the seconds each phase
spent, which is how an overrunning tick names the phase it lost in.

Every probe sends `cache: {"no-cache": true, "no-store": true}`. LiteLLM would
otherwise answer a repeated one-token "ping" from its response cache without
calling the deployment, so a cached 200 would look like a healthy model after
the upstream had already died.

Probing never takes capacity away from a model that is serving. Before the
quarantine and triage probes run, the run reads the last five minutes of
`/spend/logs/v2`: a group with real traffic is skipped by both `sweep` and
triage, and a failed probe on a busy group does not trigger a re-plan or a
`not_chat`-style removal. If that log cannot be read, the run treats the pool as
possibly busy and narrows nothing rather than evicting live capacity.

After a tier change is applied, the run sends one small request to every managed
router and reads the deployment id from the response headers, so the report
proves which group and tier actually served it (`routing` in the JSON). A probe
can be rate-limited while the router is healthy, so recent successful spend rows
stand in as evidence when the test call is refused. `--verify` runs the same
checks without writing, and adds the static tier map, the LP plan and the retry
proposal to one JSON report; it exits 1 when any check fails.

## Chain hygiene

`auto-router-pool-chains` keeps `fallbacks` usable on its own schedule: it drops
targets that are blocked or below the 128k floor, ends every chain on a live
resort, and never lets the resort keep a chain of its own (which could close a
cycle). The resort is chosen from the catalogue — the cheapest model from a
family the auto tiers do not already use — and an incumbent keeps the role while
it still qualifies, so a transient price change cannot churn the graph. It fails
closed when nothing qualifies.

```cron
11,26,41,56 * * * * /usr/bin/python3 /path/to/ensure_live_fallbacks.py
```

## Failure behaviour

| situation | result |
|---|---|
| page layout changed, model uncached | `{"result": "aa_unparseable"}`, exit 1, **no state write** → retried next run |
| page parsed, model not benchmarked, or its page 404s | `no_aa_entry`, model skipped |
| cached model, page now broken | last known numbers used until the cache expires |
| `LITELLM_MASTER_KEY` missing | `{"error": "missing environment"}`, exit 1 |
| another run holds the lock | `{"skipped": "locked"}`, exit 0 |
| probe errors (`429`/`5xx`/timeout) or a fallback answers | `unavailable_*` / `fallback_*`, model is not a candidate for that run |
| probe errors but the group served real traffic in the last 5 minutes | `in_use;unavailable_*`, the model keeps its role and deployments |
| a selected model is unavailable while the catalogue is unchanged | `--watch` re-plans instead of skipping |
| server rejects a tier config | `{"result": "rejected"}`, exit 1, nothing written |
| patch does not persist | all routers restored from the backup |

The "no state write" rule is the important one: saving the fingerprint while a
model failed to parse would hide that model forever.

The refresh state, removal ledger and score caches use atomic file replacement:
readers see the old document or the complete new one. The temporary file is
synced before replacement; on POSIX, the containing directory is also synced
afterward. A reported write failure after replacement means the new document may
already be visible, but persistence was not confirmed. Other platforms, newly
created parent directories, and filesystems without directory syncing do not
have a confirmed directory-durability guarantee. A half-written state file would
otherwise read as "no previous run" and could re-plan stable roles; a damaged
removal ledger could restart the add/remove loop.

## Install

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/auto-router-pool --help
```

`scripts/gateway-task.sh` (the cron entry point below) uses `.venv/bin/python`
when it exists and the system `python3` with `src/` on the path otherwise, so a
plain `pip install -e .` works too.

Requires Python 3.10+. `scipy` (the MILP solver) is the only third-party
dependency.

## Configuration

| variable | default | meaning |
|---|---|---|
| `LITELLM_MASTER_KEY` | — | LiteLLM admin key (required) |
| `CPAPI_API_KEY` | — | optional catalogue proxy key, used only with `--catalogue-proxy` |
| `LITELLM_BASE` | `http://127.0.0.1:4000` | LiteLLM base URL |
| `CLIPROXY_BASE` | unset | trusted CLIProxyAPI endpoint reachable from the LiteLLM container, used for configured route discovery and registration |
| `CLIPROXY_PROVIDER` | unset | explicit protocol for the configured route (`openai`, `gemini`, `anthropic`, or `xai`) |
| `AA_BASE` | `https://artificialanalysis.ai/models/` | score source, override for tests |
| `AA_TTL` | `604800` | score cache lifetime, seconds |
| `AUTO_POOL_HOME` | `~/.local/state/auto-router-pool` | state, cache, backups, lock |
| `AUTO_POOL_ENV_FILE` | — | file with `KEY=VALUE` secrets |

Flags: `--apply`, `--watch`, `--refresh-scores`, `--smoke`, `--verify`,
`--prefix`, `--suffixes`, `--micro`, `--catalogue-proxy`, `--home`,
`--env-file`, `--tool-calling`, `--refresh-tool-sources`,
`--verify-tool-calling`, `--tool-probe-limit`, `--tool-probe-workers`.
`--micro` stays as an override, but no list is required: the light tiers are
filled from the cheapest candidates the run already proved usable.

Candidate ids come from LiteLLM's `/model/info`, which is the routing truth: a
model the proxy lists but LiteLLM does not register cannot serve a request. The
managed routers and `__`-prefixed advisory groups are skipped either way. The
catalogue proxy is an explicit opt-in for setups where its `/v1/models` is
authoritative; the run report names the source in `catalogue` (`litellm` or
`cliproxy`).

Nothing about a particular deployment is hardcoded: model families, the
light-tier roster (derived from the pool's own cheapest usable candidates) and
every path come from the catalogue or the caller. The
repository contains no keys, no host addresses beyond the upstream defaults, and
no runtime state.

## Tests

The property tests need `hypothesis`. With the editable install above, add the
dev group first:

```bash
.venv/bin/python -m pip install -e ".[dev]"   # adds pytest and hypothesis
python3 -m pytest -q
# or, if an unrelated installed plugin stalls collection:
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q
python3 -m unittest discover -s tests   # stdlib only (property tests run when hypothesis is installed)
```

The suite covers the page parser (including the layout-break and
cached-after-break paths), discovery filters, role selection, fingerprint
semantics, and the rule that a refetch with identical numbers is not a score
change.

## Limits

- **Artificial Analysis is scraped.** The parser fails loudly rather than
  silently, but commercial use needs the official API; see the terms.
- **No budget control.** Selection is per tier and separable, so greedy is
  optimal here. A global spend budget would turn this into a small MILP over
  tiers and models, solved per day rather than per request.
- **Single host.** State is a local JSON file and the lock is `flock`; a
  multi-worker deployment needs shared state and a distributed lock.
- **Discovery is name-based.** Ids are taken from the catalogue verbatim and
  ids containing `/` are skipped; use `--prefix`/`--suffixes` to keep a pool in
  one family when the catalogue mixes vendors.

## Agent skills shipped with this repository

`.agents/skills/` holds the skills every session gets, vendored so a clone has
them without a network call:

- `korean-editing` and `apa7-manuscript-writing` from
  [ContextualWisdomLab/korean-writing-skills](https://github.com/ContextualWisdomLab/korean-writing-skills)
- `stack-diagram` from [caru-ini/stack-diagram](https://github.com/caru-ini/stack-diagram)

`scripts/install-agent-skills.sh` reinstalls them and, with `--with-pstack`, adds
[cursor/plugins · pstack](https://github.com/cursor/plugins/tree/main/pstack).
pstack is opt-in rather than vendored: it is 59 third-party skills, and shipping
that much unreviewed instruction text to every agent session is a supply-chain
decision this repository does not make for its users by default.

## Supply chain

`python -m auto_router_pool.sbom` prints a CycloneDX 1.5 inventory of the running
environment; `python -m auto_router_pool.sbom --check` exits non-zero when an
installed package is missing from `uv.lock` or has no pinned hash. Pins carry
SHA-256 digests, so the inventory can be compared against what was resolved.

See `docs/adr/0001-pool-objectives-and-router-availability.md` for the decisions
behind the LP, the router cooldown exemption, and these gates.
