# Output and tool-capability contracts (work item 01)

Contract table version: `2` (`contracts.CONTRACT_VERSION`).

## Research record (2026-12-06 UTC)

| query | first-party source | observed | design consequence |
|---|---|---|---|
| `LiteLLM supports_function_calling model_info supported_endpoints tool calling` | https://docs.litellm.ai/docs/proxy/model_management | `model_info.mode` and `model_info.supported_endpoints` are informational; `enforce_supported_endpoints: true` (v1.109.0) only filters **chat** requests, and only when the list is present | A declared mode/endpoint list is evidence about the operation, not proof that the deployment is callable: a generator and a chat deployment under one group name stay distinct rows |
| same | https://docs.litellm.ai/docs/completion/function_call | `litellm.supports_function_calling(model=...)` is a model-level lookup | The advertised flag helps identify what to probe; it never satisfies a tool-required row |
| same | https://docs.litellm.ai/docs/providers/openai/responses_api | a `function_call` is answered by `function_call_output` under the same `call_id` | A tool-required row needs a verified deployment-scoped round-trip; an affirmative card claim is reported as `advertised`, not verified |
| same | https://github.com/BerriAI/litellm/blob/main/litellm/rust/crates/model-catalog/src/model_info.rs | `supports_function_calling`, `supports_tool_choice`, `supports_parallel_function_calling`, `supported_endpoints` exist as optional model metadata | Tool sub-dimensions are not assumed from basic support; the current contract stores one verified status per deployment |
| `models.dev api.json tool_call OpenRouter supported_parameters tools` | https://models.dev/api.json, https://openrouter.ai/api/v1/models (checked 2026-12-08) | models.dev carries `tool_call` per model (1813 distinct normalised names positive on that date); OpenRouter lists `tools`/`tool_choice` in `supported_parameters` (414 of 470 routes) | A positive model-level claim fills the `advertised` level without granting tool eligibility; absence is silence, not a verified negative |

The pinned engine version was not visible from the documentation pages; the
version-specific claims above are the v1.109.0 release note for endpoint
enforcement. The repository's live deployment version still has to be confirmed
by work item 00, so the coefficient input for this table remains `unknown`
until that inventory exists.

## Contract table

| router | tier | operation | output | tools | reasoning |
|---|---|---|---|---|
| `auto` | `명시 정보 추출·단순 분류·고정 규칙 처리` | `/v1/chat/completions` | text | not required | not required |
| `auto` | `대화·요약·번역·창작 텍스트` | `/v1/chat/completions` | text | not required | not required |
| `auto` | `코드·데이터·도구 사용` | `/v1/chat/completions` | text | **required** | not required |
| `auto` | `복잡한 코딩·시스템 설계·기업 지식 업무` | `/v1/chat/completions` | text | **required** | not required |
| `auto` | `최고난도 추론·심층 연구·복잡한 장기 작업` | `/v1/chat/completions` | text | **required** | **required** |
| `auto` | `이미지·화면 해석·화면 조작` | `/v1/chat/completions` | text | not required | not required |
| `auto` | `이미지 생성·편집` | `/v1/images/generations` | image | not required | not required |
| `auto` | `비디오 생성·편집` | `/v1/videos/generations` | video | not required | not required |
| `auto-classify` | `SIMPLE`, `MEDIUM` | `/v1/chat/completions` | text | not required | not required |
| `auto-classify` | `COMPLEX` | `/v1/chat/completions` | text | **required** | not required |
| `auto-classify` | `REASONING` | `/v1/chat/completions` | text | **required** | **required** |
| `auto-security` | `SIMPLE`, `MEDIUM`, `COMPLEX` | `/v1/chat/completions` | text | **required** | not required |
| `auto-security` | `REASONING` | `/v1/chat/completions` | text | **required** | **required** |
| `auto-advisor` | `SIMPLE` | `/v1/chat/completions` | text | not required | not required |
| `auto-advisor` | `MEDIUM` | `/v1/chat/completions` | text | **required** | not required |
| `auto-advisor` | `COMPLEX`, `REASONING` | `/v1/chat/completions` | text | **required** | **required** |

An image or screen **input** is not an image-output contract: the vision tier
still promises a text answer.

## Router caller operation (endpoint eligibility)

Every managed router is called through chat completions or the Responses API
(`tiers.ROUTER_OPERATION`). LiteLLM's complexity router classifies only
`messages` (or Responses `input`): its pre-routing hook never sees the endpoint,
and `/v1/images/generations` reaches it with the literal placeholder
`messages=[{"role": "user", "content": "prompt"}]`, so the real generation
request cannot be classified at all. Whatever tier the classifier picks, the
request that follows is a chat or responses request.

A tier is therefore eligible for a router only when its contract `operation`
equals the router's caller operation (`tiers.reachable`). The rows marked
`/v1/images/generations` and `/v1/videos/generations` above stay in the table as
the contract a *generator* must satisfy, but they fail that test on every
managed router, so for each of their members `x <= 0` is fixed before the price
program (`tiers._reachable_tiers` in `routers()`): the tier is not placed, not
defined, not exemplified, and the classifier prompt does not name it. Live on
2026-12-07 03:12 and 03:20 KST the classifier sent plain chat and `/v1/responses`
requests, with tools and reasoning, to those tiers and the gateway answered 400
("This model does not serve chat", "not available on this endpoint",
`reasoning_effort` unsupported).

* The media family is still solved and reported as `specialized`; it is only not
  compiled into a chat router. A router whose callers use an image or video
  endpoint would be the place to publish it.
* `apply.tier_integrity` reports a live tier that fails the test as
  `unreachable_tiers` and an issue, so a map written before this rule shows up
  until the next apply replaces it.
* The engine needs at least two custom `tier_definitions`
  (`tiers.MIN_TIER_DEFINITIONS`). With the media tiers gone, `auto` with fewer
  than two live text tiers is refused (`too_few_tier_definitions`) and the live
  map is retained; it is not padded and no fallback chain is added.

## How the coefficient is applied

`contracts.inventory(rows)` records one entry per registered deployment row.
`contracts.verdict(contract, evidence)` returns `None` when no contract applies,
an empty list when the group is admissible, or the exclusion reasons. The
membership/placement programs (`assign.members`, `assign.place`, `assign.grow`)
take that verdict as an `admit` callable and compile a nonempty verdict to
`x <= 0` **before** the price program runs, so:

* an incompatible cheaper or higher-scoring deployment can never be selected,
* an incompatible deployment cannot set the frontier floor the compatible
  members are measured against,
* a group is admissible only when **every unblocked deployment** the runtime can
  choose is admissible (a mixed chat+video alias is neither a text nor a video
  deployment),
* a tier with no admissible candidate is withheld, and the applied
  configuration is re-read and checked against the same table
  (`apply.tier_integrity` reports `contract_violations`).

Reasoning support is a separate capability, not the `reasoning` benchmark dimension
or a request effort setting. `model_info.supports_reasoning: true` is explicit
model-level evidence; a non-empty recorded `reasoning_effort_levels` is also
evidence that reasoning is available on that deployment. An explicit `false` is
unsupported and an absent field is unknown. For a reasoning-required contract,
every unblocked deployment in the group must have affirmative evidence; unknown
and negative values compile to the named `reasoning_unknown:<deployment>` or
`reasoning_unsupported:<deployment>` exclusion. No reasoning score is averaged
into this row, and no model name is used to infer it. Unmeasured exploration
candidates are reported separately and do not enter production tiers; capability
claims alone cannot satisfy a tier's measured quality floor.

`supports_reasoning` and effort options may be copied only from a provider-matched
models.dev model record. That catalogue is provider-keyed; its record does not
publish `supported_parameters`. OpenRouter's `supported_parameters` list is
written only for an OpenRouter deployment matched to its own route. LiteLLM's
model-price catalogue publishes deprecation dates, not a complete
`supported_openai_params` list; those dates are consumed only as deprecation
notices, not as inference shutdown dates. Parameter lists are not
`litellm_params` request defaults. A missing or ambiguous source
remains reported as unknown rather than being filled with guessed values.

Tool evidence has three levels, strongest first:

1. **verified** -- `model_info.tool_calling` carries a deployment-scoped
   round-trip:

   ```json
   {"tool_calling": {"status": "supported", "verified": true,
                     "method": "tool_roundtrip", "checked_at": "..."}}
   ```

   `status` may be `supported` or `unsupported`; anything else, or a record
   without `verified: true`, is unverified.
2. **advertised** -- the deployment is unverified, but an affirmative
   model-level claim says the model calls tools. Two sources count: its model
   card (`model_info.supports_function_calling`, sourced from the pinned
   price/catalogue import) and a public directory claim recorded by
   `--sync-tool-claims` / `--sync-catalogs` in
   `model_info.tool_calling_advertised` (:mod:`tool_claims`):

   ```json
   {"tool_calling_advertised": {"status": "supported", "verified": false,
                              "sources": ["models.dev", "openrouter"],
                              "matched": {"models.dev": "openai/gpt-4o"},
                              "checked_at": "..."}}
   ```

   A tool-required tier excludes it with the same reason as an unknown
   deployment, `tools_unknown:<deployment>`: only a verified round-trip
   satisfies the contract. The claim is kept as evidence, not as a separate
   verdict: the deployment entry carries `tool_evidence: advertised` and,
   for a directory claim, `tool_claim` with its sources, and a tool-optional
   tier can still report it under `tool_evidence.advertised`. Claims match normalised
   model names without fuzzy matching and are withdrawn (`status: unknown`)
   once no source lists the model.
3. **unknown** -- no verified record and no affirmative card or directory
   claim. A tool-required tier excludes it as `tools_unknown:<deployment>`,
   and its entry carries `tool_evidence: unknown`.

A verified `unsupported` result overrides any card or directory claim.
Every live deployment in a tool-required model group must pass the
round-trip, including the deployments a retry or fallback can select.

## Remaining gaps (owned by work items 00 and 02)

* `client.probe_tool_roundtrip` performs the isolated fixture loop and a newly
  registered deployment is probed during capability measurement, so new routes
  acquire verified evidence. The full inventory of **already registered**
  deployments is still work item 00; an existing route remains ineligible
  for tool-required routing until it has verified support. A directory or
  model-card claim helps prioritise probing; verification from a sibling
  deployment never applies to it.
* Named/required tool selection, parallel calls, strict schema and streaming are
  separate sub-dimensions; this table records only the basic verified round-trip
  and must be extended when a tier requires those variants.
* The per-attempt telemetry that proves zero incompatible attempts at runtime is
  work item 02.
