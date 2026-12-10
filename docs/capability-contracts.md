# Output and tool-capability contracts (work item 01)

Contract table version: `1` (`contracts.CONTRACT_VERSION`).

## Research record (2026-12-06 UTC)

| query | first-party source | observed | design consequence |
|---|---|---|---|
| `LiteLLM supports_function_calling model_info supported_endpoints tool calling` | https://docs.litellm.ai/docs/proxy/model_management | `model_info.mode` and `model_info.supported_endpoints` are informational; `enforce_supported_endpoints: true` (v1.109.0) only filters **chat** requests, and only when the list is present | A declared mode/endpoint list is evidence about the operation, not proof that the deployment is callable: a generator and a chat deployment under one group name stay distinct rows |
| same | https://docs.litellm.ai/docs/completion/function_call | `litellm.supports_function_calling(model=...)` is a model-level lookup | The advertised flag is lower-authority evidence: it satisfies a tool-required row only when no verified record exists, and a verified `unsupported` result wins |
| same | https://docs.litellm.ai/docs/providers/openai/responses_api | a `function_call` is answered by `function_call_output` under the same `call_id` | Verified deployment-scoped round-trip evidence is preferred; an unverified deployment may fall back to an affirmative model-card claim and is reported as `advertised` |
| same | https://github.com/BerriAI/litellm/blob/main/litellm/rust/crates/model-catalog/src/model_info.rs | `supports_function_calling`, `supports_tool_choice`, `supports_parallel_function_calling`, `supported_endpoints` exist as optional model metadata | Tool sub-dimensions are not assumed from basic support; the current contract stores one verified status per deployment |
| `models.dev api.json tool_call OpenRouter supported_parameters tools` | https://models.dev/api.json, https://openrouter.ai/api/v1/models (checked 2026-12-08) | models.dev carries `tool_call` per model (1813 distinct normalised names positive on that date); OpenRouter lists `tools`/`tool_choice` in `supported_parameters` (414 of 470 routes) | A positive model-level claim from either fills the `advertised` level for deployments the round-trip never reached; absence of a row is silence, not a negative claim, so it can never exclude a model |

The pinned engine version was not visible from the documentation pages; the
version-specific claims above are the v1.109.0 release note for endpoint
enforcement. The repository's live deployment version still has to be confirmed
by work item 00, so the coefficient input for this table remains `unknown`
until that inventory exists.

## Contract table

| router | tier | operation | output | tools |
|---|---|---|---|---|
| `auto` | `명시 정보 추출·단순 분류·고정 규칙 처리` | `/v1/chat/completions` | text | not required |
| `auto` | `대화·요약·번역·창작 텍스트` | `/v1/chat/completions` | text | not required |
| `auto` | `코드·데이터·도구 사용` | `/v1/chat/completions` | text | **required** |
| `auto` | `복잡한 코딩·시스템 설계·기업 지식 업무` | `/v1/chat/completions` | text | **required** |
| `auto` | `최고난도 추론·심층 연구·복잡한 장기 작업` | `/v1/chat/completions` | text | **required** |
| `auto` | `이미지·화면 해석·화면 조작` | `/v1/chat/completions` | text | not required |
| `auto` | `이미지 생성·편집` | `/v1/images/generations` | image | not required |
| `auto` | `비디오 생성·편집` | `/v1/videos/generations` | video | not required |
| `auto-classify` | `SIMPLE`, `MEDIUM` | `/v1/chat/completions` | text | not required |
| `auto-classify` | `COMPLEX`, `REASONING` | `/v1/chat/completions` | text | **required** |
| `auto-strix` | all four shipped tiers | `/v1/chat/completions` | text | **required** |
| `auto-advisor` | `SIMPLE` | `/v1/chat/completions` | text | not required |
| `auto-advisor` | `MEDIUM`, `COMPLEX`, `REASONING` | `/v1/chat/completions` | text | **required** |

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

   The deployment is admitted and the tier receipt names it under
   `tool_evidence.advertised` (the deployment entry also carries `tool_claim`),
   so a plan never confuses the weaker source with a round-trip. The claim is
   matched by normalised model name only — no fuzzy match — and it is
   withdrawn (`status: unknown`) once no source lists the model.
3. **unknown** -- no verified record and no affirmative card claim. A
   tool-required tier excludes it.

A verified `unsupported` result always beats a card claim. The card says the
model can call tools; only the round-trip says this adapter and version did, so
the verified level is preferred whenever it exists.

## Remaining gaps (owned by work items 00 and 02)

* `client.probe_tool_roundtrip` performs the isolated fixture loop and a newly
  registered deployment is probed during capability measurement, so new routes
  acquire verified evidence. The full inventory of **already registered**
  deployments is still work item 00; until it has run, those existing routes
  fall back to an affirmative model card or a third-party directory claim
  (`advertised`) and are otherwise `tools_unknown:<deployment>`, which a
  tool-required tier excludes. A verification is never inferred from another
  deployment of the same group.
* Named/required tool selection, parallel calls, strict schema and streaming are
  separate sub-dimensions; this table records only the basic verified round-trip
  and must be extended when a tier requires those variants.
* The per-attempt telemetry that proves zero incompatible attempts at runtime is
  work item 02.
