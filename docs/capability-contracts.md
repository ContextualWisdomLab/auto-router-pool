# Output and tool-capability contracts (work item 01)

Contract table version: `1` (`contracts.CONTRACT_VERSION`).

## Research record (2026-12-06 UTC)

| query | first-party source | observed | design consequence |
|---|---|---|---|
| `LiteLLM supports_function_calling model_info supported_endpoints tool calling` | https://docs.litellm.ai/docs/proxy/model_management | `model_info.mode` and `model_info.supported_endpoints` are informational; `enforce_supported_endpoints: true` (v1.109.0) only filters **chat** requests, and only when the list is present | A declared mode/endpoint list is evidence about the operation, not proof that the deployment is callable: a generator and a chat deployment under one group name stay distinct rows |
| same | https://docs.litellm.ai/docs/completion/function_call | `litellm.supports_function_calling(model=...)` is a model-level lookup | The advertised flag is recorded as advisory only; it never satisfies a tool-required row |
| same | https://docs.litellm.ai/docs/providers/openai/responses_api | a `function_call` is answered by `function_call_output` under the same `call_id` | The only accepted tool evidence is a verified deployment-scoped round-trip record (`model_info.tool_calling.verified`) |
| same | https://github.com/BerriAI/litellm/blob/main/litellm/rust/crates/model-catalog/src/model_info.rs | `supports_function_calling`, `supports_tool_choice`, `supports_parallel_function_calling`, `supported_endpoints` exist as optional model metadata | Tool sub-dimensions are not assumed from basic support; the current contract stores one verified status per deployment |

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

Tool evidence is read only from `model_info.tool_calling`:

```json
{"tool_calling": {"status": "supported", "verified": true,
                  "method": "tool_roundtrip", "checked_at": "..."}}
```

`status` may be `supported` or `unsupported`; anything else, or a record without
`verified: true`, is `unknown`, and a tool-required tier excludes it. No model
name, alias or `supports_function_calling` flag is used to infer capability.

## Remaining gaps (owned by work items 00 and 02)

* `client.probe_tool_roundtrip` performs the isolated fixture loop and a newly
  registered deployment is probed during capability measurement, so new routes
  acquire verified evidence. The full inventory of **already registered**
  deployments is still work item 00; until it has run, those existing routes
  stay `tools_unknown:<deployment>` and tool-required tiers exclude them
  rather than routing on an unverified claim. A verification is never inferred
  from another deployment of the same group.
* Named/required tool selection, parallel calls, strict schema and streaming are
  separate sub-dimensions; this table records only the basic verified round-trip
  and must be extended when a tier requires those variants.
* The per-attempt telemetry that proves zero incompatible attempts at runtime is
  work item 02.
