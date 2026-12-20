# Deployment capability audit (#55)

A model group is a name, not a place. LiteLLM resolves `gpt-4o` to every
`model_list` row that carries `model_name: gpt-4o`, so an Azure region in
`eastus`, a provider pool and a batch variant can answer the same name
differently. The audit therefore inventories **rows**, keys each one by its
deployment identity, and asks each row its own operations.

The receipt is the evidence gate for [#49](capability-contracts.md): a tier's
tool contract is only satisfied by a deployment whose tool round-trip was
verified **on that deployment**.

## Research record

- Queries: `LiteLLM deployments and model groups identity deployment id`,
  `LiteLLM /model/info response fields model_info deployment id`,
  `LiteLLM function calling supported_endpoints enforce`.
- Accessed: 2026-12-06. Pinned engine context: LiteLLM v1.109.0, the version the
  existing contract work recorded.
- Sources:
  - <https://docs.litellm.ai/docs/router/learn/deployments_and_model_groups> —
    a deployment is one `model_list` entry; `model_info.id` is its identity.
  - <https://docs.litellm.ai/docs/router/learn/names> — a deployment id resolves
    to exactly one deployment, while a model group resolves to all of them.
  - <https://docs.litellm.ai/docs/proxy/model_management> — `mode` and
    `supported_endpoints` are informational by default;
    `enforce_supported_endpoints` (since v1.109.0) only filters chat.
  - <https://docs.litellm.ai/docs/completion/function_call> —
    `supports_function_calling` is a model-level lookup, not a deployment
    measurement.
  - <https://docs.litellm.ai/docs/router/api_reference/entry_points> —
    `deployment_id(model_group, litellm_params)` is the router's own fallback
    identity hash.
- Design differences from the documentation:
  - The audit does **not** reproduce the router's internal identity hash. A row
    without `model_info.id` is skipped as `no_deployment_id` and its cells stay
    unknown, because a locally invented id would not be the router's pin.
  - The tool round-trip is bound by using the deployment id as the request's
    model name. When the response echoes `x-litellm-model-id` and it names a
    different deployment, the answer is a fallback and is recorded as unknown.

## Receipt schema (version 1)

| Field | Meaning |
| --- | --- |
| `schema` | `1` for this document's shape. |
| `contract_version` | The `contracts.CONTRACT_VERSION` the evidence feeds. |
| `frozen_at` / `revision` | When the inventory was taken and the applied config revision, when supplied. |
| `rows[]` | One entry per registered row: hashed `deployment`, `identity_source`, `group`, `provider`, `blocked`, `eligible`, `skip`, `declared`, `operations`. |
| `cells[]` | One entry per deployment × operation × dimension. `dimension` is `output` or `tools`; `status` is `supported`, `unsupported` or `unknown`; `reason` is always present. A verified tool cell may also carry `roundtrip`, `followup`, and `serving_id_missing`. |
| `unknowns[]` | Worklist of every unknown cell, with its reason. |
| `unknown_rows[]` | Rows that could not be probed, with the skip reason. |
| `totals` | Denominator-first counts, including `accounted`. |
| `coverage` | `rows_probed`, `row_coverage` (`null` when no row is eligible) and `complete`. |

`accounted` is the audit's own integrity check: every registered row is either
eligible or in exactly one skip bucket, and every cell is in exactly one status
bucket. A receipt that fails it exits non-zero.

### Status rules

| Observation | Output cell | Tool cell |
| --- | --- | --- |
| Expected payload shape | `supported` | verified tool call on the first response → `supported` |
| `400` / `422` | `unsupported` | `unsupported` |
| `404` | `unknown` (`withdrawn_404`) | `unknown` |
| `429`, `5xx`, transport failure | `unknown` | `unknown` |
| `200` with empty content | `unknown` | `unsupported` only on a verified no-call answer |
| Answer echoed from another deployment | `unknown` | probe is bound by deployment id |

An empty `200`, an unparseable body, a declared modality and an advertised
function-calling flag never become `supported`.

When the first pinned response verifies tool support, a follow-up with no
serving identity keeps the `supported` verdict and sets `serving_id_missing`
on the tool cell. A successful follow-up still records `roundtrip: true`;
a failed, malformed, or empty follow-up keeps its cause in `followup`.
A follow-up with a matching identity omits the flag. A follow-up served by
another deployment makes the tool cell `unknown` with `deployment_mismatch`.

## Running it

```bash
# inventory only: no provider calls, every cell unknown
python -m auto_router_pool.audit --declared-only --out audit.json

# probe text and tool cells (two tiny calls per chat deployment)
python -m auto_router_pool.audit --out audit.json

# image/video probes bill a real asset and need explicit authorisation
python -m auto_router_pool.audit --allow-paid-media --out audit.json
```

`--limit N` bounds one tick's probes while still inventorying every row; the
remaining cells stay `not_probed`. The same output is available from
`auto-router-pool --audit`.

## Consumption by #49

`--audit-receipt PATH` uses verified tool verdicts for the matching deployments
when building the plan:

```bash
auto-router-pool --audit-receipt audit.json --verify
```

Receipt intake uses only `supported` and `unsupported` verdicts. Follow-up
plumbing stays out of that evidence: the diagnostics remain in the audit JSON.
The refresh report records how many rows the receipt touched
(`capability_contracts.audit_receipt.applied`).

The separate `--verify-tool-calling` report (`tool-calling-verification.json`)
keeps the same diagnostics in its verified records. `--apply` on that command
stores them alongside the verdict in the existing record.

## Public artifacts

Receipts name a deployment by a 12-character SHA-256 prefix, not its live id.
No payloads, prompts, prices, keys or `api_base` values are stored. Two runs over
the same row still join on the fingerprint, which is what makes the unknown
worklist reproducible.

## Outstanding gaps

- **No live inventory was measured in this repository.** Without gateway
  credentials the audit can only emit the declared, all-unknown receipt. The
  denominator is therefore unmeasured, not zero: `totals.unknown` equals
  `totals.cells` and `coverage.complete` is `false`.
- `mode`/`supported_endpoints` remain the only declaration of operations. The
  audit verifies the operations a row declares; it does not discover an
  operation the row never named.
- Audio (`stt`, `tts`), OCR, search and decision endpoints are outside the
  routed families the tier contracts model and are not part of the cell matrix.
- Identifying a receipt row across registry rewrites relies on
  `model_info.id`; a deployment that is deleted and re-registered is a new
  fingerprint and must be re-verified.
