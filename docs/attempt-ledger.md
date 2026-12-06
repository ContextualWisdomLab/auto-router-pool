# Per-attempt traces and task cost

Issue #50 asks for two things a model-group spend summary cannot give: the
complete, ordered attempt chain of one task, and a total that is the sum of what
was actually attempted. `auto_router_pool.ledger` produces both from
`/spend/logs/v2`, and never publishes a payload, credential, live request id or
deployment id.

## Research record

Every work item starts with a first-party check. Queries and sources read on
**2026-12-06**:

| Query | Source | Used for |
| --- | --- | --- |
| `LiteLLM spend logs fields cache read reasoning tokens cost` | [StandardLoggingPayload](https://docs.litellm.ai/docs/proxy/logging_spec) | `id`, `trace_id`, `response_cost`, `status`, token and duration fields |
| same | [Spend Tracking](https://docs.litellm.ai/docs/proxy/cost_tracking) | `/spend/logs/v2` page pagination; legacy route truncates at 10,000 rows |
| same | [spend_log_types.py](https://github.com/BerriAI/litellm/blob/main/litellm/integrations/clickhouse/spend_log_types.py) | `model_id`, `model_group`, `api_base`, `status` columns |
| same | [custom_logger_v2.py](https://github.com/BerriAI/litellm/blob/main/litellm/types/integrations/custom_logger_v2.py) | `cached_tokens`, `cache_write_tokens`, `reasoning_tokens`, `cache_read_input_tokens`, `cache_creation_input_tokens` |
| `OpenAI pricing cached input tokens reasoning tokens billing units` | [Prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching?api-mode=chat) | cached and cache-write tokens are inside `input_tokens`; subtract rather than add |
| `Anthropic prompt caching cache write read pricing tokens` | [Claude pricing](https://platform.claude.com/docs/en/about-claude/pricing) | cache read 0.1x, 5-minute write 1.25x, 1-hour write 2x; reads and writes are separate from `input_tokens` |

What changed in the design: the first pass summed `prompt_tokens` and called it
input, which double-counts on OpenAI (cache is a component) and undercounts on
Anthropic (cache is additional). The ledger now keeps four disjoint buckets and
records `inclusive_input`, so the provider contract the row followed is visible.
Cost is labelled `price_estimate` unless the row states an invoice, because a
gateway `spend` value is a price table multiplied by usage.

Source limitation: the documentation pages above are not version-pinned, and the
provider pages change with model releases. The row-level contract is therefore
read defensively — a missing field is `unknown`, never a zero — and the design
does not depend on any one page's current wording.

## Schema

One JSON object per line, fields fixed by `ledger.PUBLIC_FIELDS`:

| Field | Meaning |
| --- | --- |
| `schema` | ledger schema version (`1`) |
| `task` | SHA-256/12 of the row's `metadata.task_id`; `null` when unlabelled |
| `request`, `parent` | SHA-256/12 of the request and its parent attempt |
| `trace` | SHA-256/12 of `trace_id` (falls back to the request) |
| `attempt` | explicit ordinal, or `null` until `join` orders the chain |
| `stage` | `draft`, `judge`, `escalation`, `revision`, `answer`, `other` |
| `capability` | capability-family slug, never free text |
| `reason` | retry/fallback reason from a fixed vocabulary |
| `deployment` | SHA-256/12 of the serving `model_id` |
| `status` | `success`, `failure` or `unknown` |
| `started`, `duration_ms` | start time and measured duration |
| `cost`, `currency`, `cost_source` | amount, `invoice` or `price_estimate`; `null` when unpriced |
| `usage` | `input`, `cache_read`, `cache_write`, `output`, `reasoning`, `inclusive_input`, `billed_tokens` |
| `billed_tokens` | sum of the four disjoint token buckets |

`reasoning` is a memo of tokens already inside `output`, not a fifth billable
bucket. `billed_tokens` is a count, not a price.

## Reconciliation

`reconcile` dedupes by request id, joins attempts by task, orders them by start
time, resolves parent links and reports:

- `totals.invoice` and `totals.price_estimate` separately, plus
  `unpriced_attempts`;
- `paid_failures` (failed but billed) and `unbilled_failures` (failed with no
  price) as different counts;
- cache and reasoning token totals;
- `coverage.unjoined_attempts`, `dangling_parents`, `duplicates`, `conflicts`
  and `incomplete_tasks`, with `coverage.complete` only when nothing is missing.

A duplicate page row is one attempt. A duplicate whose content differs cannot be
both exact, so it is a conflict and the report is incomplete rather than letting
the first copy silently set the total. Concurrent attempts do not break the
join; they are flagged, because a task that runs two stages in parallel is not
the same cost shape as a sequential retry.

## Export and cursor

```bash
python3 -m auto_router_pool.ledger --ledger traces.jsonl --export --days 1 \
  --report traces.report.json
```

The export walks pages until a short page, the declared last page, the
`x-litellm-spend-logs-truncated` header, or `--max-pages`. A stopped export
writes `complete=false` and the page to resume from in
`traces.jsonl.cursor.json`; rerunning the same window continues from that page.
The ledger is replaced atomically, and identifiers stay hashed, so the JSONL can
be published as a synthetic-safe artifact.
