# Bounded cascade runner

`auto_router_pool.cascade` is an **opt-in** execution harness, not a change to
the live generic router. It compiles one of two patterns from candidates the
pool compiler has already qualified:

- `single` — one model answers. This is the control arm.
- `cascade` — a cheap draft, a deterministic check where one exists, a
  structured judge with an `accept`/`escalate` record, and at most one
  escalation to a separately qualified stronger model.

## Boundary with the pool compiler

The pool compiler owns eligibility: output family, verified tool support,
context window and price. The runner owns execution: which qualified role is
called, in what order, and whether the task stays inside its budget. The runner
never selects a model, reads the gateway or prices a call; `invoke` and `judge`
are injected by the calling coding agent.

A candidate is invoked only when `Candidate.eligible(request)` holds:

```text
request.output        in candidate.outputs
request.requires_tools  ->  candidate.tools
candidate.context_tokens >= request.context_tokens
```

There is no cross-modality escalation and no no-tool fallback for a tool-bearing
request.

## Bounds

`Budget` caps the whole task, not one call:

| Field | Counts |
| --- | --- |
| `max_attempts` | every billed model call, including judgment |
| `max_cost_usd` | reported cost of every call; a call that crosses the cap ends the task |
| `max_context_tokens` | the request's context |
| `max_tool_calls` | tool calls reported by the candidate |
| `timeout_s` | passed to the caller for each call |
| `allow_tools` | a tool-bearing task without an explicit opt-in is refused |

Cancellation is checked before every call; the caller's `cancelled` predicate can
also stop the task between the draft, the judgment and the escalation.

## Safe judgment policy

- A deterministic check, when supplied, is authoritative. A judge's `accept`
  cannot overrule a failed check; that is a disagreement and the task escalates
  or is rejected.
- An unavailable, timed-out or unparsable judge is never a pass. It escalates
  when an eligible escalation exists, otherwise the task is rejected.
- An invalid final output is rejected, not accepted because the model claimed
  success.
- If the protected test digest changes during any attempt, the task is rejected
  before its output is read. A candidate cannot modify the tests to get credit.

## Trace

Every result carries `trace` entries with `stage`, `candidate`, `attempt`,
`outcome`, `reason`, `cost_usd`, tokens and `tool_calls`. Stages separate a
planned `judgment`, a planned `escalation`, and a failure fallback
(`reason: draft_failure`); a retry, when a caller adds one, must carry its own
stage rather than reuse judgment or escalation. `attempts` and `cost_usd` on the
result count every call, including the judge.

## Out of scope

- No production toggle: the module is imported only by an opt-in runner.
- No parallel critique arm until the basic cascade has measured value.
- No billable benchmark execution; tests use mocked candidates.
