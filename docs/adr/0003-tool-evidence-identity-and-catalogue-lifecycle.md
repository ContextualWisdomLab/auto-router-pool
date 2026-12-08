# ADR 0003 — Tool evidence, model identity, and catalogue lifecycle

- Status: accepted
- Date: 2026-12-08
- Supersedes: the single-method tool round-trip and the `:free` inclusion
  filter in the credential catalogue planner.

## Context

Three defects were visible in the live pool on 2026-12-08.

1. **Free models disappeared from tool-bearing tiers.** The round-trip probe
   recorded a behavioural miss (`no_tool_call`, `wrong_function`,
   `bad_arguments`, `empty_final_answer`) as a verified `unsupported`. That is a
   statement about one generation, not about the endpoint: the adapter had
   accepted the `tools` field. The live registry held 21 rows that declare
   themselves free; two carried an `unsupported` record, and one of those
   (`toolcall`) was `empty_final_answer` -- a behavioural false negative on a
   tool specialist. Seven more free rows had no tool information at all. Any of
   them is excluded from `CODE`, `OPS`, `FRONTIER`, `COMPLEX` and `REASONING`
   by that evidence.
2. **A name suffix decided what got registered.** The OpenRouter planner only
   admitted ids ending in `:free`, so every non-free OpenRouter model —
   including models an operator actually wanted — was never registered. A
   suffix is a listing convention, not an identity, a capability, or a price.
3. **Catalogue lifecycles were one-way.** OpenRouter stealth models appear under
   `stealth/` for a short window and are then withdrawn; nothing added them, and
   nothing removed or refreshed them. A tool-specialist route such as ScaleDown
   `toolcall` (`scaledown/toolcall`) was also misread: its contract is exactly
   one schema-valid call, and the ordinary "non-empty final answer" rule
   reversed its capability.

## Decision

### 1. A probe answers a gap; it never re-measures an answered row

`--verify-tool-calling` probes only deployments with **no tool information**:
no verified `tool_calling` record and no `supports_function_calling` claim
(true or false). A row with a card claim is information; a row with a measured
record is evidence. `info_complete` in the report requires every chat
deployment to have one or the other. A verified `unsupported` whose stored
reason is one of the old behavioural strings is a stale record of the old
method, not a verdict: the gap pass re-probes it. The live registry held three
such records, including the `toolcall` specialist stored as
`empty_final_answer`.

### 2. Only an explicit rejection is a negative

The probe tries the documented methods in order —
`forced` (named function), `required`, `auto`, `declared` (tools without a
`tool_choice`) — and keeps the first valid call. A call is valid when it names
the probe function, carries the nonce in a parseable argument object, and has a
call id. Only a `400/422` rejection is a verified `unsupported`. A first-turn `200`
that answers in prose, calls the wrong function or supplies bad arguments is
`unknown` with `cause: behaviour_unproven`; it stays on the worklist and never
demotes the deployment. A `429/5xx` is `unknown` with its cause
(`auth_unavailable`, `credits_exhausted`, `usage_limit`, `model_not_found`,
`rate_limited`).

A valid first-turn call is proof of tool support. The follow-up is attempted
and recorded as `roundtrip` with a `followup` diagnosis, but a failed or empty
follow-up keeps the record `supported` and does not revoke the proof.

### 3. A tool specialist is identified by its contract

`scaledown/toolcall` and its bare alias `toolcall` are constrained tool-call
decoders: they always return one schema-valid call and may leave the follow-up
empty. They are identified by exact id after a transport prefix is removed, and
a first-turn call is sufficient. The evidence record names
`method: tool_specialist` and the product documentation
(`https://docs.scaledown.ai/api-reference/toolcall-overview`). A name that
merely looks similar is not a specialist.

### 4. Identity is the canonical id and card, never a suffix

No model is included, excluded, merged, priced, or judged capable because its
name ends in `:free`, `-openrouter`, `-nim`, a date, or any other suffix.
Inclusion uses the provider catalogue and eligibility rules over the canonical
id; prices come from the card or the price map; capability comes from a card
field or a measurement. `:free` remains visible as listing metadata, never as a
gate.

### 5. Catalogue lifecycle follows the card in both directions

OpenRouter stealth listings (`stealth/` id, or "stealth" in the card name) are
added when they appear, refreshed from the card while they exist, and removed
when the catalogue withdraws them or their `expiration_date` has passed. The
card is the detail source: description, context, max completion, vision, token
prices, tool capability (fill-only) and expiry. Ownership is explicit
(`model_info.openrouter_stealth_id`); only rows this pass created may be
removed, so a name collision with an operator route is never deleted. An empty
or unreadable catalogue is an outage, not a withdrawal.

### 6. Commit, push, PR, review, merge

Every change is committed, pushed, opened as a pull request, reviewed (checks
plus the automated review), and merged. A change is not finished while it sits
on a branch. Workflow directives from the operator are recorded as ADRs, and
this rule lives in `AGENTS.md`.

## Consequences

- Free models with no card claim are probed with up to four methods; a
  behavioural miss stays `unknown` instead of removing the model.
- The registry can grow on OpenRouter with non-free models; the per-credential
  cap and the existing eligibility rules still bound it.
- Stealth rows are short-lived by construction and are removed by the same
  sync that added them.
- The verification report distinguishes `missing_tool_info` from
  `unverified_with_claim`, so "no model was skipped" is auditable by
  denominator, not by success count.
