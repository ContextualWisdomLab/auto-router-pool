# ADR 0047: Advertised caps are jointly feasible, and exception incidence loses allocation

## Context

On 2027-01-01 the llm-gateway-dev proxy raised llm_exceptions High
alerts from 09:52 KST past 22:13 KST: DeepSeek-V3.2 requests with
max_tokens 163840 were rejected because estimated input plus
max_tokens exceeds the Azure total context of 131072, with no
fallback. The s1 allocation kept deepseek-v3.2 in many tiers and
deepseek-v3.2-speciale as classifier, with quota scarcity 1.0 and
measured reliability rate 1.0 at zero bad (issue #302).

Three declarations made that possible. The deployment metadata
declared max_input_tokens, max_output_tokens and max_tokens all
163840, copied from an upstream catalogue claim. The router
advertised input and output maxima independently (163840 input,
65536 output), although providers enforce input plus output
against one total context. And the spend-log failure categories
excluded context-limit rejections from permanent failures and
counted rate limits only for decision classifiers, so exception
incidence never reached allocation.

## Decision

- An output window declared at or above the whole context is not a
  usable cap. pool.feasible_output_cap replaces it with a quarter
  of the context clamped to [4096, 32768], the bound the LM Studio
  sync already used. A declared output below the context is
  trusted as is.
- maintenance.output_cap_pass writes the feasible cap into the
  registry each refresh, before allocation reads the rows, and the
  credential sync and the client catalogue apply the same cap at
  their write and advertise points. The correction is idempotent.
- Router caps are jointly feasible: context_output_cap is the
  smallest feasible member output, and context_cap leaves room for
  that output inside every member total context. When no output
  floor is proven, the input floor stands alone as before.
- The spend-log report gains a context_limited category.
  failure_stats_from_report counts permanent, rate-limited and
  context-limited rejections as bad, so live-failure quarantine
  and classifier eligibility see exception incidence. The LLM
  classifier is barred by the same unhealthy-group evidence as
  decision classifiers. Unsupported-effort, upstream, timeout and
  unknown failures keep their existing handling.
- ROUTING_POLICY_VERSION rises to 5 so the watch path replans
  under the new caps instead of serving the old plan.

## Consequences

DeepSeek-V3.2 registers a 32768 output window and
DeepSeek-V3.2-Speciale 32000; clients copying the advertised
output into max_tokens stay inside the Azure total context for
ordinary inputs, and the auto router advertises an input window
that leaves room for its output window. A group rejecting live
traffic for context or rate limits at the existing thresholds
loses classifier eligibility and, at the live-failure rate,
its deployment is quarantined.

The feasible cap is conservative where the true output ceiling is
unknown: a model that could emit more than a quarter of its
context is advertised below its real ceiling until its catalogue
declares a believable output window below the context. Failure
rows the gateway never logs, such as classifier calls absorbed by
fallback, still cannot be counted; the metadata and joint-cap
rules remove the systematic cause instead of relying on them.
