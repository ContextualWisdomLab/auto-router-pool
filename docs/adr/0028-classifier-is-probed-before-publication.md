# ADR 0028 — The classifier is probed before publication

- Status: accepted
- Date: 2026-12-29

## Context

On 2026-12-29 the published LLM classifier was a group whose every
deployment was blocked. The quality solve had ranked it cheapest
sufficient on measured index and price, and nothing asked it a question
before publication. The router invokes the classifier on every request
with fallbacks disabled, so classification failed on effectively every
request and the fallback tier answered instead: of 18,394 recent auto
requests, 9,814 were classifier_fallback and 5 were classified.

Decision models were already probed with a real choice question before
selection. The LLM judge was not, although it carries the same contract:
answer one rubric question, in time, on every request.

## Decision

The selected LLM classifier group is probed with a real rubric question
at the effort it will be published with (client.probe_classifier_rubric).
Only a reply naming a tier, served by the group itself, proves it can
classify. A group that fails (blocked, rate limited, timeout, empty or
tierless reply, fallback answer) is banned for that run and the solve
runs again (cli.probed_classifier), bounded at eight attempts. The
attempts are recorded in the summary as probe_attempts.

## Consequences

Classification degrades to the next cheapest sufficient group instead of
to no classification. A group that recovers is re-admitted on the next
run, because the ban is per run and nothing is written to the catalogue.
The probe costs one short call per attempt per refresh.
