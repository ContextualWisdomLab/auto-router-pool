# 0005. An unmeasured model enters through an exploration slot

- Status: accepted, operational append-to-tier rule superseded by ADR 0011
- Date: 2026-12-08

## Context

Stealth listings and free routes are part of the catalogue but have no
Artificial Analysis page, so they have no measured index. The membership
program's hard coefficient is `index[m,e] >= floor`: a model with no score
cannot satisfy it, and the previous behaviour dropped it entirely. The user's
requirement is that a stealth model is part of the Auto Router Pool, because the
pool is a multidimensional linear program and completeness of the candidate set
matters. The same gap left the published tiers thin: only models with an AA page
could ever be a member.

Fabricating a score would violate the program: a zero loses every tie and a
borrowed score is not a measurement. The repository already has the rule for
this case -- an unmeasurable quantity is reported as unmeasured and handled by an
explicit rule, never filled with a zero.

## Decision

`cli.exploration_groups` continues to discover reachable, chat-capable stealth
and free groups that lack a benchmark ladder. Discovery is bounded in the plan
receipt by `MAX_EXPLORATION_REPORT_CANDIDATES` and reports candidates separately
from scored members. It does **not** append them to production tier maps or seed
empty tiers.

LiteLLM selects members within a tier randomly. Appending an unmeasured model
last therefore does not limit its traffic share or make it a lower-priority
fallback. Production tier membership requires a measured ladder satisfying the
tier's full quality vector, effort, capability, and availability constraints.
The candidate remains registered and can be measured through a separately
selected direct-model evaluation; no traffic is routed to it automatically.

This decision supersedes the operational append-to-tier rule and automatic
traffic share described when this ADR was first accepted. The no-fabricated-score
rule, discovery, reachability probe, per-tier capability contracts, bounded
reporting, and explicit provenance remain in force. Explicit operator `--micro`
settings and leaf model routes are separate choices and are not rewritten by the
exploration report.

## Consequences

- Unmeasured routes remain visible and reachable for an operator-selected
evaluation, but cannot take ordinary production tier traffic before they have
quality evidence.
- `exploration_candidates` receipts are not tier membership and do not increase
a tier's redundancy count or create fallback/handoff edges.
- If measured candidates cannot fill a tier's complete construct floor, the tier
is withheld and reported; an empty tier is never filled with an unmeasured name.
- There is no automatic live exploration route in this repository. Adding one
requires a separate, explicit traffic-cohort design and verification; a custom
tier in the existing random router is not an isolated cohort.
