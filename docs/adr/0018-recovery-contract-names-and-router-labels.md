# ADR 0018 — Restore recovered capacity and bind routing to explicit identity

- Status: accepted
- Date: 2026-12-20

## Context

The live refresh kept recovered Claude deployments out of the pool. Quarantined
CLIProxy rows had `auto_pool_quarantined=true`, yet no logged run recorded
`exact_deployment_verified`: a pinned chat request to a blocked LiteLLM
deployment was refused as `currently paused` before it reached the upstream.
The recovery pass required that pinned proof before unblocking, so it could
never make its own proof possible. `/model/info` also repeats a target
 deployment under each model-group alias; retired alias names protected the
 target deployment by id. A separate group-level quarantine probe could fail
through fallback and then block a healthy sibling, because it blocked by list
position rather than deployment evidence.

The live `auto` router config had four published tiers and definitions, but
its fixed classifier prompt named two withheld tiers. The prompt and tier map
could diverge without an apply-time consistency check. Router handling also
had a hardcoded `auto*` fallback in absence of an explicit router list, even
though router names are software/operator labels. Public-name generators still
had numeric counters for LM Studio and OpenRouter stealth collisions. Finally,
`claude-opus-5-5-high` and `claude-opus-5-5` were distinct score sources even
though the former served the base upstream; the role optimizer could assign
both premium and primary to one provider.

## Decision

- After a healthy deployment-scoped check, provisionally unblock an owned
  CLIProxy quarantine, retry only a gateway `currently paused` result while
  replicas reload, and require an exact serving deployment id plus a nonempty
  response. Only then clear owned markers. Re-block on any other failure.
  Preserve operator bans, retirement, budget and foreign block ownership.
- For a failed group probe, check each live deployment before narrowing. Never
  block a sibling whose own probe answers. Preserve one deployment when every
  deployment fails.
- Generate classifier instructions from the same published tier list as
  definitions and examples. Re-derive the complete contract from serialized
  tiers before planning and reject inconsistent contracts before any PATCH.
- Replace numeric public-name counters with escaped full upstream-id
  qualifiers on collision; preserve ownership and existing public names.
- Detect router rows structurally, pass explicit configured names to router
  operations, and do not treat a name prefix as a built-in.
- Treat an effort variant as the same distinctness family as a measured base
  group only when a canonical id or model card witnessed the shared identity
  (registry ``base_model`` / ``aa_base_model`` / ``benchmark_base`` naming the
  base, or an identical upstream route on a deployment) -- in both score-source
  ranking and the role LP. A name stem alone, including a trailing effort
  token, is never a witness: independently measured models differing by an
  effort suffix stay separate groups.

## Consequences

A healthy owned quarantine can recover on the next applied sweep while failed
or unprovable deployments remain blocked. The recovery write is reversible and
is authorized by deployment-pinned evidence. Healthy siblings no longer inherit
a failed group's outage. The classifier cannot name a tier absent from its
compiled map. Name collisions remain distinguishable without public numeric
suffixes, and router-label changes do not change classification of router rows.
The role LP cannot count an observed effort alias as an independent provider
when its base group is measured.

The recovery process requires an apply-enabled tick to make the provisional
unblock. Preview reports that pinned proof is pending and writes nothing. A
collision whose escaped identity is also occupied fails closed rather than
inventing a counter. A standalone model ending in an effort token is not folded
into another family unless the base model is in the measured roster.

## Alternatives considered

- Keep the deployment blocked until a pinned request works: rejected because
  LiteLLM's blocked-group refusal prevents the upstream request from ever being
  made.
- Clear markers from health alone: rejected because health does not prove the
  exact route can produce a response through the pinned deployment id.
- Unblock every member after a group probe: rejected because a successful
  sibling can hide a broken deployment, and a failed group probe does not
  identify the failing member.
- Keep one static all-tier prompt: rejected because definitions are filtered to
  the published tiers, leaving the classifier labels out of sync.
- Append `-2`, `-3`, or a provider label on collisions: rejected because the
  suffix becomes apparent model identity, breaks scoring and violates the
  operator's identity rule.
- Treat `auto` or `auto-*` as gateway-defined routers: rejected because router
  rows can be identified from their configured router shape and names are
  operator choices.
- Treat effort suffixes as proof by themselves: rejected because a real
  standalone model can end in `-high`; fold only when the base group is present.
