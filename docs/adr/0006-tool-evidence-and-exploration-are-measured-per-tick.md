# 0006. Tool evidence and the exploration slot are measured per tick

- Status: accepted
- Date: 2026-12-08
- Supersedes nothing; extends ADR 0003 (tool evidence) and ADR 0005
  (exploration slot).

## Context

Two defects remained after ADR 0003 and ADR 0005, both visible in the live plan
of 2026-12-08 (`tier_constraints`, `tier_gaps`, `status`):

1. **A tool tier lost a reachable group for one unverified deployment.**
   `contracts.verdict` requires every live deployment of a group to carry a
   verified `tool_calling` record. `mistral-large-4` has one live deployment
   (`6242711e-...`) whose probe answers `http_429 / credits_exhausted`, so the
   group was rejected from `CODE`, `OPS` and every `COMPLEX` tier with
   `tools_unknown` even though its sibling deployment proves tool support.
   `nemotron-3-ultra-550b-a55b` had the same shape (`3e99ddf5-...`). The tier
   receipts named it, but the normal tick never ran the tool probe -- only the
   explicit `--verify-tool-calling` mode did -- so the cell could stay unknown
   indefinitely. A card claim did not help either: ADR 0003 keeps claimed rows
   off the verification worklist, and `contracts` does not accept a claim as
   proof, so those rows could never become admissible.

2. **The exploration slot carried models no request could reach.**
   ADR 0005's caller filtered on `chat_capable` only. The live plan therefore
   appended `ergo-1.0:free` (`unavailable_403`), an `ernie-5.5` group served by
   another model's fallback, and `tinsel-alpha` (`unavailable_401`) to every text
   tier. Three of the four reachable unmeasured free groups
   (`flint-latest`, `lfm-3-1.7b-openrouter`, `laguna-xs-2.1`) competed for the
   two slots and could lose to an unreachable one.

The user's requirement was that the tool probe runs when tool information is
missing, that free models stop disappearing from the pool, and that tiers carry
more models. Both defects are measurement-selection bugs, not policy problems:
the measured roster is small (5 scored candidates), so every reachable model
matters.

## Decision

### 1. The tick measures the tool gap before compiling the contract

In the normal plan tick, after the availability probe and before
`contracts.inventory`, the plan calls

```python
tool_verify.verify(
    client, rows, home, aliases=aliases, apply=args.apply,
    groups=set(scored), include_claims=True, write_report=False,
)
```

- `groups` scopes the worklist to the groups that answered this run's chat
  probe. A probe of an unreachable model would only record the outage again.
- `include_claims` adds an unknown deployment whose card claims
  `supports_function_calling: true`. That claim is not proof (`contracts` still
  rejects it), but it is the information the plan needs, so it is measured
  rather than read as a missing capability. A negative claim is not re-probed:
  no measurement would change the verdict.
- When a record was written (or a 404 removed), the tick re-reads the rows so
  the membership program judges the catalogue it just measured.
- `--verify-tool-calling` keeps ADR 0003's rule for the whole-registry coverage
  pass, and only that pass writes `tool-calling-verification.json`; the tick's
  summary is reported under `tool_evidence` in the plan.
- A 429/5xx or behavioural miss stays `unknown`: it is reported with its cause,
  never written as a verdict, and never removes a deployment.

### 2. Exploration discovery requires the same availability evidence as membership

`cli.exploration_groups` selects `name not in candidates`, `name in reachable`,
`name in stealth or name in free`, and `chat_capable`. `reachable` is the set of
groups that answered this run's chat probe, the same evidence the measured
candidates use. A withdrawn stealth listing or a free route whose key is
exhausted no longer appears in the discovery receipt.

Following ADR 0011, the bounded exploration receipt does not publish its
candidates into a production tier. Tier order is not a safe traffic-share
control because members are selected randomly. The score band is not widened,
and only candidates with measured quality evidence can be tier members.

## Consequences

- In the live run that motivated this ADR, the tick's tool pass measured 2
  unverified deployments of 22 across the reachable groups and got
  `http_429 / credits_exhausted` for both: the exclusion is now a capacity fact
  with a cause, not an unmeasured one. 20 of 22 deployments were already
  verified.
- The bounded discovery receipt records reachable free/stealth groups separately
  from production membership. The recorded candidates remain registered and are
  re-probed each tick, so recovery makes them eligible for a later measured
  evaluation without admitting them to a tier automatically.
- Tier membership grows only when measured candidates satisfy the tier's full
  construct floor and operational contracts. Missing task coordinates withhold
  that tier; they do not widen the score band or add exploration traffic.
- A group whose live deployment cannot serve (exhausted credits) remains
  excluded from tool tiers until it answers. That is the contract working as
  designed; the report names the deployment and the cause.
