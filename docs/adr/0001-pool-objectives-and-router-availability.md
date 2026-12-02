# ADR 0001 — Pool objectives, router availability, and supply chain

- Status: accepted
- Date: 2026-12-02
- Supersedes: the heuristic role/tier assignment and the group-level `auto`
  fallback that were in the tree before this record.

## Context

The pool exists to buy required quality at the lowest cost while failing as
rarely as possible: minimise input USD, minimise output USD, maximise equated
intelligence, maximise success rate, maximise TPM and maximise RPM. Those six
goals do not share a unit, so every attempt to collapse them into one number
(weighted sum, Pareto front, "quality per dollar") moved the decision into a
weight nobody could defend and made the result unreadable after the fact.

Two failure modes were observed live on 2026-12-02 and force the rest of this
record:

1. A tier's cheapest member was answerable and the router still returned 429
   (`No deployments available for selected model … Passed
   model=minimax-m3.1-flash`). The tier's *last* member had no fallback edge, and
   the selected group's cooldown ended the request before the next member was
   tried.
2. A client call failed with `GetModelRequest.name: unexpected model name
   format` because one deployment carried `gemini/devin/gemini-3-8-flash`: the
   catalogue slug kept its supplier route while the transport resolved to the
   native Gemini API. Every group probe passed, because a healthy sibling
   answered them.

## Decisions

### 1. The six goals are solved as a lexicographic program (Accepted)

`optimize.py` orders the goals and solves one MILP per goal with
`scipy.optimize.milp`. Each stage pins its optimum as a constraint, so a later
goal only breaks ties the earlier ones left open:

1. minimise input USD
2. minimise output USD
3. maximise equated intelligence
4. maximise measured success rate
5. maximise proven TPM
6. maximise proven RPM

The role's quality floor (`best index − role tolerance`) is a *constraint*, not a
goal: no price buys a model below it. Each column is divided by its own maximum
before it reaches the solver — a positive scale cannot change which solution is
optimal, and it keeps a TPM in the millions from swamping a dollar price.

### 2. Pareto fronts and weighted sums are rejected (Accepted)

A Pareto front is not a decision: the router must name one model, so the choice
would move to whichever point the caller picked. A weighted sum needs weights
with no unit and no provenance. Both are excluded from the code; the test suite
pins the trade-off order instead (`tests/test_optimize.py`).

### 3. Per-deployment overrides keep a router open (Accepted)

A router deployment is not an upstream. A cooldown there does not shed load, it
removes the pool's only entry point while members are healthy. `maintenance.
exempt_router_cooldowns` writes LiteLLM's per-deployment overrides for router
rows (`allowed_fails`, `cooldown_time`) into `model_info`, verifies the gateway
kept them, and records a backup before writing. Members keep their own cooldowns:
they are real provider deployments and a cooldown there is the correct answer.

### 4. A cooling tier member hands off inside its tier (Accepted)

`apply.tier_fallback_targets` makes each tier a ring: every member points at its
later siblings and the last member points at the tier's first entry. A cycle is
allowed when it stays *inside one tier*, because the members are price-equal and
the only cycle-free way to cover all of them is a group outside the tier — the
premium redirect this pass exists to avoid. A cycle that leaves the tier is still
refused.

### 5. Verification is per deployment, not per group (Accepted)

A group probe is answered by whichever deployment the router picks, so a healthy
sibling hides a broken one. `quarantine.verify_deployments` asks every deployment
of every managed group for its own answer and blocks only a *structural*
rejection (the model id itself is refused). A cooldown or a rate limit is a state
the deployment returns from, so it is left alone; the group's last usable
deployment is never blocked.

### 6. Writes are atomic and passes are idempotent (Accepted)

Every state file goes through `jsonstore.write_atomic` (temp file +
`os.replace`). Every pass that writes to the gateway backs up what it is about to
change, re-reads the gateway to verify the write, and reports what it could not
verify instead of assuming success. A preview (`apply=False`) writes nothing, not
even in-memory flags that describe gateway state.

### 7. Dependencies are declared, locked, and inventoried (Accepted)

A library the code imports is declared in `pyproject.toml`, resolved into
`uv.lock` (which pins hashes), and installed into the project virtualenv. No
import may depend on a package that happens to be present.

### 8. Supply chain is gated by an SBOM (Accepted)

`python -m auto_router_pool.sbom` emits a CycloneDX 1.5 document for the running
environment; `--check` exits non-zero when an installed package is missing from
`uv.lock` or has no pinned hash. The gate is the security measure: an inventory
that cannot be checked is documentation, not control.

### 9. Cost concentration is a monitored regression (Accepted)

The pool must not drift toward the most expensive admissible model. Three things
hold it in place: the LP's cost-first order, the budget role's distinct model
(never a model another role already holds), and strict incumbency (an admissible
incumbent keeps its role, so a tie does not churn traffic onto the newest model).
Any change to role selection must report the per-role model and its measured run
cost before and after. `scripts/spend-share.py` prints today's ledger split
between the router groups and direct calls: a spike inside `auto` means the pool
is concentrating, a spike elsewhere means a client named an expensive model
itself. On 2026-12-02 the pool ran 179 calls for $0.207 while a single advisor
group (`__advisor_astra`, 7 calls, ~50k-token contexts) took $0.647 — so the
concentration the ADR warns about is measurable and, that day, outside the pool.

### 10. No model name is written into the code (Accepted)

A model name in the source is a policy that outlives its evidence: it keeps an
expensive model in a tier after the roster changed, and it survives a rename as a
silent failure. Every place that used to name models now reads the roster or the
operator's data:

- `live.required` derives each fallback chain from the groups the routers can
  select, ordered by family, then measured price, then liveness; the resort is
  last. Previously four names and their hops were written down.
- `maintenance.repair_cooldowns` clears the cooldown of every pooled deployment
  the host owns, not nine named models.
- `aa.decision_slug` looks a model up under its own slug; the caller supplies the
  alias map as data, and the built-in table is gone.
- The CLIProxyAPI route (`CLIPROXY_ARGON_PUBLIC` / `CLIPROXY_ARGON_UPSTREAMS`) is
  operator configuration; with no value the pass does nothing instead of
  registering a guessed model.
- What is left is naming *grammar* (`live.FAMILIES` maps a prefix to a vendor),
  not a choice of model.

The consequence is intended: a new model joins a tier because the measurements
put it there, and an expensive model leaves one the same way.

## Consequences

- A tie in every goal is resolved by the candidate order, which is the roster
  order — stable across ticks, so an unchanged roster produces an unchanged pool.
- The tier rings mean that when every member of a tier is cooling, a request
  walks the tier once and then fails. That is bounded by LiteLLM's fallback
  depth and by the members being price-equal; it never escalates to premium.
- `scipy` is a hard runtime dependency of role selection. `optimize.available()`
  reports its absence and the previous heuristic stays in charge rather than
  crashing a tick.
- Router exemptions are written as `model_info`, which survives the planner's
  own patches, so the pass is a no-op after the first write.

## Open items

- **Review threads on PRs #15–#18** could not be read: the GitHub API answers
  `403 API rate limit exceeded` for `pulls/{n}/comments` (verified again
  2026-12-02 07:19 UTC, `rate_limit.core.remaining = 0`). Nothing was applied
  without reading it.
- **A cooling router** is prevented, not recovered: if an operator sets
  `disable_cooldowns=false` and the router cools anyway, the per-deployment
  override is what lifts it on the next applied tick. There is no separate
  alert for "the exemption disappeared".
