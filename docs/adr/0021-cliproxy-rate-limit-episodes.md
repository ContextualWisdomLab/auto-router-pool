# ADR 0021 — CLIProxyAPI rate-limit episodes that do not clear

- Status: accepted
- Date: 2026-12-20
- Extends: ADR 0016 (reads its legacy per-upstream state but writes a separate v2 file)
- Numbering: drafted as 0019; renumbered because main took 0019 (no measured ceilings on uncapped deployments) and open PRs #185/#186 both claim 0020

## Context

CLIProxyAPI pools several upstream accounts behind the shared LiteLLM credential
`cliproxyapi-shared` (`quarantine.CLIPROXY_CREDENTIAL`). When every account for an
upstream model is throttled, the proxy answers `429` with
`{"error": {"code": "model_cooldown", "reset_seconds": N, "reset_time": "...",
"last_upstream_error": "..."}}` and a `Retry-After` header. The live answer on
2026-12-20 for `gpt-6-astra` was `Retry-After: 171414`, `reset_time: 47h36m54s`.

LiteLLM's health report keeps only the message text, so the reset can only be read
by asking the proxy directly (`rate_limit.probe_cliproxy`, one-token chat). ADR 0016
tracked one expected-release time per upstream and reported `stuck` only in a few
cases. It could not say when a limit started, how many probes had been made, or
whether a deployment with no announced reset had been limited for too long. Its
state was also not used by the plan, so a group that was still limited after
LiteLLM's own cooldown expired could re-enter a tier and fail again.

## Decision

1. **Episodes per deployment.** `rate_limit.py` keeps one episode per CLIProxyAPI
   deployment in `cliproxy-rate-limit-episodes-v2.json` (schema version 2, key
   `deployments`). The legacy `cliproxy-rate-limit-state.json` remains untouched
   for rollback safety. An episode records `started_at`, the earliest announced reset
   (`announced_reset_at`, the latest is kept too), `reset_source`
   (`reset_seconds`, `retry-after` or `reset_time`), the last upstream error with
   account e-mails and token-shaped strings redacted, the newest
   `history` probes, `probe_count`, `failed_probes`, `backoff_seconds` and
   `next_probe_at`, the observation time associated with each announced reset, and
   quota-reset evidence when available. No credential value is stored.
2. **Scope.** A row is tracked when it is on the `cliproxyapi-shared` credential
   and either blocked in the registry or held in LiteLLM's cooldown (Redis ids from
   `maintenance.cooldown_lookup`). Other credentials, including `hosted_vllm` routes
   with `Too Many Requests` text (PR #113), are out of scope.
3. **Classification of an answer.** `classify_response` gives one of `ok`,
   `budget` (402, or credit/budget wording without a 429 or `model_cooldown`),
   `cooldown` (429, `model_cooldown` or throttle wording), `server_error` (5xx,
   which is never a rate limit from its text alone) or `error`.
4. **Not-recovering.** An episode is `not_recovering` when either
   - a reset was announced and `announced_reset_at + grace_seconds` has passed while
     the latest probe is still a rate limit (`announced_reset_passed_still_limited`), or
   - no reset was announced and the episode is older than
     `unannounced_bound_seconds` (`no_reset_announced_bound_exceeded`).
   Otherwise the latest probe is classified as `cooling`, `budget_exhausted`,
   `upstream_error` or `unmeasured` as appropriate. Once a cooldown has been seen,
   `availability_held` remains true across non-200 probe results and all these
   states remain unavailable for routing until an `ok` probe clears the episode.
   Budget and 5xx results never trigger the `not_recovering` rate-limit diagnosis.
5. **Backoff.** Each unanswered probe sets `next_probe_at = now + backoff(failures)`,
   where `backoff` doubles from `backoff_base_seconds` up to `backoff_max_seconds`.
   When the detection deadline comes at or before the backoff expiry — including a
   probe answered exactly at the deadline, which still reads `cooling` — the next
   probe is scheduled at that deadline, so backoff never delays the verdict. The
   backoff never shrinks while an episode is open.
6. **Clearing.** An answering probe (`ok`) ends the episode at once. An episode also
   ends when its deployment leaves the registry or, for a blocked episode, when the
   block is lifted. Both are recorded in `cleared` with a reason. Both
   recovery-pending marker writes (block lifted, probe answered) are guarded by
   `--apply`: a preview reports `cleared` and writes nothing. A failed marker write
   is sticky for the run: a later successful write for another deployment cannot
   hide it, and the run reports `recovery_marker_write_failed`.
7. **Routing effect.** `rate_limit.unavailable_ids` gives the not-recovering
   deployments to `cli.run`, which unions them with LiteLLM's cooldown ids before
   `pool.unavailable_groups` and `live_units` run. A group with no other live
   deployment therefore leaves the tiers while it is not recovering. The watcher
   never writes to the registry, never deletes a deployment and never lifts a block.
   The existing recovery sweeps decide that; a successful episode clear persists a
   replan marker until a plan is successfully published, so maintenance cannot
   silently consume a recovery event. `plan_drift` also combines episode and Redis
   cooldown IDs. When a sweep unblocks a deployment in the same tick, the verified
   recovery outranks the watcher's earlier verdict: `rate_limit.reconcile_recovered`
   drops those deployments from the report (recording `recovery_sweep_unblocked` in
   `cleared`) before availability and drift are computed, and `plan_drift` counts
   them as returning groups. A healthy run's exclusion lists are its own
   measurements (`rate_limit.overlay_stored`): the persisted lists stand in only
   when the episode save or read failed.
7b. **An empty registry read is an outage.** `models()` maps an unreadable
   `/model/info` to an empty list. A watcher invocation whose `rows` are empty while
   episodes are saved keeps every episode, reports them unprobed with
   `registry_read_empty`, and writes nothing: an empty read must never delete
   episodes as `deployment_gone`, or the next tick would re-admit every throttled
   group without one answering probe.
8. **Configuration.** Every bound comes from `RateLimitPolicy`, with environment
   overrides and documented defaults:

   | Variable | Default | Source of the default |
   |---|---|---|
   | `AUTO_POOL_RATE_LIMIT_GRACE_SECONDS` | 60 | `CLIPROXY_RATE_LIMIT_GRACE_SECONDS` (ADR 0016) |
   | `AUTO_POOL_RATE_LIMIT_UNANNOUNCED_SECONDS` | 21600 | `CLIPROXY_UNAVAILABLE_RETRY_SECONDS` |
   | `AUTO_POOL_RATE_LIMIT_BACKOFF_BASE_SECONDS` | 600 | `CLIPROXY_COOLDOWN_RESET_MIN_INTERVAL` |
   | `AUTO_POOL_RATE_LIMIT_BACKOFF_MAX_SECONDS` | 21600 | `CLIPROXY_UNAVAILABLE_RETRY_SECONDS` |
   | `AUTO_POOL_RATE_LIMIT_PROBE_HISTORY` | 20 | Probes kept per episode |

   Invalid values raise `ValueError` naming the variable.
9. **Migration.** A version 1 file (ADR 0016: one entry per upstream with
   `first_seen`, `expected_release` and `deployments`) is read once. Each deployment
   becomes an episode that keeps the original start time and is due for a probe
   immediately, with the neutral `cooldown` scope: the v1 record does not say
   whether the deployment was registry-blocked or only in LiteLLM's cooldown, so
   the migrated episode is kept until a direct probe answers instead of being
   ended on the first unblocked row. The next save writes the separate v2 file; it
   never overwrites the legacy writer's path. An unreadable v2 file is an error,
   not an empty state: an applied refresh stops with `rate_limit_state_read_failed`
   and keeps the replan marker instead of publishing a plan on a guess.
10. **Reporting.** `cliproxy_rate_limit` in the plan, maintenance and refresh output
    lists `cooling`, `not_recovering`, `other` and `cleared`, each with `age_seconds`,
    `announced_reset_at`, `last_probe`, `recommended_action` and the policy used.
    `--health-report` adds a read-only snapshot, unless a maintenance pass in the
    same run already measured the episodes, in which case that report is kept. A `--watch` no-change exit prints
    the compact summary, including state-write failure. V2-aware `live.py` fallback
    selection also treats an active episode as unavailable.

## Consequences

Positive: a limit that outlives its announced reset is named, with its age and
action, and leaves the plan until one probe answers. Probe volume is bounded by
backoff. The state survives a restart. A preview writes nothing.

Every bound in `RateLimitPolicy` must be finite: NaN compares false to every
elapsed time, so a NaN bound would never flag an episode. The proxy restart in
`heal_stuck_cliproxy_cooldowns` records `last_reset_at` before restarting, and
refuses to restart when that record cannot be written, so an unwritable state
file cannot become a restart loop.

Negative: a group whose limit is real but long (for example a 2-day reset) is
reported `cooling` until the announced reset plus grace has passed, which is correct
by the definition but gives no earlier warning. The state file is a second source
beside the registry and Redis, so the drift check must read both.

## Alternatives considered

- **Keep ADR 0016's per-upstream expected release.** Rejected: it cannot count
  probes, has no backoff and cannot say which deployments are affected.
- **Delete the registry deployment when it is not recovering.** Rejected: ADR 0004
  reserves deletion for confirmed 404 withdrawals, and this condition is a limit
  that may still clear.
- **Lift the block from the watcher after a probe answers.** Rejected: the existing
  recovery sweeps already verify exact deployment identity before unblocking.
- **Use the proxy's management API for account state.** Rejected for now: the
  direct response already carries the reset, and no account identifier is needed.

## Verification

`tests/test_rate_limit.py` (fake clock, seeded random schedules) covers: no
positive before announced reset plus grace; detection after it; detection by the
unannounced bound; one success clears any episode; backoff monotone and capped
and never delaying detection; budget and 5xx answers kept apart; the version 1
migration; restart persistence; preview writes nothing; the Redis-cooled path keeps
a group unavailable after LiteLLM's cooldown expires; `plan_drift` in both
directions; out-of-scope rows are never probed; and the CLI wiring. Coverage of
`src/auto_router_pool/rate_limit.py` is 100% line and branch. The live check was a
dry run (`apply=False`) that wrote no gateway state. It found 33 cooling deployments
and 0 not-recovering ones, plus three `devin/*` upstream 5xx answers that are
classified `upstream_error`.
