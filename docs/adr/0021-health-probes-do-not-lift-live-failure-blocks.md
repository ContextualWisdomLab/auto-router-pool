# ADR 0021 — A healthy 1-token probe does not lift a live-failure block inside its retry window

- Status: accepted
- Date: 2026-12-23
- Operator programme: ADR 0007, item 76

## Context

`live_failure_sweep` blocks a managed deployment that fails real traffic (at
least `LIVE_FAILURE_MIN_ERRORS` = 5 errors and `LIVE_FAILURE_MIN_RATE` = 80%) and
writes `auto_pool_live_failure_blocked=True`. Its docstring promises that a
synthetic 1-token probe cannot lift that block, because a probe can return 200
while real streaming calls (`/v1/messages`) fail after HTTP 200; the block is
lifted only after `LIVE_FAILURE_RETRY_HOURS` = 24.

`blocked_recovery_sweep` broke that promise. Commit `1cee49d` removed
`LIVE_FAILURE_MARKER` from its `owned_markers` and made it clear the marker when
`health(deployment) == "ok"`. The refresh cron runs `blocked_recovery_sweep`
(`cli.py`, before `live_failure_sweep`) on every tick, so each run re-admitted what
the previous run had blocked. Refresh-log actions reported for `inkling-2-small`
on 2026-12-22 UTC:

| time  | action                                                      |
|-------|-------------------------------------------------------------|
| 17:43 | `live_failure` blocked (`anthropic_messages` 60/60 failed)  |
| 18:17 | `blocked_recovery` unblocked (`health_recovered`)           |
| 18:44 | `live_failure` blocked (17/17)                              |
| 19:17 | `live_failure` blocked (13/13), `blocked_recovery` unblocked in the same run |
| 19:45 | `blocked_recovery` unblocked                                |

Why `1cee49d` did it: a ban could be attributed to the wrong deployment, by
fallback `unknown provider for model` errors and pre-call `Context Window
exceeded` rejections. The same commit already excludes both error classes from
the failure statistics (`SPEND_FAILURE_QUERY`), so a new ban from those classes is
no longer written.

A second defect hid behind the first. The clear wrote
`LIVE_FAILURE_AT: None` and `LIVE_FAILURE_REASON: None`. LiteLLM merges a
`/model/{id}/update` PATCH with `model_dump(exclude_none=True)`
(`model_management_endpoints.py`, `updated_patch.model_info.model_dump(exclude_none=True)`
in the merge); only `SPECIAL_MODEL_INFO_PARAMS` (token and character prices) have
an explicit-null clear path. A `None` for an arbitrary `model_info` key is
therefore dropped and the stored value stays (the same behaviour ADR 0017 and ADR
0019 record for `rpm`/`tpm`/`max_output_tokens`). The registry on 2026-12-22 held
`auto_pool_live_failure_blocked=True` on 0 of 1,154 rows but a live-failure
reason/time on 50 rows, 26 of them on unblocked rows. `False` is kept, which is
why the marker cleared and the other two fields did not.

## Decision

1. `blocked_recovery_sweep` leaves a deployment alone while its live-failure
   marker is set and `now - auto_pool_live_failure_at < retry_hours` (default
   `LIVE_FAILURE_RETRY_HOURS`). This is the same inequality `live_failure_sweep`
   step 1 uses, so the two sweeps lift a block at the same instant and the probe
   can never lift it earlier. The sweep takes `now` and `retry_hours`
   parameters, like `live_failure_sweep`.
2. Outside that window the probe still recovers the block: a healthy answer
   after 24 hours, or a marker with no readable time (which `live_failure_sweep`
   can never lift, because it needs the timestamp). That is the recovery path
   for a wrongly attributed ban. A wrongly attributed ban newer than 24 hours is
   not recovered early; the statistics exclusion in `1cee49d` is what prevents
   new ones, and the ban is lifted by the 24 hour rule.
3. Both sweeps clear a live-failure block with `LIVE_FAILURE_CLEARED`
   (`marker=False`, `at=""`, `reason=""`), values the gateway keeps. Readers
   already gate on the marker (`blocked_recovery_sweep`, `live_failure_sweep`,
   `budget_sweep`, `cliproxy_recovery_sweep`, `pool.single_unit_groups`), and
   `_parse_iso("")` is `None`, so an empty time reads as unknown. No reader
   interprets the reason. `blocked_recovery_sweep` also clears reason/time left
   behind on a blocked row by the earlier `None` write.
4. No new marker, no new state file, no new sweep. The two existing sweeps keep
   their ownership; the probe sweep only stops reaching into the other's window.

## Consequences

- A deployment that fails real traffic stays out of the pool for the 24 hour
  window instead of being re-admitted every 30 minutes, so the 17/17 and 13/13
  failure bursts are not repeated each tick.
- A deployment really recovered is retried after 24 hours, as the original
  design intended; a deployment whose ban was wrong is lifted at the same point
  at the latest.
- The 26 unblocked rows that already carry a stale reason/time are inert: no
  reader acts on them without the marker, and the next block overwrites them.
  They are not rewritten by this change; clearing them needs a registry write,
  which this change does not run.
- Residual risk: a wrong ban newer than 24 hours stays blocked up to 24 hours.
  Accepted because the exclusion in `1cee49d` removes the known sources.

## Alternatives considered

- **Restore `LIVE_FAILURE_MARKER` to `owned_markers`**: rejected. It would leave an
  undated or wrongly attributed block with no way out, since `live_failure_sweep`
  skips a block whose time it cannot read.
- **Let a healthy probe lift the block after N consecutive `ok` answers**: rejected.
  A 1-token probe is not evidence about streaming calls; N is a written-down
  constant with no measurement behind it.
- **Re-judge the block against the traffic log inside `blocked_recovery_sweep`**:
  rejected as a second implementation of `live_failure_sweep`'s statistics.
- **Clear reason/time with `None`, or add a delete-field call**: rejected. The
  gateway ignores `None` and has no field-removal operation (ADR 0017).

## Verification

`tests/test_quarantine.py`:

- a block 34 minutes old survives a healthy probe, with no health call and no write;
- the window closes at the instant `live_failure_sweep` lifts it (1 second inside
  is kept, exactly `retry_hours` recovers);
- a block older than the window, or without a readable time, recovers on `ok`;
- a fake gateway that drops `None` ends with `blocked=False`, marker `False`,
  time `""` and reason `""`, for both sweeps and for leftovers of the old write;
- a hypothesis property over block time, now, probe result and `retry_hours`:
  a block is lifted iff the probe answers `ok` and the window has elapsed.

`test_a_wrongly_blocked_live_failure_deployment_recovers_on_healthy_probe`
asserted the behaviour this ADR removes (an `ok` probe lifts a block of unknown
age). It is replaced by `..._recovers_after_the_window` with the same scenario
dated 2026-12-16 and the new clock.
