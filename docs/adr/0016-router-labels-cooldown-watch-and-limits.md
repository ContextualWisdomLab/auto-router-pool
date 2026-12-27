# ADR 0016 — Router labels, CLIProxyAPI cooldown detection, and post-apply limits

- Status: accepted
- Date: 2026-12-20
- Extends: ADR 0007, ADR 0008, ADR 0015

## Decision

1. Router names are operator-chosen model group labels created by this software,
   not built-in gateway objects. `tiers.policies` selects the custom task
   contract by the tier taxonomy, `tier_contract` resolves a contract by
   taxonomy when the router label is unknown, and `apply.plan` decides custom
   fallback handling from the presence of `tier_definitions`. A stale
   `fallback_tier` is removed for any router without custom definitions.
2. `quarantine.cliproxy_rate_limit_watch` measures cooldown release through
   CLIProxyAPI's direct one-token response (`reset_seconds`, `Retry-After`,
   `reset_time`) for blocked groups whose LiteLLM health reports a cooldown. It
   persists the measured expected release in `cliproxy-rate-limit-state.json`
   and reports `stuck` when the release time has passed, when the reset is
   already zero, or when the readable countdown does not advance with wall
   time. It reports only; it does not reset the proxy or unblock deployments.
   The report is part of maintenance and refresh quarantine output.
3. Refresh runs `maintenance.router_metadata_pass` after `apply_changes` so a
   router's `rpm` and `tpm` are maximized over the members of the just-published
   tier map, not the previous map.
4. Every change is verified with Graphify and Codegraph, focused tests, live
   readback, and then committed, pushed, opened as a PR, and merged.

## Verification

Focused tests cover the structural router contract, the CLIProxyAPI cooldown
parser and stuck watchdog state transitions, and existing maintenance/apply/
quarantine behavior. Live verification reads `/model/info` to confirm the
router limit values and the state file created by an applied maintenance run.
