# ADR 0019 — Never write measured lower bounds as hard ceilings on uncapped deployments

- Status: accepted
- Date: 2026-12-20

## Context

`limits.apply_limits()` previously copied observed spend-log peak `rpm` and `tpm`
into `model_info.rpm` and `model_info.tpm` whenever a deployment left those
fields unset. However, LiteLLM's `latency-based-routing` strategy
(`lowest_latency.py`) treats `model_info.rpm` and `model_info.tpm` as hard
pre-call ceilings (`item_tpm + input_tokens > _deployment_tpm` or
`item_rpm + 1 > _deployment_rpm`) rather than soft load-balancing weights.

Observed traffic is strictly a lower bound on provider supply (`true_ceiling >= measured`),
never an upper bound. Writing a quiet-hour observation (for example, `rpm=1, tpm=97`
or `rpm=19`) into an uncapped deployment's hard ceiling creates an irreversible
one-way ratchet: LiteLLM rejects normal requests before they reach the upstream
provider, so future spend logs can never prove a higher rate, and LiteLLM's
partial `PATCH /model/{id}/update` ignores `null` values (ADR 0017) so the cap
cannot be cleared through the API.

## Decision

`limits.apply_limits()` never writes `rpm` or `tpm` onto an uncapped field
(`stated is None`). When `measured_wins=True`, it only raises an already-stated
ceiling that served traffic strictly exceeded (`measured > stated`). In-memory
capacity estimation (`observed_limits`, `observed_deployment_limits`) continues
unchanged for role assignment and reporting.

## Consequences

- Uncapped deployments remain uncapped in LiteLLM and are governed by real
  upstream rate limits and cooldowns instead of quiet-hour demand ratchets.
- Operator-stated ceilings that turn out to be stale lower estimates are still
  raised monotonically when real traffic exceeds them.
- Previously ratcheted live deployments require one-time cleanup in the LiteLLM
  database because partial PATCH cannot remove existing keys.

## Alternatives considered

- **Add a minimum floor (e.g., only write if `rpm >= 50` and `tpm >= 200_000`)**:
  rejected because any static threshold still turns a lower bound into a hard
  cap (a paid 2,000 RPM deployment seeing 55 RPM in a quiet hour would still be
  locked at 55 RPM).
- **Multiply observed demand by a safety factor (e.g., 2x)**: rejected because
  `2x` of a quiet-hour rate is still an arbitrary fabricated ceiling and violates
  the repository's no-invented-limits principle.

- In multi-deployment groups (`size > 1`), `apply_limits()` only raises a deployment's stated ceiling when that deployment has its own per-deployment spend-log measurement (`basis == "measured"`); group totals are never split via `group_share` to raise an unmeasured sibling's stated ceiling.
- `maintenance.router_metadata_pass()` follows the same invariant for parent routers: an uncapped router (`rpm`/`tpm` unset) is never stamped with a ceiling from its members, and a router carrying a legacy numeric ceiling (which LiteLLM `PATCH` cannot delete per ADR 0017) is only raised monotonically using member stated ceilings and observed `limits` throughput (never lowered).
