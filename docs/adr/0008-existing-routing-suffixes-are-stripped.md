# ADR 0008. Existing groups carrying a routing suffix are stripped, not grandfathered (2026-12-09)

- Status: accepted
- Date: 2026-12-09
- Supersedes in part: ADR 0007 point 2 implementation boundary

## Context

Point 2 of ADR 0007 said "No suffix-based model/provider distinction." In
practice the suffix was stripped only at *creation* time
(`catalog.plan`, `extra_catalogs.lmstudio_public_name`,
`extra.plan_credential_models`, `extra.plan_openrouter_stealth`), while
everything already registered kept its suffixed public name:

- `tiers.build()` published tier and `tier_model_configs` names verbatim, so
  the live `auto` router still listed `lfm-3-1.7b-openrouter` in every tier.
- `plan_lmstudio` / `plan_credential_models` reused
  `previous["model_name"]` verbatim on every refresh.
- `seed_missing_tiers` seeded an empty tier as `(model, None)`, so the seeded
  model published `{}` `litellm_params` (no `reasoning_effort`) beside siblings
  carrying a tier effort -- the same dropped-effort class of bug as the
  exploration slot fixed by `986c459`.
- `--watch` never noticed: the fingerprint cannot see a config name, and the
  fast path slept through it.

The result the operator saw: a tier named `lfm-3-1.7b-openrouter` whose public
group still exists only under that suffixed name, with an empty
`litellm_params` that let the gateway default take over.

## Decision

A suffix is not an identity, and an already-registered group is not an
exception. Existing suffixed groups are stripped on the next refresh:

1. `tiers.build()` never publishes a routing suffix. Tier lists and
   `tier_model_configs` are written under the canonical name; the effort
   supports lookup falls back to the unsuffixed name, and a canonical name
   already present in the same tier is not duplicated.
2. `maintenance.routing_suffix_pass` renames the deployment's public
   `model_name` via `PATCH /model/{id}/update` with `{"model_name": public}`,
   leaving the upstream `litellm_params.model` route untouched. A suffixed
   name whose bare form already exists as a different group is reported as
   `skipped_collision` and never silently merged.
3. The planners in `extra_catalogs` strip the reused previous name instead of
   republishing it verbatim.
4. `apply.suffix_drift` plus the `--watch` fast-path guard force a re-plan when
   a live router still publishes a suffixed tier entry, so the healed config
   reaches LiteLLM without waiting for a catalogue change.
5. `seed_missing_tiers` inherits the router's dominant text-tier effort instead
   of writing `(model, None)`, for the same reason `add_exploration` inherits
   the tier effort.

## Consequences

- After one applied refresh, no tier, tier config, or public group name in the
  pool carries `-openrouter` or `-nim`. The upstream route
  (`openrouter/openai/gpt-4o-openrouter` and similar) is unchanged -- only the
  public identity loses the provider tag.
- A gateway that refuses a `model_name` PATCH reports `failed` in the
  `routing_suffix` pass output; the tier rewrite still publishes the canonical
  name, so the gap is visible rather than silent. (LiteLLM's update endpoint
  accepts `model_name` in the body, the same field `catalog.apply_plan`
  already sends.)
- `strip_routing_suffix` is idempotent, so re-running every pass is a no-op
  once healed.

## Reversal

Revert the `strip_routing_suffix` call in `tiers.build()`, the
`routing_suffix_pass` wiring in `cli.py`, and the planner strips; groups created
under a suffixed identity before this ADR keep working because stripping only
ever removed the suffix from the *public* name.

## Related

- ADR 0003 ("A suffix is not an identity"), ADR 0007 point 2.
- `986c459` (exploration-slot effort inheritance -- same dropped-effort class).
