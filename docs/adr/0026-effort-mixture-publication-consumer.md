# ADR 0026: effort mixture publication and per-request consumer

Date: 2026-12-28
Status: accepted
Supersedes: none (complements ADR 0023 "effort is a mixture variable")

## Context

PR #206 added `assign.effort_mixture`, an LP that computes the cheapest mix of
two adjacent measured effort rungs whose *expected* index clears a tier floor
without inventing an unmeasured rung. The LP was never wired to tier
publication or to any consumer: it returned `[(effort, weight)]` but nothing
read it, and nothing could send weights upstream.

## Problem

`effort_mixture` is producer-side math with no publication path and no
consumer. Making it "drive" per-request effort selection requires answering
what the installed LiteLLM can actually express:

- `tier_model_configs[tier]` carries a single `reasoning_effort` per
  `(tier, model_name)` entry.
- Duplicate model names collapse: `_litellm_params_for_model` returns the
  *first* entry matching `model_name`; a second entry for the same model with
  a different effort is ignored.
- `tiers[tier]` is a pool of model names chosen by uniform `random.choice`;
  there is no weight field and no per-model effort distribution.

So a published mixture cannot be represented as weights in
`tier_model_configs`, and repeating a model name does not create a working
distribution.

## Decision

1. **Producer:** `assign.effort_mixture` (via `_mixture_over`) remains the
   computation. `assign.members` records the mixture per admitted model in its
   report receipts and an optional `mixtures` output dict, as advisory
   evidence of the intended per-request distribution. It never changes which
   model is admitted or which single rung is published, so existing tier
   composition is preserved.

2. **Publication (wire):** unchanged. `tiers.build` continues to publish one
   `reasoning_effort` per model per tier — the cheapest rung that clears the
   floor. Previous single-effort behavior is fully preserved. No weights are
   ever sent upstream.

- **Consumer:** new opt-in adapter `auto_router_pool.effort_consumer`.
   `EffortConsumer` reads the mixture document `{tier: {model: [(effort,
   weight)]}}`, samples one supported discrete effort per request according to
   the weights, and applies it at the provider boundary (`reasoning_effort` on
   the request params). It never forwards weights, never sends an unsupported
   effort, and falls back to `default_effort` (previous behavior) when no
   mixture is published for a `(tier, model)`. The caller first selects the
   model through the existing tier/fallback policy; the consumer never chooses
   or weights models.

   It is not wired into any running installation and is not activated by this
   change. Activation requires integrating `EffortConsumer` into the request
   path, or a LiteLLM release that honors effort weights.

## Evidence limits

- The production tier floor is a per-construct vector (`TIER_DIMENSIONS` per
  router/tier), while `effort_mixture` operates on a scalar index floor. The
  mixture is therefore recorded only for scalar-floor tiers (e.g. aggregate
  index paths such as `auto-classify`); per-construct vector floors admit a
  single rung and record no mixture. This is a scope limit, not a bug.
- Mixture weights are derived from measured run cost and measured index only.
  No interpolation, no price proxy, no unmeasured rung.
- The consumer's probabilities are verified deterministically offline against a
  synthetic provider boundary; no live traffic, no paid sweep.

## Backward compatibility

Tier publication output (`tiers` + `tier_model_configs`) is byte-identical to
before for every admitted model. `members()` keeps returning
`[(name, effort)]`. The `mixtures` parameter and `effort_mixture` key in
report receipts are additive.

## Risks

- If the consumer is integrated later, its sampled effort must be coupled to
  the same model, tier, weight, evidence and cost the planner used; models
  must not be weighted by the number of rungs.
- Until activation, the live pool serves the single published rung and gets no
  mixture benefit; no savings claim may be made from the smoke test or the
  publication alone.
