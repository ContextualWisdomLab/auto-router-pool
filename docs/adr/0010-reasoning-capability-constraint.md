# ADR 0010 — Reasoning capability is a routing constraint

- Status: accepted
- Date: 2026-12-14
- Extends: ADR 0003 capability evidence and ADR 0007 no-heuristic policy

## Context

The tier taxonomy measures a reasoning benchmark as a quality coordinate. That score does not establish that the selected deployment accepts reasoning requests. The live registry also has stale or incomplete capability metadata, while models.dev publishes provider-keyed reasoning facts and OpenRouter publishes route-specific `supported_parameters` lists. Treating either metadata family as a guessed list of request defaults can change runtime behavior and attach another provider's behavior to the wrong route.

## Decision

Reasoning capability is an independent 0/1/unknown coefficient. Role and tier programs require coefficient 1 only where their explicit contract requires reasoning; missing evidence is not zero and is never inferred from a model name, benchmark score, `params`, or request output defaults. A reasoning-required candidate with unknown or negative evidence is infeasible and the tier is reported/withheld. The measured-reasoning row is part of the same minimum-cost program as quality, capacity, tools, and cost.

A provider-matched models.dev record may fill `supports_reasoning` and explicitly documented effort options. OpenRouter's explicit `supported_parameters` list is copied only to an OpenRouter route with a safe identity match. LiteLLM's model-price catalogue supplies deprecation dates and provenance; those dates are recorded as deprecation notices, never treated as inference shutdown dates. These fields are kept distinct from `litellm_params`, and ambiguous identities or missing values remain unresolved. Apply mode re-reads the registry and checks every written field.

## Consequences

- A reasoning tier cannot be populated by an unsupported or unmeasured route, even when its benchmark score is high.
- Quality-only tiers do not acquire a reasoning requirement merely because one task dimension measures reasoning.
- Some tiers may be withheld until the deployment or its provider catalogue supplies evidence. This is an explicit availability shortfall, not a fallback to a manually chosen model.
- Parameter-list coverage can remain partial. Source silence is reported rather than replaced by a universal OpenAI parameter set or guessed `litellm_params` values.

## Alternatives considered

- Reuse the reasoning benchmark coordinate as capability: rejected because quality and request support are different facts.
- Infer capability from reasoning-flavoured names or non-empty parameter defaults: rejected because neither proves the selected deployment supports reasoning.
- Copy OpenRouter lists to all compatible providers or populate universal defaults: rejected because a route-scoped contract is not portable across providers.
