# ADR 0009 — Offline Lens score ingestion

- Status: accepted
- Date: 2026-12-12

## Context

LiteLLM Lens evaluates responses, but the router must not install Lens, call an
external evaluation service, or accept mutable score data. Quality evidence must
be reproducible and attributable to a run, dataset revision, rubric revision,
file digest, model, deployment, and inference effort. A missing or incomparable
measurement cannot be treated as zero.

## Decision

Accept only a local JSON export with a self-consistent SHA-256 digest, run,
dataset, rubric, quality-floor, sample-count, uncertainty, and per-row
provenance fields. Validate expected identities before attaching rows to model
rungs. Missing rows remain missing; required floors without measured rows fail
closed. Validated task values are added as separate `Goal.dims` coordinates and
quality floors become separate MILP inequalities. No aggregate or average score
is constructed.

If the file, provenance, quality floors, required measurements, or solver input
is invalid, no assignment is produced and the caller must retain the existing
application. This change performs no network calls, Lens setup, credentials,
or deployment writes.

## Consequences

The import is deterministic and auditable, and the existing multidimensional
MILP can enforce task-specific floors without changing its objective. Operators
must refresh the export when any identity or digest changes and must supply
sample and uncertainty metadata. Live CLI wiring remains an explicit caller
responsibility so offline validation cannot accidentally mutate a gateway.

## Alternatives considered

- Calling Lens during planning: rejected because planning must be offline and
  Lens owns evaluation.
- Averaging task scores: rejected because one construct must not compensate for
  another and averages hide missingness.
- Filling missing scores with zero: rejected because it fabricates evidence and
  changes the feasible set silently.
