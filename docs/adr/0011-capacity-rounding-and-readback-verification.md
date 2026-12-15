# ADR 0011 — Preserve integer capacity ceilings and verify both token caps

- Status: accepted
- Date: 2026-12-15

## Context

The capacity measurement program produces integer RPM and TPM limits. Its no-solver
closed-form path calculated fractional window rates, but converting them with
`int` rounded down and could publish a limit below traffic already served. The
apply readback path also checked only `max_input_tokens`, allowing an output-cap
write to drift without rollback. LiteLLM's `/model/{id}/update` implementation
merges supplied `model_info` keys and excludes null values; it has no field-removal
operation, so an absent prior output cap cannot be restored by partial PATCH.

## Decision

Round each no-solver capacity rate upward with the integer ceiling. Verify every
`model_info` field in an applied change, including `max_output_tokens`, and retain
both previous token caps for truthful rollback.

## Consequences

Offline operation preserves the measured lower-bound invariant. Apply detects
input or output cap drift and restores the prior values. Existing changes that do
not include an output cap retain their previous rollback payload shape.

## Alternatives considered

- Keep truncation: rejected because it underestimates proven capacity.
- Verify only input: rejected because output-cap drift is equally observable and
  can alter serving behavior.
- Add a separate output-only verification branch: rejected because comparing all
  requested model-info fields prevents the same omission for future fields.
