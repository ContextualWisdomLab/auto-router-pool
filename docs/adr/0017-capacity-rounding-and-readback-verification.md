# ADR 0017 — Preserve integer capacity ceilings and verify both token caps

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
both previous token caps for rollback. Reject the entire batch before sending any
PATCH if it would set an output cap that was previously absent.

## Consequences

Offline operation preserves the measured lower-bound invariant. Apply detects
input or output cap drift and rolls back to the recorded values when available.
An apply batch cannot introduce a new output cap on an uncapped router because
PATCH cannot undo that change.

## Alternatives considered

- Keep truncation: rejected because it underestimates proven capacity.
- Verify only input: rejected because output-cap drift is equally observable and
  can alter serving behavior.
- Add a separate output-only verification branch: rejected because comparing all
  requested model-info fields prevents the same omission for future fields.

## Amendment 2026-12-28 (PR #102): scheduled readback verification

- Status: accepted (amends the decision above; no change to capacity rounding)
- Relates to: ADR 0014 (publication is gated on reviewed evidence)

### Context

`promotion.scheduled_receipt` must pick the first naturally scheduled run after
`promoted_at` and judge only that run. Four defects let the verdict depend on
something other than the evidence:

1. Receipts were compared by timestamp text, so equal UTC instants written with
   different offsets kept input order, and a failure and a success at the same
   instant verified or failed depending on which was listed first.
2. `datetime.fromisoformat` accepts more than six fractional digits only from
   Python 3.11 and truncates them to microseconds. `.0000001Z` and `.0000009Z`
   became one instant on 3.11 and later and were refused on 3.10, although the
   package supports Python 3.10 and later. This is a measured difference, not a
   hypothetical one.
3. `validate_plan` checked `promoted_at` only for being non-empty, so `promote`
   could read, write and report `applied` for a plan whose start the later
   scheduled readback refuses (`promotion_start_invalid`).
4. A receipt row that was not an object raised `AttributeError` instead of
   returning an unverified result, and two equal-earliest failures with
   different causes reported whichever cause was listed first.

### Decision

- `promoted_at` and every receipt `started_at` must be an ISO timestamp with a
  UTC offset. `validate_plan` rejects an unreadable `promoted_at` with
  `promotion_start_invalid` before `promote` reads, writes or restores.
- Instants are compared exactly. The fractional second is parsed from the text
  as a rational number and added to the whole-second UTC value, so ordering and
  the comparison against `promoted_at` are the same on every supported Python.
  A fraction is accepted only in extended `HH:MM:SS` form after `.` or `,`; any
  other fraction notation is an unreadable start, never a guess. This includes a
  fraction of the UTC offset (`+01:00:00.5`): it is refused rather than read as
  a fraction of the time of day, which would move the instant by one second.
- An unreadable `started_at` on a scheduled row is `scheduled_start_invalid`. A
  scheduled row that is not an object, or a receipt collection that is not
  iterable, is `scheduled_receipt_invalid`. Both fail closed with no receipt,
  because the unreadable row could be the earliest run. A row whose trigger is
  not `schedule`, and a scheduled run that began before `promoted_at`, are
  ignored.
- Receipts at the earliest instant are judged as a set, never by input order:
  all prove the plan, so `verified` with the receipt that has the smallest
  stable key; none prove it, so not verified with every distinct cause joined by
  `+` in the fixed order `exit_status`, `revision`, `applied_digest`,
  `readback_digest`, and no receipt selected; they disagree, so not verified with
  `equal_earliest_conflict` and no receipt selected. A single earliest receipt
  keeps its own cause list and is returned.

### Consequences

- Good: the verdict is a function of the set of receipts, tested over every
  permutation and a seeded randomized property check on Python 3.10 to 3.14.
- Good: a plan that cannot be proven is refused before the gateway is touched.
- Bad: a start written with a fraction in a notation other than extended
  `HH:MM:SS.f` was accepted on some Python versions and is now refused. No code
  in this repository produces or consumes scheduled receipts yet, so no existing
  caller is affected; a future producer must emit extended form.
- Bad: a tie with differing outcomes selects no receipt, so a caller that wants
  to display a receipt must read the group itself.
- Reason codes introduced or changed: `promotion_start_invalid` (an error raised
  by `validate_plan`), `scheduled_start_invalid`, `scheduled_receipt_invalid`,
  `equal_earliest_conflict`, and a joined cause string. ADR text and code use
  these names; `scheduled_start_ambiguous` was never implemented.

### Alternatives considered

- Break ties by a scheduler run id or sequence number: rejected because the
  receipt contract carries no such field, and inventing one would be an
  unverified claim. Failing closed needs no new evidence.
- Pick the first failure, or the first receipt, among equals: rejected because
  it reproduces the input-order dependence and drops a recorded failure.
- Truncate or round fractions to microseconds: rejected because it can reorder
  two real starts and hide the earlier failure.
- Reject any fraction beyond six digits: rejected because the receipt is
  evidence of a real instant, and exact comparison needs no such restriction.
- Rely on `datetime.fromisoformat` per Python version: rejected because the
  result differs between supported interpreters.
