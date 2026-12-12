# ADR 0010: EOL successor automation

- Status: Accepted
- Date: 2026-12-12

## Context
Provider retirement notices are authoritative lifecycle evidence. A retired
identity must not re-enter registration or routing, while an operator's manual
registration must not be deleted merely because a provider announced EOL.

## Decision
Retirement automation uses only a provider-recorded successor with its source
and verified lifecycle status. EOL identities are excluded from registration,
pool, tier, default, classifier, and fallback candidate inputs. Existing
assignments are redirected only when the successor is registered and its
contract evidence (output, tools, context, and task capability) is compatible;
otherwise the assignment is retained and the report records no replacement.
Writes use aliases/config patches, read back the result, and retain decisions
for retry. Repeated refreshes are no-ops.

## Consequences
Retired routes stop receiving new traffic without silently deleting operator
registrations. Missing or incompatible successors remain visible as an
unresolved condition rather than being guessed. Providers must publish a
successor for automatic replacement.

## Alternatives considered
- Infer a same-family or newest model: rejected because identity and contract
  equivalence cannot be established from a name.
- Delete every retired deployment: rejected because ownership and operator
  intent are separate from lifecycle notices.
