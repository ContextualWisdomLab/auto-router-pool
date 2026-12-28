# ADR 0004 — A 404 withdraws the deployment

- Status: accepted
- Date: 2026-12-08
- Applies to: `--verify-tool-calling`, discovery probes, and any refresh that
  measures a pinned deployment.

## Context

A pinned tool round-trip answers `404` when the upstream no longer serves the
model id the deployment names. The row stays in `/model/info` because nothing
removes it: the tool pass recorded `unknown` with `cause: model_not_found` and
left it on the worklist forever. Every later run paid for the same dead
round-trip, a group kept a member that can never answer, and the coverage
denominator never closed. The live registry held six such deployments
(`cosmos-reason2-8b` twice, `dots-3-note-preview-openrouter`,
`flint-v1.0-openrouter`, `pplx-decider-v1.3` twice) on 2026-12-08.

A 404 is not an outage. A 429, a 5xx, a timeout or an unreachable transport
says the model might answer later; a 404 says this route does not exist.

## Decision

1. **Confirm before deleting.** `--verify-tool-calling --apply` re-probes a 404
   deployment once, pinned to the same `model_info.id`. Only a repeated 404 is
   a withdrawal. If the second answer is anything else, that answer becomes the
   record (a supported first turn is written normally) and nothing is deleted.
2. **Delete, then read back.** The deployment is removed through
   `/model/delete` and the registry is re-read; a row still present after the
   delete is reported in `remove_errors` and not counted as removed.
3. **Record the removal.** The group is written to the removal ledger
   (`catalog.record_removed`, reason `tool_probe_404`, 24-hour window) so the
   next discovery run does not re-register a route the upstream has withdrawn.
4. **Never remove on a maybe.** `429`, `5xx`, `unreachable`, `timeout`, a
   behavioural miss and a budget error never delete a deployment. They stay on
   the worklist with their cause.
5. **Preview is honest.** Without `--apply`, a 404 appears in `would_remove`
   and nothing is deleted. `removed` is empty.
6. **A failed delete is reported, not raised.** One dead row must not abort the
   rest of the pass; the next run retries it.

## Consequences

- The coverage denominator shrinks by the withdrawn rows, so `complete` can be
  reached without permanently blocked members.
- A model that is temporarily 404 at the gateway (for example a bad route that
  an operator is about to fix) is removed after two probes; the removal ledger
  is the audit trail and the row can be re-registered deliberately.
- Discovery uses a separate delete path for deployments it has just created.

## Addendum — Discovery delete reports

The gateway can accept a discovery delete while a replica still lists the
same deployment. Counting that deployment as removed gives a false withdrawal
report, including when the attempt to clear its pending removal fails.

If the registry still lists the exact deployment, report the removal as
unconfirmed before attempting to clear only that deployment's pending entry.
If the save cannot be confirmed, report the affected deployment for
reconciliation. Do not count it as removed or record a withdrawal from that
read. Other pending entries stay in place.
