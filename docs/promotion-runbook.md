# Atomic promotion runbook

A merge is not a deployment. This runbook promotes one reviewed, immutable plan,
verifies what the **next naturally scheduled** job actually loaded, and keeps the
incumbent until the configured cohort passes predeclared stop thresholds. The
checks are implemented in `auto_router_pool.promotion`; no credential, node id or
customer record is published.

## 0. Preconditions (all must hold)

- The reviewed revision is merged through the repository's existing checks.
  Do not create new permissions for the promotion.
- The authorized checkout is **exactly** the reviewed revision, clean, and
  descends from the incumbent (`checkout_receipt`). A dirty or untracked file is
  refused rather than carried into a deployment.
- The plan digest and the applied-config digest are recorded; the incumbent
  revision and config digest are recorded for rollback.
- An isolated dry run has exercised the exact service scope, first/retry/fallback
  capability and health. A run that cannot name its scope is not a dry run.
- The environment protecting the deploy job has the existing required
  reviewers and, where configured, prevents self-review.

## 1. Publish as a compare-and-swap

`promotion.promote` reads the live config digest first. If it is not the
incumbent digest the plan reviewed, the promotion aborts **before** writing:
another writer moved the configuration. After writing, it reads the config back
and compares the digest. A mismatch restores the incumbent and returns
`restored`; a partial plan is never left live.

LiteLLM ownership matters (v1.103.0+): a key declared in `config.yaml` is owned
by the file, and `/config/update` returns HTTP 400 for it. The promotion must
use the path that owns the key — the file for YAML-owned settings, the database
API otherwise — and treat a 400 as "not published", not as a retry with a
different key.

## 2. Verify the next scheduled load

`promotion.scheduled_receipt` accepts only a run that:

- was triggered by `schedule` (a manual `workflow_dispatch` is not evidence);
- started at or after the promotion, in UTC;
- exited 0;
- read the reviewed revision;
- reports both an applied digest and a read-back digest equal to the plan.

The plan's `promoted_at` and every scheduled `started_at` must carry a UTC
offset (`Z` or `+/-HH:MM`). A fraction of a second is read exactly, in extended
`HH:MM:SS.f` form only; a fraction of the offset (`+01:00:00.5`) is refused.
Receipts are compared by instant, not by text, so `10:01:00Z` and
`19:01:00+09:00` are the same moment.

How to read the result (`verified`, `reason`, `receipt`):

| Situation | `verified` | `reason` | `receipt` |
| --- | --- | --- | --- |
| earliest run proves the plan (or several tied at the earliest instant all do) | true | `ok` | the receipt |
| no scheduled run at or after the promotion | false | `no_scheduled_run` | none |
| earliest run fails, alone | false | its causes joined by `+` | that receipt |
| runs tied at the earliest instant all fail | false | every distinct cause joined by `+`, in the order `exit_status`, `revision`, `applied_digest`, `readback_digest` | none |
| runs tied at the earliest instant disagree (some prove the plan, some do not) | false | `equal_earliest_conflict` | none |
| a scheduled row's `started_at` cannot be read | false | `scheduled_start_invalid` | none |
| a row is not an object, or the collection is not iterable | false | `scheduled_receipt_invalid` | none |

- A tie is judged as a set, so the answer never depends on the order the
  receipts were listed. No run id or sequence number is used to break a tie;
  the receipt contract does not carry one.
- An unreadable start or row fails closed even when a later run succeeded,
  because the unreadable one could be the earliest. Fix the receipt source and
  read again; do not drop the row to get a pass.
- `equal_earliest_conflict` is not a pass. Read the tied runs yourself, and
  keep the incumbent until one scheduled run unambiguously proves the plan.
- An unreadable `promoted_at` is refused earlier: `promotion.validate_plan`
  raises `promotion_start_invalid` before `promote` reads or writes anything.

GitHub runs scheduled workflows on the latest commit of the default branch and
may delay them under load; it disables them after 60 days without repository
activity. The operator waits for the next natural run. **Do not force-run the
scheduler or restart services to manufacture a receipt.** If the scheduled run
does not appear or reads a different digest, restore the incumbent.

## 3. Cohort gate

Start with one limited cohort and the stop thresholds recorded in the plan:

| Stop | Action |
| --- | --- |
| capability violation | restore |
| reliability drop above the registered bound | restore |
| p95 latency ratio above the registered bound | restore |
| cost ratio above the registered bound | restore |
| unknown configured state | restore |

`promotion.cohort_decision` returns `expand` only when every observed metric is
present and inside its bound, the cohort reports `configured: true`, and there
are zero capability violations. Verify the receipts before expanding; a
missing metric is not a healthy cohort.

## 4. Rollback

Rollback is the same CAS in reverse: publish the recorded incumbent config
digest and read it back. If the incumbent digest itself cannot be restored
atomically, leave the current state documented and name the next owner. Record
the rollback digest and the failed threshold; do not retry with a looser bound.

## 5. Close-out

Close only with:

- sanitized promotion record: revision, plan digest, applied/read-back digest,
  UTC scheduled start, exit state;
- configuration read-back from the scheduled job (not a sync message);
- rollback proof if the cohort failed;
- post-release reliability and cost evidence over the agreed observation
  window.

Runtime receipts that identify a deployment or a tenant stay in the approved
internal channel. The public issue receives aggregate status only.

## References

- GitHub Actions, **Events that trigger workflows — schedule**: default branch,
  latest commit, UTC, delay/drop behaviour, 60-day inactivity disable.
  https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows
- GitHub Actions, **Deployments and environments**: required reviewers,
  prevent self-review, deployment protection rules.
  https://docs.github.com/en/actions/reference/workflows-and-actions/deployments-and-environments
- LiteLLM, **YAML configuration / config.yaml vs database settings** (v1.103.0+):
  key ownership, `/config/update` 400 for file-owned keys.
  https://docs.litellm.ai/docs/proxy/configs
- LiteLLM, **Router settings API**: `/router/settings` current values and
  readback. https://docs.litellm.ai/docs/routing
