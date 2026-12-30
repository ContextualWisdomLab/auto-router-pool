"""Prove tool-calling support for every chat deployment in the registry.

A catalogue claim is evidence, not a measurement: ``supports_function_calling``
is a model-card boolean, and a deployment with no card at all carries no claim.
The only statement that holds for a deployment is a tool round-trip against
that deployment, pinned by ``model_info.id``. This pass probes every chat
deployment that has no verified ``tool_calling`` record yet and records the
verified answer, so the tool dimension can reach full coverage instead of
stopping at "advertised".

Coverage is denominator-first, not a success count. Every chat row ends in one
of three buckets -- verified supported, verified unsupported, or unresolved
with the reason the probe gave (budget, 429, unreachable, fallback, timeout).
Aliases, routers, blocked rows and non-chat operations are excluded with their
own reason, so no row can disappear from the report. A 429 or 5xx is
``unknown``, never a zero: the deployment stays on the worklist and the next
run retries it.

``apply`` is the only write path. Each verified answer is patched into
``model_info.tool_calling`` and read back; a patch the gateway accepts but does
not persist is reported as unverified rather than counted.

Reference (checked 2026-12-08): ``client.probe_tool_roundtrip`` and
``audit.probe_tools`` already define the round-trip and the deployment pin.
"""
from __future__ import annotations

import concurrent.futures
import datetime
from pathlib import Path
import time
import urllib.error
import urllib.parse

from . import audit
from . import catalog
from . import contracts
from . import limits
from .tool_sources import _atomic


def _now_iso(now: float | None = None) -> str:
    """Format the supplied epoch time, or the current time, as an ISO UTC timestamp."""
    return datetime.datetime.fromtimestamp(
        time.time() if now is None else now, datetime.timezone.utc
    ).isoformat()


# A verified ``unsupported`` written by the old single-method probe from a
# behavioural miss is not a capability verdict: the endpoint accepted ``tools``
# and the model merely did not produce the expected call. Those records are
# re-probed so a tool specialist such as ``toolcall`` (stored as
# ``empty_final_answer``) can be corrected in place.
STALE_BEHAVIOUR_REASONS = frozenset({
    "no_tool_call", "wrong_function", "bad_arguments", "missing_call_id",
    "empty_final_answer",
})


def _tool_items(rows: list[dict], aliases=(),
                groups: set[str] | None = None) -> tuple[list[dict], dict]:
    """Every chat deployment with a tool cell, plus why other rows are out.

    ``audit.record`` owns the router/alias/blocked/no-id rules; this pass only
    keeps the rows that actually have a ``tools`` dimension to answer. ``groups``
    scopes the worklist to the groups a caller is about to route, so the plan
    measures the candidates it is about to judge instead of the whole registry.
    """
    items: list[dict] = []
    excluded: dict[str, int] = {}
    for row in rows:
        if groups is not None and row.get("model_name") not in groups:
            continue
        record = audit.record(row, aliases)
        cells = record.get("cells") or []
        if not any(cell["dimension"] == audit.DIMENSION_TOOLS for cell in cells):
            reason = record.get("skip") if not record.get("eligible") else (
                "not_tool_operation"
            )
            excluded[reason or "unknown"] = excluded.get(reason or "unknown", 0) + 1
            continue
        info = row.get("model_info") or {}
        declared = info.get("supports_function_calling")
        status = contracts.tool_status(info)
        stored = info.get("tool_calling") or {}
        stale = (
            status == contracts.UNSUPPORTED
            and str(stored.get("reason") or "") in STALE_BEHAVIOUR_REASONS
        )
        items.append({
            "group": record["group"],
            "deployment": record["binding"],
            "verified": status,
            "advertised": declared is True,
            "declared": declared is not None,
            "stale": stale,
            "item": record,
        })
    return items, excluded


def _answer(probe, client, item: dict) -> dict:
    """One deployment's answer, with a crash treated as unknown."""
    try:
        answer = probe(client, item)
    except Exception as error:  # a probe failure must not lose the ledger
        return {"status": contracts.UNKNOWN,
                "reason": f"probe_error_{type(error).__name__}"}
    if not isinstance(answer, dict):
        return {"status": contracts.UNKNOWN, "reason": "probe_unreadable"}
    status = str(answer.get("status") or "").strip().lower()
    if status not in (contracts.SUPPORTED, contracts.UNSUPPORTED):
        status = contracts.UNKNOWN
    result = {"status": status, "reason": str(answer.get("reason") or "unknown")[:80]}
    cause = answer.get("cause")
    if cause and status == contracts.UNKNOWN:
        result["cause"] = str(cause)[:60]
    # A supported verdict can still carry the follow-up's diagnosis; dropping
    # it here hid why a round-trip was incomplete.
    for key in ("roundtrip", "followup", "serving_id_missing"):
        if key in answer:
            result[key] = answer[key]
    return result


def _missing(answer: dict) -> bool:
    """Whether this answer is a withdrawal: the upstream has no such model.

    A 404, or a 400/422 whose body rejects the model id itself
    (``cause: model_not_found``), names a route the upstream no longer serves.
    A LiteLLM block condition (``no healthy deployments for this model``) is
    router state the gateway itself emits -- the deployment is still
    registered and may answer again -- so it is never a deletion target and
    never enters the removal ledger.
    """
    if answer.get("status") != contracts.UNKNOWN:
        return False
    reason = str(answer.get("reason") or "")
    if reason == "http_404":
        return True
    return reason in ("http_400", "http_422") and answer.get("cause") == "model_not_found"


def _patches(answers: list[dict], checked_at: str) -> list[dict]:
    """Create verified tool-evidence patches only for supported or explicitly unsupported verdicts."""
    patches = []
    for entry in answers:
        if entry["status"] not in (contracts.SUPPORTED, contracts.UNSUPPORTED):
            continue
        record = {
            "status": entry["status"],
            "verified": True,
            "method": "tool_roundtrip",
            "reason": entry["reason"],
            "checked_at": checked_at,
        }
        for key in ("roundtrip", "followup", "serving_id_missing"):
            if key in entry:
                record[key] = entry[key]
        patches.append({
            "group": entry["group"],
            "deployment": entry["deployment"],
            "status": entry["status"],
            "reason": entry["reason"],
            "model_info": {"tool_calling": record},
        })
    return patches


def _write(client, patch: dict) -> bool:
    """Patch one deployment's tool evidence and record a structured gateway rejection on failure."""
    identifier = patch.get("deployment")
    if not identifier:
        return False
    response = client.patch(
        f"/model/{urllib.parse.quote(str(identifier), safe='')}/update",
        {"model_info": patch["model_info"]},
    )
    if isinstance(response, dict) and response.get("error_status") is not None:
        patch["error"] = f"patch_{response['error_status']}"
        return False
    return True


def _readback(client, patches: list[dict], errors: list[dict],
              diagnostic_errors: list[dict]) -> None:
    """Verify verdicts and diagnostics independently against the registry."""
    after = client.get("/model/info")
    if not isinstance(after, dict) or after.get("error_status") is not None:
        errors.append({"error": "readback_failed"})
        for patch in patches:
            patch["stored"] = False
            expected = patch["model_info"]["tool_calling"]
            fields = [
                key for key in ("roundtrip", "followup", "serving_id_missing")
                if key in expected
            ]
            if fields:
                patch["diagnostics_stored"] = False
                diagnostic_errors.append({
                    "group": patch["group"],
                    "deployment": patch["deployment"],
                    "error": "diagnostic_readback_failed",
                    "fields": fields,
                })
        return
    by_id = {
        str((row.get("model_info") or {}).get("id")): row
        for row in after.get("data") or []
    }
    for patch in patches:
        row = by_id.get(str(patch["deployment"]))
        expected = patch["model_info"]["tool_calling"]
        record = ((row or {}).get("model_info") or {}).get("tool_calling") or {}
        stored = (
            record.get("status") == patch["status"]
            and record.get("verified") is True
        )
        patch["stored"] = stored
        if not stored:
            errors.append({
                "group": patch["group"],
                "deployment": patch["deployment"],
                "error": "readback_missing",
            })
        diagnostics = {
            key: value for key, value in expected.items()
            if key in ("roundtrip", "followup", "serving_id_missing")
        }
        diagnostics_stored = all(
            record.get(key) == value for key, value in diagnostics.items()
        )
        if diagnostics:
            patch["diagnostics_stored"] = diagnostics_stored
            if not diagnostics_stored:
                diagnostic_errors.append({
                    "group": patch["group"],
                    "deployment": patch["deployment"],
                    "error": "diagnostic_readback_missing",
                    "fields": [
                        key for key, value in diagnostics.items()
                        if record.get(key) != value
                    ],
                })


def verify(client, rows: list[dict], home: Path, aliases=(), *, apply: bool = False,
           limit: int | None = None, workers: int = 4, probe=None,
           now: float | None = None, remove_missing: bool = True,
           groups: set[str] | None = None,
           include_claims: bool = False,
           write_report: bool = True,
           verify_delays: tuple[float, ...] | None = None,
           sleep=time.sleep) -> dict:
    """Probe every unverified chat deployment and report exact coverage.

    ``limit`` bounds this run's round-trips (the rest stay on the worklist);
    ``workers`` bounds concurrency, because each probe is two provider calls.
    ``remove_missing`` turns a confirmed 404 into a deletion: the route is
    re-probed once, then deleted and read back, and the group is recorded in
    the removal ledger. Only a 404 can remove; every transient cause stays.

    ``groups`` limits the worklist to those model groups. ``include_claims``
    widens the gap rule for a caller that needs a measurement: ``contracts``
    accepts only a verified record, so a card claim is information for coverage
    but not proof for admission. Without the flag a claim keeps the row off the
    worklist (ADR 0003); the plan passes the flag because it is about to
    compile the contract and must not read an unmeasured claim as a missing
    capability. ``write_report`` is off for a scoped in-tick pass, so a plan
    does not overwrite the whole-registry coverage receipt with a subset.
    """
    pending_removal_errors = catalog.reconcile_pending_removals(client, home) if apply else []
    probe = probe or audit.probe_tools
    checked_at = _now_iso(now)
    items, excluded = _tool_items(rows, aliases, groups)
    already = sum(
        1 for item in items
        if item["verified"] != contracts.UNKNOWN and not item["stale"]
    )
    # A probe answers a gap, not an answered question. A deployment whose card
    # already declares a tool capability (true or false) carries information;
    # only the row with no claim and no measurement needs a round-trip. This is
    # also what the registry means by "tool information is missing": the free
    # models that were dropped had neither a record nor a card flag.
    no_info = [
        item for item in items
        if item["stale"]
        or (item["verified"] == contracts.UNKNOWN and not item["declared"])
    ]
    # The worklist is that gap, plus -- for a caller compiling the contract --
    # the positive card claims that are not proof: a group is dropped whole when
    # one live deployment has no verified record, so the claim must be measured
    # before the plan can admit it.
    missing = [
        item for item in items
        if item["stale"]
        or (
            item["verified"] == contracts.UNKNOWN
            and (not item["declared"] or (include_claims and item["advertised"]))
        )
    ]
    # A verified denial removes the whole group from every tool role, so one
    # stale denial outweighs a sibling that proved a round-trip. Re-measure a
    # denial when any non-router, non-alias deployment of the same group
    # (including a temporarily blocked sibling) already proved support: the two
    # disagree, and the denial is the one the program will believe. A group
    # whose every deployment denies tools has nothing to contradict it, and is
    # left alone.
    alias_set = set(aliases or ())
    proven = {
        str(row.get("model_name") or "")
        for row in rows
        if isinstance(row, dict)
        and (groups is None or row.get("model_name") in groups)
        and row.get("model_name") not in alias_set
        and not limits.is_router(row)
        and contracts.tool_status(row.get("model_info") or {}) == contracts.SUPPORTED
    }
    contradicted = [
        item for item in items
        if item["verified"] == contracts.UNSUPPORTED
        and not item["stale"]
        and item["group"] in proven
    ]
    seen = {item["deployment"] for item in missing}
    missing.extend(item for item in contradicted if item["deployment"] not in seen)
    with_claim = sum(
        1 for item in items
        if item["verified"] == contracts.UNKNOWN and item["declared"]
    )
    stale = sum(1 for item in items if item["stale"])
    # ``limit`` bounds every round-trip this run makes, confirmations
    # included. Probe in batches that reserve budget for confirming a
    # withdrawal in the batch, confirm before probing more, and spend any
    # budget a batch did not need on the next deployments. A withdrawal the
    # remaining budget cannot confirm stays unresolved for the next run; it
    # is never deleted on one probe, and the budget is never exceeded.
    budget = limit if isinstance(limit, int) and limit >= 0 else None
    pending = list(missing)
    todo: list[dict] = []
    answers: list[dict] = []
    first_pass_missing: list[dict] = []
    confirmed: list[dict] = []
    spent = 0
    while pending and (budget is None or spent < budget):
        remaining = None if budget is None else budget - spent
        if remaining is None or not (apply and remove_missing):
            batch_size = len(pending) if remaining is None else min(len(pending), remaining)
        else:
            batch_size = min(len(pending), max(1, (remaining + 1) // 2))
        batch, pending = pending[:batch_size], pending[batch_size:]
        todo.extend(batch)
        if workers > 1 and len(batch) > 1:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=max(1, int(workers))
            ) as pool:
                results = list(pool.map(
                    lambda entry: _answer(probe, client, entry["item"]), batch
                ))
        else:
            results = [_answer(probe, client, item["item"]) for item in batch]
        spent += len(batch)
        batch_answers = []
        for entry, result in zip(batch, results):
            answer = {
                "group": entry["group"],
                "deployment": entry["deployment"],
                "advertised": entry["advertised"],
                **result,
            }
            answers.append(answer)
            batch_answers.append((entry, answer))
        # A 404 is a withdrawal: the deployment id this probe pinned no
        # longer resolves upstream. Confirm once before deleting, and never
        # remove on a 429/5xx, an unreachable transport or a behavioural miss.
        for entry, answer in batch_answers:
            if not (remove_missing and _missing(answer)):
                continue
            record = {
                "group": answer["group"],
                "deployment": answer["deployment"],
                "reason": answer["reason"],
            }
            first_pass_missing.append(record)
            if not apply or (budget is not None and spent >= budget):
                continue
            # The second probe is the authoritative answer: a deployment
            # that recovers is neither deleted nor reported as would-remove.
            again = _answer(probe, client, entry["item"])
            spent += 1
            answer["first_reason"] = answer["reason"]
            if _missing(again):
                confirmed.append(record)
            else:
                # The second answer is the current one: a transient path can
                # recover, and the row must not be deleted on the first 404.
                answer.update(again)
    removed: list[dict] = []
    remove_errors: list[dict] = [dict(error) for error in pending_removal_errors]
    # Without apply there is no confirmation pass, so report the first-pass
    # candidates exactly as measured. With apply only confirmed withdrawals
    # are would-remove; an unconfirmed one stays in ``unresolved``.
    would_remove = confirmed if apply else first_pass_missing
    if apply and confirmed:
        # Durable intent before any delete: a crash or a failed ledger write
        # afterwards cannot lose a confirmed withdrawal, and the intent
        # carries the withdrawn route so reconciliation records it.
        route_of = {
            str((row.get("model_info") or {}).get("id")):
                catalog.route_identity(row)
            for row in rows if isinstance(row, dict)
        }
        intents = [{
            "group": entry["group"], "deployment": entry["deployment"],
            "reason": "tool_probe_404",
            **({"route": route_of[entry["deployment"]]}
               if route_of.get(entry["deployment"]) else {}),
        } for entry in confirmed]
        try:
            catalog.prepare_removals(home, intents)
        except OSError:
            remove_errors.append({"error": "removal_ledger_unconfirmed",
                                  "affected": [
                                      {"group": item["group"],
                                       "deployment": item["deployment"]}
                                      for item in intents
                                  ]})
            confirmed = []
            would_remove = []
    if apply and confirmed:
        for entry in confirmed:
            try:
                response = client.post("/model/delete", {"id": entry["deployment"]})
            except (OSError, ValueError, TypeError, urllib.error.URLError) as error:
                remove_errors.append({
                    "group": entry["group"],
                    "deployment": entry["deployment"],
                    "error": f"delete_error_{type(error).__name__}",
                })
                continue
            if not isinstance(response, dict):
                remove_errors.append({
                    "group": entry["group"],
                    "deployment": entry["deployment"],
                    "error": "delete_invalid_response",
                })
                continue
            status = response.get("error_status")
            if status not in (None, 404):
                remove_errors.append({
                    "group": entry["group"],
                    "deployment": entry["deployment"],
                    "error": f"delete_{status}",
                })
                continue
            removed.append(entry)
        if removed:
            attempted = list(removed)
            from .apply import VERIFY_DELAYS

            delays = (
                VERIFY_DELAYS
                if verify_delays is None and isinstance(getattr(client, "base", None), str)
                else (tuple(verify_delays) if verify_delays is not None else (0.0, 0.0))
            )
            after = None
            live = None
            readback_error = None
            for attempt in range(len(delays) + 1):
                try:
                    candidate = client.get("/model/info")
                except (OSError, ValueError, TypeError, urllib.error.URLError) as error:
                    readback_error = type(error).__name__
                    candidate = None
                if (
                    isinstance(candidate, dict)
                    and candidate.get("error_status") is None
                    and isinstance(candidate.get("data"), list)
                    and candidate.get("data")
                ):
                    after = candidate
                    live = catalog.registry_ids(candidate)
                    if live is not None and all(
                        entry["deployment"] not in live for entry in attempted
                    ):
                        break
                if attempt < len(delays) and delays[attempt] > 0:
                    sleep(delays[attempt])
            if after is not None and live is not None:
                removed = [
                    entry for entry in attempted
                    if entry["deployment"] not in live
                ]
                still_live = [
                    entry for entry in attempted
                    if entry["deployment"] in live
                ]
                if still_live:
                    remove_errors.append({
                        "error": "remove_readback_stale",
                        "deployments": [entry["deployment"] for entry in still_live],
                    })
                # Reconciliation records each absent ID in the ledger (with
                # its route) before clearing its intent; a present ID keeps
                # its intent for the next tick.
                removal_errors = catalog.reconcile_pending_removals(
                    client, home, readback=after,
                )
                for error in removal_errors:
                    error.setdefault("affected", [
                        {"group": entry["group"], "deployment": entry["deployment"]}
                        for entry in attempted
                    ])
                remove_errors.extend(removal_errors)
                if removal_errors:
                    failed_deployments = {
                        item["deployment"]
                        for error in removal_errors
                        for item in error.get("affected", [])
                    }
                    for answer in answers:
                        if answer["deployment"] in failed_deployments:
                            answer["reason"] = "removal_ledger_unconfirmed"
            else:
                # The deletes were accepted, so they stay reported as removed;
                # only the confirmation is missing, and the intent (with the
                # withdrawn route) stays pending for reconciliation.
                remove_errors.append({
                    "error": "remove_readback_failed",
                    "affected": [
                        {"group": entry["group"], "deployment": entry["deployment"]}
                        for entry in attempted
                    ],
                    "deployments": [entry["deployment"] for entry in attempted],
                    **({"detail": readback_error} if readback_error else {}),
                })

    gone = {entry["deployment"] for entry in removed}
    errors: list[dict] = []
    diagnostic_errors: list[dict] = []
    patches = _patches(answers, checked_at)
    if apply and patches:
        patches = [patch for patch in patches if _write(client, patch)]
        if patches:
            _readback(client, patches, errors, diagnostic_errors)
    written = sum(1 for patch in patches if patch.get("stored"))
    diagnostics_written = sum(
        1 for patch in patches
        if patch.get("diagnostics_stored") is True
    )
    diagnostics_expected = sum(
        1 for patch in patches
        if "diagnostics_stored" in patch
    )

    supported = sum(1 for answer in answers
                    if answer["status"] == contracts.SUPPORTED)
    unsupported = sum(1 for answer in answers
                      if answer["status"] == contracts.UNSUPPORTED)
    unresolved = [
        {
            "group": answer["group"],
            "deployment": answer["deployment"],
            "advertised": answer["advertised"],
            "reason": answer["reason"],
            **({"cause": answer["cause"]} if answer.get("cause") else {}),
        }
        for answer in answers
        if answer["status"] == contracts.UNKNOWN
        and answer["deployment"] not in gone
    ]
    not_probed = len(items) - already - len(todo)
    verified_after = already + (written if apply else 0)
    projected = already + supported + unsupported
    report = {
        "checked_at": checked_at,
        "rows": len(rows),
        "chat_deployments": len(items),
        "already_verified": already,
        "probed": len(answers),
        "probe_supported": supported,
        "probe_unsupported": unsupported,
        "probe_unknown": len(unresolved),
        "written": written,
        "diagnostics_expected": diagnostics_expected,
        "diagnostics_written": diagnostics_written,
        "diagnostic_errors": diagnostic_errors,
        "not_probed_this_run": not_probed,
        "unverified_with_claim": with_claim,
        "missing_tool_info": len(no_info),
        "worklist": len(missing),
        "stale_behavioural": stale,
        "would_remove": would_remove,
        "removed": removed,
        "remove_errors": remove_errors,
        "unresolved": unresolved,
        "excluded": excluded,
        "patches": patches,
        "errors": errors,
        "coverage": {
            "verified_deployments": verified_after,
            "unverified": len(items) - verified_after,
            "complete": verified_after == len(items) - len(removed),
            # Every deployment now has *some* tool information: a verified
            # record, or a card claim. The stricter ``complete`` still asks
            # every one of them to be measured.
            "info_complete": (
                (verified_after if apply else projected) + with_claim
                == len(items) - len(removed)
            ),
            "projected_verified": projected,
            "projected_complete": projected == len(items),
        },
    }
    if write_report:
        _atomic(Path(home) / "tool-calling-verification.json", report)
    return report
