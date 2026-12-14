"""Align block flags with what the probe says, instead of a separate cron.

A router can only route to a deployment it is not blocking, so a stale block and a
missing block cost the same: one removes capacity, the other sends traffic to a
model that cannot answer. This sweep probes each managed model group once and
writes the result back.

Ownership is explicit. Only deployments this sweep blocked carry
``auto_pool_quarantined``; an account-level block written by a credential sync is
left alone, because the sweep cannot prove an account is fine from one probe of
one model.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import re
from pathlib import Path
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

from . import jsonstore
from .extra_catalogs import (
    atomic,
    config_api_keys,
    litellm_container,
    retired_names,
)
from .pool import MIN_INPUT_TOKENS, batch_models, input_window

MARKER = "auto_pool_quarantined"
TRIAGE_MARKER = "auto_pool_triage_blocked"
BUDGET_MARKER = "auto_pool_budget_blocked"
LIVE_FAILURE_MARKER = "auto_pool_live_failure_blocked"
LIVE_FAILURE_AT = "auto_pool_live_failure_at"
LIVE_FAILURE_REASON = "auto_pool_live_failure_reason"
LIVE_FAILURE_MIN_ERRORS = 5
LIVE_FAILURE_MIN_RATE = 0.80
LIVE_FAILURE_WINDOW_MINUTES = 30
LIVE_FAILURE_RETRY_HOURS = 24
# A probe must never take capacity away from a model that is answering real
# requests at this moment: a 429 to a 1-token probe is not the same as a group
# that cannot serve. Five minutes covers a long stream plus spend-log lag while
# still releasing the guard soon after traffic stops.
IN_USE_WINDOW_MINUTES = 5


def health_many(health, model_ids, workers: int = 8) -> list:
    """Call ``health`` for many deployments at once, preserving order.

    These are independent read-only checks about one deployment each. Asking
    for them one at a time made the credit sweep the second-largest cost of a
    refresh tick, which is what pushed the tick past its cron slot.
    """
    ids = list(model_ids)
    if len(ids) < 2 or workers < 2:
        return [health(model_id) for model_id in ids]
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(workers, len(ids))
    ) as pool:
        return list(pool.map(health, ids))


def budget_sweep(client, rows: list[dict], health, apply: bool = False) -> list[dict]:
    """Align whole credentials with LiteLLM's budget verdict.

    A budget is enforced per key, so one budget-exceeded deployment proves every
    deployment sharing that credential is unusable -- including ones a sibling
    model group would otherwise hide, because a probe of the group may be served
    by a different key. ``health`` is called with a deployment id; the health
    route answers for blocked deployments too, so nothing has to be unblocked
    just to learn the credential's state.

    Only this sweep's own marker is lifted on recovery. A deployment blocked for
    another reason without the marker is adopted into the budget marker (the
    proof is direct), so its recovery can be automated as well.
    """
    groups: dict[str, list[dict]] = {}
    for row in rows:
        credential = (row.get("litellm_params") or {}).get("litellm_credential_name")
        if credential and (row.get("model_info") or {}).get("id"):
            groups.setdefault(credential, []).append(row)

    credentials = sorted(groups)
    canaries = {
        credential: min(
            groups[credential],
            key=lambda row: (
                str((row.get("model_info") or {}).get("mode") or "chat")
                not in ("chat", "completion"),
                bool((row.get("model_info") or {}).get("blocked")),
                (row.get("litellm_params") or {}).get("order", 1),
            ),
        )["model_info"]["id"]
        for credential in credentials
    }
    states = health_many(health, [canaries[c] for c in credentials])

    actions: list[dict] = []
    for credential, state in zip(credentials, states):
        group = groups[credential]
        if state == "budget_exceeded":
            for row in group:
                info = row.get("model_info") or {}
                deployment = info.get("id")
                was_blocked = bool(info.get("blocked"))
                # Already blocked by this sweep with its marker: nothing to prove
                # or write again, so a repeated run stays silent.
                if was_blocked and info.get(BUDGET_MARKER):
                    continue
                if apply:
                    if not was_blocked:
                        result = client.post("/model/block", {"model_id": deployment})
                        if result.get("error_status") is not None:
                            actions.append({
                                "model": row["model_name"], "deployment": deployment,
                                "action": "failed",
                                "detail": f"block_{result['error_status']}",
                            })
                            continue
                    if not info.get(BUDGET_MARKER):
                        client.patch(
                            f"/model/{deployment}/update",
                            {"model_info": {BUDGET_MARKER: True}},
                        )
                info["blocked"] = True
                info[BUDGET_MARKER] = True
                actions.append({
                    "model": row["model_name"], "deployment": deployment,
                    "action": "adopted" if was_blocked else "blocked",
                    "reason": "budget_exceeded",
                })
        elif state == "ok":
            for row in group:
                info = row.get("model_info") or {}
                if not info.get(BUDGET_MARKER):
                    continue
                deployment = info["id"]
                still_blocked = any(info.get(marker) for marker in (
                    MARKER, TRIAGE_MARKER, LIVE_FAILURE_MARKER, CLIPROXY_MANUAL_BLOCK,
                ))
                if apply:
                    if not still_blocked:
                        client.post("/model/unblock", {"model_id": deployment})
                    client.patch(
                        f"/model/{deployment}/update",
                        {"model_info": {BUDGET_MARKER: False}},
                    )
                info["blocked"] = still_blocked
                info[BUDGET_MARKER] = False
                actions.append({
                    "model": row["model_name"], "deployment": deployment,
                    "action": "cleared" if still_blocked else "unblocked",
                    "reason": "budget_recovered",
                })
    return actions


STRUCTURE_MARKER = "auto_pool_structure_blocked"

# An upstream that refuses the *model id itself* is not a flaky deployment: the
# same call will fail the same way forever, and no retry or cooldown will help.
STRUCTURE_ERRORS = (
    "unexpected model name format",
    "model not found",
    "no such model",
    "invalid model",
    "does not exist",
)


def structure_error(error: str) -> bool:
    """Whether an upstream answer says the model id itself is unusable."""
    text = (error or "").lower()
    return any(marker in text for marker in STRUCTURE_ERRORS)


def verify_deployments(client, rows: list[dict], names, health, apply: bool = False,
                       in_use=None, operator_bans=frozenset()) -> list[dict]:
    """Ask every deployment of each managed group for its own answer.

    A group probe is answered by whichever deployment the router picks, so one
    healthy sibling hides a deployment whose upstream model id is wrong -- the
    call that lands on it is a 400 for as long as it stays in the tier. The
    deployment-scoped health call is the only way to judge them separately.

    Only a structural rejection blocks: a cooldown or a rate limit is a state the
    deployment comes back from, and blocking it would turn a wait into lost
    capacity. A group's last usable deployment is never blocked, so the tier
    keeps naming a group that exists.
    """
    actions: list[dict] = []
    managed = set(names)
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        if row.get("model_name") in managed:
            grouped.setdefault(row["model_name"], []).append(row)

    for name in sorted(grouped):
        if in_use is not None and name in in_use:
            # It answered real traffic this window, so a probe cannot call it
            # broken.
            continue
        group = grouped[name]
        for row in group:
            info = row.get("model_info") or {}
            deployment = info.get("id")
            if not deployment:
                continue
            state, error = health(deployment)
            if state == "ok":
                if info.get(MARKER) or row.get("model_name") in operator_bans:
                    continue
                if not info.get(STRUCTURE_MARKER):
                    continue
                if apply:
                    client.post("/model/unblock", {"model_id": deployment})
                    client.patch(
                        f"/model/{deployment}/update",
                        {"model_info": {STRUCTURE_MARKER: False}},
                    )
                    info[STRUCTURE_MARKER] = False
                    info["blocked"] = bool(info.get(MARKER))
                actions.append({"model": name, "deployment": deployment,
                                "action": "cleared", "reason": "structure_recovered"})
                continue
            if state != "unhealthy" or not structure_error(error):
                continue
            if info.get(STRUCTURE_MARKER):
                continue
            others = [
                other for other in group
                if other is not row
                and not (other.get("model_info") or {}).get("blocked")
            ]
            if not others:
                actions.append({"model": name, "deployment": deployment,
                                "action": "kept", "reason": "last_deployment"})
                continue
            if apply:
                result = client.post("/model/block", {"model_id": deployment})
                if result.get("error_status") is not None:
                    actions.append({"model": name, "deployment": deployment,
                                    "action": "failed",
                                    "detail": f"block_{result['error_status']}"})
                    continue
                client.patch(
                    f"/model/{deployment}/update",
                    {"model_info": {STRUCTURE_MARKER: True}},
                )
                # A preview leaves the row alone: the flags are the gateway's
                # state, and only a written block may claim them.
                info["blocked"] = True
                info[STRUCTURE_MARKER] = True
            actions.append({
                "model": name, "deployment": deployment,
                "action": "blocked", "reason": "upstream_model_rejected",
                "detail": (error or "")[:160],
            })
    return actions


def _write_error(send, path, body) -> str | None:
    try:
        result = send(path, body)
    except Exception:
        return "unreachable"
    if not isinstance(result, dict):
        return "invalid_response"
    status = result.get("error_status")
    return str(status) if isinstance(status, int) else (
        None if status is None else "unreachable"
    )


def _quarantine_readback(client, name, deployment) -> dict | None:
    try:
        payload = client.get("/model/info")
    except Exception:
        return None
    if not isinstance(payload, dict) or payload.get("error_status") is not None:
        return None
    data = payload.get("data")
    if not isinstance(data, list):
        return None
    matches = [
        row["model_info"] for row in data
        if isinstance(row, dict) and row.get("model_name") == name
        and isinstance(row.get("model_info"), dict)
        and row["model_info"].get("id") == deployment
    ]
    if len(matches) == 1 and isinstance(matches[0].get("blocked"), bool):
        return matches[0]
    return None


def _other_block(info) -> bool:
    return any(info.get(marker) for marker in (
        BUDGET_MARKER, TRIAGE_MARKER, LIVE_FAILURE_MARKER,
        CLIPROXY_MANUAL_BLOCK, STRUCTURE_MARKER,
    ))


def _observe_quarantine(info, observed):
    info["blocked"] = bool(observed.get("blocked"))
    if MARKER in observed:
        info[MARKER] = observed[MARKER]
    else:
        info.pop(MARKER, None)


def _quarantine_receipt(name, deployment) -> dict:
    receipt = {
        "model": name, "deployment": deployment, "reason": "interrupted_quarantine",
        "blocked": False, MARKER: False,
    }
    return {**receipt, "sha256": hashlib.sha256(json.dumps(
        receipt, sort_keys=True,
    ).encode()).hexdigest()}


def _rollback_quarantine(client, name, info, observed, *, retry_marker) -> str:
    """Compensate an incomplete write, or leave the intent for a later tick."""
    deployment = info["id"]
    if observed is None:
        return "unresolved;readback_unavailable"
    _observe_quarantine(info, observed)
    if not info["blocked"]:
        return "not_blocked"
    if info.get(MARKER):
        return "ownership_persisted"
    if _other_block(observed):
        return "unresolved;other_block_owner"
    error = _write_error(client.post, "/model/unblock", {"model_id": deployment})
    observed = _quarantine_readback(client, name, deployment)
    if observed is not None:
        _observe_quarantine(info, observed)
        if not info["blocked"]:
            return "block_rolled_back"
        if info.get(MARKER):
            return "ownership_persisted"
        if retry_marker and not _other_block(observed):
            marker_error = _write_error(
                client.patch, f"/model/{deployment}/update", {"model_info": {MARKER: True}},
            )
            latest = _quarantine_readback(client, name, deployment)
            if latest is not None:
                _observe_quarantine(info, latest)
                if not info["blocked"]:
                    return "block_rolled_back"
                if info.get(MARKER):
                    return "ownership_persisted"
            return f"unresolved;rollback_{error or 'unconfirmed'};marker_{marker_error or 'unconfirmed'}"
    return f"unresolved;rollback_{error or 'unconfirmed'}"


_RESOLVED_QUARANTINE = {
    "not_blocked": "cleared",
    "block_rolled_back": "unblocked",
    "ownership_persisted": "retained",
}


def sweep(client, rows: list[dict], names, probe, apply: bool = False, *, health=None,
          in_use=frozenset(), recovery_path: Path | None = None) -> list[dict]:
    """Probe every named group and align its block flags with the answer.

    ``probe(name)`` returns ``(ok, reason)``. A failing group keeps its last live
    deployment: blocking every deployment would remove the group from routing
    instead of narrowing it, which is a worse outcome than one failing call.
    Triage blocks require an independent successful ``health(deployment_id)``.

    ``in_use`` names groups that served real traffic inside
    ``IN_USE_WINDOW_MINUTES``: a probe cannot prove such a group dead, so it is
    never narrowed. ``None`` means the traffic log could not be read, which is
    treated the same way rather than evicting capacity that might be live.
    The CLI records its intent before blocking so a later tick can undo an
    unowned block even when both the marker write and compensation failed.
    """
    actions: list[dict] = []
    pending: dict = {}
    if apply and recovery_path is not None:
        try:
            recovery_path.stat()
        except FileNotFoundError:
            pass
        except OSError:
            return [{"action": "failed", "detail": "recovery_receipt_unreadable"}]
        else:
            stored = jsonstore.read(recovery_path)
            if not isinstance(stored, dict) or any(
                not isinstance(receipt, dict)
                or not isinstance(receipt.get("model"), str)
                or receipt != _quarantine_receipt(receipt["model"], deployment)
                for deployment, receipt in stored.items()
            ):
                return [{"action": "failed", "detail": "recovery_receipt_invalid"}]
            pending = stored

    def save_pending(updated):
        if recovery_path is not None and not jsonstore.write_atomic(recovery_path, updated):
            return False
        pending.clear()
        pending.update(updated)
        return True

    def finish(deployment):
        return deployment not in pending or save_pending({
            key: receipt for key, receipt in pending.items() if key != deployment
        })

    for deployment, receipt in list(pending.items()):
        name = receipt["model"]
        observed = _quarantine_readback(client, name, deployment)
        info = next((
            row["model_info"] for row in rows if row.get("model_name") == name
            and (row.get("model_info") or {}).get("id") == deployment
        ), {"id": deployment})
        resolution = _rollback_quarantine(client, name, info, observed, retry_marker=False)
        action = "failed"
        if resolution in _RESOLVED_QUARANTINE:
            if finish(deployment):
                action = _RESOLVED_QUARANTINE[resolution]
            else:
                resolution = "recovery_receipt_clear_failed"
        actions.append({
            "model": name, "deployment": deployment,
            "action": action, "detail": resolution,
        })

    for name in sorted(set(names)):
        group = [row for row in rows if row["model_name"] == name]
        if not group:
            continue
        for row in group:
            info = row.get("model_info") or {}
            deployment = info.get("id")
            if not (info.get(TRIAGE_MARKER) and deployment and health):
                continue
            if health(deployment) != "ok":
                continue
            still_blocked = any(info.get(marker) for marker in (
                MARKER, BUDGET_MARKER, LIVE_FAILURE_MARKER, CLIPROXY_MANUAL_BLOCK,
            ))
            if apply:
                if not still_blocked:
                    result = client.post("/model/unblock", {"model_id": deployment})
                    if result.get("error_status") is not None:
                        continue
                client.patch(
                    f"/model/{deployment}/update",
                    {"model_info": {TRIAGE_MARKER: False}},
                )
            info[TRIAGE_MARKER] = False
            info["blocked"] = still_blocked
            actions.append({
                "model": name, "deployment": deployment,
                "action": "cleared" if still_blocked else "unblocked",
            })
        # Read the declared window, not the block flags: a group this sweep
        # blocked itself has to stay eligible, or nothing can ever lift the block.
        active_window = input_window(group, name)
        recovery_window = input_window(group, name, include_blocked=True)
        has_recoverable_block = any(
            (row.get("model_info") or {}).get(MARKER) for row in group
        )
        if active_window < MIN_INPUT_TOKENS and (
            not has_recoverable_block or recovery_window < MIN_INPUT_TOKENS
        ):
            actions.append(
                {"model": name, "action": "skipped", "reason": "context_below_floor"}
            )
            continue

        ok, detail = probe(name)
        if detail == "not_chat":
            # A registration in the wrong mode is not a failing deployment, so
            # narrowing it would take a live model out of routing for a bug in
            # the catalogue.
            actions.append({"model": name, "action": "skipped", "reason": "not_chat"})
            continue
        if not ok and (in_use is None or name in in_use):
            # The probe failed while the group is serving real requests. That is
            # the probe being unlucky, not the group being dead, so keep it.
            actions.append({
                "model": name, "action": "skipped",
                "reason": "in_use_unknown" if in_use is None else "in_use",
            })
            continue
        live = [
            row for row in group
            if not (row.get("model_info") or {}).get("blocked")
        ]
        if ok:
            for row in group:
                info = row.get("model_info") or {}
                if not info.get(MARKER):
                    continue
                still_blocked = _other_block(info)
                if apply:
                    deployment = info["id"]
                    record = {"model": name, "deployment": deployment, "action": "failed"}
                    if info.get("blocked") and not still_blocked:
                        error = _write_error(client.post, "/model/unblock", {"model_id": deployment})
                        if error or recovery_path is not None:
                            observed = _quarantine_readback(client, name, deployment)
                            if observed is None or observed.get("blocked"):
                                actions.append({**record, "detail": f"unblock_{error or 'unconfirmed'}"})
                                continue
                        info["blocked"] = False
                    error = _write_error(
                        client.patch, f"/model/{deployment}/update", {"model_info": {MARKER: False}},
                    )
                    if error or recovery_path is not None:
                        observed = _quarantine_readback(client, name, deployment)
                        if observed is not None:
                            _observe_quarantine(info, observed)
                        if observed is None or info.get(MARKER) or info["blocked"] != still_blocked:
                            actions.append({**record, "detail": f"metadata_{error or 'unconfirmed'}"})
                            continue
                info[MARKER] = False
                info["blocked"] = still_blocked
                actions.append({
                    "model": name, "deployment": info["id"],
                    "action": "cleared" if still_blocked else "unblocked",
                })
            continue

        if active_window < MIN_INPUT_TOKENS:
            actions.append(
                {"model": name, "action": "skipped", "reason": "context_below_floor"}
            )
            continue

        if any(receipt["model"] == name for receipt in pending.values()):
            continue

        if len(live) < 2:
            actions.append(
                {
                    "model": name,
                    "action": "kept",
                    "reason": f"{detail};last_deployment" if live else detail,
                }
            )
            continue

        # Narrow, never empty: the first live deployment is kept so a transient
        # failure cannot take a whole group out of routing.
        for row in live[1:]:
            info = row.get("model_info") or {}
            if apply:
                deployment = info["id"]
                record = {"model": name, "deployment": deployment, "action": "failed"}
                if deployment in pending or _other_block(info):
                    continue
                if recovery_path is not None and not save_pending({
                    **pending, deployment: _quarantine_receipt(name, deployment),
                }):
                    actions.append({**record, "detail": "recovery_receipt_write_failed"})
                    continue
                block_error = _write_error(client.post, "/model/block", {"model_id": deployment})
                metadata_error = None
                if not block_error:
                    metadata_error = _write_error(
                        client.patch, f"/model/{deployment}/update", {"model_info": {MARKER: True}},
                    )
                if block_error or metadata_error or recovery_path is not None:
                    observed = _quarantine_readback(client, name, deployment)
                    confirmed = observed is not None and observed.get("blocked") and observed.get(MARKER)
                    if block_error or metadata_error or not confirmed:
                        problem = (f"block_{block_error}" if block_error else
                                   f"metadata_{metadata_error or 'unconfirmed'}")
                        resolution = _rollback_quarantine(client, name, info, observed, retry_marker=True)
                        if resolution in _RESOLVED_QUARANTINE and not finish(deployment):
                            resolution += ";recovery_receipt_clear_failed"
                        actions.append({**record, "detail": f"{problem};{resolution}"})
                        continue
                    if not finish(deployment):
                        _observe_quarantine(info, observed)
                        actions.append({**record, "detail": "recovery_receipt_clear_failed"})
                        continue
            info[MARKER] = True
            info["blocked"] = True
            actions.append(
                {
                    "model": name,
                    "deployment": info["id"],
                    "action": "blocked",
                    "reason": detail,
                }
            )
    return actions

SPEND_FAILURE_QUERY = """
import json, os, sys
from urllib.parse import urlsplit, urlunsplit
import psycopg

window_minutes = int(sys.argv[1])
u = urlsplit(os.environ["DATABASE_URL"])
sql = (
    'SELECT model_id, model, call_type, '
    "COUNT(*) FILTER (WHERE status = 'success') AS ok, "
    "COUNT(*) FILTER ("
    "  WHERE status = 'failure' "
    "    AND COALESCE(metadata->'error_information'->>'error_code', '') <> '429' "
    "    AND COALESCE(metadata->'error_information'->>'error_message', '') NOT ILIKE '%%prompt is too long%%' "
    "    AND COALESCE(metadata->'error_information'->>'error_message', '') NOT ILIKE '%%context_length_exceeded%%' "
    "    AND COALESCE(metadata->'error_information'->>'error_message', '') NOT ILIKE '%%maximum context length%%'"
    ") AS bad "
    'FROM "LiteLLM_SpendLogs" '
    # ``startTime`` is a naive UTC column and the gateway's session runs in
    # local time, so comparing it with ``CURRENT_TIMESTAMP`` shifts the whole
    # window by the UTC offset -- a 30 minute window then matches nothing and
    # a 5xx that repeats every call is never quarantined.
    'WHERE "startTime" AT TIME ZONE $$UTC$$ >= CURRENT_TIMESTAMP - make_interval(mins => %s) '
    "  AND model_id IS NOT NULL AND model_id <> '' "
    "  AND call_type IN ('anthropic_messages', 'acompletion', 'aresponses') "
    "  AND NOT ("
    "    status = 'success' "
    "    AND COALESCE(prompt_tokens, 0) <= 20 "
    "    AND COALESCE(completion_tokens, 0) <= 5"
    "  ) "
    'GROUP BY model_id, model, call_type'
)
with psycopg.connect(
    urlunsplit((u.scheme, u.netloc, u.path, "", "")),
    connect_timeout=5,
    options="-c statement_timeout=5000 -c default_transaction_read_only=on",
) as conn:
    rows = conn.execute(sql, (window_minutes,)).fetchall()
print(json.dumps([
    {
        "model_id": str(model_id),
        "model": str(model or ""),
        "call_type": str(call_type or ""),
        "ok": int(ok or 0),
        "bad": int(bad or 0),
    }
    for model_id, model, call_type, ok, bad in rows
]))
"""

def spend_failure_stats(
    window_minutes: int = LIVE_FAILURE_WINDOW_MINUTES,
    runner=subprocess.run,
) -> list[dict]:
    """Read recent per-(deployment, call_type) real-traffic outcomes from SpendLogs.

    Fails closed (empty list) when Docker or PostgreSQL is unreachable so a
    monitoring outage never blocks router maintenance.
    """
    try:
        completed = runner(
            ["docker", "exec", "-i", litellm_container(), "python", "-", str(int(window_minutes))],
            input=SPEND_FAILURE_QUERY,
            text=True,
            capture_output=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if completed.returncode != 0:
        return []
    try:
        parsed = json.loads(completed.stdout)
    except ValueError:
        return []
    return parsed if isinstance(parsed, list) else []


def recent_traffic(
    client,
    window_minutes: int = IN_USE_WINDOW_MINUTES,
    page_size: int = 1000,
    max_pages: int = 5,
    now: datetime | None = None,
) -> list[dict] | None:
    """Model groups that served real requests inside the window.

    Uses LiteLLM's own spend-log route, newest first, so the guard reads the same
    evidence the gateway reports rather than requiring database access. The
    route treats ``end_date`` as exclusive, so it is one day ahead of today --
    asking for today's date alone silently returns only yesterday's traffic.

    Returns ``None`` when the log cannot be read, so the caller can fail safe
    (skip eviction) instead of treating an unreadable log as no traffic.
    """
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    cutoff = current - timedelta(minutes=window_minutes)
    entries = _recent_entries(client, cutoff, page_size, max_pages, current)
    if entries is None:
        return None
    groups: dict[str, dict] = {}
    for entry in entries:
        group = entry.get("model_group")
        if not group:
            continue
        fact = groups.setdefault(
            group, {"model_group": group, "requests": 0, "last": ""}
        )
        fact["requests"] += 1
        fact["last"] = max(fact["last"], str(entry.get("startTime") or ""))
    return [groups[name] for name in sorted(groups)]


def recent_routes(
    client,
    window_minutes: int = 30,
    page_size: int = 1000,
    max_pages: int = 2,
    now: datetime | None = None,
) -> list[dict] | None:
    """Recent requests that carry both a router group and a deployment id.

    Real traffic is the strongest proof that a router dispatches: these rows are
    what the gateway already logged, so a rate-limited probe cannot hide it.
    """
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    cutoff = current - timedelta(minutes=window_minutes)
    entries = _recent_entries(client, cutoff, page_size, max_pages, current)
    if entries is None:
        return None
    return [
        {
            "model_group": entry.get("model_group"),
            "model_id": entry.get("model_id"),
            "model": entry.get("model"),
            "status": entry.get("status"),
            "startTime": entry.get("startTime"),
        }
        for entry in entries
        if entry.get("model_group")
    ]


def _recent_entries(
    client, cutoff: datetime, page_size: int, max_pages: int, current: datetime
) -> list[dict] | None:
    """Spend-log rows newer than ``cutoff``, newest-first pages until exhausted."""
    found: list[dict] = []
    for page in range(1, max(1, max_pages) + 1):
        params = urllib.parse.urlencode({
            "start_date": (current - timedelta(days=1)).date().isoformat(),
            "end_date": (current + timedelta(days=1)).date().isoformat(),
            "page": page,
            "page_size": page_size,
            "exclude_internal_health_checks": "true",
        })
        payload = client.get("/spend/logs/v2?" + params)
        if not isinstance(payload, dict) or payload.get("error_status") is not None:
            return None
        rows = payload.get("data") or []
        stamps = []
        for entry in rows:
            stamp = _parse_iso(entry.get("startTime"))
            if stamp is None:
                continue
            stamps.append(stamp)
            if stamp >= cutoff:
                found.append(entry)
        # Newest first: once the page reaches past the window, older pages cannot
        # add anything inside it.
        if len(rows) < page_size or (stamps and min(stamps) < cutoff):
            break
    return found


def in_use_models(traffic: list[dict] | None) -> set[str] | None:
    """Names inside a ``recent_traffic`` report, or ``None`` when unknown."""
    if traffic is None:
        return None
    return {
        str(item.get("model_group"))
        for item in traffic
        if isinstance(item, dict) and item.get("model_group")
    }


def _parse_iso(value: str | None) -> datetime | None:
    """Auto-generated docstring."""
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _eligible_live_models(rows: list[dict]) -> set[str]:
    """Auto-generated docstring."""
    eligible = [
        row
        for row in rows
        if not (row.get("model_info") or {}).get("blocked")
        and str((row.get("model_info") or {}).get("mode") or "chat") in ("chat", "completion")
        and not str(row.get("model_name") or "").startswith(("__", "auto"))
    ]
    names = {row["model_name"] for row in eligible} - set(batch_models(rows))
    return {name for name in names if input_window(eligible, name) >= MIN_INPUT_TOKENS}


def live_failure_sweep(
    client,
    rows: list[dict],
    managed_names,
    stats: list[dict],
    *,
    apply: bool = False,
    now: datetime | None = None,
    min_errors: int = LIVE_FAILURE_MIN_ERRORS,
    min_rate: float = LIVE_FAILURE_MIN_RATE,
    retry_hours: int = LIVE_FAILURE_RETRY_HOURS,
) -> list[dict]:
    """Quarantine managed deployments failing persistently in real traffic.

    A 1-token non-streaming chat probe can return 200 while real streaming calls
    (such as /v1/messages) fail mid-stream after HTTP 200. Because LiteLLM only
    cools down pre-stream errors, these deployments otherwise stay in ``auto``
    indefinitely.

    Uses ``LIVE_FAILURE_MARKER`` (distinct from ``MARKER``) so ``sweep()``'s
    synthetic probe cannot prematurely unblock it and oscillate every run.
    Recovery waits ``retry_hours`` before lifting our own block; manual operator
    blocks without ``LIVE_FAILURE_MARKER`` are never touched.
    """
    current_time = now or datetime.now(timezone.utc)
    if current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=timezone.utc)
    now_iso = current_time.strftime("%Y-%m-%dT%H:%M:%SZ")
    actions: list[dict] = []

    # Step 1: lift only our own live-failure blocks after the retry cooldown.
    for row in rows:
        info = row.get("model_info") or {}
        if (
            not info.get("blocked") or not info.get(LIVE_FAILURE_MARKER)
            or any(info.get(marker) for marker in (
                BUDGET_MARKER, MARKER, TRIAGE_MARKER, CLIPROXY_MANUAL_BLOCK,
            ))
        ):
            continue
        blocked_at = _parse_iso(info.get(LIVE_FAILURE_AT))
        if blocked_at is None:
            continue
        if current_time - blocked_at < timedelta(hours=retry_hours):
            continue
        deployment = info.get("id")
        if not deployment:
            continue
        if apply:
            unblock = client.post("/model/unblock", {"model_id": deployment})
            if unblock.get("error_status") is not None:
                actions.append({
                    "model": row["model_name"],
                    "deployment": deployment,
                    "action": "failed",
                    "detail": f"unblock_{unblock['error_status']}",
                })
                continue
            client.patch(
                f"/model/{deployment}/update",
                {
                    "model_info": {
                        LIVE_FAILURE_MARKER: False,
                        LIVE_FAILURE_AT: None,
                        LIVE_FAILURE_REASON: None,
                    }
                },
            )
        info["blocked"] = False
        info[LIVE_FAILURE_MARKER] = False
        info[LIVE_FAILURE_AT] = None
        info[LIVE_FAILURE_REASON] = None
        actions.append({
            "model": row["model_name"],
            "deployment": deployment,
            "action": "unblocked",
            "reason": "live_failure_cooldown_elapsed",
        })

    # Step 2: quarantine managed unblocked deployments failing on live surfaces.
    managed = set(managed_names)
    by_deployment: dict[tuple[str, str], list[dict]] = {}
    for entry in stats or []:
        mid = str(entry.get("model_id") or "")
        model = str(entry.get("model") or "")
        if mid and model:
            by_deployment.setdefault((mid, model), []).append(entry)

    for row in rows:
        name = row.get("model_name")
        if name not in managed:
            continue
        info = row.get("model_info") or {}
        if info.get("blocked"):
            continue
        deployment = info.get("id")
        current_model = str((row.get("litellm_params") or {}).get("model") or "")
        if not deployment or not current_model:
            continue
        surfaces = by_deployment.get((deployment, current_model), [])
        breach = None
        for entry in surfaces:
            ok = int(entry.get("ok") or 0)
            bad = int(entry.get("bad") or 0)
            total = ok + bad
            if bad >= min_errors and total > 0 and (bad / total) >= min_rate:
                breach = f"{entry.get('call_type', 'unknown')}:{bad}/{total}"
                break
        if breach is None:
            continue

        # Never empty the entire eligible chat pool.
        remaining = _eligible_live_models([other for other in rows if other is not row])
        if not remaining:
            actions.append({
                "model": name,
                "deployment": deployment,
                "action": "kept",
                "reason": f"{breach};last_eligible_model",
            })
            continue

        if apply:
            result = client.post("/model/block", {"model_id": deployment})
            if result.get("error_status") is not None:
                actions.append({
                    "model": name,
                    "deployment": deployment,
                    "action": "failed",
                    "detail": f"block_{result['error_status']}",
                })
                continue
            metadata = client.patch(
                f"/model/{deployment}/update",
                {
                    "model_info": {
                        LIVE_FAILURE_MARKER: True,
                        LIVE_FAILURE_AT: now_iso,
                        LIVE_FAILURE_REASON: breach,
                    }
                },
            )
            if metadata.get("error_status") is not None:
                rollback = client.post("/model/unblock", {"model_id": deployment})
                rollback_error = rollback.get("error_status")
                info["blocked"] = rollback_error is not None
                actions.append({
                    "model": name,
                    "deployment": deployment,
                    "action": "failed",
                    "detail": f"metadata_{metadata['error_status']};" + (
                        "block_rolled_back" if rollback_error is None
                        else f"rollback_{rollback_error}"
                    ),
                })
                continue
        info["blocked"] = True
        info[LIVE_FAILURE_MARKER] = True
        info[LIVE_FAILURE_AT] = now_iso
        info[LIVE_FAILURE_REASON] = breach
        actions.append({
            "model": name,
            "deployment": deployment,
            "action": "blocked",
            "reason": breach,
        })

    return actions


CLIPROXY_CREDENTIAL = "cliproxyapi-shared"
CLIPROXY_MANUAL_BLOCK = "auto_pool_manual_block"
CLIPROXY_UNAVAILABLE_RETRY_SECONDS = 6 * 3600
CLIPROXY_COOLDOWN_RESET_MIN_INTERVAL = 600
CLIPROXY_SERVICE = "agent-gateway-core.service"
CLIPROXY_RECOVERY_MODES = frozenset({"chat", "completion", "responses"})


def _parse_health(raw) -> tuple[str, str]:
    """Auto-generated docstring."""
    if isinstance(raw, tuple) and len(raw) == 2:
        return str(raw[0]), str(raw[1] or "").lower()
    return str(raw), ""


def _is_cliproxy_cooldown(verdict: str, detail: str) -> bool:
    """Auto-generated docstring."""
    if verdict == "model_cooldown":
        return True
    if verdict == "rate_limited" and any(
        marker in detail for marker in ("cooling down", "model_cooldown")
    ):
        return True
    return False


def _wait_cliproxy_ready(base: str, timeout: float = 10.0) -> bool:
    """Auto-generated docstring."""
    deadline = time.monotonic() + timeout
    url = base.rstrip("/") + "/v1/models"
    while time.monotonic() < deadline:
        try:
            urllib.request.urlopen(urllib.request.Request(url), timeout=2.0)
            return True
        except urllib.error.HTTPError:
            # 401/403 proves the HTTP server is up and serving requests.
            return True
        except (OSError, urllib.error.URLError):
            time.sleep(0.3)
    return False


def reset_cliproxy_cooldowns(
    cliproxy_base: str = "http://127.0.0.1:8317",
    *,
    management_key: str = "",
    service: str = CLIPROXY_SERVICE,
    runner=subprocess.run,
    ready_check=None,
) -> str | None:
    """Clear stale in-memory CLIProxyAPI cooldowns so probes hit upstream live.

    Prefers the zero-downtime management API when ``management_key`` is set;
    otherwise restarts the local systemd user service (which clears RAM-only
    force-cooldowns when ``save-cooldown-status`` is false) and waits until the
    listener accepts connections again.
    """
    base = cliproxy_base.rstrip("/")
    if management_key:
        for path in (
            "/v0/management/routing/cooldown/reset",
            "/v8/management/routing/cooldown/reset",
        ):
            req = urllib.request.Request(
                base + path,
                data=b"{}",
                headers={
                    "Authorization": "Bearer " + management_key,
                    "X-Management-Key": management_key,
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=10) as resp:
                    if 200 <= getattr(resp, "status", 200) < 300:
                        return "management_api"
            except (OSError, urllib.error.URLError):
                continue

    if service:
        try:
            proc = runner(
                ["systemctl", "--user", "restart", service],
                capture_output=True,
                text=True,
                timeout=20,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if getattr(proc, "returncode", 1) == 0:
            check = ready_check or (lambda: _wait_cliproxy_ready(base))
            check()
            return "service_restart"
    return None


def oauth_fingerprint(home: Path) -> str:
    """Hash OAuth credential file metadata without ever reading token contents.

    Adding, replacing, or refreshing a CLIProxyAPI credential file under
    ``<home>/oauth`` changes this fingerprint, immediately invalidating any
    failure backoff so recovered accounts are re-probed on the very next sync.
    """
    oauth_dir = Path(home) / "oauth"
    if not oauth_dir.is_dir():
        return ""
    entries = []
    for path in sorted(oauth_dir.iterdir(), key=lambda p: p.name):
        if not path.is_file() or not path.name.endswith(".json"):
            continue
        try:
            st = path.stat()
        except OSError:
            continue
        entries.append((path.name, st.st_mtime_ns, st.st_size))
    return hashlib.sha256(json.dumps(entries).encode()).hexdigest()


def cliproxy_catalog_ids(
    home: Path,
    base: str = "http://127.0.0.1:8317",
    api_key: str | None = None,
    timeout: float = 10.0,
) -> set[str] | None:
    """Return upstream model IDs currently advertised by CLIProxyAPI.

    Returns ``None`` if CLIProxyAPI is not configured or unreachable, so the
    recovery sweep fails closed without probing a dead proxy.
    """
    key = (api_key or "").strip()
    if not key:
        cfg = Path(home) / "core-config.yaml"
        if cfg.exists():
            try:
                keys = config_api_keys(cfg.read_text())
                key = keys[0] if keys else ""
            except OSError:
                key = ""
    if not key:
        return None
    req = urllib.request.Request(
        base.rstrip("/") + "/v1/models",
        headers={"Authorization": "Bearer " + key, "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.load(resp)
    except (OSError, urllib.error.URLError, ValueError):
        return None
    items = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        return None
    return {
        str(item["id"]).strip()
        for item in items
        if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"].strip()
    }


def cliproxy_recovery_sweep(
    client,
    rows: list[dict],
    health,
    *,
    home: Path | None = None,
    cliproxy_base: str = "http://127.0.0.1:8317",
    cliproxy_key: str | None = None,
    management_key: str = "",
    catalog_ids: set[str] | None = None,
    retired: set[str] | None = None,
    apply: bool = False,
    workers: int = 4,
    now: float | None = None,
    reset_cooldowns=None,
    reset_min_interval: float = CLIPROXY_COOLDOWN_RESET_MIN_INTERVAL,
) -> list[dict]:
    """Re-probe blocked CLIProxyAPI deployments and unblock recovered ones.

    CLIProxyAPI multiplexes multiple upstream OAuth accounts behind the single
    ``cliproxyapi-shared`` credential. When an account hits a usage outage, its
    deployments are blocked (either by quarantine, triage, or an earlier health
    pass). Once new credentials are added or quotas reset, this sweep verifies
    recovery via LiteLLM's ``/health?model_id=...`` (which probes blocked
    deployments directly) and lifts the block automatically.

    Safety boundaries:
    - Never touches deployments outside ``cliproxyapi-shared``.
    - Never lifts ``auto_pool_live_failure_blocked`` (owned by 24h live-failure
      quarantine), ``auto_pool_manual_block``, retired models, internal ``__*``
      aliases, or ``*-blocked`` aliases.
    - Deduplicates probes by ``(litellm_params.model, api_base)``.
    - Rate-limit/cooldown failures are retried every sync so quota resets are
      picked up promptly; permanent non-rate-limit errors (e.g. account
      ``not_found``) back off for 6 hours, and any change in ``<home>/oauth``
      immediately clears all backoff.
    """
    retired_set = retired if retired is not None else (
        retired_names(home) if home is not None else set()
    )

    candidates: list[dict] = []
    for row in rows:
        params = row.get("litellm_params") or {}
        info = row.get("model_info") or {}
        if params.get("litellm_credential_name") != CLIPROXY_CREDENTIAL:
            continue
        if not info.get("blocked") or not info.get("id"):
            continue
        name = str(row.get("model_name") or "")
        if not name or name.startswith("__") or name.endswith("-blocked"):
            continue
        if name in retired_set:
            continue
        if info.get(LIVE_FAILURE_MARKER) or info.get(CLIPROXY_MANUAL_BLOCK):
            continue
        mode = str(info.get("mode") or "chat").lower()
        if mode not in CLIPROXY_RECOVERY_MODES:
            continue
        if not str(params.get("model") or "").strip():
            continue
        candidates.append(row)

    if not candidates:
        return []

    if catalog_ids is None:
        if home is None:
            return []
        catalog_ids = cliproxy_catalog_ids(
            home, base=cliproxy_base, api_key=cliproxy_key
        )
        if not catalog_ids:
            return []

    now_ts = time.time() if now is None else float(now)
    state_path = Path(home) / "cliproxy-recovery-state.json" if home is not None else None
    state = {}
    if state_path and state_path.exists():
        try:
            state = json.loads(state_path.read_text())
        except (OSError, ValueError):
            state = {}
    current_oauth_fp = oauth_fingerprint(home) if home is not None else ""
    oauth_changed = bool(current_oauth_fp) and current_oauth_fp != state.get("oauth_fingerprint")
    backoff: dict[str, dict] = {} if oauth_changed else dict(state.get("backoff") or {})
    # Prune expired backoff entries.
    backoff = {
        k: v for k, v in backoff.items()
        if isinstance(v, dict)
        and v.get("verdict") == "permanent"
        and now_ts - float(v.get("ts") or 0) < CLIPROXY_UNAVAILABLE_RETRY_SECONDS
    }

    groups: dict[tuple[str, str], list[dict]] = {}
    for row in candidates:
        params = row.get("litellm_params") or {}
        model_str = str(params.get("model") or "").strip()
        upstream = model_str.split("/", 1)[-1] if "/" in model_str else model_str
        if upstream not in catalog_ids:
            continue
        api_base = str(params.get("api_base") or "").strip()
        key = (model_str, api_base)
        state_key = f"{model_str}@{api_base}"
        if state_key in backoff:
            continue
        groups.setdefault(key, []).append(row)

    if not groups:
        if state_path and apply:
            atomic(state_path, {
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "oauth_fingerprint": current_oauth_fp,
                "backoff": backoff,
            })
        return []

    def _probe_keys(keys_to_probe: list[tuple[str, str]]) -> dict[tuple[str, str], tuple[str, str]]:
        """Auto-generated docstring."""
        rep_ids = [groups[k][0]["model_info"]["id"] for k in keys_to_probe]
        if workers > 1 and len(rep_ids) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(rep_ids))) as pool:
                raw_results = list(pool.map(health, rep_ids))
        else:
            raw_results = [health(mid) for mid in rep_ids]
        return {k: _parse_health(r) for k, r in zip(keys_to_probe, raw_results)}

    ordered_keys = sorted(groups)
    probed = _probe_keys(ordered_keys)

    # CLIProxyAPI caches multi-day force-cooldowns in RAM, so probes return 429
    # model_cooldown in 1ms without ever calling the upstream API. When any
    # blocked deployment hits model_cooldown, clear CLIProxyAPI's stale cooldown
    # once per sync window and immediately re-probe those models live.
    cooldown_keys = [
        k for k in ordered_keys if _is_cliproxy_cooldown(*probed[k])
    ]
    last_reset_ts = float(state.get("last_cooldown_reset_ts") or 0.0)
    reset_method = None
    if (
        cooldown_keys
        and apply
        and (oauth_changed or (now_ts - last_reset_ts) >= reset_min_interval)
    ):
        resetter = reset_cooldowns or (
            lambda: reset_cliproxy_cooldowns(
                cliproxy_base, management_key=management_key
            )
        )
        reset_method = resetter()
        if reset_method:
            last_reset_ts = now_ts
            probed.update(_probe_keys(cooldown_keys))

    actions: list[dict] = []
    for key in ordered_keys:
        verdict, detail = probed[key]
        model_str, api_base = key
        state_key = f"{model_str}@{api_base}"
        if verdict == "ok":
            backoff.pop(state_key, None)
            for row in groups[key]:
                info = row.get("model_info") or {}
                deployment = info["id"]
                if (
                    info.get(TRIAGE_MARKER)
                    and row is not groups[key][0]
                    and _parse_health(health(deployment))[0] != "ok"
                ):
                    continue
                if apply:
                    res = client.post("/model/unblock", {"model_id": deployment})
                    if res.get("error_status") is not None:
                        actions.append({
                            "model": row["model_name"],
                            "deployment": deployment,
                            "upstream": model_str,
                            "action": "failed",
                            "detail": f"unblock_{res['error_status']}",
                        })
                        continue
                    clear_fields = {}
                    for marker in (MARKER, TRIAGE_MARKER, BUDGET_MARKER):
                        if info.get(marker):
                            clear_fields[marker] = False
                    if clear_fields:
                        client.patch(
                            f"/model/{deployment}/update",
                            {"model_info": clear_fields},
                        )
                info["blocked"] = False
                for marker in (MARKER, TRIAGE_MARKER, BUDGET_MARKER):
                    if info.get(marker):
                        info[marker] = False
                reason = (
                    f"cliproxy_recovered_after_{reset_method}"
                    if reset_method and key in cooldown_keys
                    else "cliproxy_recovered"
                )
                actions.append({
                    "model": row["model_name"],
                    "deployment": deployment,
                    "upstream": model_str,
                    "action": "unblocked" if apply else "would_unblock",
                    "reason": reason,
                })
        elif verdict == "unhealthy" and re.search(
            r"\b(?:not_found|model_not_found|account_not_found)\b", detail
        ):
            # Only explicit unavailable model/account errors warrant a long delay.
            backoff[state_key] = {"ts": now_ts, "verdict": "permanent"}

    if state_path and apply:
        atomic(state_path, {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "oauth_fingerprint": current_oauth_fp,
            "last_cooldown_reset_ts": last_reset_ts,
            "backoff": backoff,
        })
    return actions
