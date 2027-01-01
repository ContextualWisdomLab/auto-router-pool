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
import math
import os
from pathlib import Path
from types import MappingProxyType
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Set as AbstractSet
from datetime import datetime, timedelta, timezone

from . import jsonstore
from .apply import VERIFY_DELAYS
from .extra_catalogs import litellm_container, retired_names
from .limits import is_router
from .pool import (
    MIN_INPUT_TOKENS,
    batch_models,
    card_declares_free,
    decision_models,
    input_window,
)

# Replica convergence budget shared with the apply readbacks (sums to ~31.5s).
VERIFY_DELAYS: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0)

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
# LiteLLM merges a model_info PATCH with ``exclude_none=True``, so writing None
# never removes a field. A cleared live-failure block is written with values the
# gateway keeps; every reader gates on the marker and ``_parse_iso("")`` is None.
LIVE_FAILURE_CLEARED = {
    LIVE_FAILURE_MARKER: False,
    LIVE_FAILURE_AT: "",
    LIVE_FAILURE_REASON: "",
}
CLASSIFIER_RATE_LIMIT_MIN_ERRORS = 5
CLASSIFIER_RATE_LIMIT_MIN_RATE = 0.50
# A probe must never take capacity away from a model that is answering real
# requests at this moment: a 429 to a 1-token probe is not the same as a group
# that cannot serve. Five minutes covers a long stream plus spend-log lag while
# still releasing the guard soon after traffic stops.
IN_USE_WINDOW_MINUTES = 5


# Same convergence window as apply.VERIFY_DELAYS (one replica reload cycle).
READBACK_DELAYS = (0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0)

def health_many(health, model_ids, workers: int = 16) -> list:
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


def _billing_class(row: dict) -> str:
    """Classify a deployment's billing bucket from declared token prices.

    Never inspect a name suffix such as ``:free`` (ADR 0003). Only explicitly
    zero input and output prices form the ``free`` bucket so a mixed credential
    like OpenRouter cannot let a zero-cost canary hide paid 402 exhaustion, nor
    let paid exhaustion block zero-cost routes.
    """
    info = row.get("model_info") or {}
    if info.get("is_free") is True:
        # An explicit free declaration is a zero price, not a missing one.
        # Treating it as paid put free deployments in the credential's paid
        # bucket, so one canary verdict paused every deployment sharing the
        # credential regardless of its own health.
        return "free"
    pin = info.get("input_cost_per_token")
    pout = info.get("output_cost_per_token")
    if (
        isinstance(pin, (int, float)) and not isinstance(pin, bool)
        and isinstance(pout, (int, float)) and not isinstance(pout, bool)
        and pin == 0 and pout == 0
    ):
        return "free"
    return "paid"


BUDGET_CANARY_LIMIT = 3
DEFINITIVE_BUDGET_STATES = frozenset(
    {"ok", "budget_exceeded", "credits_exhausted", "rate_limited"}
)


def _budget_canaries(
    group: list[dict],
    limit: int = BUDGET_CANARY_LIMIT,
    *,
    fill_same_group: bool = False,
) -> list[str]:
    """Choose ordered fallback canaries for a credential billing bucket.

    A mis-registered audio or OCR model labeled ``mode=chat`` (e.g.,
    ``deepgram-nova-2`` or ``mistral-ocr-3``) answers 400 ``unhealthy`` and
    previously masked credential-wide credit exhaustion for hundreds of live
    chat models. Prefer real chat models declaring the pool context floor, and
    keep up to ``limit`` distinct groups so an inconclusive ``unhealthy``
    answer falls through to another model in the same bucket.

    When ``fill_same_group`` is true and fewer than ``limit`` distinct groups
    exist, remaining slots are filled with additional distinct deployment ids
    (preferring distinct upstream models first) so recovery cross-checks can
    still catch mixed sibling deployments under one ``model_name``.
    """
    ordered = sorted(
        group,
        key=lambda row: (
            str((row.get("model_info") or {}).get("mode") or "chat")
            not in ("chat", "completion"),
            input_window(
                [row], str(row.get("model_name") or ""), include_blocked=True
            ) < MIN_INPUT_TOKENS,
            bool((row.get("model_info") or {}).get("blocked")),
            (row.get("litellm_params") or {}).get("order", 1),
            str(row.get("model_name") or ""),
            str((row.get("model_info") or {}).get("id") or ""),
        ),
    )
    selected: list[str] = []
    seen_ids: set[str] = set()
    seen_groups: set[str] = set()
    seen_upstreams: set[str] = set()
    for row in ordered:
        name = str(row.get("model_name") or "")
        identifier = (row.get("model_info") or {}).get("id")
        if not identifier or identifier in seen_ids or name in seen_groups:
            continue
        seen_groups.add(name)
        seen_ids.add(identifier)
        upstream = str((row.get("litellm_params") or {}).get("model") or "")
        if upstream:
            seen_upstreams.add(upstream)
        selected.append(identifier)
        if len(selected) >= limit:
            break
    if fill_same_group and len(selected) < limit:
        for require_new_upstream in (True, False):
            for row in ordered:
                if len(selected) >= limit:
                    break
                identifier = (row.get("model_info") or {}).get("id")
                if not identifier or identifier in seen_ids:
                    continue
                upstream = str((row.get("litellm_params") or {}).get("model") or "")
                if require_new_upstream and (
                    not upstream or upstream in seen_upstreams
                ):
                    continue
                seen_ids.add(identifier)
                if upstream:
                    seen_upstreams.add(upstream)
                selected.append(identifier)
    return selected


def _apply_budget_verdict(
    client,
    row: dict,
    state: str,
    apply: bool,
    actions: list[dict],
    applied_deployments: dict[str, tuple[bool, bool]],
) -> None:
    """Apply one budget/credit health verdict to a single registry row.

    Alias projections can repeat the same deployment id across multiple rows.
    Once a physical deployment id has been written, mirror the resulting flags
    onto sibling projections in memory without issuing duplicate writes.
    """
    info = row.get("model_info") or {}
    deployment = info.get("id")
    if not deployment:
        return
    if deployment in applied_deployments:
        blocked, marked = applied_deployments[deployment]
        info["blocked"] = blocked
        info[BUDGET_MARKER] = marked
        return

    if state in ("budget_exceeded", "credits_exhausted"):
        was_blocked = bool(info.get("blocked"))
        # Already blocked by this sweep with its marker: nothing to prove
        # or write again, so a repeated run stays silent.
        if was_blocked and info.get(BUDGET_MARKER):
            return
        if apply:
            if not was_blocked:
                result = client.post("/model/block", {"model_id": deployment})
                if isinstance(result, dict) and result.get("error_status") is not None:
                    actions.append({
                        "model": row["model_name"], "deployment": deployment,
                        "action": "failed",
                        "detail": f"block_{result['error_status']}",
                    })
                    return
                info["blocked"] = True
            if not info.get(BUDGET_MARKER):
                patch_result = client.patch(
                    f"/model/{deployment}/update",
                    {"model_info": {BUDGET_MARKER: True}},
                )
                if isinstance(patch_result, dict) and patch_result.get("error_status") is not None:
                    actions.append({
                        "model": row["model_name"], "deployment": deployment,
                        "action": "failed",
                        "detail": f"metadata_{patch_result['error_status']}",
                    })
                    return
        info["blocked"] = True
        info[BUDGET_MARKER] = True
        applied_deployments[deployment] = (True, True)
        actions.append({
            "model": row["model_name"], "deployment": deployment,
            "action": "adopted" if was_blocked else "blocked",
            "reason": state,
        })
    elif state == "ok":
        if not info.get(BUDGET_MARKER):
            return
        still_blocked = any(info.get(marker) for marker in (
            MARKER, TRIAGE_MARKER, LIVE_FAILURE_MARKER, STRUCTURE_MARKER,
            CLIPROXY_MANUAL_BLOCK,
        ))
        if apply:
            if not still_blocked:
                unblock_result = client.post("/model/unblock", {"model_id": deployment})
                if isinstance(unblock_result, dict) and unblock_result.get("error_status") is not None:
                    actions.append({
                        "model": row["model_name"], "deployment": deployment,
                        "action": "failed",
                        "detail": f"unblock_{unblock_result['error_status']}",
                    })
                    return
                info["blocked"] = False
            patch_result = client.patch(
                f"/model/{deployment}/update",
                {"model_info": {BUDGET_MARKER: False}},
            )
            if isinstance(patch_result, dict) and patch_result.get("error_status") is not None:
                actions.append({
                    "model": row["model_name"], "deployment": deployment,
                    "action": "failed",
                    "detail": f"metadata_{patch_result['error_status']}",
                })
                return
        info["blocked"] = still_blocked
        info[BUDGET_MARKER] = False
        applied_deployments[deployment] = (still_blocked, False)
        actions.append({
            "model": row["model_name"], "deployment": deployment,
            "action": "cleared" if still_blocked else "unblocked",
            "reason": "budget_recovered",
        })


def budget_sweep(client, rows: list[dict], health, apply: bool = False) -> list[dict]:
    """Align credential billing buckets with LiteLLM's budget/credit verdict.

    A budget or credit balance is enforced per key (and for mixed providers like
    OpenRouter, only paid routes consume credits while zero-cost routes keep
    answering). Partition each credential by ``_billing_class(row)`` derived
    from ``model_info`` pricing (never from a ``:free`` suffix) so paid
    exhaustion never hides behind a free canary or blocks zero-cost routes.

    Zero-priced (``free``) buckets are probed per deployment instead of via a
    single bucket canary: a provider can bill credits on one deployment whose
    catalogue lists ``0/0`` while other zero-priced deployments on the same
    credential stay healthy, and conversely one healthy free deployment must
    not blindly unblock permission-denied or credit-failing siblings.

    Only this sweep's own marker is lifted on recovery. A deployment blocked for
    another reason without the marker is adopted into the budget marker (the
    proof is direct), so its recovery can be automated as well.
    """
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        credential = (row.get("litellm_params") or {}).get("litellm_credential_name")
        if credential and (row.get("model_info") or {}).get("id"):
            groups.setdefault((credential, _billing_class(row)), []).append(row)

    buckets = sorted(groups)
    paid_buckets = [bucket for bucket in buckets if bucket[1] != "free"]
    free_buckets = [bucket for bucket in buckets if bucket[1] == "free"]

    canary_lists = {bucket: _budget_canaries(groups[bucket]) for bucket in paid_buckets}
    states_by_bucket: dict[tuple[str, str], str] = {}
    resolved_canary: dict[tuple[str, str], str] = {}
    pending = list(paid_buckets)
    for round_index in range(BUDGET_CANARY_LIMIT):
        round_buckets = [
            bucket for bucket in pending if round_index < len(canary_lists[bucket])
        ]
        if not round_buckets:
            break
        round_ids = [canary_lists[bucket][round_index] for bucket in round_buckets]
        round_states = health_many(health, round_ids)
        next_pending: list[tuple[str, str]] = []
        for bucket, canary_id, state in zip(round_buckets, round_ids, round_states):
            states_by_bucket[bucket] = state
            resolved_canary[bucket] = canary_id
            if state not in DEFINITIVE_BUDGET_STATES:
                next_pending.append(bucket)
        pending = next_pending

    # A mixed paid credential can keep BYOK or credit-exempt deployments
    # unblocked (returning ``ok``) while platform credits remain exhausted for
    # hundreds of budget-blocked siblings. Before bulk-recovering blocked rows,
    # cross-check a canary drawn strictly from the budget-blocked subset.
    verify_canaries: dict[tuple[str, str], list[str]] = {}
    for bucket in paid_buckets:
        if states_by_bucket.get(bucket) != "ok":
            continue
        marked_blocked = [
            row for row in groups[bucket]
            if (row.get("model_info") or {}).get("blocked")
            and (row.get("model_info") or {}).get(BUDGET_MARKER)
        ]
        if not marked_blocked:
            continue
        verify_ids = [
            cid
            for cid in _budget_canaries(marked_blocked, fill_same_group=True)
            if cid != resolved_canary.get(bucket)
        ]
        if verify_ids:
            verify_canaries[bucket] = verify_ids

    # Probe every selected verification canary (up to BUDGET_CANARY_LIMIT per
    # bucket) rather than stopping at the first ``ok``: a credit-exempt sibling
    # in the blocked subset must not short-circuit verification and mask still-
    # exhausted rows.
    all_verify_ids = list(dict.fromkeys(
        canary_id
        for ids in verify_canaries.values()
        for canary_id in ids
    ))
    verify_results = dict(zip(all_verify_ids, health_many(health, all_verify_ids)))
    for bucket, ids in verify_canaries.items():
        if not ids or any(verify_results.get(cid) != "ok" for cid in ids):
            states_by_bucket[bucket] = "mixed_blocked"

    free_ids = list(dict.fromkeys(
        row["model_info"]["id"]
        for bucket in free_buckets
        for row in groups[bucket]
    ))
    free_states = dict(zip(free_ids, health_many(health, free_ids)))

    actions: list[dict] = []
    applied_deployments: dict[str, tuple[bool, bool]] = {}
    for bucket in buckets:
        group = groups[bucket]
        if bucket[1] == "free":
            for row in group:
                deployment = (row.get("model_info") or {}).get("id")
                state = free_states.get(deployment, "unknown")
                _apply_budget_verdict(
                    client, row, state, apply, actions, applied_deployments
                )
        else:
            state = states_by_bucket.get(bucket, "unknown")
            for row in group:
                _apply_budget_verdict(
                    client, row, state, apply, actions, applied_deployments
                )
    return actions


STALE_CREDIT_MARKER = "experientiallabs_credit_blocked"


def blocked_recovery_sweep(client, rows: list[dict], health, apply: bool = False, *,
                           operator_bans: AbstractSet[str] = frozenset(),
                           workers: int = 16, now: datetime | None = None,
                           retry_hours: int = LIVE_FAILURE_RETRY_HOURS) -> list[dict]:
    """Unblock deployments a direct health probe proves are answering.

    Old credit sweeps wrote ``experientiallabs_credit_blocked`` and a plain
    block, and several older automation paths left plain blocks behind. When
    the account or endpoint recovers, those flags outlive the outage and remove
    capacity an ``ok`` probe proves is available.

    Only a deployment whose own health probe answers ``ok`` is recovered. A
    credential-level budget is owned by ``budget_sweep``, and every other
    marker is left to the sweep that wrote it; an operator ban and the manual
    block marker are never cleared.

    A live-failure block records a failure in real traffic, which a 1-token
    probe cannot disprove, so it is left alone for ``retry_hours`` after
    ``LIVE_FAILURE_AT`` (the window ``live_failure_sweep`` waits). Past that, or
    when the block carries no readable time (``live_failure_sweep`` can never
    lift it), an ``ok`` probe recovers it: that is the path for a ban the
    traffic log attributed to the wrong deployment.
    """
    current_time = now or datetime.now(timezone.utc)
    if current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=timezone.utc)
    candidates: list[tuple[dict, dict]] = []
    owned_markers = (
        MARKER, TRIAGE_MARKER, BUDGET_MARKER, STRUCTURE_MARKER,
        CLIPROXY_MANUAL_BLOCK, "auto_pool_manual_block",
    )
    for row in rows:
        info = row.get("model_info") or {}
        if not info.get("blocked") or not info.get("id"):
            continue
        if row.get("model_name") in operator_bans:
            continue
        if any(info.get(marker) for marker in owned_markers):
            continue
        blocked_at = _parse_iso(info.get(LIVE_FAILURE_AT))
        if (
            info.get(LIVE_FAILURE_MARKER) and blocked_at is not None
            and current_time - blocked_at < timedelta(hours=retry_hours)
        ):
            continue
        candidates.append((row, info))
    if not candidates:
        return []
    states = health_many(health, [info["id"] for _, info in candidates], workers=workers)
    actions: list[dict] = []
    for (row, info), state in zip(candidates, states):
        if state != "ok":
            continue
        deployment = info["id"]
        if apply:
            result = client.post("/model/unblock", {"model_id": deployment})
            if isinstance(result, dict) and result.get("error_status") is not None:
                actions.append({
                    "model": row.get("model_name"), "deployment": deployment,
                    "action": "failed",
                    "detail": f"unblock_{result['error_status']}",
                })
                continue
            metadata = {}
            if info.get(STALE_CREDIT_MARKER):
                metadata[STALE_CREDIT_MARKER] = False
            if any(info.get(field) for field in LIVE_FAILURE_CLEARED):
                metadata.update(LIVE_FAILURE_CLEARED)
            if metadata:
                client.patch(f"/model/{deployment}/update", {"model_info": metadata})
        info["blocked"] = False
        if info.get(STALE_CREDIT_MARKER) is not None:
            info[STALE_CREDIT_MARKER] = False
        if any(info.get(field) for field in LIVE_FAILURE_CLEARED):
            info.update(LIVE_FAILURE_CLEARED)
        actions.append({
            "model": row.get("model_name"), "deployment": deployment,
            "action": "unblocked", "reason": "health_recovered",
        })
    return actions


STRUCTURE_MARKER = "auto_pool_structure_blocked"
BLOCKED_REASON_FIELD = "blocked_reason"


# A 400 from LiteLLM's own model-block mechanism is not a structural withdrawal:
# the deployment is blocked by the gateway, not rejected by the upstream. Such a
# 400 does not fill blocked_reason and keeps existing behaviour.
MODEL_BLOCK_400_MESSAGES = frozenset({
    "model is blocked",
    "deployment is blocked",
})


def _is_model_block_400(error: str) -> bool:
    """Recognize LiteLLM's exact own-block diagnostic, never an ID substring.

    ``deployment_health_detail`` returns LiteLLM's diagnostic text but not the
    HTTP status. Only complete, known gateway messages are exempted; a phrase
    embedded in an upstream error or model name is not enough.
    """
    return (error or "").strip().lower() in MODEL_BLOCK_400_MESSAGES


# An upstream that refuses the *model id itself* is not a flaky deployment: the
# same call will fail the same way forever, and no retry or cooldown will help.
# Provider-credential 503s (auth_unavailable / no auth available) are NOT listed:
# a credential can recover, so they stay transient. Only an upstream answer that
# says the account no longer serves the model ("no longer available for your
# account") is permanent.
STRUCTURE_ERRORS = (
    "unexpected model name format",
    "model not found",
    "model_not_found",
    "unknown provider for model",
    "no longer available for your account",
    "unavailable for free",
    "no such model",
    "invalid model",
    "does not exist",
)


def structure_error(error: str) -> bool:
    """Whether an upstream answer says the model id itself is unusable.

    Exact LiteLLM own-block diagnostics are not structural. Other text is
    matched case-insensitively against the upstream permanent-rejection list.
    """
    text = (error or "").strip().lower()
    if _is_model_block_400(text):
        return False
    return any(marker in text for marker in STRUCTURE_ERRORS)


def verify_deployments(client, rows: list[dict], names, health, apply: bool = False,
                       in_use=None, operator_bans: AbstractSet[str] = frozenset()) -> list[dict]:
    """Ask every deployment of each managed group for its own answer.

    A group probe is answered by whichever deployment the router picks, so one
    healthy sibling hides a deployment whose upstream model id is wrong -- the
    call that lands on it is a 400 for as long as it stays in the tier. The
    deployment-scoped health call is the only way to judge them separately.

    Only a structural rejection blocks: a cooldown or a rate limit is a state the
    deployment comes back from, and blocking it would turn a wait into lost
    capacity. A group's last usable deployment is never blocked, so the tier
    keeps naming a group that exists.

    Structural verdicts fill ``blocked_reason`` on the deployment row so a later
    planner keeps the model out of registration, pools and fallback candidates,
    and the row records why it left routing.
    """
    actions: list[dict] = []
    managed = set(names)
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        if row.get("model_name") in managed:
            grouped.setdefault(row["model_name"], []).append(row)

    # Deployment health answers are independent read-only checks. Asking one
    # at a time made this sweep a sequential tail of the watch tick; collect
    # every verdict first (groups in use are still never probed), then apply
    # the same sequential write logic in the same order.
    probe_ids = [
        deployment
        for name in sorted(grouped)
        if not (in_use is not None and name in in_use)
        for row in grouped[name]
        if (deployment := (row.get("model_info") or {}).get("id"))
    ]
    verdicts = dict(zip(probe_ids, health_many(health, probe_ids)))

    simulated_blocks: set[str] = set()
    simulated_recoveries: set[str] = set()
    block_owners = (
        MARKER, TRIAGE_MARKER, BUDGET_MARKER, LIVE_FAILURE_MARKER,
        CLIPROXY_MANUAL_BLOCK, "auto_pool_manual_block",
    )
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
            state, error = verdicts[deployment]
            if state == "ok":
                # A manual or quarantine-owned block is not this pass's to
                # clear. Budget, triage and live-failure blocks coexist with
                # the structure marker: only that marker is cleared below.
                if (
                    row.get("model_name") in operator_bans
                    or any(info.get(marker) for marker in (
                        MARKER, CLIPROXY_MANUAL_BLOCK, "auto_pool_manual_block",
                    ))
                ):
                    continue
                if not info.get(STRUCTURE_MARKER):
                    continue
                # A structural block can coexist with a budget, triage or
                # live-failure block. Recovering the model id proves nothing
                # about those, so the deployment stays blocked and only the
                # structure marker is cleared.
                still_blocked = any(info.get(marker) for marker in (
                    MARKER, BUDGET_MARKER, TRIAGE_MARKER, LIVE_FAILURE_MARKER,
                    CLIPROXY_MANUAL_BLOCK,
                ))
                if apply:
                    if not still_blocked:
                        unblock = client.post(
                            "/model/unblock", {"model_id": deployment}
                        )
                        if unblock.get("error_status") is not None:
                            actions.append({
                                "model": name, "deployment": deployment,
                                "action": "failed",
                                "detail": f"unblock_{unblock['error_status']}",
                            })
                            continue
                    patch_result = client.patch(
                        f"/model/{deployment}/update",
                        {"model_info": {STRUCTURE_MARKER: False, BLOCKED_REASON_FIELD: ""}},
                    )
                    if patch_result.get("error_status") is not None:
                        rollback = client.post("/model/block", {"model_id": deployment})
                        rollback_error = rollback.get("error_status")
                        actions.append({
                            "model": name, "deployment": deployment,
                            "action": "failed",
                            "detail": f"metadata_{patch_result['error_status']};" + (
                                "block_rolled_back" if rollback_error is None
                                else f"rollback_{rollback_error}"
                            ),
                        })
                        continue
                    # Replicas reload on a timer, so a readback that lands on a
                    # sibling can still show the old row. Retry on real HTTP
                    # clients before treating it as a failed clear.
                    delays = (
                        READBACK_DELAYS
                        if isinstance(getattr(client, "base", None), str)
                        else ()
                    )
                    verified = False
                    for attempt in range(len(delays) + 1):
                        readback = (
                            (client.get("/model/info", timeout=5) if delays else client.get("/model/info"))
                            if callable(getattr(client, "get", None))
                            else {"error_status": "readback_unavailable"}
                        )
                        read_rows = readback.get("data") if isinstance(readback, dict) else None
                        if isinstance(readback, dict) and readback.get("error_status") is not None:
                            read_rows = None
                        matches = [
                            (item.get("model_info") or {}) for item in read_rows or []
                            if isinstance(item, dict)
                            and (item.get("model_info") or {}).get("id") == deployment
                        ] if isinstance(read_rows, list) else []
                        verified = bool(matches) and all(
                            bool(model_info.get("blocked")) is still_blocked
                            and model_info.get(STRUCTURE_MARKER) is False
                            and not model_info.get(BLOCKED_REASON_FIELD)
                            for model_info in matches
                        )
                        if verified or attempt >= len(delays):
                            break
                        # Each recovery gets the full schedule: sharing
                        # one iterator let an earlier recovery exhaust the
                        # delays and re-block a later healthy deployment
                        # on a single stale readback.
                        time.sleep(delays[attempt])
                    if not verified:
                        rollback = client.post("/model/block", {"model_id": deployment})
                        rollback_error = rollback.get("error_status")
                        restored = client.patch(
                            f"/model/{deployment}/update",
                            {"model_info": {STRUCTURE_MARKER: True,
                                            BLOCKED_REASON_FIELD: info.get(BLOCKED_REASON_FIELD) or ""}},
                        )
                        restore_error = restored.get("error_status")
                        actions.append({
                            "model": name, "deployment": deployment,
                            "action": "failed",
                            "detail": "deployment_readback_mismatch;" + (
                                "block_rolled_back" if rollback_error is None
                                else f"rollback_{rollback_error}"
                            ) + (f";metadata_restore_{restore_error}" if restore_error is not None else ""),
                        })
                        continue
                    info[STRUCTURE_MARKER] = False
                    info[BLOCKED_REASON_FIELD] = ""
                    info["blocked"] = still_blocked
                else:
                    simulated_recoveries.add(str(deployment))
                actions.append({"model": name, "deployment": deployment,
                                "action": "cleared", "reason": "structure_recovered"})
                continue
            if state != "unhealthy" or not structure_error(error):
                continue
            if (
                info.get("blocked")
                or row.get("model_name") in operator_bans
                or any(info.get(marker) for marker in block_owners)
                or info.get(STRUCTURE_MARKER)
            ):
                continue
            others = [
                other for other in group
                if other is not row
                and (not (other.get("model_info") or {}).get("blocked")
                     or str((other.get("model_info") or {}).get("id") or "") in simulated_recoveries)
                and str((other.get("model_info") or {}).get("id") or "") not in simulated_blocks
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
                patch = {
                    STRUCTURE_MARKER: True,
                    BLOCKED_REASON_FIELD: "upstream_model_rejected: " + (error or "")[:160],
                }
                patch_result = client.patch(
                    f"/model/{deployment}/update",
                    {"model_info": patch},
                )
                if patch_result.get("error_status") is not None:
                    if patch_result["error_status"] == "unreachable":
                        # The write may have landed. Do not release the block
                        # while its ownership metadata has an unknown state.
                        info["blocked"] = True
                        actions.append({"model": name, "deployment": deployment,
                                        "action": "failed", "detail": "metadata_write_uncertain"})
                        continue
                    rollback = client.post("/model/unblock", {"model_id": deployment})
                    rollback_error = rollback.get("error_status")
                    if rollback_error is not None:
                        info["blocked"] = True
                    actions.append({
                        "model": name, "deployment": deployment,
                        "action": "failed",
                        "detail": f"metadata_{patch_result['error_status']};" + (
                            "block_rolled_back" if rollback_error is None
                            else f"rollback_{rollback_error}"
                        ),
                    })
                    continue
                info["blocked"] = True
                info[STRUCTURE_MARKER] = True
                info[BLOCKED_REASON_FIELD] = patch[BLOCKED_REASON_FIELD]
            simulated_blocks.add(str(deployment))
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


_ABSENT = MappingProxyType({})


def _quarantine_readback(client, name, deployment, absent=None):
    """Return the deployment's ``model_info``, ``None`` when unreadable.

    ``absent`` is returned instead when the registry read succeeded and no row
    carries ``deployment`` at all, which a failed read cannot prove.
    """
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
    if absent is not None and not any(
        isinstance(row, dict) and isinstance(row.get("model_info"), dict)
        and row["model_info"].get("id") == deployment
        for row in data
    ):
        return absent
    return None


def _settled_readback(client, name, deployment, settled, delays, sleep, absent=None, *,
                      consistent=None):
    """Re-read until settled, or require a full window of consistent observations.

    A sibling replica may still serve a pre-write row for one reload cycle.
    With ``consistent``, one failed or contradictory read leaves the result
    unknown unless a later observation satisfies ``settled``.
    """
    observed = _quarantine_readback(client, name, deployment, absent)
    baseline = consistent(observed) if consistent else None
    all_consistent = baseline is not None
    for delay in delays:
        if observed is not None and settled(observed):
            return observed
        sleep(delay)
        observed = _quarantine_readback(client, name, deployment, absent)
        if consistent:
            all_consistent = all_consistent and consistent(observed) == baseline
    if observed is not None and settled(observed):
        return observed
    if consistent and (not delays or not all_consistent):
        return None
    return observed


def _recovery_state(observed):
    if observed is _ABSENT:
        return "absent"
    if observed is None:
        return None
    if observed.get("blocked"):
        return "blocked"
    return "unblocked"


def _other_block_markers() -> tuple[str, ...]:
    return (
        BUDGET_MARKER, TRIAGE_MARKER, LIVE_FAILURE_MARKER,
        CLIPROXY_MANUAL_BLOCK, STRUCTURE_MARKER,
    )


def _other_block(info) -> bool:
    return any(info.get(marker) for marker in _other_block_markers())


def _observe_quarantine(info, observed):
    info["blocked"] = bool(observed.get("blocked"))
    for marker in (MARKER, *_other_block_markers()):
        if marker in observed:
            info[marker] = observed[marker]
        else:
            info.pop(marker, None)


def _quarantine_receipt(name, deployment) -> dict:
    receipt = {
        "model": name, "deployment": deployment, "reason": "interrupted_quarantine",
        "blocked": False, MARKER: False,
    }
    return {**receipt, "sha256": hashlib.sha256(json.dumps(
        receipt, sort_keys=True,
    ).encode()).hexdigest()}


def _rollback_quarantine(client, name, info, observed, *, retry_marker,
                         delays=(), sleep=time.sleep, durable=False) -> str:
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
    observed = _settled_readback(
        client, name, deployment,
        (lambda seen: bool(seen.get("blocked") and (seen.get(MARKER) or _other_block(seen))))
        if error and durable else
        (lambda seen: not seen.get("blocked") or bool(seen.get(MARKER) or _other_block(seen))),
        delays, sleep, consistent=_recovery_state if error and durable else None,
    )
    if observed is not None:
        _observe_quarantine(info, observed)
        if info.get(MARKER):
            return "ownership_persisted"
        if _other_block(observed):
            return "unresolved;other_block_owner"
        if not info["blocked"]:
            if error and durable:
                return f"unresolved;rollback_{error}"
            return "block_rolled_back"
        if retry_marker:
            marker_error = _write_error(
                client.patch, f"/model/{deployment}/update", {"model_info": {MARKER: True}},
            )
            latest = _settled_readback(
                client, name, deployment,
                lambda seen: bool(seen.get("blocked") and seen.get(MARKER)),
                delays, sleep,
            )
            if latest is not None:
                _observe_quarantine(info, latest)
                if info["blocked"] and info.get(MARKER):
                    return "ownership_persisted"
            return f"unresolved;rollback_{error or 'unconfirmed'};marker_{marker_error or 'unconfirmed'}"
    return f"unresolved;rollback_{error or 'unconfirmed'}"


_RESOLVED_QUARANTINE = {
    "deployment_absent": "cleared",
    "not_blocked": "cleared",
    "block_rolled_back": "unblocked",
    "ownership_persisted": "retained",
}


def sweep(client, rows: list[dict], names, probe, apply: bool = False, *, health=None,
          in_use: AbstractSet[str] | None = frozenset(),
          recovery_path: Path | None = None,
          verify_delays: tuple[float, ...] | None = None, sleep=time.sleep) -> list[dict]:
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

    Readbacks after a write retry over ``verify_delays`` (``apply.VERIFY_DELAYS``
    on a real gateway client) so a replica that has not reloaded can neither undo
    a complete block nor clear a receipt with a stale ``blocked=False``.
    """
    actions: list[dict] = []
    pending: dict = {}
    other_owned: dict[str, dict] = {}
    delays = (
        VERIFY_DELAYS
        if verify_delays is None and isinstance(getattr(client, "base", None), str)
        else tuple(verify_delays or ())
    )

    def readback(name, deployment, settled, absent=None, *, consistent=None):
        return _settled_readback(
            client, name, deployment, settled, delays, sleep, absent, consistent=consistent,
        )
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

    receipt_models = {receipt["model"] for receipt in pending.values()}
    for deployment, receipt in list(pending.items()):
        name = receipt["model"]
        matches = [
            row for row in rows
            if (row.get("model_info") or {}).get("id") == deployment
        ]
        if len(matches) == 1 and isinstance(matches[0].get("model_name"), str):
            name = matches[0]["model_name"]
        info = matches[0]["model_info"] if len(matches) == 1 else {"id": deployment}
        # A prior blocked snapshot also contradicts an all-negative readback.
        # Otherwise "not blocked", "unowned" and "absent" need a full window.
        observed = readback(name, deployment, lambda seen: seen.get("blocked") and (
            seen.get(MARKER) or _other_block(seen)
        ), _ABSENT, consistent=_recovery_state)
        if observed is not None and (
            info.get("blocked") and (observed is _ABSENT or not observed.get("blocked"))
            or any(info.get(marker) and not observed.get(marker)
                   for marker in (MARKER, *_other_block_markers()))
        ):
            observed = None
        if observed is _ABSENT:
            # Deleted from the registry: there is no block left to undo.
            resolution = "deployment_absent"
        elif observed is None:
            resolution = "unresolved;readback_unavailable"
        else:
            resolution = _rollback_quarantine(
                client, name, info, observed, retry_marker=False, delays=delays,
                sleep=sleep, durable=True,
            )
        if resolution == "unresolved;other_block_owner" and observed is not None:
            other_owned[deployment] = dict(observed)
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

    # A quarantined group that left the managed set still needs its recovery
    # probe, or the pause outlives the outage forever. Recovery-only groups
    # are never newly blocked: automation does not pause a group the router
    # no longer manages, it only lifts its own earlier pause when healthy.
    managed_names = set(names)
    recoverable = {
        row["model_name"]
        for row in rows
        if isinstance(row.get("model_name"), str)
        and row["model_name"] not in receipt_models
        and (row.get("model_info") or {}).get(MARKER)
    }
    for name in sorted(managed_names | recoverable):
        group = [row for row in rows if row["model_name"] == name]
        if not apply:
            group = [{**row, "model_info": dict(row.get("model_info") or {})} for row in group]
        if not group:
            continue
        for row in group:
            info = row.get("model_info") or {}
            deployment = info.get("id")
            if deployment in pending and deployment not in other_owned:
                continue
            if not (info.get(TRIAGE_MARKER) and deployment and health):
                continue
            if health(deployment) != "ok":
                continue
            still_blocked = any(
                info.get(marker) or other_owned.get(deployment, {}).get(marker)
                for marker in (MARKER, *_other_block_markers()) if marker != TRIAGE_MARKER
            )
            if apply:
                if not still_blocked:
                    error = _write_error(client.post, "/model/unblock", {"model_id": deployment})
                    if error:
                        actions.append({"model": name, "deployment": deployment,
                                        "action": "failed", "detail": f"unblock_{error}"})
                        continue
                    if deployment in pending:
                        observed = readback(
                            name, deployment,
                            lambda seen: not seen.get("blocked") and seen.get(TRIAGE_MARKER)
                            and not any(seen.get(marker) for marker in (MARKER, *_other_block_markers())
                                        if marker != TRIAGE_MARKER),
                        )
                        if (observed is None or observed.get("blocked") or not observed.get(TRIAGE_MARKER)
                                or any(observed.get(marker) for marker in (MARKER, *_other_block_markers())
                                       if marker != TRIAGE_MARKER)):
                            actions.append({"model": name, "deployment": deployment,
                                            "action": "failed", "detail": "unblock_unconfirmed"})
                            continue
                error = _write_error(
                    client.patch, f"/model/{deployment}/update",
                    {"model_info": {TRIAGE_MARKER: False}},
                )
                if error:
                    actions.append({"model": name, "deployment": deployment,
                                    "action": "failed", "detail": f"metadata_{error}"})
                    continue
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
                if info.get("id") in pending or not info.get(MARKER):
                    continue
                still_blocked = _other_block(info)
                if apply:
                    deployment = info["id"]
                    record = {"model": name, "deployment": deployment, "action": "failed"}
                    if info.get("blocked") and not still_blocked:
                        error = _write_error(client.post, "/model/unblock", {"model_id": deployment})
                        if error:
                            actions.append({**record, "detail": f"unblock_{error}"})
                            continue
                        if recovery_path is not None:
                            observed = readback(
                                name, deployment,
                                lambda seen: not seen.get("blocked") or _other_block(seen),
                            )
                            if observed is not None:
                                _observe_quarantine(info, observed)
                            if observed is None or observed.get("blocked") or _other_block(observed):
                                actions.append({**record, "detail": f"unblock_{error or 'unconfirmed'}"})
                                continue
                        info["blocked"] = False
                    error = _write_error(
                        client.patch, f"/model/{deployment}/update", {"model_info": {MARKER: False}},
                    )
                    if error or recovery_path is not None:
                        observed = readback(
                            name, deployment, lambda seen: not seen.get(MARKER)
                            and seen.get("blocked") == still_blocked,
                        )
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

        # An unresolved receipt on one of this group's rows means its live count
        # is unknown; a receipt naming a row that left the group says nothing.
        if any((row.get("model_info") or {}).get("id") in pending for row in group):
            continue

        if name not in managed_names:
            actions.append(
                {"model": name, "action": "kept", "reason": f"{detail};recovery_only"}
            )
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
        # failure cannot take a whole group out of routing. A group answer does
        # not say which deployment failed, so when each deployment can be asked
        # on its own, only one whose own health is not ``ok`` is narrowed; a
        # healthy sibling is never blocked for another deployment's failure.
        to_block = live[1:]
        if health is not None:
            states = health_many(
                health, [(row.get("model_info") or {}).get("id") for row in live]
            )
            failing = [row for row, state in zip(live, states) if state != "ok"]
            if not failing:
                actions.append({
                    "model": name, "action": "kept",
                    "reason": f"{detail};deployments_healthy",
                })
                continue
            to_block = failing if len(failing) < len(live) else live[1:]
        # Blocking the last deployment that meets the context floor drops
        # the group below the long-context routing bar even though a
        # healthy deployment remains. Keep such a deployment out of the
        # block set; the health-based separation above is unchanged.
        survivors = [row for row in live if row not in to_block]
        if survivors and input_window(survivors, name) < MIN_INPUT_TOKENS:
            needed = max(
                (
                    row for row in to_block
                    if type((row.get("model_info") or {}).get("max_input_tokens")) is int
                    and (row.get("model_info") or {}).get("max_input_tokens") >= MIN_INPUT_TOKENS
                ),
                key=lambda row: (row.get("model_info") or {}).get("max_input_tokens") or 0,
                default=None,
            )
            if needed is not None:
                to_block = [row for row in to_block if row is not needed]
                actions.append({
                    "model": name,
                    "deployment": (needed.get("model_info") or {}).get("id"),
                    "action": "kept",
                    "reason": f"{detail};last_context_floor_deployment",
                })
        for row in to_block:
            # An uncertain block outcome earlier in this loop leaves a
            # receipt pending; the live count is then unknown, so narrowing
            # stops instead of blocking further siblings on a guess.
            if any((member.get("model_info") or {}).get("id") in pending
                   for member in group):
                break
            info = row.get("model_info") or {}
            if not info.get("id"):
                # No deployment id means nothing addressable to block.
                actions.append({"model": name, "action": "skipped", "reason": "no_deployment_id"})
                continue
            if _other_block(info):
                # Another sweep or the operator owns this row, and it is still live.
                actions.append({
                    "model": name, "deployment": info["id"],
                    "action": "skipped", "reason": "other_block_owner",
                })
                continue
            if apply:
                deployment = info["id"]
                record = {"model": name, "deployment": deployment, "action": "failed"}
                if deployment in pending:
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
                    observed = readback(name, deployment, lambda seen: seen.get("blocked") and (
                        block_error is not None or metadata_error is not None
                        or seen.get(MARKER) or _other_block(seen)
                    ))
                    confirmed = observed is not None and observed.get("blocked") and observed.get(MARKER)
                    if (not block_error and not metadata_error and recovery_path is not None
                            and isinstance(observed, dict) and not observed.get("blocked")):
                        # The marker PATCH succeeded but a stale unblocked replica
                        # consumed the retry window; the receipt keeps recovery active.
                        actions.append({**record, "detail": "unresolved;readback_unconverged"})
                        continue
                    if not (block_error or metadata_error or confirmed):
                        # Both writes were acknowledged; an unsettled readback is
                        # no reason to undo them. The receipt resolves it next tick.
                        actions.append({**record, "detail": "metadata_unconfirmed;unresolved;readback_unconverged"})
                        continue
                    if block_error or metadata_error:
                        problem = (f"block_{block_error}" if block_error else
                                   f"metadata_{metadata_error}")
                        if (metadata_error and recovery_path is not None and observed is not None
                                and observed.get("blocked") and not observed.get(MARKER)
                                and not _other_block(observed)):
                            observed = readback(
                                name, deployment,
                                lambda seen: bool(seen.get("blocked")
                                                  and (seen.get(MARKER) or _other_block(seen))),
                                consistent=_recovery_state,
                            )
                        if (recovery_path is not None and observed is not None
                                and not observed.get("blocked")):
                            actions.append({**record, "detail": f"{problem};unresolved;readback_unconverged"})
                            continue
                        resolution = _rollback_quarantine(
                            client, name, info, observed, retry_marker=True, delays=delays,
                            sleep=sleep, durable=recovery_path is not None,
                        )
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
    "COUNT(*) AS requests, "
    "COUNT(*) FILTER (WHERE status = 'success') AS ok, "
    "COUNT(*) FILTER (WHERE status = 'failure' AND "
    "  COALESCE(metadata->'error_information'->>'error_code', '') IN "
    "  ('400', '404', '413', '422') "
    "  AND NOT (COALESCE(metadata->'error_information'->>'error_code', '') IN ('400','422') "
    "    AND COALESCE(metadata->'error_information'->>'error_message', '') ILIKE '%%UnsupportedParamsError%%' "
    "    AND COALESCE(metadata->'error_information'->>'error_message', '') ILIKE '%%reasoning_effort%%') "
    "  AND COALESCE(metadata->'error_information'->>'error_message', '') NOT ILIKE '%%prompt is too long%%' "
    "  AND COALESCE(metadata->'error_information'->>'error_message', '') NOT ILIKE '%%context_length_exceeded%%' "
    "  AND COALESCE(metadata->'error_information'->>'error_message', '') NOT ILIKE '%%maximum context length%%' "
    "  AND COALESCE(metadata->'error_information'->>'error_message', '') NOT ILIKE '%%unknown provider%%' "
    "  AND COALESCE(metadata->'error_information'->>'error_message', '') NOT ILIKE '%%Context Window exceeded%%' "
    "  AND COALESCE(metadata->'error_information'->>'error_message', '') NOT ILIKE '%%No models have context window%%' "
    "  AND NOT (COALESCE(metadata->'error_information'->>'error_code', '') IN ('400','422') "
    "    AND (COALESCE(metadata->'error_information'->>'error_message', '') ILIKE '%%tool_choice%%' "
    "      OR COALESCE(metadata->'error_information'->>'error_message', '') ILIKE '%%reasoning_content%%'))) AS permanent, "
    "COUNT(*) FILTER (WHERE status = 'failure' AND "
    "  COALESCE(metadata->'error_information'->>'error_code', '') IN ('400','422') "
    "  AND COALESCE(metadata->'error_information'->>'error_message', '') ILIKE '%%UnsupportedParamsError%%' "
    "  AND COALESCE(metadata->'error_information'->>'error_message', '') ILIKE '%%reasoning_effort%%') AS unsupported_effort, "
    "COUNT(*) FILTER (WHERE status = 'failure' AND "
    "  COALESCE(metadata->'error_information'->>'error_code', '') = '429' "
    "  AND ("
    "    COALESCE(metadata->'error_information'->>'error_message', '') ILIKE '%%rate limit%%' "
    "    OR COALESCE(metadata->'error_information'->>'error_message', '') ILIKE '%%rate_limit%%' "
    "    OR COALESCE(metadata->'error_information'->>'error_message', '') ILIKE '%%cooling down%%' "
    "    OR COALESCE(metadata->'error_information'->>'error_message', '') ILIKE '%%in cooldown%%' "
    "    OR COALESCE(metadata->'error_information'->>'error_message', '') ILIKE '%%free_limit%%' "
    "    OR COALESCE(metadata->'error_information'->>'error_message', '') ILIKE '%%free limit%%' "
    "  ) "
    ") AS rate_limited, "
    "COUNT(*) FILTER (WHERE status = 'failure' AND "
    "  (COALESCE(metadata->'error_information'->>'error_message', '') ILIKE '%%prompt is too long%%' "
    "    OR COALESCE(metadata->'error_information'->>'error_message', '') ILIKE '%%context_length_exceeded%%' "
    "    OR COALESCE(metadata->'error_information'->>'error_message', '') ILIKE '%%maximum context length%%' "
    "    OR COALESCE(metadata->'error_information'->>'error_message', '') ILIKE '%%Context Window exceeded%%' "
    "    OR COALESCE(metadata->'error_information'->>'error_message', '') ILIKE '%%context window limit%%' "
    "    OR COALESCE(metadata->'error_information'->>'error_message', '') ILIKE '%%No models have context window%%')) AS context_limited, "
    "COUNT(*) FILTER (WHERE status = 'failure' AND "
    "  COALESCE(metadata->'error_information'->>'error_code', '') IN ('500','502','503','504')) AS upstream_error, "
    "COUNT(*) FILTER (WHERE status = 'failure' AND ("
    "  COALESCE(metadata->'error_information'->>'error_code', '') IN ('408','timeout','TimeoutError') "
    "  OR COALESCE(metadata->'error_information'->>'error_message', '') ILIKE '%%timeout%%')) AS timeout, "
    "COUNT(*) FILTER (WHERE status = 'failure' AND "
    "  COALESCE(metadata->'error_information'->>'error_code', '') NOT IN "
    "  ('400','401','402','403','404','408','413','422','429','500','502','503','504','timeout','TimeoutError') "
    "  AND COALESCE(metadata->'error_information'->>'error_message', '') NOT ILIKE '%%prompt is too long%%' "
    "  AND COALESCE(metadata->'error_information'->>'error_message', '') NOT ILIKE '%%context_length_exceeded%%' "
    "  AND COALESCE(metadata->'error_information'->>'error_message', '') NOT ILIKE '%%maximum context length%%') AS unknown "
    'FROM "LiteLLM_SpendLogs" '
    # ``startTime`` is a naive UTC column and the gateway's session runs in
    # local time, so comparing it with ``CURRENT_TIMESTAMP`` shifts the whole
    # window by the UTC offset -- a 30 minute window then matches nothing.
    'WHERE "startTime" AT TIME ZONE $$UTC$$ >= CURRENT_TIMESTAMP - make_interval(mins => %s) '
    "  AND model_id IS NOT NULL AND model_id <> '' "
    "  AND call_type IN ('anthropic_messages', 'acompletion', 'aresponses', 'adecisions', 'asystemone') "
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
        "model_id": str(model_id), "model": str(model or ""),
        "call_type": str(call_type or ""), "requests": int(requests or 0),
        "ok": int(ok or 0), "permanent": int(permanent or 0),
        "unsupported_effort": int(unsupported_effort or 0),
        "rate_limited": int(rate_limited or 0),
        "context_limited": int(context_limited or 0),
        "upstream_error": int(upstream_error or 0),
        "timeout": int(timeout or 0), "unknown": int(unknown or 0),
    }
    for model_id, model, call_type, requests, ok, permanent, unsupported_effort, rate_limited, context_limited, upstream_error, timeout, unknown in rows
]))
"""


def spend_failure_report(
    window_minutes: int = LIVE_FAILURE_WINDOW_MINUTES,
    runner=subprocess.run,
) -> dict:
    """Read bounded, categorized per-deployment outcomes without error text.

    ``available`` distinguishes an empty window from a failed database read.
    Categories are numeric aggregates only; unsupported-parameter evidence is
    kept distinct from transient rates, provider errors and unknown metadata.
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
        return {"available": False, "rows": []}
    if completed.returncode != 0:
        return {"available": False, "rows": []}
    try:
        parsed = json.loads(completed.stdout)
    except ValueError:
        return {"available": False, "rows": []}
    if not isinstance(parsed, list):
        return {"available": False, "rows": []}
    rows = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        model_id = item.get("model_id")
        model = item.get("model")
        call_type = item.get("call_type")
        if not all(isinstance(value, str) and value for value in (model_id, model, call_type)):
            continue
        clean = {key: item[key] for key in ("model_id", "model", "call_type")}
        numeric_fields = (
            "requests", "ok", "permanent", "unsupported_effort",
            "rate_limited", "context_limited", "upstream_error", "timeout", "unknown",
        )
        numeric_fields += ("effort_attempts",) if "effort_attempts" in item else ()
        for category in numeric_fields:
            value = item.get(category)
            clean[category] = (
                value if isinstance(value, int) and not isinstance(value, bool) and value >= 0
                else 0
            )
        rows.append(clean)
    return {"available": True, "rows": rows}


def failure_stats_from_report(report: dict) -> list[dict]:
    """Legacy per-deployment counts derived from an already-read report."""
    if not isinstance(report, dict) or report.get("available") is not True:
        return []
    rows = []
    for item in report["rows"]:
        ok = item["ok"]
        # The SQL permanent predicate already excludes unsupported-effort
        # failures. Subtracting their separate count again hides real failures.
        # Context-limit and rate-limit rejections are allocation evidence,
        # not client noise: a group the router keeps handing requests it
        # must reject, or that is rate limited in live traffic, has to lose
        # allocation instead of reading as perfectly reliable.
        bad = (
            item["permanent"]
            + int(item.get("rate_limited") or 0)
            + int(item.get("context_limited") or 0)
        )
        if ok or bad:
            rows.append({**{key: item[key] for key in ("model_id", "model", "call_type")},
                         "requests": item["requests"], "ok": ok, "bad": bad,
                         "rate_limited": int(item.get("rate_limited") or 0),
                         "context_limited": int(item.get("context_limited") or 0),
                         "permanent": item["permanent"]})
    return rows


def decision_failure_stats_from_report(rows: list[dict], report: dict) -> list[dict]:
    """Per-deployment failure counts for decision-only classifiers, including 429s.

    LiteLLM invokes the decision classifier on every request with
    ``disable_fallbacks=True`` and ``num_retries=0``, so sustained ``rate_limited``
    failures (such as an hourly free quota) break routing just like permanent
    errors. Chat models stay on ``failure_stats_from_report`` (permanent only).
    """
    if not isinstance(report, dict) or report.get("available") is not True:
        return []
    decision_names = set(decision_models(rows or []))
    if not decision_names:
        return []
    live_keys: set[tuple[str, str]] = set()
    for row in rows or ():
        if row.get("model_name") not in decision_names:
            continue
        info = row.get("model_info") or {}
        deployment = str(info.get("id") or "")
        upstream = str((row.get("litellm_params") or {}).get("model") or "")
        if deployment and upstream:
            live_keys.add((deployment, upstream))
    if not live_keys:
        return []
    out = []
    for item in report.get("rows") or ():
        if (item.get("model_id"), item.get("model")) not in live_keys:
            continue
        ok = int(item.get("ok") or 0)
        bad = (int(item.get("permanent") or 0) + int(item.get("rate_limited") or 0)
               + int(item.get("context_limited") or 0))
        if ok or bad:
            out.append({
                **{key: item[key] for key in ("model_id", "model", "call_type")},
                "requests": int(item.get("requests") or 0),
                "ok": ok,
                "bad": bad,
                "rate_limited": int(item.get("rate_limited") or 0),
                "permanent": int(item.get("permanent") or 0),
            })
    return out


def unhealthy_classifier_groups(
    rows: list[dict],
    report: dict,
    *,
    min_errors: int = CLASSIFIER_RATE_LIMIT_MIN_ERRORS,
    min_rate: float = CLASSIFIER_RATE_LIMIT_MIN_RATE,
) -> set[str]:
    """Model groups whose live deployments fail persistently in traffic.

    The classifier runs on every request, so a group rejecting live calls
    for context limits, rate limits or permanent errors must not be
    selected to classify, however cheap its quality solve looks. Evidence
    is the categorized spend-log report, matched per deployment.
    """
    stats = failure_stats_from_report(report)
    if not stats:
        return set()
    by_key: dict[tuple[str, str], list[dict]] = {}
    for entry in stats:
        by_key.setdefault((entry["model_id"], entry["model"]), []).append(entry)
    unhealthy: set[str] = set()
    for row in rows or ():
        name = row.get("model_name")
        if not name:
            continue
        info = row.get("model_info") or {}
        if info.get("blocked"):
            continue
        deployment = str(info.get("id") or "")
        upstream = str((row.get("litellm_params") or {}).get("model") or "")
        is_free = card_declares_free(row)
        for entry in by_key.get((deployment, upstream), ()):
            ok = int(entry.get("ok") or 0)
            bad = int(entry.get("bad") or 0)
            rate_limited = int(entry.get("rate_limited") or 0)
            total = ok + bad
            if is_free and rate_limited >= 1:
                unhealthy.add(name)
                break
            if bad >= min_errors and total > 0 and (bad / total) >= min_rate:
                unhealthy.add(name)
                break
    return unhealthy


def unhealthy_decision_groups(
    rows: list[dict],
    report: dict,
    *,
    min_errors: int = CLASSIFIER_RATE_LIMIT_MIN_ERRORS,
    min_rate: float = CLASSIFIER_RATE_LIMIT_MIN_RATE,
) -> set[str]:
    """Decision-only model groups whose live deployments fail persistently."""
    decision_names = set(decision_models(rows or []))
    return unhealthy_classifier_groups(
        rows, report, min_errors=min_errors, min_rate=min_rate
    ) & decision_names


def spend_failure_stats(
    window_minutes: int = LIVE_FAILURE_WINDOW_MINUTES,
    runner=subprocess.run,
) -> list[dict]:
    """Read recent per-(deployment, call_type) permanent failures for legacy quarantine.

    Only explicit permanent HTTP classes feed the old quarantine sweep. A query
    outage returns no rows here for compatibility; callers that need to reason
    about absence must use :func:`spend_failure_report`.
    """
    return failure_stats_from_report(spend_failure_report(window_minutes, runner))


def recent_traffic(
    client,
    window_minutes: int = IN_USE_WINDOW_MINUTES,
    page_size: int = 500,
    max_pages: int = 1,
    now: datetime | None = None,
    use_db: bool = False,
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
    entries = None
    if use_db:
        from .spend_logs import fetch
        from .spend_logs import recent as recent_rows

        rows = fetch(days=1, limit=2000, mode="traffic")
        if rows is not None:
            entries = recent_rows(rows, cutoff)
    if entries is None:
        entries = _recent_entries(client, cutoff, page_size, max_pages, current)
    if entries is None:
        return None
    groups: dict[str, dict] = {}
    for entry in entries:
        group = entry.get("model_group")
        if not group:
            continue
        # Failed attempts are not proof that the group is serving. A depleted
        # model can be retried every minute and still fail every call; counting
        # those rows as in-use protected it from the probe that should have
        # quarantined it. Only successful completions are live traffic.
        status = str(entry.get("status") or "success").lower()
        if status not in ("success", "successful"):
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
    client, cutoff: datetime, page_size: int, max_pages: int, current: datetime,
    timeout: float = 8.0,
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
        try:
            payload = client.get("/spend/logs/v2?" + params, timeout=timeout)
        except TypeError:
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
    """Parse an ISO timestamp into UTC; invalid or absent input stays unknown."""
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
    """Return unblocked non-router chat groups that prove the minimum input window."""
    eligible = [
        row
        for row in rows
        if not (row.get("model_info") or {}).get("blocked")
        and str((row.get("model_info") or {}).get("mode") or "chat") in ("chat", "completion")
        and not is_router(row)
        and not str(row.get("model_name") or "").startswith("__")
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
                f"/model/{deployment}/update", {"model_info": dict(LIVE_FAILURE_CLEARED)}
            )
        info["blocked"] = False
        info.update(LIVE_FAILURE_CLEARED)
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
CODEX_USAGE_URL = "https://chatgpt.com/backend-api/wham/usage"
CODEX_USAGE_USER_AGENT = "codex_cli_rs/0.114.0"
CLAUDE_USAGE_URL = "https://api.anthropic.com/api/oauth/usage"
CLAUDE_USAGE_USER_AGENT = "claude-code/2.1.350"
CLAUDE_OAUTH_BETA = "oauth-2025-04-20"
CLIPROXY_NATIVE_OAUTH_OWNERS = frozenset({"openai", "anthropic"})


def _parse_health(raw) -> tuple[str, str]:
    """Normalize a health verdict and optional lower-cased diagnostic detail."""
    if isinstance(raw, tuple) and len(raw) == 2:
        return str(raw[0]), str(raw[1] or "").lower()
    return str(raw), ""


def _cliproxy_root_url(base: str) -> str:
    """Normalize a CLIProxyAPI base URL for host-side loopback requests."""
    root = str(base or "").strip().rstrip("/")
    if not root:
        return ""
    # The gateway container reaches the host proxy through this name; a host
    # process must use loopback for the same listener.
    parsed = urllib.parse.urlsplit(root)
    if parsed.hostname == "host.docker.internal":
        netloc = "127.0.0.1" + ((":" + str(parsed.port)) if parsed.port else "")
        root = urllib.parse.urlunsplit((parsed.scheme or "http", netloc, parsed.path, "", ""))
    return root.rstrip("/")


def _cliproxy_v1_url(base: str) -> str:
    """Return the CLIProxyAPI ``/v1`` base URL, or an empty string if unset."""
    root = _cliproxy_root_url(base)
    if not root:
        return ""
    return root if root.endswith("/v1") else root + "/v1"


def cliproxy_model_owners(
    base: str, api_key: str, *, timeout: float = 10.0, opener=None
) -> dict[str, str]:
    """Map CLIProxyAPI advertised upstream model IDs to lower-case ``owned_by``."""
    url = _cliproxy_v1_url(base)
    if not url:
        return {}
    request = urllib.request.Request(
        url + "/models",
        headers={"Authorization": "Bearer " + str(api_key or "")},
        method="GET",
    )
    open_fn = opener or urllib.request.urlopen
    try:
        with open_fn(request, timeout=timeout) as response:
            body = response.read() if hasattr(response, "read") else b""
    except urllib.error.HTTPError as error:
        error.close()
        return {}
    except (OSError, urllib.error.URLError, TimeoutError):
        return {}
    try:
        payload = json.loads(body.decode("utf-8", "replace")) if body else {}
    except ValueError:
        return {}
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return {}
    owners: dict[str, str] = {}
    for item in rows:
        if not isinstance(item, dict):
            continue
        model_id = str(item.get("id") or "").strip()
        owner = str(item.get("owned_by") or "").strip().lower()
        if model_id and owner:
            owners[model_id] = owner
    return owners


def probe_codex_oauth_quota(
    home: Path | None,
    *,
    timeout: float = 10.0,
    opener=None,
    now: float | None = None,
) -> dict:
    """Read live Codex OAuth quota status from ``wham/usage`` without logging secrets.

    CLIProxyAPI caches long ``usage_limit_reached`` cooldowns in RAM until the
    originally reported ``resets_at`` timestamp. When OpenAI resets an account's
    quota earlier (weekly/promo reset), CLIProxyAPI keeps serving synthetic 429
    ``model_cooldown`` responses locally while its countdown still ticks down.
    Querying ``wham/usage`` directly measures whether any active Codex OAuth
    credential is already allowed upstream.
    """
    if home is None:
        return {"accounts": [], "checked": 0}
    oauth_dir = Path(home) / "oauth"
    if not oauth_dir.is_dir():
        return {"accounts": [], "checked": 0}
    now_dt = (
        datetime.fromtimestamp(float(now), timezone.utc)
        if now is not None else datetime.now(timezone.utc)
    )
    open_fn = opener or urllib.request.urlopen
    accounts: list[dict] = []
    paid_present = False
    unverified = 0
    unverified_paid = 0
    for path in sorted(oauth_dir.iterdir(), key=lambda p: p.name):
        if not path.is_file() or not path.name.endswith(".json"):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or str(data.get("type") or "").lower() != "codex":
            continue
        if data.get("disabled"):
            continue
        token = str(data.get("access_token") or "").strip()
        if not token:
            continue
        expired = _parse_iso(data.get("expired"))
        if expired is not None and expired <= now_dt:
            continue
        file_plan = str(data.get("plan_type") or "").strip().lower()
        headers = {
            "Authorization": "Bearer " + token,
            "User-Agent": CODEX_USAGE_USER_AGENT,
            "Accept": "application/json",
        }
        account_id = str(data.get("account_id") or "").strip()
        if account_id:
            headers["ChatGPT-Account-Id"] = account_id
        request = urllib.request.Request(CODEX_USAGE_URL, headers=headers, method="GET")
        try:
            with open_fn(request, timeout=timeout) as response:
                body = response.read() if hasattr(response, "read") else b""
        except urllib.error.HTTPError as error:
            error.close()
            unverified += 1
            if file_plan != "free":
                unverified_paid += 1
            if file_plan not in ("", "free"):
                paid_present = True
            continue
        except (OSError, urllib.error.URLError, TimeoutError):
            unverified += 1
            if file_plan != "free":
                unverified_paid += 1
            if file_plan not in ("", "free"):
                paid_present = True
            continue
        try:
            payload = json.loads(body.decode("utf-8", "replace")) if body else {}
        except ValueError:
            unverified += 1
            if file_plan != "free":
                unverified_paid += 1
            if file_plan not in ("", "free"):
                paid_present = True
            continue
        if not isinstance(payload, dict):
            unverified += 1
            if file_plan != "free":
                unverified_paid += 1
            if file_plan not in ("", "free"):
                paid_present = True
            continue
        raw_payload_plan = str(payload.get("plan_type") or "").strip().lower()
        plan_type = raw_payload_plan or file_plan
        if plan_type not in ("", "free"):
            paid_present = True
        rate_limit = payload.get("rate_limit")
        if not isinstance(rate_limit, dict):
            unverified += 1
            if plan_type != "free":
                unverified_paid += 1
            continue
        primary = rate_limit.get("primary_window")
        if not isinstance(primary, dict):
            primary = {}
        model_usage = payload.get("model_usage")
        if not isinstance(model_usage, dict):
            model_usage = {}
        raw_allowed = rate_limit.get("allowed")
        raw_limit_reached = rate_limit.get("limit_reached")
        used_percent = primary.get("used_percent")
        has_allowed = isinstance(raw_allowed, bool)
        has_limit_reached = isinstance(raw_limit_reached, bool)
        has_used_percent = (
            isinstance(used_percent, (int, float))
            and not isinstance(used_percent, bool)
            and math.isfinite(used_percent)
        )
        if not (has_allowed or has_limit_reached or has_used_percent):
            # Missing quota fields are inconclusive, not proof of exhaustion.
            unverified += 1
            if plan_type != "free":
                unverified_paid += 1
            continue
        allowed = (
            raw_allowed
            if has_allowed
            else (not raw_limit_reached if has_limit_reached else float(used_percent) < 100.0)
        )
        limit_reached = (
            raw_limit_reached
            if has_limit_reached
            else (float(used_percent) >= 100.0 if has_used_percent else not allowed)
        )
        windows = {}
        for key in ("primary_window", "secondary_window"):
            window = rate_limit.get(key)
            if not isinstance(window, dict):
                continue
            used = window.get("used_percent")
            if not isinstance(used, (int, float)) or isinstance(used, bool):
                continue
            windows[key] = {
                "used_percent": float(used),
                "reset_at": window.get("reset_at"),
                "limit_window_seconds": window.get("limit_window_seconds"),
            }
        accounts.append({
            "file": path.name,
            "plan_type": plan_type,
            "allowed": allowed,
            "limit_reached": limit_reached,
            "used_percent": used_percent if has_used_percent else None,
            "reset_at": primary.get("reset_at"),
            "windows": windows,
            "model_usage": model_usage,
        })
    return {
        "accounts": accounts,
        "checked": len(accounts),
        "paid_present": paid_present,
        "unverified": unverified,
        "unverified_paid": unverified_paid,
    }


def probe_claude_oauth_quota(
    home: Path | None,
    *,
    timeout: float = 10.0,
    opener=None,
    now: float | None = None,
) -> dict:
    """Read live Claude OAuth quota windows from ``/api/oauth/usage`` without logging secrets."""
    if home is None:
        return {"accounts": [], "checked": 0}
    oauth_dir = Path(home) / "oauth"
    if not oauth_dir.is_dir():
        return {"accounts": [], "checked": 0}
    now_dt = (
        datetime.fromtimestamp(float(now), timezone.utc)
        if now is not None else datetime.now(timezone.utc)
    )
    open_fn = opener or urllib.request.urlopen
    accounts: list[dict] = []
    unverified = 0
    for path in sorted(oauth_dir.iterdir(), key=lambda p: p.name):
        if not path.is_file() or not path.name.endswith(".json"):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or str(data.get("type") or "").lower() != "claude":
            continue
        if data.get("disabled"):
            continue
        token = str(data.get("access_token") or "").strip()
        if not token:
            continue
        expired = _parse_iso(data.get("expired"))
        if expired is not None and expired <= now_dt:
            continue
        request = urllib.request.Request(
            CLAUDE_USAGE_URL,
            headers={
                "Authorization": "Bearer " + token,
                "anthropic-beta": CLAUDE_OAUTH_BETA,
                "User-Agent": CLAUDE_USAGE_USER_AGENT,
                "Accept": "application/json",
            },
            method="GET",
        )
        try:
            with open_fn(request, timeout=timeout) as response:
                body = response.read() if hasattr(response, "read") else b""
        except urllib.error.HTTPError as error:
            error.close()
            unverified += 1
            continue
        except (OSError, urllib.error.URLError, TimeoutError):
            unverified += 1
            continue
        try:
            payload = json.loads(body.decode("utf-8", "replace")) if body else {}
        except ValueError:
            unverified += 1
            continue
        if not isinstance(payload, dict):
            unverified += 1
            continue
        windows: dict[str, dict] = {}
        limit_reached = False
        for key, value in payload.items():
            if not isinstance(value, dict) or "utilization" not in value:
                continue
            util = value.get("utilization")
            if not isinstance(util, (int, float)) or isinstance(util, bool):
                continue
            resets_at = value.get("resets_at")
            resets_dt = _parse_iso(resets_at)
            windows[str(key)] = {
                "utilization": float(util),
                "resets_at": resets_at,
            }
            if float(util) >= 100.0 and (resets_dt is None or resets_dt > now_dt):
                limit_reached = True
        if not windows:
            unverified += 1
            continue
        accounts.append({
            "file": path.name,
            "allowed": not limit_reached,
            "limit_reached": limit_reached,
            "windows": windows,
        })
    return {"accounts": accounts, "checked": len(accounts), "unverified": unverified}


def probe_cliproxy_oauth_quotas(
    home: Path | None,
    *,
    timeout: float = 10.0,
    opener=None,
    now: float | None = None,
) -> dict:
    """Read live upstream OAuth quotas across native CLIProxyAPI providers."""
    return {
        "codex": probe_codex_oauth_quota(
            home, timeout=timeout, opener=opener, now=now
        ),
        "claude": probe_claude_oauth_quota(
            home, timeout=timeout, opener=opener, now=now
        ),
    }


def _codex_upstream_available(
    upstream: str, owner: str | None, quota: dict | None
) -> dict | None:
    """Return upstream quota evidence if a native Codex model is already open.

    When paid credentials (e.g. ``pro``) exist alongside ``free`` credentials,
    only a paid account proves that every Codex model — including paid-only
    models — is genuinely unblocked upstream, avoiding false positives when a
    free account is open while the paid account is still rate-limited.
    """
    if owner != "openai" or "/" in upstream or not isinstance(quota, dict):
        return None
    codex = quota.get("codex") if "codex" in quota else quota
    if not isinstance(codex, dict):
        return None
    accounts = codex.get("accounts")
    if not isinstance(accounts, list) or not accounts:
        return None
    paid = [
        acct for acct in accounts
        if isinstance(acct, dict) and str(acct.get("plan_type") or "").lower() not in ("", "free")
    ]
    paid_present = (
        bool(codex.get("paid_present"))
        or bool(paid)
        or int(codex.get("unverified_paid") or 0) > 0
    )
    # If any paid or unverified unknown-plan account exists (even if its quota probe
    # errored or was inconclusive), never fall back to a free account as proof that
    # paid Codex models are available.
    pool = paid if paid_present else [acct for acct in accounts if isinstance(acct, dict)]
    for acct in pool:
        if not acct.get("allowed") or acct.get("limit_reached"):
            continue
        model_usage = acct.get("model_usage")
        if isinstance(model_usage, dict) and upstream in model_usage:
            entry = model_usage.get(upstream)
            if isinstance(entry, dict) and entry.get("available") is False:
                continue
        return {
            "provider": "codex",
            "account": acct.get("file"),
            "plan_type": acct.get("plan_type"),
            "used_percent": acct.get("used_percent"),
            "reset_at": acct.get("reset_at"),
        }
    return None


_CLAUDE_MODEL_WINDOW_FAMILIES = ("opus", "sonnet", "haiku")


def _claude_window_applies(window_key: str, upstream: str) -> bool:
    """Return whether a Claude OAuth quota window governs ``upstream``.

    All-model windows (such as ``five_hour`` and ``seven_day``) govern every
    Claude deployment. Model-family windows (such as ``seven_day_sonnet`` or
    ``seven_day_opus``) govern only deployments of that family so a Sonnet-only
    weekly cap never marks Opus deployments exhausted.
    """
    lowered_key = str(window_key or "").lower()
    lowered_model = str(upstream or "").lower()
    for family in _CLAUDE_MODEL_WINDOW_FAMILIES:
        if lowered_key.endswith("_" + family) or f"_{family}_" in lowered_key:
            return family in lowered_model
    return True


def _claude_upstream_available(
    upstream: str,
    owner: str | None,
    quota: dict | None,
    now_dt: datetime | None = None,
    *,
    model_scoped: bool = False,
) -> dict | None:
    """Return upstream quota evidence if a native Claude OAuth account is open."""
    if owner != "anthropic" or "/" in upstream or not isinstance(quota, dict):
        return None
    claude = quota.get("claude")
    if not isinstance(claude, dict):
        return None
    accounts = claude.get("accounts")
    if not isinstance(accounts, list) or not accounts:
        return None
    current = now_dt or datetime.now(timezone.utc)
    for acct in accounts:
        if not isinstance(acct, dict):
            continue
        windows = acct.get("windows")
        if isinstance(windows, dict) and windows:
            still_limited = False
            any_window_capped = False
            for win_key, win in windows.items():
                if not isinstance(win, dict):
                    continue
                util = win.get("utilization")
                if not isinstance(util, (int, float)) or isinstance(util, bool):
                    continue
                if float(util) >= 100.0:
                    any_window_capped = True
                if model_scoped and not _claude_window_applies(win_key, upstream):
                    continue
                resets_dt = _parse_iso(win.get("resets_at"))
                if float(util) >= 100.0 and (resets_dt is None or resets_dt > current):
                    still_limited = True
                    break
            if still_limited:
                continue
            if (
                (acct.get("allowed") is False and not acct.get("limit_reached"))
                or (
                    not any_window_capped
                    and (acct.get("allowed") is False or bool(acct.get("limit_reached")))
                )
            ):
                continue
        elif not acct.get("allowed") or acct.get("limit_reached"):
            continue
        return {
            "provider": "claude",
            "account": acct.get("file"),
            "windows": windows if isinstance(windows, dict) else {},
        }
    return None


def _upstream_quota_available(
    upstream: str,
    owner: str | None,
    quota: dict | None,
    now_dt: datetime | None = None,
    *,
    model_scoped: bool = False,
) -> dict | None:
    """Return live upstream quota proof that a native OAuth provider already reset."""
    if owner == "openai":
        return _codex_upstream_available(upstream, owner, quota)
    if owner == "anthropic":
        return _claude_upstream_available(
            upstream, owner, quota, now_dt=now_dt, model_scoped=model_scoped
        )
    return None


def oauth_exhausted_deployment_ids(
    rows: list[dict],
    quotas: dict | None,
    model_owners: dict[str, str] | None,
    *,
    credential: str | None = None,
    now_dt: datetime | None = None,
    previous_ids=(),
) -> set[str]:
    """Deployment ids whose native CLIProxyAPI OAuth provider has zero open accounts.

    Compiles confirmed upstream OAuth exhaustion into the same transient
    availability ``x = 0`` constraint as a cooldown without writing persistent
    DB block flags. A provider whose quota probe checked zero accounts never
    invents new exhaustion; if ``previous_ids`` records previously confirmed
    exhaustion for live unblocked CLIProxy deployments, those ids are retained
    across transient probe failures until a live check (``checked >= 1``)
    observes an open account.
    """
    cred = (
        os.environ.get("CLIPROXY_CREDENTIAL", CLIPROXY_CREDENTIAL).strip()
        if credential is None else str(credential).strip()
    )
    previous = {str(dep_id) for dep_id in (previous_ids or ()) if dep_id}
    live_cp_rows: list[tuple[str, str]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        params = row.get("litellm_params") or {}
        info = row.get("model_info") or {}
        if params.get("litellm_credential_name") != cred or info.get("blocked"):
            continue
        dep_id = info.get("id")
        if not isinstance(dep_id, str) or not dep_id:
            continue
        upstream = str(params.get("model") or "").split("/", 1)[-1]
        if not upstream or "/" in upstream:
            continue
        live_cp_rows.append((dep_id, upstream))
    if not live_cp_rows:
        return set()
    if not isinstance(quotas, dict) or not isinstance(model_owners, dict) or not model_owners:
        return {dep_id for dep_id, _ in live_cp_rows if dep_id in previous}
    def _has_quota_evidence(owner: str) -> bool:
        section_key = "codex" if owner == "openai" else "claude"
        section = quotas.get(section_key)
        if not isinstance(section, dict) or int(section.get("checked") or 0) < 1:
            return False
        accts = section.get("accounts")
        if not isinstance(accts, list) or not accts:
            return False
        if owner == "openai" and (
            bool(section.get("paid_present"))
            or int(section.get("unverified_paid") or 0) > 0
        ):
            relevant = [
                acct for acct in accts
                if isinstance(acct, dict)
                and str(acct.get("plan_type") or "").lower() not in ("", "free")
            ]
        else:
            relevant = [acct for acct in accts if isinstance(acct, dict)]
        for acct in relevant:
            if owner == "openai":
                if (
                    isinstance(acct.get("allowed"), bool)
                    or isinstance(acct.get("limit_reached"), bool)
                    or (
                        isinstance(acct.get("used_percent"), (int, float))
                        and not isinstance(acct.get("used_percent"), bool)
                        and math.isfinite(acct["used_percent"])
                    )
                    or (isinstance(acct.get("model_usage"), dict) and bool(acct["model_usage"]))
                ):
                    return True
            else:
                if (
                    (isinstance(acct.get("windows"), dict) and bool(acct["windows"]))
                    or isinstance(acct.get("allowed"), bool)
                    or isinstance(acct.get("limit_reached"), bool)
                ):
                    return True
        return False

    def _has_unverified_account(owner: str) -> bool:
        section_key = "codex" if owner == "openai" else "claude"
        section = quotas.get(section_key)
        if not isinstance(section, dict):
            return False
        if owner == "openai" and (
            bool(section.get("paid_present"))
            or int(section.get("unverified_paid") or 0) > 0
        ):
            return int(section.get("unverified_paid") or 0) > 0
        return int(section.get("unverified") or 0) > 0

    provider_verified = {
        owner: _has_quota_evidence(owner)
        for owner in CLIPROXY_NATIVE_OAUTH_OWNERS
    }
    exhausted: set[str] = set()
    for dep_id, upstream in live_cp_rows:
        owner = model_owners.get(upstream)
        if not owner:
            # Missing owner in a partial /models response must not erase prior exhaustion.
            if dep_id in previous:
                exhausted.add(dep_id)
            continue
        if owner not in CLIPROXY_NATIVE_OAUTH_OWNERS:
            continue
        if not provider_verified.get(owner, False):
            if dep_id in previous:
                exhausted.add(dep_id)
            continue
        # Do not declare brand-new provider exhaustion while another eligible
        # account for that provider failed its probe and may still be open.
        if _upstream_quota_available(
            upstream, owner, quotas, now_dt=now_dt, model_scoped=True
        ) is None and (not _has_unverified_account(owner) or dep_id in previous):
            exhausted.add(dep_id)
    return exhausted


def _wait_cliproxy_ready(base: str, timeout: float = 10.0) -> bool:
    """Wait until the proxy serves HTTP, including an authentication refusal."""
    deadline = time.monotonic() + timeout
    url = _cliproxy_v1_url(base) + "/models"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(urllib.request.Request(url), timeout=2.0):
                return True
        except urllib.error.HTTPError as error:
            error.close()
            # 401/403 proves the HTTP server is up and serving requests.
            return True
        except (OSError, urllib.error.URLError):
            time.sleep(0.3)
    return False


def _systemd_user_env() -> dict[str, str]:
    """Ensure ``systemctl --user`` can reach the user D-Bus under cron/headless shells."""
    env = os.environ.copy()
    if not env.get("XDG_RUNTIME_DIR"):
        env["XDG_RUNTIME_DIR"] = f"/run/user/{os.getuid()}"
    if not env.get("DBUS_SESSION_BUS_ADDRESS"):
        bus = Path(env["XDG_RUNTIME_DIR"]) / "bus"
        if bus.exists():
            env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={bus}"
    return env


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
    base = _cliproxy_root_url(cliproxy_base) or cliproxy_base.rstrip("/")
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
            except urllib.error.HTTPError as error:
                error.close()
                continue
            except (OSError, urllib.error.URLError):
                continue

    if service:
        try:
            proc = runner(
                ["systemctl", "--user", "restart", service],
                capture_output=True,
                text=True,
                timeout=20,
                env=_systemd_user_env(),
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if getattr(proc, "returncode", 1) == 0:
            check = ready_check or (lambda: _wait_cliproxy_ready(base))
            check()
            return "service_restart"
    return None


def heal_stuck_cliproxy_cooldowns(
    report: dict,
    *,
    home: Path | None = None,
    cliproxy_base: str = "http://127.0.0.1:8317",
    management_key: str = "",
    apply: bool = False,
    now: float | None = None,
    min_interval: float = CLIPROXY_COOLDOWN_RESET_MIN_INTERVAL,
    reset_cooldowns=None,
) -> dict:
    """Reset CLIProxyAPI once (rate-limited) when ``cliproxy_rate_limit_watch`` proves stuck.

    Separated from ``cliproxy_rate_limit_watch`` so the watcher stays a pure
    detector and preview runs never restart the proxy or write state. A reset
    runs only when ``apply=True`` and ``stuck_count > 0``, and is throttled by
    ``last_reset_at`` in ``cliproxy-rate-limit-episodes-v2.json`` so a persistent
    upstream error can never trigger a restart loop.
    """
    stuck = report.get("stuck") if isinstance(report, dict) else None
    if not isinstance(stuck, list) or not stuck:
        return {"action": "noop", "reason": "no_stuck_cooldowns"}
    upstreams = [str(item.get("upstream") or "") for item in stuck if isinstance(item, dict)]
    reasons = sorted({
        str(item.get("reason") or "stuck") for item in stuck if isinstance(item, dict)
    })
    if not apply:
        return {
            "action": "would_reset",
            "stuck_upstreams": upstreams,
            "reasons": reasons,
        }
    now_ts = time.time() if now is None else float(now)
    state_path = (Path(home) / "cliproxy-rate-limit-episodes-v2.json") if home is not None else None
    stored = jsonstore.read(state_path, {}) if state_path is not None else {}
    if not isinstance(stored, dict):
        stored = {}
    # The throttle shares the episode file. Writing it without a complete
    # episode document would create a v2 file that hides the v1 history (or
    # replaces a torn v2 one), so an unsaved episode state refuses the reset.
    if state_path is not None and (
        report.get("state_saved") is False or not isinstance(stored.get("deployments"), dict)
    ):
        return {
            "action": "failed",
            "reason": "episode_state_unsaved",
            "stuck_upstreams": upstreams,
            "reasons": reasons,
        }
    last_reset = stored.get("last_reset_at")
    if isinstance(last_reset, (int, float)) and not isinstance(last_reset, bool):
        elapsed = now_ts - float(last_reset)
        if elapsed < min_interval:
            return {
                "action": "throttled",
                "stuck_upstreams": upstreams,
                "reasons": reasons,
                "retry_after_seconds": round(min_interval - elapsed, 1),
            }
    # The throttle is recorded before the restart: a restart whose record
    # could not be written (or has no persistent home) would leave nothing to
    # throttle the next tick, so refuse the restart instead of looping it.
    if state_path is None or not jsonstore.write_atomic(
        state_path, {**stored, "last_reset_at": now_ts}
    ):
        return {
            "action": "failed",
            "reason": "throttle_record_write_failed",
            "stuck_upstreams": upstreams,
            "reasons": reasons,
        }
    reset_fn = reset_cooldowns or reset_cliproxy_cooldowns
    method = reset_fn(cliproxy_base, management_key=management_key)
    if not method:
        # No restart occurred, so restore the prior throttle record instead of
        # burning the 10-minute window and delaying the next recovery attempt.
        if not jsonstore.write_atomic(state_path, stored):
            return {
                "action": "failed",
                "reason": "throttle_restore_failed",
                "stuck_upstreams": upstreams,
                "reasons": reasons,
            }
        return {
            "action": "failed",
            "reason": "reset_unavailable",
            "stuck_upstreams": upstreams,
            "reasons": reasons,
        }
    return {
        "action": "reset",
        "method": method,
        "stuck_upstreams": upstreams,
        "reasons": reasons,
    }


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
    # Keys from the proxy config are no longer used for catalogue discovery.
    del home, api_key, timeout
    try:
        from .extra_catalogs import proxy_models

        return set(proxy_models(base))
    except (OSError, ValueError, RuntimeError):
        return None


# Replicas reload an unblock on a timer (LiteLLM's
# PROXY_CONFIG_RELOAD_INTERVAL_SECONDS is 30s), so the paused-verification
# retries must outlast one reload cycle: a healthy unblock probed only inside
# the first ~14s would be re-blocked while the block was already lifted. The
# sum matches apply.VERIFY_DELAYS (~31.5s).
CLIPROXY_PAUSE_DELAYS: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0)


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
    direct_verify=None,
    pause_delays: tuple[float, ...] = CLIPROXY_PAUSE_DELAYS,
    sleep=time.sleep,
) -> list[dict]:
    """Report or safely release owned CLIProxy blocks one deployment at a time.

    Health and the no-cache request are both pinned to each deployment ID. A
    public model-group response, a shared health result, or a missing serving-ID
    header is not recovery evidence. LiteLLM refuses a pinned request to a
    blocked deployment ("currently paused") without calling the upstream, so
    after an ``ok`` health read the block is lifted provisionally, the pinned
    request is sent, and any answer other than an exact serving-ID match
    restores the block; markers are cleared only after that proof. A "paused"
    answer is retried over ``pause_delays`` because replicas reload the unblock
    on a timer. Every unblock, marker update, and exact registry readback must
    pass before the local row is changed. Independent health reads use bounded
    parallelism; direct verification and every write remain ordered. Legacy cooldown/reset arguments are kept in
    the signature for callers but are intentionally ignored: this sweep never
    restarts CLIProxyAPI or clears its global cooldown state.
    """
    del cliproxy_base, cliproxy_key, management_key
    del now, reset_cooldowns, reset_min_interval
    retired_set = set(retired or ())
    if home is not None:
        retired_set.update(retired_names(home))
    credential = os.environ.get("CLIPROXY_CREDENTIAL", CLIPROXY_CREDENTIAL).strip()
    actions: list[dict] = []

    def upstream(row: dict) -> str:
        """Return the upstream ID from one deployment's route."""
        params = row.get("litellm_params") or {}
        model = str(params.get("model") or "")
        return model.split("/", 1)[-1]

    candidates: list[dict] = []
    protected: set[str] = set()
    seen: set[str] = set()
    for row in rows:
        info = row.get("model_info")
        if not isinstance(info, dict) or not isinstance(info.get("id"), str):
            continue
        # A retired name is a redirect: ``/model/info`` repeats the target's
        # deployment under every alias source, so a retired name never vetoes
        # the deployment by id, even when its projection has stale markers.
        if row.get("model_name") in retired_set:
            continue
        if info.get(LIVE_FAILURE_MARKER) or info.get(CLIPROXY_MANUAL_BLOCK) or any(
            key.endswith("_blocked") and value
            and key not in {MARKER, TRIAGE_MARKER, BUDGET_MARKER}
            for key, value in info.items()
        ):
            protected.add(info["id"])
    for row in rows:
        params = row.get("litellm_params") or {}
        info = row.get("model_info") or {}
        if not isinstance(params, dict) or not isinstance(info, dict):
            continue
        deployment = info.get("id")
        if params.get("litellm_credential_name") != credential:
            continue
        if not info.get("blocked") or not isinstance(deployment, str) or not deployment:
            continue
        if deployment in protected or deployment in seen:
            continue
        if not any(info.get(marker) for marker in (MARKER, TRIAGE_MARKER, BUDGET_MARKER)):
            continue
        if info.get(LIVE_FAILURE_MARKER) or info.get(CLIPROXY_MANUAL_BLOCK):
            continue
        if any(
            key.endswith("_blocked") and value
            and key not in {
                MARKER, TRIAGE_MARKER, BUDGET_MARKER,
                LIVE_FAILURE_MARKER, CLIPROXY_MANUAL_BLOCK,
            }
            for key, value in info.items()
        ):
            continue
        name = str(row.get("model_name") or "")
        if not name or name.startswith("__") or name.endswith("-blocked"):
            continue
        if name in retired_set:
            continue
        if str(info.get("mode") or "chat").lower() not in CLIPROXY_RECOVERY_MODES:
            continue
        if not str(params.get("model") or "").strip():
            continue
        if catalog_ids is not None and upstream(row) not in catalog_ids:
            continue
        seen.add(deployment)
        candidates.append(row)

    ordered = sorted(candidates, key=lambda item: str((item.get("model_info") or {}).get("id")))
    readings = health_many(health, [row["model_info"]["id"] for row in ordered], workers=workers)
    for row, reading in zip(ordered, readings):
        info = row.get("model_info") or {}
        if not isinstance(info, dict):
            continue
        deployment = info["id"]
        health_result = _parse_health(reading)
        if health_result[0] != "ok":
            actions.append({
                "model": row.get("model_name"),
                "deployment": deployment,
                "action": "kept",
                "reason": f"health_{health_result[0]}",
            })
            continue
        if direct_verify is None:
            actions.append({
                "model": row.get("model_name"),
                "deployment": deployment,
                "action": "kept",
                "reason": "identity_unproven",
            })
            continue
        if not apply:
            # The gateway answers a pinned request to a blocked deployment with
            # "currently paused" and never calls the upstream, so the identity
            # proof can only be taken inside an applied, reversible unblock.
            actions.append({
                "model": row.get("model_name"),
                "deployment": deployment,
                "upstream": str((row.get("litellm_params") or {}).get("model") or ""),
                "action": "would_probe",
                "reason": "health_ok;pinned_probe_needs_unblock",
            })
            continue

        # The unblock itself is inside the recovery boundary: a lost response
        # or a raised transport error may still have lifted the block, and this
        # sweep only releases a deployment it could pin-verify. Any uncertain
        # outcome keeps the quarantine marker and tries to restore the block,
        # so the deployment stays a sweep candidate instead of becoming an
        # unverified, permanently unblocked route.
        try:
            unblock = client.post("/model/unblock", {"model_id": deployment})
        except Exception as error:
            unblock = {"error_status": f"unblock_error:{type(error).__name__}"}
        if not isinstance(unblock, dict) or unblock.get("error_status") is not None:
            unblock_status = unblock.get("error_status") if isinstance(unblock, dict) \
                else f"malformed_response:{type(unblock).__name__}"
            try:
                rollback = client.post("/model/block", {"model_id": deployment})
            except Exception as error:
                rollback = {"error_status": f"reblock_error:{type(error).__name__}"}
            rollback_status = rollback.get("error_status") if isinstance(rollback, dict) \
                else f"malformed_response:{type(rollback).__name__}"
            rollback_detail = (
                ";reblocked" if rollback_status is None
                else f";reblock_{rollback_status}"
            )
            actions.append({
                "model": row.get("model_name"), "deployment": deployment,
                "action": "failed",
                "detail": f"unblock_{unblock_status}{rollback_detail}",
            })
            continue
        # The block is already lifted: from here on every failure -- including an
        # exception from a truncated or non-JSON answer -- must restore it, or
        # the deployment stays routable without an identity proof.
        try:
            evidence = direct_verify(deployment)
            # Replicas reload the unblock on a timer; only the gateway's own
            # "paused" refusal is retried, any upstream answer is final.
            for delay in pause_delays:
                if not (isinstance(evidence, dict)
                        and evidence.get("reason") == "deployment_paused"):
                    break
                sleep(delay)
                evidence = direct_verify(deployment)
        except Exception as error:
            evidence = {
                "ok": False,
                "reason": f"direct_verify_error:{type(error).__name__}",
            }
        exact = (
            isinstance(evidence, dict)
            and evidence.get("ok") is True
            and evidence.get("deployment_id") == deployment
        )
        if not exact:
            reason = evidence.get("reason") if isinstance(evidence, dict) else "identity_unproven"
            # A malformed successful response raises inside Client, so the
            # rollback post itself can raise; catching it keeps the re-block
            # attempt inside the boundary instead of escaping the sweep with
            # the deployment still unblocked.
            try:
                rollback = client.post("/model/block", {"model_id": deployment})
            except Exception as error:
                rollback = {"error_status": f"reblock_error:{type(error).__name__}"}
            if not isinstance(rollback, dict) or rollback.get("error_status") is not None:
                rollback_status = rollback.get("error_status") if isinstance(rollback, dict) \
                    else f"malformed_response:{type(rollback).__name__}"
                actions.append({
                    "model": row.get("model_name"), "deployment": deployment,
                    "action": "failed",
                    "detail": f"{reason};reblock_{rollback_status}",
                })
                continue
            actions.append({
                "model": row.get("model_name"),
                "deployment": deployment,
                "action": "kept",
                "reason": str(reason or "identity_unproven"),
            })
            continue
        clear_fields = {
            marker: False
            for marker in (MARKER, TRIAGE_MARKER, BUDGET_MARKER)
            if info.get(marker)
        }
        # ``/model/info`` decodes JSON too, so the marker write and readback get
        # the same guarantee: an exception re-blocks instead of escaping.
        failure = None
        try:
            if clear_fields:
                marker_patch = client.patch(
                    f"/model/{deployment}/update", {"model_info": clear_fields}
                )
                if marker_patch.get("error_status") is not None:
                    failure = f"metadata_{marker_patch['error_status']}"
            if failure is None:
                # Replicas reload configuration on a timer, so a readback right
                # after the PATCH can still show the stale marker. Retry across
                # one reload cycle (VERIFY_DELAYS, ~31.5s) before concluding a
                # mismatch; re-block only when the deadline has passed.
                verified = False
                for delay in (None,) + VERIFY_DELAYS:
                    if delay is not None:
                        sleep(delay)
                    readback = client.get("/model/info")
                    live_rows = readback.get("data") if isinstance(readback, dict) else None
                    matches = [
                        item["model_info"] for item in live_rows if isinstance(item, dict)
                        and isinstance(item.get("model_info"), dict)
                        and item["model_info"].get("id") == deployment
                    ] if isinstance(live_rows, list) else []
                    # Alias projections repeat an ID. Every projection must agree on
                    # the cleared state; their count is not a count of physical
                    # deployments.
                    verified = bool(matches) and all(
                        live_info.get("blocked") is False
                        and all(live_info.get(marker) is False for marker in clear_fields)
                        for live_info in matches
                    )
                    if verified:
                        break
                if not verified:
                    failure = "deployment_readback_mismatch"
        except Exception as error:
            failure = f"readback_error:{type(error).__name__}"
        if failure is not None:
            try:
                rollback = client.post("/model/block", {"model_id": deployment})
            except Exception as error:
                rollback = {"error_status": f"reblock_error:{type(error).__name__}"}
            if not isinstance(rollback, dict):
                rollback = {"error_status": f"malformed_response:{type(rollback).__name__}"}
            rollback_detail = (
                "reblocked" if rollback.get("error_status") is None
                else f"reblock_{rollback['error_status']}"
            )
            # The marker write may have landed before the readback failed; a
            # re-blocked row without its marker is never a sweep candidate again.
            if clear_fields:
                try:
                    restore = client.patch(
                        f"/model/{deployment}/update",
                        {"model_info": {marker: True for marker in clear_fields}},
                    )
                    if restore.get("error_status") is not None:
                        rollback_detail += f";marker_restore_{restore['error_status']}"
                except Exception as error:
                    rollback_detail += f";marker_restore_error:{type(error).__name__}"
            actions.append({
                "model": row.get("model_name"), "deployment": deployment,
                "action": "failed",
                "detail": f"{failure};{rollback_detail}",
            })
            continue
        info["blocked"] = False
        for marker in clear_fields:
            info[marker] = False
        actions.append({
            "model": row.get("model_name"),
            "deployment": deployment,
            "upstream": str((row.get("litellm_params") or {}).get("model") or ""),
            "action": "unblocked",
            "reason": "exact_deployment_verified",
        })
    return actions
