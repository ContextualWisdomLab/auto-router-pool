"""Tune LiteLLM's reliability and routing settings from its own spend logs.

The knobs (``allowed_fails``, ``cooldown_time``, ``num_retries``, ``timeout``,
``retry_after``, ``routing_strategy``) are a small optimisation, not taste:

    minimise  expected attempts per successful request
    s.t.      P(success after the retry budget) >= RETRY_TARGET
              timeout >= observed p99 (or the setting would manufacture failures)
              cooldown <= one rate-limit minute (a longer bench removes a
              tier's only member and clients retry in lockstep at the
              announced horizon; latency p95 does not bound it, because
              requests waiting out a cooldown inflate that very p95)

Expected attempts for a deployment with failure probability ``p`` and ``k``
retries is ``(1 - p**(k+1)) / (1 - p)``; the smallest ``k`` that reaches
``RETRY_TARGET`` is chosen, so a reliable gateway is not charged for retries it
does not need. Latency and failure spread across deployments decide whether
weighted failover or latency routing is justified; otherwise the current value
is kept, because a setting the logs cannot prove is not tuned on a hunch.
"""
from __future__ import annotations

import json
import math

from .calibrate import fetch_logs

MIN_SAMPLES = 30
MIN_DEPLOYMENT_SAMPLES = 20
RETRY_TARGET = 0.99
LOOKBACK_DAYS = 3
MAX_PAGES = 6

TUNED_KEYS = (
    "allowed_fails",
    "cooldown_time",
    "num_retries",
    "timeout",
    "retry_after",
    "routing_strategy",
    "enable_weighted_failover",
)


def _percentile(values: list[float], fraction: float) -> float | None:
    """Return a bounded nearest-rank quantile, or None when no samples were observed."""
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def _duration_ms(entry: dict) -> float | None:
    """A measured upstream latency, or ``None`` when the log has none.

    ``request_duration_ms`` is 0 on rows where the field was never recorded, so
    a non-positive value is missing data rather than a zero-millisecond call.
    Counting it would drag p50 to 0 and make the timeout floor meaningless.
    """
    value = entry.get("request_duration_ms")
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        return float(value)
    return None


# Errors a retry cannot fix. A spent budget or a revoked key fails identically
# on every attempt, so charging retries for it buys latency and no success.
PERMANENT_CODES = frozenset({400, 401, 402, 403, 404, 413, 422})
PERMANENT_WORDS = (
    "budget has been exceeded",
    "budget exceeded",
    "exceededbudget",
    "auth_unavailable",
    "context_length_exceeded",
    "maximum context length",
    "prompt is too long",
    "not an llm",
    "does not serve chat",
)
# Provider-side quota exhaustion: a hard usage cap (for example a 5-hour
# quota) or a revoked bucket. These words only appear in an upstream error
# body, never on a LiteLLM key budget, so they flag a *provider* that is
# temporarily spent -- the model still exists, it just cannot serve right now.
# The 5-hour and reset wording is required: a bare "usage limit" is how
# LiteLLM words a spent key budget ("Budget has been exceeded! usage limit
# reached"), which is permanent for every deployment sharing the credential,
# so it must not be mistaken for a provider quota that retries could clear.
QUOTA_WORDS = (
    "5-hour usage limit",
    "quota will reset",
)


def _error_information(entry: dict) -> dict:
    """Decode structured error metadata, returning no evidence for malformed values."""
    metadata = entry.get("metadata")
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except ValueError:
            return {}
    if not isinstance(metadata, dict):
        return {}
    information = metadata.get("error_information")
    return information if isinstance(information, dict) else {}


def retryable(entry: dict) -> bool:
    """Whether another attempt could plausibly succeed.

    Rate limits, timeouts and 5xx are the failures a retry budget addresses;
    budget exhaustion, auth errors, shape errors and provider quota exhaustion
    are not. Unknown failures are treated as retryable, because the risk of one
    extra attempt is cheaper than silently assuming a transient outage is
    permanent.
    """
    information = _error_information(entry)
    raw = information.get("error_code")
    try:
        code = int(str(raw).strip()) if raw is not None else None
    except ValueError:
        code = None
    if code in PERMANENT_CODES:
        return False
    message = str(information.get("error_message") or "").lower()
    if any(word in message for word in QUOTA_WORDS):
        return False
    return not any(word in message for word in PERMANENT_WORDS)


def quota_exhausted(entry: dict) -> bool:
    """Whether this row records a provider-side quota that ran out.

    A hard usage cap (``You have reached your 5-hour usage limit``) or a reset
    clock (``quota will reset``) is not flakiness: every attempt inside the
    window fails identically until the provider resets, so the row is evidence
    about which model to keep off the general pool, not about the retry budget.
    """
    information = _error_information(entry)
    message = str(information.get("error_message") or "").lower()
    return any(word in message for word in QUOTA_WORDS)


def summarise(entries: list[dict]) -> dict:
    """Counts and latency quantiles per deployment and for the whole window."""
    deployments: dict[str, dict] = {}
    groups: dict[str, dict] = {}
    latencies: list[float] = []
    failures = 0
    retryable_failures = 0
    for entry in entries:
        status = str(entry.get("status") or "").lower()
        bad = status not in ("success", "successful")
        if bad:
            failures += 1
            if retryable(entry):
                retryable_failures += 1
        identifier = str(entry.get("model_id") or "")
        group = str(entry.get("model_group") or "")
        exhausted = bad and quota_exhausted(entry)
        for bucket, key in ((deployments, identifier), (groups, group)):
            if not key:
                continue
            fact = bucket.setdefault(
                key, {"ok": 0, "bad": 0, "latencies": [], "quota_exhausted": 0}
            )
            fact["bad" if bad else "ok"] += 1
            if exhausted:
                fact["quota_exhausted"] += 1
        duration = _duration_ms(entry)
        # A cache hit never reaches the deployment, so its near-zero duration is
        # not evidence about upstream latency.
        cache_hit = entry.get("cache_hit")
        if isinstance(cache_hit, str):
            cache_hit = cache_hit.strip().lower() == "true"
        if duration is not None and not bad and not cache_hit:
            latencies.append(duration)
            if identifier:
                deployments[identifier]["latencies"].append(duration)
    for fact in list(deployments.values()) + list(groups.values()):
        values = fact.pop("latencies")
        fact["p50_ms"] = _percentile(values, 0.50)
        fact["p95_ms"] = _percentile(values, 0.95)
        fact["samples"] = fact["ok"] + fact["bad"]
    return {
        "total": len(entries),
        "failures": failures,
        "retryable_failures": retryable_failures,
        "permanent_failures": failures - retryable_failures,
        "p50_ms": _percentile(latencies, 0.50),
        "p95_ms": _percentile(latencies, 0.95),
        "p99_ms": _percentile(latencies, 0.99),
        "deployments": deployments,
        "groups": groups,
    }


def _retries(p: float) -> int:
    """Choose the smallest retry count up to three that reaches the configured survival target."""
    if p <= 0:
        return 0
    for retries in range(0, 4):
        if 1 - p ** (retries + 1) >= RETRY_TARGET:
            return retries
    return 3


def _clamp(value: float, low: float, high: float) -> int:
    """Round a proposed setting and restrict it to the inclusive policy bounds."""
    return int(min(high, max(low, round(value))))


def propose(summary: dict, current: dict) -> dict:
    """Return ``{"settings": ..., "evidence": ..., "skipped": ...}``.

    ``current`` is the live router-settings map; a key with too little evidence
    is absent from ``settings`` so the caller leaves it untouched.

    A deployment whose failures name a provider quota (``5-hour usage limit``,
    ``quota will reset``) is reported in ``quota_exhausted`` as a
    cooldown/block candidate for the caller's quarantine path; the settings
    themselves are decided from the window's retryable failures only.
    """
    total = int(summary.get("total") or 0)
    evidence = {
        "samples": total,
        "failures": int(summary.get("failures") or 0),
        "retryable_failures": int(summary.get("retryable_failures") or 0),
        "permanent_failures": int(summary.get("permanent_failures") or 0),
        "p50_ms": summary.get("p50_ms"),
        "p95_ms": summary.get("p95_ms"),
        "p99_ms": summary.get("p99_ms"),
        "deployments": len(summary.get("deployments") or {}),
        "quota_exhausted": {
            identifier: fact.get("quota_exhausted") or 0
            for identifier, fact in (summary.get("deployments") or {}).items()
            if fact.get("quota_exhausted")
        },
    }
    if total < MIN_SAMPLES:
        return {"settings": {}, "evidence": evidence,
                "skipped": "insufficient_samples", "skipped_keys": {}}

    # Only failures a retry can fix set the retry budget: a 402 or a bad key
    # fails on every attempt, so counting it would buy pure latency.
    p = evidence["retryable_failures"] / total
    settings: dict = {}
    settings["num_retries"] = _retries(p)
    settings["allowed_fails"] = _clamp(p * 20, 1, 5)

    p50, p95, p99 = summary.get("p50_ms"), summary.get("p95_ms"), summary.get("p99_ms")
    # A safety cap must never become a shorter limit than latency that already
    # succeeded. When the cap wins, the key is skipped and the reason reported:
    # silently writing it would fail requests this job was supposed to protect.
    skipped_keys: dict[str, str] = {}
    if p99 is not None:
        timeout = _clamp(p99 * 1.5 / 1000, 30, 600)
        if timeout * 1000 < p99:
            skipped_keys["timeout"] = "cap_below_observed_p99"
        else:
            # Never shorten a timeout that is already working: p99 only covers
            # calls that finished, so a long stream still in flight is
            # invisible, and a lower ceiling would turn those into failures this
            # job created.
            current_timeout = current.get("timeout")
            if isinstance(current_timeout, (int, float)) and current_timeout > timeout:
                timeout = int(current_timeout)
            settings["timeout"] = timeout
    if p95 is not None:
        # Cooldown is bench time after a failure, not request duration. The
        # old rule (twice p95 latency, up to 300s) was circular: requests
        # that wait out a 245s cooldown record 245s durations, which raise
        # p95, which keeps the cooldown at 245s. One upstream 429 then
        # benches a tier's only member for four minutes and every client
        # retries in lockstep at the announced horizon (2026-12-29 17:07
        # KST, sixteen sessions at once). A rate limit is a per-minute
        # budget, so the bench never needs to exceed that minute.
        settings["cooldown_time"] = _clamp(p95 * 2 / 1000, 15, 60)
    if p50 is not None:
        retry_after = _clamp(p50 / 1000, 1, 30)
        # Compare the reading to the cap itself, not to the rounded seconds:
        # 1200ms rounds down to 1s, which is not evidence the cap was exceeded.
        if p50 > 30_000:
            skipped_keys["retry_after"] = "cap_below_observed_p50"
        else:
            settings["retry_after"] = retry_after

    measured = [
        fact for fact in (summary.get("deployments") or {}).values()
        if fact.get("samples", 0) >= MIN_DEPLOYMENT_SAMPLES
    ]
    p50s = [fact["p50_ms"] for fact in measured if fact.get("p50_ms")]
    if len(p50s) >= 2 and min(p50s) > 0:
        settings["routing_strategy"] = (
            "latency-based-routing" if max(p50s) / min(p50s) >= 2
            else current.get("routing_strategy") or "simple-shuffle"
        )
    rates = [fact["bad"] / fact["samples"] for fact in measured if fact.get("samples")]
    if len(rates) >= 2:
        settings["enable_weighted_failover"] = max(rates) >= 2 * min(rates) + 0.01
    return {"settings": settings, "evidence": evidence, "skipped": None,
            "skipped_keys": skipped_keys}


def _blocked_deployments(client) -> tuple[set[str], str | None]:
    """Deployment ids the registry has blocked, or why it could not be read.

    A blocked deployment fails every call for a reason retries cannot fix (a
    dead credential, an exhausted key), so its failures must not set the retry
    budget for the deployments that still serve traffic. An unreadable registry
    is *not* the same as no blocked deployments: treating it as an empty set
    would let those failures set the budget, so the caller aborts instead.
    """
    info = client.get("/model/info")
    if info.get("error_status") is not None:
        return set(), str(info["error_status"])
    blocked: set[str] = set()
    for row in info.get("data") or []:
        meta = row.get("model_info") or {}
        identifier = meta.get("id")
        if meta.get("blocked") and identifier:
            blocked.add(str(identifier))
    return blocked, None


def _dead_deployments(entries: list[dict]) -> set[str]:
    """Deployments that never succeeded in the window.

    A key that is over budget or revoked fails every call; counting those calls
    as flakiness would buy retries that can never succeed. They are reported
    separately and left for the quarantine path.
    """
    facts: dict[str, list[int]] = {}
    for entry in entries:
        identifier = str(entry.get("model_id") or "")
        if not identifier:
            continue
        ok = str(entry.get("status") or "").lower() in ("success", "successful")
        fact = facts.setdefault(identifier, [0, 0])
        fact[0 if ok else 1] += 1
    return {
        identifier for identifier, (ok, bad) in facts.items()
        if ok == 0 and bad >= MIN_DEPLOYMENT_SAMPLES
    }


def tune(client, days: int = LOOKBACK_DAYS, max_pages: int = MAX_PAGES,
         apply: bool = False) -> dict:
    """Read logs, propose knobs, and optionally write the changed ones."""
    entries, error = fetch_logs(client, days=days, max_pages=max_pages)
    if error:
        return {"error": error}
    blocked, blocked_error = _blocked_deployments(client)
    if blocked_error is not None:
        # Without the blocked set the retry budget would be set by deployments
        # whose every call fails; a wrong write is worse than no write.
        return {"error": "model_info_unavailable", "status": blocked_error}
    dead = _dead_deployments(entries)
    # Quota evidence is a separate failure-only read, not the bounded retry-rate
    # sample: newer successes would otherwise push an older quota failure out of
    # it. It is tallied before dead deployments are removed, because a fully
    # spent provider never logs a success.
    failures, quota_error = fetch_logs(
        client, days=days, max_pages=max_pages, status="failure",
    )
    quota_evidence: dict[str, int] = {}
    for entry in failures:
        if not quota_exhausted(entry):
            continue
        identifier = str(entry.get("model_id") or "")
        if identifier:
            quota_evidence[identifier] = quota_evidence.get(identifier, 0) + 1
    excluded = blocked | dead
    if excluded:
        entries = [
            entry for entry in entries
            if str(entry.get("model_id") or "") not in excluded
        ]
    summary = summarise(entries)
    state = client.get("/router/settings")
    if state.get("error_status") is not None:
        return {"error": "router_settings_unavailable",
                "status": state.get("error_status")}
    current = state.get("current_values") or state
    if not isinstance(current, dict):
        return {"error": "router_settings_unreadable"}
    proposal = propose(summary, current)
    # ``summarise`` ran after blocked and dead deployments were removed, so its
    # quota counts omit exactly the fully spent providers. Report the counts
    # tallied from the whole window, the same evidence that drives the
    # per-deployment changes below.
    proposal["evidence"]["quota_exhausted"] = dict(quota_evidence)
    changes = {
        key: value for key, value in proposal["settings"].items()
        if current.get(key) != value
    }
    # A provider quota that ran out (a 5-hour usage cap, ``quota will reset``)
    # is not flakiness: retrying burns latency on a call that cannot succeed.
    # The retry budget is scoped to the exhausted deployment instead of being
    # written router-wide, so one spent provider does not strip retries from
    # every other deployment on the router. Evidence comes from the full
    # window (tallied before dead deployments are removed), because a fully
    # spent provider never logs a success.
    per_deployment: dict[str, dict] = {}
    per_deployment_originals: dict[str, dict] = {}
    if quota_evidence:
        info = client.get("/model/info")
        rows = info.get("data") if isinstance(info, dict) else None
        current_by_id = {
            str((row.get("model_info") or {}).get("id")): row.get("model_info") or {}
            for row in rows or []
            if isinstance(row, dict)
        }
        for identifier in quota_evidence:
            info_row = current_by_id.get(identifier) or {}
            deployment_changes = {}
            for key, value in (("num_retries", 0), ("allowed_fails", 1)):
                if info_row.get(key) != value:
                    deployment_changes[key] = value
            if deployment_changes:
                per_deployment[identifier] = deployment_changes
                per_deployment_originals[identifier] = {
                    key: info_row.get(key) for key in deployment_changes
                }
    report = {
        "days": days,
        "excluded_blocked": len(blocked),
        "excluded_dead": len(dead),
        "evidence": proposal["evidence"],
        "skipped": proposal["skipped"],
        "skipped_keys": proposal["skipped_keys"],
        "current": {key: current.get(key) for key in TUNED_KEYS},
        "proposed": proposal["settings"],
        "changes": changes,
        "per_deployment": per_deployment,
    }
    if quota_error:
        # An incomplete failure read can hide a spent provider: say so instead
        # of presenting a short tally as the whole window.
        report["quota_evidence_error"] = quota_error
    # ``insufficient_samples`` skips the router-wide settings, whose evidence
    # is the traffic sample. The per-deployment quota patch rests on the
    # separate failure-only read, so a quiet window must not block it -- and
    # must not let the router-wide write through beside it either.
    router_changes = {} if proposal["skipped"] else changes
    if not apply or not (router_changes or per_deployment):
        report["applied"] = False
        return report

    written_router = False
    applied_per_deployment: dict[str, dict] = {}

    def rollback() -> bool:
        """Undo every write already made; True when nothing is left applied."""
        ok = True
        for identifier in applied_per_deployment:
            result = client.patch(
                f"/model/{identifier}/update",
                {"model_info": dict(per_deployment_originals[identifier])},
            ) or {}
            if result.get("error_status") is not None:
                ok = False
        if written_router:
            restore = {key: current.get(key) for key in router_changes}
            result = client.post(
                "/config/update", {"router_settings": restore}
            ) or {}
            if result.get("error_status") is not None:
                ok = False
        return ok

    def fail(**fields) -> dict:
        # A later failure must not report applied=false over writes that
        # already took effect: roll them back, and only claim nothing was
        # applied when the rollback itself succeeded.
        rolled_back = rollback()
        report.update(applied=not rolled_back, rolled_back=rolled_back,
                      **fields)
        return report

    if router_changes:
        written = client.post(
            "/config/update", {"router_settings": router_changes}
        )
        if written.get("error_status") is not None:
            report.update(applied=False, error="update_failed",
                          status=written["error_status"])
            return report
        written_router = True
    for identifier, deployment_changes in per_deployment.items():
        result = client.patch(
            f"/model/{identifier}/update",
            {"model_info": dict(deployment_changes)},
        ) or {}
        if result.get("error_status") is not None:
            return fail(error="update_failed",
                        status=result["error_status"],
                        failed_deployment=identifier)
        applied_per_deployment[identifier] = deployment_changes
    if applied_per_deployment:
        after = client.get("/model/info")
        rows = after.get("data") if isinstance(after, dict) else None
        current_by_id = {
            str((row.get("model_info") or {}).get("id")): row.get("model_info") or {}
            for row in rows or []
            if isinstance(row, dict)
        }
        missing = []
        for identifier, deployment_changes in applied_per_deployment.items():
            info_row = current_by_id.get(identifier) or {}
            if not all(info_row.get(key) == value
                       for key, value in deployment_changes.items()):
                missing.append(identifier)
        if missing:
            return fail(error="readback_mismatch",
                        readback={"missing": missing})
    if router_changes:
        after_settings = client.get("/router/settings")
        if after_settings.get("error_status") is not None:
            return fail(error="readback_failed",
                        status=after_settings["error_status"])
        values = after_settings.get("current_values") or after_settings
        actual = {key: values.get(key) for key in router_changes}
        if actual != router_changes:
            return fail(error="readback_mismatch", readback=actual)
    report["applied"] = True
    return report
