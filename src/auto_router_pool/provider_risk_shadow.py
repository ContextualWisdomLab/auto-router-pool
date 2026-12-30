"""Shadow evaluation of a graded provider-risk score.

The live allocation still uses the binary reading from
``cli.provider_risk_from_quota``: a group named by a quota-exhaustion failure
in the last seven days is 0.0 and every other group has no reading.  This
module only measures and records a candidate graded score beside that rule.
Nothing here is imported by the role, tier, or fallback programs, and the
record it appends is evidence for a later decision, not an allocation input.

Candidate measurement, per deployment over the last seven days:

* ``n`` attempts and ``k`` quota-exhaustion failures, with ``k`` also counted
  under an hourly cap (at most one failure per clock hour) so one exhausted
  window that keeps receiving retries does not read as hundreds of
  independent failures;
* failure probability ``(k_capped + alpha) / (n + alpha + beta)`` with its
  Beta-posterior 95% upper bound, and score ``1 - mean``;
* current exhaustion (no success after the last quota failure) as a separate
  boolean state, never folded into the probability;
* a shadow candidate-exclusion flag when the 95% upper bound exceeds 0.3%.

The prior strength ``alpha + beta`` is chosen by a nested time split inside
the seven-day window: the prior mean is fitted on the first five days and
each candidate strength is scored by binomial log-likelihood on the last two
days, then the mean is refitted on the full window.  No row after the
evaluation instant enters either step, because the aggregate query only
returns the window ending at that instant.

A deployment with no attempts is unmeasured and carries no score.  Absence of
evidence is not strength.
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

HISTORY_FILE = "provider-risk-shadow.jsonl"
MODEL_VERSION = "provider-risk-shadow-v1"
WINDOW_DAYS = 7
CANDIDATE_UPPER_BOUND = 0.003
PRIOR_STRENGTH_CANDIDATES = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
KST = timezone(timedelta(hours=9))


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function."""
    max_iterations = 200
    epsilon = 3.0e-12
    tiny = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, max_iterations + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < epsilon:
            break
    return h


def beta_cdf(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta ``I_x(a, b)`` without a SciPy dependency."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def beta_quantile(probability: float, a: float, b: float) -> float:
    """Beta quantile by bisection on :func:`beta_cdf`."""
    if a <= 0 or b <= 0:
        raise ValueError("beta parameters must be positive")
    low, high = 0.0, 1.0
    for _ in range(100):
        middle = (low + high) / 2.0
        if beta_cdf(middle, a, b) < probability:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def _int(value) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _parse_time(value) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def choose_prior(deployments: list[dict]) -> dict:
    """Prior mean and strength from a nested split of the window.

    Train is the first five days, validation the last two.  The candidate
    strength with the best validation binomial log-likelihood wins; ties go
    to the stronger prior, because the backtest failure mode was a prior too
    weak to steady small samples.  The returned mean is refitted on the full
    seven days with a Jeffreys half-count so an all-zero window still yields
    a positive, finite prior instead of alpha = 0.
    """
    train_n = sum(_int(row.get("n_train")) for row in deployments)
    train_k = sum(_int(row.get("k_capped_train")) for row in deployments)
    train_mean = (train_k + 0.5) / (train_n + 1.0) if train_n else 0.5
    scores: dict[str, float] = {}
    for strength in PRIOR_STRENGTH_CANDIDATES:
        alpha = train_mean * strength
        beta = (1.0 - train_mean) * strength
        log_likelihood = 0.0
        for row in deployments:
            n_valid = _int(row.get("n_valid"))
            k_valid = min(_int(row.get("k_capped_valid")), n_valid)
            if not n_valid:
                continue
            # Beta-binomial log predictive density of the validation count
            # under the train-fitted prior; the validation rows never fit it.
            log_likelihood += (
                math.lgamma(n_valid + 1) - math.lgamma(k_valid + 1)
                - math.lgamma(n_valid - k_valid + 1)
                + math.lgamma(k_valid + alpha) + math.lgamma(n_valid - k_valid + beta)
                - math.lgamma(n_valid + alpha + beta)
                + math.lgamma(alpha + beta) - math.lgamma(alpha) - math.lgamma(beta)
            )
        scores[str(strength)] = log_likelihood
    best_strength = max(
        PRIOR_STRENGTH_CANDIDATES,
        key=lambda strength: (scores[str(strength)], strength),
    )
    full_n = sum(_int(row.get("n")) for row in deployments)
    full_k = sum(_int(row.get("k_capped")) for row in deployments)
    mean = (full_k + 0.5) / (full_n + 1.0) if full_n else train_mean
    return {
        "method": "nested_time_split_first5d_train_last2d_validation",
        "strength": best_strength,
        "mean": mean,
        "alpha": mean * best_strength,
        "beta": (1.0 - mean) * best_strength,
        "train_attempts": train_n,
        "train_k_capped": train_k,
        "validation_log_likelihood_by_strength": scores,
    }


def groups_by_deployment(rows, aliases) -> dict[str, list[str]]:
    from .limits import is_router

    alias_names = set(aliases or ())
    groups: dict[str, set[str]] = {}
    for row in rows or ():
        if not isinstance(row, dict) or is_router(row):
            continue
        group = str(row.get("model_name") or "")
        identifier = str((row.get("model_info") or {}).get("id") or "")
        if group and identifier and group not in alias_names:
            groups.setdefault(identifier, set()).add(group)
    return {identifier: sorted(names) for identifier, names in groups.items()}


def evaluate(deployments, rows, binary_risk, *, aliases=None, audit=None,
             now: datetime | None = None) -> dict:
    """One shadow record.  Pure: reads inputs, changes nothing."""
    evaluated_at = now or datetime.now(timezone.utc)
    if evaluated_at.tzinfo is None:
        evaluated_at = evaluated_at.replace(tzinfo=timezone.utc)
    deployments = [row for row in deployments or () if isinstance(row, dict)]
    prior = choose_prior(deployments)
    alpha, beta = prior["alpha"], prior["beta"]
    groups_by_id = groups_by_deployment(rows, aliases)
    binary_groups = {
        str(group) for group, value in (binary_risk or {}).items()
        if value is not None and float(value) <= 0.0
    }

    deployment_records = []
    for row in deployments:
        identifier = str(row.get("model_id") or "")
        n = _int(row.get("n"))
        k_raw = _int(row.get("k_raw"))
        k_capped = min(_int(row.get("k_capped")), n) if n else _int(row.get("k_capped"))
        last_quota = _parse_time(row.get("last_quota_failure_at"))
        last_success = _parse_time(row.get("last_success_at"))
        currently_exhausted = bool(
            last_quota is not None
            and (last_success is None or last_quota > last_success)
        )
        record = {
            "model_id": identifier,
            "model_groups": groups_by_id.get(identifier, []),
            "logged_model_group": row.get("model_group"),
            "attempts": n,
            "quota_failures_raw": k_raw,
            "quota_failures_hourly_capped": k_capped,
            "last_quota_failure_at": last_quota.isoformat() if last_quota else None,
            "last_success_at": last_success.isoformat() if last_success else None,
            "currently_exhausted": currently_exhausted,
            "measured": n > 0,
        }
        if n > 0:
            mean = (k_capped + alpha) / (n + alpha + beta)
            upper = beta_quantile(0.95, k_capped + alpha, n - k_capped + beta)
            record.update({
                "failure_probability_mean": mean,
                "failure_probability_upper95": upper,
                "score": 1.0 - mean,
                "candidate_excluded_shadow": upper > CANDIDATE_UPPER_BOUND,
            })
        else:
            record.update({
                "failure_probability_mean": None,
                "failure_probability_upper95": None,
                "score": None,
                "candidate_excluded_shadow": False,
                "unmeasured_reason": "no_attempts_in_window",
            })
        deployment_records.append(record)

    group_records = {}
    for record in deployment_records:
        for group in record["model_groups"]:
            entry = group_records.setdefault(group, {
                "model_group": group,
                "deployments": 0,
                "measured_deployments": 0,
                "attempts": 0,
                "quota_failures_raw": 0,
                "quota_failures_hourly_capped": 0,
                "currently_exhausted_deployments": 0,
                "candidate_excluded_shadow": False,
                "binary_excluded_live": group in binary_groups,
                "_weighted_mean": 0.0,
                "_weighted_upper": 0.0,
            })
            entry["deployments"] += 1
            entry["attempts"] += record["attempts"]
            entry["quota_failures_raw"] += record["quota_failures_raw"]
            entry["quota_failures_hourly_capped"] += record["quota_failures_hourly_capped"]
            entry["currently_exhausted_deployments"] += int(record["currently_exhausted"])
            if record["measured"]:
                entry["measured_deployments"] += 1
                entry["_weighted_mean"] += (
                    record["failure_probability_mean"] * record["attempts"])
                entry["_weighted_upper"] += (
                    record["failure_probability_upper95"] * record["attempts"])
                entry["candidate_excluded_shadow"] = (
                    entry["candidate_excluded_shadow"]
                    or record["candidate_excluded_shadow"]
                )
    for group in binary_groups:
        group_records.setdefault(group, {
            "model_group": group, "deployments": 0, "measured_deployments": 0,
            "attempts": 0, "quota_failures_raw": 0,
            "quota_failures_hourly_capped": 0,
            "currently_exhausted_deployments": 0,
            "candidate_excluded_shadow": False, "binary_excluded_live": True,
            "_weighted_mean": 0.0, "_weighted_upper": 0.0,
        })
    groups = []
    for entry in group_records.values():
        attempts = entry["attempts"]
        entry["failure_probability_mean_attempt_weighted"] = (
            entry.pop("_weighted_mean") / attempts if attempts else None)
        entry["failure_probability_upper95_attempt_weighted"] = (
            entry.pop("_weighted_upper") / attempts if attempts else None)
        mean = entry["failure_probability_mean_attempt_weighted"]
        entry["score_attempt_weighted"] = 1.0 - mean if mean is not None else None
        entry["aggregation_note"] = (
            "attempt-weighted over the window; future routing shares may differ, "
            "so a small-share exhausted deployment can hide in the mean -- the "
            "candidate flag therefore uses any deployment over the bound"
        )
        groups.append(entry)
    groups.sort(key=lambda entry: entry["model_group"])
    deployment_records.sort(key=lambda record: record["model_id"])

    candidate_groups = {g["model_group"] for g in groups if g["candidate_excluded_shadow"]}
    summary = {
        "deployments": len(deployment_records),
        "measured_deployments": sum(1 for r in deployment_records if r["measured"]),
        "unmeasured_deployments": sum(1 for r in deployment_records if not r["measured"]),
        "currently_exhausted_deployments": sum(
            1 for r in deployment_records if r["currently_exhausted"]),
        "candidate_excluded_deployments_shadow": sum(
            1 for r in deployment_records if r["candidate_excluded_shadow"]),
        "groups": len(groups),
        "candidate_excluded_groups_shadow": len(candidate_groups),
        "binary_excluded_groups_live": len(binary_groups),
        "both_excluded_groups": len(candidate_groups & binary_groups),
        "candidate_only_groups": len(candidate_groups - binary_groups),
        "binary_only_groups": len(binary_groups - candidate_groups),
        "attempts": sum(r["attempts"] for r in deployment_records),
        "quota_failures_raw": sum(r["quota_failures_raw"] for r in deployment_records),
        "quota_failures_hourly_capped": sum(
            r["quota_failures_hourly_capped"] for r in deployment_records),
    }
    return {
        "model_version": MODEL_VERSION,
        "evaluated_at_kst": evaluated_at.astimezone(KST).isoformat(),
        "evaluated_at_utc": evaluated_at.astimezone(timezone.utc).isoformat(),
        "window_days": WINDOW_DAYS,
        "window_start_utc": (
            evaluated_at - timedelta(days=WINDOW_DAYS)).astimezone(timezone.utc).isoformat(),
        "window_end_utc": evaluated_at.astimezone(timezone.utc).isoformat(),
        "candidate_upper_bound_threshold": CANDIDATE_UPPER_BOUND,
        "prior": prior,
        "summary": summary,
        "audit": audit or {},
        "deployments": deployment_records,
        "groups": groups,
        "live_allocation_input": "binary_provider_risk_from_quota_unchanged",
    }


def append_record(home, record: dict) -> dict:
    """Append one shadow record to the state directory; return its summary."""
    path = Path(home) / HISTORY_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, sort_keys=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    return {
        "recorded": 1,
        "file": HISTORY_FILE,
        "model_version": record.get("model_version"),
        "evaluated_at_kst": record.get("evaluated_at_kst"),
        "prior_strength": (record.get("prior") or {}).get("strength"),
        "candidate_upper_bound_threshold": record.get("candidate_upper_bound_threshold"),
        "summary": record.get("summary"),
        "audit": record.get("audit"),
    }
