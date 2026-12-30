"""Calibrate reasoning-effort multipliers from LiteLLM's spend-log API.

The cost model needs to know how much more output a higher effort rung actually
produces. That is measurable from the gateway itself: every routed request is
logged with ``routing_decision.tier_litellm_params.reasoning_effort`` and its
``completion_tokens``. Reading it back through ``/spend/logs/v2`` keeps the
calibration inside the product instead of pinning a guessed constant.

The unit of comparison is the model, not the whole log: a cheap model at ``max``
and an expensive one at ``medium`` would otherwise be compared as if they were
the same ladder. Each model's rung is divided by that model's own ``medium``
median, and the roster median of those ratios is the multiplier.
"""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from urllib.parse import urlencode

# Each model is a separate page walk, and the walks do not depend on each other:
# running them one at a time made the roster's size the latency of the step.
LOG_WORKERS = 6

EFFORTS = ("low", "medium", "high", "xhigh", "max")
MIN_SAMPLES = 30
PAGE_SIZE = 500
MAX_PAGES = 20
# Effort multipliers want a week of traffic; a sustained rate is a claim about
# what the provider allows *now*, so only the last day may describe it.
LIMIT_HOURS = 24


def effort_of(entry: dict) -> str | None:
    """The effort recorded for a routed request, if any."""
    metadata = entry.get("metadata")
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except ValueError:
            return None
    if not isinstance(metadata, dict):
        return None
    decision = metadata.get("routing_decision") or {}
    if not isinstance(decision, dict):
        return None
    params = decision.get("tier_litellm_params") or {}
    if not isinstance(params, dict):
        return None
    effort = params.get("reasoning_effort")
    return effort if effort in EFFORTS else None


def multipliers(entries, min_samples: int = MIN_SAMPLES) -> dict:
    """``{"multipliers", "samples", "models"}`` from spend-log entries.

    Every model contributes at most one ratio per rung, so a chatty model cannot
    outvote the rest of the roster. A rung the log did not measure is ``None``:
    there is no written-down default curve, because a guessed 2x/3x/4x is a
    quantity nobody measured and the pool must not spend against it.
    ``assign.set_reasoning_multipliers`` prices a ``None`` rung at 1.0 and the
    report says the effort cost was unmeasured.

    The sequence is made non-decreasing because a higher rung cannot produce
    fewer reasoning tokens than a lower one in expectation; a dip is sampling
    noise, not a licence to prefer ``max`` over ``xhigh``. ``low`` is capped at
    ``medium`` for the same reason.
    """
    samples: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for entry in entries or []:
        effort = effort_of(entry)
        tokens = entry.get("completion_tokens")
        if effort is None or not isinstance(tokens, (int, float)) or isinstance(tokens, bool):
            continue
        if tokens <= 0:
            continue
        samples[str(entry.get("model") or "")][effort].append(float(tokens))

    ratios: dict[str, list[float]] = defaultdict(list)
    for by_effort in samples.values():
        medians = {
            effort: statistics.median(values)
            for effort, values in by_effort.items()
            if len(values) >= min_samples
        }
        base = medians.get("medium")
        if not base:
            continue
        for effort, median in medians.items():
            if effort != "medium":
                ratios[effort].append(median / base)

    # A rung backed by a single model is that model's task mix, not the effort
    # ladder, so it needs at least two agreeing models to be a measurement.
    backed = {effort: len(values) >= 2 for effort, values in ratios.items()}
    chosen: dict[str, float | None] = {"medium": 1.0}
    running = 1.0
    for effort in EFFORTS:
        if effort == "medium":
            continue
        if not backed.get(effort):
            chosen[effort] = None
            continue
        value = round(statistics.median(ratios[effort]), 3)
        if effort == "low":
            value = min(value, 1.0)
        running = max(running, value)
        chosen[effort] = round(running, 3)
    medium_models = sum(
        1 for by_effort in samples.values()
        if len(by_effort.get("medium", [])) >= min_samples
    )
    return {
        "multipliers": chosen,
        "samples": {
            "medium": medium_models,
            **{effort: len(ratios.get(effort, [])) for effort in EFFORTS if effort != "medium"},
        },
        "models": len(samples),
        "unmeasured": sorted(effort for effort, value in chosen.items() if value is None),
    }


def recent(entries, hours: float = LIMIT_HOURS, now: float | None = None) -> list:
    """Rows from the last ``hours``.

    A row whose timestamp cannot be read is kept: this filter only removes rows
    it can *prove* are old, and the rate measurement drops unreadable rows
    anyway. ``now`` is injectable so the window is testable.
    """
    from .limits import _epoch

    cutoff = (now if now is not None else datetime.now(timezone.utc).timestamp())
    cutoff -= hours * 3600
    kept = []
    for entry in entries or ():
        moment = _epoch(entry)
        if moment is None or moment >= cutoff:
            kept.append(entry)
    return kept


def _page(client, days: int, page_size: int, page: int, model: str | None,
          status: str | None = None):
    """Fetch one dated spend-log page, excluding internal checks and including today."""
    end = datetime.now(timezone.utc).date()
    start = end - timedelta(days=days)
    params = {
        "start_date": start.isoformat(),
        # ``end_date`` is exclusive: today's date would return only rows before
        # midnight and hide the traffic that just ran.
        "end_date": (end + timedelta(days=1)).isoformat(),
        "page": page,
        "page_size": page_size,
        "exclude_internal_health_checks": "true",
    }
    if model is not None:
        params["model"] = model
    if status is not None:
        params["status_filter"] = status
    payload = client.get("/spend/logs/v2?" + urlencode(params))
    if not isinstance(payload, dict):
        return None, "bad_payload"
    if payload.get("error_status") is not None:
        return None, str(payload["error_status"])
    return payload, None


def _pages(client, days: int, page_size: int, max_pages: int, model: str | None = None,
           spread: bool = False, status: str | None = None):
    """Collect bounded spend-log pages; return collected rows alongside any fetch error."""
    payload, error = _page(client, days, page_size, 1, model, status)
    if error or payload is None:
        return [], error or "bad_payload"
    entries = list(payload.get("data") or [])
    if status is not None and payload.get("total_is_capped"):
        return entries, "spend_logs_truncated"
    if (status is not None and isinstance(payload.get("total_pages"), int)
            and payload["total_pages"] > 1 and len(entries) < page_size):
        return entries, "spend_logs_truncated"
    if len(entries) < page_size:
        return entries, None
    data = entries
    pages = list(range(2, max_pages + 1))
    if spread:
        # Newest-first pages would sample one moment of the week; spacing the
        # requests across the range keeps every effort rung in the same task mix.
        total = int(payload.get("total_pages") or 1)
        step = max(1, (total - 1) // max(1, max_pages - 1))
        pages = sorted({min(total, 1 + index * step) for index in range(1, max_pages)} - {1})
    for page in pages:
        if page < 2:
            continue
        payload, error = _page(client, days, page_size, page, model, status)
        if error or payload is None:
            return entries, error or "bad_payload"
        data = payload.get("data") or []
        entries.extend(data)
        if len(data) < page_size:
            break
    if status is not None:
        total_pages = payload.get("total_pages")
        if (payload.get("total_is_capped")
                or (isinstance(total_pages, int) and total_pages > max_pages)
                or (len(data) == page_size and not isinstance(total_pages, int))):
            return entries, "spend_logs_truncated"
    return entries, None


def fetch_logs(client, days: int = 7, page_size: int = PAGE_SIZE,
               max_pages: int = MAX_PAGES, models=None, spread: bool = False,
               workers: int = LOG_WORKERS, db: bool | str = False,
               status: str | None = None):
    """``(entries, error)`` from ``/spend/logs/v2`` over the last ``days``.

    The route caps a single query at 10,000 rows, which on a busy gateway covers
    hours rather than days. Scoping by upstream model keeps each query under the
    cap and gives every model a fair sample instead of letting the busiest one
    fill the window. Results are deduplicated because the discovery page and the
    per-model pages overlap.
    """
    if db:
        from .spend_logs import fetch

        mode = db if isinstance(db, str) else "all"
        limit = 5000 if mode == "calibrate" else (12000 if mode in ("limits", "reliability") else 4000)
        extra = {}
        if mode == "quota":
            from .tuning import QUOTA_WORDS

            extra["words"] = QUOTA_WORDS
        entries = fetch(days=days, models=models, limit=limit, mode=mode, **extra)
        if entries is None:
            return [], "db_unavailable"
        return entries, None
    if not models:
        return _pages(client, days, page_size, max_pages, spread=spread, status=status)
    entries = []
    seen = set()
    with ThreadPoolExecutor(max_workers=min(workers, len(models))) as pool:
        per_model = list(pool.map(
            lambda model: _pages(client, days, page_size, max_pages,
                                model=model, spread=spread, status=status),
            models,
        ))
    # Read back in roster order so the deduplication keeps the same rows it
    # would have kept one model at a time.
    for rows, error in per_model:
        for row in rows:
            request_id = row.get("request_id")
            if request_id and request_id in seen:
                continue
            if request_id:
                seen.add(request_id)
            entries.append(row)
        if error:
            return entries, error
    return entries, None


def measure_limits(client, models, days: int = 1, max_pages: int = 2,
                   workers: int = LOG_WORKERS, db: bool = False) -> dict:
    """``{"limits", "deployment_limits", ...}`` measured over the whole registry.

    A limit is a property of a deployment, not of the candidate shortlist, so the
    scope here is every upstream model the registry carries rather than the ones
    that happen to have a score. Coupling the two hid every ``:free`` and
    unbanked model: it was never queried, so its rows stayed empty and the pool
    read "unmeasured" as "unlimited".
    """
    from .limits import observed_deployment_limits, observed_limits

    roster = sorted({str(model) for model in models or () if model})
    entries, error = fetch_logs(
        client, days=days, max_pages=max_pages, models=roster,
        workers=workers, db=("limits" if db else False),
    )
    recent_entries = recent(entries)
    result = {
        "limits": observed_limits(recent_entries),
        "deployment_limits": observed_deployment_limits(recent_entries),
        "entries": len(entries),
        "recent_entries": len(recent_entries),
        "models_total": len(roster),
        "models_measured": len({row.get("model_group") for row in recent_entries}),
    }
    if error:
        result["error"] = error
    return result


def calibrate(client, days: int = 7, min_samples: int = MIN_SAMPLES,
              max_pages_per_model: int = 4, max_models: int = 40,
              models=None, db: bool = False, router_names=(), aliases=None) -> dict:
    """Calibrated multipliers, with the policy defaults as an explicit fallback.

    ``models`` is the roster to measure. The caller knows the candidates it can
    actually route to; without it, the recent spend page is the only source and
    the 10,000-row cap hides everything that ran earlier in the week.
    """
    chosen = []
    # The effort sample is capped for cost, but quota evidence is a count over
    # the whole roster: a model past the cap, or one with failures and no
    # effort records, must still be able to show a spent provider.
    roster = sorted({str(model) for model in models or () if model})
    if models:
        chosen = roster[:max_models]
        entries, error = fetch_logs(
            client, days=days, max_pages=max_pages_per_model, models=chosen,
            spread=True, db=("calibrate" if db else False),
        )
    else:
        # One page is one moment; spreading the discovery pages finds the
        # models that ran earlier in the week too, not only the current burst.
        discovery, error = fetch_logs(
            client, days=days, max_pages=8, spread=True,
            db=("calibrate" if db else False),
        )
        entries = list(discovery)
        if not error:
            chosen = sorted({
                str(entry.get("model")) for entry in discovery if effort_of(entry)
            })[:max_models]
            if chosen:
                scoped, error = fetch_logs(
                    client, days=days, max_pages=max_pages_per_model, models=chosen,
                    spread=True, db=("calibrate" if db else False),
                )
                entries.extend(scoped)
    result = multipliers(entries, min_samples=min_samples)
    # Which rungs this traffic actually ran, and the mean multiplier of that
    # mix. The measured token mix already contains those rungs' reasoning, so a
    # rung is priced relative to this baseline instead of on top of it -- and
    # the baseline is measured here rather than assumed to be ``medium``.
    shares: dict[str, int] = {}
    for entry in entries:
        effort = effort_of(entry)
        if effort:
            shares[effort] = shares.get(effort, 0) + 1
    total = sum(shares.values())
    fitted = result.get("multipliers") or {}
    result["effort_shares"] = {
        effort: round(count / total, 4)
        for effort, count in sorted(shares.items())
    } if total else {}
    result["effort_baseline"] = (
        sum(count * (fitted.get(effort) or 1.0) for effort, count in shares.items())
        / total
        if total else 1.0
    )
    result["source"] = "spend_logs"
    result["entries"] = len(entries)
    result["models_queried"] = len(chosen)
    # The same rows answer "how often did this group fail", which the role
    # solver needs. Summarising them here keeps the caller from asking the
    # spend-log route a second time for a page it already has.
    from .assign import reliability
    from .limits import log_mix, observed_deployment_limits, observed_limits

    # The calibration slice keeps only rows carrying an effort reading, and a
    # failed request never carries one: computing the rates from it measured a
    # window that logged one failure per success as 100% reliable. The DB path
    # therefore reads the rates from a separate slice of the same window that
    # keeps every row; the HTTP payload already contains the failures.
    rates = entries
    if db:
        rates, rates_error = fetch_logs(
            client, days=days, max_pages=max_pages_per_model,
            models=chosen or None, db="reliability",
        )
        if rates_error and not error:
            error = rates_error
    result["groups"] = reliability(rates)
    # Quota-exhaustion evidence (``error_information.error_message`` naming a
    # hard 5-hour usage cap) lives in failed rows' metadata. The reliability
    # slice NULLs metadata to avoid reading large JSON payloads on every row,
    # so quota evidence is a separate reading. The DB path counts it in SQL over
    # the whole window; the HTTP path reads sequential failure pages rather than
    # the multiplier sample and reports a truncated result as incomplete.
    quota_entries, quota_error = fetch_logs(
        client, days=days, max_pages=MAX_PAGES, models=roster or None,
        db=("quota" if db else False), status=(None if db else "failure"),
        spread=False,
    )
    if quota_error and not error:
        error = quota_error
    quota_source = quota_entries or ()
    from .tuning import quota_exhausted as _quota_exhausted
    quota: dict[str, int] = {}
    quota_by_deployment: dict[str, int] = {}
    quota_unidentified = 0
    aliases = set(aliases or ())
    router_names = set(router_names or ())
    for entry in quota_source:
        if str(entry.get("status") or "").lower() in ("success", "successful"):
            continue
        # A database row is already a per-deployment count of matching failures.
        count = entry.get("quota_count")
        if count is None:
            if not _quota_exhausted(entry):
                continue
            count = 1
        count = int(count)
        if count <= 0:
            continue
        group = str(entry.get("model_group") or "")
        deployment = str(entry.get("model_id") or "")
        if group and group not in router_names and group not in aliases:
            quota[group] = quota.get(group, 0) + count
        if deployment:
            quota_by_deployment[deployment] = quota_by_deployment.get(deployment, 0) + count
        elif not group or group in router_names or group in aliases:
            quota_unidentified += count
    result["quota_exhausted"] = quota
    result["quota_exhausted_deployments"] = quota_by_deployment
    result["quota_exhausted_missing_model_id"] = quota_unidentified
    # What a run of this traffic costs in tokens, measured from the same rows:
    # the pool prices candidates with it instead of a written-down mix.
    result["token_mix"] = log_mix(entries)
    # The multiplier fit uses the whole window; a rate is only current if it is
    # measured over the last day, so the two readings do not share a slice.
    recent_entries = recent(entries)
    result["limits"] = observed_limits(recent_entries)
    result["deployment_limits"] = observed_deployment_limits(recent_entries)
    result["limit_entries"] = len(recent_entries)
    if error:
        result["error"] = error
    return result
