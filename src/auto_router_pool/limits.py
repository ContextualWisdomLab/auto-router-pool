"""Working request and token rates for deployments the registry leaves unknown.

LiteLLM load-balances on ``model_info.tpm`` / ``model_info.rpm`` when they are
set, and ignores the deployment when they are absent. An unknown limit is not
"unlimited": it means the router cannot tell a provider that answers twenty
requests a minute from one that answers two thousand, so the fast one soaks up
the traffic until it rate-limits.

The gateway's own spend log already proves what each deployment sustained: a
minute in which N requests succeeded is a minute in which the provider allowed
at least N. Taking the busiest such minute gives a rate the deployment has
*already* achieved, which is the only number that cannot be wrong about the
provider's ceiling.
"""

from __future__ import annotations

from datetime import datetime, timezone

WINDOW_SECONDS = 60
# A single busy minute can be a burst on a quiet group; three minutes of traffic
# is the smallest sample that says the rate is repeatable.
MIN_MINUTES = 3
SUCCESS = ("success", "successful")


def _epoch(entry: dict) -> float | None:
    """Seconds since the epoch for a spend-log row, or ``None`` if unreadable."""
    raw = entry.get("startTime") or entry.get("start_time") or entry.get("endTime")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    text = str(raw or "").strip().replace("Z", "+00:00")
    if not text:
        return None
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.timestamp()


def _tokens(entry: dict) -> int:
    for key in ("total_tokens", "total_tokens_used"):
        value = entry.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return max(0, int(value))
    prompt = entry.get("prompt_tokens")
    completion = entry.get("completion_tokens")
    if isinstance(prompt, (int, float)) and isinstance(completion, (int, float)):
        return max(0, int(prompt) + int(completion))
    return 0


def _windows() -> tuple[int, ...]:
    """Window lengths the capacity program is evaluated over, in seconds.

    One minute is the billing unit, but a burst is not aligned to it: two
    half-minutes either side of a boundary are invisible to fixed buckets. The
    longer windows are what a provider actually enforces when it counts a minute
    of tokens, so the same rows are read at every length and every alignment.
    """
    return (60, 120, 300)


def _peak(times: list[float], amounts: list[float], window: float) -> float:
    """Largest amount served by any sliding ``window`` seconds."""
    best = 0.0
    start = 0
    running = 0.0
    for end, moment in enumerate(times):
        running += amounts[end]
        while times[start] <= moment - window:
            running -= amounts[start]
            start += 1
        best = max(best, running)
    return best


def _observed(entries, key, window_seconds: int, min_minutes: int) -> dict[str, dict]:
    """Capacity per ``key(entry)`` as the optimum of a small program.

    The measure is demand, so it is a lower bound on supply and must be read as
    one::

        minimise   tpm + rpm
        s.t.       tokens(W)  <= tpm * |W| / 60       every window W
                   requests(W) <= rpm * |W| / 60      every window W

    Every successful window of traffic is a witness that the endpoint served at
    least that much, so the programme's optimum is the smallest capacity that
    explains the log -- the tightest admissible lower bound, not an average. It
    has a closed form because the two resources have disjoint constraints: the
    optimum is the maximum observed rate over every window and every alignment,
    which is what this computes. Fixed minute buckets were the loose special
    case: a burst crossing a bucket boundary read as two calm minutes.

    Only successful calls count. A rate limit or a 5xx is the provider saying no,
    so including those rows would credit traffic that was never served. A name
    with fewer than ``min_minutes`` minutes of successful traffic is left out
    entirely: no answer is better than a guess the router will act on.
    """
    grouped: dict[str, list[tuple[float, int]]] = {}
    for entry in entries or ():
        if str(entry.get("status") or "").lower() not in SUCCESS:
            continue
        name = str(key(entry) or "")
        if not name:
            continue
        moment = _epoch(entry)
        if moment is None:
            continue
        grouped.setdefault(name, []).append((moment, _tokens(entry)))
    limits = {}
    for name, rows in grouped.items():
        rows.sort()
        times = [moment for moment, _ in rows]
        tokens = [float(count) for _, count in rows]
        ones = [1.0] * len(rows)
        minutes = {int(moment // window_seconds) for moment in times}
        if min_minutes and len(minutes) < min_minutes:
            continue
        rpm = 0.0
        tpm = 0.0
        for window in _windows():
            rpm = max(rpm, _peak(times, ones, window) * 60 / window)
            tpm = max(tpm, _peak(times, tokens, window) * 60 / window)
        limits[name] = {
            "rpm": max(1, int(round(rpm))),
            "tpm": max(1, int(round(tpm))),
            "minutes": len(minutes),
        }
    return limits


def observed_limits(entries, window_seconds: int = WINDOW_SECONDS,
                    min_minutes: int = MIN_MINUTES) -> dict[str, dict]:
    """``{model_group: {"rpm": n, "tpm": n, "minutes": n}}`` from real traffic.

    A group's figure is the sum over its deployments, so it describes the group
    and not any one deployment behind it; use ``observed_deployment_limits``
    before writing a value onto a deployment row.
    """
    return _observed(entries, lambda entry: entry.get("model_group"),
                     window_seconds, min_minutes)


def observed_deployment_limits(entries, window_seconds: int = WINDOW_SECONDS,
                               min_minutes: int = MIN_MINUTES) -> dict[str, dict]:
    """The same measurement keyed by deployment id.

    Spend rows name the deployment that served the call, so a group with two
    deployments that each answered fifty requests a minute yields fifty for each
    of them -- not the hundred the group total would claim.
    """
    return _observed(entries, lambda entry: entry.get("model_id"),
                     window_seconds, min_minutes)


def _is_router(row: dict) -> bool:
    """Whether this row is a complexity router rather than a deployment.

    A router group logs every request it dispatches, so its "rate" is the sum of
    its members and writing it back as a provider limit would cap the router at
    its own busiest minute for reasons the provider never stated.
    """
    from .tiers import ROUTERS

    params = row.get("litellm_params") or {}
    return (
        row.get("model_name") in ROUTERS
        or isinstance(params.get("complexity_router_config"), dict)
    )


def unknown(rows) -> dict[str, list[dict]]:
    """Deployments whose limits the registry does not state, by model group."""
    missing: dict[str, list[dict]] = {}
    for row in rows or ():
        info = row.get("model_info") or {}
        if info.get("tpm") is not None and info.get("rpm") is not None:
            continue
        if _is_router(row):
            continue
        name = row.get("model_name")
        if name and info.get("id"):
            missing.setdefault(name, []).append(row)
    return missing


def apply_limits(client, rows, limits: dict, apply: bool = False,
                 deployments: dict | None = None) -> dict:
    """Write the measured rate onto the deployment rows that state nothing.

    Two rules keep a measurement from becoming a false ceiling. Only the fields
    a deployment leaves unset are written: a stated ``tpm`` is the operator's
    claim and a measured value must not overwrite it. And a deployment is only
    given its *own* measurement: a group's figure is the sum over its members,
    so it is used alone when the group has a single deployment, or not at all.

    ``deployments`` maps a deployment id to its own ``{"rpm", "tpm"}``; it is
    the spend log's per-deployment reading. Preview runs list what they would
    write and patch nothing.
    """
    measured_here = deployments or {}
    # ``unknown`` lists only the deployments still missing a limit, so it cannot
    # say how large the group is: when one member is already rated, the other
    # would look like a lone deployment and be given the group's total.
    group_sizes: dict[str, int] = {}
    for row in rows or ():
        if _is_router(row):
            continue
        name = row.get("model_name")
        if name:
            group_sizes[name] = group_sizes.get(name, 0) + 1
    planned = []
    for name, members in sorted(unknown(rows).items()):
        group = limits.get(name) or {}
        items = []
        for row in members:
            info = row.get("model_info") or {}
            identifier = info.get("id")
            if not identifier:
                continue
            own = measured_here.get(identifier)
            # A multi-deployment group's total is nobody's rate.
            source = own if own is not None else (group if group_sizes.get(name) == 1 else {})
            fields = {}
            if info.get("rpm") is None and source.get("rpm"):
                fields["rpm"] = source["rpm"]
            if info.get("tpm") is None and source.get("tpm"):
                fields["tpm"] = source["tpm"]
            if fields:
                items.append({"id": identifier, "fields": fields})
        if items:
            planned.append({"model": name, "deployments": items})
    if not apply or not planned:
        return {"would_write": planned, "written": []}
    written, failed = [], []
    for item in planned:
        for deployment in item["deployments"]:
            identifier = deployment["id"]
            result = client.patch(
                f"/model/{identifier}/update",
                {"model_info": {"id": identifier, **deployment["fields"]}},
            )
            status = result.get("error_status") if isinstance(result, dict) else None
            if status is None:
                written.append({"model": item["model"], "id": identifier,
                                "fields": deployment["fields"]})
            else:
                failed.append({"model": item["model"], "id": identifier,
                               "detail": f"error_{status}"})
    return {"would_write": planned, "written": written, "failed": failed}
