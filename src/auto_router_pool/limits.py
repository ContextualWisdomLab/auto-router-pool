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

import math
from datetime import datetime, timezone
from typing import Any, cast

from . import policy

SUCCESS = ("success", "successful")


def __getattr__(name: str) -> int:
    """Keep the public limit names in sync with the current tick's policy."""
    fields = {
        "WINDOW_SECONDS": "capacity_bucket_seconds",
        "MIN_MINUTES": "capacity_min_minutes", "MIN_TURNS": "capacity_min_turns",
    }
    if name not in fields:
        raise AttributeError(name)
    return getattr(policy.current(), fields[name])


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


def _split_tokens(entry: dict) -> tuple[int, int]:
    """``(prompt, completion)`` as the provider billed them."""
    prompt = entry.get("prompt_tokens")
    completion = entry.get("completion_tokens")
    prompt = int(prompt) if isinstance(prompt, (int, float)) and not isinstance(prompt, bool) else 0
    completion = (
        int(completion)
        if isinstance(completion, (int, float)) and not isinstance(completion, bool)
        else 0
    )
    return max(0, prompt), max(0, completion)


def _tokens(entry: dict) -> int:
    """Read a nonnegative total token count, falling back to prompt plus completion counts."""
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
    return policy.current().capacity_windows_seconds


def _session(entry: dict) -> str:
    """Identity of one conversation, so a turn can be counted inside it.

    ``session_id`` is what the gateway records for a client conversation. A row
    without one is its own session: counting it as no session would divide the
    turns of an anonymous client by zero, and inventing a shared session would
    merge unrelated clients into one long conversation.
    """
    value = entry.get("session_id") or entry.get("request_id")
    return str(value) if value else ""


def _ttft_ms(entry: dict) -> float | None:
    """Time to first token, from the two timestamps the log carries."""
    start = _epoch(entry)
    first = _epoch({"startTime": entry.get("completionStartTime")})
    if start is None or first is None or first < start:
        return None
    return (first - start) * 1000


def _median(values: list[float]) -> float | None:
    """Return the middle observed value or the midpoint of the two middle values."""
    ordered = sorted(values)
    if not ordered:
        return None
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def _window_totals(times: list[float], amounts: list[float], window: float,
                   ends) -> list[float]:
    """Amount served by every sliding ``window`` that ends at ``ends``."""
    totals = []
    start = 0
    running = 0.0
    for end, moment in enumerate(times):
        running += amounts[end]
        while times[start] <= moment - window:
            running -= amounts[start]
            start += 1
        totals.append(running)
    return totals


def _capacity(times: list[float], tokens: list[float]) -> tuple[int, int] | None:
    """``(tpm, rpm)`` as the solution of one integer program.

    Every window the log recorded is a witness that the endpoint served at least
    what the client asked for, so the smallest capacity that explains all of
    them at once is::

        minimise   tpm / tokens_peak + rpm / turns_peak
        s.t.       turns(W)    <= rpm * |W| / 60     for every window W
                   tokens(W)   <= tpm * |W| / 60     for every window W
                   tpm, rpm  integer >= 1

    TPM and RPM are counts, so they are integer variables and the program is a
    MILP; a fractional rate is not a rate a provider would state. Every window
    of every length contributes its own inequality against the same two
    variables, so the rows are one simultaneous system rather than a maximum
    read off one window at a time.

    Each variable is divided by its own peak before it reaches the solver -- a
    positive scale cannot move the optimum, and it keeps a TPM of millions from
    swamping an RPM of tens. ``None`` when no solver is installed, so the caller
    can report that it has no answer instead of guessing one.
    """
    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
    except ImportError:  # pragma: no cover - exercised only without the extra
        return None
    if not times:
        return None
    tokens_peak = max(tokens) if tokens else 0.0
    if not tokens_peak:
        return None
    ones = [1.0] * len(times)
    rows: list[list[float]] = []
    rhs: list[float] = []
    turns_peak = 1.0
    for window in _windows():
        # ``scale`` is the window in minutes, so the bound is the rate a window
        # of this length demands: turns(W) / (|W|/60) <= rpm.
        scale = window / 60
        for total, count in zip(
            _window_totals(times, tokens, window, times),
            _window_totals(times, ones, window, times),
        ):
            # tokens(W) - tpm * |W| / 60 <= 0, and the same for the turns.
            rows.append([-scale, 0.0])
            rhs.append(-total)
            rows.append([0.0, -scale])
            rhs.append(-count)
            turns_peak = max(turns_peak, count)
    result = milp(
        c=np.asarray([1.0 / tokens_peak, 1.0 / turns_peak], dtype=float),
        constraints=LinearConstraint(
            np.asarray(rows, dtype=float), -np.inf, cast(Any, np.asarray(rhs, dtype=float))
        ),
        integrality=np.ones(2, dtype=int),
        bounds=Bounds(1.0, np.inf),
    )
    if not result.success:
        return None
    # A count rounded up is still the smallest integer that covers every window.
    import math

    tpm = max(1, math.ceil(float(result.x[0]) - 1e-9))
    rpm = max(1, math.ceil(float(result.x[1]) - 1e-9))
    return tpm, rpm


def _observed(entries, key, window_seconds: int | None, min_minutes: int | None) -> dict[str, dict]:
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

    ``window_seconds`` is the bucket that evidence is counted in for the
    ``min_minutes`` gate; it is not the capacity window. The program is solved
    over the fixed alignments in ``_windows()`` (60/120/300 s) so that a burst
    falling across a bucket boundary cannot lower the bound, which is why
    passing a different ``window_seconds`` cannot change the measured rate.
    """
    if window_seconds is None:
        window_seconds = policy.current().capacity_bucket_seconds
    if min_minutes is None:
        min_minutes = policy.current().capacity_min_minutes
    grouped: dict[str, list[tuple]] = {}
    for entry in entries or ():
        if str(entry.get("status") or "").lower() not in SUCCESS:
            continue
        name = str(key(entry) or "")
        if not name:
            continue
        moment = _epoch(entry)
        if moment is None:
            continue
        duration = entry.get("request_duration_ms")
        prompt, completion = _split_tokens(entry)
        grouped.setdefault(name, []).append((
            moment,
            _tokens(entry),
            _session(entry) or f"row:{len(grouped[name])}",
            _ttft_ms(entry),
            float(duration) if isinstance(duration, (int, float)) and duration > 0 else None,
            prompt,
            completion,
        ))
    limits = {}
    for name, rows in grouped.items():
        rows.sort(key=lambda row: row[0])
        times = [row[0] for row in rows]
        tokens = [float(row[1]) for row in rows]
        ones = [1.0] * len(rows)
        minutes = {int(moment // window_seconds) for moment in times}
        if min_minutes and len(minutes) < min_minutes:
            continue
        solved = _capacity(times, tokens)
        if solved is None:
            # No solver, so the program is evaluated in closed form: with two
            # independent resources the optimum is the largest rate any window
            # demands. It is the same answer, kept so a tick without scipy still
            # measures instead of silently writing nothing.
            rpm = max(
                max(_window_totals(times, ones, window, times) or [0.0]) * 60 / window
                for window in _windows()
            )
            tpm = max(
                max(_window_totals(times, tokens, window, times) or [0.0]) * 60 / window
                for window in _windows()
            )
            solved = (max(1, math.ceil(tpm)), max(1, math.ceil(rpm)))
        tpm, rpm = solved
        # The rate is a count of turns; the tokens are turns times tokens per
        # turn. Recording the factors keeps the figure checkable: a peak that
        # moved because the client sent longer turns is not a capacity change.
        turns = len(rows)
        sessions = len({row[2] for row in rows})
        limits[name] = {
            "rpm": rpm,
            "tpm": tpm,
            "minutes": len(minutes),
            "turns": turns,
            "sessions": sessions,
            "turns_per_session": round(turns / sessions, 3) if sessions else None,
            "tokens_per_turn": round(sum(tokens) / turns, 1) if turns else None,
            "ttft_ms": _median([row[3] for row in rows if row[3] is not None]),
            "response_ms": _median([row[4] for row in rows if row[4] is not None]),
            # The largest turn this deployment actually answered, split the way
            # the bill is: an endpoint proved it can take this much input and
            # return this much output. Both are measured facts, not limits, so
            # the pool uses them as tie-breaks (more room wins) and never as a
            # ceiling to write back.
            "in_tokens": max((row[5] for row in rows), default=0),
            "out_tokens": max((row[6] for row in rows), default=0),
            # The mean of each side per turn, which is what a run costs at this
            # traffic's mix: the pool prices candidates from it instead of a
            # written-down token profile. Both sides are kept separate so an
            # input-heavy and an output-heavy workload never share a weight.
            "in_per_turn": round(sum(row[5] for row in rows) / turns, 1) if turns else None,
            "out_per_turn": round(sum(row[6] for row in rows) / turns, 1) if turns else None,
        }
    return limits


def observed_limits(entries, window_seconds: int | None = None,
                    min_minutes: int | None = None) -> dict[str, dict]:
    """``{model_group: {"rpm": n, "tpm": n, "minutes": n}}`` from real traffic.

    A group's figure is the sum over its deployments, so it describes the group
    and not any one deployment behind it; use ``observed_deployment_limits``
    before writing a value onto a deployment row.
    """
    return _observed(entries, lambda entry: entry.get("model_group"),
                     window_seconds, min_minutes)


def observed_deployment_limits(entries, window_seconds: int | None = None,
                               min_minutes: int | None = None) -> dict[str, dict]:
    """The same measurement keyed by deployment id.

    Spend rows name the deployment that served the call, so a group with two
    deployments that each answered fifty requests a minute yields fifty for each
    of them -- not the hundred the group total would claim.
    """
    return _observed(entries, lambda entry: entry.get("model_id"),
                     window_seconds, min_minutes)


def log_mix(entries) -> dict | None:
    """Mean prompt and completion tokens per logged turn, in thousands.

    This is the pool-wide reading used when no per-group figure is available:
    it is still measured, just less specific. Rows with no billed tokens are
    not zero turns -- they are rows that say nothing about the mix, so they are
    skipped rather than counted as a free request.
    """
    inside = outside = turns = 0
    for entry in entries or ():
        if str(entry.get("status") or "").lower() not in SUCCESS:
            continue
        prompt, completion = _split_tokens(entry)
        if not prompt and not completion:
            continue
        inside += prompt
        outside += completion
        turns += 1
    if not turns:
        return None
    return {"in": inside / turns / 1000.0, "out": outside / turns / 1000.0}


def is_router(row: dict) -> bool:
    """Whether this row is a complexity router rather than a deployment.

    A router group logs every request it dispatches, so its "rate" is the sum of
    its members and writing it back as a provider limit would cap the router at
    its own busiest minute for reasons the provider never stated.
    """
    from .tiers import ROUTERS

    if not isinstance(row, dict):
        return False
    params = row.get("litellm_params") or {}
    if not isinstance(params, dict):
        # A malformed parameter field carries no router configuration to
        # judge structurally; only then does a known router label decide.
        # A well-formed deployment that merely shares a router name is a
        # deployment (ADR 0018: detect router rows structurally).
        return row.get("model_name") in ROUTERS
    model = str(params.get("model") or "")
    return (
        isinstance(params.get("complexity_router_config"), dict)
        or model.startswith("auto_router/")
    )


def router_names(rows) -> set[str]:
    """Public group names of complexity routers declared in ``rows``."""
    return {
        str(row["model_name"])
        for row in (rows or ())
        if isinstance(row, dict) and is_router(row) and row.get("model_name")
    }


def _allowance_key(row: dict) -> tuple[str, str]:
    """Which provider allowance a deployment draws on.

    Two deployments that send the same upstream model through the same
    credential (or, without a named credential, the same endpoint) share one
    key-level rate limit, so their stated rates are the same allowance written
    twice, not two allowances. Different credentials or different upstream
    models are separate allowances. If neither identifier exists, do not
    deduplicate unrelated deployments of the same upstream model.
    """
    params = row.get("litellm_params") or {}
    credential = str(
        params.get("litellm_credential_name") or params.get("api_base") or ""
    )
    if not credential:
        identity = (row.get("model_info") or {}).get("id")
        if identity:
            return "", str(identity)
    return credential, str(params.get("model") or row.get("model_name") or "")


def capacity_measured(fact) -> bool:
    """Require a finite sample count before treating logged throughput as capacity."""
    if not isinstance(fact, dict) or not (fact.get("tpm") or fact.get("rpm")):
        return False
    turns = fact.get("turns")
    return (
        type(turns) in (int, float) and math.isfinite(turns)
        and turns >= policy.current().capacity_min_turns
    )


def _rate(value) -> float:
    """A rate must be finite and positive to prove any capacity."""
    if type(value) in (int, float) and math.isfinite(value) and value > 0:
        return float(value)
    return 0.0


def _group_residual(bounds: list[tuple[set, float]]) -> float:
    """Minimum extra capacity proving all residual group readings simultaneously.

    Minimise sum(x[k]) over nonnegative integer allowance increments subject
    to sum(x[k] for k in group) >= residual[group]. Independent groups add
    directly. Shared keys require a joint solve, not a sum of overlapping logs.
    """
    if not bounds:
        return 0.0
    keys = sorted(set().union(*(group for group, _ in bounds)))
    if len(keys) == sum(len(group) for group, _ in bounds):
        return sum(amount for _, amount in bounds)
    from .optimize import _solver

    solver = _solver()
    if solver is None:
        raise RuntimeError("capacity_solver_failed:shared_allowances")
    milp, _, LinearConstraint = solver
    result = milp(
        c=[1.0] * len(keys), integrality=1,
        constraints=LinearConstraint(
            [[int(key in group) for key in keys] for group, _ in bounds],
            [amount for _, amount in bounds], math.inf,
        ),
    )
    if not result.success or result.fun is None:
        raise RuntimeError("capacity_solver_failed:shared_allowances")
    return round(result.fun)


def usable_capacity(rows, groups, headroom: float | None = None, *,
                    measured: dict | None = None, deployments: dict | None = None) -> dict:
    """Total RPM and TPM a router can plan on over the groups it dispatches to.

    Each live allowance contributes its largest proven rate once. For an
    individual deployment take the smaller positive ceiling from model_info
    and litellm_params, raised only by its own measured lower bound. An
    all-live group's measured throughput is also a lower bound on the *sum*
    of its allowances; never copy that total to siblings or transfer a blocked
    deployment's throughput to a survivor. A group measurement alone cannot
    identify which of several allowances served the traffic, so their individual
    rows remain unmeasured. These figures never set registry limits.
    ``headroom`` (``policy.capacity_headroom``) scales the total and rounds
    down, because a planning figure above a proven rate is a self-inflicted 429.
    """
    headroom = policy.current().capacity_headroom if headroom is None else float(headroom)
    wanted = set(groups or ())
    best: dict[tuple[str, str], dict[str, float]] = {}
    unmeasured: list[str] = []
    blocked: list[str] = []
    held_groups = set()
    by_group: dict[str, set[tuple[str, str]]] = {}
    live = []
    for row in rows or ():
        if not isinstance(row, dict) or row.get("model_name") not in wanted or is_router(row):
            continue
        name = row["model_name"]
        info = row.get("model_info") or {}
        params = row.get("litellm_params") or {}
        identity = str(info.get("id") or name)
        if info.get("blocked") or params.get("blocked"):
            blocked.append(identity)
            held_groups.add(name)
            continue
        key = _allowance_key(row)
        by_group.setdefault(name, set()).add(key)
        live.append((name, identity, key, info, params))

    groups_measured = {
        name: fact for name in by_group if name not in held_groups
        and capacity_measured(fact := (measured or {}).get(name))
    }
    for name, identity, key, info, params in live:
        own = (deployments or {}).get(identity, {}) if info.get("id") else {}
        if not capacity_measured(own):
            own = {}
        group = groups_measured.get(name, {}) if len(by_group[name]) == 1 else {}
        rated = False
        for field in ("rpm", "tpm"):
            stated = (_rate(info.get(field)), _rate(params.get(field)))
            rate = max(
                min((value for value in stated if value), default=0.0),
                _rate(own.get(field)), _rate(group.get(field)),
            )
            if rate:
                rated = True
                slot = best.setdefault(key, {"rpm": 0.0, "tpm": 0.0})
                slot[field] = max(slot[field], rate)
        if not rated:
            unmeasured.append(identity)

    total = {}
    for field in ("rpm", "tpm"):
        residuals = []
        for name, fact in groups_measured.items():
            keys = by_group[name]
            known = sum(best.get(key, {}).get(field, 0.0) for key in keys)
            observed = _rate(fact.get(field))
            if observed > known:
                residuals.append((keys, observed - known))
        total[field] = sum(slot[field] for slot in best.values()) + _group_residual(residuals)
    return {
        "rpm": int(math.floor(total["rpm"] * headroom)),
        "tpm": int(math.floor(total["tpm"] * headroom)),
        "allowances": len(best),
        "blocked": sorted(blocked),
        "unmeasured": sorted(unmeasured),
        "headroom": headroom,
    }


def unknown(rows, include_stated: bool = False) -> dict[str, list[dict]]:
    """Deployments whose limits the registry does not state, by model group.

    ``include_stated`` also lists the rows that carry a stated value. A stated
    TPM/RPM is a key policy -- an allowance the provider enforces uniformly --
    while the measured figure is what this deployment actually served, and the
    measurement is the one the pool routes on. The flag is how a caller asks for
    the measured value to replace the policy value instead of only filling the
    blank rows.
    """
    missing: dict[str, list[dict]] = {}
    for row in rows or ():
        info = row.get("model_info") or {}
        if not include_stated and info.get("tpm") is not None and info.get("rpm") is not None:
            continue
        if is_router(row):
            continue
        name = row.get("model_name")
        if name and info.get("id"):
            missing.setdefault(name, []).append(row)
    return missing


def apply_limits(client, rows, limits: dict, apply: bool = False,
                 deployments: dict | None = None,
                 measured_wins: bool = False) -> dict:
    """Raise stale stated ``model_info`` ceilings without capping uncapped rows.

    LiteLLM enforces ``model_info.rpm`` and ``model_info.tpm`` as hard pre-call
    rate-limit ceilings (``lowest_latency.py`` filters out any deployment when
    ``item_tpm + input_tokens > _deployment_tpm`` or ``item_rpm + 1 > _deployment_rpm``),
    and ``PATCH /model/{id}/update`` cannot delete a key once written (ADR 0017).

    Observed spend-log throughput is a *lower* bound on true provider capacity.
    Writing a quiet-hour lower bound onto an uncapped deployment (``stated is None``)
    creates a permanent one-way ratchet that strangles the deployment and prevents
    future traffic from ever proving a higher rate. Therefore ``apply_limits``
    never invents a new cap on an uncapped field; it only raises an already-stated
    ceiling when ``measured_wins=True`` and that deployment's own served traffic
    (per-deployment measurement, or group total for a single-deployment group)
    strictly exceeds it. Multi-deployment group totals are never split into
    ``group_share`` estimates to raise an unmeasured sibling's stated ceiling.

    ``deployments`` maps a deployment id to its own ``{"rpm", "tpm"}``; it is
    the spend log's per-deployment reading. Preview runs list what they would
    write and patch nothing.
    """
    measured_here = deployments or {}
    group_sizes: dict[str, int] = {}
    for row in rows or ():
        if is_router(row):
            continue
        name = row.get("model_name")
        if name:
            group_sizes[name] = group_sizes.get(name, 0) + 1
    planned = []
    for name, members in sorted(unknown(rows, include_stated=measured_wins).items()):
        group = limits.get(name) or {}
        size = group_sizes.get(name) or 1
        items = []
        for row in members:
            info = row.get("model_info") or {}
            identifier = info.get("id")
            if not identifier:
                continue
            own = measured_here.get(identifier)
            if own is not None:
                source, basis = own, "measured"
            elif size == 1:
                # One deployment *is* the group, so the total is its own rate.
                source, basis = group, "measured"
            else:
                # Multi-deployment group totals do not prove which deployment
                # served the traffic; never raise a member's stated ceiling
                # from a group-level split without per-deployment evidence.
                continue
            fields, previous = {}, {}
            # A rate without a finite, sufficiently large sample is evidence of
            # use, not of capacity. Apply the same gate as the role and tier solves.
            if not capacity_measured(source):
                continue
            for field in ("rpm", "tpm"):
                measured = source.get(field)
                stated = info.get(field)
                if not measured:
                    continue
                # Never introduce a hard LiteLLM ceiling on an uncapped field
                # from a lower-bound traffic observation (ADR 0019). Only raise
                # an already-stated ceiling that served traffic proved stale.
                if stated is None or not measured_wins:
                    continue
                target = max(measured, stated)
                if target == stated:
                    continue
                fields[field] = target
                previous[field] = stated
            if fields:
                items.append({"id": identifier, "fields": fields,
                              "previous": previous, "basis": basis})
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
