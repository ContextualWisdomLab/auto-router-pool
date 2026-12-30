"""CLIProxyAPI rate-limit episodes: when they start, when they should end, and whether they did.

CLIProxyAPI pools several upstream accounts behind the shared LiteLLM
credential ``cliproxyapi-shared``. When every account for one upstream model is
throttled it answers ``429`` with ``{"error": {"code": "model_cooldown",
"reset_seconds": N, "reset_time": "47h36m54s", "last_upstream_error": ...}}``
and a ``Retry-After`` header (observed live on 2026-12-20). LiteLLM's health
report keeps only the message text, so the announced reset is read from the
proxy directly.

Each CLIProxyAPI deployment that is rate limited -- blocked in the registry, or
held in LiteLLM's cooldown -- gets one *episode* record in
``cliproxy-rate-limit-state.json``: when the limit was first seen, the reset
the proxy announced, and every probe since (the newest
``RateLimitPolicy.history`` are kept, with a total count). An episode is
``not_recovering`` when

* a reset was announced, that time plus ``grace_seconds`` has passed, and the
  latest probe still answers a rate limit; or
* no reset was ever announced and the deployment has been rate limited longer
  than ``unannounced_bound_seconds``.

A ``402``/credit answer, a ``5xx`` and an unreadable answer are recorded as
their own states and never count as a rate limit that failed to clear. Rows on
any other credential -- including ``hosted_vllm`` routes whose ``Too Many
Requests`` text is an ordinary throttle (PR #113) -- are out of scope.

Routing effect: the watcher never writes to the registry. A not-recovering
deployment is compiled as unavailable by the plan (``unavailable_ids``), next
to LiteLLM's own cooldown ids, so its group leaves the tiers while it has no
other live deployment. It is re-probed on an exponential backoff, never
deleted, and the episode ends on the first probe that answers. Lifting a
registry block is left to the existing recovery sweeps, which do not read this
file, so the state can never hold a block in place.
"""

from __future__ import annotations

import http.client
import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Set as AbstractSet
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import ClassVar

from . import jsonstore
from .client import budget_exceeded, failure_cause, rate_limited
from .quarantine import (
    CLIPROXY_COOLDOWN_RESET_MIN_INTERVAL,
    CLIPROXY_CREDENTIAL,
    CLIPROXY_UNAVAILABLE_RETRY_SECONDS,
    _parse_health,
    _upstream_quota_available,
    health_many,
)

STATE_FILE = "cliproxy-rate-limit-episodes-v2.json"
LEGACY_STATE_FILE = "cliproxy-rate-limit-state.json"
STATE_VERSION = 2

# Health verdicts that make a blocked deployment worth one direct question.
LIMIT_VERDICTS = frozenset({"rate_limited", "model_cooldown"})

# Recommended action per episode state; a code, so a log reader can match it.
ACTIONS = {
    "cooling": "wait_for_announced_reset",
    "not_recovering": "inspect_cliproxy_credentials",
    "budget_exhausted": "handled_by_budget_sweep",
    "upstream_error": "investigate_upstream_error",
    "unmeasured": "retry_probe",
}


@dataclass(frozen=True)
class RateLimitPolicy:
    """Configurable bounds of the watcher; every default reuses an existing policy value.

    ``grace_seconds`` (``AUTO_POOL_RATE_LIMIT_GRACE_SECONDS``, default 60): slack
    after an announced reset before a rate limit counts as not recovering.
    ``unannounced_bound_seconds`` (``AUTO_POOL_RATE_LIMIT_UNANNOUNCED_SECONDS``,
    default ``CLIPROXY_UNAVAILABLE_RETRY_SECONDS`` = 6 h): how long a limit
    without any announced reset may last. ``backoff_base_seconds``
    (``AUTO_POOL_RATE_LIMIT_BACKOFF_BASE_SECONDS``, default
    ``CLIPROXY_COOLDOWN_RESET_MIN_INTERVAL`` = 600 s) and
    ``backoff_max_seconds`` (``AUTO_POOL_RATE_LIMIT_BACKOFF_MAX_SECONDS``,
    default 6 h): the re-probe delay doubles from the base up to the cap.
    ``history`` (``AUTO_POOL_RATE_LIMIT_PROBE_HISTORY``, default 20): probes
    kept per episode; ``probe_count`` still counts all of them.
    """

    grace_seconds: float = 60.0
    unannounced_bound_seconds: float = float(CLIPROXY_UNAVAILABLE_RETRY_SECONDS)
    backoff_base_seconds: float = float(CLIPROXY_COOLDOWN_RESET_MIN_INTERVAL)
    backoff_max_seconds: float = float(CLIPROXY_UNAVAILABLE_RETRY_SECONDS)
    history: int = 20

    ENV: ClassVar[dict[str, str]] = {
        "grace_seconds": "AUTO_POOL_RATE_LIMIT_GRACE_SECONDS",
        "unannounced_bound_seconds": "AUTO_POOL_RATE_LIMIT_UNANNOUNCED_SECONDS",
        "backoff_base_seconds": "AUTO_POOL_RATE_LIMIT_BACKOFF_BASE_SECONDS",
        "backoff_max_seconds": "AUTO_POOL_RATE_LIMIT_BACKOFF_MAX_SECONDS",
        "history": "AUTO_POOL_RATE_LIMIT_PROBE_HISTORY",
    }

    def __post_init__(self):
        """Reject a policy that would flag instantly or never back off."""
        for name in ("grace_seconds", "unannounced_bound_seconds",
                     "backoff_base_seconds", "backoff_max_seconds"):
            # NaN passes every ordered comparison below as False, so a bound
            # of NaN would never fire; infinity would never fire either.
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.grace_seconds < 0:
            raise ValueError("grace_seconds must be >= 0")
        if self.unannounced_bound_seconds <= 0:
            raise ValueError("unannounced_bound_seconds must be > 0")
        if self.backoff_base_seconds <= 0:
            raise ValueError("backoff_base_seconds must be > 0")
        if self.backoff_max_seconds < self.backoff_base_seconds:
            raise ValueError("backoff_max_seconds must be >= backoff_base_seconds")
        if self.history < 1:
            raise ValueError("history must be >= 1")

    @classmethod
    def from_env(cls, environ=None) -> RateLimitPolicy:
        """Read overrides from the environment; an unparsable value is an error."""
        source = os.environ if environ is None else environ
        values = {}
        for name, variable in cls.ENV.items():
            raw = str(source.get(variable) or "").strip()
            if not raw:
                continue
            try:
                values[name] = int(raw) if name == "history" else float(raw)
            except ValueError:
                raise ValueError(f"{variable} is not a number: {raw!r}") from None
        return cls(**values)

    def backoff(self, failures: int) -> float:
        """Re-probe delay after ``failures`` consecutive unanswered probes (>= 1)."""
        # The exponent is clamped so a very long episode cannot overflow a float.
        exponent = min(max(0, int(failures) - 1), 64)
        return min(self.backoff_base_seconds * 2.0 ** exponent, self.backoff_max_seconds)

    def report(self) -> dict:
        """The policy as plain data, so a report says which bounds judged it."""
        return {key: value for key, value in asdict(self).items()}


def _num(value) -> float | None:
    """A finite float, or ``None`` for anything else (including booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        # An integer beyond the float range is as unusable as infinity.
        return None
    return number if math.isfinite(number) else None


def _iso(ts: float | None) -> str | None:
    """UTC ISO time of a timestamp, or ``None``."""
    if ts is None or not math.isfinite(ts):
        return None
    try:
        return datetime.fromtimestamp(ts, timezone.utc).isoformat()
    except (OverflowError, OSError, ValueError):
        return None


# The address part is optional so a long word without ``@`` is consumed in one
# match; requiring it would rescan every suffix of the word (quadratic).
_EMAIL = re.compile(r"[\w.+-]+(@[\w-]+(?:\.[\w-]+)+)?")
_TOKEN = re.compile(r"\b[A-Za-z0-9_\-]{32,}\b")


def redact(text) -> str:
    """Drop account e-mails and token-shaped strings from a diagnostic snippet."""
    text = _EMAIL.sub(lambda match: "<account>" if match.group(1) else match.group(), str(text or ""))
    return _TOKEN.sub("<redacted>", text)[:240]


def duration_seconds(value) -> float | None:
    """Seconds from a CLIProxyAPI reset duration such as ``51h4m13s`` or a number."""
    number = _num(value)
    if number is not None:
        return max(0.0, number)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        # A number that is not finite or beyond the float range: its digits
        # must not be re-read as text, which would turn them into infinity.
        return None
    text = str(value or "").strip().lower()
    if not text:
        return None
    if re.fullmatch(r"\d+(?:\.\d+)?", text):
        seconds = float(text)
    else:
        parts = re.findall(r"(\d+(?:\.\d+)?)\s*([hms])", text)
        if not parts:
            return None
        seconds = sum(float(number) * {"h": 3600.0, "m": 60.0, "s": 1.0}[unit] for number, unit in parts)
    # A text of hundreds of digits parses to infinity, which is no duration.
    return seconds if math.isfinite(seconds) else None


def classify_response(status, body, headers=None) -> dict:
    """Classify one direct CLIProxyAPI answer and read the reset it announces.

    ``state`` is ``ok`` (200), ``budget`` (402, or credit/budget wording
    without a 429 or ``model_cooldown``), ``cooldown`` (429, ``model_cooldown``
    or throttle wording), ``server_error`` (5xx) or ``error``. A 5xx is never
    read as a rate limit from its text alone; only the proxy's own
    ``model_cooldown`` code makes it one.
    """
    text = body.decode("utf-8", "replace") if isinstance(body, (bytes, bytearray)) else str(body or "")
    try:
        payload = json.loads(text) if text else {}
    except ValueError:
        payload = {}
    error = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(error, dict):
        error = {}
    code = str(error.get("code") or "").lower()
    message = str(error.get("message") or "").lower()
    reading = {"status": status, "detail": redact(message)}
    if status == 200:
        return {**reading, "state": "ok"}
    explicit = status == 429 or code == "model_cooldown"
    if status == 402 or not explicit and (
        failure_cause(status, message) == "credits_exhausted" or budget_exceeded(message)
    ):
        return {**reading, "state": "budget"}
    server = isinstance(status, int) and status >= 500
    throttle = rate_limited(message, numeric=False) or "too many requests" in message
    if explicit or (throttle and not server):
        lower_headers = {str(key).lower(): value for key, value in dict(headers or {}).items()}
        reset, source = None, None
        for source, raw in (
            ("reset_seconds", error.get("reset_seconds")),
            ("retry-after", lower_headers.get("retry-after")),
            ("reset_time", error.get("reset_time")),
        ):
            reset = duration_seconds(raw)
            if reset is not None:
                break
        return {
            **reading,
            "state": "cooldown",
            "reset_seconds": reset,
            "reset_source": source if reset is not None else None,
            "last_upstream_error": redact(error.get("last_upstream_error")) or None,
        }
    return {**reading, "state": "server_error" if server else "error"}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect, so a 3xx surfaces as an ``HTTPError``.

    urllib would copy ``Authorization`` to the new host, and would turn the
    POST into a GET whose 200 is no evidence that the model answered.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        """Never build a follow-up request."""
        return None


def probe_cliproxy(base: str, api_key: str, model: str, *, timeout: float = 10.0, opener=None) -> dict:
    """Ask CLIProxyAPI directly for one upstream model with a one-token chat turn.

    The proxy's own answer carries ``Retry-After`` and ``reset_seconds``, which
    LiteLLM's health text drops. ``host.docker.internal`` is the gateway
    container's name for the host listener; a host process uses loopback.
    """
    root = str(base or "").strip().rstrip("/")
    if not root:
        return {"state": "unavailable", "detail": "cliproxy_base_missing"}
    parsed = urllib.parse.urlsplit(root)
    if parsed.hostname == "host.docker.internal":
        netloc = "127.0.0.1" + ((":" + str(parsed.port)) if parsed.port else "")
        root = urllib.parse.urlunsplit((parsed.scheme or "http", netloc, parsed.path, "", ""))
    url = (root if root.endswith("/v1") else root + "/v1") + "/chat/completions"
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 1,
        "stream": False,
    }).encode()
    request = urllib.request.Request(
        url, data=payload, method="POST",
        headers={"Authorization": "Bearer " + str(api_key or ""), "Content-Type": "application/json"},
    )
    open_fn = opener or urllib.request.build_opener(_NoRedirect).open
    try:
        with open_fn(request, timeout=timeout) as response:
            return classify_response(
                getattr(response, "status", 200), response.read(), getattr(response, "headers", {})
            )
    except urllib.error.HTTPError as error:
        try:
            body = error.read()
        except (OSError, http.client.HTTPException):
            # A body cut short (IncompleteRead) is not an OSError; the status
            # line and headers already received still classify the answer.
            body = b""
        finally:
            error.close()
        return classify_response(error.code, body, error.headers or {})
    except (OSError, urllib.error.URLError, TimeoutError, http.client.HTTPException) as error:
        return {"state": "unreachable", "detail": redact(error)[:160]}


# --------------------------------------------------------------------------- #
# Episode state machine (pure; the clock is an argument).


def _new_episode(identity: dict, now: float) -> dict:
    """An empty record for a rate limit first seen at ``now``."""
    return {
        **identity,
        "started_at": now,
        "announced_reset_at": None,
        "latest_announced_reset_at": None,
        "reset_observed_at": None,
        "latest_reset_observed_at": None,
        "reset_source": None,
        "last_upstream_error": None,
        "probes": [],
        "probe_count": 0,
        "failed_probes": 0,
        "backoff_seconds": 0.0,
        "next_probe_at": now,
        "state": "cooling",
        "availability_held": True,
        "reason": None,
        "overdue_seconds": None,
    }


def assess(record: dict, kind: str, now: float, policy: RateLimitPolicy) -> tuple[str, str, float | None]:
    """State, reason and overdue seconds of an episode after a probe of ``kind`` at ``now``."""
    if kind == "budget":
        return "budget_exhausted", "credential_budget_exhausted", None
    if kind == "server_error":
        return "upstream_error", "upstream_5xx", None
    if kind != "cooldown":
        return "unmeasured", kind, None
    announced = _num(record.get("announced_reset_at"))
    if announced is not None:
        overdue = now - (announced + policy.grace_seconds)
        if overdue > 0:
            return "not_recovering", "announced_reset_passed_still_limited", overdue
        return "cooling", "waiting_for_announced_reset", None
    limited_for = now - float(record["started_at"])
    if limited_for > policy.unannounced_bound_seconds:
        return (
            "not_recovering", "no_reset_announced_bound_exceeded",
            limited_for - policy.unannounced_bound_seconds,
        )
    return "cooling", "no_reset_announced", None


def observe(record: dict | None, reading: dict, now: float, policy: RateLimitPolicy,
            identity: dict) -> dict | None:
    """Fold one probe into an episode; ``None`` means there is no episode (any more).

    An answering probe ends the episode at once. A non-rate-limit answer never
    starts one. Every other probe is appended, the earliest announced reset is
    kept (a later, longer announcement does not move the deadline), and the next
    probe is scheduled ``policy.backoff(failures)`` ahead -- or at the detection
    deadline when that comes first, whatever this probe answered, so neither
    backoff nor an intervening 402/5xx delays the verdict.
    """
    kind = str((reading or {}).get("state") or "unmeasured")
    if kind == "ok":
        return None
    if record is None:
        if kind != "cooldown":
            return None
        record = _new_episode(identity, now)
    record = {**record, **identity}
    probe = {"at": now, "kind": kind, "status": (reading or {}).get("status")}
    if kind == "cooldown":
        reset = _num(reading.get("reset_seconds"))
        probe["reset_seconds"] = reset
        if reset is not None:
            announced = now + max(0.0, reset)
            record["latest_announced_reset_at"] = announced
            record["latest_reset_observed_at"] = now
            current = _num(record.get("announced_reset_at"))
            if current is None or announced < current:
                record["announced_reset_at"] = announced
                record["reset_source"] = reading.get("reset_source")
                record["reset_observed_at"] = now
        if reading.get("last_upstream_error"):
            record["last_upstream_error"] = reading["last_upstream_error"]
    record["probes"] = (list(record.get("probes") or []) + [probe])[-policy.history:]
    record["probe_count"] = int(record.get("probe_count") or 0) + 1
    record["failed_probes"] = int(record.get("failed_probes") or 0) + 1
    state, reason, overdue = assess(record, kind, now, policy)
    # Once a cooldown has appeared, no non-200 response proves recovery. Keep
    # the routing exclusion across intervening 402/5xx/unmeasured probes until
    # a successful direct answer removes the episode.
    record["availability_held"] = bool(record.get("availability_held")) or kind == "cooldown"
    record.update(state=state, reason=reason, overdue_seconds=overdue)
    backoff = max(policy.backoff(record["failed_probes"]), _num(record.get("backoff_seconds")) or 0.0)
    record["backoff_seconds"] = backoff
    next_at = now + backoff
    deadline = detection_deadline(record, policy)
    # A probe exactly at the deadline still reads ``cooling`` (overdue is not
    # yet positive), so the cap must include equality: otherwise backoff would
    # push the next probe past the moment the verdict becomes due. It holds for
    # every state: a 5xx in between must not postpone the check either.
    if deadline is not None and deadline >= now:
        next_at = min(next_at, deadline)
    record["next_probe_at"] = next_at
    return record


def detection_deadline(record: dict, policy: RateLimitPolicy) -> float | None:
    """The moment after which a still-limited probe means ``not_recovering``."""
    announced = _num(record.get("announced_reset_at"))
    if announced is not None:
        return announced + policy.grace_seconds
    started = _num(record.get("started_at"))
    return None if started is None else started + policy.unannounced_bound_seconds


def due(record: dict | None, now: float) -> bool:
    """Whether an episode's backoff allows a probe at ``now`` (no record: always)."""
    if record is None:
        return True
    next_at = _num(record.get("next_probe_at"))
    return next_at is None or now >= next_at


# --------------------------------------------------------------------------- #
# Persistence.


def _valid(record) -> bool:
    """A stored record usable as an episode: it knows its deployment and start."""
    return (
        isinstance(record, dict)
        and isinstance(record.get("deployment"), str)
        and _num(record.get("started_at")) is not None
    )


def load_state(path: Path | None) -> dict[str, dict]:
    """Episodes keyed by deployment id; a v1 per-upstream file is migrated.

    V2 deliberately uses a separate filename so rollback to an older writer
    cannot overwrite the v2 episode document. If v2 is absent, version 1 (ADR
    0016) is read from ``LEGACY_STATE_FILE`` and migrated with original start
    times. Missing files mean an empty state; unreadable existing files fail
    closed with ``state_read_failed`` rather than silently admitting capacity.
    """
    if path is None:
        return {}
    stored = jsonstore.read(path, None)
    if stored is None and not Path(path).exists():
        if Path(path).name == STATE_FILE:
            # An existing but unreadable legacy file must not read as empty: the
            # next save would create a v2 file that hides its history for good.
            legacy_path = Path(path).with_name(LEGACY_STATE_FILE)
            stored = jsonstore.read(legacy_path, None if legacy_path.exists() else {})
            if stored is None:
                raise ValueError("state_read_failed")
        else:
            return {}
    elif stored is None:
        raise ValueError("state_read_failed")
    if not isinstance(stored, dict):
        raise ValueError("state_read_failed")
    episodes = stored.get("deployments")
    if isinstance(episodes, dict):
        return {key: value for key, value in episodes.items() if _valid(value) and value["deployment"] == key}
    if stored.get("version") == STATE_VERSION:
        raise ValueError("state_read_failed")
    migrated: dict[str, dict] = {}
    legacy = stored.get("models")
    for upstream, entry in (legacy.items() if isinstance(legacy, dict) else ()):
        if not isinstance(entry, dict):
            continue
        started = _num(entry.get("first_seen"))
        last = _num(entry.get("last_seen"))
        if started is None or last is None:
            continue
        expected = _num(entry.get("expected_release"))
        for deployment in entry.get("deployments") or ():
            if not isinstance(deployment, str):
                continue
            record = _new_episode({
                "deployment": deployment, "model": None,
                "upstream": str(upstream), "credential": None,
                # The v1 record does not say whether the deployment was
                # registry-blocked or only in LiteLLM's cooldown, so it gets
                # the neutral scope instead of an inferred ``blocked``.
                "scope": "cooldown",
            }, started)
            record.update(
                announced_reset_at=expected,
                latest_announced_reset_at=expected,
                reset_source="reset_seconds" if expected is not None else None,
                probes=[{"at": last, "kind": "cooldown", "status": 429,
                         "reset_seconds": _num(entry.get("reset_seconds"))}],
                probe_count=1, failed_probes=1, next_probe_at=last,
            )
            migrated[deployment] = record
    return migrated


def save_state(path: Path, episodes: dict[str, dict], now: float) -> bool:
    """Write v2 episodes and an opaque ID inventory atomically for fail-closed reads.

    The authoritative v2 document must win: success is only reported when the
    episode file itself was replaced, never when only the ID index saved.
    """
    previous = jsonstore.read(path, {})
    if not isinstance(previous, dict) or not previous:
        previous = jsonstore.read(path.with_name(LEGACY_STATE_FILE), {})
    payload = {
        "version": STATE_VERSION,
        "updated_at": _iso(now),
        "deployments": episodes,
    }
    # The newest reset-throttle timestamp must survive across both files, or a
    # stale v1 value would weaken the shared proxy's re-reset limit.
    throttle = [
        _num(source.get("last_reset_at"))
        for source in (previous, jsonstore.read(path.with_name(LEGACY_STATE_FILE), {}))
        if isinstance(source, dict)
    ]
    throttle = [value for value in throttle if value is not None]
    if throttle:
        payload["last_reset_at"] = max(throttle)
    written = jsonstore.write_atomic(path, payload)
    jsonstore.write_atomic(
        path.with_name("cliproxy-rate-limit-episode-index.json"),
        {"version": STATE_VERSION, "deployments": sorted(episodes)},
    )
    return written


# --------------------------------------------------------------------------- #
# Reporting.


def entry(record: dict, now: float, *, probed: bool) -> dict:
    """The report view of one episode: age, announced reset, last probe, action."""
    started = float(record["started_at"])
    probes = record.get("probes") or []
    last = probes[-1] if probes else None
    state = str(record.get("state") or "cooling")
    return {
        "deployment": record["deployment"],
        "model": record.get("model"),
        "upstream": record.get("upstream"),
        "credential": record.get("credential"),
        "scope": record.get("scope", "blocked"),
        "blocked_by": record.get("blocked_by") or [],
        "state": state,
        "availability_held": record.get("availability_held") is True,
        "reason": record.get("reason"),
        "started_at": _iso(started),
        "age_seconds": round(max(0.0, now - started), 1),
        "announced_reset_at": _iso(_num(record.get("announced_reset_at"))),
        "latest_announced_reset_at": _iso(_num(record.get("latest_announced_reset_at"))),
        "reset_observed_at": _iso(_num(record.get("reset_observed_at"))),
        "latest_reset_observed_at": _iso(_num(record.get("latest_reset_observed_at"))),
        "reset_source": record.get("reset_source"),
        "overdue_seconds": record.get("overdue_seconds"),
        "last_probe": None if last is None else {
            "at": _iso(_num(last.get("at"))), "kind": last.get("kind"),
            "status": last.get("status"), "reset_seconds": last.get("reset_seconds"),
        },
        "last_upstream_error": record.get("last_upstream_error"),
        "upstream_quota": record.get("upstream_quota"),
        "probe_count": record.get("probe_count", 0),
        "backoff_seconds": record.get("backoff_seconds"),
        "next_probe_at": _iso(_num(record.get("next_probe_at"))),
        "probed_this_run": probed,
        "recommended_action": ACTIONS.get(state, "retry_probe"),
    }


def _empty_report(policy: RateLimitPolicy, path: Path | None) -> dict:
    """The report skeleton shared by the watcher and the read-only snapshot."""
    return {
        "policy": policy.report(),
        "state_file": str(path) if path is not None else None,
        "checked_groups": 0,
        "probed_upstreams": 0,
        "deferred": 0,
        "cooling": [], "not_recovering": [], "other": [], "cleared": [],
    }


def _file(report: dict, item: dict) -> None:
    """Put one episode view in the list its state belongs to."""
    if item["state"] == "cooling":
        report["cooling"].append(item)
    elif item["state"] == "not_recovering":
        report["not_recovering"].append(item)
    else:
        report["other"].append(item)


def _finish(report: dict) -> dict:
    """Add the counts a log reader checks first."""
    report["cooling_count"] = len(report["cooling"])
    report["not_recovering_count"] = len(report["not_recovering"])
    report["stuck"] = report["not_recovering"]
    report["stuck_count"] = report["not_recovering_count"]
    return report


def snapshot(home: Path, *, now: float | None = None, policy: RateLimitPolicy | None = None) -> dict:
    """The stored episodes as a report, without probing anything (health output).

    A missing v2 and legacy file is an empty state. An unreadable file reports a
    hard error; it is never silently converted to an empty availability set.
    """
    now_ts = time.time() if now is None else float(now)
    policy = policy or RateLimitPolicy.from_env()
    path = Path(home) / STATE_FILE
    report = _empty_report(policy, path)
    try:
        episodes = load_state(path)
    except ValueError:
        report["state_readable"] = False
        report["state_saved"] = False
        report["state_error"] = "state_read_failed"
        report["not_recovering"] = [{"deployment": row["deployment"],
                                     "availability_held": True,
                                     "state": "not_recovering",
                                     "reason": "state_read_failed",
                                     "recommended_action": "inspect_cliproxy_credentials"}
                                    for row in _registry_episodes(home)]
        return _finish(report)
    report["state_readable"] = True
    report["state_saved"] = None
    for key in sorted(episodes):
        _file(report, entry(episodes[key], now_ts, probed=False))
    report["recovery_pending_ids"] = sorted(_pending_ids(home))
    return _finish(report)


def _registry_episodes(home: Path) -> list[dict]:
    """Best-effort known episode IDs for fail-closed reporting after state read error.

    A small secondary inventory file is written alongside v2, so a torn or
    unreadable episode document does not silently turn known unavailable IDs into
    an empty set. This inventory has only opaque deployment IDs.
    """
    data = jsonstore.read(Path(home) / "cliproxy-rate-limit-episode-index.json", {})
    ids = data.get("deployments") if isinstance(data, dict) else []
    return [{"deployment": identifier} for identifier in ids or ()
            if isinstance(identifier, str) and identifier]


def _pending_ids(home: Path) -> set[str]:
    """Deployment IDs waiting for a successful plan after recovery."""
    data = jsonstore.read(Path(home) / "auto-pool-rate-limit-recovery-pending.json", {})
    ids = data.get("deployments") if isinstance(data, dict) else []
    return {identifier for identifier in ids or () if isinstance(identifier, str)}



def summary(report: dict) -> dict:
    """The compact form for the ``--watch`` no-change line."""
    return {
        "cooling": report.get("cooling_count", 0),
        "not_recovering": [
            {key: item.get(key) for key in ("deployment", "model", "upstream", "age_seconds",
                                            "announced_reset_at", "recommended_action")}
            for item in report.get("not_recovering") or []
        ],
        "state_saved": report.get("state_saved"),
        "state_error": report.get("state_error"),
    }


def plan_drift(report: dict, rows: list[dict], selected, cooled_ids=()) -> list[str]:
    """Groups whose tier membership this run's episodes have just made stale.

    A selected group that has no live deployment once not-recovering ids count
    as unavailable must leave its tier; a group whose not-recovering episode
    ended on an answering probe -- or whose deployment a recovery sweep just
    unblocked with its own verified readback -- may come back. Either makes
    ``--watch`` re-plan instead of taking the no-change exit.
    """
    from .pool import unavailable_groups

    stale = unavailable_groups(rows, set(unavailable_ids(report)) | set(cooled_ids or ())) & set(selected)
    returning = {
        item.get("model") for item in (report or {}).get("cleared") or ()
        if item.get("reason") in {"probe_answered", "recovery_sweep_unblocked"}
        and (
            item.get("previous_state") == "not_recovering"
            or item.get("availability_held") is True
        )
    }
    return sorted(name for name in stale | returning if name)


def reconcile_recovered(report: dict, recovered_ids: AbstractSet[str]) -> None:
    """Drop deployments a recovery sweep just verified from an episode report.

    The watcher ran before the sweeps, so its lists still hold the exclusion
    a sweep has since lifted with its own probe and registry readback. The
    plan must compile the verified recovery: the stale entries leave the
    report (and its counts), and each held one is recorded in ``cleared`` so
    ``plan_drift`` offers the group back to this run's routing plan.
    """
    if not recovered_ids:
        return
    for key in ("cooling", "not_recovering", "other"):
        kept = []
        for item in report.get(key) or ():
            if (isinstance(item, dict) and item.get("deployment") in recovered_ids):
                if item.get("availability_held") is True or item.get("state") == "not_recovering":
                    report["cleared"].append({
                        **{name: item.get(name) for name in ("deployment", "model", "upstream")},
                        "reason": "recovery_sweep_unblocked",
                        "previous_state": item.get("state"),
                        "availability_held": item.get("availability_held") is True,
                    })
                continue
            kept.append(item)
        report[key] = kept
    report["cooling_count"] = len(report["cooling"])
    report["not_recovering_count"] = len(report["not_recovering"])
    report["stuck"] = report["not_recovering"]
    report["stuck_count"] = report["not_recovering_count"]


def overlay_stored(report: dict, stored: dict) -> None:
    """Fall back to the persisted exclusion lists only after a failed save.

    A healthy run's lists are this tick's own measurements, and a preview
    never saves, so its measured verdicts must reach the plan. When the
    episode file failed to save (or could not be read), the last persisted
    state stands in, so an unsaved observation cannot masquerade as durable
    state either.
    """
    if report.get("state_saved") is not False:
        return
    for key in ("cooling", "not_recovering", "other"):
        report[key] = list(stored.get(key) or [])
    report["cooling_count"] = len(report["cooling"])
    report["not_recovering_count"] = len(report["not_recovering"])
    report["stuck"] = report["not_recovering"]
    report["stuck_count"] = report["not_recovering_count"]


def unavailable_ids(report: dict) -> set[str]:
    """Deployments the plan must compile as unavailable: every not-recovering episode.

    Joined to LiteLLM's own cooldown ids before the role and tier programs run,
    so a group whose limit outlived its announced reset stays out of the tiers
    until one probe answers -- even after LiteLLM's shorter cooldown expires.
    """
    return {
        item["deployment"]
        for key in ("cooling", "not_recovering", "other")
        for item in (report or {}).get(key) or ()
        if isinstance(item, dict)
        and (item.get("availability_held") is True or item.get("state") == "not_recovering")
        and isinstance(item.get("deployment"), str)
    }


def recovery_pending(home: Path) -> bool:
    """Whether a recovered unavailable episode awaits successful plan publication."""
    path = Path(home) / "auto-pool-rate-limit-recovery-pending.json"
    return path.exists()


def _mark_recovered(report: dict, home: Path, deployment: str) -> None:
    """Add ``deployment`` to the recovery marker; one failed write fails the run.

    The flag is sticky: a later successful write for another deployment in the
    same run must not hide an earlier failure, or that recovery never reaches
    the plan.
    """
    path = Path(home) / "auto-pool-rate-limit-recovery-pending.json"
    pending = jsonstore.read(path, {"deployments": []})
    if not isinstance(pending, dict) or not isinstance(pending.get("deployments"), list):
        pending = {"deployments": []}
    deployments = {item for item in pending["deployments"] if isinstance(item, str)}
    deployments.add(deployment)
    if not jsonstore.write_atomic(path, {
        "reason": "cliproxy_rate_limit_recovered",
        "deployments": sorted(deployments),
    }):
        report["recovery_pending_saved"] = False
        report["recovery_pending_error"] = "recovery_marker_write_failed"
    elif report.get("recovery_pending_saved") is not False:
        report["recovery_pending_saved"] = True


def clear_recovery_pending(home: Path) -> None:
    """Remove the persistent recovery marker after a plan has been published."""
    (Path(home) / "auto-pool-rate-limit-recovery-pending.json").unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# The watcher.


def _marker_names(info: dict) -> list[str]:
    """Which block markers hold a row, so the report names what restore must lift."""
    return sorted(
        key for key, value in info.items()
        if value is True and (key.endswith("_blocked") or key in (
            "auto_pool_quarantined", "auto_pool_manual_block",
        ))
    )


def cliproxy_rate_limit_watch(
    rows: list[dict],
    health,
    direct_probe,
    *,
    home: Path | None = None,
    apply: bool = False,
    now: float | None = None,
    workers: int = 8,
    policy: RateLimitPolicy | None = None,
    cooled: AbstractSet[str] = frozenset(),
    clock=None,
    quota_probe=None,
    model_owners=None,
) -> dict:
    """Track rate-limit episodes of CLIProxyAPI deployments and flag the ones that never clear.

    Scope is every row on the CLIProxyAPI credential that is blocked, or that
    LiteLLM holds in cooldown (``cooled``: the Redis ids from
    ``maintenance.cooldown_lookup``), plus every row that already has an
    episode. A deployment with an episode is re-asked directly once its backoff
    allows. A blocked one without an episode is first screened through LiteLLM
    health (one canary per group) and only a ``rate_limited``/``model_cooldown``
    verdict earns a direct question; a cooled one is asked directly, since the
    cooldown is already the evidence. The direct probe is per upstream model,
    because the proxy pools accounts per model, and its answer is applied to
    every deployment of that upstream.

    An episode ends on the first answering probe, or when its deployment leaves
    the registry or changes upstream. A lifted block is not evidence by itself
    (``live_failure_sweep`` lifts one on elapsed time alone), so it makes the
    episode due at once and the probe decides. An unblocked deployment whose
    LiteLLM cooldown merely expired stays tracked until it answers, so it
    cannot cycle back into a tier and fail again.

    The function never writes to the registry. A preview (``apply=False``)
    reports what it measured but leaves the state file untouched.
    """
    clock_fn = clock or time.time
    now_ts = float(now) if now is not None else float(clock_fn())
    policy = policy or RateLimitPolicy.from_env()
    credential = os.environ.get("CLIPROXY_CREDENTIAL", CLIPROXY_CREDENTIAL).strip()
    path = (Path(home) / STATE_FILE) if home is not None else None
    report = _empty_report(policy, path)
    try:
        episodes = load_state(path)
    except ValueError:
        report["state_readable"] = False
        report["state_saved"] = False
        report["state_error"] = "state_read_failed"
        return _finish(report)

    registered: set[str] = set()
    proxied: dict[str, dict] = {}
    if not rows and episodes:
        # A registry read that returned nothing is an outage, not evidence
        # that every deployment vanished: ``models()`` maps an unreadable
        # ``/model/info`` to an empty list. Dropping the episodes here would
        # re-admit every throttled group without one answering probe, and the
        # deletion is irreversible (the start times are gone). Keep the saved
        # episodes exactly as they are, report them unprobed, and write nothing.
        report["registry_read_empty"] = True
        report["state_saved"] = None
        for deployment in sorted(episodes):
            _file(report, entry(episodes[deployment], now_ts, probed=False))
        return _finish(report)
    for row in rows:
        params = row.get("litellm_params") or {}
        info = row.get("model_info") or {}
        deployment = info.get("id")
        if not isinstance(deployment, str) or not deployment:
            continue
        registered.add(deployment)
        name = str(row.get("model_name") or "")
        upstream = str(params.get("model") or "").split("/", 1)[-1]
        if params.get("litellm_credential_name") != credential or not name or not upstream:
            continue
        blocked = bool(info.get("blocked"))
        proxied[deployment] = {
            "identity": {"deployment": deployment, "model": name, "upstream": upstream,
                         "credential": credential, "scope": "blocked" if blocked else "cooldown"},
            "blocked_by": _marker_names(info),
            "blocked": blocked,
        }

    # An episode whose deployment is gone or re-pointed has ended.
    for deployment in sorted(episodes):
        record = episodes[deployment]
        current = proxied.get(deployment)
        if current is None:
            reason = "deployment_gone" if deployment not in registered else "left_cliproxy"
        elif (
            str(record.get("upstream") or "")
            != str(current["identity"].get("upstream") or "")
        ):
            reason = "upstream_changed"
        else:
            continue
        episodes.pop(deployment)
        cleared = {
            "deployment": deployment, "model": record.get("model"),
            "upstream": record.get("upstream"), "reason": reason,
            "previous_state": record.get("state"),
            "availability_held": record.get("availability_held") is True,
        }
        report["cleared"].append(cleared)
        if (
            apply
            and home is not None
            and record.get("availability_held") is True
            and reason not in {"deployment_gone", "left_cliproxy"}
        ):
            _mark_recovered(report, home, deployment)
    scoped = {
        deployment: item for deployment, item in proxied.items()
        if item["blocked"] or deployment in cooled or deployment in episodes
    }

    # Untracked deployments are screened one canary per group.
    untracked: dict[str, list[str]] = {}
    cooled_untracked: set[str] = set()
    for deployment in sorted(scoped):
        if deployment in episodes:
            continue
        if scoped[deployment]["blocked"]:
            untracked.setdefault(scoped[deployment]["identity"]["model"], []).append(deployment)
        else:
            cooled_untracked.add(deployment)
    groups = sorted(untracked)
    verdicts = health_many(health, [untracked[name][0] for name in groups], workers=workers)
    report["checked_groups"] = len(groups)
    to_probe = {
        deployment
        for name, verdict in zip(groups, verdicts)
        if _parse_health(verdict)[0] in LIMIT_VERDICTS
        for deployment in untracked[name]
    } | cooled_untracked
    deferred = set()
    for deployment, record in episodes.items():
        lifted = record.get("scope", "blocked") == "blocked" and not scoped[deployment]["blocked"]
        if lifted or due(record, now_ts):
            to_probe.add(deployment)
        else:
            deferred.add(deployment)

    requested_upstreams = {scoped[d]["identity"]["upstream"] for d in to_probe}
    # A single direct answer is evidence for all episodes on the shared upstream,
    # even if sibling deployments had different next_probe_at values.
    to_probe.update(
        deployment for deployment, record in episodes.items()
        if record.get("upstream") in requested_upstreams
    )
    deferred.difference_update(to_probe)
    readings: dict[str, dict] = {}
    received_at: dict[str, float] = {}
    # One direct question per upstream, and the upstreams are independent:
    # asking sequentially made this report the largest single phase of the
    # watch tick. Receipt times are still stamped per upstream after the
    # answers land, in the same sorted order.
    upstreams = sorted({scoped[d]["identity"]["upstream"] for d in to_probe})
    answers = health_many(direct_probe, upstreams, workers=workers)
    for upstream, reading in zip(upstreams, answers):
        received_at[upstream] = float(clock_fn()) if now is None else now_ts
        readings[upstream] = reading if isinstance(reading, dict) else {"state": "unmeasured"}
    report["probed_upstreams"] = len(readings)
    report["deferred"] = len(deferred)
    quota_cache = None
    owners_cache = None
    if quota_probe is not None and model_owners is not None:
        raw_owners = model_owners() if callable(model_owners) else model_owners
        owners_cache = raw_owners if isinstance(raw_owners, dict) else {}
        relevant = {
            scoped[deployment]["identity"]["upstream"]
            for deployment in to_probe
            if scoped[deployment]["identity"]["upstream"] in owners_cache
            and owners_cache[scoped[deployment]["identity"]["upstream"]] in {"openai", "anthropic"}
        }
        if relevant:
            raw_quota = quota_probe() if callable(quota_probe) else quota_probe
            quota_cache = raw_quota if isinstance(raw_quota, dict) else None

    for deployment in sorted(to_probe):
        identity = scoped[deployment]["identity"]
        reading = readings[identity["upstream"]]
        previous = episodes.get(deployment)
        observed_at = received_at[identity["upstream"]]
        record = observe(previous, reading, observed_at, policy, identity)
        if record is not None:
            record["observed_at"] = observed_at
        owner = (owners_cache or {}).get(identity["upstream"])
        if record is not None and record["state"] == "cooling" and owner in {"openai", "anthropic"}:
            evidence = _upstream_quota_available(
                identity["upstream"], owner, quota_cache,
                now_dt=datetime.fromtimestamp(observed_at, timezone.utc),
            )
            if evidence is not None:
                record.update(state="not_recovering", reason="upstream_quota_already_reset",
                              overdue_seconds=0.0, upstream_quota=evidence)
        if record is None:
            episodes.pop(deployment, None)
            if previous is not None:
                report["cleared"].append({
                    **{key: identity[key] for key in ("deployment", "model", "upstream")},
                    "reason": "probe_answered",
                    "previous_state": previous.get("state"),
                    "availability_held": previous.get("availability_held") is True,
                })
                if previous.get("availability_held") is True and apply and home is not None:
                    _mark_recovered(report, home, deployment)
            elif reading.get("state") != "ok":
                # Screened as limited, but the proxy says it is something else:
                # reported once, with no episode, since it is not a rate limit.
                kind = str(reading.get("state") or "unmeasured")
                record = _new_episode(identity, now_ts)
                state, reason, _ = assess(record, kind, now_ts, policy)
                record.update(
                    state=state, reason=reason, probe_count=1,
                    blocked_by=scoped[deployment]["blocked_by"],
                    probes=[{"at": now_ts, "kind": kind, "status": reading.get("status")}],
                    availability_held=False,
                )
                report["other"].append({**entry(record, now_ts, probed=True),
                                        "detail": reading.get("detail")})
            continue
        record["blocked_by"] = scoped[deployment]["blocked_by"]
        episodes[deployment] = record
        _file(report, entry(record, now_ts, probed=True))

    for deployment in sorted(deferred):
        record = {**episodes[deployment], **scoped[deployment]["identity"],
                  "blocked_by": scoped[deployment]["blocked_by"]}
        episodes[deployment] = record
        _file(report, entry(record, now_ts, probed=False))

    report["state_saved"] = None
    if apply and path is not None:
        report["state_saved"] = save_state(path, episodes, now_ts)
        if not report["state_saved"]:
            report["state_error"] = "state_write_failed"
        if report.get("recovery_pending_saved") is False:
            report["state_saved"] = False
            report["state_error"] = "recovery_marker_write_failed"
    return _finish(report)
