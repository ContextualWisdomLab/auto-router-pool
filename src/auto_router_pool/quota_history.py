"""Append-only history of subscription quota windows, resets and worth.

The live OAuth probe (``quarantine.probe_cliproxy_oauth_quotas``) measures
each subscription window every tick -- used share, the announced reset
instant and the window length -- but until now nothing kept it: the only
persisted quota state was the exhausted-deployment id list
(``oauth-quota-state.json``), overwritten each tick, and the rate-limit
episode file keeps only the latest announced reset per deployment and
deletes the episode when a probe answers. When a window reset early
(ChatGPT Pro on 2026-12-29 and again on 2026-12-30, each time well before
the announced date) the previous window, its reset instant and what it
delivered were unrecoverable from state.

This module appends one JSON line per observation to
``oauth-quota-history.jsonl`` in the state directory and never rewrites
it. A reset is detected against the last recorded line for the same
account window: the announced reset instant moved and the new window
starts after the old one, or the used share fell back. The reset line
records the actual reset instant -- the new window's start,
``next_reset_at - window_seconds``, which the provider's own clock
states to the second -- beside the worth of the closing window: the
LiteLLM spend-log USD sum over that window for the provider's native
subscription deployments (``worth_usd``), plus the full-window estimate
``worth_usd / used_fraction`` when the closing window was partly used.
Worth is a measured spend sum at LiteLLM list prices for the model mix
that actually ran, not a property of the subscription alone; a provider
with no native deployment, or a free account sharing the paid account's
deployments, records ``worth_usd: null`` with the reason instead of a
zero that would read as measured.

The first observation of a window is recorded as ``window_observed``
with the same worth fields measured from its inferred start, so a
window already running when this history starts still gets its reset
instant and delivered worth on record.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

HISTORY_FILE = "oauth-quota-history.jsonl"


def _num(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _iso(epoch: float | None) -> str | None:
    if epoch is None:
        return None
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat()


def _parse_iso(value) -> float | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _account_id(file_name) -> str:
    """A stable short id for an OAuth credential file, without its email."""
    return hashlib.sha256(str(file_name or "").encode()).hexdigest()[:12]


def readings(quotas) -> list[dict]:
    """Normalise one probe payload into per-account-window readings.

    Codex windows carry ``used_percent``/``reset_at`` (epoch)/
    ``limit_window_seconds``; Claude windows carry ``utilization`` and an
    ISO ``resets_at``, with the length named by the window key. A window
    with no used share is not a reading and is skipped.
    """
    out = []
    if not isinstance(quotas, dict):
        return out
    codex = quotas.get("codex") or {}
    for account in codex.get("accounts") or ():
        if not isinstance(account, dict):
            continue
        for key, window in (account.get("windows") or {}).items():
            if not isinstance(window, dict):
                continue
            used = _num(window.get("used_percent"))
            if used is None:
                continue
            out.append({
                "provider": "codex",
                "account": _account_id(account.get("file")),
                "plan_type": str(account.get("plan_type") or ""),
                "window": str(key),
                "used_percent": used,
                "reset_at": _num(window.get("reset_at")),
                "window_seconds": _num(window.get("limit_window_seconds")),
            })
    claude = quotas.get("claude") or {}
    for account in claude.get("accounts") or ():
        if not isinstance(account, dict):
            continue
        for key, window in (account.get("windows") or {}).items():
            if not isinstance(window, dict):
                continue
            used = _num(window.get("utilization"))
            if used is None:
                continue
            name = str(key)
            length = 5 * 3600 if "five_hour" in name else (
                7 * 86400 if "seven_day" in name else None)
            out.append({
                "provider": "claude",
                "account": _account_id(account.get("file")),
                "plan_type": str(account.get("plan_type") or ""),
                "window": name,
                "used_percent": used,
                "reset_at": _parse_iso(window.get("resets_at")),
                "window_seconds": float(length) if length else None,
            })
    for reading in out:
        reset = reading["reset_at"]
        length = reading["window_seconds"]
        reading["window_start"] = (
            reset - length if reset is not None and length else None)
    return out


def _key(reading: dict) -> tuple:
    return (reading.get("provider"), reading.get("account"),
            reading.get("window"))


def load_last(path: Path) -> dict[tuple, dict]:
    """The last recorded line per account window; unreadable lines skipped."""
    last: dict[tuple, dict] = {}
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return last
    for line in lines:
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and record.get("provider"):
            last[_key(record)] = record
    return last


def _worth(reading: dict, start: float | None, end: float | None,
           used_percent: float | None, worth_fn) -> dict:
    """Worth fields for one window, or the reason it is unmeasured."""
    plan = str(reading.get("plan_type") or "").lower()
    if reading.get("provider") == "codex" and plan in ("", "free"):
        # Free accounts share the paid account's deployments, so provider
        # spend cannot be attributed to this window.
        return {"worth_usd": None, "worth_reason": "free_account_not_governing"}
    if worth_fn is None or start is None or end is None or end <= start:
        return {"worth_usd": None, "worth_reason": "window_bounds_unmeasured"}
    try:
        measured = worth_fn(reading["provider"], start, end)
    except Exception:  # noqa: BLE001 - a failed read is unmeasured, not zero
        measured = None
    if not isinstance(measured, dict) or _num(measured.get("success_usd")) is None:
        return {"worth_usd": None, "worth_reason": "spend_log_unreadable"}
    worth = float(measured["success_usd"])
    fields = {
        "worth_usd": round(worth, 6),
        "worth_failure_usd": round(float(measured.get("failure_usd") or 0.0), 6),
        "worth_calls": int(measured.get("calls") or 0),
        "worth_deployments": int(measured.get("deployments") or 0),
        "worth_window_start": _iso(start),
        "worth_window_end": _iso(end),
        "worth_source": "litellm_spend_logs_native_subscription_deployments",
    }
    used = _num(used_percent)
    if used is not None and used > 0:
        fields["worth_full_window_usd"] = round(worth / (used / 100.0), 6)
    return fields


def _is_reset(previous: dict, reading: dict) -> bool:
    """Whether ``reading`` opens a new window after ``previous``."""
    prev_reset = _num(previous.get("reset_at_epoch"))
    reset = reading["reset_at"]
    prev_start = _num(previous.get("window_start_epoch"))
    start = reading["window_start"]
    if reset is not None and prev_reset is not None and reset != prev_reset:
        # The provider clock jitters by a second between probes
        # (observed 2026-12-30: reset_at moved 01:38:26 -> 01:38:25 UTC
        # on the same window); a move inside two minutes is the same
        # window, not a reset.
        if abs(reset - prev_reset) <= 120:
            return False
        if start is not None and prev_start is not None:
            return start > prev_start
        return reset > prev_reset
    prev_used = _num(previous.get("used_percent"))
    if prev_used is not None and reading["used_percent"] < prev_used:
        # No reset clock to compare (a Claude window at rest): a used
        # share that fell is the reset evidence there is.
        return reset is None or prev_reset is None
    return False


def record(home, quotas, *, worth_fn=None, now: float | None = None) -> dict:
    """Append this tick's quota observations and any reset events.

    Returns ``{"recorded": n, "resets": [...], "error": ...}``; a write
    failure is reported, never raised into the tick. Identical
    consecutive readings are not re-appended.
    """
    moment = time.time() if now is None else float(now)
    path = Path(home) / HISTORY_FILE
    current = readings(quotas)
    if not current:
        return {"recorded": 0, "resets": []}
    previous = load_last(path)
    lines = []
    resets = []
    for reading in current:
        prev = previous.get(_key(reading))
        base = {
            "recorded_at": _iso(moment),
            "provider": reading["provider"],
            "account": reading["account"],
            "plan_type": reading["plan_type"],
            "window": reading["window"],
            "used_percent": reading["used_percent"],
            "reset_at": _iso(reading["reset_at"]),
            "reset_at_epoch": reading["reset_at"],
            "window_seconds": reading["window_seconds"],
            "window_start": _iso(reading["window_start"]),
            "window_start_epoch": reading["window_start"],
        }
        if prev is None:
            event = {**base, "event": "window_observed",
                     "reset_observed_at": _iso(reading["window_start"])}
            event.update(_worth(reading, reading["window_start"], moment,
                                reading["used_percent"], worth_fn))
            lines.append(event)
            continue
        if _is_reset(prev, reading):
            actual = reading["window_start"]
            event = {
                **base,
                "event": "reset",
                "reset_observed_at": _iso(actual),
                "reset_detected_at": _iso(moment),
                "previous_used_percent": _num(prev.get("used_percent")),
                "previous_reset_at": prev.get("reset_at"),
                "previous_window_start": prev.get("window_start"),
                "early": bool(
                    actual is not None
                    and _num(prev.get("reset_at_epoch")) is not None
                    and actual < float(prev["reset_at_epoch"])),
            }
            event.update(_worth(
                reading, _num(prev.get("window_start_epoch")),
                actual if actual is not None else moment,
                _num(prev.get("used_percent")), worth_fn))
            lines.append(event)
            resets.append({
                "provider": reading["provider"],
                "plan_type": reading["plan_type"],
                "window": reading["window"],
                "reset_observed_at": event["reset_observed_at"],
                "worth_usd": event.get("worth_usd"),
                "worth_full_window_usd": event.get("worth_full_window_usd"),
            })
            continue
        prev_reset = _num(prev.get("reset_at_epoch"))
        same_reset = (
            prev_reset == reading["reset_at"]
            or (prev_reset is not None and reading["reset_at"] is not None
                and abs(prev_reset - reading["reset_at"]) <= 120))
        if _num(prev.get("used_percent")) == reading["used_percent"] and same_reset:
            continue
        lines.append({**base, "event": "observed"})
    if not lines:
        return {"recorded": 0, "resets": resets}
    payload = "".join(json.dumps(line, sort_keys=True) + "\n" for line in lines)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o644)
        try:
            os.write(fd, payload.encode())
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError as error:
        return {"recorded": 0, "resets": resets, "error": str(error)}
    return {"recorded": len(lines), "resets": resets, "file": HISTORY_FILE}
