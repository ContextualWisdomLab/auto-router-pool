"""Claude reset outlook from clauderesets.com.

Data from Claude Resets (https://clauderesets.com/), an independent
tracker not affiliated with Anthropic; its API
(https://clauderesets.com/api/docs) is free without a key and asks
for a link back where the data is displayed. It publishes no
forecast: ``active_watch`` is always null. What it does publish is
``announced_reset`` (a future reset already announced, with
``effective_at``), ``reset_offers`` (subscriber-redeemed credits with
expiry -- not automatic resets, so they never shorten the horizon,
exactly like banked Codex credits), and the dated history in
``feed.json``.

The outlook therefore has the same shape as the Codex composite
(``codex_resets``) and enters the same arithmetic: an announced
reset shortens the distribution period directly; otherwise the
empirical cadence of past ``usage_reset`` events gives a conditional
probability of a reset in the next 24/48 hours given the age since
the last one, from the observed interval distribution. When the age
exceeds every observed interval the cadence is unmeasured and no
estimate is made -- on 2026-12-30 the last Claude usage reset was
2026-09-04, 116 days earlier against a longest observed gap of
47.6 days, so the honest estimate is none, not an extrapolated one.
"""

from __future__ import annotations

import json
import urllib.request
from datetime import datetime, timezone

STATUS_URL = "https://clauderesets.com/api/v1/status"
FEED_URL = "https://clauderesets.com/feed.json"
ATTRIBUTION = "Data from Claude Resets (https://clauderesets.com/)"


def _epoch(value) -> float | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.timestamp()


def parse_status(payload, now: float) -> dict | None:
    """Announced future reset from /api/v1/status, or an empty outlook."""
    if not isinstance(payload, dict):
        return None
    data = payload.get("data")
    if not isinstance(data, dict):
        return None
    announced = data.get("announced_reset")
    scheduled_for = None
    if isinstance(announced, dict):
        for key in ("effective_at", "announced_at"):
            candidate = _epoch(announced.get(key))
            if candidate is not None and candidate > now:
                scheduled_for = candidate
                break
    return {"scheduled_for": scheduled_for,
            "probability_24h": None, "probability_48h": None,
            "attribution": ATTRIBUTION}


def cadence_probabilities(feed, now: float) -> dict | None:
    """Conditional 24h/48h reset probability from feed.json intervals.

    Intervals between confirmed ``usage_reset`` events; the estimate
    is P(interval <= age + horizon | interval > age) on the empirical
    distribution. ``None`` when the current age is beyond every
    observed interval (unmeasured regime) or history is too thin.
    """
    if not isinstance(feed, dict):
        return None
    events = []
    for item in feed.get("items") or ():
        if not isinstance(item, dict):
            continue
        tags = item.get("tags") or ()
        if "usage_reset" not in tags or "confirmed" not in tags:
            continue
        stamp = _epoch(item.get("date_published"))
        if stamp is not None and stamp <= now:
            events.append(stamp)
    events.sort()
    if len(events) < 5:
        return None
    intervals = [(b - a) / 86400.0 for a, b in zip(events, events[1:])]
    age = (now - events[-1]) / 86400.0
    surviving = [gap for gap in intervals if gap > age]
    if not surviving:
        return None
    def probability(days):
        return sum(1 for gap in surviving if gap <= age + days) \
            / len(surviving)
    return {"probability_24h": probability(1.0),
            "probability_48h": probability(2.0),
            "attribution": ATTRIBUTION}


def _fetch_json(url, opener, timeout):
    request = urllib.request.Request(
        url, headers={"User-Agent": "auto-router-pool/0.2 "
                                    "(+https://clauderesets.com/)"})
    try:
        if opener is None:
            with urllib.request.urlopen(request, timeout=timeout) as reply:
                return json.loads(reply.read().decode("utf-8"))
        return json.loads(opener(request, timeout).read().decode("utf-8"))
    except Exception:
        return None


def fetch_outlook(now: float, status_opener=None, feed_opener=None,
                  timeout: float = 5.0) -> dict | None:
    """Status API and feed composited; either alone still estimates."""
    status = parse_status(
        _fetch_json(STATUS_URL, status_opener, timeout), now)
    cadence = cadence_probabilities(
        _fetch_json(FEED_URL, feed_opener, timeout), now)
    if status is None and cadence is None:
        return None
    if status is not None and status["scheduled_for"] is not None:
        return status
    if cadence is not None:
        return {"scheduled_for": None, **cadence}
    return status
