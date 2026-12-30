"""Scheduled Codex reset outlook from codex-resets.com.

Data from Codex Resets (https://codex-resets.com), per the API terms
at https://codex-resets.com/api/docs: free, no key, credit the source
wherever the data is displayed. The OpenAPI document
(https://codex-resets.com/api/openapi.json) defines
``GET /api/v1/status`` returning ``scheduled_reset`` (an explicit
announcement awaiting execution, with ``scheduled_for``; a passed
``scheduled_for`` does not imply completion) and ``active_watch``
(an AI-classified forecast with ``reset_chance_percent`` and
``expires_at``, not an official OpenAI commitment).

This is not a relaxation rule. A reset that is scheduled sooner than
the account's own window reset shortens the period the remaining
quota must be distributed over, so the sustainable burn rate rises
through the same pace arithmetic (``quota.scarcity``) with a shorter
horizon. A watch contributes its probability-weighted horizon. When
the fetch fails or nothing is scheduled, the horizon is the account's
own reset, unchanged: the outlook can only shorten the distribution
period on evidence, never lengthen it, and a banked reset credit does
not move the window, so only ``reset_type == "regular"`` counts.
"""

from __future__ import annotations

import json
import urllib.request
from datetime import datetime, timezone

STATUS_URL = "https://codex-resets.com/api/v1/status"
ATTRIBUTION = "Data from Codex Resets (https://codex-resets.com)"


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


def parse_status(payload) -> dict | None:
    """``{scheduled_for, watch_probability, watch_expires_at}`` or None."""
    if not isinstance(payload, dict):
        return None
    data = payload.get("data")
    if not isinstance(data, dict):
        return None
    scheduled_for = None
    scheduled = data.get("scheduled_reset")
    if isinstance(scheduled, dict) and scheduled.get("reset_type") == "regular":
        scheduled_for = _epoch(scheduled.get("scheduled_for"))
    probability = expires = None
    watch = data.get("active_watch")
    if isinstance(watch, dict):
        chance = watch.get("reset_chance_percent")
        if isinstance(chance, (int, float)) and not isinstance(chance, bool):
            probability = min(1.0, max(0.0, float(chance) / 100.0))
        expires = _epoch(watch.get("expires_at"))
    if scheduled_for is None and probability is None:
        return {"scheduled_for": None, "watch_probability": None,
                "watch_expires_at": None, "attribution": ATTRIBUTION}
    return {"scheduled_for": scheduled_for,
            "watch_probability": probability,
            "watch_expires_at": expires,
            "attribution": ATTRIBUTION}


def fetch_status(opener=None, timeout: float = 5.0) -> dict | None:
    """One status read; ``None`` on any failure (horizon unchanged)."""
    request = urllib.request.Request(
        STATUS_URL,
        headers={"User-Agent": "auto-router-pool/0.2 "
                               "(+https://codex-resets.com)"})
    try:
        if opener is None:
            with urllib.request.urlopen(request, timeout=timeout) as reply:
                payload = json.loads(reply.read().decode("utf-8"))
        else:
            payload = json.loads(opener(request, timeout).read().decode("utf-8"))
    except Exception:
        return None
    return parse_status(payload)


FORECAST_URL = "https://codex-reset.com/api/forecast?tz=Asia/Seoul"
FORECAST_ATTRIBUTION = "Data: codex-reset.com (https://codex-reset.com/)"


def parse_forecast(payload) -> dict | None:
    """24h/48h reset probabilities from codex-reset.com, or None.

    Fields per its developer documentation: ``probabilities``
    ``rounded_24h``/``rounded_48h`` (percent), ``confidence``,
    ``last_reset_at``, ``official_signal``, ``updated_at``. Raw
    probabilities are preferred when present. A forecast, not a
    promise; credit the source where displayed.
    """
    if not isinstance(payload, dict):
        return None
    probabilities = payload.get("probabilities")
    if not isinstance(probabilities, dict):
        return None
    def share(raw_key, rounded_key):
        raw = probabilities.get(raw_key)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            return min(1.0, max(0.0, float(raw)))
        rounded = probabilities.get(rounded_key)
        if isinstance(rounded, (int, float)) and not isinstance(rounded, bool):
            return min(1.0, max(0.0, float(rounded) / 100.0))
        return None
    p24 = share("raw_24h", "rounded_24h")
    p48 = share("raw_48h", "rounded_48h")
    if p24 is None and p48 is None:
        return None
    if p24 is not None and p48 is not None:
        p48 = max(p48, p24)
    return {"probability_24h": p24, "probability_48h": p48,
            "confidence": payload.get("confidence"),
            "attribution": FORECAST_ATTRIBUTION}


def fetch_forecast(opener=None, timeout: float = 5.0) -> dict | None:
    request = urllib.request.Request(
        FORECAST_URL,
        headers={"User-Agent": "auto-router-pool/0.2 "
                               "(+https://codex-reset.com/)"})
    try:
        if opener is None:
            with urllib.request.urlopen(request, timeout=timeout) as reply:
                payload = json.loads(reply.read().decode("utf-8"))
        else:
            payload = json.loads(opener(request, timeout).read().decode("utf-8"))
    except Exception:
        return None
    return parse_forecast(payload)


def composite_outlook(status: dict | None, forecast: dict | None,
                      now: float, history: dict | None = None) -> dict | None:
    """Combine both APIs into one reset-time estimate.

    An explicit scheduled reset (codex-resets.com) is an announcement,
    not a probability: it sets the horizon directly. Otherwise the
    watch probability (codex-resets.com, AI-classified signal), the
    24h/48h forecast (codex-reset.com, model) and the incident
    compensation base rate (codex-reset.com /api/status-history,
    present only during/after a Codex incident) estimate the same event
    from overlapping evidence, so they are averaged where both speak
    rather than multiplied as if independent. Either API alone still
    yields an estimate; both failing yields ``None`` and the account's
    own reset horizon stands unchanged.
    """
    if status is None and forecast is None and history is None:
        return None
    scheduled_for = (status or {}).get("scheduled_for")
    if scheduled_for is not None and scheduled_for > now:
        return {"scheduled_for": scheduled_for,
                "probability_24h": None, "probability_48h": None,
                "attribution": ATTRIBUTION}
    estimates_24 = []
    estimates_48 = []
    watch_p = (status or {}).get("watch_probability")
    watch_expires = (status or {}).get("watch_expires_at")
    if watch_p is not None and watch_expires is not None \
            and watch_expires > now:
        # The watch chance covers its forecast window to expiry;
        # scale it to 24h/48h by the window length it spans.
        span_hours = max(1.0, (watch_expires - now) / 3600.0)
        for horizon, bucket in ((24.0, estimates_24), (48.0, estimates_48)):
            bucket.append(1.0 - (1.0 - watch_p) ** (horizon / span_hours))
    if forecast is not None:
        if forecast.get("probability_24h") is not None:
            estimates_24.append(forecast["probability_24h"])
        if forecast.get("probability_48h") is not None:
            estimates_48.append(forecast["probability_48h"])
    if history is not None:
        # Third source: an open/recent Codex incident's compensation
        # base rate from /api/status-history, averaged in on the
        # same terms as the other two estimates.
        if history.get("probability_24h") is not None:
            estimates_24.append(history["probability_24h"])
        if history.get("probability_48h") is not None:
            estimates_48.append(history["probability_48h"])
    if not estimates_24 and not estimates_48:
        return {"scheduled_for": None, "probability_24h": None,
                "probability_48h": None,
                "attribution": ATTRIBUTION + "; " + FORECAST_ATTRIBUTION}
    p24 = sum(estimates_24) / len(estimates_24) if estimates_24 else None
    p48 = sum(estimates_48) / len(estimates_48) if estimates_48 else None
    if p24 is not None and p48 is not None:
        p48 = max(p48, p24)
    return {"scheduled_for": None, "probability_24h": p24,
            "probability_48h": p48,
            "attribution": ATTRIBUTION + "; " + FORECAST_ATTRIBUTION}


def fetch_outlook(now: float, status_opener=None,
                  forecast_opener=None, history_opener=None) -> dict | None:
    """All three APIs, composited. Poll at most once a minute per
    source; the allocation tick runs every 30 minutes."""
    return composite_outlook(
        fetch_status(opener=status_opener),
        fetch_forecast(opener=forecast_opener), now,
        history=fetch_status_history(now, opener=history_opener))


STATUS_HISTORY_URL = "https://codex-reset.com/api/status-history"


def parse_status_history(payload, now: float) -> dict | None:
    """Compensation-reset estimate from Codex service status, or None.

    ``GET /api/status-history`` returns current surface state, the
    90-day incident record and resets explicitly linked to outages
    (``compensation_links``, ``stats.explicit_compensation_count``).
    An open or just-resolved Codex incident is when a compensation
    reset is plausible; the estimate is that source's own base rate,
    Laplace-smoothed: (explicit compensations + 1) / (incidents + 2)
    over 24h. No open or recent incident contributes no estimate at
    all, rather than a zero that would drag the composite down.
    """
    if not isinstance(payload, dict):
        return None
    incidents = payload.get("incidents")
    stats = payload.get("stats")
    if not isinstance(incidents, list) or not isinstance(stats, dict):
        return None
    active = False
    for incident in incidents:
        if not isinstance(incident, dict) \
                or not incident.get("codex_related", True):
            continue
        if incident.get("status") != "resolved":
            active = True
            break
        resolved = _epoch(incident.get("resolved_at"))
        if resolved is not None and now - 86400 <= resolved <= now:
            active = True
            break
    if not active:
        return None
    explicit = stats.get("explicit_compensation_count")
    total = stats.get("incident_count")
    if not isinstance(explicit, (int, float)) \
            or not isinstance(total, (int, float)):
        return None
    probability = (float(explicit) + 1.0) / (float(total) + 2.0)
    return {"probability_24h": probability,
            "probability_48h": 1.0 - (1.0 - probability) ** 2,
            "attribution": FORECAST_ATTRIBUTION}


def fetch_status_history(now: float, opener=None,
                         timeout: float = 5.0) -> dict | None:
    request = urllib.request.Request(
        STATUS_HISTORY_URL,
        headers={"User-Agent": "auto-router-pool/0.2 "
                               "(+https://codex-reset.com/)"})
    try:
        if opener is None:
            with urllib.request.urlopen(request, timeout=timeout) as reply:
                payload = json.loads(reply.read().decode("utf-8"))
        else:
            payload = json.loads(opener(request, timeout).read().decode("utf-8"))
    except Exception:
        return None
    return parse_status_history(payload, now)
