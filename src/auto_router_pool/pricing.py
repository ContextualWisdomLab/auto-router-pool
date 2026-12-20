"""Effective model pricing, including OpenRouter's UTC scheduled overrides.

A card may carry ``pricing.overrides`` entries selected by UTC weekday names
and an HHMM clock window. The window is half-open ``[utc_start, utc_end)`` and
wraps past midnight when the end is not after the start; an end of 0 means the
end of the day. ``utc_days`` is evaluated at the request instant and absent
means every day. Later matching entries win per price key, and keys an entry
omits inherit the base price.

The static ``input_cost_per_token`` / ``output_cost_per_token`` fields LiteLLM
uses are therefore computed for the current UTC instant from the same schedule,
and the schedule itself is kept as ``pricing_overrides`` metadata so a later
sync can recompute it.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

PRICE_KEYS = (
    "prompt",
    "completion",
    "request",
    "image",
    "web_search",
    "internal_reasoning",
    "input_cache_read",
    "input_cache_write",
)

COST_FIELDS = {
    "prompt": "input_cost_per_token",
    "completion": "output_cost_per_token",
    "input_cache_read": "cache_read_input_token_cost",
    "input_cache_write": "cache_creation_input_token_cost",
}


def _number(value) -> float | None:
    """A finite non-negative price, tolerating numeric strings."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number < 0:
        return None
    return number


def hhmm_minutes(value) -> int | None:
    """Convert an OpenRouter HHMM clock number to minutes since UTC midnight."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number < 0 or number > 2359:
        return None
    if number != int(number):
        return None
    raw = int(number)
    hour, minute = divmod(raw, 100)
    if hour > 23 or minute > 59:
        return None
    return hour * 60 + minute


def _utc_moment(when) -> datetime:
    if when is None:
        return datetime.now(timezone.utc)
    if isinstance(when, (int, float)):
        return datetime.fromtimestamp(when, tz=timezone.utc)
    if isinstance(when, str):
        parsed = datetime.fromisoformat(when.replace("Z", "+00:00"))
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
    if when.tzinfo is None:
        return when.replace(tzinfo=timezone.utc)
    return when.astimezone(timezone.utc)


def _matches(override: dict, moment: datetime) -> bool:
    """Whether one override's time conditions match the UTC instant."""
    if "min_prompt_tokens" in override:
        # A long-context rate depends on the request's prompt size, not only
        # the clock; a static registration price uses the base rate instead.
        return False
    days = override.get("utc_days")
    if days is not None:
        if not isinstance(days, list) or not days:
            return False
        names = {str(day).lower() for day in days}
        if moment.strftime("%A").lower() not in names:
            return False
    start_raw = override.get("utc_start")
    end_raw = override.get("utc_end")
    if start_raw is None and end_raw is None:
        return True
    if start_raw is None or end_raw is None:
        return False
    start = hhmm_minutes(start_raw)
    end = hhmm_minutes(end_raw)
    if start is None or end is None or start == end:
        return False
    minute = moment.hour * 60 + moment.minute
    if start < end:
        return start <= minute < end
    # Wrap past midnight; end 0 is the end of the day.
    return minute >= start or minute < end


def effective_pricing(pricing: dict | None, when=None) -> dict[str, float]:
    """Return the numeric prices in effect at ``when`` (default: now UTC)."""
    if not isinstance(pricing, dict):
        return {}
    active: dict[str, float] = {}
    for key in PRICE_KEYS:
        value = _number(pricing.get(key))
        if value is not None:
            active[key] = value
    overrides = pricing.get("overrides")
    if isinstance(overrides, list) and overrides:
        moment = _utc_moment(when)
        for override in overrides:
            if not isinstance(override, dict) or not _matches(override, moment):
                continue
            for key in PRICE_KEYS:
                value = _number(override.get(key))
                if value is not None:
                    active[key] = value
    return active


def cost_fields(pricing: dict | None, when=None) -> dict[str, float]:
    """LiteLLM token-cost fields for the price schedule's active rates."""
    active = effective_pricing(pricing, when=when)
    return {
        field: active[key]
        for key, field in COST_FIELDS.items()
        if key in active
    }


def override_metadata(pricing: dict | None) -> dict | None:
    """The schedule to persist on a deployment, only when it has overrides."""
    if not isinstance(pricing, dict):
        return None
    overrides = pricing.get("overrides")
    if not isinstance(overrides, list) or not overrides:
        return None
    base = {key: pricing[key] for key in PRICE_KEYS if key in pricing}
    return {"base": base, "overrides": overrides}
