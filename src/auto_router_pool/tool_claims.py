"""Tool-calling claims from third-party model directories.

A deployment's tool support is proved by a round-trip on that deployment
(``model_info.tool_calling``). Most routes never get one: the probe is
rate-limited, the route is new, or the catalogue describes the model rather
than this adapter. A tool-required tier then compiles a capable model out of
every tier, which is a selection loss, not a safety gain.

Two public directories describe the *model* and cover far more of the
catalogue than any single provider list:

* models.dev (``tool_call`` on each model row),
* OpenRouter's ``/api/v1/models`` (``tools`` in ``supported_parameters``).

The already-pinned LiteLLM price map is a third, offline source
(``supports_function_calling``).

A positive claim from any of them is recorded as
``model_info.tool_calling_advertised`` -- the same weaker evidence level
:mod:`contracts` already accepts from a model card -- and is never written over
a verified record. It does not become ``supported``: ``contracts.tool_status``
still reads only the verified field, so a verified ``unsupported`` result wins.
The claim carries its sources, the matched source ids and the fetch time, so a
receipt can say which weaker evidence admitted a member and the field can be
audited or removed.

Matching is exact after normalisation, never fuzzy: the publisher prefix and a
routing/effort suffix are removed, then punctuation is folded to ``-``. A
normalised name that matches nothing, or a source that could not be fetched,
leaves the deployment ``unknown``; the claim layer cannot invent evidence.
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from . import contracts
from . import jsonstore

MODELS_DEV_URL = "https://models.dev/api.json"
OPENROUTER_URL = "https://openrouter.ai/api/v1/models"
CACHE_NAME = "tool-calling-sources.json"
TTL_HOURS = 24
MAX_PATCHES = 64
MAX_BYTES = 64 * 1024 * 1024

# Suffixes a routing layer or an effort selector adds to the same base model.
# They do not change whether the model can call a tool, so the base name is the
# one the directories publish.
BASE_SUFFIXES = (
    "-openrouter", "-nim", "-thinking", "-fast", "-highspeed", "-free",
)
BASE_PREFIXES = ("cursor-",)

# Which publisher directories are fetched over the network. The price map is
# read from the local pinned file the refresh already keeps.
NETWORK_SOURCES = ("models.dev", "openrouter")
PRICE_SOURCE = "litellm-price-map"


def normalize(name) -> str:
    """The comparable model name: no publisher prefix, suffix or punctuation."""
    value = str(name or "").strip().lower()
    if not value:
        return ""
    # A publisher prefix is a route, not part of the model name.
    value = value.rsplit("/", 1)[-1]
    # OpenRouter spells a free variant ``model:free``.
    value = value.split(":", 1)[0]
    changed = True
    while changed:
        changed = False
        for suffix in BASE_SUFFIXES:
            if value.endswith(suffix) and len(value) > len(suffix):
                value = value[: -len(suffix)]
                changed = True
                break
    for prefix in BASE_PREFIXES:
        if value.startswith(prefix) and len(value) > len(prefix):
            value = value[len(prefix):]
            break
    return re.sub(r"[^a-z0-9]+", "-", value).strip("-")


def row_keys(row: dict) -> list[str]:
    """Every name a deployment row knows itself by, normalised and unique."""
    info = row.get("model_info") or {}
    params = row.get("litellm_params") or {}
    values = (
        row.get("model_name"),
        info.get("base_model"),
        info.get("catalog_slug"),
        params.get("model"),
        info.get("anthropic_api_model_id"),
        info.get("cliproxy_upstream_model"),
    )
    keys: list[str] = []
    for value in values:
        key = normalize(value)
        if key and key not in keys:
            keys.append(key)
    return keys


def models_dev_claims(payload) -> tuple[dict[str, str], int]:
    """``{normalised name: source id}`` for models.dev rows with ``tool_call``."""
    claims: dict[str, str] = {}
    scanned = 0
    if not isinstance(payload, dict):
        return claims, scanned
    for provider, entry in payload.items():
        models = entry.get("models") if isinstance(entry, dict) else None
        if not isinstance(models, dict):
            continue
        for model_id, model in models.items():
            scanned += 1
            if not isinstance(model, dict) or model.get("tool_call") is not True:
                continue
            key = normalize(model.get("id") or model_id)
            if key:
                claims.setdefault(key, str(provider) + "/" + str(model_id))
    return claims, scanned


def openrouter_claims(payload) -> tuple[dict[str, str], int]:
    """``{normalised name: source id}`` for OpenRouter routes accepting tools."""
    claims: dict[str, str] = {}
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return claims, 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        parameters = row.get("supported_parameters")
        if not isinstance(parameters, list) or "tools" not in parameters:
            continue
        identifier = str(row.get("id") or "")
        for name in (row.get("canonical_slug"), row.get("id")):
            key = normalize(name)
            if key:
                claims.setdefault(key, identifier)
    return claims, len(rows)


def price_map_claims(prices) -> tuple[dict[str, str], int]:
    """``{normalised name: price key}`` for pinned chat rows with tool support."""
    claims: dict[str, str] = {}
    if not isinstance(prices, dict):
        return claims, 0
    scanned = 0
    for key, entry in prices.items():
        if not isinstance(entry, dict):
            continue
        if entry.get("mode") not in (None, "chat", "responses"):
            continue
        scanned += 1
        if entry.get("supports_function_calling") is not True:
            continue
        name = normalize(key)
        if name:
            claims.setdefault(name, str(key))
    return claims, scanned


PARSERS = {
    "models.dev": models_dev_claims,
    "openrouter": openrouter_claims,
    PRICE_SOURCE: price_map_claims,
}

SOURCE_URLS = {
    "models.dev": MODELS_DEV_URL,
    "openrouter": OPENROUTER_URL,
}


def fetch(name: str) -> dict:
    """Read one public directory; no credential is sent anywhere."""
    url = SOURCE_URLS[name]
    request = urllib.request.Request(
        url, headers={"Accept": "application/json", "User-Agent": "auto-router-pool"}
    )
    with urllib.request.urlopen(request, timeout=45) as response:
        raw = response.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("JSON response exceeds 64 MiB")
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError("expected a JSON object")
    return payload


def _stamp(seconds: float) -> str:
    """Format a Unix timestamp as the UTC stamp stored in the claims cache."""
    return datetime.datetime.fromtimestamp(
        seconds, datetime.timezone.utc
    ).isoformat()


def _age_hours(stamp, now: float) -> float | None:
    """Return the non-negative cache age in hours, or ``None`` for bad stamps."""
    try:
        value = datetime.datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
        if value.tzinfo is None:
            return None
        return max(0.0, (now - value.timestamp()) / 3600.0)
    except (TypeError, ValueError):
        return None


def load(home) -> dict:
    """Read the claims cache and return an empty mapping when it is malformed."""
    cache = jsonstore.read(Path(home) / CACHE_NAME, {}) or {}
    return cache if isinstance(cache, dict) else {}


def index(cache: dict) -> dict[str, dict]:
    """``{normalised name: {"sources": {source: {...}}}}``.

    Every source that affirmatively lists the model contributes; a source that
    does not list it is silent, not negative. That keeps an absent row from
    cancelling another directory's positive claim.
    """
    merged: dict[str, dict] = {}
    sources = cache.get("sources") if isinstance(cache, dict) else None
    if not isinstance(sources, dict):
        return merged
    for name, entry in sources.items():
        claims = entry.get("claims") if isinstance(entry, dict) else None
        if not isinstance(claims, dict):
            continue
        for key, matched in claims.items():
            if not isinstance(key, str) or not key:
                continue
            merged.setdefault(key, {"sources": {}})["sources"][name] = {
                "matched": matched,
                "fetched_at": entry.get("fetched_at"),
            }
    return merged


def claim_for(row: dict, merged: dict[str, dict]) -> dict | None:
    """A positive claim for this deployment, or ``None``.

    The first known name wins, and the claim names every source that agreed
    with it. ``checked_at`` is the newest fetch the match used.
    """
    for key in row_keys(row):
        entry = merged.get(key)
        if not entry:
            continue
        sources = dict(entry.get("sources") or {})
        if not sources:
            continue
        stamps = [
            source.get("fetched_at") if isinstance(source, dict) else None
            for source in sources.values()
        ]
        return {
            "status": contracts.SUPPORTED,
            "verified": False,
            "sources": sorted(sources),
            "matched": {
                name: (source or {}).get("matched")
                for name, source in sources.items()
            },
            "checked_at": max((item for item in stamps if item), default=None),
        }
    return None


def refresh(home, *, force: bool = False, prices=None, fetcher=None,
            now: float | None = None) -> dict:
    """Fetch the directories into the cache, or reuse a fresh one.

    A source that fails keeps its previous claims: the cache is a statement of
    what was last read, not a place a temporary outage can erase. The report
    says which source is stale, so the apply can be read with that in mind.
    """
    path = Path(home) / CACHE_NAME
    cache = load(home)
    stamp = time.time() if now is None else now
    age = _age_hours(cache.get("checked_at"), stamp)
    if not force and age is not None and age < TTL_HOURS:
        return {
            "cached": True,
            "checked_at": cache.get("checked_at"),
            "age_hours": round(age, 2),
            "sources": _source_report(cache),
            "claims": len(index(cache)),
        }

    sources = dict(cache.get("sources") or {})
    errors: dict[str, str] = {}
    reports: dict[str, dict] = {}
    fetch_one = fetcher or fetch
    for name in NETWORK_SOURCES:
        try:
            payload = fetch_one(name)
            claims, scanned = PARSERS[name](payload)
        except (OSError, ValueError, urllib.error.URLError) as error:
            # Keep whatever this source said last time; report the failure
            # instead of treating it as "the whole catalogue lost tools".
            errors[name] = str(error)[:160]
            continue
        sources[name] = {
            "fetched_at": _stamp(stamp),
            "claims": claims,
            "models": scanned,
        }
        reports[name] = {"models": scanned, "claims": len(claims)}
    if isinstance(prices, dict):
        claims, scanned = price_map_claims(prices)
        sources[PRICE_SOURCE] = {
            "fetched_at": _stamp(stamp),
            "claims": claims,
            "models": scanned,
        }
        reports[PRICE_SOURCE] = {"models": scanned, "claims": len(claims)}

    if not reports and not sources:
        return {
            "cached": False,
            "checked_at": None,
            "sources": {},
            "claims": 0,
            "errors": errors or {"sources": "no source available"},
        }

    stored = {
        # A partial read is not a complete check: keeping the previous stamp
        # makes the next tick retry the failed source instead of trusting a
        # cache that was never fully filled.
        "checked_at": cache.get("checked_at") if errors else _stamp(stamp),
        "sources": sources,
        "note": (
            "Positive tool-calling claims from public model directories. "
            "Advertised evidence only; a deployment round-trip outranks it."
        ),
    }
    jsonstore.write_atomic(path, stored)
    return {
        "cached": False,
        "checked_at": stored["checked_at"],
        # A source that failed is named, and its previous claims are still in
        # the cache they were read from.
        "errors": errors,
        "stale": sorted(errors),
        "sources": _source_report(stored),
        "claims": len(index(stored)),
    }


def _source_report(cache: dict) -> dict[str, dict]:
    """Summarize fetched source counts and timestamps for a cache report."""
    report = {}
    sources = cache.get("sources") if isinstance(cache, dict) else None
    if not isinstance(sources, dict):
        return report
    for name, entry in sorted(sources.items()):
        if not isinstance(entry, dict):
            continue
        report[name] = {
            "fetched_at": entry.get("fetched_at"),
            "models": entry.get("models"),
            "claims": len(entry.get("claims") or {}),
        }
    return report


def _same(current, claim: dict) -> bool:
    """Whether a stored claim already says what this fetch says.

    The matched source ids are allowed to move without a rewrite; the fetch
    time is metadata, and rewriting every row for it would churn the registry.
    """
    if not isinstance(current, dict):
        return False
    return (
        str(current.get("status") or "").lower() == contracts.SUPPORTED
        and sorted(str(name) for name in (current.get("sources") or []))
        == sorted(claim["sources"])
    )


def record(client, rows: list[dict], home, *, apply: bool = False,
           limit: int = MAX_PATCHES, now: float | None = None) -> dict:
    """Write cached positive claims onto unverified chat deployments.

    Only the deployment's own metadata is touched: no tier, price or block
    flag. A verified record is never rewritten, and a claim whose sources no
    longer list the model is withdrawn (``status: unknown``) instead of being
    left to admit the model on evidence that was retracted.
    """
    cache = load(home)
    merged = index(cache)
    stamp = time.time() if now is None else now
    report = {
        "checked_at": cache.get("checked_at"),
        "claims": len(merged),
        "limited_to": limit,
        "claimed": 0,
        "verified": 0,
        "unchanged": 0,
        "withdrawn": 0,
        "patched": 0,
        "deferred": 0,
        "errors": {},
    }
    if not merged:
        return report
    pending: list[tuple[str, dict]] = []
    from .limits import is_router
    for row in rows:
        if is_router(row):
            continue
        info = row.get("model_info") or {}
        if info.get("mode") != "chat" or info.get("blocked"):
            continue
        identifier = info.get("id")
        if not isinstance(identifier, str) or not identifier:
            continue
        if contracts.tool_status(info) != contracts.UNKNOWN:
            # A measured answer outranks any directory claim, including an
            # ``unsupported`` one; nothing here may overwrite it.
            report["verified"] += 1
            continue
        current = info.get("tool_calling_advertised")
        claim = claim_for(row, merged)
        if claim is not None:
            report["claimed"] += 1
            if _same(current, claim):
                report["unchanged"] += 1
                continue
            pending.append((identifier, claim))
        elif isinstance(current, dict) and str(
            current.get("status") or ""
        ).lower() == contracts.SUPPORTED:
            report["withdrawn"] += 1
            pending.append((identifier, {
                "status": contracts.UNKNOWN,
                "verified": False,
                "reason": "no_current_source_claim",
                "checked_at": _stamp(stamp),
            }))
    deferred = max(0, len(pending) - limit)
    pending = pending[:limit]
    report["deferred"] = deferred
    if not apply:
        report["planned"] = len(pending)
        return report
    for identifier, claim in pending:
        written = client.patch(
            "/model/" + _quote(identifier) + "/update",
            {"model_info": {"id": identifier, "tool_calling_advertised": claim}},
        )
        status = written.get("error_status") if isinstance(written, dict) else None
        if status is not None:
            report["errors"][identifier] = f"error_{status}"
            continue
        report["patched"] += 1
    return report


def _quote(identifier: str) -> str:
    """Percent-encode a model identifier for a URL path segment."""
    return urllib.parse.quote(identifier, safe="")


def sync(client, rows: list[dict], home, *, prices=None, apply: bool = False,
         force: bool = False, fetcher=None, limit: int = MAX_PATCHES) -> dict:
    """Refresh the directories, then record the claims on the registry."""
    refreshed = refresh(home, force=force, prices=prices, fetcher=fetcher)
    recorded = record(client, rows, home, apply=apply, limit=limit)
    return {"refresh": refreshed, **recorded}
