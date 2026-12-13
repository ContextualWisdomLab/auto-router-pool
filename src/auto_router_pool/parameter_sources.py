"""Read-only supported-parameter catalogue and registry enrichment."""
from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
import re
import time
import urllib.request
import urllib.parse

from . import jsonstore

DEFAULT_URL = "https://models.dev/api.json"
CACHE_NAME = "supported-parameters.json"
DEFAULT_TTL_SECONDS = 86400
MAX_BYTES = 64 * 1024 * 1024
_SUFFIXES = ("-openrouter", "-nim", "-thinking", "-fast", "-highspeed", "-free")
_PREFIXES = ("cursor-",)


def normalize(value) -> str:
    """Normalize an id while preserving provider identity."""
    value = str(value or "").strip().lower().split(":", 1)[0]
    changed = True
    while changed:
        changed = False
        for suffix in _SUFFIXES:
            if value.endswith(suffix) and len(value) > len(suffix):
                value = value[:-len(suffix)]
                changed = True
                break
    for prefix in _PREFIXES:
        if value.startswith(prefix):
            value = value[len(prefix):]
    parts = [re.sub(r"[^a-z0-9]+", "-", part).strip("-") for part in value.split("/")]
    return "/".join(part for part in parts if part)


def _stamp(now: float) -> str:
    return datetime.datetime.fromtimestamp(now, datetime.timezone.utc).isoformat()


def parse(payload, *, source: str, fetched_at: str, confidence: str = "explicit") -> dict:
    """Validate an explicit parameter catalogue; never infer from ``tool_call``."""
    # models.dev's provider -> models -> card shape has tool_call, not the
    # supported_parameters contract.  Treat it as an unsupported source rather
    # than silently converting a boolean into a parameter list.
    if isinstance(payload, dict) and any(
        isinstance(v, dict) and isinstance(v.get("models"), dict)
        for v in payload.values()
    ) and not any("supported_parameters" in (card or {})
                   for provider in payload.values() if isinstance(provider, dict)
                   for card in (provider.get("models") or {}).values()
                   if isinstance(card, dict)):
        raise ValueError("unsupported_source_shape: models.dev tool_call is not supported_parameters")
    raw = payload.get("models") if isinstance(payload, dict) and "models" in payload else payload
    records = []
    if isinstance(raw, dict):
        for model_id, item in raw.items():
            if isinstance(item, dict):
                records.append({"id": model_id, **item})
    elif isinstance(raw, list):
        records = raw
    else:
        raise ValueError("supported-parameters source must contain models")
    if not records:
        raise ValueError("supported-parameters source contains no records")
    result = {}
    for item in records:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"].strip():
            raise ValueError("malformed supported-parameters record")
        params = item.get("supported_parameters")
        if not isinstance(params, list) or any(not isinstance(v, str) or not v.strip() for v in params):
            raise ValueError("supported_parameters must be an explicit string list")
        ident = item["id"].strip()
        aliases = item.get("aliases", [])
        if not isinstance(aliases, list) or any(not isinstance(v, str) or not v.strip() for v in aliases):
            raise ValueError("aliases must be a string list")
        entry = {"id": ident, "supported_parameters": list(dict.fromkeys(params)),
                 "source": source, "fetched_at": fetched_at, "match_confidence": confidence}
        keys = [normalize(ident), *[normalize(v) for v in aliases]]
        if any(not key for key in keys):
            raise ValueError("empty canonical model id or alias")
        for key in keys:
            previous = result.get(key)
            if previous and previous["id"] != ident:
                raise ValueError("ambiguous supported-parameters alias: " + key)
            # Canonical records win regardless of input order.
            result[key] = {**entry, "_canonical": key == normalize(ident)}
    # Restore canonical precedence after aliases, independent of input order.
    for item in list(result.values()):
        result[normalize(item["id"])] = {**item, "_canonical": True}
    return result


def load(home) -> dict:
    value = jsonstore.read(Path(home) / CACHE_NAME, {}) or {}
    return value if isinstance(value, dict) else {}


def refresh(home, *, url: str | None = None, ttl: int | None = None,
            force: bool = False, fetcher=None, now: float | None = None) -> dict:
    path = Path(home) / CACHE_NAME
    old = load(home)
    stamp = time.time() if now is None else now
    ttl = DEFAULT_TTL_SECONDS if ttl is None else ttl
    age = None
    try:
        age = stamp - datetime.datetime.fromisoformat(str(old["fetched_at"]).replace("Z", "+00:00")).timestamp()
    except (KeyError, TypeError, ValueError):
        pass
    cache_valid = isinstance(old.get("models"), dict) and isinstance(old.get("fetched_at"), str)
    if not force and age is not None and 0 <= age < ttl and cache_valid:
        return {"cached": True, "fetched_at": old["fetched_at"], "models": len(old["models"])}
    source = url or os.environ.get("SUPPORTED_PARAMETERS_URL", DEFAULT_URL)
    try:
        if fetcher:
            payload = fetcher(source)
        else:
            request = urllib.request.Request(source, headers={"Accept": "application/json", "User-Agent": "auto-router-pool"})
            with urllib.request.urlopen(request, timeout=45) as response:
                raw = response.read(MAX_BYTES + 1)
            if len(raw) > MAX_BYTES:
                raise ValueError("JSON response exceeds 64 MiB")
            payload = json.loads(raw)
        fetched_at = _stamp(stamp)
        models = parse(payload, source=source, fetched_at=fetched_at)
    except Exception as error:
        # A network outage must not erase usable evidence.  Keep the old cache
        # explicitly marked stale; malformed caches remain fail-closed.
        if cache_valid:
            return {"cached": True, "stale": True, "source": old.get("source"),
                    "fetched_at": old["fetched_at"], "models": len(old["models"]),
                    "error": str(error)[:200]}
        return {"cached": False, "error": str(error)[:200], "models": 0}
    stored = {"source": source, "fetched_at": fetched_at, "match_confidence": "explicit", "models": models}
    jsonstore.write_atomic(path, stored)
    return {"cached": False, "source": source, "fetched_at": fetched_at, "models": len(models)}


def enrich(client, rows: list[dict], home, *, apply: bool = False, refresh_source: bool = False,
           url: str | None = None, now: float | None = None) -> dict:
    report = refresh(home, url=url, force=refresh_source, now=now)
    if report.get("error"):
        return {**report, "updated": 0, "unmatched": 0, "ambiguous": 0}
    cache = load(home)
    models = cache.get("models") if isinstance(cache.get("models"), dict) else {}
    changes, unmatched = [], 0
    for row in rows:
        info = row.get("model_info") or {}
        if "supported_parameters" in info:
            continue
        keys = [row.get("model_name"), info.get("base_model"), (row.get("litellm_params") or {}).get("model")]
        exact = [models.get(normalize(key)) for key in keys if normalize(key) in models]
        # Bare ids are only a compatibility fallback and are accepted when
        # they resolve to one provider-qualified record, never by overwrite.
        matches = exact
        if not matches:
            bare = {normalize(str(key).rsplit("/", 1)[-1]) for key in keys if key}
            matches = [item for key, item in models.items()
                       if key.rsplit("/", 1)[-1] in bare and item.get("_canonical")]
        canonical = [item for item in matches if item and item.get("_canonical")]
        unique = {item["id"]: item for item in (canonical or matches) if item}
        if not unique:
            unmatched += 1
            continue
        if len(unique) > 1:
            changes.append({"model": row.get("model_name"), "action": "ambiguous"})
            continue
        item = next(iter(unique.values()))
        patch = {"supported_parameters": item["supported_parameters"],
                 "supported_parameters_source": item["source"],
                 "supported_parameters_fetched_at": item["fetched_at"],
                 "supported_parameters_match_confidence": item["match_confidence"]}
        identifier = info.get("id")
        if not identifier:
            continue
        if apply:
            result = client.patch(f"/model/{urllib.parse.quote(str(identifier), safe='')}/update", {"model_info": patch})
            if not isinstance(result, dict) or result.get("error_status") is not None:
                changes.append({"model": row.get("model_name"), "action": "failed"})
                continue
            readback = client.get("/model/info")
            found = next((r for r in (readback.get("data") or [])
                          if str((r.get("model_info") or {}).get("id")) == str(identifier)), None)
            stored = (found or {}).get("model_info") or {}
            if stored.get("supported_parameters") != patch["supported_parameters"]:
                changes.append({"model": row.get("model_name"), "deployment": identifier,
                                "action": "unverified", "error": "readback_missing"})
                continue
        changes.append({"model": row.get("model_name"), "deployment": identifier,
                        "action": "updated" if apply else "would_update", **patch})
    return {**report, "updated": sum(item["action"] in ("updated", "would_update") for item in changes),
            "unmatched": unmatched, "changes": changes}
