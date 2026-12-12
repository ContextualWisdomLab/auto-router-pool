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
    value = str(value or "").strip().lower().rsplit("/", 1)[-1].split(":", 1)[0]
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
    return re.sub(r"[^a-z0-9]+", "-", value).strip("-")


def _stamp(now: float) -> str:
    return datetime.datetime.fromtimestamp(now, datetime.timezone.utc).isoformat()


def parse(payload, *, source: str, fetched_at: str, confidence: str = "explicit") -> dict:
    """Validate and flatten a catalogue; malformed input raises closed."""
    raw = payload.get("models") if isinstance(payload, dict) and "models" in payload else payload
    records = []
    if isinstance(raw, dict):
        for model_id, item in raw.items():
            if isinstance(item, dict) and isinstance(item.get("models"), dict):
                # models.dev's provider-nested form: {provider: {models: {id: card}}}.
                for nested_id, card in item["models"].items():
                    if isinstance(card, dict):
                        records.append({**card, "id": f"{model_id}/{nested_id}"})
                    else:
                        records.append(card)
            elif isinstance(item, dict):
                # Accept the compact provider-nested form too: {provider: {model: card}}.
                nested = [(key, value) for key, value in item.items() if isinstance(value, dict)]
                if nested and all(isinstance(value.get("supported_parameters"), list) for _, value in nested):
                    for nested_id, card in nested:
                        records.append({**card, "id": f"{model_id}/{nested_id}"})
                else:
                    records.append({"id": model_id, **item})
            else:
                records.append(item)
    elif isinstance(raw, list):
        records = raw
    else:
        raise ValueError("supported-parameters source must contain models")
    result = {}
    exact = {}
    for item in records:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"].strip():
            raise ValueError("malformed supported-parameters record")
        params = item.get("supported_parameters")
        if not isinstance(params, list) or any(not isinstance(value, str) or not value.strip() for value in params):
            raise ValueError("supported_parameters must be an explicit string list")
        ident = item["id"].strip()
        aliases = item.get("aliases", [])
        if not isinstance(aliases, list) or any(not isinstance(value, str) or not value.strip() for value in aliases):
            raise ValueError("aliases must be a string list")
        entry = {"id": ident, "supported_parameters": list(dict.fromkeys(params)),
                 "source": source, "fetched_at": fetched_at, "match_confidence": confidence}
        canonical = normalize(ident)
        if not canonical:
            raise ValueError("empty canonical model id")
        if ident in exact:
            raise ValueError("duplicate supported-parameters model: " + ident)
        previous = result.get(canonical)
        if previous and previous.get("id") != ident:
            # Keep the ambiguity visible; enrichment must not guess.
            result[canonical] = {"_ambiguous": True, "id": canonical}
        else:
            result[canonical] = {**entry, "_canonical": True}
        exact.setdefault(ident, []).append({**entry, "_canonical": True})
        for key in aliases:
            norm = normalize(key)
            if not norm:
                raise ValueError("empty alias")
            previous = result.get(norm)
            if previous and previous.get("_ambiguous"):
                continue
            # A canonical record always wins over an alias with the same key.
            if previous and previous.get("_canonical"):
                continue
            if previous and previous["id"] != ident:
                result[norm] = {"_ambiguous": True, "id": norm}
            else:
                result[norm] = {**entry, "_canonical": False}
            exact.setdefault(key.strip(), []).append({**entry, "_canonical": False})
    result["_exact"] = exact
    return result


def load(home) -> dict:
    value = jsonstore.read(Path(home) / CACHE_NAME, {}) or {}
    return value if isinstance(value, dict) else {}


def refresh(home, *, url: str | None = None, ttl: int | None = None,
            force: bool = False, fetcher=None, now: float | None = None) -> dict:
    path = Path(home) / CACHE_NAME
    old = load(home)
    source = url or os.environ.get("SUPPORTED_PARAMETERS_URL", DEFAULT_URL)
    stamp = time.time() if now is None else now
    ttl = DEFAULT_TTL_SECONDS if ttl is None else ttl
    age = None
    try:
        age = stamp - datetime.datetime.fromisoformat(str(old["fetched_at"]).replace("Z", "+00:00")).timestamp()
    except (KeyError, TypeError, ValueError):
        pass
    if not force and age is not None and 0 <= age <= ttl and old.get("source") == source and isinstance(old.get("models"), dict):
        return {"cached": True, "source": source, "fetched_at": old["fetched_at"],
                "models": len([key for key in old["models"] if not key.startswith("_")])}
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
        return {"cached": False, "error": str(error)[:200], "models": 0}
    exact = models.pop("_exact", {})
    stored = {"source": source, "fetched_at": fetched_at, "match_confidence": "explicit",
              "models": models, "exact": exact}
    if not jsonstore.write_atomic(path, stored):
        return {"cached": False, "error": "cache_write_failed", "models": 0}
    return {"cached": False, "source": source, "fetched_at": fetched_at,
            "models": len([key for key in models if not key.startswith("_")])}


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
        exact = cache.get("exact", models.get("_exact", {}))
        exact_matches = [item for key in keys if key and key in exact for item in exact[key]]
        canonical_exact = [item for item in exact_matches if item.get("_canonical")]
        alias_exact = [item for item in exact_matches if not item.get("_canonical")]
        if canonical_exact:
            matches = canonical_exact
        elif alias_exact:
            matches = alias_exact
        else:
            matches = [models.get(normalize(key)) for key in keys if normalize(key) in models]
        if any(item and item.get("_ambiguous") for item in matches):
            changes.append({"model": row.get("model_name"), "action": "ambiguous"})
            continue
        canonical = [item for item in matches if item and item.get("_canonical")]
        unique = {item["id"]: item for item in (canonical or matches) if item}
        if not unique:
            unmatched += 1
            continue
        if len(unique) > 1:
            changes.append({"model": row.get("model_name"), "action": "ambiguous"})
            continue
        item = next(iter(unique.values()))
        confidence = ("explicit" if item.get("_canonical") else "alias") if exact_matches else "normalized"
        patch = {"supported_parameters": item["supported_parameters"],
                 "supported_parameters_source": item["source"],
                 "supported_parameters_fetched_at": item["fetched_at"],
                 "supported_parameters_match_confidence": confidence}
        identifier = info.get("id")
        if not identifier:
            changes.append({"model": row.get("model_name"), "action": "no_deployment_id"})
            continue
        if apply:
            result = client.patch(f"/model/{urllib.parse.quote(str(identifier), safe='')}/update", {"model_info": patch})
            if result.get("error_status") is not None:
                changes.append({"model": row.get("model_name"), "action": "failed"})
                continue
        changes.append({"model": row.get("model_name"), "deployment": identifier,
                        "action": "updated" if apply else "would_update", **patch})
    return {**report, "updated": sum(item["action"] in ("updated", "would_update") for item in changes),
            "unmatched": unmatched, "changes": changes}
