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

from . import capabilities, catalog, jsonstore

DEFAULT_URL = "https://openrouter.ai/api/v1/models"
MODELS_DEV_URL = "https://models.dev/api.json"
CACHE_NAME = "supported-parameters.json"
REASONING_CACHE_NAME = "reasoning-capabilities.json"
DEFAULT_TTL_SECONDS = 86400
MAX_BYTES = 64 * 1024 * 1024
_SUFFIXES = ("-openrouter", "-nim", "-thinking", "-fast", "-highspeed", "-free")
_PREFIXES = ("cursor-",)


def normalize(value) -> str:
    """Canonicalize a model identifier for exact catalogue matching."""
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
    """Format a Unix timestamp as the UTC stamp used in source caches."""
    return datetime.datetime.fromtimestamp(now, datetime.timezone.utc).isoformat()


def parse_reasoning(payload, *, source: str, fetched_at: str,
                    confidence: str = "explicit") -> dict:
    """Flatten models.dev's provider-keyed reasoning capability records."""
    if not isinstance(payload, dict):
        raise ValueError("models.dev source must be provider-keyed")
    result = {}
    conflicts = set()
    for provider, entry in payload.items():
        catalog = entry.get("models") if isinstance(entry, dict) else None
        if not isinstance(catalog, dict):
            continue
        for model_id, model in catalog.items():
            if not isinstance(model, dict) or type(model.get("reasoning")) is not bool:
                continue
            ident = str(model.get("id") or model_id).strip()
            canonical = normalize(ident)
            if not canonical:
                continue
            record = {
                "id": ident,
                "provider_id": model_id,
                "provider": str(provider),
                "reasoning": model["reasoning"],
                "reasoning_options": model.get("reasoning_options"),
                "source": source,
                "fetched_at": fetched_at,
                "match_confidence": confidence,
                "_canonical": True,
            }
            result[f"{str(provider).lower()}::{canonical}"] = record
            if canonical in conflicts:
                continue
            prior = result.get(canonical)
            if prior and prior["reasoning"] != record["reasoning"]:
                result.pop(canonical)
                conflicts.add(canonical)
                continue
            result[canonical] = record
    return result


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
                  if isinstance(provider.get("models"), dict)
                  for card in provider["models"].values()
                  if isinstance(card, dict)):
        raise ValueError("unsupported_source_shape: models.dev tool_call is not supported_parameters")
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        records = payload["data"]
    else:
        raw = payload.get("models") if isinstance(payload, dict) and "models" in payload else payload
        if isinstance(raw, dict):
            records = [({"id": model_id, **item} if isinstance(item, dict) else item)
                       for model_id, item in raw.items()]
        elif isinstance(raw, list):
            records = raw
        else:
            raise ValueError("supported-parameters source must contain model records")
    result = {}
    collisions = set()
    for item in records:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"].strip():
            raise ValueError("malformed supported-parameters record")
        if source.startswith("https://openrouter.ai/"):
            ident = item["id"].strip()
            params = item.get("supported_parameters")
            if not isinstance(params, list) or any(
                not isinstance(value, str) or not value.strip() for value in params
            ):
                raise ValueError("supported_parameters must be an explicit string list")
            aliases = [item.get("canonical_slug")] if item.get("canonical_slug") else []
        else:
            params = item.get("supported_parameters")
            aliases = item.get("aliases", [])
            ident = item["id"].strip()
        if not isinstance(params, list) or any(not isinstance(value, str) or not value.strip() for value in params):
            raise ValueError("supported_parameters must be an explicit string list")
        aliases = aliases or []
        if not isinstance(aliases, list) or any(not isinstance(value, str) or not value.strip() for value in aliases):
            raise ValueError("aliases must be a string list")
        entry = {"id": ident, "supported_parameters": list(dict.fromkeys(params)),
                 "source": source, "fetched_at": fetched_at, "match_confidence": confidence}
        canonical = normalize(ident)
        if not canonical:
            raise ValueError("empty canonical model id")
        previous = result.get(canonical)
        if previous and previous["id"] != ident:
            collisions.add(canonical)
            result.pop(canonical, None)
            continue
        if canonical in collisions:
            continue
        result[canonical] = {**entry, "_canonical": True}
        for key in aliases:
            norm = normalize(key)
            if not norm:
                raise ValueError("empty alias")
            previous = result.get(norm)
            if previous and previous["id"] != ident:
                collisions.add(norm)
                result.pop(norm, None)
                continue
            if norm in collisions:
                continue
            # A canonical record always wins over an alias with the same key.
            if previous and previous.get("_canonical"):
                continue
            result[norm] = {**entry, "_canonical": False}
    return result


def load(home, name: str = CACHE_NAME) -> dict:
    """Read one parameter-source cache, returning an empty mapping if invalid."""
    value = jsonstore.read(Path(home) / name, {}) or {}
    return value if isinstance(value, dict) else {}


def _source(url: str | None) -> str:
    return str(url or os.environ.get("SUPPORTED_PARAMETERS_URL") or DEFAULT_URL)


def cache_stamp(cache: dict, source: str) -> float | None:
    """When a cache was fetched, or ``None`` when it is not evidence for ``source``.

    A cache is evidence only for the catalogue it was read from, with a
    readable stamp and a model mapping. ``refresh`` and ``enrich`` share this
    one verdict so a cache refresh rejects is never applied by enrich.
    """
    if not isinstance(cache.get("models"), dict) or cache.get("source") != source:
        return None
    stamp = cache.get("fetched_at")
    if not isinstance(stamp, str):
        return None
    try:
        return datetime.datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def refresh(home, *, url: str | None = None, ttl: int | None = None,
            force: bool = False, fetcher=None, now: float | None = None,
            name: str = CACHE_NAME, parser=parse) -> dict:
    """Fetch, validate, and cache a parameter catalogue unless its cache is fresh."""
    path = Path(home) / name
    old = load(home, name)
    stamp = time.time() if now is None else now
    ttl = DEFAULT_TTL_SECONDS if ttl is None else ttl
    source = _source(url)
    # An invalid cache is neither fresh nor a stale fallback.
    fetched = cache_stamp(old, source)
    cache_valid = fetched is not None
    age = stamp - fetched if cache_valid else None
    if name != REASONING_CACHE_NAME and not force and age is not None and 0 <= age < ttl:
        return {"cached": True, "fetched_at": old["fetched_at"], "models": len(old["models"])}
    try:
        if fetcher:
            payload = fetcher(source)
        else:
            request = urllib.request.Request(source or DEFAULT_URL, headers={"Accept": "application/json", "User-Agent": "auto-router-pool"})
            with urllib.request.urlopen(request, timeout=45) as response:
                raw = response.read(MAX_BYTES + 1)
            if len(raw) > MAX_BYTES:
                raise ValueError("JSON response exceeds 64 MiB")
            payload = json.loads(raw)
        fetched_at = _stamp(stamp)
        models = parser(payload, source=source, fetched_at=fetched_at)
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
           url: str | None = None, now: float | None = None, fetcher=None) -> dict:
    """Match cached capability records to registry rows and optionally persist patches."""
    report = refresh(home, url=url, force=refresh_source, now=now, fetcher=fetcher)
    reasoning_report = refresh(
        home, url=MODELS_DEV_URL, force=refresh_source, now=now, fetcher=fetcher,
        name=REASONING_CACHE_NAME, parser=parse_reasoning,
    )
    cache = load(home)
    models = cache["models"] if cache_stamp(cache, _source(url)) is not None else {}
    reasoning_cache = load(home, REASONING_CACHE_NAME)
    reasoning_models = (
        reasoning_cache["models"]
        if cache_stamp(reasoning_cache, MODELS_DEV_URL) is not None else {}
    )
    changes, unmatched, reasoning_unmatched, ambiguous, written = [], 0, 0, 0, {}
    coverage = {
        "registry_rows": len(rows),
        "supported_openai_params_present": sum(
            bool((row.get("model_info") or {}).get("supported_openai_params"))
            for row in rows
        ),
        "supported_parameters_present": sum(
            "supported_parameters" in (row.get("model_info") or {})
            for row in rows
        ),
        "openrouter_routes": 0,
        "reasoning_known": sum(
            type((row.get("model_info") or {}).get("supports_reasoning")) is bool
            or bool((row.get("model_info") or {}).get("reasoning_effort_levels"))
            for row in rows
        ),
    }
    from .limits import is_router
    for row in rows:
        if is_router(row):
            continue
        info = row.get("model_info") or {}
        params = row.get("litellm_params") or {}
        route = str(params.get("model") or "")
        provider = str(params.get("custom_llm_provider") or route.split("/", 1)[0]).lower()
        keys = [row.get("model_name"), info.get("catalog_slug"), route]
        if provider == "openrouter":
            coverage["openrouter_routes"] += 1
            keys.extend((params.get("model") or "").split("/"))
        normalized_keys = {normalize(key) for key in keys if normalize(key)}
        route_identity = str(params.get("model") or "").split("/")
        if provider == "openrouter" and len(route_identity) > 1:
            normalized_keys.update(normalize(value) for value in route_identity[1:])
        reasoning_matches = [
            item for item in reasoning_models.values()
            if isinstance(item, dict) and normalize(item.get("id")) in normalized_keys
        ]
        route_provider = provider
        if provider == "openrouter" and len(route_identity) > 2:
            route_provider = route_identity[1].lower()
        reasoning_matches = [
            item for item in reasoning_matches
            if str(item.get("provider") or "").lower() == route_provider
        ]
        reasoning_unique = {item["id"]: item for item in reasoning_matches}
        if len(reasoning_unique) > 1:
            ambiguous += 1
            changes.append({"model": row.get("model_name"), "action": "ambiguous_reasoning"})
        elif len(reasoning_unique) == 1:
            item = next(iter(reasoning_unique.values()))
            route_id = str(params.get("model") or "").split("/")
            upstream_id = "/".join(route_id[1:]) if provider == "openrouter" else "/".join(route_id)
            if provider == "anthropic" and upstream_id.startswith("claude-"):
                upstream_ids = {upstream_id, "anthropic." + upstream_id}
            elif provider in ("openai", "azure"):
                upstream_ids = {upstream_id, "openai." + upstream_id}
            else:
                upstream_ids = {upstream_id}
            model_candidates = [
                value for value in (item.get("id"), item.get("provider_id"))
                if value and normalize(value) in {normalize(candidate) for candidate in upstream_ids}
            ]
            source_identity_matches = bool(model_candidates)
            route_provider = provider
            if provider == "openrouter" and len(route_id) > 2:
                route_provider = route_id[1].lower()
            elif provider not in ("", "openrouter") and len(route_id) > 1:
                route_provider = route_id[0].lower()
            same_provider = route_provider == str(item.get("provider") or "").lower()
            if same_provider and source_identity_matches and "supports_reasoning" not in info:
                patch = {
                    "supports_reasoning": item["reasoning"],
                    "supports_reasoning_source": {
                        "source": item["source"], "model": item["id"],
                        "provider": item["provider"], "fetched_at": item["fetched_at"],
                    },
                }
                stated = []
                for option in item.get("reasoning_options") or []:
                    if isinstance(option, dict) and option.get("type") == "effort":
                        stated.extend(option.get("values") or [])
                # Only rungs on the known ladder are stored, in ladder
                # order; an unknown spelling is not evidence a deployment
                # accepts that effort.
                levels = [
                    rung for rung in capabilities.EFFORT_ORDER if rung in stated
                ]
                if levels and "reasoning_effort_levels" not in info:
                    patch["reasoning_effort_levels"] = levels
                identifier = info.get("id")
                allowed = catalog.reasoning_effort_allowed(
                    params, {**info, **patch}
                )
                failed = False
                if identifier and apply:
                    request = {"model_info": patch}
                    if allowed is not params:
                        request["litellm_params"] = {
                            "allowed_openai_params": allowed["allowed_openai_params"],
                        }
                    result = client.patch(
                        f"/model/{urllib.parse.quote(str(identifier), safe='')}/update",
                        request,
                    )
                    failed = not isinstance(result, dict) or result.get("error_status") is not None
                    if failed:
                        # The parameter backfill below is independent and still runs.
                        changes.append({"model": row.get("model_name"), "action": "failed_reasoning"})
                    else:
                        written.setdefault(str(identifier), set()).update(patch)
                if not failed:
                    changes.append({"model": row.get("model_name"), "deployment": identifier,
                                    "action": "reasoning_updated" if apply else "would_update_reasoning",
                                    **patch,
                                    **({"allowed_openai_params": allowed["allowed_openai_params"]}
                                       if allowed is not params else {})})
        elif not reasoning_unique:
            reasoning_unmatched += 1
        if provider != "openrouter":
            continue
        if info.get("supported_parameters"):
            continue
        route_parts = route.split("/")
        parameter_keys = keys + (route_parts[1:] if provider == "openrouter" else [])
        matches = [models.get(normalize(key)) for key in parameter_keys
                   if normalize(key) and normalize(key) in models]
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
            written.setdefault(str(identifier), set()).update(patch)
        changes.append({"model": row.get("model_name"), "deployment": identifier,
                        "action": "updated" if apply else "would_update", **patch})
    readback = None
    if apply and written:
        response = client.get("/model/info")
        status = response.get("error_status") if isinstance(response, dict) else None
        if status is not None:
            changes.append({"action": "readback_failed", "status": status})
        else:
            by_id = {
                str((item.get("model_info") or {}).get("id")): item
                for item in response.get("data", [])
            }
            expected = {}
            for change in changes:
                identifier = str(change.get("deployment") or "")
                if identifier not in written or change.get("action") not in (
                    "updated", "reasoning_updated"
                ):
                    continue
                expected.setdefault(identifier, {}).update({
                    key: value for key, value in change.items()
                    if key in written[identifier]
                })
            readback = {
                identifier: identifier in by_id and all(
                    (by_id[identifier].get("model_info") or {}).get(field) == value
                    for field, value in expected.get(identifier, {}).items()
                )
                for identifier in written
            }
            for identifier, verified in readback.items():
                if not verified:
                    changes.append({"action": "readback_mismatch", "deployment": identifier})
    coverage["reasoning_matched"] = sum(
        change.get("action") in ("would_update_reasoning", "reasoning_updated")
        for change in changes
    )
    coverage["parameter_matched"] = sum(
        change.get("action") in ("would_update", "updated")
        for change in changes
    )
    return {**report, "reasoning_source": reasoning_report,
            "coverage": coverage,
            "reasoning_unmatched": reasoning_unmatched,
            "ambiguous": ambiguous,
            "updated": sum(item["action"] in (
                "updated", "would_update", "reasoning_updated", "would_update_reasoning"
            ) for item in changes),
            "unmatched": unmatched, "readback": readback, "changes": changes}
