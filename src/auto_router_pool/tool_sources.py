"""Fill missing tool-calling claims from public model catalogues.

LiteLLM's ``supports_function_calling`` is a model-level claim, not a measured
round-trip. The router already treats an affirmative claim as weaker evidence
than a verified probe, but many registered deployments have no claim at all:
the catalogue that registered them did not copy it. A tool-required tier then
sees ``unknown`` and excludes an otherwise usable model.

This pass closes that gap from public catalogues and from the providers'
own model lists:

* models.dev ``api.json``: ``tool_call`` is an explicit boolean per model.
* OpenRouter ``/api/v1/models``: ``supported_parameters`` contains ``tools``
  when the model supports function calling.
* Mistral ``/v1/models``: ``capabilities.function_calling`` is a boolean per
  model, served by the provider itself.
* Cohere ``/v1/models``: ``features`` contains ``tools`` when the model
  supports tool use.

A provider catalogue is read only when its key is configured
(``MISTRAL_API_KEY``, ``COHERE_API_KEY``); without one the source is reported
as skipped instead of failing the run. Other providers do not publish an
explicit client-tool capability in their model list, so they are deliberately
not used: a list that merely repeats a name is not evidence of tool support.

Only an affirmative value is written. Absence is unknown, not a denial, and an
explicit ``false`` is never turned into ``true``. A stored boolean is
authoritative and is never overwritten, and a verified ``tool_calling`` record
is left alone. These rules keep the enrichment a fill-only pass: it can admit
a model whose card advertises tools, but it cannot overrule evidence the
gateway already has.

Matching is exact after removing transport/vendor prefixes and routing suffixes.
No fuzzy name matching is used: attributing one model's tools to another is
worse than leaving the deployment unknown. When the two sources disagree, the
row is left alone.

References (checked 2026-12-06):

* models.dev API and model fields -- ``tool_call``.
  https://github.com/anomalyco/models.dev
* OpenRouter model object -- ``supported_parameters`` with ``tools``.
  https://openrouter.ai/docs/guides/overview/models
* LiteLLM function-calling support flag.
  https://docs.litellm.ai/docs/completion/function_call
"""
from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

from . import catalog

MODELS_DEV_URL = "https://models.dev/api.json"
OPENROUTER_URL = "https://openrouter.ai/api/v1/models"
SOURCES = (
    ("models_dev", MODELS_DEV_URL),
    ("openrouter", OPENROUTER_URL),
)

# Provider-native catalogues. Each exposes an explicit capability field, so a
# match is an affirmative claim rather than an inference from the model name.
# ``key_env`` names the credential; a missing key skips only that source.
PROVIDER_SOURCES = (
    {
        "name": "mistral",
        "url": "https://api.mistral.ai/v1/models",
        "key_env": "MISTRAL_API_KEY",
        "kind": "mistral",
    },
    {
        "name": "cohere",
        "url": "https://api.cohere.com/v1/models?page_size=1000",
        "key_env": "COHERE_API_KEY",
        "kind": "cohere",
    },
)
COHERE_PAGE_LIMIT = 10
CACHE_TTL_SECONDS = 24 * 60 * 60
MAX_BYTES = 64 * 1024 * 1024
FETCH_TIMEOUT = 45

# Prefixes that name a transport or a publisher rather than part of the model
# id. They are removed one at a time so ``openrouter/anthropic/claude-x`` and
# ``anthropic/claude-x`` reach the same catalogue key.
ROUTING_PREFIXES = frozenset({
    "openrouter", "azure", "azure_ai", "bedrock", "vertex", "vertex_ai",
    "litellm", "hosted_vllm", "ollama", "lm_studio", "custom", "openai",
    "anthropic", "google", "gemini", "xai", "x-ai", "deepseek", "moonshot",
    "moonshotai", "zai", "z-ai", "mistral", "mistralai", "meta", "meta-llama",
    "qwen", "alibaba", "cohere", "nvidia", "perplexity", "bytedance",
    "inclusionai", "tencent", "minimax", "baidu", "zhipu", "openrouter",
})

# ``aa_base_model`` and ``benchmark_base`` are scoring hints borrowed for an
# Artificial Analysis page, not statements about which model the deployment
# serves. Matching tools through them would let a benchmark alias lend tools to
# an unrelated route, so only identity fields are used.
ROW_ID_FIELDS = (
    "base_model", "credential_auto_sync_model_id", "lmstudio_model_id",
)


def _now_iso(now: float | None = None) -> str:
    """Format the supplied epoch time, or the current time, as an ISO UTC timestamp."""
    return datetime.datetime.fromtimestamp(
        time.time() if now is None else now, datetime.timezone.utc
    ).isoformat()


def _atomic(path: Path, value) -> None:
    """Persist sorted JSON through a temporary sibling and atomically replace the cache file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(value, handle, ensure_ascii=False, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _get_json(url: str, headers: dict | None = None) -> dict:
    """Fetch a size-limited JSON object using the catalogue timeout and caller headers."""
    request = urllib.request.Request(
        url, headers={"User-Agent": "auto-router-pool/tool-calling", **(headers or {})}
    )
    with urllib.request.urlopen(request, timeout=FETCH_TIMEOUT) as response:
        raw = response.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError(f"catalogue {url} exceeds {MAX_BYTES} bytes")
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError(f"catalogue {url} is not a JSON object")
    return payload


def _cache_path(home: Path, name: str) -> Path:
    """Locate a named source snapshot beneath the tool-calling cache directory."""
    return Path(home) / "tool-calling-sources" / f"{name}.json"


def load_sources(home: Path, *, refresh: bool = False, fetch=None,
                 now: float | None = None,
                 keys: dict | None = None) -> tuple[dict, dict]:
    """Load every catalogue from cache or network, never failing the run.

    A failed fetch falls back to a stale cache when one exists. A source that
    has neither a cache nor a response is reported and skipped; the other
    sources can still fill rows, because a partial search is better than no
    search as long as the missing source is named. A provider catalogue whose
    key is not configured is skipped explicitly, not reported as an error.
    """
    fetch = fetch or _get_json
    configured_keys: dict = dict(os.environ) if keys is None else keys
    timestamp = time.time() if now is None else float(now)
    payloads: dict = {}
    status: dict = {}
    for name, url in SOURCES:
        _load_one(name, url, None, home, payloads, status, fetch, timestamp,
                  refresh, "plain")
    for spec in PROVIDER_SOURCES:
        key = str(configured_keys.get(spec["key_env"]) or "")
        if not key:
            status[spec["name"]] = {
                "url": spec["url"], "state": "skipped",
                "reason": "no_key", "key_env": spec["key_env"],
            }
            continue
        _load_one(
            spec["name"], spec["url"], {"Authorization": "Bearer " + key},
            home, payloads, status, fetch, timestamp, refresh, spec["kind"],
        )
    return payloads, status


def _load_one(name: str, url: str, headers: dict | None, home: Path,
              payloads: dict, status: dict, fetch, timestamp: float,
              refresh: bool, kind: str) -> None:
    """Load a fresh source snapshot or retain stale cached evidence when refresh fails."""
    path = _cache_path(home, name)
    cached = None
    cached_at = 0.0
    if path.exists():
        try:
            record = json.loads(path.read_text())
            if isinstance(record, dict) and isinstance(record.get("payload"), dict):
                cached = record["payload"]
                cached_at = float(record.get("fetched_at") or 0)
        except (OSError, ValueError, TypeError):
            cached = None
    if cached is not None and not refresh and timestamp - cached_at < CACHE_TTL_SECONDS:
        payloads[name] = cached
        status[name] = {"url": url, "state": "cached", "models": _size(name, cached)}
        return
    try:
        payload = _fetch_payload(fetch, url, headers, kind)
        if not isinstance(payload, dict):
            raise ValueError("payload is not an object")
        _atomic(path, {"fetched_at": timestamp, "payload": payload})
        payloads[name] = payload
        status[name] = {"url": url, "state": "fetched", "models": _size(name, payload)}
    except (OSError, ValueError, TypeError, TimeoutError,
            urllib.error.URLError) as error:
        if cached is not None:
            payloads[name] = cached
            status[name] = {
                "url": url, "state": "stale", "models": _size(name, cached),
                "error": f"{type(error).__name__}: {str(error)[:120]}",
            }
        else:
            status[name] = {
                "url": url, "state": "error",
                "error": f"{type(error).__name__}: {str(error)[:120]}",
            }


def _fetch_payload(fetch, url: str, headers: dict | None, kind: str) -> dict:
    """One source's payload; Cohere's model list is merged across pages."""
    payload = fetch(url) if headers is None else fetch(url, headers=headers)
    if kind != "cohere" or not isinstance(payload, dict):
        return payload
    models = list(payload.get("models") or [])
    token = payload.get("next_page_token")
    pages = 1
    while token and pages < COHERE_PAGE_LIMIT:
        page = fetch(
            url + "&page_token=" + urllib.parse.quote(str(token)),
            headers=headers,
        )
        if not isinstance(page, dict):
            break
        models.extend(page.get("models") or [])
        token = page.get("next_page_token")
        pages += 1
    return {"models": models}


def _size(name: str, payload: dict) -> int:
    """Count model records using the source catalogue's declared container shape."""
    if name == "models_dev":
        return sum(
            len((entry or {}).get("models") or {})
            for entry in payload.values() if isinstance(entry, dict)
        )
    if name == "cohere":
        models = payload.get("models")
        return len(models) if isinstance(models, list) else 0
    data = payload.get("data")
    return len(data) if isinstance(data, list) else 0


def _variants(*values) -> set[str]:
    """Exact catalogue keys for a model id, without fuzzy matching."""
    found: set[str] = set()
    for value in values:
        text = str(value or "").strip().lower()
        if not text:
            continue
        text = re.sub(r":(free|batch)$", "", text)
        text = catalog.strip_routing_suffix(text)
        found.add(text)
        parts = text.split("/")
        while len(parts) > 1 and parts[0] in ROUTING_PREFIXES:
            parts = parts[1:]
            found.add("/".join(parts))
    return found


def _add(index: dict, keys: set[str], truth: bool, source: str,
         model_id: str) -> None:
    """Index a source model's tool-support claim under each normalized identity key."""
    for key in keys:
        index.setdefault(key, []).append((truth, source, model_id))


def models_dev_index(payload: dict) -> dict:
    """``{key: [(truth, source, model_id), ...]}`` from models.dev."""
    index: dict = {}
    for provider, entry in payload.items():
        if not isinstance(entry, dict):
            continue
        models = entry.get("models")
        if not isinstance(models, dict):
            continue
        for model in models.values():
            if not isinstance(model, dict):
                continue
            truth = model.get("tool_call")
            if not isinstance(truth, bool):
                continue
            model_id = str(model.get("id") or "")
            canonical = str(model.get("canonical_model_id") or model_id)
            keys = _variants(
                model_id, canonical,
                f"{provider}/{model_id}" if model_id else "",
            )
            _add(index, keys, truth, "models.dev", canonical or model_id)
    return index


def openrouter_index(payload: dict) -> dict:
    """``{key: [(truth, source, model_id), ...]}`` from OpenRouter."""
    index: dict = {}
    rows = payload.get("data")
    if not isinstance(rows, list):
        return index
    for model in rows:
        if not isinstance(model, dict):
            continue
        params = model.get("supported_parameters")
        if not isinstance(params, list):
            continue
        truth = any(str(item).strip().lower() == "tools" for item in params)
        model_id = str(model.get("id") or "")
        keys = _variants(model_id, model.get("canonical_slug"))
        _add(index, keys, truth, "openrouter", model_id)
    return index


def mistral_index(payload: dict) -> dict:
    """``{key: [(truth, source, model_id), ...]}`` from Mistral's model list."""
    index: dict = {}
    rows = payload.get("data")
    if not isinstance(rows, list):
        return index
    for model in rows:
        if not isinstance(model, dict):
            continue
        caps = model.get("capabilities")
        if not isinstance(caps, dict):
            continue
        truth = caps.get("function_calling")
        if not isinstance(truth, bool):
            continue
        model_id = str(model.get("id") or "")
        aliases = model.get("aliases")
        keys = _variants(
            model_id,
            *(aliases if isinstance(aliases, list) else ()),
        )
        _add(index, keys, truth, "mistral", model_id)
    return index


def cohere_index(payload: dict) -> dict:
    """``{key: [(truth, source, model_id), ...]}`` from Cohere's model list."""
    index: dict = {}
    rows = payload.get("models")
    if not isinstance(rows, list):
        return index
    for model in rows:
        if not isinstance(model, dict):
            continue
        features = model.get("features")
        if not isinstance(features, list):
            continue
        truth = any(str(item).strip().lower() == "tools" for item in features)
        model_id = str(model.get("name") or "")
        _add(index, _variants(model_id), truth, "cohere", model_id)
    return index


def _lookup(index: dict, keys: set[str]) -> tuple[bool, str, str] | None:
    """One source's evidence for these keys, or ``None`` if absent/ambiguous."""
    found: list[tuple[bool, str, str]] = []
    for key in keys:
        found.extend(index.get(key) or ())
    truths = {item[0] for item in found}
    if len(truths) != 1:
        # No match, or the same id appears with conflicting claims. Neither is
        # evidence strong enough to write a deployment flag.
        return None
    truth = next(iter(truths))
    ordered = sorted(found, key=lambda item: item[2])
    return truth, ordered[0][1], ordered[0][2]


def row_keys(row: dict) -> set[str]:
    """Collect normalized model identities from registry metadata, upstream route and public name."""
    info = row.get("model_info") or {}
    params = row.get("litellm_params") or {}
    values = [info.get(name) for name in ROW_ID_FIELDS]
    values.extend((params.get("model"), row.get("model_name")))
    return _variants(*values)


# Models whose *product contract* is a tool call rather than chat prose. They
# need no round-trip to know they take tools, and an ordinary probe's "final
# answer" rule can misread them: ScaleDown's ``toolcall`` is a constrained
# decoder that always returns exactly one schema-valid call and may leave the
# follow-up empty (https://docs.scaledown.ai/api-reference/toolcall-overview).
TOOL_SPECIALISTS = {
    "scaledown/toolcall": "https://docs.scaledown.ai/api-reference/toolcall-overview",
    "toolcall": "https://docs.scaledown.ai/api-reference/toolcall-overview",
}


def specialist_model(row: dict) -> str | None:
    """The specialist id this row serves exactly, or ``None``.

    Exact keys only, after a transport prefix is removed. A suffix is never
    read as evidence: a model whose name merely ends in a tool-ish word is not
    a specialist.
    """
    # The display group name is not an identity: a route registered under the
    # group "toolcall" may serve gpt-5. Only the deployment's own model id and
    # the catalogue hints count.
    info = row.get("model_info") or {}
    params = row.get("litellm_params") or {}
    values = [info.get(name) for name in ROW_ID_FIELDS]
    values.append(params.get("model"))
    for key in sorted(_variants(*values)):
        if key in TOOL_SPECIALISTS:
            return key
    return None


# A route prefix that names the provider whose own catalogue can speak for it.
# The provider's claim is preferred when it agrees with the aggregators.
ROUTE_SOURCES = {
    "openrouter": "openrouter",
    "mistral": "mistral",
    "mistralai": "mistral",
    "cohere": "cohere",
}


def evidence(row: dict, indexes: dict) -> tuple[bool, str, str] | None:
    """Combined evidence for one row: affirmative only, conflicts skipped."""
    keys = row_keys(row)
    if not keys:
        return None
    found = []
    for name, index in indexes.items():
        item = _lookup(index, keys)
        if item is not None:
            found.append(item)
    truths = {item[0] for item in found}
    if len(truths) != 1 or truths != {True}:
        return None
    # Prefer the source that speaks for the route itself, then a deterministic
    # order. Every source agreed on the affirmative value to get here.
    route = str((row.get("litellm_params") or {}).get("model") or "").lower()
    preferred = ROUTE_SOURCES.get(route.split("/", 1)[0], "models_dev")
    found.sort(key=lambda item: (item[1] != preferred, item[1], item[2]))
    return found[0]


def plan(rows: list[dict], payloads: dict, checked_at: str) -> dict:
    """Plan fill-only patches for rows with no stored function-calling flag."""
    indexers = {
        "models_dev": models_dev_index,
        "openrouter": openrouter_index,
        "mistral": mistral_index,
        "cohere": cohere_index,
    }
    indexes = {}
    for name, build in indexers.items():
        payload = payloads.get(name)
        if isinstance(payload, dict):
            index = build(payload)
            if index:
                indexes[name] = index
    actions = []
    already = 0
    unmatched = []
    skipped_mode = 0
    seen_ids: set[str] = set()
    from .limits import is_router
    for row in rows:
        if is_router(row):
            continue
        info = row.get("model_info") or {}
        if info.get("mode") not in (None, "chat") or info.get("blocked"):
            skipped_mode += 1
            continue
        if isinstance(info.get("supports_function_calling"), bool):
            already += 1
            continue
        record = info.get("tool_calling")
        if isinstance(record, dict) and record.get("verified") is True:
            # A round-trip already measured this deployment. Adding a public
            # claim beside it would at best be redundant and at worst
            # contradict a verified ``unsupported`` result.
            already += 1
            continue
        item = evidence(row, indexes)
        method = "public_catalogue"
        doc = None
        if item is None:
            # A specialist's contract is the tool call itself; its own product
            # documentation is the evidence, not a round-trip that expects prose
            # the model never produces.
            key = specialist_model(row)
            if key is None:
                if len(unmatched) < 100:
                    unmatched.append(row.get("model_name"))
                continue
            item = (True, "tool_specialist", key)
            method = "tool_specialist"
            doc = TOOL_SPECIALISTS[key]
        _, source, model_id = item
        identifier = info.get("id")
        if identifier and str(identifier) in seen_ids:
            # An alias row repeats its target's deployment. One patch is one
            # write; counting the redirect again would inflate the report.
            continue
        if identifier:
            seen_ids.add(str(identifier))
        action = {
            "group": row.get("model_name"),
            "deployment": info.get("id"),
            "source": source,
            "source_model": model_id,
            "checked_at": checked_at,
            "method": method,
        }
        if doc:
            action["doc"] = doc
        actions.append(action)
    return {
        "indexes": indexes,
        "actions": actions,
        "already_set": already,
        "unmatched": unmatched,
        "skipped_mode": skipped_mode,
    }


def _patch(row_action: dict) -> dict:
    """Build a positive advertised-tool metadata patch with source and timestamp provenance."""
    record = {
        "source": row_action["source"],
        "model": row_action["source_model"],
        "checked_at": row_action["checked_at"],
        "method": row_action.get("method") or "public_catalogue",
    }
    if row_action.get("doc"):
        record["doc"] = row_action["doc"]
    return {
        "model_info": {
            "supports_function_calling": True,
            "supports_function_calling_source": record,
        }
    }


def enrich(client, rows: list[dict], home: Path, *, apply: bool = False,
           refresh: bool = False, fetch=None, now: float | None = None,
           keys: dict | None = None) -> dict:
    """Fetch public catalogues, fill blank tool flags, and report the result.

    ``apply`` is the only write path. It patches each deployment separately and
    verifies the stored value by re-reading ``/model/info``; a patch that the
    gateway accepts but does not persist is reported as unverified rather than
    counted as enriched.
    """
    checked_at = _now_iso(now)
    payloads, source_status = load_sources(
        home, refresh=refresh, fetch=fetch, now=now, keys=keys
    )
    planned = plan(rows, payloads, checked_at)
    actions = planned["actions"]
    report = {
        "checked_at": checked_at,
        "sources": source_status,
        "rows": len(rows),
        "already_set": planned["already_set"],
        "skipped_mode": planned["skipped_mode"],
        "would_enrich": len(actions),
        "enriched": 0,
        "unmatched": planned["unmatched"],
        "actions": actions,
        "errors": [],
    }
    if not actions:
        _atomic(Path(home) / "tool-calling-report.json", report)
        return report

    if not apply:
        for action in actions:
            action["action"] = "would_enrich"
        _atomic(Path(home) / "tool-calling-report.json", report)
        return report

    patched = []
    for action in actions:
        identifier = action["deployment"]
        if not identifier:
            action["action"] = "failed"
            action["error"] = "missing_deployment_id"
            continue
        response = client.patch(
            f"/model/{urllib.parse.quote(str(identifier), safe='')}/update",
            _patch(action),
        )
        status = response.get("error_status") if isinstance(response, dict) else None
        if status is not None:
            action["action"] = "failed"
            action["error"] = f"patch_{status}"
            report["errors"].append({
                "group": action["group"], "deployment": identifier,
                "error": action["error"],
            })
            continue
        action["action"] = "patched"
        patched.append(action)

    if patched:
        after = client.get("/model/info")
        if after.get("error_status") is not None:
            report["errors"].append({
                "error": f"readback_{after['error_status']}"
            })
        else:
            by_id = {
                str((row.get("model_info") or {}).get("id")): row
                for row in after.get("data") or []
            }
            for action in patched:
                row = by_id.get(str(action["deployment"]))
                info = (row or {}).get("model_info") or {}
                if (
                    info.get("supports_function_calling") is True
                    and (info.get("supports_function_calling_source") or {}).get(
                        "source"
                    ) == action["source"]
                ):
                    action["action"] = "enriched"
                    report["enriched"] += 1
                else:
                    action["action"] = "unverified"
                    report["errors"].append({
                        "group": action["group"],
                        "deployment": action["deployment"],
                        "error": "readback_missing",
                    })
    _atomic(Path(home) / "tool-calling-report.json", report)
    return report
