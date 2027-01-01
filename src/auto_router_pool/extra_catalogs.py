"""Provider catalogues other than the Experiential one.

Each family has its own discovery credential and its own safe transport, so each
keeps its own plan. The shared rules are the ones that matter: only deployments
this package owns are written, a route owned by another credential is preserved,
and no block flag is touched -- the quarantine sweep owns those, because one
probe cannot prove an account's credit state.
"""
from __future__ import annotations

import datetime
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Literal, overload
import urllib.error
import urllib.parse
import urllib.request

from . import catalog
from . import client as client_mod
from . import operator_bans
from . import pricing
from . import retirements
from .pool import feasible_output_cap

PRICE_URL = (
    "https://raw.githubusercontent.com/BerriAI/litellm/main/"
    "model_prices_and_context_window.json"
)
CURSOR_BRIDGE = os.environ.get("CURSOR_BRIDGE_BASE", "http://host.docker.internal:8319")
CURSOR_CLOUD_PATH = "/cursor-cloud/v1/models"
CURSOR_CREDENTIAL = "cursor-chat-bridge"
CURSOR_OWNER = "cursor-chat-base-sync-v1"
CURSOR_PROVIDERS = {
    "openai", "anthropic", "gemini", "xai", "moonshot", "zai",
    "cognition", "deepseek", "cursor",
}
CURSOR_MAX = 1024

ANTHROPIC_CREDENTIAL = "anthropic-api"
ANTHROPIC_API = "https://api.anthropic.com"
ANTHROPIC_OWNER = "anthropic-api-sync-v1"
ANTHROPIC_MAX = 1024

LMSTUDIO_CREDENTIAL = os.environ.get("LMSTUDIO_CREDENTIAL", "lmstudio")
LMSTUDIO_OWNER = "lmstudio-sync-v1"
LMSTUDIO_MAX = 1024

# The CLIProxyAPI route this pass mirrors is deployment data, not policy: the
# operator names the published model and the upstream ids behind it. Nothing here
# decides which model the pool buys, and an empty value disables the pass.
CLIPROXY_PUBLIC_MODEL = os.environ.get("CLIPROXY_PUBLIC_MODEL", "").strip()
CLIPROXY_UPSTREAM_MODELS = tuple(
    value.strip()
    for value in os.environ.get("CLIPROXY_UPSTREAM_MODELS", "").split(",")
    if value.strip()
)
CLIPROXY_CREDENTIAL = "cliproxyapi-shared"
CLIPROXY_ROUTE_OWNER = "cliproxy-route-sync-v1"
# Preserve ownership of deployments created before the route sync was generalized.
CLIPROXY_LEGACY_OWNERS = (("cliproxy_argon_sync", "cliproxy-argon-sync-v1"),)
CLIPROXY_BASE = os.environ.get("CLIPROXY_BASE", "").strip().rstrip("/")
CLIPROXY_PROVIDER = os.environ.get("CLIPROXY_PROVIDER", "").strip().lower()
# The container's host-gateway alias must be configured explicitly. A saved
# private address is not evidence that it identifies the Docker host.
CLIPROXY_TRUSTED_HOSTS = {"127.0.0.1", "localhost", "::1", "host.docker.internal"}
CLIPROXY_ROUTE_MAX = 1024
CLIPROXY_PROVIDERS = {
    "anthropic": "anthropic", "google": "gemini", "gemini": "gemini",
    "meta": "openai", "openai": "openai", "xai": "xai",
}
CLIPROXY_ROUTE_COPY_FIELDS = (
    "input_cost_per_token", "output_cost_per_token",
    "supports_function_calling", "supports_parallel_function_calling",
    "supports_vision", "supports_pdf_input", "supports_reasoning",
    "supports_response_schema", "supports_native_streaming",
    "supports_system_messages", "supports_tool_choice", "supports_web_search",
    "supports_url_context", "reasoning_effort_levels", "default_reasoning_effort",
    "thinking_always_on", "supported_openai_params", "supported_endpoints",
    "supported_modalities", "supported_output_modalities", "litellm_provider",
    "max_input_tokens", "max_output_tokens", "max_tokens",
)
CLIPROXY_CREDENTIAL_UNAVAILABLE = "credential_unavailable"
CLIPROXY_TRANSPORT_UNAVAILABLE = "provider_transport_unconfigured"


def _cliproxy_settings():
    """Read route identity and transport after the CLI loads its environment."""
    model = os.environ.get("CLIPROXY_PUBLIC_MODEL", CLIPROXY_PUBLIC_MODEL).strip()
    upstream_value = os.environ.get("CLIPROXY_UPSTREAM_MODELS")
    upstreams = (
        tuple(item.strip() for item in upstream_value.split(",") if item.strip())
        if upstream_value is not None else CLIPROXY_UPSTREAM_MODELS
    )
    base = os.environ.get("CLIPROXY_BASE", CLIPROXY_BASE).strip().rstrip("/")
    provider = os.environ.get("CLIPROXY_PROVIDER", CLIPROXY_PROVIDER).strip().lower()
    return model, upstreams, base, provider


def atomic(path: Path, value) -> None:
    """Write JSON through a sibling temp file, so a reader never sees half."""
    fd, temporary = tempfile.mkstemp(prefix="." + path.name, dir=path.parent)
    try:
        # ensure_ascii=False keeps ids readable, so the encoding is named:
        # every reader decodes UTF-8, whatever the locale default is.
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


# --------------------------------------------------------------------------
# Cursor Cloud: a read-only snapshot, because those are agent catalog entries,
# not synchronous chat deployments.


def sync_cursor_cloud(client, home: Path) -> dict:
    """Validate and snapshot the Cursor cloud-agent catalogue with added and removed IDs.

    Every shape of the catalogue payload is validated before anything is read
    from or written to it: a non-dict payload, missing or non-list ``items``,
    non-dict members, members without a string id, and duplicate ids all
    produce a bounded sanitized error record instead of raising.
    """
    payload = client.get(CURSOR_CLOUD_PATH)
    if not isinstance(payload, dict):
        return {"error": "invalid_cursor_cloud_catalog"}
    status = payload.get("error_status")
    if status is not None:
        # The upstream text is untrusted: reflect only a fixed token.
        return {"error": "http_" + str(status) if isinstance(status, int) and 100 <= status <= 599
                else "http_error"}
    items = payload.get("items")
    if not isinstance(items, list) or not items:
        return {"error": "invalid_cursor_cloud_catalog"}
    ids = []
    for item in items:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("id"), str)
            or not item["id"]
        ):
            return {"error": "invalid_cursor_cloud_catalog_entries"}
        ids.append(item["id"])
    if len(ids) != len(set(ids)):
        return {"error": "duplicate_cursor_cloud_model_ids"}
    path = home / "cursor-cloud-model-catalog.json"
    previous = {}
    if path.exists():
        try:
            raw = path.read_bytes()
        except OSError:
            # Unreadable is not empty: keep the baseline instead of reporting
            # every id as added and overwriting it.
            return {"error": "cursor_cloud_snapshot_unreadable"}
        try:
            # Undecodable bytes (UnicodeDecodeError is a ValueError) are corrupt
            # content, the same as malformed JSON.
            loaded = json.loads(raw.decode("utf-8"))
        except ValueError:
            loaded = None
        if isinstance(loaded, dict):
            previous = loaded
    raw_items = previous.get("items")
    old = {item.get("id") for item in raw_items if isinstance(item, dict)} \
        if isinstance(raw_items, list) else set()
    new = set(ids)
    atomic(path, {
        "checked_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "items": items,
        "added": sorted(new - old),
        "removed": sorted(old - new),
        "kind": "Cursor Cloud Agent catalog, not synchronous chat deployments",
    })
    return {"models": len(ids), "added": sorted(new - old), "removed": sorted(old - new)}


# --------------------------------------------------------------------------
# Cursor chat bridge: price-verified base routes behind the OAuth bridge.


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects so authenticated catalogue requests cannot forward credentials."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Never forward a loopback bearer to a redirected host.
        """Reject every redirect rather than forwarding the original request to another host."""
        raise RuntimeError("unexpected HTTP redirect")


def request(url: str, token: str | None = None, body=None, method=None, timeout=60):
    """Fetch bounded JSON without proxy inheritance or redirects; omit HTTP error bodies."""
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    if body is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        url,
        headers=headers,
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
    )
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        with opener.open(req, timeout=timeout) as response:
            raw = response.read(32 * 1024 * 1024 + 1)
            if len(raw) > 32 * 1024 * 1024:
                raise ValueError("JSON response exceeds 32 MiB")
            return json.loads(raw)
    except urllib.error.HTTPError as error:
        # Never print a response body, which may echo a credential.
        raise RuntimeError("HTTP " + str(error.code) + " from " + urllib.parse.urlsplit(url).path) from None


def rows_from(catalog_payload) -> list[dict]:
    """Require a nonempty OpenAI model list with unique, nonempty string identifiers."""
    if not isinstance(catalog_payload, dict) or not isinstance(catalog_payload.get("data"), list):
        raise ValueError("expected an OpenAI model list with a data array")
    rows = catalog_payload["data"]
    if not rows or any(
        not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]
        for row in rows
    ):
        raise ValueError("empty or invalid chat discovery")
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate discovered model ids")
    return rows


def retired_names(home: Path) -> set[str]:
    """Names no sync may register: the legacy list plus every passed date.

    A dated notice only counts once its date has passed, so an announcement
    does not remove a model the provider still serves. The legacy undated list
    keeps its meaning -- retired now.
    """
    return retirements.retired_now(home)


def _model_banned(banned, upstream, public=None):
    """Match the upstream id, its public tail, or the actual allocated name."""
    if not banned:
        return False
    return (operator_bans.upstream_banned(banned, upstream) or public in banned
            or (public and catalog.strip_routing_suffix(public) in banned))


def cursor_matches(catalog_payload, prices: dict, retired: set[str] | None = None, banned=None):
    """Price-verified public bases, and everything rejected with a reason."""
    if not isinstance(prices, dict):
        raise ValueError("expected a pricing dictionary")
    retired = retired or set()
    index = {}
    for key, price in prices.items():
        if not isinstance(price, dict) or price.get("litellm_provider") not in CURSOR_PROVIDERS:
            continue
        publisher = price["litellm_provider"]
        # A publisher-prefixed key is accepted; foreign hosting prices are not.
        if "/" in key and key.split("/", 1)[0] != publisher:
            continue
        index.setdefault(key.rsplit("/", 1)[-1], []).append((key, price))

    approved, audit = [], []
    for row in rows_from(catalog_payload):
        upstream = row["id"]
        public = upstream.removeprefix("cursor-")
        if _model_banned(banned, upstream, public):
            audit.append({"upstream": upstream, "reason": "banned"})
            continue
        if public in retired:
            audit.append({"upstream": upstream, "reason": "retired non-current commercial model"})
            continue
        if public.endswith((
            "-high", "-low", "-medium", "-max", "-thinking", "-fast",
            "-highspeed", "-xhigh", "-minimal", "-none",
        )):
            audit.append({"upstream": upstream, "reason": "reasoning/speed alias, not a base"})
            continue
        candidates = index.get(public, [])
        publisher = row.get("owned_by")
        hint = {"google": "gemini", "zhipu": "zai"}.get(publisher, publisher) if isinstance(publisher, str) else None
        if hint in CURSOR_PROVIDERS and hint != "cursor":
            candidates = [item for item in candidates if item[1]["litellm_provider"] == hint]
        publishers = {price["litellm_provider"] for _, price in candidates}
        if len(publishers) != 1:
            audit.append({"upstream": upstream, "reason": "missing or ambiguous publisher pricing"})
            continue
        candidates.sort(key=lambda item: (item[0] != public, item[0]))
        key, price = candidates[0]
        if price.get("mode") != "chat":
            audit.append({"upstream": upstream, "reason": "not a chat pricing entry"})
            continue
        rates = [price.get(field) for field in ("input_cost_per_token", "output_cost_per_token")]
        if any(
            isinstance(rate, bool) or not isinstance(rate, (int, float))
            or not math.isfinite(rate) or rate <= 0
            for rate in rates
        ):
            audit.append({"upstream": upstream, "reason": "missing positive input/output rates"})
            continue
        caps = [price.get(field) for field in ("max_input_tokens", "max_output_tokens")]
        if any(isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0 for cap in caps):
            audit.append({"upstream": upstream, "reason": "missing verified capacity"})
            continue
        limits = {field: price[field] for field in ("max_input_tokens", "max_output_tokens")}
        for field in limits:
            supplied = row.get(field)
            if isinstance(supplied, int) and not isinstance(supplied, bool) and supplied > 0:
                limits[field] = min(limits[field], supplied)
        approved.append({
            "upstream": upstream,
            "public": public,
            "pricing_key": key,
            "publisher": price["litellm_provider"],
            "bridge_limits": limits,
        })

    # Prefer the canonical wire base over an explicitly cursor-prefixed duplicate.
    selected = {}
    for match in sorted(approved, key=lambda item: (item["upstream"] != item["public"], item["upstream"])):
        if match["public"] in selected:
            audit.append({"upstream": match["upstream"], "reason": "duplicate exact base route"})
        else:
            selected[match["public"]] = match
    return list(selected.values()), audit


def cursor_identity(match: dict) -> str:
    """Combine the discovered upstream ID and public group for Cursor ownership tracking."""
    return match["upstream"] + "|" + match["public"]


def cursor_payload(match: dict, prices: dict) -> dict:
    """Build a credential-referenced Cursor route with publisher prices and bounded limits."""
    provider = match["publisher"]
    bridge = os.environ.get("CURSOR_BRIDGE_BASE", CURSOR_BRIDGE).rstrip("/")
    endpoint = {"anthropic": bridge, "gemini": bridge + "/v1beta"}.get(
        provider, bridge + "/v1"
    )
    # Cursor-native Composer has no assumed provider handler; only verified
    # rates may admit it, and its protocol stays OpenAI-compatible.
    handler = "openai" if provider == "cursor" else provider
    price = prices[match["pricing_key"]]
    info = {
        key: value for key, value in price.items()
        if key.startswith(("supports_", "supported_", "max_", "input_cost_", "output_cost_", "cache_"))
    }
    limits = match.get("bridge_limits", {"max_input_tokens": 200000, "max_output_tokens": 64000})
    for field, ceiling in limits.items():
        info[field] = min(info[field], ceiling)
    info["max_tokens"] = min(price.get("max_tokens", info["max_output_tokens"]), info["max_output_tokens"])
    info.update({
        "base_model": match["pricing_key"],
        "mode": "chat",
        "cursor_chat_sync": CURSOR_OWNER,
        "cursor_chat_identity": cursor_identity(match),
        "pricing_estimate": "Publisher API estimate; not Cursor invoice",
        "cap_origin": "Bridge current registry defaults, conservatively bounded; not upstream guarantee",
    })
    params = catalog.reasoning_effort_allowed(catalog.prompt_cache_drop({
        "model": handler + "/" + match["upstream"],
        "custom_llm_provider": handler,
        "api_base": endpoint,
        "litellm_credential_name": CURSOR_CREDENTIAL,
        "order": 3,
    }), info)
    return {"model_name": match["public"], "litellm_params": params, "model_info": info}


def cursor_reconcile(approved, prices, existing, state, api, save):
    """Create, update or preserve one owned deployment per verified base."""
    if not isinstance(existing, list):
        raise ValueError("invalid registry or registry exceeds its ceiling")
    # The ceiling bounds this stage's own family. Read against the whole registry
    # it disabled the sync as soon as the pool -- unrelated models, mostly -- grew
    # past it, and the bridge routes then stopped being corrected at all.
    existing = [
        row for row in existing
        if (row.get("litellm_params") or {}).get("litellm_credential_name") == CURSOR_CREDENTIAL
    ]
    if len(existing) > CURSOR_MAX:
        raise ValueError("invalid registry or registry exceeds its ceiling")
    deployments = state.setdefault("deployments", {})
    created = updated = unchanged = manual = 0
    duplicates = 0
    capacity = len(existing)
    for match in approved:
        ident = cursor_identity(match)
        expected = cursor_payload(match, prices)
        # A row this stage owns is matched by its markers, not by the wire it
        # carries today. The wire moves -- a provider route is corrected, a
        # transport is renamed -- and matching on it made the owned row look
        # like a stranger, so the reconcile registered the same route again on
        # every tick. That is how one group reached 133 identical deployments.
        on_route = [
            row for row in existing
            if row.get("model_name") == match["public"]
            and row.get("litellm_params", {}).get("litellm_credential_name") == CURSOR_CREDENTIAL
            and row.get("litellm_params", {}).get("api_base") == expected["litellm_params"]["api_base"]
        ]
        candidates = [
            row for row in on_route
            if row.get("model_info", {}).get("cursor_chat_sync") == CURSOR_OWNER
            and row["model_info"].get("cursor_chat_identity") == ident
        ]
        tracked = deployments.get(ident, {})
        if tracked.get("id"):
            candidates = [row for row in candidates if row["model_info"].get("id") == tracked["id"]]
        if len(candidates) > 1:
            # Duplicates left by an earlier run are debt, not a reason to stop:
            # keep one, update it, and let the dedupe sweep remove the rest.
            duplicates += len(candidates) - 1
            candidates = candidates[:1]
        if not candidates and on_route:
            # A route already served on this credential and base is the
            # operator's. Never add a second one beside it.
            manual += 1
            continue
        if candidates:
            row = candidates[0]
            identifier = row["model_info"]["id"]
            deployments[ident] = {
                "id": identifier, "upstream": match["upstream"], "public": match["public"],
            }
            save(state)
            equal = (
                all(row.get("litellm_params", {}).get(k) == v
                    for k, v in expected["litellm_params"].items())
                and all(row["model_info"].get(k) == v
                        for k, v in expected["model_info"].items())
            )
            if equal:
                unchanged += 1
                continue
            expected["model_info"]["id"] = identifier
            api("/model/" + urllib.parse.quote(identifier, safe="") + "/update", expected, "PATCH")
            updated += 1
        else:
            if capacity >= CURSOR_MAX:
                raise ValueError("registry capacity reached; no capacity settings changed")
            # Persist intent before POST, so an interrupted successful POST can
            # be recovered next run by its exact owner + identity markers.
            deployments[ident] = {"upstream": match["upstream"], "public": match["public"], "pending": True}
            save(state)
            result = api("/model/new", expected, "POST")
            identifier = (result.get("model_info") or {}).get("id") or result.get("model_id")
            if not isinstance(identifier, str) or not identifier:
                raise ValueError("registration response has no deployment id; rerun to recover")
            deployments[ident] = {
                "id": identifier, "upstream": match["upstream"], "public": match["public"],
            }
            save(state)
            capacity += 1
            created += 1
    return {
        "created": created, "updated": updated, "unchanged": unchanged,
        "manual_preserved": manual, "duplicates_kept": duplicates,
    }


def cursor_family(identifier: str):
    """Mirror cursorVariant in the bridge, never fuzzy matching."""
    base, effort, fast = identifier.removeprefix("cursor-"), False, False
    while "-" in base:
        head, suffix = base.rsplit("-", 1)
        if suffix == "fast":
            fast = True
        elif suffix == "thinking":
            pass
        elif suffix in {"none", "minimal", "low", "medium", "high", "xhigh", "max"}:
            if effort:
                break
            effort = True
            if suffix == "high" and head.endswith("-extra"):
                head = head.removesuffix("-extra")
        else:
            break
        base = head
    return base, fast


def authoritative_observation(evidence, now=None):
    """Accept only recent successful live catalogue evidence with valid distinct model IDs."""
    now = datetime.datetime.now(datetime.timezone.utc).timestamp() if now is None else now
    if not isinstance(evidence, dict) or evidence.get("authoritative") is not True:
        return None
    if evidence.get("source", "live") != "live" or evidence.get("last_attempt_ok", True) is not True:
        return None
    ids = evidence.get("model_ids")
    if (
        not isinstance(ids, list) or not ids or len(ids) > 512
        or any(not isinstance(item, str) or not item or len(item) > 256 for item in ids)
        or len(set(ids)) != len(ids)
    ):
        return None
    try:
        stamp = datetime.datetime.fromisoformat(evidence["observed_at"].replace("Z", "+00:00"))
        observed = stamp.timestamp() if stamp.tzinfo else None
        if observed is not None and 0 <= now - observed <= 3600:
            return observed, ids
    except (KeyError, TypeError, ValueError, AttributeError):
        pass
    return None


def cursor_retirement(catalog_payload, existing, state, api, save, evidence=None, now=None):
    """Fresh raw account families govern retirement; aliases cannot prove it."""
    observation = authoritative_observation(evidence, now)
    verified = observation is not None
    observed, ids = observation if verified else (None, [row["id"] for row in rows_from(catalog_payload)])
    present = {cursor_family(identifier)[0] for identifier in ids}
    pending, deleted = [], []
    deployments = state["deployments"]
    for ident, tracked in list(deployments.items()):
        families = {
            cursor_family(tracked.get("upstream", ""))[0],
            cursor_family(tracked.get("public", ""))[0],
        }
        if families & present:
            tracked.pop("retirement", None)
            continue
        row = next((item for item in existing if item.get("model_info", {}).get("id") == tracked.get("id")), None)
        if row is None:
            continue
        info, params = row.get("model_info", {}), row.get("litellm_params", {})
        expected_ident = tracked.get("upstream", "") + "|" + tracked.get("public", "")
        owned = (
            ident == expected_ident
            and info.get("cursor_chat_sync") == CURSOR_OWNER
            and info.get("cursor_chat_identity") == ident
            and row.get("model_name") == tracked.get("public")
            and params.get("model", "").split("/", 1)[-1] == tracked.get("upstream")
            and params.get("litellm_credential_name") == CURSOR_CREDENTIAL
            and params.get("api_base") in {CURSOR_BRIDGE, CURSOR_BRIDGE + "/v1", CURSOR_BRIDGE + "/v1beta"}
        )
        if not owned:
            continue
        if not verified:
            tracked.pop("retirement", None)
            pending.append({
                "upstream": tracked["upstream"],
                "reason": "missing model; no fresh authoritative retirement proof",
            })
            continue
        history = tracked.setdefault("retirement", {
            "first_seen": observed, "last_seen": observed, "observations": 1,
        })
        if observed - history["last_seen"] >= 3600:
            history["last_seen"] = observed
            history["observations"] += 1
        if history["observations"] >= 3 and observed - history["first_seen"] >= 86400:
            save(state)  # Persist evidence and exact ownership before deleting.
            api("/model/delete", {"id": tracked["id"]}, "POST")
            deleted.append({"upstream": tracked["upstream"], "public": tracked["public"], "id": tracked["id"]})
            del deployments[ident]
            save(state)
        else:
            pending.append({
                "upstream": tracked["upstream"],
                "reason": "authoritative missing model; waiting for three hourly observations over 24 hours",
            })
    save(state)
    return {"retirement_pending": pending, "retired": deleted, "deletions": len(deleted)}


def sync_cursor_chat(client, home: Path, rows: list[dict], apply: bool = False,
                     evidence=None, banned=None) -> dict:
    """Reconcile bridge models using only the gateway's saved credential."""
    from .stored_credentials import discover_model_ids

    response = client.get("/credentials")
    credentials = response.get("credentials") if isinstance(response, dict) else None
    if not isinstance(credentials, list) or sum(
        isinstance(row, dict) and row.get("credential_name") == CURSOR_CREDENTIAL
        for row in credentials
    ) != 1:
        return {"skipped": "credential_missing_or_ambiguous"}
    bridge = os.environ.get("CURSOR_BRIDGE_BASE", CURSOR_BRIDGE).rstrip("/")
    identifiers = discover_model_ids(CURSOR_CREDENTIAL, bridge,
                                     container=litellm_container())
    catalog_payload = {"data": [{"id": identifier} for identifier in identifiers]}
    prices = request(PRICE_URL)
    approved, audit = cursor_matches(catalog_payload, prices, retired_names(home), banned=banned)
    report = {
        "checked_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "discovered": len(rows_from(catalog_payload)),
        "public_bases": len(approved),
        "matches": approved,
        "audit": audit,
        "price_source": PRICE_URL,
        "priority": 3,
        "deletions": 0,
    }
    if apply:
        state_path = home / "cursor-chat-model-sync-state.json"
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {
            "owner": CURSOR_OWNER, "deployments": {},
        }
        if state.get("owner") != CURSOR_OWNER or not isinstance(state.get("deployments"), dict):
            raise ValueError("invalid ownership state")

        def save(value):
            """Atomically persist the Cursor reconciliation state."""
            atomic(state_path, value)

        def api(path, body=None, method=None):
            """Adapt the Cursor reconciler's GET, POST and PATCH operations to the gateway client."""
            if method == "POST":
                return client.post(path, body)
            if method == "PATCH":
                return client.patch(path, body)
            return client.get(path)

        report.update(cursor_reconcile(approved, prices, rows, state, api, save))
        report.update(cursor_retirement(catalog_payload, rows, state, api, save, evidence))
        atomic(home / "cursor-chat-model-sync-audit.json", report)
    return report


# --------------------------------------------------------------------------
# Anthropic official catalog: the credential lives in the gateway database, so
# discovery runs inside the LiteLLM container and never prints the key.


def litellm_container() -> str:
    """Use the configured container or discover a running gateway container before falling back."""
    configured = os.environ.get("LITELLM_CONTAINER")
    if configured:
        return configured
    try:
        result = subprocess.run(
            ["docker", "ps", "--format", "{{.Names}}"],
            capture_output=True, text=True, timeout=15,
        )
        names = sorted(
            name for name in result.stdout.split()
            if name.startswith("agent-gateway-litellm")
        )
        if names:
            return names[0]
    except (OSError, subprocess.SubprocessError):
        pass
    return "agent-gateway-litellm-1"


ANTHROPIC_DISCOVERY = r'''
import os, json, hashlib, base64, urllib.parse, urllib.request
import psycopg, nacl.secret
from urllib.parse import urlsplit, urlunsplit
u = urlsplit(os.environ["DATABASE_URL"])
with psycopg.connect(urlunsplit((u.scheme, u.netloc, u.path, "", "")), connect_timeout=5,
                     options="-c statement_timeout=5000 -c default_transaction_read_only=on") as conn:
    rows = conn.execute("SELECT credential_values FROM \"LiteLLM_CredentialsTable\" WHERE credential_name=%s",
                        ("anthropic-api",)).fetchall()
if len(rows) != 1: raise SystemExit(2)
salt = os.environ.get("LITELLM_SALT_KEY") or os.environ["LITELLM_MASTER_KEY"]
box = nacl.secret.SecretBox(hashlib.sha256(salt.encode()).digest())
def dec(s):
    if not isinstance(s, str): return s
    if s.startswith("v2:gcm:"):
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        b = base64.urlsafe_b64decode(s[7:])
        return AESGCM(hashlib.sha256(salt.encode()).digest()).decrypt(b[:12], b[12:], None).decode()
    try: return box.decrypt(base64.urlsafe_b64decode(s)).decode()
    except Exception: return s
values = {k: dec(v) for k, v in rows[0][0].items()}
if values.get("api_base", "").rstrip("/") != "https://api.anthropic.com": raise SystemExit(3)
after, pages = None, []
while True:
    url = "https://api.anthropic.com/v1/models?limit=100" + (("&after=" + urllib.parse.quote(after)) if after else "")
    req = urllib.request.Request(url, headers={"x-api-key": values["api_key"], "anthropic-version": "2023-06-01"})
    with urllib.request.urlopen(req, timeout=25) as response: page = json.load(response)
    pages.extend(page.get("data") or [])
    if not page.get("has_more"): break
    after = page.get("last_id")
    if not after or len(pages) > 512: raise SystemExit(4)
print(json.dumps(pages))
'''


def anthropic_catalog() -> list[dict]:
    """Run official-model discovery inside LiteLLM and require a nonempty decoded catalogue."""
    completed = subprocess.run(
        ["docker", "exec", "-i", litellm_container(), "python", "-"],
        input=ANTHROPIC_DISCOVERY, text=True, capture_output=True, timeout=60,
    )
    if completed.returncode != 0:
        raise RuntimeError("Anthropic catalog discovery failed with status " + str(completed.returncode))
    models = json.loads(completed.stdout)
    if not isinstance(models, list) or not models:
        raise ValueError("Anthropic catalog is empty")
    return models


def plan_anthropic(models, existing, prices, retired, banned=None):
    """Plan active official routes while preserving manual deployments and enforcing ownership caps."""
    if not isinstance(existing, list):
        raise ValueError("invalid registry or registry exceeds its ceiling")
    # Ceiling on this stage's family, not on every deployment in the pool.
    official = [
        row for row in existing
        if (row.get("litellm_params") or {}).get("litellm_credential_name") == ANTHROPIC_CREDENTIAL
    ]
    if len(official) > ANTHROPIC_MAX:
        raise ValueError("invalid registry or registry exceeds its ceiling")
    seen, planned, creates = set(), [], 0
    for model in models:
        identifier = model.get("id")
        if not isinstance(identifier, str) or not identifier or identifier in seen:
            raise ValueError("invalid or duplicate Anthropic model id")
        seen.add(identifier)
        if model.get("lifecycle") != "active" or identifier in retired or _model_banned(banned, identifier):
            continue
        limits = {}
        for source, target in (("max_input_tokens", "max_input_tokens"), ("max_tokens", "max_output_tokens")):
            value = model.get(source)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError("invalid token limit for " + identifier)
            limits[target] = value
        same = [row for row in existing if row.get("model_name") == identifier]
        owned = [row for row in same if row.get("model_info", {}).get("anthropic_api_sync") == ANTHROPIC_OWNER]
        manual = [
            row for row in same
            if row.get("litellm_params", {}).get("litellm_credential_name") == ANTHROPIC_CREDENTIAL
            and row not in owned
        ]
        if len(owned) > 1 or manual:
            if manual and not owned:
                continue
            raise ValueError("ambiguous official route for " + identifier)
        previous = owned[0] if owned else None
        if previous and previous["model_info"].get("anthropic_api_model_id") != identifier:
            raise ValueError("owned route identity mismatch for " + identifier)
        orders = []
        for row in same:
            if row is previous:
                continue
            order = row.get("litellm_params", {}).get("order", 1)
            if isinstance(order, bool) or not isinstance(order, int):
                raise ValueError("invalid routing order for " + identifier)
            orders.append(order)
        order = previous["litellm_params"].get("order") if previous else (max(orders) if orders else 0) + 1
        if isinstance(order, bool) or not isinstance(order, int) or order < 1:
            raise ValueError("invalid official routing order for " + identifier)
        info = dict(previous["model_info"]) if previous else {}
        info.update({"mode": "chat", "anthropic_api_sync": ANTHROPIC_OWNER,
                     "anthropic_api_model_id": identifier, **limits})
        price = prices.get(identifier, {})
        if price.get("litellm_provider") == "anthropic":
            info["base_model"] = identifier
            for field in ("input_cost_per_token", "output_cost_per_token"):
                if isinstance(price.get(field), (int, float)) and not isinstance(price[field], bool):
                    info[field] = price[field]
        params = catalog.reasoning_effort_allowed(catalog.prompt_cache_drop({
            "model": "anthropic/" + identifier,
            "custom_llm_provider": "anthropic",
            "api_base": ANTHROPIC_API,
            "litellm_credential_name": ANTHROPIC_CREDENTIAL,
            "order": order,
        }), info)
        if any(params.get(field) for field in ("api_key", "headers", "extra_headers")):
            raise ValueError("official route contains a static credential for " + identifier)
        body = {"model_name": identifier, "litellm_params": params, "model_info": info}
        if previous:
            same_fields = all(
                previous[section].get(key) == value
                for section in ("litellm_params", "model_info")
                for key, value in body[section].items()
            )
            action = "unchanged" if same_fields else "update"
        else:
            action = "create"
            creates += 1
        planned.append((action, body))
    if len(official) + creates > ANTHROPIC_MAX:
        raise ValueError("registry ceiling would be exceeded")
    return planned


def sync_anthropic(client, home: Path, rows: list[dict], prices: dict, apply: bool = False, banned=None) -> dict:
    """Record lifecycle notices, preview official routes and optionally create or update them."""
    models = anthropic_catalog()
    # The official list carries ``lifecycle`` and ``deprecated_at``: the notice
    # is recorded here even though a non-active model is never registered.
    notices = {"recorded": 0}
    try:
        notices = retirements.absorb(home, [{
            "credential": ANTHROPIC_CREDENTIAL,
            "provider": "anthropic",
            "notices": [
                {"model": str(item["id"]).strip(), **retirements.notice_from_item(item)}
                for item in models
                if isinstance(item, dict) and item.get("id")
            ],
        }])
    except (OSError, ValueError) as error:
        notices = {"error": str(error)[:160]}
    planned = plan_anthropic(models, rows, prices, retired_names(home), banned=banned)
    report = {
        "checked_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "catalog_models": len(models),
        "planned": {
            action: sum(item == action for item, _ in planned)
            for action in ("create", "update", "unchanged")
        },
        "retired_or_inactive_not_added": sorted(
            model["id"] for model in models
            if model.get("id") not in {body["model_name"] for _, body in planned}
        ),
        "retirement_notices": notices,
        "no_models_removed": True,
    }
    atomic(home / "anthropic-api-sync-preview.json", [{"action": action, **body} for action, body in planned])
    if apply:
        created = updated = 0
        for action, body in planned:
            if action == "create":
                result = client.post("/model/new", body)
                if result.get("error_status") is not None:
                    raise RuntimeError("gateway refused an Anthropic registration")
                created += 1
            elif action == "update":
                identifier = body["model_info"]["id"]
                result = client.patch(f"/model/{urllib.parse.quote(identifier, safe='')}/update", body)
                if result.get("error_status") is not None:
                    raise RuntimeError("gateway refused an Anthropic update")
                updated += 1
        report["created"] = created
        report["updated"] = updated
    atomic(home / "anthropic-api-sync-report.json", report)
    return report


# --------------------------------------------------------------------------
# Operator-configured route through the shared CLIProxyAPI credential.


CLIPROXY_DISCOVERY = r'''
import base64, hashlib, json, os, urllib.error, urllib.request
from urllib.parse import urlsplit, urlunsplit
import psycopg, nacl.secret
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None
opener = urllib.request.build_opener(NoRedirect())
name = os.environ["TARGET_CREDENTIAL_NAME"]
u = urlsplit(os.environ["DATABASE_URL"])
with psycopg.connect(
    urlunsplit((u.scheme, u.netloc, u.path, "", "")), connect_timeout=5,
    options="-c statement_timeout=5000 -c default_transaction_read_only=on",
) as conn:
    rows = conn.execute(
        'SELECT credential_values FROM "LiteLLM_CredentialsTable" WHERE credential_name=%s',
        (name,),
    ).fetchall()
if len(rows) != 1:
    print(json.dumps({"error": "credential_missing_or_ambiguous"}))
    raise SystemExit(0)
salt = os.environ.get("LITELLM_SALT_KEY") or os.environ["LITELLM_MASTER_KEY"]
box = nacl.secret.SecretBox(hashlib.sha256(salt.encode()).digest())
def dec(value):
    if not isinstance(value, str):
        return value
    if value.startswith("v2:gcm:"):
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        raw = base64.urlsafe_b64decode(value[7:])
        return AESGCM(hashlib.sha256(salt.encode()).digest()).decrypt(raw[:12], raw[12:], None).decode()
    try:
        return box.decrypt(base64.urlsafe_b64decode(value)).decode()
    except Exception:
        return value
values = rows[0][0]
key = dec(values.get("api_key")) if isinstance(values, dict) else None
if not isinstance(key, str) or not key or key.startswith(("v2:gcm:", "gAAAA")):
    print(json.dumps({"error": "credential_key_unavailable"}))
    raise SystemExit(0)
parsed_base = urlsplit(os.environ["CLIPROXY_BASE"])
path = parsed_base.path.rstrip("/")
for suffix in ("/v1beta", "/v1"):
    if path.endswith(suffix):
        path = path[:-len(suffix)]
        break
listing = urlunsplit((parsed_base.scheme, parsed_base.netloc, path + "/v1/models", "", ""))
request = urllib.request.Request(
    listing, headers={"Authorization": "Bearer " + key},
)
try:
    with opener.open(request, timeout=20) as response:
        payload = json.load(response)
except urllib.error.HTTPError as error:
    print(json.dumps({"error_status": error.code}))
    raise SystemExit(0)
except Exception:
    print(json.dumps({"error": "proxy_unreachable"}))
    raise SystemExit(0)
rows = payload.get("data") if isinstance(payload, dict) else None
if not isinstance(rows, list):
    print(json.dumps({"error": "model_list_invalid"}))
    raise SystemExit(0)
models = []
for row in rows:
    if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
        continue
    card = {"id": row["id"]}
    if isinstance(row.get("mode"), str) and row["mode"] in {
            "chat", "embedding", "image_generation", "video_generation",
            "audio_transcription", "audio_speech", "rerank"}:
        card["mode"] = row["mode"]
    models.append(card)
print(json.dumps(models))
'''


def _is_loopback_host(hostname: str) -> bool:
    """Recognize literal loopback addresses without resolving untrusted DNS."""
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


@overload
def proxy_models(
    base: str | None = None, *, container: str | None = None,
    credential: str | None = None, include_cards: Literal[False] = False,
) -> list[str]:
    """Return upstream IDs for availability and configured-route callers."""
    ...


@overload
def proxy_models(
    base: str | None = None, *, container: str | None = None,
    credential: str | None = None, include_cards: Literal[True],
) -> list[dict[str, str]]:
    """Return minimal upstream cards for catalogue reconciliation."""
    ...


def proxy_models(
    base: str | None = None, *, container: str | None = None,
    credential: str | None = None, include_cards: bool = False,
) -> list[str] | list[dict[str, str]]:
    """Discover proxy models, optionally retaining sanitized operation cards."""
    _, _, configured_base, _ = _cliproxy_settings()
    base = base or configured_base
    if not base:
        raise ValueError("CLIProxyAPI base URL is not configured")
    parsed = urllib.parse.urlsplit(base)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError("CLIProxyAPI base URL is invalid")
    hostname = parsed.hostname or ""
    if hostname not in CLIPROXY_TRUSTED_HOSTS and not _is_loopback_host(hostname):
        raise ValueError("CLIProxyAPI discovery is restricted to the local trusted proxy")
    try:
        completed = subprocess.run(
            [
                "docker", "exec", "-i",
                "-e", f"TARGET_CREDENTIAL_NAME={credential or CLIPROXY_CREDENTIAL}",
                "-e", f"CLIPROXY_BASE={base.rstrip('/')}",
                container or litellm_container(), "python", "-",
            ],
            input=CLIPROXY_DISCOVERY,
            text=True,
            capture_output=True,
            timeout=45,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("CLIProxyAPI credential discovery timed out") from error
    if completed.returncode != 0:
        raise RuntimeError("CLIProxyAPI credential discovery failed")
    try:
        payload = json.loads(completed.stdout)
    except (TypeError, ValueError) as error:
        raise ValueError("CLIProxyAPI discovery response is malformed") from error
    if isinstance(payload, dict):
        if payload.get("error") == "credential_missing_or_ambiguous":
            raise RuntimeError("credential_missing_or_ambiguous")
        if payload.get("error_status") is not None:
            raise RuntimeError(f"CLIProxyAPI model listing returned HTTP {payload['error_status']}")
        reason = payload.get("error")
        if reason in {"credential_key_unavailable", "proxy_unreachable", "model_list_invalid"}:
            raise RuntimeError(reason)
        raise RuntimeError("CLIProxyAPI discovery failed")
    if not isinstance(payload, list):
        raise ValueError("CLIProxyAPI discovery response is malformed")
    cards: list[dict[str, str]] = []
    for item in payload:
        if isinstance(item, str) and item:
            cards.append({"id": item})
        elif (isinstance(item, dict) and set(item) <= {"id", "mode"}
              and isinstance(item.get("id"), str) and item["id"]
              and ("mode" not in item or isinstance(item["mode"], str) and item["mode"] in {
                  "chat", "embedding", "image_generation", "video_generation",
                  "audio_transcription", "audio_speech", "rerank"})):
            cards.append(item)
        else:
            raise ValueError("CLIProxyAPI discovery response is malformed")
    return cards if include_cards else [card["id"] for card in cards]


def _cliproxy_route_owned(info: dict) -> bool:
    """Recognize current ownership and the legacy deployment marker."""
    return info.get("cliproxy_route_sync") == CLIPROXY_ROUTE_OWNER or any(
        info.get(marker) == owner for marker, owner in CLIPROXY_LEGACY_OWNERS
    )


def _cliproxy_base_from_owned_route(row: dict) -> tuple[str, str] | None:
    """Reuse an owned route's local proxy binding from a LiteLLM container."""
    params = row.get("litellm_params") or {}
    api_base = params.get("api_base")
    provider = params.get("custom_llm_provider")
    if not isinstance(api_base, str) or not isinstance(provider, str) or not provider:
        return None
    parsed = urllib.parse.urlsplit(api_base)
    host = parsed.hostname or ""
    if (parsed.scheme not in {"http", "https"} or not host or parsed.username
            or parsed.password or parsed.query or parsed.fragment):
        return None
    if parsed.path not in {"", "/", "/v1", "/v1beta"}:
        return None
    if host not in CLIPROXY_TRUSTED_HOSTS and not _is_loopback_host(host):
        return None
    netloc = (f"[{host}]" if ":" in host else host)
    netloc += f":{parsed.port}" if parsed.port is not None else ""
    return urllib.parse.urlunsplit((parsed.scheme, netloc, "", "", "")), provider


def choose_cliproxy_upstream(found, upstreams=None, banned=None) -> str | None:
    """Choose the first operator-configured upstream that the proxy advertises.

    Skips any upstream the planner would refuse as banned -- the same
    ``_model_banned`` matcher, so a ban on the public tail counts, not only
    an exact upstream id -- so that a banned first upstream does not block
    the entire route: an advertised unbanned alternative is selected instead.
    A routing suffix is not an identity: banning ``model`` does not ban
    ``vendor/model-openrouter``.
    """
    if upstreams is None:
        _, upstreams, _, _ = _cliproxy_settings()
    present = set(found)
    for identifier in upstreams:
        if identifier in present and not _model_banned(banned, identifier):
            return identifier
    return None


def cliproxy_sibling_info(existing, public_model=None):
    """Copy approved metadata fields from the first non-owned sibling of the public group."""
    if public_model is None:
        public_model = _cliproxy_settings()[0]
    rows = [
        row for row in existing
        if row.get("model_name") == public_model
        and not _cliproxy_route_owned(row.get("model_info") or {})
    ]
    if not rows:
        return {}
    info = rows[0].get("model_info") or {}
    return {
        field: info[field] for field in CLIPROXY_ROUTE_COPY_FIELDS
        if info.get(field) is not None
    }


def plan_cliproxy_route(
    existing, upstream, *, api_base=None, credentials=None, public_model=None,
    provider_override=None, banned=None,
):
    """Plan an operator-configured route only when its credential is verified.

    LiteLLM's saved credential is the identity authority. Transport and provider
    must be bound by explicit operator configuration or trusted existing data.
    An operator-banned upstream or public name plans nothing (``"banned"``).
    """
    if not isinstance(existing, list) or len(existing) > CLIPROXY_ROUTE_MAX:
        raise ValueError("invalid registry or registry exceeds its ceiling")
    runtime_model, _, _, runtime_provider = _cliproxy_settings()
    public_model = public_model if public_model is not None else runtime_model
    provider_override = (
        provider_override if provider_override is not None else runtime_provider
    )
    if not public_model:
        raise ValueError("CLIProxyAPI public model is not configured")
    if upstream is not None and _model_banned(banned, upstream, public_model):
        return "banned", None
    credential_rows = [
        item for item in credentials or ()
        if isinstance(item, dict)
        and item.get("credential_name") == CLIPROXY_CREDENTIAL
    ]
    if len(credential_rows) != 1:
        return CLIPROXY_CREDENTIAL_UNAVAILABLE, None
    same = [row for row in existing if row.get("model_name") == public_model]
    owned = [row for row in same if _cliproxy_route_owned(row.get("model_info") or {})]
    if len(owned) > 1:
        raise ValueError("ambiguous CLIProxyAPI route for " + public_model)
    if any((row.get("litellm_params") or {}).get("litellm_credential_name")
           != CLIPROXY_CREDENTIAL for row in owned):
        raise ValueError("owned CLIProxyAPI route uses a different credential")
    if upstream is None:
        return "absent", None
    previous = owned[0] if owned else None
    if previous and not isinstance(previous.get("model_info", {}).get("id"), str):
        raise ValueError("owned route has no deployment id")
    if previous:
        previous_params = previous.get("litellm_params") or {}
        previous_base = str(previous_params.get("api_base") or "")
        parsed_previous = urllib.parse.urlsplit(previous_base)
        previous_host = parsed_previous.hostname or ""
        if (parsed_previous.scheme not in {"http", "https"}
                or parsed_previous.username or parsed_previous.password
                or parsed_previous.query or parsed_previous.fragment
                or parsed_previous.path not in {"", "/", "/v1", "/v1beta"}
                or (previous_host not in CLIPROXY_TRUSTED_HOSTS
                    and not _is_loopback_host(previous_host)
                    and api_base is None)):
            raise ValueError("owned route has no trusted local proxy transport")
        if api_base is None:
            suffix = "/v1beta" if previous_base.endswith("/v1beta") else "/v1"
            api_base = previous_base[:-len(suffix)]
    orders = []
    for row in same:
        if row is previous:
            continue
        order = row.get("litellm_params", {}).get("order", 1)
        if isinstance(order, bool) or not isinstance(order, int):
            raise ValueError("invalid routing order for " + CLIPROXY_PUBLIC_MODEL)
        orders.append(order)
    order = 1 if 1 not in orders else (max(orders) if orders else 0) + 1
    if previous and 1 in orders:
        current = previous.get("litellm_params", {}).get("order")
        if isinstance(current, int) and not isinstance(current, bool) and current >= 1:
            order = current
    info = cliproxy_sibling_info(existing, public_model)
    if previous:
        info.update(previous.get("model_info") or {})
    credential = credential_rows[0]
    values = credential.get("credential_values") or {}
    if not isinstance(values, dict):
        values = {}
    details = credential.get("credential_info") or {}
    if not isinstance(details, dict):
        details = {}
    stored_provider = (
        values.get("custom_llm_provider") or values.get("provider")
        or details.get("custom_llm_provider")
    )
    previous_params = (previous or {}).get("litellm_params") or {}
    provider_config = stored_provider or provider_override
    if previous is not None:
        provider_config = provider_config or previous_params.get("custom_llm_provider")
    if not provider_config:
        return CLIPROXY_CREDENTIAL_UNAVAILABLE, None
    provider = str(provider_config).strip().lower()
    provider = CLIPROXY_PROVIDERS.get(provider, provider)
    if provider not in {"openai", "gemini", "anthropic", "xai"}:
        raise ValueError("unsupported configured CLIProxyAPI provider")
    configured_base = (api_base or "").rstrip("/")
    if not configured_base:
        if previous is None:
            return CLIPROXY_TRANSPORT_UNAVAILABLE, None
        configured_base = str(previous_params.get("api_base") or "").rsplit("/", 1)[0]
    parsed_base = urllib.parse.urlsplit(configured_base)
    if (parsed_base.scheme not in {"http", "https"} or not parsed_base.hostname
            or parsed_base.username or parsed_base.password or parsed_base.query
            or parsed_base.fragment
            or (parsed_base.hostname not in CLIPROXY_TRUSTED_HOSTS
                and not _is_loopback_host(parsed_base.hostname or ""))):
        raise ValueError("CLIProxyAPI base URL is not a trusted local transport")
    api_path = "/v1beta" if provider == "gemini" else "/v1"
    info.update({
        "mode": "chat",
        "base_model": public_model,
        "litellm_provider": provider,
        "cliproxy_route_sync": CLIPROXY_ROUTE_OWNER,
        "cliproxy_upstream_model": upstream,
    })
    if previous:
        info["id"] = previous["model_info"]["id"]
    params = catalog.reasoning_effort_allowed(catalog.prompt_cache_drop({
        "model": provider + "/" + upstream,
        "custom_llm_provider": provider,
        "api_base": configured_base + api_path,
        "litellm_credential_name": CLIPROXY_CREDENTIAL,
        "order": order,
    }), info)
    if any(params.get(field) for field in ("api_key", "headers", "extra_headers")):
        raise ValueError("CLIProxyAPI route contains a static credential")
    body = {"model_name": public_model, "litellm_params": params, "model_info": info}
    if not previous:
        if len(existing) + 1 > CLIPROXY_ROUTE_MAX:
            raise ValueError("registry ceiling would be exceeded")
        return "create", body
    same_route = all(
        previous.get("litellm_params", {}).get(key) == value
        for key, value in params.items()
    )
    same_info = all(
        previous.get("model_info", {}).get(key) == value
        for key, value in info.items()
    )
    return ("unchanged" if same_route and same_info else "update"), body


def sync_cliproxy_route(client, home: Path, rows: list[dict], apply: bool = False, banned=None) -> dict:
    """Sync the operator-configured route through its stored credential."""
    public_model, upstreams, base, provider = _cliproxy_settings()
    if not public_model or not upstreams:
        return {"configured": False}
    container = litellm_container()
    credentials_response = client.get("/credentials")
    if credentials_response.get("error_status") is not None:
        return {"skipped": "credentials_unavailable"}
    credentials = credentials_response.get("credentials") or []
    matches = [
        item for item in credentials
        if isinstance(item, dict)
        and item.get("credential_name") == CLIPROXY_CREDENTIAL
    ]
    if len(matches) != 1:
        return {"skipped": "credential_missing_or_ambiguous"}
    owned = [
        row for row in rows
        if row.get("model_name") == public_model
        and _cliproxy_route_owned(row.get("model_info") or {})
        and (row.get("litellm_params") or {}).get("litellm_credential_name")
        == CLIPROXY_CREDENTIAL
    ]
    if len(owned) > 1:
        return {"skipped": "owned_route_ambiguous"}
    if owned:
        binding = _cliproxy_base_from_owned_route(owned[0])
        if binding is not None:
            saved_base, saved_provider = binding
            base = base or saved_base
            provider = provider or saved_provider.strip().lower()
    if not base or not provider:
        return {"skipped": CLIPROXY_TRANSPORT_UNAVAILABLE}
    try:
        found = proxy_models(base, container=container)
    except (RuntimeError, ValueError) as error:
        return {"skipped": str(error)}
    upstream = choose_cliproxy_upstream(found, upstreams, banned=banned)
    action, body = plan_cliproxy_route(
        rows, upstream, api_base=base, credentials=credentials,
        public_model=public_model, provider_override=provider, banned=banned,
    )
    if action == CLIPROXY_CREDENTIAL_UNAVAILABLE:
        return {"skipped": "credential_missing_or_ambiguous"}
    report = {
        "checked_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "catalog_models": len(found),
        "upstream_model": upstream,
        "action": action,
        "public_model": public_model,
        "other_credentials_preserved": True,
        "no_models_removed": True,
    }
    if body is not None:
        atomic(home / "cliproxy-route-sync-preview.json", {"action": action, **body})
    if apply and action == "create":
        result = client.post("/model/new", body)
        if result.get("error_status") is not None:
            raise RuntimeError("gateway refused the CLIProxyAPI registration")
        identifier = (result.get("model_info") or {}).get("id") or result.get("model_id")
        if not isinstance(identifier, str) or not identifier:
            raise ValueError("registration response has no deployment id")
        report["deployment_id"] = identifier
    elif apply and action == "update" and body is not None:
        identifier = body["model_info"]["id"]
        result = client.patch(f"/model/{urllib.parse.quote(identifier, safe='')}/update", body)
        if result.get("error_status") is not None:
            raise RuntimeError("gateway refused the CLIProxyAPI update")
        report["deployment_id"] = identifier
    if apply and action in {"create", "update"} and body is not None:
        identifier = report["deployment_id"]
        response = client.get("/model/info")
        live_rows = response.get("data")
        matching = [
            row for row in live_rows
            if isinstance(row, dict)
            and (row.get("model_info") or {}).get("id") == identifier
        ] if isinstance(live_rows, list) else []
        report["verified"] = (
            response.get("error_status") is None and len(matching) == 1
            and matching[0].get("model_name") == body["model_name"]
            and all(
                (matching[0].get(section) or {}).get(key) == value
                for section in ("litellm_params", "model_info")
                for key, value in body[section].items()
            )
        )
        if report["verified"]:
            atomic(home / "cliproxy-route-sync-state.json",
                   {"deployment_id": identifier, "upstream_model": upstream})
        else:
            report["error"] = "deployment_readback_mismatch"
    atomic(home / "cliproxy-route-sync-report.json", report)
    return report


# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# LM Studio local inference catalog: the credential (api_base + api_key) lives
# in the LiteLLM database, so discovery runs inside the LiteLLM container and
# never prints the key.


CATALOG_NO_REDIRECT = """
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

opener = urllib.request.build_opener(NoRedirect())
"""


LMSTUDIO_DISCOVERY = r"""
import os, json, hashlib, base64, time, urllib.error, urllib.request
import psycopg, nacl.secret
""" + CATALOG_NO_REDIRECT + r"""
from urllib.parse import urlsplit, urlunsplit
# One budget for the whole discovery. The credential lookup and the listing
# requests spend it too: starting the clock after them would let a slow read
# push the probes past the subprocess timeout and lose the partial result.
deadline = time.monotonic() + 120
cred = os.environ.get("LMSTUDIO_CREDENTIAL", "lmstudio")
u = urlsplit(os.environ["DATABASE_URL"])
with psycopg.connect(urlunsplit((u.scheme, u.netloc, u.path, "", "")), connect_timeout=5,
                     options="-c statement_timeout=5000 -c default_transaction_read_only=on") as conn:
    rows = conn.execute(
        'SELECT credential_values FROM "LiteLLM_CredentialsTable" WHERE credential_name=%s',
        (cred,),
    ).fetchall()
if len(rows) != 1:
    raise SystemExit(2)
salt = os.environ.get("LITELLM_SALT_KEY") or os.environ["LITELLM_MASTER_KEY"]
box = nacl.secret.SecretBox(hashlib.sha256(salt.encode()).digest())
def dec(s):
    if not isinstance(s, str):
        return s
    if s.startswith("v2:gcm:"):
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        b = base64.urlsafe_b64decode(s[7:])
        return AESGCM(hashlib.sha256(salt.encode()).digest()).decrypt(b[:12], b[12:], None).decode()
    try:
        return box.decrypt(base64.urlsafe_b64decode(s)).decode()
    except Exception:
        return s
values = {k: dec(v) for k, v in rows[0][0].items()}
base = str(values.get("api_base") or "").rstrip("/")
if not base:
    raise SystemExit(3)
root = base[:-3] if base.endswith("/v1") else base
key = str(values.get("api_key") or "").strip()
headers = {"Accept": "application/json"}
if key:
    headers["Authorization"] = "Bearer " + key
data = None
last_err = None
for url in (root + "/api/v0/models", base + "/models"):
    remaining = deadline - time.monotonic()
    if remaining <= 1:
        last_err = "budget_exhausted: lm_studio"
        break
    try:
        req = urllib.request.Request(url, headers=headers)
        with opener.open(req, timeout=min(15, max(1, remaining))) as response:
            page = json.load(response)
        items = page.get("data") if isinstance(page, dict) else None
        if isinstance(items, list):
            data = items
            break
    except urllib.error.HTTPError as exc:
        last_err = f"http_{exc.code}: lm_studio"
        exc.close()
    except (OSError, ValueError) as exc:
        last_err = type(exc).__name__
if data is None:
    raise SystemExit("lmstudio discovery failed: " + str(last_err))

# A listing is not proof the id loads: a stale alias appears in /v1/models and
# still answers "invalid model identifier", and an embedding id probed on the
# chat route answers "not an LLM". Probe each id on its own route so discovery
# can delete the dead entries instead of reading them on every scheduled run.
# The whole listing has a fixed budget, and a silent model can spend 20s of it.
# A probe that starts after the budget is exhausted reports "unknown" -- which
# never deletes anything -- instead of running the job past its timeout.

def probe(item):
    mid = str(item.get("id") or "").strip()
    if not mid:
        return "invalid"
    kind = str(item.get("type") or "").strip().lower()
    arch = str(item.get("arch") or "").strip().lower()
    # An embedding model can be listed as ``vlm`` (embeddinggemma is), so the
    # architecture and the id decide when the advertised type does not.
    embed = kind in ("embedding", "embeddings") or "embed" in arch or (
        not kind and "embed" in mid.lower())
    if kind in ("decision", "decisions"):
        # A decision model answers a schema, not a chat turn; a chat probe would
        # only record "invalid model identifier" as if the route were dead.
        return "unknown"
    path = "/embeddings" if embed else "/chat/completions"
    body = {"model": mid, "input": "ping"} if embed else {
        "model": mid, "max_tokens": 1,
        "messages": [{"role": "user", "content": "ping"}]}
    request = urllib.request.Request(
        base + path, data=json.dumps(body).encode(), method="POST",
        headers={**headers, "Content-Type": "application/json"})
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return "unknown"
    try:
        with opener.open(request, timeout=min(20, max(1, remaining))):
            return "ok"
    except urllib.error.HTTPError as exc:
        if exc.code in (301, 302, 303, 307, 308):
            exc.close()
            return "unknown"
        raw = exc.read()
        exc.close()
        detail = (raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray))
                  else str(raw)).lower()
        # "invalid model identifier" is about the id; "not an LLM" is about the
        # route we guessed. When the type was not advertised, a wrong route is
        # not proof the model is gone -- and deleting on it would remove a live
        # embedding deployment that no longer appears as chat.
        dead = ("invalid model identifier", "invalid model", "model not found",
                "does not exist", "unknown model")
        if any(word in detail for word in dead):
            return "invalid"
        wrong_route = ("not an llm", "not a chat model", "does not support chat")
        if any(word in detail for word in wrong_route):
            return "invalid" if kind or arch else "unknown"
        return "unknown"
    except (OSError, ValueError):
        return "unknown"

from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(max_workers=8) as pool:
    verdicts = list(pool.map(probe, data))
for item, verdict in zip(data, verdicts):
    if isinstance(item, dict):
        item["probe"] = verdict
print(json.dumps({"api_base": base, "models": data}))
"""


def lmstudio_catalog(credential: str = LMSTUDIO_CREDENTIAL) -> tuple[str, list[dict]]:
    """Query LM Studio through the gateway container using its stored credential."""
    try:
        completed = subprocess.run(
            [
                "docker", "exec", "-i",
                "-e", f"LMSTUDIO_CREDENTIAL={credential}",
                litellm_container(), "python", "-",
            ],
            input=LMSTUDIO_DISCOVERY, text=True, capture_output=True, timeout=150,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("LM Studio catalog discovery timed out") from error
    if completed.returncode != 0:
        detail = (completed.stderr or "").strip()[:160]
        raise RuntimeError(
            f"LM Studio catalog discovery failed with status {completed.returncode}"
            + (f": {detail}" if detail else "")
        )
    payload = json.loads(completed.stdout)
    api_base = payload.get("api_base") if isinstance(payload, dict) else None
    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(api_base, str) or not api_base or not isinstance(models, list):
        raise ValueError("LM Studio catalog response is malformed")
    return api_base.rstrip("/"), models


def lmstudio_public_name(upstream_id: str, colliding_tails: set[str]) -> str:
    """Slashless public model name; disambiguate only when two models share a tail."""
    tail = catalog.strip_routing_suffix(upstream_id.rsplit("/", 1)[-1])
    if tail in colliding_tails:
        return catalog.strip_routing_suffix(upstream_id.replace("/", "-"))
    return tail


def _identity_name(upstream_id: str, occupied: set[str], namespace: str) -> str:
    """Escape the full upstream id when a public tail is already occupied.

    Only ASCII lowercase and digits are kept verbatim: an uppercase letter is
    escaped too, so the generated name survives a later lowercase
    normalization (``case_normalize_pass``) without two distinct upstream ids
    merging into one group.
    """
    encoded = "".join(
        char if char in "abcdefghijklmnopqrstuvwxyz0123456789" else f"_{ord(char):x}_"
        for char in upstream_id
    )
    candidate = f"{namespace}-{encoded}"
    if candidate in occupied or catalog.strip_routing_suffix(candidate) != candidate:
        raise ValueError(f"{namespace} public identity collision for {upstream_id}")
    return candidate


def lmstudio_identity_name(upstream_id: str, occupied: set[str]) -> str:
    """A collision-free name from the upstream id, not a numeric counter.

    Escaping each non-alphanumeric character preserves the entire model id and
    cannot collide with another upstream path whose slashless spelling happens
    to match. The prefix names the local transport, not a model provider; it
    is present only when the plain and slashless names are already occupied.
    """
    return _identity_name(upstream_id, occupied, "lmstudio")


def lmstudio_mode(model: dict) -> str | None:
    """The serving mode LM Studio advertises, when it can be trusted.

    ``type`` is the direct claim, but an embedding model is routinely listed as
    ``vlm`` (``embeddinggemma`` reports ``type: vlm`` with
    ``arch: embedding_gemma2``), and registering that as chat hands the router a
    model whose every chat probe is a 400. The architecture, then the id, are
    consulted before the generic ``llm``/``vlm`` label is believed. A model
    whose kind cannot be determined is left alone rather than registered as
    chat.
    """
    raw = str(model.get("type") or "").strip().lower()
    arch = str(model.get("arch") or "").strip().lower()
    identifier = str(model.get("id") or "").strip().lower()
    if raw in ("embedding", "embeddings"):
        return "embedding"
    if "embed" in arch or (not raw and "embed" in identifier):
        return "embedding"
    if raw in ("decision", "decisions"):
        return "decisions"
    if raw in ("llm", "vlm"):
        return "chat"
    return None


def plan_lmstudio(models: list[dict], existing: list[dict], api_base: str,
                  prices: dict | None = None,
                  credential: str = LMSTUDIO_CREDENTIAL, banned=None) -> list[tuple[str, dict]]:
    """Plan deployments for advertised models whose serving mode can be determined."""
    if not isinstance(existing, list) or len(existing) > LMSTUDIO_MAX:
        raise ValueError("invalid registry or registry exceeds its ceiling")
    if not isinstance(api_base, str) or not api_base.strip():
        raise ValueError("LM Studio api_base is required")
    api_base = api_base.rstrip("/")
    prices = prices or {}
    context_limit = lmstudio_context_limits().get(credential)

    valid_models: list[dict] = []
    seen_ids: set[str] = set()
    tail_counts: dict[str, int] = {}
    for model in models:
        if not isinstance(model, dict):
            continue
        identifier = model.get("id")
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError("invalid LM Studio model id")
        identifier = identifier.strip()
        if identifier in seen_ids:
            continue
        seen_ids.add(identifier)
        tail = catalog.strip_routing_suffix(identifier.rsplit("/", 1)[-1])
        tail_counts[tail] = tail_counts.get(tail, 0) + 1
        valid_models.append({**model, "id": identifier})

    colliding_tails = {tail for tail, count in tail_counts.items() if count > 1}
    by_name: dict[str, list[dict]] = {}
    owned_by_id: dict[str, list[dict]] = {}
    manual_routes = set()
    for row in existing:
        by_name.setdefault(row["model_name"], []).append(row)
        info = row.get("model_info") or {}
        params = row.get("litellm_params") or {}
        upstream_id = info.get("lmstudio_model_id")
        # A listing only proves what this one endpoint serves. Deletions stay
        # with the credential being synced; another endpoint's deployment is
        # simply not in this listing, not gone.
        if (
            info.get("lmstudio_sync") == LMSTUDIO_OWNER
            and isinstance(upstream_id, str)
            and params.get("litellm_credential_name") == credential
        ):
            owned_by_id.setdefault(upstream_id, []).append(row)
        route = params.get("model")
        if (
            info.get("lmstudio_sync") != LMSTUDIO_OWNER
            and params.get("litellm_credential_name") == credential
            and isinstance(route, str)
        ):
            manual_routes.add(route)

    # A listing is not a guarantee: the id may be stale or the wrong route.
    # Deletions are limited to owned routes and need a non-empty catalogue, so
    # an unmounted endpoint cannot wipe the registry.
    invalid_ids = {
        str(model["id"]) for model in valid_models if model.get("probe") == "invalid"
    }
    present_ids = {str(model["id"]) for model in valid_models}
    deletions: list[tuple[str, dict]] = []
    if present_ids:
        for upstream_id, group in sorted(owned_by_id.items()):
            reason = "invalid_model" if upstream_id in invalid_ids else (
                "not_listed" if upstream_id not in present_ids else None)
            if reason is None:
                continue
            for row in group:
                identifier = (row.get("model_info") or {}).get("id")
                if not identifier:
                    continue
                deletions.append(("delete", {
                    "model_name": row["model_name"],
                    "deployment": identifier,
                    "reason": reason,
                }))
    if len(deletions) > 32:
        raise ValueError(
            "LM Studio catalogue would delete " + str(len(deletions))
            + " routes; refusing a mass removal"
        )

    planned, creates = list(deletions), 0
    allocated: set[str] = set()
    for model in valid_models:
        upstream_id = model["id"]
        if model.get("probe") == "invalid":
            continue
        owned = owned_by_id.get(upstream_id, [])
        if len(owned) > 1:
            # Keep the registry intact; an operator must resolve ambiguous ownership.
            raise ValueError("ambiguous LM Studio route for " + upstream_id)
        previous = owned[0] if owned else None

        raw_type = str(model.get("type") or "").strip().lower()
        mode = lmstudio_mode(model)
        if mode is None:
            # The OpenAI-compatible listing can omit type. Leave unknown routes alone.
            continue
        if mode == "decisions":
            # A decision engine answers a schema, not a conversation, and its
            # wire shape is not verified; registering it would add a classifier
            # candidate that cannot answer.
            continue
        is_embedding = mode == "embedding"

        if _model_banned(banned, upstream_id, previous["model_name"] if previous else None):
            continue
        if previous:
            # Keep the registration's existing public name: re-stripping it
            # through strip_routing_suffix would turn 'lmstudio-nim' back into
            # 'lmstudio' and drift every re-plan of this model away from the
            # name the registry already owns.
            public = previous["model_name"]
        else:
            if "lm_studio/" + upstream_id in manual_routes:
                continue
            preferred = lmstudio_public_name(upstream_id, colliding_tails)
            occupants = by_name.get(preferred, [])
            collision = preferred in allocated or any(
                (row.get("model_info") or {}).get("lmstudio_sync") == LMSTUDIO_OWNER
                for row in occupants
            )
            manual = [
                row["litellm_params"].get("model")
                for row in occupants
                if (row.get("litellm_params") or {}).get("litellm_credential_name") == credential
                and (row.get("model_info") or {}).get("lmstudio_sync") != LMSTUDIO_OWNER
            ]
            if any(
                not isinstance(route, str) or not route.startswith("lm_studio/")
                for route in manual
            ):
                continue  # Never adopt or duplicate a manually configured route.
            collision = collision or bool(manual)
            public = preferred
            # The plain tail may deliberately join another provider's group.
            if collision or (occupants and preferred != upstream_id.rsplit("/", 1)[-1]):
                if "/" in upstream_id:
                    public = upstream_id.replace("/", "-")
                    if catalog.strip_routing_suffix(public) != public:
                        public = upstream_id.replace("/", "__")
                else:
                    public = "lmstudio__" + upstream_id
                # A qualifier can still end in a provider suffix (org__foo-nim).
                # Escape the full identity rather than publish a different group.
                if (public in by_name or public in allocated
                        or catalog.strip_routing_suffix(public) != public):
                    try:
                        public = _identity_name(
                            upstream_id, set(by_name) | allocated, "lmstudio"
                        )
                    except ValueError as error:
                        planned.append(("error", {"model_name": preferred,
                                                  "detail": str(error)}))
                        continue
            if _model_banned(banned, upstream_id, public):
                continue
            allocated.add(public)
        same = by_name.get(public, [])

        orders = []
        for row in same:
            if row is previous:
                continue
            order = row.get("litellm_params", {}).get("order", 1)
            if isinstance(order, bool) or not isinstance(order, int):
                continue
            orders.append(order)
        order = previous["litellm_params"].get("order") if previous else (max(orders) if orders else 0) + 1
        if isinstance(order, bool) or not isinstance(order, int) or order < 1:
            order = (max(orders) if orders else 0) + 1

        info = dict(previous["model_info"]) if previous else {}
        info.update({
            "mode": mode,
            "litellm_provider": "lm_studio",
            "lmstudio_sync": LMSTUDIO_OWNER,
            "lmstudio_model_id": upstream_id,
        })
        ctx = model.get("max_context_length")
        if context_limit:
            ctx = min(ctx, context_limit) if (
                isinstance(ctx, int) and not isinstance(ctx, bool) and ctx > 0
            ) else context_limit
        if isinstance(ctx, int) and not isinstance(ctx, bool) and ctx > 0:
            info["max_input_tokens"] = ctx
            if not is_embedding:
                max_out = min(max(ctx // 4, 4096), 32768)
                info["max_output_tokens"] = max_out
                info["max_tokens"] = max_out
        elif not is_embedding and "max_output_tokens" not in info:
            info["max_output_tokens"] = 8192
            info["max_tokens"] = 8192

        if raw_type == "vlm" and mode == "chat":
            info["supports_vision"] = True
        caps = model.get("capabilities")
        if isinstance(caps, list) and "tool_use" in caps:
            info["supports_function_calling"] = True

        params = catalog.reasoning_effort_allowed(catalog.prompt_cache_drop({
            "model": "lm_studio/" + upstream_id,
            "custom_llm_provider": "lm_studio",
            "api_base": api_base,
            "litellm_credential_name": credential,
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
            "order": order,
        }), info)
        if any(params.get(field) for field in ("api_key", "headers", "extra_headers")):
            raise ValueError("LM Studio route contains a static credential for " + upstream_id)

        body = {"model_name": public, "litellm_params": params, "model_info": info}
        if previous:
            same_fields = all(
                previous[section].get(key) == value
                for section in ("litellm_params", "model_info")
                for key, value in body[section].items()
            )
            action = "unchanged" if same_fields else "update"
        else:
            action = "create"
            creates += 1
        planned.append((action, body))

    if len(existing) + creates > LMSTUDIO_MAX:
        raise ValueError("registry ceiling would be exceeded")
    return planned


def lmstudio_context_limits() -> dict[str, int]:
    """Per-credential input caps for endpoints that cannot serve their advertised window.

    A local MLX server may advertise a 128k window while its memory guard can
    only prefill a fraction of it. ``LMSTUDIO_CONTEXT_LIMITS=macbook=16384``
    registers the smaller window instead of promising one that will fail.
    """
    limits: dict[str, int] = {}
    for part in (os.environ.get("LMSTUDIO_CONTEXT_LIMITS") or "").split(","):
        name, separator, value = part.partition("=")
        if separator and name.strip() and value.strip().isdigit():
            cap = int(value.strip())
            if cap > 0:
                limits[name.strip()] = cap
    return limits


def lmstudio_credentials() -> tuple[str, ...]:
    """Every LM Studio endpoint to sync, one LiteLLM credential each.

    ``LMSTUDIO_CREDENTIAL`` accepts a comma-separated list, so a local
    GPU-backed server and a remote Mac can both be discovered without a second
    Syncer. Each credential stores its own api_base inside LiteLLM.
    """
    raw = os.environ.get("LMSTUDIO_CREDENTIAL") or LMSTUDIO_CREDENTIAL
    return tuple(dict.fromkeys(item.strip() for item in raw.split(",") if item.strip()))


def sync_lmstudio(client, home: Path, rows: list[dict], prices: dict | None = None,
                  apply: bool = False, credential: str | None = None, banned=None) -> dict:
    """Sync every configured LM Studio credential (one endpoint per credential)."""
    if credential:
        return _sync_lmstudio(client, home, rows, prices, apply, credential, banned=banned)
    names = lmstudio_credentials()
    reports: dict[str, dict] = {}
    for name in names:
        try:
            reports[name] = _sync_lmstudio(client, home, rows, prices, apply, name, banned=banned)
        except (OSError, RuntimeError, ValueError) as error:
            if len(names) == 1:
                raise
            # One laptop being asleep must not hide the GPU server's catalogue.
            reports[name] = {"error": f"{type(error).__name__}: {error}"}
        if apply:
            # The next endpoint must see the deployments the previous one added.
            response = client.get("/model/info")
            current = response.get("data")
            if response.get("error_status") is None and isinstance(current, list):
                rows = current
    if len(reports) == 1:
        return next(iter(reports.values()))
    healthy = [report for report in reports.values() if "error" not in report]
    return {
        "credentials": reports,
        "created": sum(int(r.get("created") or 0) for r in healthy),
        "updated": sum(int(r.get("updated") or 0) for r in healthy),
        "deleted": sum(int(r.get("deleted_count") or 0) for r in healthy),
    }


def _sync_lmstudio(client, home: Path, rows: list[dict], prices: dict | None,
                   apply: bool, credential: str, banned=None) -> dict:
    """Discover models on one LM Studio endpoint and register missing ones."""
    api_base, models = lmstudio_catalog(credential=credential)
    planned = plan_lmstudio(models, rows, api_base, prices=prices, credential=credential, banned=banned)
    report = {
        "checked_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "api_base": api_base,
        "credential": credential,
        "catalog_models": len(models),
        "planned": {
            action: sum(item == action for item, _ in planned)
            for action in ("create", "update", "unchanged", "delete")
        },
        "models": [body["model_name"] for _, body in planned],
        "deleted": [body for action, body in planned if action == "delete"],
    }
    # A plan-stage name collision refuses one model before anything is written,
    # so the caller must see it whether or not this run applies; the apply loop
    # below adds only failures that happened while writing.
    failures: list[dict] = [
        # The isolated refusal of one ambiguous model, planned above.
        {
            "action": "create", "model": (body or {}).get("model_name"),
            "detail": str((body or {}).get("detail") or "identity_collision"),
        }
        for action, body in planned
        if action == "error"
    ]
    atomic(home / "lmstudio-sync-preview.json", [{"action": action, **body} for action, body in planned])
    if apply:
        created = updated = deleted = 0
        # One refused route must not keep the endpoint's other models out of the
        # registry: collect the failures and carry on with the independent ones.
        for action, body in planned:
            if action == "error":
                # Already recorded above, before anything was written.
                continue
            if action == "delete":
                result = client.post("/model/delete", {"id": body["deployment"]})
                status = result.get("error_status")
                if status is not None:
                    failures.append({
                        "action": "delete", "model": body["model_name"],
                        "detail": "error_" + str(status),
                    })
                    continue
                deleted += 1
            elif action == "create":
                result = client.post("/model/new", body)
                if result.get("error_status") is not None:
                    failures.append({
                        "action": "create", "model": body["model_name"],
                        "detail": "error_" + str(result["error_status"]),
                    })
                    continue
                created += 1
            elif action == "update":
                identifier = body["model_info"]["id"]
                result = client.patch(f"/model/{urllib.parse.quote(identifier, safe='')}/update", body)
                if result.get("error_status") is not None:
                    failures.append({
                        "action": "update", "model": body["model_name"],
                        "detail": "error_" + str(result["error_status"]),
                    })
                    continue
                updated += 1
        report["created"] = created
        report["updated"] = updated
        report["deleted_count"] = deleted
    if failures:
        report["failed"] = failures
    atomic(home / "lmstudio-sync-report.json", report)
    return report




# --------------------------------------------------------------------------
# Generic LiteLLM credentials: discover and register usable models for every
# credential no dedicated syncer already covers.

CREDENTIAL_OWNER = "credential-auto-sync-v1"
CREDENTIAL_MAX = 1024
CREDENTIAL_PER_CAP = 32
CREDENTIAL_RETRY_TTL_SECONDS = 86400
# Local inference is owned by the LM Studio syncer, which reads the same
# credentials and enforces its own context limits.
DEDICATED_SYNC_PROVIDERS = frozenset({"lm_studio"})
NON_CHAT_CREDENTIAL_PROVIDERS = frozenset({"cursor", "cursor-chat-bridge"})
CHAT_ONLY_HOSTS = frozenset({"integrate.api.nvidia.com"})
LOCAL_ZERO_COST_PROVIDERS = frozenset({"lm_studio", "ollama"})

# Utility, guard, safety, audio/image/video-only, or non-chat models that
# should not be auto-registered as general-purpose chat/embedding deployments.
CREDENTIAL_SKIP_SUBSTRINGS = (
    "nemoguard",
    "safety-guard",
    "content-safety",
    "video-detector",
    "gliner",
    "nvclip",
    "moderation",
    "whisper",
    "transcribe",
    "tts",
    "realtime",
    "audio",
    "image",
    "lyria",
    "robotics",
    "computer-use",
    "deep-research",
    "nano-banana",
    "gpt-live",
    "calibration",
    "riva-translate",
    "embedqa",
    "nemoretriever",
    "embed-qa",
    "rerank",
    "starcoder2",
    "antigravity",
    "-search-api",
    "-healthcare",
    "chat-latest",
    "flash-latest",
    "flash-lite-latest",
    "pro-latest",
)
DATED_SNAPSHOT_RE = re.compile(
    r"-(?:\d{4}-\d{2}-\d{2}|\d{2}-\d{4}|1106|0125|0613|0301|20\d{6})$"
)

CREDENTIAL_DISCOVERY = r"""
import base64, hashlib, json, os, re, urllib.error, urllib.request
from urllib.parse import urlsplit, urlunsplit
import psycopg, nacl.secret
""" + CATALOG_NO_REDIRECT + r"""

# Kept in sync with the module-level ``bytez_models_base``: this script runs in
# the LiteLLM container, so it cannot import the helper.
def bytez_models_base(api_base=""):
    base = (api_base or "").strip().rstrip("/")
    if not base:
        return "https://api.bytez.com/models/v2"
    for suffix in ("/openai/v1", "/openai", "/v1", "/list/models"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    if base.endswith("/models/v2"):
        return base
    return base + "/models/v2"

DEFAULT_BASES = {
    "mistralai": "https://api.mistral.ai/v1", "mistral": "https://api.mistral.ai/v1",
    "groq": "https://api.groq.com/openai/v1",
    "together": "https://api.together.xyz/v1",
    "together_ai": "https://api.together.xyz/v1",
    "fireworks": "https://api.fireworks.ai/inference/v1",
    "fireworks_ai": "https://api.fireworks.ai/inference/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "xai": "https://api.x.ai/v1",
    "perplexity": "https://api.perplexity.ai",
    "cohere": "https://api.cohere.com/v1",
    "cerebras": "https://api.cerebras.ai/v1",
    "sambanova": "https://api.sambanova.ai/v1",
    "hyperbolic": "https://api.hyperbolic.xyz/v1",
    "novita": "https://api.novita.ai/v3/openai",
}

def default_base(provider):
    key = (provider or "").strip().lower().replace("-", "_").replace(" ", "_")
    return DEFAULT_BASES.get(key)

targets = json.loads(os.environ.get("TARGET_CREDENTIALS_JSON", "[]"))
if not targets:
    print("[]")
    raise SystemExit(0)

u = urlsplit(os.environ["DATABASE_URL"])
with psycopg.connect(
    urlunsplit((u.scheme, u.netloc, u.path, "", "")),
    connect_timeout=5,
    options="-c statement_timeout=5000 -c default_transaction_read_only=on",
) as conn:
    rows = conn.execute(
        'SELECT credential_name, credential_values, credential_info '
        'FROM "LiteLLM_CredentialsTable" '
        'WHERE credential_name = ANY(%s) ORDER BY credential_name',
        (targets,),
    ).fetchall()

salt = os.environ.get("LITELLM_SALT_KEY") or os.environ["LITELLM_MASTER_KEY"]
box = nacl.secret.SecretBox(hashlib.sha256(salt.encode()).digest())

def dec(s):
    if not isinstance(s, str):
        return s
    if s.startswith("v2:gcm:"):
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        b = base64.urlsafe_b64decode(s[7:])
        return AESGCM(hashlib.sha256(salt.encode()).digest()).decrypt(b[:12], b[12:], None).decode()
    try:
        return box.decrypt(base64.urlsafe_b64decode(s)).decode()
    except Exception:
        return s

def describe_http_error(exc):
    # Provider bodies can echo arbitrary credential formats, not only sk- keys.
    # A status is sufficient for discovery; never export reflected error text.
    return ""


RETIREMENT_DATE_KEYS = (
    "retirement_date", "retirementDate", "retire_at", "retireAt",
    "shutdown_date", "shutdownDate", "expiration_date", "expirationDate",
    "expires_at", "expiresAt", "end_of_life", "endOfLife", "eol_date",
)
DEPRECATION_DATE_KEYS = (
    "deprecation_date", "deprecationDate", "deprecated_at", "deprecatedAt",
)
LIFECYCLE_KEYS = (
    "lifecycle", "lifecycleStatus", "lifecycle_status", "status", "state",
)
REPLACEMENT_KEYS = (
    "replacement", "replacement_model", "replaced_by", "replacedBy",
    "successor", "retirement_replacement",
)
RETIREMENT_STAGES = (
    "retired", "deprecated", "deprecating", "legacy", "shutdown", "eol",
    "decommissioned", "sunset",
)


def first_value(item, keys):
    for key in keys:
        value = item.get(key)
        if value not in (None, "", []):
            return value
    return None


def notice_fields(item):
    # Whatever the provider publishes about this model's lifecycle. Azure
    # Foundry names its inference shutdown deprecation.inference and keeps the
    # stage in lifecycleStatus; a compatible catalogue may add shutdown_date.
    # Nothing here is guessed from the model name.
    notice = {}
    retires = None
    deprecation = item.get("deprecation")
    if isinstance(deprecation, dict):
        retires = deprecation.get("inference")
    if not isinstance(retires, str) or not retires.strip():
        retires = first_value(item, RETIREMENT_DATE_KEYS)
    if isinstance(retires, str) and retires.strip():
        notice["retires_at"] = retires.strip()
    deprecated = first_value(item, DEPRECATION_DATE_KEYS)
    if isinstance(deprecated, str) and deprecated.strip():
        notice["deprecated_at"] = deprecated.strip()
    stage = first_value(item, LIFECYCLE_KEYS)
    if isinstance(stage, str) and stage.strip():
        notice["stage"] = stage.strip()
    replacement = first_value(item, REPLACEMENT_KEYS)
    if isinstance(replacement, str) and replacement.strip():
        notice["replacement"] = replacement.strip()
    return notice


def record_notice(record, model, item):
    # Keep a notice only when it says something is going away.
    notice = {key: value for key, value in notice_fields(item).items() if value}
    if not notice:
        return
    if not (
        notice.get("retires_at")
        or notice.get("deprecated_at")
        or str(notice.get("stage", "")).strip().lower() in RETIREMENT_STAGES
    ):
        return
    record.setdefault("notices", []).append({"model": model, **notice})

results = []
for name, raw_vals, info in rows:
    vals = {k: dec(v) for k, v in (raw_vals or {}).items()}
    info = info or {}
    provider = str(vals.get("custom_llm_provider") or info.get("custom_llm_provider") or "").strip()
    p_low = provider.lower()
    api_base = str(
        vals.get("api_base") or info.get("api_base") or info.get("base_url") or ""
    ).strip().rstrip("/")
    api_key = str(vals.get("api_key") or "").strip()
    headers = {"Accept": "application/json", "User-Agent": "auto-router-pool/1.0"}
    record = {"credential": name, "provider": provider, "api_base": api_base, "models": []}

    try:
        if p_low in ("google_ai_studio", "gemini"):
            base = api_base or "https://generativelanguage.googleapis.com/v1beta"
            record["api_base"] = base
            if api_key:
                headers["x-goog-api-key"] = api_key
            req = urllib.request.Request(base + "/models?pageSize=200", headers=headers)
            with opener.open(req, timeout=20) as resp:
                body = json.load(resp)
            models = []
            for item in body.get("models") or []:
                if not isinstance(item, dict):
                    continue
                mid = str(item.get("name") or "").removeprefix("models/").strip()
                if not mid:
                    continue
                methods = item.get("supportedGenerationMethods") or []
                if "generateContent" in methods:
                    mode = "chat"
                elif "embedContent" in methods:
                    mode = "embedding"
                else:
                    continue
                entry = {"id": mid, "mode": mode}
                record_notice(record, mid, item)
                if isinstance(item.get("inputTokenLimit"), int) and item["inputTokenLimit"] > 0:
                    entry["max_input_tokens"] = item["inputTokenLimit"]
                if isinstance(item.get("outputTokenLimit"), int) and item["outputTokenLimit"] > 0:
                    entry["max_output_tokens"] = item["outputTokenLimit"]
                models.append(entry)
            record["models"] = models
        elif p_low == "anthropic":
            base = api_base or "https://api.anthropic.com"
            record["api_base"] = base
            headers["anthropic-version"] = "2023-06-01"
            if api_key:
                headers["x-api-key"] = api_key
            req = urllib.request.Request(base + "/v1/models?limit=100", headers=headers)
            with opener.open(req, timeout=20) as resp:
                body = json.load(resp)
            models = []
            for item in body.get("data") or []:
                if not isinstance(item, dict) or not item.get("id"):
                    continue
                # A deprecated model stays callable for existing access, so it
                # is not a new deployment -- but its notice is still recorded.
                record_notice(record, str(item["id"]).strip(), item)
                if item.get("lifecycle") and item.get("lifecycle") != "active":
                    continue
                entry = {"id": str(item["id"]).strip(), "mode": "chat"}
                if isinstance(item.get("max_input_tokens"), int) and item["max_input_tokens"] > 0:
                    entry["max_input_tokens"] = item["max_input_tokens"]
                if isinstance(item.get("max_tokens"), int) and item["max_tokens"] > 0:
                    entry["max_output_tokens"] = item["max_tokens"]
                models.append(entry)
            record["models"] = models
        elif p_low == "bytez":
            base = bytez_models_base(api_base)
            record["api_base"] = base
            headers["Authorization"] = "Key " + api_key
            try:
                req = urllib.request.Request(base + "/list/models", headers=headers)
                with opener.open(req, timeout=20) as resp:
                    body = json.load(resp)
            except urllib.error.HTTPError as exc:
                # Bytez' list endpoint can route the slash-less path into its
                # model-run handler ("Expected parameter(s): modelId"). The
                # trailing-slash path answers the catalogue shape instead.
                if exc.code != 500:
                    raise
                req = urllib.request.Request(base + "/list/models/", headers=headers)
                with opener.open(req, timeout=20) as resp:
                    body = json.load(resp)
            models = []
            for item in body.get("output") or []:
                if not isinstance(item, dict):
                    continue
                mid = str(item.get("modelId") or "").strip()
                if not mid:
                    continue
                task = str(item.get("task") or "").strip().lower()
                if "embed" in task:
                    mode = "embedding"
                elif task == "chat" or "text-to-text" in task or "text-generation" in task:
                    mode = "chat"
                else:
                    mode = "other"
                entry = {"id": mid, "mode": mode}
                record_notice(record, mid, item)
                ctx = item.get("context_length") or item.get("max_context_length")
                if isinstance(ctx, int) and not isinstance(ctx, bool) and ctx > 0:
                    entry["max_input_tokens"] = ctx
                models.append(entry)
            record["models"] = models
            if not models:
                # Bytez answers an empty catalogue while its list endpoint is
                # degraded. Reporting zero models as success would hide that
                # behind an idempotent no-op sync.
                record["error"] = "empty_catalog"
        else:
            # Any credential that exposes a model list is discoverable, not only
            # the providers named in a hard-coded allowlist. A provider default
            # is used when the credential stores no api_base; unknown providers
            # without either still fail closed.
            base = api_base or default_base(provider)
            if p_low == "nvidia_nim" and not base:
                base = "https://integrate.api.nvidia.com/v1"
            elif p_low == "openrouter" and not base:
                base = "https://openrouter.ai/api/v1"
            elif p_low == "openai" and not base:
                base = "https://api.openai.com/v1"
            if not base:
                record["error"] = "missing_api_base"
                results.append(record)
                continue
            record["api_base"] = base
            if api_key:
                headers["Authorization"] = "Bearer " + api_key
            if p_low == "lm_studio":
                root = base[:-3] if base.endswith("/v1") else base
                urls = [root + "/api/v0/models", base + "/models"]
            elif base.endswith("/v1"):
                urls = [base + "/models"]
            else:
                urls = [base + "/v1/models", base + "/models"]
            data = None
            last_err = None
            for url in urls:
                try:
                    req = urllib.request.Request(url, headers=headers)
                    with opener.open(req, timeout=20) as resp:
                        page = json.load(resp)
                    items = (page.get("data") or page.get("models")) if isinstance(page, dict) else None
                    if isinstance(items, list):
                        data = items
                        break
                except urllib.error.HTTPError as exc:
                    detail = describe_http_error(exc)
                    last_err = f"http_{exc.code}: {provider}" + (f": {detail}" if detail else "")
                    exc.close()
                except Exception as exc:
                    last_err = type(exc).__name__
            if data is None:
                record["error"] = last_err or "discovery_failed"
            else:
                models = []
                for item in data:
                    if not isinstance(item, dict):
                        continue
                    mid = str(item.get("id") or item.get("name") or "").strip()
                    if not mid:
                        continue
                    raw_type = str(item.get("type") or "").strip().lower()
                    capabilities = item.get("capabilities") if isinstance(item.get("capabilities"), list) else []
                    caps = " ".join(str(cap) for cap in capabilities).lower()
                    if raw_type in ("search", "search_api", "search-api") or (
                        "search" in caps and "chat" not in caps
                    ):
                        mode = "search"
                    elif raw_type in ("embeddings", "embedding") or (not raw_type and "embed" in mid.lower()):
                        mode = "embedding"
                    else:
                        mode = "chat"
                    entry = {"id": mid, "mode": mode}
                    record_notice(record, mid, item)
                    ctx = item.get("max_context_length") or item.get("context_length")
                    if isinstance(ctx, int) and not isinstance(ctx, bool) and ctx > 0:
                        entry["max_input_tokens"] = ctx
                    if isinstance(item.get("pricing"), dict):
                        entry["pricing"] = item["pricing"]
                    if isinstance(item.get("capabilities"), list):
                        entry["capabilities"] = item["capabilities"]
                    models.append(entry)
                record["models"] = models
    except urllib.error.HTTPError as exc:
        detail = describe_http_error(exc)
        record["error"] = f"http_{exc.code}: {provider}" + (f": {detail}" if detail else "")
        exc.close()
    except Exception as exc:
        record["error"] = type(exc).__name__
    results.append(record)

print(json.dumps(results))
"""


def unused_credential_names(
    credentials: list[dict],
    rows: list[dict],
    skip: set[str] | frozenset[str] = frozenset(),
) -> list[str]:
    """Return credentials the generic syncer may address.

    Targets are derived from the registry instead of a hand-written list: a
    credential is skipped only when its own rows already carry another syncer's
    ownership marker (``*_sync``), so a credential added later is picked up on
    the next run without editing code. A manual deployment no longer
    disqualifies a credential: the planner leaves that route untouched and only
    adds the models nobody has registered yet.
    """
    dedicated: set[str] = set()
    for row in rows:
        params = row.get("litellm_params") or {}
        info = row.get("model_info") or {}
        cname = params.get("litellm_credential_name")
        if not isinstance(cname, str) or not cname:
            continue
        if any(
            str(key).endswith("_sync")
            and isinstance(value, str)
            and value
            and value != CREDENTIAL_OWNER
            for key, value in info.items()
        ):
            dedicated.add(cname)

    eligible: list[str] = []
    dedicated.add(CLIPROXY_CREDENTIAL)
    for cred in credentials:
        if not isinstance(cred, dict):
            continue
        name = str(cred.get("credential_name") or "").strip()
        if not name or name in skip or name in dedicated:
            continue
        vals = cred.get("credential_values") or {}
        info = cred.get("credential_info") or {}
        provider = str(
            vals.get("custom_llm_provider") or info.get("custom_llm_provider") or ""
        ).strip().lower()
        if provider in NON_CHAT_CREDENTIAL_PROVIDERS or provider in DEDICATED_SYNC_PROVIDERS:
            continue
        eligible.append(name)
    return sorted(set(eligible))


def discover_credentials(target_names: list[str]) -> list[dict]:
    """Discover catalogs for target credentials inside the LiteLLM container."""
    if not target_names:
        return []
    try:
        completed = subprocess.run(
            [
                "docker", "exec", "-i",
                "-e", f"TARGET_CREDENTIALS_JSON={json.dumps(target_names)}",
                litellm_container(), "python", "-",
            ],
            input=CREDENTIAL_DISCOVERY,
            text=True,
            capture_output=True,
            timeout=90,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("credential catalog discovery timed out") from error
    if completed.returncode != 0:
        detail = (completed.stderr or "").strip()[:160]
        raise RuntimeError(
            f"credential catalog discovery failed with status {completed.returncode}"
            + (f": {detail}" if detail else "")
        )
    payload = json.loads(completed.stdout)
    if not isinstance(payload, list):
        raise ValueError("credential catalog discovery response is malformed")
    return payload


def bytez_models_base(api_base: str = "") -> str:
    """Where Bytez lists its catalogue.

    Mirrored inside ``CREDENTIAL_DISCOVERY``, which runs in another container.

    A credential may store the OpenAI-compatible base (``.../models/v2/openai/v1``),
    but the model list lives at the API root. Appending ``/list/models`` to the
    stored base produced a 404 for every Bytez credential, so the transport path
    is stripped before the catalogue path is added.
    """
    base = (api_base or "").strip().rstrip("/")
    if not base:
        return "https://api.bytez.com/models/v2"
    for suffix in ("/openai/v1", "/openai", "/v1", "/list/models"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    if base.endswith("/models/v2"):
        return base
    return base + "/models/v2"


def credential_transport(provider: str, api_base: str = "") -> tuple[str, str, str | None]:
    """Return ``(model_prefix, custom_llm_provider, effective_api_base)``."""
    p_low = (provider or "").strip().lower()
    base = (api_base or "").strip().rstrip("/")
    host = (urllib.parse.urlparse(base).hostname or "").casefold()
    if p_low == "nvidia_nim" or host in CHAT_ONLY_HOSTS:
        return "hosted_vllm", "hosted_vllm", base or "https://integrate.api.nvidia.com/v1"
    if p_low in ("google_ai_studio", "gemini"):
        return "gemini", "gemini", base or None
    if p_low == "openrouter":
        return "openrouter", "openrouter", None
    if p_low == "anthropic":
        return "anthropic", "anthropic", base or ANTHROPIC_API
    if p_low == "bytez":
        # LiteLLM has a native Bytez provider: it knows the API base and sends
        # the required `Authorization: Key ...` header itself.
        return "bytez", "bytez", None
    if p_low == "lm_studio":
        return "lm_studio", "lm_studio", base or None
    if p_low == "ollama":
        return "ollama", "ollama", base or None
    if p_low in ("hosted_vllm", "vllm"):
        return "hosted_vllm", "hosted_vllm", base or None
    return "openai", "openai", base or None


def credential_model_eligible(
    upstream_id: str,
    mode: str,
    retired: set[str],
    all_ids: set[str],
    provider: str = "",
) -> bool:
    """Filter out retired, utility/guard/media-only, and redundant dated models."""
    low = upstream_id.strip().lower()
    if not low or low.endswith(":batch"):
        return False
    tail = low.rsplit("/", 1)[-1].split(":", 1)[0]
    if upstream_id in retired or tail in retired:
        return False
    if any(token in low for token in CREDENTIAL_SKIP_SUBSTRINGS):
        return False
    if provider.strip().lower() == "bytez" and any(
        low.startswith(prefix + "/")
        for prefix in ("openai", "anthropic", "google", "mistral", "cohere")
    ):
        # Closed-source Bytez routes need a separate provider key; the Bytez
        # credential alone cannot call them, so registering them would only
        # create a permanently failing group.
        return False
    if mode not in ("chat", "embedding", "search"):
        return False
    # Skip dated snapshots when the undated alias is advertised alongside them.
    match = DATED_SNAPSHOT_RE.search(low)
    if match:
        base_id = low[: match.start()]
        if base_id in {item.lower() for item in all_ids}:
            return False
    return True


def _finite_cost(value) -> float | None:
    """Parse a finite nonnegative cost, rejecting booleans and missing or malformed values."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or num < 0:
        return None
    return num


def _lookup_credential_price(
    upstream_id: str,
    public: str,
    prefix: str,
    provider: str,
    catalog_pricing: dict | None,
    prices: dict,
) -> tuple[str | None, dict[str, float], dict]:
    """Return ``(base_model, cost_fields, extra_limits)`` for a discovered model."""
    p_low = (provider or "").strip().lower()
    if p_low == "bytez":
        # Bytez prices compute by the second, which has no token-cost mapping.
        return None, {}, {}
    # A price is read from the card or the price map, never inferred from a
    # name suffix: a ``:free`` listing and its paid sibling are different
    # products, and a suffix is not a capability or a price.
    if p_low in LOCAL_ZERO_COST_PROVIDERS:
        return None, {"input_cost_per_token": 0.0, "output_cost_per_token": 0.0}, {}

    if isinstance(catalog_pricing, dict):
        costs_at_now = pricing.cost_fields(catalog_pricing)
        if (
            "input_cost_per_token" in costs_at_now
            and "output_cost_per_token" in costs_at_now
        ):
            return None, costs_at_now, {}

    tail = upstream_id.rsplit("/", 1)[-1].split(":", 1)[0]
    # A credential names its vendor (``MistralAI``), while the public price map
    # keys the transport (``mistral``). Without the alias every model on that
    # credential was registered unpriced, so the pool could never score it.
    aliases = {
        "mistralai": "mistral", "google_ai_studio": "gemini",
        "google": "gemini", "zhipu": "zai", "x-ai": "xai",
        "moonshotai": "moonshot",
    }
    price_provider = aliases.get(p_low, p_low)
    for candidate in (
        f"{prefix}/{upstream_id}",
        f"{price_provider}/{upstream_id}" if price_provider else "",
        upstream_id,
        public,
        tail,
    ):
        if not candidate:
            continue
        entry = prices.get(candidate)
        if not (
            isinstance(entry, dict) and price_provider
            and entry.get("litellm_provider") == price_provider
        ):
            continue
        costs: dict[str, float] = {}
        for field in ("input_cost_per_token", "output_cost_per_token"):
            val = _finite_cost(entry.get(field))
            if val is not None:
                costs[field] = val
        limits: dict[str, int] = {}
        for field in ("max_input_tokens", "max_output_tokens"):
            val = entry.get(field)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                limits[field] = val
        if costs:
            return candidate, costs, limits
    return None, {}, {}


INHERIT_INFO_FIELDS = (
    "aa_base_model", "base_model", "benchmark_base", "is_free",
    "reasoning_effort_levels", "default_reasoning_effort",
    "max_input_tokens", "max_output_tokens", "max_tokens",
    "supported_endpoints", "supports_vision", "supports_function_calling",
    "supports_reasoning", "thinking_always_on",
)
INHERIT_PARAM_FIELDS = ("temperature", "top_p", "extra_body", "max_tokens")


def sibling_attributes(existing: list[dict], credential: str, uid: str):
    """Attributes another credential already established for the same model.

    A vendor can expose one model through two accounts. The manual deployment
    carries the AA base, free-tier marker and effort ladder that make the model
    scoreable; a fresh auto registration from the second account would otherwise
    be a bare upstream route the router cannot evaluate.
    """
    wanted = uid.casefold()
    best = None
    for row in existing:
        params = row.get("litellm_params") or {}
        if params.get("litellm_credential_name") == credential:
            continue
        route = str(params.get("model") or "").casefold()
        tail = route.split("/", 1)[-1] if "/" in route else route
        if route != wanted and tail != wanted and not route.endswith("/" + wanted):
            continue
        info = row.get("model_info") or {}
        score = 1 if info.get("aa_base_model") else 0
        if best is None or score > best[0]:
            best = (score, info, params)
    if best is None:
        return {}, {}
    _, info, params = best
    return (
        {key: info[key] for key in INHERIT_INFO_FIELDS if info.get(key) is not None},
        {key: params[key] for key in INHERIT_PARAM_FIELDS if params.get(key) is not None},
    )


def plan_credential_models(
    credential: str,
    provider: str,
    api_base: str,
    models: list[dict],
    existing: list[dict],
    prices: dict | None = None,
    retired: set[str] | None = None,
    skip_ids: set[str] | None = None,
    banned: set[str] | None = None,
    max_per_credential: int = CREDENTIAL_PER_CAP,
    skipped: list[dict] | None = None,
) -> list[tuple[str, dict]]:
    """Plan LiteLLM deployments for eligible models discovered on a credential.

    A model that cannot be planned (ambiguous owned routes, a malformed
    sibling order, a static credential in the route) is appended to
    ``skipped`` with its reason and never stops the rest of the catalogue:
    discovery exists to register every addable model, so one bad route
    must not hide the others.
    """
    if not isinstance(existing, list):
        raise ValueError("invalid registry or registry exceeds its ceiling")
    skipped = skipped if skipped is not None else []
    # A model_group_alias repeats its target's deployment under the alias
    # name, so /model/info lists one deployment id under several names.
    # Those rows are one route, not duplicates: collapse them to the row
    # carrying the name discovery itself derived, or the owned-route check
    # below reads every aliased deployment as ambiguous and the whole
    # credential stops registering new models.
    def _alias_rank(row: dict) -> int:
        info = row.get("model_info") or {}
        uid = info.get("credential_auto_sync_model_id")
        name = row.get("model_name")
        if isinstance(uid, str) and uid:
            stem = uid.split(":", 1)[0]
            derived = {
                catalog.strip_routing_suffix(stem.rsplit("/", 1)[-1]),
                catalog.strip_routing_suffix(stem.replace("/", "-")),
                stem.replace("/", "__"),
            }
            if name in derived:
                return 2
        return 1 if info.get("credential_auto_sync") == CREDENTIAL_OWNER else 0

    collapsed: list[dict] = []
    slot_of: dict[str, int] = {}
    for row in existing:
        if not isinstance(row, dict) or not row.get("model_name"):
            continue
        dep_id = (row.get("model_info") or {}).get("id")
        if not isinstance(dep_id, str) or not dep_id:
            collapsed.append(row)
            continue
        slot = slot_of.get(dep_id)
        if slot is None:
            slot_of[dep_id] = len(collapsed)
            collapsed.append(row)
        elif _alias_rank(row) > _alias_rank(collapsed[slot]):
            collapsed[slot] = row
    existing = collapsed
    prices = prices or {}
    retired = retired or set()
    skip_ids = skip_ids or set()
    banned = banned or set()
    prefix, custom_provider, effective_base = credential_transport(provider, api_base)

    all_ids = {
        identifier.strip()
        for model in models if isinstance(model, dict)
        for identifier in (model.get("id"),)
        if isinstance(identifier, str) and identifier.strip()
    }

    # Routes an operator wrote by hand already serve those upstream models on
    # this credential. Registering a second one would leave two ways to spend
    # the same key on the same model, so the id is left alone even when its
    # public name differs from the derived one.
    manual_ids: set[str] = set()
    for row in existing:
        params = row.get("litellm_params") or {}
        info = row.get("model_info") or {}
        if params.get("litellm_credential_name") != credential:
            continue
        if info.get("credential_auto_sync") == CREDENTIAL_OWNER:
            continue
        route = str(params.get("model") or "").strip()
        if route:
            manual_ids.add(route.split("/", 1)[1] if "/" in route else route)

    candidates: list[dict] = []
    seen_ids: set[str] = set()
    tail_stems: dict[str, set[str]] = {}
    for model in models:
        if not isinstance(model, dict):
            continue
        uid = str(model.get("id") or "").strip()
        if not uid or uid in seen_ids or uid in skip_ids:
            continue
        mode = str(model.get("mode") or "chat").lower()
        if not credential_model_eligible(uid, mode, retired, all_ids, provider=provider):
            continue
        tail = catalog.strip_routing_suffix(uid.rsplit("/", 1)[-1].split(":", 1)[0])
        if (uid in manual_ids or operator_bans.upstream_banned(banned, uid)
                or tail in banned):
            continue
        seen_ids.add(uid)
        tail_stems.setdefault(tail, set()).add(uid.split(":", 1)[0])
        candidates.append({**model, "id": uid, "mode": mode})

    # Prefer chat models ahead of embeddings, sorted deterministically.
    candidates.sort(key=lambda item: (0 if item["mode"] == "chat" else 1, item["id"]))
    # Different vendors sharing a tail need a vendor-prefixed group; a paid
    # route and its own ``:free``/tagged variants are one tail, one group.
    colliding_tails = {t for t, stems in tail_stems.items() if len(stems) > 1}

    # Never re-introduce an upstream model on the same host when every existing
    # deployment for that exact (host, upstream_id) is already blocked (for
    # example, a provider-side broken streaming model manually blocked on a
    # sibling key on integrate.api.nvidia.com).
    eff_host = (urllib.parse.urlparse(effective_base or "").hostname or "").casefold()
    host_blocked: set[tuple[str, str]] = set()
    host_live: set[tuple[str, str]] = set()
    for row in existing:
        rp = row.get("litellm_params") or {}
        ri = row.get("model_info") or {}
        if rp.get("litellm_credential_name") == credential:
            continue
        rhost = (urllib.parse.urlparse(str(rp.get("api_base") or "")).hostname or "").casefold()
        rmodel = str(rp.get("model") or "").strip()
        ruid = rmodel.split("/", 1)[-1] if "/" in rmodel else rmodel
        if not rhost or not ruid:
            continue
        key = (rhost, ruid.casefold())
        if ri.get("blocked"):
            host_blocked.add(key)
        else:
            host_live.add(key)
    blocked_only_on_host = host_blocked - host_live

    by_name: dict[str, list[dict]] = {}
    owned_by_id: dict[str, list[dict]] = {}
    owned_names: set[str] = set()
    owned_stems: dict[str, set[str]] = {}
    for row in existing:
        name = row.get("model_name")
        if not isinstance(name, str) or not name:
            continue
        by_name.setdefault(name, []).append(row)
        params = row.get("litellm_params") or {}
        info = row.get("model_info") or {}
        if params.get("litellm_credential_name") != credential:
            continue
        if info.get("credential_auto_sync") == CREDENTIAL_OWNER:
            owned_names.add(name)
            uid = info.get("credential_auto_sync_model_id")
            if isinstance(uid, str):
                owned_by_id.setdefault(uid, []).append(row)
                owned_stems.setdefault(name, set()).add(uid.split(":", 1)[0])

    # A group the operator registered by hand (a row with no credential
    # auto-sync ownership) is the operator's target list. When this credential
    # already serves such a group, discovery must not invent a second public
    # name on the same credential: the upstream catalogue naming the model
    # differently (k-exaone) from the operator's registration
    # (k-exaone_v2.5) created shadow deployments that split routing and were
    # then paused and unpaused independently of the operator's group.
    # Sibling expansion of an operator group and updates of owned rows stay
    # allowed; a credential serving no operator group keeps full discovery.
    operator_groups = {
        row["model_name"]
        for row in existing
        if (row.get("model_info") or {}).get("credential_auto_sync")
        != CREDENTIAL_OWNER
    }
    # This credential serves an operator group through its own hand row,
    # or through an auto-synced sibling expansion of that exact group.
    # A sibling row stores the full upstream id, which may be slashed
    # (org/k-exaone_v2.5:free) while its public name is the derived
    # tail/stem/qualified form discovery writes, so match the group name
    # against those derived public names, not the raw owned id alone.
    def derived_public_names(uid) -> set[str]:
        if not isinstance(uid, str) or not uid:
            return set()
        stem_id = uid.split(":", 1)[0]
        return {
            catalog.strip_routing_suffix(stem_id.rsplit("/", 1)[-1]),
            catalog.strip_routing_suffix(stem_id.replace("/", "-")),
            stem_id.replace("/", "__"),
        }

    credential_operator_groups = {
        row["model_name"]
        for row in existing
        if (row.get("litellm_params") or {}).get("litellm_credential_name")
        == credential
        and row.get("model_name") in operator_groups
        and (
            (row.get("model_info") or {}).get("credential_auto_sync")
            != CREDENTIAL_OWNER
            or row.get("model_name") in derived_public_names(
                (row.get("model_info") or {}).get(
                    "credential_auto_sync_model_id"))
        )
    }

    def renamed_operator_family(public: str) -> bool:
        """Catalogue name is a stem variant of an operator group here.

        k-exaone against the operator's k-exaone_v2.5 on the same credential
        is the same upstream model under a second name, not a new model.
        Only a version suffix (``_v2.5``, ``-v2``, ``_2.5``) is a rename:
        a word suffix names a different model, so a hand-registered qwen
        must not block discovery of qwen-max, and a hyphenated dotted
        generation (``llama-3.1`` against ``llama``) is a numbered
        successor, not a rename, so the bare dotted form counts only
        after an underscore separator.
        """
        for group in credential_operator_groups:
            for shorter, longer in ((public, group), (group, public)):
                if not longer.startswith(shorter):
                    continue
                suffix = longer[len(shorter):]
                if suffix[:1] in ("_", "-", ".") and (
                    suffix[1:2] == "v" or suffix[:1] == "_"
                ) and re.fullmatch(
                    r"v\d+(?:\.\d+)*|\d+\.\d+(?:\.\d+)*", suffix[1:],
                ):
                    return True
        return False

    planned: list[tuple[str, dict]] = []
    planned_orders: dict[str, int] = {}
    allocated: dict[str, str] = {}
    creates = 0
    # A banned public name is only known after disambiguation, so the cap is
    # counted here and a banned model hands its slot to the next candidate.
    slots = max_per_credential
    for model in candidates:
        if slots <= 0:
            break
        slots -= 1
        uid = model["id"]
        mode = model["mode"]
        tail = catalog.strip_routing_suffix(uid.rsplit("/", 1)[-1].split(":", 1)[0])
        stem = catalog.strip_routing_suffix(uid.split(":", 1)[0].replace("/", "-"))
        public = stem if tail in colliding_tails else tail

        owned = owned_by_id.get(uid, [])
        if len(owned) > 1:
            # Distinct deployments, not alias rows (those collapsed above).
            # Exact duplicates -- same public name, route, base, credential
            # and order, every row auto-owned -- are one route written
            # twice and converge by deleting the extras. Anything else is
            # unproven identity: keep every row, skip only this model, and
            # let the rest of the catalogue register.
            routes = {
                (
                    row.get("model_name"),
                    (row.get("litellm_params") or {}).get("model"),
                    (row.get("litellm_params") or {}).get("api_base"),
                    (row.get("litellm_params") or {}).get("order"),
                )
                for row in owned
            }
            if len(routes) == 1:
                keeper = min(
                    owned,
                    key=lambda row: bool(
                        (row.get("model_info") or {}).get("blocked")
                    ),
                )
                for extra_row in owned:
                    if extra_row is not keeper:
                        planned.append(("delete", {
                            "model_name": extra_row["model_name"],
                            "litellm_params": dict(
                                extra_row.get("litellm_params") or {}
                            ),
                            "model_info": dict(
                                extra_row.get("model_info") or {}
                            ),
                        }))
                owned = [keeper]
            else:
                skipped.append({
                    "id": uid,
                    "reason": "ambiguous_auto_synced_route",
                    "deployments": [
                        (row.get("model_info") or {}).get("id")
                        for row in owned
                    ],
                })
                slots += 1
                continue
        previous = owned[0] if owned else None
        if previous:
            if previous["model_name"] in banned:
                slots += 1
                continue
            public = catalog.strip_routing_suffix(previous["model_name"])
        else:
            if any(
                (row.get("litellm_params") or {}).get("litellm_credential_name") == credential
                and (row.get("model_info") or {}).get("credential_auto_sync") != CREDENTIAL_OWNER
                for row in by_name.get(public, [])
            ):
                continue
            if eff_host and (eff_host, uid.casefold()) in blocked_only_on_host:
                continue
            stem_id = uid.split(":", 1)[0]
            collision = (
                public in allocated and allocated[public] != stem_id
            ) or (
                public in owned_names and public not in allocated
                and stem_id not in owned_stems.get(public, set())
            )
            if collision:
                # A numeric suffix makes one model look like two. Keep the
                # canonical upstream path qualified with double underscores
                # instead; it is unique and never invents a counter.
                qualified = uid.split(":", 1)[0].replace("/", "__")
                if not qualified or (qualified in by_name and qualified not in owned_names):
                    continue
                public = qualified
        # The ban applies to the final public name, after any disambiguation.
        if public in banned:
            slots += 1
            continue
        if (
            not previous
            and public not in operator_groups
            and renamed_operator_family(public)
        ):
            # Unregistered public name on a credential that already serves an
            # operator-registered group: never create it.
            slots += 1
            continue
        if not previous:
            allocated[public] = stem_id
        same = by_name.get(public, [])

        orders = []
        for row in same:
            if row is previous:
                continue
            raw_order = row.get("litellm_params", {}).get("order")
            order = 1 if raw_order is None else raw_order
            if isinstance(order, bool) or not isinstance(order, int):
                orders = None
                break
            orders.append(order)
        if orders is None:
            skipped.append({"id": uid, "reason": "invalid_routing_order"})
            slots += 1
            continue
        prev_order = previous["litellm_params"].get("order") if previous else None
        order = prev_order if isinstance(prev_order, int) and not isinstance(prev_order, bool) else (
            max(orders + [planned_orders.get(public, 0)]) + 1
        )
        planned_orders[public] = max(planned_orders.get(public, 0), order)

        base_model, costs, price_limits = _lookup_credential_price(
            uid, public, prefix, provider, model.get("pricing"), prices,
        )
        inherited_info, inherited_params = sibling_attributes(existing, credential, uid)
        info = dict(previous["model_info"]) if previous else {}
        for key, value in inherited_info.items():
            info.setdefault(key, value)
        info.update({
            "mode": mode,
            "credential_auto_sync": CREDENTIAL_OWNER,
            "credential_auto_sync_source": credential,
            "credential_auto_sync_model_id": uid,
        })
        schedule = pricing.override_metadata(model.get("pricing"))
        if schedule is not None:
            info["pricing_overrides"] = schedule
        if mode == "search":
            info["supported_endpoints"] = [catalog.SEARCH_ENDPOINT]
        if base_model and not info.get("base_model"):
            info["base_model"] = base_model
        for field in ("max_input_tokens", "max_output_tokens"):
            val = model.get(field) or price_limits.get(field)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                info[field] = val
        # An upstream catalogue can declare the whole context as the output
        # window; registering that claim makes every request carrying it
        # fail upstream, so the feasible cap is what gets written.
        feasible = feasible_output_cap(
            info.get("max_input_tokens"), info.get("max_output_tokens")
        )
        if feasible is not None:
            info["max_output_tokens"] = feasible
            if type(info.get("max_tokens")) is int and info["max_tokens"] > feasible:
                info["max_tokens"] = feasible
        caps = model.get("capabilities") or []
        if isinstance(caps, list) and "tool_use" in caps:
            info["supports_function_calling"] = True

        if info.get("is_free") is True and not costs:
            # Declared free is a price, not the absence of one. Writing the
            # explicit zero keeps the deployment out of the price-less rung
            # ban and out of the paid billing bucket that a missing price
            # otherwise implies.
            costs = {
                "input_cost_per_token": 0.0,
                "output_cost_per_token": 0.0,
            }
            info.setdefault("input_cost_per_token", 0.0)
            info.setdefault("output_cost_per_token", 0.0)
        params_raw = {
            "model": f"{prefix}/{uid}",
            "custom_llm_provider": custom_provider,
            "litellm_credential_name": credential,
            "order": order,
            **inherited_params,
            **costs,
        }
        if effective_base and custom_provider not in ("openrouter", "gemini"):
            params_raw["api_base"] = effective_base
        params = catalog.reasoning_effort_allowed(catalog.prompt_cache_drop(params_raw), info)
        if any(params.get(field) for field in ("api_key", "headers", "extra_headers")):
            skipped.append({"id": uid, "reason": "static_credential_route"})
            slots += 1
            continue

        body = {"model_name": public, "litellm_params": params, "model_info": info}
        if previous:
            same_fields = all(
                previous[section].get(key) == value
                for section in ("litellm_params", "model_info")
                for key, value in body[section].items()
            )
            action = "unchanged" if same_fields else "update"
        else:
            action = "create"
            creates += 1
        planned.append((action, body))

    # The ceiling bounds this credential's own auto-synced family. Comparing it
    # with the whole registry disabled discovery once the pool grew past the
    # limit: every new credential reported the ceiling error and added nothing.
    owned_total = sum(
        1 for row in existing
        if (row.get("litellm_params") or {}).get("litellm_credential_name") == credential
        and (row.get("model_info") or {}).get("credential_auto_sync") == CREDENTIAL_OWNER
    )
    if owned_total + creates > CREDENTIAL_MAX:
        raise ValueError("registry ceiling would be exceeded")
    return planned


def _probe_new_deployment(client, model_id: str, probe_fn=None) -> str:
    """Verify a newly registered deployment answers; retry once on replica lag."""
    fn = probe_fn or client_mod.deployment_health
    status = fn(client, model_id)
    if status == "unknown" and probe_fn is None:
        time.sleep(1.5)
        status = fn(client, model_id)
    return status


def credential_error_kind(error: str) -> str:
    """Classify a discovery error as retryable or permanent.

    A provider 5xx, a connection failure or a timeout may heal by the next
    run; a 4xx (other than 408/429) or a missing api_base is configuration
    or credential state that retrying unchanged cannot fix. Either way the
    error stays on that credential's record and never blocks the others.
    """
    text = str(error or "")
    if text.startswith("http_"):
        try:
            status = int(text[5:].split(":", 1)[0])
        except ValueError:
            return "retryable"
        if status in (408, 429) or status >= 500:
            return "retryable"
        return "permanent"
    if text in ("missing_api_base",):
        return "permanent"
    return "retryable"


def sync_unused_credentials(
    client,
    home: Path,
    rows: list[dict],
    prices: dict | None = None,
    apply: bool = False,
    probe=None,
    discover=None,
    now: float | None = None,
    banned: set[str] | None = None,
) -> dict:
    """Discover and register usable models for unused LiteLLM credentials."""
    prices = prices or {}
    banned = banned or set()
    now_ts = time.time() if now is None else float(now)
    creds_resp = client.get("/credentials")
    if creds_resp.get("error_status") is not None:
        raise RuntimeError(f"gateway refused /credentials: status {creds_resp['error_status']}")
    credentials = creds_resp.get("credentials") or []
    targets = unused_credential_names(credentials, rows)

    state_path = home / "unused-credentials-sync-state.json"
    try:
        raw_state = state_path.read_bytes() if state_path.exists() else b"{}"
        try:
            state = json.loads(raw_state.decode("utf-8"))
        except UnicodeDecodeError:
            # A legacy state file written under a non-UTF-8 locale: decode
            # with that locale (replacement only as a last resort) so
            # pending_cleanup obligations survive instead of being dropped
            # with the undecodable bytes.
            import locale
            encoding = locale.getpreferredencoding(False) or "utf-8"
            state = json.loads(raw_state.decode(encoding, errors="replace"))
    except ValueError:
        # Undecodable bytes (a legacy non-UTF-8 state file; UnicodeDecodeError
        # is a ValueError) and malformed JSON are corrupt content. Starting
        # from empty state would silently drop pending_cleanup obligations:
        # the gateway deployments they track would never be deleted. Salvage
        # that one record from the raw text when it is still parseable, keep
        # the corrupt bytes beside the state file for inspection, and fail
        # closed when a pending_cleanup record is present but unreadable.
        # An unreadable file (OSError) still propagates: that is not proof
        # the state is empty.
        raw = raw_state.decode("utf-8", errors="ignore")
        state = {}
        marker = raw.find('"pending_cleanup"')
        if marker >= 0:
            salvaged = None
            brace = raw.find("{", marker)
            if brace >= 0:
                depth = 0
                for index in range(brace, len(raw)):
                    if raw[index] == "{":
                        depth += 1
                    elif raw[index] == "}":
                        depth -= 1
                        if depth == 0:
                            try:
                                salvaged = json.loads(raw[brace:index + 1])
                            except ValueError:
                                salvaged = None
                            break
            if not isinstance(salvaged, dict):
                raise RuntimeError(
                    "unused-credentials sync state is corrupt and its "
                    "pending_cleanup record cannot be recovered; refusing "
                    "to drop cleanup obligations"
                )
            state = {"pending_cleanup": salvaged}
        try:
            (home / "unused-credentials-sync-state.json.corrupt").write_bytes(
                state_path.read_bytes()
            )
        except OSError:
            pass
    if not isinstance(state, dict):
        state = {}
    failed_models: dict[str, dict] = dict(state.get("failed_models") or {})
    failed_creds: dict[str, dict] = dict(state.get("failed_credentials") or {})

    pending_cleanup: dict[str, dict] = dict(state.get("pending_cleanup") or {})

    def save_sync_state():
        """Persist failure and pending-cleanup state after a credential reconciliation step."""
        atomic(state_path, {
            "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "failed_models": failed_models,
            "failed_credentials": failed_creds,
            "pending_cleanup": pending_cleanup,
        })

    # Prune expired cooldown entries.
    failed_models = {
        k: v for k, v in failed_models.items()
        if isinstance(v, dict) and now_ts - float(v.get("ts") or 0) < CREDENTIAL_RETRY_TTL_SECONDS
    }
    failed_creds = {
        k: v for k, v in failed_creds.items()
        if isinstance(v, dict) and now_ts - float(v.get("ts") or 0) < CREDENTIAL_RETRY_TTL_SECONDS
    }

    working_rows = list(rows)

    def finish_cleanup(deployment):
        """Delete one pending deployment and retain its cleanup record when deletion fails."""
        result = client.post("/model/delete", {"id": deployment})
        status = result.get("error_status")
        if status is not None:
            pending_cleanup[deployment]["error_status"] = status
            save_sync_state()
            return False
        working_rows[:] = [
            row for row in working_rows
            if (row.get("model_info") or {}).get("id") != deployment
        ]
        del pending_cleanup[deployment]
        save_sync_state()
        return True

    total_created = total_updated = total_reverted = total_deleted = 0
    if apply:
        for deployment in list(pending_cleanup):
            if finish_cleanup(deployment):
                total_reverted += 1

    # A cooldown describes a probe, not the model's right to exist: a credential
    # that failed a health check yesterday may still have a catalogue full of
    # models this gateway has never registered.
    discovered = (discover or discover_credentials)(targets) if targets else []
    # Every provider payload that carries a lifecycle field is a notice. It is
    # recorded now and acted on by its own date, not by this run.
    notices = {"recorded": 0}
    try:
        notices = retirements.absorb(home, discovered)
    except (OSError, ValueError) as error:
        notices = {"error": str(error)[:160]}
    retired = retired_names(home)

    all_preview: list[dict] = []
    per_credential: dict[str, dict] = {}

    for item in discovered:
        cred_name = str(item.get("credential") or "")
        provider = str(item.get("provider") or "")
        api_base = str(item.get("api_base") or "")
        if item.get("error"):
            per_credential[cred_name] = {
                "provider": provider,
                "error": item["error"],
                "error_kind": credential_error_kind(item["error"]),
            }
            continue
        models = item.get("models") or []
        cooldown_models = {
            k.split("::", 1)[1]
            for k in failed_models
            if k.startswith(cred_name + "::")
        }
        plan_skipped: list[dict] = []
        try:
            planned = plan_credential_models(
                cred_name, provider, api_base, models, working_rows,
                prices=prices, retired=retired, skip_ids=set(), banned=banned,
                skipped=plan_skipped,
            )
        except ValueError as exc:
            per_credential[cred_name] = {
                "provider": provider,
                "error": str(exc),
                "error_kind": credential_error_kind(str(exc)),
            }
            continue

        all_preview.extend(
            {"credential": cred_name, "action": action, **body}
            for action, body in planned
        )
        summary = {
            "provider": provider,
            "api_base": api_base,
            "catalog_models": len(models),
            "cooldown_models": len(cooldown_models),
            "planned": {
                action: sum(a == action for a, _ in planned)
                for action in ("create", "update", "unchanged", "delete")
            },
            "models": [body["model_name"] for _, body in planned],
            "skipped_models": plan_skipped,
        }

        if apply:
            created = updated = reverted = deleted = 0
            kept_models: list[str] = []
            reverted_models: list[dict] = []
            unhealthy_models: list[dict] = []
            create_failures: list[dict] = []
            update_failures: list[dict] = []
            delete_failures: list[dict] = []
            deleted_models: list[dict] = []
            for action, body in planned:
                uid = body["model_info"]["credential_auto_sync_model_id"]
                mode = body["model_info"].get("mode", "chat")
                if action == "create":
                    res = client.post("/model/new", body)
                    if res.get("error_status") is not None:
                        create_failures.append({
                            "model": body["model_name"], "id": uid,
                            "reason": f"create_{res['error_status']}",
                        })
                        continue
                    model_id = res.get("model_id") or (res.get("model_info") or {}).get("id")
                    working_rows.append({
                        "model_name": body["model_name"],
                        "litellm_params": dict(body["litellm_params"]),
                        "model_info": {**body["model_info"], "id": model_id},
                    })
                    if mode == "chat" and model_id:
                        # Probe for reporting and cooldown only. Registration is
                        # not conditional on the first token: a provider can be
                        # briefly unhealthy or rate-limited and still must be
                        # discoverable once it recovers.
                        key = f"{cred_name}::{uid}"
                        reason = (
                            (failed_models.get(key) or {}).get("reason")
                            or (failed_creds.get(cred_name) or {}).get("reason")
                        )
                        if not reason:
                            health = _probe_new_deployment(client, model_id, probe_fn=probe)
                            if health not in ("ok", "rate_limited"):
                                reason = health
                                cooldown = {"ts": now_ts, "reason": health}
                                if health == "budget_exceeded":
                                    failed_creds[cred_name] = cooldown
                                else:
                                    failed_models[key] = cooldown
                                save_sync_state()
                        if reason:
                            unhealthy_models.append({
                                "model": body["model_name"], "id": uid, "reason": reason,
                            })
                    created += 1
                    kept_models.append(body["model_name"])
                elif action == "update":
                    identifier = body["model_info"]["id"]
                    res = client.patch(
                        f"/model/{urllib.parse.quote(identifier, safe='')}/update", body
                    )
                    if res.get("error_status") is not None:
                        # One slow/failing deployment must not stop discovery
                        # for every remaining model and credential in this run.
                        update_failures.append({
                            "model": body["model_name"], "id": uid,
                            "reason": f"update_{res['error_status']}",
                        })
                        continue
                    updated += 1
                elif action == "delete":
                    # Exact owned duplicate planned by plan_credential_models:
                    # same name, route, base, credential and order as the
                    # keeper. A failed delete is reported, never raised.
                    identifier = body["model_info"].get("id")
                    res = client.post("/model/delete", {"id": identifier})
                    if res.get("error_status") is not None:
                        delete_failures.append({
                            "model": body["model_name"], "id": uid,
                            "deployment": identifier,
                            "reason": f"delete_{res['error_status']}",
                        })
                        continue
                    working_rows[:] = [
                        row for row in working_rows
                        if (row.get("model_info") or {}).get("id") != identifier
                    ]
                    deleted += 1
                    deleted_models.append({
                        "model": body["model_name"], "id": uid,
                        "deployment": identifier,
                    })
            summary.update({
                "created": created,
                "updated": updated,
                "reverted": reverted,
                "deleted": deleted,
                "kept_models": kept_models,
                "reverted_models": reverted_models,
                "unhealthy_models": unhealthy_models,
                "create_failures": create_failures,
                "update_failures": update_failures,
                "delete_failures": delete_failures,
                "deleted_models": deleted_models,
            })
            total_created += created
            total_updated += updated
            total_reverted += reverted
            total_deleted += deleted

        per_credential[cred_name] = summary

    report = {
        "checked_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "eligible_credentials": targets,
        "cooldown_credentials": sorted(c for c in targets if c in failed_creds),
        "credentials": per_credential,
        "retirement_notices": notices,
        "no_models_removed": True,
    }
    if apply:
        report["created"] = total_created
        report["updated"] = total_updated
        report["reverted"] = total_reverted
        report["deleted"] = total_deleted
        save_sync_state()
    report["pending_cleanup"] = pending_cleanup
    atomic(home / "unused-credentials-sync-preview.json", all_preview)
    atomic(home / "unused-credentials-sync-report.json", report)
    return report


OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
STEALTH_ID_FIELD = "openrouter_stealth_id"
STEALTH_EXPIRY_FIELD = "openrouter_expiration_date"
# The one specialist odds-on to appear in the stealth/alpha line: a constrained
# tool-call decoder whose product contract is the call, not prose.
SCALEDOWN_TOOLCALL = "scaledown/toolcall"


def _is_stealth_model(model: dict) -> bool:
    """Recognize catalogue listings explicitly labelled stealth in their ID or display name."""
    mid = str(model.get("id") or "")
    name = str(model.get("name") or "").lower()
    low = mid.lower()
    return low.startswith("stealth/") or "/stealth/" in low or "stealth" in name


def _openrouter_credential(rows: list[dict]) -> str | None:
    """Reuse an existing OpenRouter LiteLLM credential instead of a manual key.

    Stealth rows are ordinary OpenRouter routes, so the credential an operator
    already stored for OpenRouter is the one they must carry: re-deriving it
    from the registry (rather than hard-coding a name) keeps a renamed or
    replaced credential working and never invents one that does not exist.
    """
    for row in rows or ():
        params = row.get("litellm_params") or {}
        if str(params.get("custom_llm_provider") or "").strip().lower() != "openrouter":
            continue
        name = params.get("litellm_credential_name")
        if isinstance(name, str) and name.strip():
            return name.strip()
    return None


def plan_openrouter_stealth(payload, rows: list[dict],
                            today: str | None = None, banned=None) -> list[tuple[str, dict | None]]:
    """Plan add/update/remove for OpenRouter's anonymous model listings.

    Stealth models are ordinary OpenRouter chat routes under the ``stealth/``
    namespace. They are listed for a short window and then withdrawn, so the
    registry has to follow the card both ways. Ownership is explicit: only rows
    this pass created carry ``openrouter_stealth_id``, so a name collision with
    an operator's route can never be deleted by a catalogue refresh.

    The model card is the detail source (description, context, price, vision,
    tools, expiry). A fill-only field (``supports_function_calling``) is set
    only when blank; every other owned field is refreshed when it differs.
    """
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list) or not data:
        # An empty or unreadable catalogue is an outage, not a withdrawal.
        raise ValueError("empty OpenRouter catalogue")
    if any(
        not isinstance(item, dict) or not str(item.get("id") or "").strip()
        for item in data
    ):
        # A malformed row would silently vanish from ``stealth`` and turn the
        # entire owned set into removal candidates. Reject the whole catalogue.
        raise ValueError("malformed OpenRouter catalogue")
    today = today or datetime.date.today().isoformat()
    credential = _openrouter_credential(rows)
    stealth = {
        str(model.get("id")).strip(): model for model in data
        if isinstance(model, dict) and str(model.get("id") or "").strip()
        and _is_stealth_model(model)
    }
    owned: dict[str, dict] = {}
    for row in rows:
        info = row.get("model_info") or {}
        mid = info.get(STEALTH_ID_FIELD)
        if isinstance(mid, str) and mid:
            owned[mid] = row
    actions: list[tuple[str, dict | None]] = []
    taken = {str(row.get("model_name")) for row in rows}
    for mid, model in sorted(stealth.items()):
        previous = owned.get(mid)
        if _model_banned(banned, mid, previous.get("model_name") if previous else None):
            continue
        info, costs = _stealth_card(model)
        expiry = info.get(STEALTH_EXPIRY_FIELD)
        # ``expiration_date`` is the date *after which* the listing may be
        # removed, so it is still callable on that date.
        expired = isinstance(expiry, str) and expiry and expiry < today
        if expired:
            if previous is not None:
                actions.append(("remove", previous))
            continue
        if previous is None:
            tail = str(mid).rsplit("/", 1)[-1]
            public = catalog.strip_routing_suffix(tail)
            # A ban on the plain tail holds even when an existing group has
            # taken that spelling and the model would get a qualified name.
            if _model_banned(banned, mid, public):
                continue
            if public in taken:
                # The existing group owns its public spelling. A new stealth
                # deployment uses the full upstream id, not a counter or a
                # provider suffix that would make the same model appear scored.
                # One ambiguous model is refused, not the whole catalogue: the
                # other models' plans and the withdrawals still apply.
                try:
                    public = _identity_name(mid, taken, "stealth")
                except ValueError as error:
                    actions.append(("error", {"model_name": tail,
                                              "detail": str(error)}))
                    continue
            if _model_banned(banned, mid, public):
                continue
            taken.add(public)
            create_params = {
                "model": f"openrouter/{mid}",
                "custom_llm_provider": "openrouter",
                **costs,
            }
            if credential:
                create_params["litellm_credential_name"] = credential
            create_params = catalog.reasoning_effort_allowed(create_params, info)
            actions.append(("create", {
                "model_name": public,
                "litellm_params": create_params,
                "model_info": info,
            }))
            continue
        merged = dict(previous.get("model_info") or {})
        params = dict(previous.get("litellm_params") or {})
        changed = False
        # Heal rows created before credential reuse: carry the operator's
        # stored OpenRouter credential instead of a hand-entered key.
        if credential and not params.get("litellm_credential_name"):
            params["litellm_credential_name"] = credential
            changed = True
        for key, value in info.items():
            if key == "supports_function_calling" and merged.get(key) is not None:
                continue
            if merged.get(key) != value:
                merged[key] = value
                changed = True
        for key, value in costs.items():
            if params.get(key) != value:
                params[key] = value
                changed = True
        allowed = catalog.reasoning_effort_allowed(params, merged)
        if allowed is not params:
            params = allowed
            changed = True
        actions.append(("update" if changed else "unchanged",
                        {"model_name": str(previous.get("model_name") or ""),
                         "litellm_params": params, "model_info": merged}
                        if changed else None))
    for mid, row in sorted(owned.items()):
        if mid not in stealth:
            actions.append(("remove", row))
    return actions


def _stealth_card(model: dict) -> tuple[dict, dict]:
    """The owned model-info fields and token costs from one OpenRouter card."""
    mid = str(model.get("id") or "").strip()
    info: dict = {"mode": "chat", STEALTH_ID_FIELD: mid}
    description = model.get("description")
    if isinstance(description, str) and description.strip():
        info["description"] = description.strip()[:2000]
    context = model.get("context_length")
    if isinstance(context, int) and not isinstance(context, bool) and context > 0:
        info["max_input_tokens"] = context
    top = model.get("top_provider") or {}
    completion = top.get("max_completion_tokens") if isinstance(top, dict) else None
    if isinstance(completion, int) and not isinstance(completion, bool) and completion > 0:
        info["max_output_tokens"] = completion
    architecture = model.get("architecture") or {}
    inputs = architecture.get("input_modalities") if isinstance(architecture, dict) else None
    if isinstance(inputs, list):
        info["supports_vision"] = any(str(item).lower() == "image" for item in inputs)
    parameters = model.get("supported_parameters") or []
    if isinstance(parameters, list) and "tools" in {
        str(item).lower() for item in parameters
    }:
        info["supports_function_calling"] = True
    if mid.lower() == SCALEDOWN_TOOLCALL:
        info["supports_function_calling"] = True
        info["tool_specialist"] = "toolcall"
        info["tool_specialist_doc"] = (
            "https://docs.scaledown.ai/api-reference/toolcall-overview"
        )
    expiry = model.get("expiration_date")
    if isinstance(expiry, str) and expiry.strip():
        info[STEALTH_EXPIRY_FIELD] = expiry.strip()[:40]
    card_pricing = model.get("pricing") or {}
    costs: dict[str, float] = {}
    if isinstance(card_pricing, dict):
        costs_at_now = pricing.cost_fields(card_pricing)
        if (
            "input_cost_per_token" in costs_at_now
            and "output_cost_per_token" in costs_at_now
        ):
            costs = costs_at_now
        schedule = pricing.override_metadata(card_pricing)
        if schedule is not None:
            info["pricing_overrides"] = schedule
    return info, costs


def sync_openrouter_stealth(client, home: Path, rows: list[dict],
                            apply: bool = False, fetch=None,
                            now: str | None = None, banned=None) -> dict:
    """Follow OpenRouter's stealth listings: add, refresh the card, remove."""
    payload = (fetch or request)(OPENROUTER_MODELS_URL)
    actions = plan_openrouter_stealth(payload, rows, today=now, banned=banned)
    counts = {name: sum(1 for action, _ in actions if action == name)
              for name in ("create", "update", "unchanged", "remove")}
    report = {
        "checked_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "source": OPENROUTER_MODELS_URL,
        "planned": counts,
        "created": 0, "updated": 0, "removed": 0,
        "errors": [],
    }
    # A plan-stage identity collision refuses one model before anything is
    # written, so the caller must see the refusal and its cause whether or not
    # this run applies; the apply loop below adds only failures that happened
    # while writing.
    for action, body in actions:
        if action == "error":
            # One model whose public identity cannot be built must not abort
            # the rest of the plan: the refusal is recorded and the other
            # creates, updates and withdrawals still run.
            report["errors"].append({
                "action": "create", "model": (body or {}).get("model_name"),
                "error": str((body or {}).get("detail") or "identity_collision"),
            })
    if not apply:
        report["preview"] = [
            {"action": action,
             "model": (body or {}).get("model_name"),
             "id": ((body or {}).get("model_info") or {}).get(STEALTH_ID_FIELD)
                   or ((body or {}).get("model_info") or {}).get("id")}
            for action, body in actions if action != "unchanged"
        ]
        atomic(home / "openrouter-stealth-report.json", report)
        return report
    for action, body in actions:
        if action == "unchanged" or action == "error":
            # Plan errors are already recorded above, before anything was
            # written.
            continue
        if body is None:
            raise ValueError("catalogue action has no deployment payload")
        if action == "create":
            response = client.post("/model/new", body)
            if response.get("error_status") is not None:
                report["errors"].append({
                    "action": "create", "model": body["model_name"],
                    "error": f"post_{response['error_status']}",
                })
                continue
            report["created"] += 1
        elif action == "update":
            identifier = (body.get("model_info") or {}).get("id")
            if not identifier:
                report["errors"].append({"action": "update", "error": "no_id"})
                continue
            response = client.patch(
                f"/model/{urllib.parse.quote(str(identifier), safe='')}/update",
                {"litellm_params": body["litellm_params"],
                 "model_info": body["model_info"]},
            )
            if response.get("error_status") is not None:
                report["errors"].append({
                    "action": "update", "model": body["model_name"],
                    "error": f"patch_{response['error_status']}",
                })
                continue
            report["updated"] += 1
        elif action == "remove":
            identifier = (body.get("model_info") or {}).get("id")
            if not identifier:
                report["errors"].append({"action": "remove", "error": "no_id"})
                continue
            response = client.post("/model/delete", {"id": identifier})
            if response.get("error_status") is not None:
                report["errors"].append({
                    "action": "remove", "model": body.get("model_name"),
                    "error": f"delete_{response['error_status']}",
                })
                continue
            report["removed"] += 1
    atomic(home / "openrouter-stealth-report.json", report)
    return report


def sync_all(client, home: Path, rows: list[dict], prices: dict | None = None,
             apply: bool = False, banned: set[str] | None = None) -> dict:
    """Run every provider catalogue, keeping one failure from hiding the rest."""
    prices = prices or {}
    banned = banned or set()

    def stealth_sync():
        # A preceding LM Studio sync can register a name that this planner would
        # otherwise assign again, so apply mode plans against the live registry.
        """Refresh registry rows before applying the ownership-aware stealth catalogue lifecycle."""
        current = rows
        if apply:
            response = client.get("/model/info")
            current = response.get("data")
            if response.get("error_status") is not None or not isinstance(current, list):
                raise RuntimeError("could not refresh registry before stealth sync")
        return sync_openrouter_stealth(client, home, current, apply, banned=banned)

    def sync_general():
        """Refresh registry rows before reconciling credentials not owned by dedicated syncs."""
        current_rows = rows
        if apply:
            # Earlier syncs can register deployments even if they then fail.
            response = client.get("/model/info")
            current_rows = response.get("data")
            if response.get("error_status") is not None or not isinstance(current_rows, list):
                raise RuntimeError("could not refresh registry before credential sync")
        return sync_unused_credentials(client, home, current_rows, prices, apply=apply, banned=banned)

    from .cliproxy_catalog import sync as sync_cliproxy_catalog

    output = {}
    for name, call in (
        ("cursor_cloud", lambda: sync_cursor_cloud(client, home)),
        ("cursor_chat", lambda: sync_cursor_chat(client, home, rows, apply, banned=banned)),
        ("anthropic", lambda: sync_anthropic(client, home, rows, prices, apply, banned=banned)),
        # The CLIProxyAPI catalogue reads the operator ban file itself and
        # fails closed when it cannot.
        ("cliproxy_catalog", lambda: sync_cliproxy_catalog(client, home, rows, apply=apply)),
        ("lmstudio", lambda: sync_lmstudio(client, home, rows, prices, apply, banned=banned)),
        ("openrouter_stealth", stealth_sync),
        ("unused_credentials", sync_general),
    ):
        try:
            output[name] = call()
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            output[name] = {"error": f"{type(error).__name__}: {str(error)[:160]}"}
    return output
