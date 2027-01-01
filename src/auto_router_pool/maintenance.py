"""Operational upkeep that used to be separate cron scripts.

Three jobs with different cadences but one owner: keep providers that reject
``prompt_cache_key`` from receiving it, keep pooled deployments' cooldown short
and clear a cooldown only when two real answers prove recovery, and produce a
bounded weekly health report. None of them changes routing.
"""
from __future__ import annotations

import concurrent.futures
import datetime
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import urllib.parse

import math

from . import catalog
from .extra_catalogs import atomic
from .limits import is_router
from .pool import CHAT_MODES, feasible_output_cap

REDIS_CONTAINER = os.environ.get("AGENT_GATEWAY_REDIS_CONTAINER", "agent-gateway-redis")
REDIS_CONF = Path(os.environ.get(
    "AGENT_GATEWAY_REDIS_CONF",
    Path.home() / ".local/share/agent-gateway-redis/redis/redis.conf",
))
COOLDOWN_CAP = 30
COOLDOWN_PROBES = (
    ("348 + 259를 계산하고 숫자만 출력하세요.", "607"),
    ("Output exactly the lowercase word: ready", "ready"),
)
HEALTH_MODES = {"chat", "responses"}
MAX_HEALTH_ROWS = 1024


def prompt_cache_drop_pass(client, rows: list[dict], apply: bool = False) -> list[dict]:
    """Patch deployments that would be sent a parameter their provider refuses."""
    changes = []
    for row in rows:
        params = row.get("litellm_params") or {}
        info = row.get("model_info") or {}
        dropped = catalog.prompt_cache_drop(params)
        allowed = catalog.reasoning_effort_allowed(dropped, info)
        fields: dict = {}
        if dropped is not params:
            fields["additional_drop_params"] = dropped["additional_drop_params"]
        if allowed is not dropped:
            fields["allowed_openai_params"] = allowed["allowed_openai_params"]
        if not fields:
            continue
        identifier = info.get("id")
        if not identifier:
            continue
        if apply:
            result = client.patch(
                f"/model/{urllib.parse.quote(identifier, safe='')}/update",
                {"litellm_params": fields},
            )
            if result.get("error_status") is not None:
                changes.append({
                    "model": row["model_name"], "deployment": identifier,
                    "action": "failed", "detail": f"error_{result['error_status']}",
                })
                continue
        changes.append({
            "model": row["model_name"], "deployment": identifier,
            "action": "updated" if apply else "would_update",
        })
    return changes


def routing_suffix_pass(client, rows: list[dict], apply: bool = False) -> list[dict]:
    """Normalize deployments whose public group name carries a provider suffix.

    Discovery already publishes the canonical name, so a group still called
    ``lfm-3-1.7b-openrouter`` or ``particle-1-openrouter`` is a leftover from
    before that rule (or an operator route). This pass strips provider routing
    suffixes (``catalog.ROUTING_SUFFIXES``) from the public ``model_name`` --
    the upstream ``litellm_params.model`` keeps its provider route untouched --
    and joins the canonical group for load balancing when the bare group
    already exists with a compatible ``mode`` (just as ``case_normalize_pass``
    and ``rename_numeric_suffix_groups`` do). Only a router collision or an
    incompatible operation mode is skipped and reported.
    """
    by_name: dict[str, list[dict]] = {}
    for row in rows:
        name = str(row.get("model_name") or "")
        if name:
            by_name.setdefault(name, []).append(row)

    def _row_mode(entry: dict) -> str:
        return str((entry.get("model_info") or {}).get("mode") or "chat").lower()

    changes = []
    for row in rows:
        name = str(row.get("model_name") or "")
        if not name or is_router(row):
            continue
        public = catalog.strip_routing_suffix(name)
        if public == name:
            continue
        identifier = (row.get("model_info") or {}).get("id")
        if not identifier:
            continue
        existing_rows = [other for other in by_name.get(public, []) if other is not row]
        if existing_rows and any(is_router(other) for other in existing_rows):
            changes.append({
                "model": name, "deployment": identifier,
                "action": "skipped_collision", "to": public,
                "reason": "router_collision",
            })
            continue
        mode = _row_mode(row)
        existing_modes = {_row_mode(other) for other in existing_rows}
        if existing_modes and mode not in existing_modes:
            changes.append({
                "model": name, "deployment": identifier,
                "action": "skipped_collision", "to": public,
                "reason": "mode_conflict",
            })
            continue
        merged = bool(existing_rows)
        if apply:
            result = client.patch(
                f"/model/{urllib.parse.quote(str(identifier), safe='')}/update",
                {"model_name": public},
            )
            if isinstance(result, dict) and result.get("error_status") is not None:
                changes.append({
                    "model": name, "deployment": identifier,
                    "action": "failed", "to": public, "merged": merged,
                    "detail": f"error_{result['error_status']}",
                })
                continue
            row["model_name"] = public
        by_name.setdefault(public, []).append(row)
        entry = {
            "model": name, "deployment": identifier,
            "action": "updated" if apply else "would_update",
            "from": name, "to": public,
        }
        if merged:
            entry["merged"] = True
        changes.append(entry)
    return changes



def case_normalize_pass(client, rows: list[dict], apply: bool = False,
                        aliases=()) -> list[dict]:
    """Rename mixed-case model groups to lowercase and report the rename.

    LiteLLM routes one group by its exact ``model_name``: two rows that differ
    only by case are two groups, so a request is not load-balanced across their
    deployments. This pass lowercases the public group name; a lowercase group
    that already exists is merged into on purpose. Router names and group
    aliases are configuration, not deployments, and are left alone.
    """
    skip = {str(alias) for alias in (aliases or ())}
    existing = {
        str(row.get("model_name") or ""): row.get("model_name")
        for row in rows if isinstance(row, dict) and row.get("model_name")
    }
    changes = []
    for row in rows:
        name = str(row.get("model_name") or "")
        if not name or name in skip or is_router(row) or name.lower() == name:
            continue
        identifier = (row.get("model_info") or {}).get("id")
        if not identifier:
            continue
        public = name.lower()
        merged = public in existing and existing[public] != name
        if apply:
            result = client.patch(
                f"/model/{urllib.parse.quote(str(identifier), safe='')}/update",
                {"model_name": public},
            )
            if isinstance(result, dict) and result.get("error_status") is not None:
                changes.append({
                    "model": name, "deployment": identifier,
                    "action": "failed", "to": public, "merged": merged,
                    "detail": f"error_{result['error_status']}",
                })
                continue
        existing[public] = public
        changes.append({
            "model": name, "deployment": identifier,
            "action": "updated" if apply else "would_update",
            "from": name, "to": public, "merged": merged,
        })
    return changes


def rename_numeric_suffix_groups(client, rows: list[dict], apply: bool = False) -> list[dict]:
    """Move auto-synced deployments out of counter-suffixed model groups.

    Earlier catalogue syncs appended ``-2``/``-3`` to a model group when a
    same-tail upstream or a second credential already occupied the plain name.
    A counter is not model identity: it splits one model across groups and
    breaks score/price lookup. An owned deployment is moved to the plain group
    when that group exists with a compatible mode; an incompatible operation is
    qualified by its operation name instead. Operator rows and genuine model
    names whose numeric tail is part of the upstream id are left unchanged.
    """
    owners = {
        "cliproxy_route_sync": "cliproxy-route-sync-v1",
        "credential_auto_sync": "credential-auto-sync-v1",
        "lmstudio_sync": "lmstudio-sync-v1",
    }
    by_name: dict[str, list[dict]] = {}
    for row in rows:
        name = row.get("model_name")
        if isinstance(name, str) and name:
            by_name.setdefault(name, []).append(row)

    def modes(name: str, skip: dict | None = None) -> set[str]:
        result = set()
        for row in by_name.get(name, []):
            if row is skip:
                continue
            info = row.get("model_info") or {}
            result.add(str(info.get("mode") or "chat").lower())
        return result

    changes: list[dict] = []
    for row in rows:
        info = row.get("model_info") or {}
        marker = next(
            (field for field, value in owners.items() if info.get(field) == value),
            None,
        )
        if marker is None:
            continue
        name = str(row.get("model_name") or "")
        match = re.match(r"^(.+)-([0-9]+)$", name)
        if not match:
            continue
        base = match.group(1)
        upstream = str(
            info.get("cliproxy_upstream_model")
            or info.get("credential_auto_sync_model_id")
            or info.get("lmstudio_model_id")
            or ""
        )
        upstream = upstream.split(":", 1)[0]
        identity = upstream.rsplit("/", 1)[-1]
        base_norm = _normalized_name(base)
        identity_keys = {_normalized_name(identity), _normalized_name(upstream)}
        # A counter suffix was appended to the plain name of *this* upstream
        # model. A genuine model id ending in digits (grok-4-6, a date, an
        # image generation number) has its own identity and must be preserved.
        if base_norm not in identity_keys:
            continue
        mode = str(info.get("mode") or "chat").lower()
        existing = modes(base, skip=row)
        if base in by_name and existing and mode not in existing:
            target = f"{base}-{mode.replace('_', '-')}"
        else:
            target = base
        if target == name:
            continue
        identifier = info.get("id")
        if not identifier:
            continue
        if apply:
            result = client.patch(
                f"/model/{urllib.parse.quote(str(identifier), safe='')}/update",
                {"model_name": target},
            )
            if isinstance(result, dict) and result.get("error_status") is not None:
                changes.append({
                    "model": name, "deployment": identifier,
                    "action": "failed", "to": target,
                    "detail": f"error_{result['error_status']}",
                })
                continue
        changes.append({
            "model": name, "deployment": identifier,
            "action": "updated" if apply else "would_update",
            "from": name, "to": target,
        })
    return changes


def router_member_names(row: dict) -> list[str]:
    """Return the model groups a complexity router can dispatch to."""
    params = row.get("litellm_params") or {}
    config = params.get("complexity_router_config")
    if not isinstance(config, dict):
        config = {}
    members: list[str] = []
    tiers = config.get("tiers")
    if isinstance(tiers, dict):
        for value in tiers.values():
            values = value if isinstance(value, (list, tuple)) else [value]
            for item in values:
                if isinstance(item, str) and item:
                    members.append(item)
                elif isinstance(item, dict):
                    name = item.get("model") or item.get("model_name")
                    if isinstance(name, str) and name:
                        members.append(name)
    for key in ("default_model", "fallback_tier"):
        value = config.get(key)
        if isinstance(value, str) and value and key == "default_model":
            members.append(value)
    value = params.get("complexity_router_default_model")
    if isinstance(value, str) and value:
        members.append(value)
    return list(dict.fromkeys(members))


# A complexity router is answered by LiteLLM itself, not by one upstream
# deployment, so it serves every text surface the gateway translates to a
# tier member: OpenAI chat, OpenAI Responses and Anthropic Messages all
# return 200 for the published auto routers. Publishing only
# ``/v1/chat/completions`` (the value a chat-mode registration starts with)
# under-reports that range, and a client that filters models by
# ``supported_endpoints`` then hides the router from its Responses and
# Messages pickers even though both routes work.
ROUTER_SUPPORTED_ENDPOINTS = [
    "/v1/chat/completions",
    "/v1/responses",
    "/v1/messages",
]


def router_metadata_pass(
    client,
    rows: list[dict],
    apply: bool = False,
    limits: dict | None = None,
) -> list[dict]:
    """Neutralize foreign model metadata on routers without capping uncapped routers.

    A router is not a model deployment: directory tool claims, parameter-source
    fields and measured traffic rates describe some other row. LiteLLM's update
    endpoint merges ``model_info`` and ignores null deletion, so foreign fields
    are overwritten with neutral values instead of removed: no tool support, an
    unknown tool claim with a router reason, and no parameter list. The one
    capability a router does own is its endpoint surface, so
    ``supported_endpoints`` is published as the full text range in
    ``ROUTER_SUPPORTED_ENDPOINTS`` instead of the chat-only list a
    registration starts with.

    An uncapped router (``rpm``/``tpm`` unset) is never given a ceiling here —
    stamping a member's stated limit onto a router that also dispatches to
    uncapped members would reject requests before dispatch (ADR 0019). If a
    router already carries a legacy numeric ceiling (which LiteLLM PATCH cannot
    delete per ADR 0017), it is raised monotonically to at least the highest
    stated member limit or observed throughput in ``limits``, and never lowered.
    """
    from .limits import MIN_TURNS, is_router

    neutral = {
        "tool_calling_advertised": {
            "status": "unknown", "verified": False,
            "reason": "router_metadata_not_model",
        },
        "supports_function_calling": False,
        "supports_function_calling_source": {},
        "supported_parameters": [],
        "supported_openai_params": [],
        "supported_parameters_source": {},
        "supported_parameters_fetched_at": [],
        "supported_parameters_match_confidence": [],
        "pricing_overrides": [],
    }
    by_group: dict[str, list[dict]] = {}
    for row in rows:
        if isinstance(row, dict) and not is_router(row):
            name = str(row.get("model_name") or "")
            if name:
                by_group.setdefault(name, []).append(row)
    changes = []
    for row in rows:
        if not isinstance(row, dict) or not is_router(row):
            continue
        info = row.get("model_info") or {}
        identifier = info.get("id")
        if not identifier:
            continue
        members = router_member_names(row)
        member_rows = [
            member for group in members for member in by_group.get(group, [])
        ]
        clean = {
            key: value for key, value in info.items()
            if value is not None and key not in neutral
        }
        changed_fields: list[str] = []
        for field, value in neutral.items():
            if field in info and info.get(field) != value:
                clean[field] = value
                changed_fields.append(field)
        if info.get("supported_endpoints") != ROUTER_SUPPORTED_ENDPOINTS:
            clean["supported_endpoints"] = list(ROUTER_SUPPORTED_ENDPOINTS)
            changed_fields.append("supported_endpoints")
        router_name = str(row.get("model_name") or "")
        measured_map = limits or {}
        for field in ("rpm", "tpm"):
            current = info.get(field)
            if not isinstance(current, (int, float)) or isinstance(current, bool) or current <= 0:
                # Never stamp a hard ceiling onto an uncapped router (ADR 0019).
                continue
            values = [current]
            for member in member_rows:
                value = (member.get("model_info") or {}).get(field)
                if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
                    values.append(value)
            for group in (*members, router_name):
                entry = measured_map.get(group) or {}
                turns = entry.get("turns")
                if not isinstance(turns, (int, float)) or isinstance(turns, bool) or turns < MIN_TURNS:
                    continue
                measured = entry.get(field)
                if isinstance(measured, (int, float)) and not isinstance(measured, bool) and measured > 0:
                    values.append(measured)
            best = max(values)
            target = int(best) if float(best).is_integer() else best
            if target > current:
                clean[field] = target
                changed_fields.append(field)
            else:
                clean[field] = current
        out_cap = info.get("max_output_tokens")
        if isinstance(out_cap, int) and not isinstance(out_cap, bool) and out_cap > 0:
            if info.get("max_tokens") != out_cap:
                clean["max_tokens"] = out_cap
                changed_fields.append("max_tokens")
        if not changed_fields:
            continue
        if clean.get("id") != identifier:
            clean["id"] = identifier
        if apply:
            result = client.patch(
                f"/model/{urllib.parse.quote(str(identifier), safe='')}/update",
                {"model_info": clean},
            )
            if isinstance(result, dict) and result.get("error_status") is not None:
                changes.append({
                    "model": row.get("model_name"), "deployment": identifier,
                    "action": "failed", "detail": f"error_{result['error_status']}",
                })
                continue
        changes.append({
            "model": row.get("model_name"), "deployment": identifier,
            "action": "updated" if apply else "would_update",
            "fields": sorted(set(changed_fields)), "members": members,
        })
    return changes

def provider_prefix_pass(client, rows: list[dict], apply: bool = False) -> list[dict]:
    """Ensure every deployment's model string names a provider.

    LiteLLM routes by the ``provider/model`` form; a bare model name such as
    ``gemini-3.8-flash-high`` has no transport and fails with "unknown
    provider". The gateway is OpenAI-compatible, so a missing prefix is
    repaired to ``openai/`` rather than guessed from the model name.
    """
    changes = []
    for row in rows:
        params = row.get("litellm_params") or {}
        model = str(params.get("model") or "")
        if not model or "/" in model:
            continue
        identifier = (row.get("model_info") or {}).get("id")
        if not identifier:
            continue
        repaired = "openai/" + model
        if apply:
            result = client.patch(
                f"/model/{urllib.parse.quote(identifier, safe='')}/update",
                {"litellm_params": {"model": repaired}},
            )
            if result.get("error_status") is not None:
                changes.append({
                    "model": row["model_name"], "deployment": identifier,
                    "action": "failed", "detail": f"error_{result['error_status']}",
                })
                continue
        changes.append({
            "model": row["model_name"], "deployment": identifier,
            "action": "updated" if apply else "would_update",
            "from": model, "to": repaired,
        })
    return changes


def _normalized_name(value) -> str:
    """Canonical comparison key for model spelling differences (dot/hyphen)."""
    return re.sub(r"[^a-z0-9]+", "-", str(value or "").strip().lower()).strip("-")


def _identity_keys(row: dict) -> list[str]:
    """Raw and normalized identities a deployment can be matched by."""
    info = row.get("model_info") or {}
    params = row.get("litellm_params") or {}
    raw = [
        str(row.get("model_name") or ""),
        str(params.get("model") or "").rsplit("/", 1)[-1],
        str(info.get("base_model") or ""),
        str(row.get("model_name") or "").split("/")[-1],
    ]
    keys: list[str] = []
    for item in raw:
        item = item.strip().lower()
        if not item:
            continue
        keys.append(item)
        normalized = _normalized_name(item)
        if normalized and normalized not in keys:
            keys.append(normalized)
    return keys


def output_cap_pass(client, rows: list[dict], apply: bool = False) -> list[dict]:
    """Correct output windows declared at or above the whole context.

    A deployment whose max_output_tokens (or legacy max_tokens)
    equals its max_input_tokens claims it can emit its entire context
    as output; providers enforce input plus output against that context,
    so every request carrying that output budget is rejected upstream
    (DeepSeek-V3.2, 2027-01-01: max_tokens 163840 against a 131072 total).
    The feasible cap replaces the claim in the registry itself, so tier
    allocation, router caps and client catalogues all read a window the
    deployment can serve. Idempotent: a corrected row is left alone.
    """
    changes = []
    for row in rows:
        info = row.get("model_info") or {}
        if info.get("mode") is not None and info.get("mode") not in CHAT_MODES:
            continue
        if is_router(row):
            continue
        identifier = info.get("id")
        if not identifier:
            continue
        max_input = info.get("max_input_tokens")
        declared = [
            info.get(field) for field in ("max_output_tokens", "max_tokens")
            if type(info.get(field)) is int and info.get(field) > 0
        ]
        if not declared:
            continue
        cap = feasible_output_cap(max_input, max(declared))
        if cap is None or all(value <= cap for value in declared):
            continue
        if apply:
            result = client.patch(
                f"/model/{urllib.parse.quote(str(identifier), safe="")}/update",
                {"model_info": {"max_output_tokens": cap, "max_tokens": cap}},
            )
            if isinstance(result, dict) and result.get("error_status") is not None:
                changes.append({
                    "model": row["model_name"], "deployment": identifier,
                    "action": "failed", "detail": f"error_{result['error_status']}",
                })
                continue
        changes.append({
            "model": row["model_name"], "deployment": identifier,
            "action": "updated" if apply else "would_update",
            "max_output_tokens": cap,
        })
    return changes


def context_sync_pass(client, rows: list[dict], prices: dict | None = None,
                      apply: bool = False) -> list[dict]:
    """Fill missing context windows from LiteLLM's own model catalogue.

    Deployments registered without an upstream catalogue entry keep no
    ``max_input_tokens``, so the pool treats them as below the 128k floor.
    LiteLLM's price/context map is keyed by model name; a tail match is enough
    because the gateway often stores a provider-prefixed variant of the same
    model. Model spelling (``gpt-6.2`` vs ``gpt-6-2``) is normalized, and a
    sibling registry row with a measured window is used when the price map has
    no entry yet. Only a missing window is touched, so an operator's explicit
    value wins.
    """
    by_tail: dict[str, int] = {}
    by_normalized: dict[str, int] = {}
    for key, entry in (prices or {}).items():
        if not isinstance(entry, dict):
            continue
        value = entry.get("max_input_tokens")
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            continue
        tail = str(key).split("/")[-1]
        by_tail.setdefault(tail, value)
        by_normalized.setdefault(_normalized_name(tail), value)

    observed: dict[str, int] = {}
    for row in rows:
        info = row.get("model_info") or {}
        value = info.get("max_input_tokens")
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            continue
        for key in _identity_keys(row):
            observed.setdefault(key, value)

    changes = []
    for row in rows:
        info = row.get("model_info") or {}
        if isinstance(info.get("max_input_tokens"), int) and not isinstance(
            info.get("max_input_tokens"), bool
        ) and info.get("max_input_tokens", 0) > 0:
            continue
        identifier = info.get("id")
        if not identifier:
            continue
        keys = _identity_keys(row)
        value = None
        for key in keys:
            value = by_tail.get(key)
            if value is not None:
                break
        if value is None:
            for key in keys:
                value = by_normalized.get(_normalized_name(key))
                if value is not None:
                    break
        if value is None:
            for key in keys:
                value = observed.get(key)
                if value is not None:
                    break
        if value is None:
            continue
        if apply:
            result = client.patch(
                f"/model/{urllib.parse.quote(identifier, safe='')}/update",
                {"model_info": {"max_input_tokens": value}},
            )
            if result.get("error_status") is not None:
                changes.append({
                    "model": row["model_name"], "deployment": identifier,
                    "action": "failed", "detail": f"error_{result['error_status']}",
                })
                continue
        changes.append({
            "model": row["model_name"], "deployment": identifier,
            "action": "updated" if apply else "would_update",
            "max_input_tokens": value,
        })
    return changes


EFFORT_SUFFIXES = ("-high", "-low", "-medium", "-max", "-xhigh", "-mini")


def effort_suffix_pass(client, rows: list[dict], prices: dict | None = None,
                      apply: bool = False) -> list[dict]:
    """Drop a trailing effort suffix from a model string.

    A registration sometimes stores an effort variant (``gemini-3.8-flash-high``)
    as if it were a model. LiteLLM then has no such upstream model and returns
    404 / "unknown provider". When the unsuffixed model is known to exist, the
    suffix is stripped so the deployment calls the real model.
    """
    known: set[str] = set()
    for key in (prices or {}):
        known.add(str(key).split("/")[-1])
    for row in rows:
        known.add(str(row.get("model_name") or "").split("/")[-1])

    changes = []
    for row in rows:
        params = row.get("litellm_params") or {}
        model = str(params.get("model") or "")
        if not model or "/" not in model:
            continue
        prefix, separator, tail = model.rpartition("/")
        base_tail = None
        for suffix in EFFORT_SUFFIXES:
            if tail.endswith(suffix):
                candidate = tail[: -len(suffix)]
                if candidate in known:
                    base_tail = candidate
                    break
        if base_tail is None:
            continue
        identifier = (row.get("model_info") or {}).get("id")
        if not identifier:
            continue
        repaired = prefix + "/" + base_tail
        if apply:
            result = client.patch(
                f"/model/{urllib.parse.quote(identifier, safe='')}/update",
                {"litellm_params": {"model": repaired}},
            )
            if result.get("error_status") is not None:
                changes.append({
                    "model": row["model_name"], "deployment": identifier,
                    "action": "failed", "detail": f"error_{result['error_status']}",
                })
                continue
        changes.append({
            "model": row["model_name"], "deployment": identifier,
            "action": "updated" if apply else "would_update",
            "from": model, "to": repaired,
        })
    return changes


LOCAL_ZERO_COST_PROVIDERS = frozenset({"lm_studio", "ollama", "ollama_chat"})
TOKEN_COST_FIELDS = ("input_cost_per_token", "output_cost_per_token")
MODALITY_COST_FIELDS = (
    "input_cost_per_image",
    "output_cost_per_image",
    "input_cost_per_second",
    "output_cost_per_second",
    "input_cost_per_audio_token",
    "output_cost_per_audio_token",
    "input_cost_per_audio_per_second",
)
ALL_COST_FIELDS = TOKEN_COST_FIELDS + MODALITY_COST_FIELDS

def _cost_key(key: str) -> bool:
    """Any LiteLLM cost field, including OCR/page and video resolution rates."""
    return isinstance(key, str) and "cost" in key.lower()
ROUTING_NAME_SUFFIXES = ("-openrouter", "-nim")


def _finite_nonneg(value) -> float | None:
    """Accept finite nonnegative numeric values while rejecting booleans and missing data."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    if not math.isfinite(val) or val < 0:
        return None
    return val


def _extract_costs(entry: dict) -> dict[str, float]:
    """Collect every finite cost field the catalogue publishes.

    The old allow-list dropped OCR (``ocr_cost_per_page``), annotation and
    resolution-specific video rates, so a priced deployment stayed unpriced
    solely because its unit was not per token.  Any numeric cost key is a
    measurement; non-cost metadata is ignored.
    """
    costs: dict[str, float] = {}
    for field, raw in entry.items():
        if not _cost_key(field):
            continue
        val = _finite_nonneg(raw)
        if val is not None:
            costs[field] = val
    return costs


def _has_any_cost(info: dict) -> bool:
    """Check whether registry metadata contains at least one usable cost measurement."""
    return any(
        _cost_key(field) and _finite_nonneg(raw) is not None
        for field, raw in info.items()
    )


def _price_lookup(row: dict, exact_index: dict[str, tuple[str, dict]],
                  tail_index: dict[str, list[tuple[str, dict]]],
                  normalized_index: dict[str, list[tuple[str, dict]]] | None = None) -> tuple[str | None, dict[str, float] | None]:
    """Resolve route prices from configured zero-cost rules or ordered catalogue matches."""
    params = row.get("litellm_params") or {}
    info = row.get("model_info") or {}
    model_str = str(params.get("model") or "").strip()
    model_name = str(row.get("model_name") or "").strip()
    provider = str(params.get("custom_llm_provider") or "").strip().lower()
    if not provider and "/" in model_str:
        provider = model_str.split("/", 1)[0].lower()
    mode = str(info.get("mode") or "chat").lower()

    # 1. Local inference providers and explicit :free upstream tags are $0.0.
    if provider in LOCAL_ZERO_COST_PROVIDERS or model_str.lower().endswith(":free"):
        return None, {"input_cost_per_token": 0.0, "output_cost_per_token": 0.0}

    # 2. Exact matches against LiteLLM price map.
    candidates: list[tuple[int, str, dict]] = []
    for priority, key in (
        (0, model_str.lower()),
        (1, model_name.lower()),
        (2, str(info.get("base_model") or "").strip().lower()),
    ):
        if key and key in exact_index:
            orig_key, entry = exact_index[key]
            candidates.append((priority, orig_key, entry))

    # 3. Tail matches (including stripping routing suffixes like -openrouter / -nim).
    tails: list[str] = []
    for raw in (model_str, model_name):
        if not raw:
            continue
        t = raw.rsplit("/", 1)[-1].split(":", 1)[0].lower()
        if t and t not in tails:
            tails.append(t)
        for suf in ROUTING_NAME_SUFFIXES:
            if t.endswith(suf):
                stripped = t[: -len(suf)]
                if stripped and stripped not in tails:
                    tails.append(stripped)

    for tail in tails:
        for orig_key, entry in tail_index.get(tail, ()):
            entry_prov = str(entry.get("litellm_provider") or "").lower()
            entry_mode = str(entry.get("mode") or "chat").lower()
            score = 10
            if entry_prov and provider and entry_prov == provider:
                score -= 4
            if entry_mode == mode:
                score -= 2
            if entry_prov in ("openai", "anthropic", "gemini", "xai", "openrouter"):
                score -= 1
            candidates.append((score, orig_key, entry))

    # 4. Normalized tail matches handle spelling differences (gpt-6.2 vs gpt-6-2).
    for tail in tails:
        for orig_key, entry in (normalized_index or {}).get(_normalized_name(tail), ()):
            entry_prov = str(entry.get("litellm_provider") or "").lower()
            entry_mode = str(entry.get("mode") or "chat").lower()
            score = 11
            if entry_prov and provider and entry_prov == provider:
                score -= 4
            if entry_mode == mode:
                score -= 2
            if entry_prov in ("openai", "anthropic", "gemini", "xai", "openrouter"):
                score -= 1
            candidates.append((score, orig_key, entry))

    if not candidates:
        return None, None

    candidates.sort(key=lambda item: (item[0], item[1]))
    for _, orig_key, entry in candidates:
        costs = _extract_costs(entry)
        if not costs:
            continue
        if mode in ("chat", "responses", "embedding") and not any(k in costs for k in TOKEN_COST_FIELDS):
            # A modality model registered without its real mode (OCR under the
            # default chat mode, for example) still has a priced catalogue row;
            # its page/second unit is the price, not a reason to skip it.
            entry_mode = str(entry.get("mode") or "chat").lower()
            if entry_mode in ("chat", "responses", "embedding"):
                continue
        return orig_key, costs
    return None, None


def price_sync_pass(client, rows: list[dict], prices: dict | None = None,
                    apply: bool = False) -> list[dict]:
    """Backfill missing pricing metadata on deployments from local/free rules and LiteLLM prices.

    Only deployments missing all cost fields are patched, so an operator's
    explicit pricing always wins. Internal auto-router groups are skipped.
    """
    exact_index: dict[str, tuple[str, dict]] = {}
    tail_index: dict[str, list[tuple[str, dict]]] = {}
    normalized_index: dict[str, list[tuple[str, dict]]] = {}
    for key, entry in (prices or {}).items():
        if not isinstance(entry, dict):
            continue
        if not _extract_costs(entry):
            continue
        low = str(key).lower()
        exact_index.setdefault(low, (str(key), entry))
        tail = low.rsplit("/", 1)[-1]
        tail_index.setdefault(tail, []).append((str(key), entry))
        normalized_index.setdefault(_normalized_name(tail), []).append((str(key), entry))

    # A sibling registry row already priced the same model on another provider
    # or credential. It is a measurement, so use it when the price map is cold.
    for existing_row in rows:
        info = existing_row.get("model_info") or {}
        params = existing_row.get("litellm_params") or {}
        observed_costs = _extract_costs(info) or _extract_costs(params)
        if not observed_costs:
            continue
        observed_entry = {**observed_costs, "mode": info.get("mode") or "chat"}
        for identity in _identity_keys(existing_row):
            normalized_index.setdefault(identity, []).append(
                (str(existing_row.get("model_name") or identity), observed_entry)
            )

    changes = []
    for row in rows:
        model_name = str(row.get("model_name") or "")
        params = row.get("litellm_params") or {}
        model_str = str(params.get("model") or "")
        if (
            not model_name
            or is_router(row)
            or model_name.startswith("__")
            or model_str.startswith("auto_router/")
        ):
            continue
        info = row.get("model_info") or {}
        if _has_any_cost(params) or _has_any_cost(info):
            continue
        identifier = info.get("id")
        if not identifier:
            continue

        matched_key, costs = _price_lookup(
            row, exact_index, tail_index, normalized_index
        )
        if not costs:
            continue

        patch_body: dict = {"litellm_params": dict(costs)}
        if matched_key and not any(
            info.get(key) for key in ("base_model", "aa_base_model", "benchmark_base")
        ):
            patch_body["model_info"] = {"base_model": matched_key}

        if apply:
            result = client.patch(
                f"/model/{urllib.parse.quote(identifier, safe='')}/update",
                patch_body,
            )
            if result.get("error_status") is not None:
                changes.append({
                    "model": model_name, "deployment": identifier,
                    "action": "failed", "detail": f"error_{result['error_status']}",
                })
                continue
        entry_rec = {
            "model": model_name, "deployment": identifier,
            "action": "updated" if apply else "would_update",
            "costs": costs,
        }
        if matched_key:
            entry_rec["price_key"] = matched_key
        changes.append(entry_rec)
    return changes


CHAT_ONLY_API_HOSTS = frozenset({"integrate.api.nvidia.com"})


def chat_only_transport_pass(client, rows: list[dict], apply: bool = False) -> list[dict]:
    """Use ``hosted_vllm`` for chat-only OpenAI-compatible hosts.

    LiteLLM routes Anthropic ``/v1/messages`` requests for ``openai/``
    deployments through the OpenAI Responses API (``/v1/responses``) and
    rejects ``reasoning_effort`` for unknown OpenAI model names. Hosts such as
    NVIDIA NIM only expose ``/v1/chat/completions``, so registering them as
    ``openai/`` breaks ``/v1/messages`` with 404. Moving them to
    ``hosted_vllm/`` keeps ``/v1/chat/completions`` and supports reasoning
    parameters on both OpenAI and Anthropic surfaces.
    """
    changes = []
    for row in rows:
        params = row.get("litellm_params") or {}
        api_base = str(params.get("api_base") or "")
        host = (urllib.parse.urlparse(api_base).hostname or "").casefold()
        if host not in CHAT_ONLY_API_HOSTS:
            continue
        model = str(params.get("model") or "")
        custom_provider = str(params.get("custom_llm_provider") or "")
        info = row.get("model_info") or {}
        info_provider = str(info.get("litellm_provider") or "")
        needs_model = model.startswith("openai/")
        needs_provider = custom_provider == "openai" or info_provider == "openai"
        if not needs_model and not needs_provider:
            continue
        identifier = info.get("id")
        if not identifier:
            continue
        repaired = "hosted_vllm/" + model[len("openai/"):] if needs_model else model
        payload: dict = {
            "litellm_params": {
                "model": repaired,
                "custom_llm_provider": "hosted_vllm",
            }
        }
        if info_provider == "openai":
            payload["model_info"] = {"litellm_provider": "hosted_vllm"}
        if apply:
            result = client.patch(
                f"/model/{urllib.parse.quote(identifier, safe='')}/update",
                payload,
            )
            if result.get("error_status") is not None:
                changes.append({
                    "model": row["model_name"], "deployment": identifier,
                    "action": "failed", "detail": f"error_{result['error_status']}",
                })
                continue
        changes.append({
            "model": row["model_name"], "deployment": identifier,
            "action": "updated" if apply else "would_update",
            "from": model, "to": repaired,
        })
    return changes


def pooled(params: dict) -> bool:
    """A CLIProxyAPI/Cursor bridge deployment whose cooldown this host owns."""
    from urllib.parse import urlsplit

    url = urlsplit(params.get("api_base") or "")
    if url.hostname not in ("127.0.0.1", "192.168.68.3"):
        return False
    # The bridge is identified by where it listens, not by the credential name
    # on the row. A deployment registered against this host's own bridge without
    # the shared credential name was invisible to the cooldown pass, so the
    # six-day cooldown a bridge 429 left behind could never be capped and the
    # model could never re-enter the pool.
    if url.port == 8317:
        return "gemini" not in str(params.get("model") or "").lower()
    if url.port == 8319:
        return True
    return False


def cooldown_key(identifier: str) -> str:
    """LiteLLM's Redis key for one deployment's cooldown entry."""
    return "deployment:" + identifier + ":cooldown"


def redis_config(path: Path | None = None) -> dict:
    """Parse Redis directives with shell quoting and comments, retaining argument lists."""
    path = path or REDIS_CONF
    config = {}
    for line in path.read_text().splitlines():
        fields = shlex.split(line, comments=True)
        if fields:
            config[fields[0]] = fields[1:]
    return config


def redis_command(*args, config: dict | None = None,
                  container: str = REDIS_CONTAINER, timeout: int = 15):
    """One Redis command through the same TLS container the gateway uses."""
    config = config or redis_config(REDIS_CONF)
    commands = "AUTH " + json.dumps(config["requirepass"][0]) + "\n"
    commands += " ".join(json.dumps(str(arg)) for arg in args) + "\n"
    proc = subprocess.run(
        [
            "docker", "exec", "-i", container, "redis-cli", "--json",
            "--tls", "--cacert", config["tls-ca-cert-file"][0],
            "-p", config["tls-port"][0],
        ],
        input=commands, text=True, capture_output=True, timeout=timeout,
    )
    lines = proc.stdout.splitlines()
    if proc.returncode or len(lines) != 2 or json.loads(lines[0]) != "OK":
        raise RuntimeError("redis command failed")
    return json.loads(lines[1])


def cooldown_lookup(rows: list[dict], config: dict | None = None) -> tuple[set[str], bool]:
    """Deployment ids in cooldown, plus whether Redis actually answered.

    One ``MGET`` of every roster id's cooldown key. A missing, incomplete, or
    unreadable Redis is treated as no evidence (an empty set and ``False``):
    this function never invents a cooldown and never raises into ``cli.run``.
    """
    _fail = (OSError, KeyError, IndexError, ValueError, TypeError, RuntimeError,
             subprocess.SubprocessError)
    try:
        if config is None:
            config = redis_config(REDIS_CONF)
        # An explicitly supplied (or file-derived) config that cannot
        # authenticate is incomplete: treat it as no evidence instead of
        # letting redis_command fall back to a different config.
        if not (isinstance(config, dict) and config.get("requirepass")):
            return set(), False
        identifiers: list[str] = []
        seen: set[str] = set()
        for row in rows or []:
            identifier = (row.get("model_info") or {}).get("id")
            if not identifier or identifier in seen:
                continue
            seen.add(identifier)
            identifiers.append(identifier)
        if not identifiers:
            return set(), True
        raw = redis_command(
            "MGET", *[cooldown_key(identifier) for identifier in identifiers],
            config=config,
        )
    except _fail:
        return set(), False
    if not isinstance(raw, list) or len(raw) != len(identifiers):
        return set(), False
    return {identifier for identifier, value in zip(identifiers, raw) if value}, True


def cooldown_ids(rows: list[dict], config: dict | None = None) -> set[str]:
    """Deployment ids LiteLLM is currently holding in cooldown.

    Read-only wrapper around :func:`cooldown_lookup`. A missing or unreadable
    Redis is treated as no evidence, so this function never invents a cooldown
    and never blocks a later probe-based check from doing the work instead.
    """
    found, _ = cooldown_lookup(rows, config)
    return found


def _probe_fixture(client, model: str, prompt: str, expected: str) -> dict:
    """Check a small completion for expected text and report malformed or unavailable answers."""
    result = client.post(
        "/v1/chat/completions",
        {
            "model": model,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=30,
    )
    if result.get("error_status") is not None:
        return {"passed": False, "reason": f"unavailable_{result['error_status']}"}
    try:
        content = result["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        return {"passed": False, "reason": "malformed_answer"}
    return {"passed": expected in content.strip().lower()}


# A router deployment is not an upstream: it is the entry point the client names.
# Cooling it answers 429 for every request -- including the models that are
# healthy -- so it is pinned open while its members keep their own cooldowns.
# LiteLLM reads these per-deployment overrides from ``model_info`` first.
ROUTER_COOLDOWN_EXEMPT = {"allowed_fails": 1_000_000, "cooldown_time": 0}


def exempt_router_cooldowns(client, rows: list[dict], home: Path,
                            apply: bool = False) -> dict:
    """Pin every router deployment open, and verify the gateway kept it.

    An ``auto`` group has no provider to protect: a cooldown there does not shed
    load, it removes the pool's only entry point. The override is written to
    ``model_info`` because that key wins over ``litellm_params`` and survives the
    planner's own patches.
    """
    routers = [
        row for row in rows
        if is_router(row)
        and (row.get("model_info") or {}).get("id")
    ]
    to_patch = [
        row for row in routers
        if any(
            (row["model_info"] or {}).get(key) != value
            for key, value in ROUTER_COOLDOWN_EXEMPT.items()
        )
    ]
    if not apply:
        return {
            "routers": len(routers),
            "would_change": [row["model_info"]["id"] for row in to_patch],
        }
    changed = []
    if to_patch:
        atomic(home / (
            "router-cooldown-before-"
            + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + ".json"
        ), to_patch)
    for row in to_patch:
        identifier = row["model_info"]["id"]
        result = client.patch(
            f"/model/{identifier}/update",
            {"model_info": dict(ROUTER_COOLDOWN_EXEMPT)},
        ) or {}
        if result.get("error_status") is not None:
            continue
        row["model_info"].update(ROUTER_COOLDOWN_EXEMPT)
        changed.append(identifier)

    verified = True
    missing = []
    if changed:
        fresh = client.get("/model/info")
        data = fresh.get("data") if isinstance(fresh, dict) else None
        if isinstance(data, list):
            current = {
                (row.get("model_info") or {}).get("id"): row.get("model_info") or {}
                for row in data
            }
            for identifier in changed:
                info = current.get(identifier) or {}
                if any(info.get(key) != value for key, value in ROUTER_COOLDOWN_EXEMPT.items()):
                    missing.append(identifier)
            verified = not missing
    return {
        "routers": len(routers),
        "changed": changed,
        "verified": verified,
        "missing": missing,
    }


def repair_cooldowns(client, rows: list[dict], home: Path, apply: bool = False,
                     cap_only: bool = False) -> dict:
    """Cap every deployment cooldown, and clear a pooled one only after two real answers.

    The cap used to cover only bridge (pooled) deployments, on the theory that
    a bridge Retry-After measured in days was the artefact to shorten. The
    same benching happens without a bridge: the router-wide cooldown_time
    (245s, tuned from p95 latency) plus a zero allowed-fails policy for rate
    limits means one upstream 429 benches a direct deployment for 245s. When
    that deployment is a tier's only member, every request in the tier answers
    429 for four minutes and clients retry in lockstep at the announced
    horizon (2026-12-29 17:07 KST: sixteen Hermes sessions rate-limited at
    once, all told to retry in 245 seconds). A rate limit is a per-minute
    budget, so the deployment only has to wait out the minute; COOLDOWN_CAP
    keeps the backoff without removing the tier. Blocked deployments stay
    with quarantine, and routers keep their own exemption. The probe-clear
    below stays pooled-only: probing every group on this cadence would spend
    the quota the cap is protecting.
    """
    selected = {
        (row.get("model_info") or {}).get("id"): row
        for row in rows
        if not (row.get("model_info") or {}).get("blocked")
        and (row.get("model_info") or {}).get("id")
        and not is_router(row)
    }
    pooled_selected = {
        identifier: row for identifier, row in selected.items()
        if pooled(row.get("litellm_params") or {})
    }
    to_patch = [
        row for row in selected.values()
        if row["model_info"].get("cooldown_time") != COOLDOWN_CAP
    ]
    changed = []
    if to_patch and apply:
        backup = home / (
            "pooled-cooldown-before-"
            + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + ".json"
        )
        atomic(backup, to_patch)
    for row in to_patch:
        identifier = row["model_info"]["id"]
        if apply:
            result = client.patch(f"/model/{identifier}/update", {
                "model_info": {"cooldown_time": COOLDOWN_CAP},
            })
            if result.get("error_status") is not None:
                continue
        changed.append(identifier)

    verified = True
    if changed and apply:
        fresh = client.get("/model/info")
        data = fresh.get("data") if isinstance(fresh, dict) else None
        if isinstance(data, list):
            current = {row["model_info"]["id"]: row for row in data if row.get("model_info")}
            verified = all(
                current.get(identifier, {}).get("model_info", {}).get("cooldown_time") == COOLDOWN_CAP
                for identifier in changed
            )

    results = []
    if not apply:
        return {
            "pooled_deployments": len(pooled_selected),
            "capped_deployments": len(selected),
            "changed_this_run": len(to_patch),
            "would_change": [row["model_info"]["id"] for row in to_patch],
            "cleared": 0,
        }

    try:
        config = redis_config(REDIS_CONF)
    except (OSError, KeyError, IndexError):
        return {
            "pooled_deployments": len(pooled_selected),
            "capped_deployments": len(selected),
            "changed_this_run": len(changed),
            "verified": verified,
            "cleared": 0,
            "error": "redis_config_unavailable",
        }

    # The names come from the roster: a pooled deployment this host owns is the
    # only cooldown that is ours to clear, and naming models here would go stale
    # the next time the pool changes.
    # cap_only skips the probe-clear below: an upstream Retry-After can
    # rewrite a capped TTL back to minutes within one 30-minute cadence
    # (k-exaone_v2.5 back to 215s on 2026-12-29), so the TTL cap runs on a
    # five-minute cadence while probing stays at thirty.
    for name in sorted({row["model_name"] for row in pooled_selected.values()}) if not cap_only else []:
        candidates = [row for row in pooled_selected.values() if row["model_name"] == name]
        if not candidates:
            continue
        row = min(candidates, key=lambda item: (item.get("litellm_params") or {}).get("order", 1))
        identifier = row["model_info"]["id"]
        cache_key = cooldown_key(identifier)
        record = {"model": name, "deployment_id": identifier, "cleared": False}
        try:
            raw = redis_command("GET", cache_key, config=config)
        except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as error:
            record["error"] = type(error).__name__
            results.append(record)
            continue
        if raw is None:
            record["cooldown_present"] = False
            results.append(record)
            continue
        try:
            value = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            try:
                import ast
                value = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                record["error"] = "cooldown_unparseable"
                results.append(record)
                continue
        if not isinstance(value, dict) or not isinstance(value.get("cooldown_time"), (int, float)):
            record["error"] = "cooldown_unparseable"
            results.append(record)
            continue
        record.update(
            cooldown_present=True,
            previous_cooldown_seconds=value.get("cooldown_time"),
        )
        try:
            record["previous_ttl_seconds"] = redis_command("TTL", cache_key, config=config)
        except (OSError, RuntimeError, subprocess.SubprocessError, ValueError):
            pass
        checks = [
            _probe_fixture(client, name, prompt, expected)
            for prompt, expected in COOLDOWN_PROBES
        ]
        record["probes"] = checks
        if all(check["passed"] for check in checks):
            script = (
                "if redis.call('GET', KEYS[1]) == ARGV[1] then "
                "return redis.call('DEL', KEYS[1]) else return 0 end"
            )
            try:
                record["cleared"] = redis_command(
                    "EVAL", script, 1, cache_key, raw, config=config
                ) == 1
            except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as error:
                record["error"] = type(error).__name__
        results.append(record)

    # A cooldown longer than the policy cap is an artefact, not a measurement:
    # a bridge answers one 429 with a Retry-After measured in days, LiteLLM
    # stores it, and the deployment is then excluded from every plan -- which in
    # turn excludes it from this pass, so the entry outlives the outage that
    # created it. Shortening the key keeps the backoff (the deployment still
    # waits the cap) without letting one bad response bench the model for a week.
    capped = []
    identifiers = sorted(
        identifier for identifier in selected if isinstance(identifier, str)
    )
    for identifier in identifiers:
        cache_key = cooldown_key(identifier)
        try:
            ttl = redis_command("TTL", cache_key, config=config)
        except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as error:
            capped.append({"deployment_id": identifier, "error": type(error).__name__})
            continue
        if not isinstance(ttl, int) or ttl <= COOLDOWN_CAP:
            continue
        raw = redis_command("GET", cache_key, config=config)
        try:
            value = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            value = {}
        if not isinstance(value, dict):
            value = {}
        value["cooldown_time"] = COOLDOWN_CAP
        # Between the GET and a plain SET the gateway can write a new cooldown
        # (its cooldown handler rewrites this very key), and the SET would then
        # overwrite the fresh entry with a copy of the stale one. The compare and
        # the write are one Redis script, so the cap only lands on the value that
        # was measured; a changed key is reported instead of clobbered.
        script = (
            "if redis.call('GET', KEYS[1]) == ARGV[1] then "
            "redis.call('SET', KEYS[1], ARGV[2], 'EX', ARGV[3]) "
            "return 1 else return 0 end"
        )
        try:
            capped_now = redis_command(
                "EVAL", script, 1, cache_key, raw, json.dumps(value),
                COOLDOWN_CAP, config=config,
            ) == 1
        except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as error:
            capped.append({"deployment_id": identifier, "error": type(error).__name__})
            continue
        if not capped_now:
            capped.append({
                "deployment_id": identifier,
                "previous_ttl_seconds": ttl,
                "skipped": "cooldown_changed_during_cap",
            })
            continue
        capped.append({
            "deployment_id": identifier,
            "previous_ttl_seconds": ttl,
            "capped_to": COOLDOWN_CAP,
        })
    return {
        "pooled_deployments": len(pooled_selected),
        "capped_deployments": len(selected),
        "changed_this_run": len(changed),
        "verified": verified,
        "cleared": sum(record["cleared"] for record in results),
        "capped": capped,
        "results": results,
    }


def _health(client, deployment: dict, redact: str = "") -> dict:
    """Probe one eligible deployment and return classified health without exposing raw error text."""
    record = dict(deployment)
    if deployment["mode"] not in HEALTH_MODES:
        return {**record, "tested": False, "reason": "media/decisions excluded from text health"}
    started = datetime.datetime.now(datetime.timezone.utc)
    url = "/health?" + urllib.parse.urlencode({"model_id": deployment["id"]})
    data = client.get(url, timeout=85)
    if data.get("error_status") not in (None, 429):
        return {**record, "tested": False, "healthy": None,
                "reason": "health API error", "http_status": data.get("error_status")}
    body = data.get("error_body")
    if not isinstance(body, dict):
        body = data
    if "unhealthy_endpoints" not in body and "healthy_endpoints" not in body:
        return {**record, "tested": False, "healthy": None,
                "reason": "health API could not test deployment"}

    def scoped(key):
        """Select the requested deployment's health rows, allowing ID-less scoped responses only."""
        rows = body.get(key) or []
        selected = [row for row in rows if row.get("model_id") == deployment["id"]]
        if selected:
            return selected
        if any(row.get("model_id") for row in rows):
            return []
        return rows

    healthy = scoped("healthy_endpoints")
    unhealthy = scoped("unhealthy_endpoints")
    if healthy:
        record.update(tested=True, healthy=True)
    elif unhealthy:
        error = str(unhealthy[0].get("error", "")).split("\nstack trace:", 1)[0]
        if redact:
            error = error.replace(redact, "[REDACTED]")
        reason = next((
            label for label in (
                "permission_denied", "payment_required", "rate_limit",
                "insufficient_quota", "quota", "balance exhausted",
                "access_terminated_error", "failed_precondition",
                "invalid_argument", "not_found", "timeout", "unsupported",
                "context_window", "auth_unavailable", "401", "403", "429",
            ) if label in error.lower()
        ), "upstream_error")
        status = unhealthy[0].get("exception_status")
        restricted = status in {402, 403, 429} or any(
            term in error.lower()
            for term in (
                "permission_denied", "payment_required", "quota",
                "rate_limit", "rate limit", "balance exhausted",
                "access_terminated_error",
            )
        )
        category = (
            "account_restriction" if restricted
            else "upstream_precondition" if reason == "failed_precondition"
            else "request_error" if status in {400, 404, 422}
            else "upstream_error"
        )
        record.update(
            tested=True, healthy=False, exception_status=status,
            reason=reason, category=category,
        )
    else:
        record.update(tested=False, healthy=None,
                      reason="health API did not return the requested deployment")
    record["elapsed_seconds"] = round(
        (datetime.datetime.now(datetime.timezone.utc) - started).total_seconds(), 2
    )
    return record


def health_report(client, rows: list[dict], home: Path, workers: int = 2,
                  redact: str = "") -> dict:
    """Weekly bounded report; a run never blocks routing or writes a block flag."""
    deployments = [
        {
            "model_name": row["model_name"],
            "upstream": row["litellm_params"]["model"].split("/", 1)[-1],
            "id": row["model_info"]["id"],
            "mode": row["model_info"].get("mode", "unknown"),
            "transport": row["litellm_params"].get("custom_llm_provider"),
        }
        for row in rows
        if (row.get("model_info") or {}).get("id")
    ]
    if len(deployments) > MAX_HEALTH_ROWS:
        raise ValueError("deployment count exceeds the health-check budget")
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(lambda item: _health(client, item, redact), deployments))
    summary = {
        "healthy": sum(row.get("healthy") is True for row in results),
        "unhealthy": sum(row.get("healthy") is False for row in results),
        "not_tested": sum(not row["tested"] for row in results),
        "account_restrictions": sum(
            row.get("category") == "account_restriction" for row in results
        ),
        "request_errors": sum(row.get("category") == "request_error" for row in results),
        "other_upstream_errors": sum(row.get("category") == "upstream_error" for row in results),
        "total": len(results),
    }
    report = {
        "checked_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "summary": summary,
        "results": results,
    }
    atomic(home / "deployment-health-results.json", report)
    return summary
