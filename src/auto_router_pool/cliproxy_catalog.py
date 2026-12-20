"""Credential-bound reconciliation for the complete CLIProxyAPI catalogue.

The public entry point obtains the model listing through the LiteLLM-stored
credential. The reconciliation core remains injectable so planning and failure
handling stay deterministic and independently testable.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
from typing import Callable, Iterable, Mapping, Protocol, Sequence
from urllib.parse import quote, urlsplit

from . import catalog, operator_bans, retirements

OWNER_MARKER = "cliproxy_route_sync"
OWNER_VALUE = "cliproxy-route-sync-v1"
DEFAULT_CREDENTIAL = "cliproxyapi-shared"
DEFAULT_MAX_PER_RUN = 32
DEFAULT_MAX_REGISTRY = 1024


class GatewayClient(Protocol):
    """Minimal LiteLLM client protocol needed by the reconciler."""

    def get(self, path: str) -> dict:
        """Read one gateway response without returning credential secrets."""
        ...

    def post(self, path: str, body: dict) -> dict:
        """Submit one bounded registration operation."""
        ...

    def patch(self, path: str, body: dict) -> dict:
        """Update metadata on one owned deployment without changing its identity."""
        ...


class CatalogSyncError(ValueError):
    """Raised when the credential-bound catalogue cannot be planned safely."""


@dataclass(frozen=True)
class Config:
    """Runtime transport, ownership, and bounded-work settings."""

    credential: str
    provider: str
    api_base: str
    max_per_run: int = DEFAULT_MAX_PER_RUN
    max_registry: int = DEFAULT_MAX_REGISTRY

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "Config":
        """Build configuration from environment values without reading secrets."""
        env = os.environ if environ is None else environ
        credential = env.get("CLIPROXY_CREDENTIAL", DEFAULT_CREDENTIAL).strip()
        provider = env.get("CLIPROXY_PROVIDER", "").strip().lower()
        api_base = env.get("CLIPROXY_BASE", "").strip().rstrip("/")
        max_per_run = _positive_int(env.get("CLIPROXY_MAX_PER_RUN"), DEFAULT_MAX_PER_RUN)
        max_registry = _positive_int(env.get("CLIPROXY_MAX_REGISTRY"), DEFAULT_MAX_REGISTRY)
        return cls(credential, provider, api_base, max_per_run, max_registry)


def _positive_int(value: str | None, default: int) -> int:
    """Parse a positive integer environment option, using a safe default."""
    if value is None or not value.strip():
        return default
    try:
        parsed = int(value)
    except ValueError as error:
        raise CatalogSyncError("catalogue limit is not an integer") from error
    if parsed < 1:
        raise CatalogSyncError("catalogue limit must be positive")
    return parsed


def _base(value: str) -> str:
    """Validate and normalize a non-secret HTTP transport base."""
    parsed = urlsplit(value.rstrip("/"))
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise CatalogSyncError("CLIProxyAPI transport is invalid")
    if parsed.hostname not in {"127.0.0.1", "localhost", "::1", "host.docker.internal"}:
        raise CatalogSyncError("CLIProxyAPI transport is not trusted")
    return value.rstrip("/")


def _provider(value: str) -> str:
    """Validate the explicit OpenAI-compatible transport provider."""
    provider = value.strip().lower()
    if provider not in {"openai", "gemini", "anthropic", "xai"}:
        raise CatalogSyncError("CLIProxyAPI provider is not configured")
    return provider


def credential_row(credentials: Iterable[Mapping[str, object]], name: str) -> Mapping[str, object]:
    """Return exactly one LiteLLM credential row, refusing ambiguity."""
    matches = [row for row in credentials if row.get("credential_name") == name]
    if len(matches) != 1:
        raise CatalogSyncError("credential_missing_or_ambiguous")
    return matches[0]


def model_ids(items: Iterable[object]) -> list[str]:
    """Normalize proxy model cards to unique upstream IDs without suffix rules."""
    found: list[str] = []
    seen: set[str] = set()
    for item in items:
        identifier = item if isinstance(item, str) else (
            item.get("id") if isinstance(item, Mapping) else None
        )
        if not isinstance(identifier, str) or not identifier.strip():
            continue
        identifier = identifier.strip()
        if identifier not in seen:
            found.append(identifier)
            seen.add(identifier)
    return found


def _route_model(provider: str, upstream: str) -> str:
    """Build the provider-qualified LiteLLM model route."""
    return f"{provider}/{upstream}"


def _route_base(provider: str, base: str) -> str:
    """Build the provider API path without duplicating an existing suffix."""
    normalized = base.rstrip("/")
    suffix = "/v1beta" if provider == "gemini" else "/v1"
    if normalized.endswith(suffix):
        return normalized
    return normalized + suffix


def _transport_from_rows(
    rows: Sequence[Mapping[str, object]], credential: str,
) -> tuple[str, str] | None:
    """Recover one consistent trusted transport from existing deployments."""
    transports: set[tuple[str, str]] = set()
    for row in rows:
        params = row.get("litellm_params")
        if not isinstance(params, Mapping):
            continue
        if params.get("litellm_credential_name") != credential:
            continue
        provider = params.get("custom_llm_provider")
        api_base = params.get("api_base")
        if isinstance(provider, str) and isinstance(api_base, str):
            suffix = "/v1beta" if provider == "gemini" else "/v1"
            if api_base.endswith(suffix):
                api_base = api_base[:-len(suffix)]
            transports.add((provider, api_base))
    return transports.pop() if len(transports) == 1 else None


def _credential_transport(row: Mapping[str, object]) -> tuple[str, str]:
    """Read non-secret provider and base hints from the saved credential."""
    provider = ""
    api_base = ""
    for field in ("credential_values", "credential_info"):
        values = row.get(field)
        if not isinstance(values, Mapping):
            continue
        if not provider:
            for key in ("custom_llm_provider", "provider"):
                value = values.get(key)
                if isinstance(value, str) and value.strip():
                    provider = value.strip().lower()
                    break
        if not api_base:
            value = values.get("api_base")
            if isinstance(value, str) and value.strip():
                api_base = value.strip().rstrip("/")
    return provider, api_base


def _upstream(row: Mapping[str, object]) -> str:
    """Read the upstream identity without treating a public name as identity."""
    params = row.get("litellm_params")
    if not isinstance(params, Mapping):
        return ""
    route = params.get("model")
    if not isinstance(route, str):
        return ""
    return route.split("/", 1)[1] if "/" in route else route


def _public_name(
    upstream: str,
    occupied: set[str],
    canonical_by_upstream: Mapping[str, str] | None = None,
    *,
    mode: str | None = None,
    occupied_modes: Mapping[str, set[str]] | None = None,
) -> str:
    """Reuse a canonical group name; never invent a numeric suffix.

    A same-tail deployment on another provider or credential is a deployment
    of the same public model and joins that group for load balancing. Only an
    incompatible operation (chat versus image generation) needs a distinct
    public name, and that qualifier names the operation rather than appending
    a counter.
    """
    stem = upstream.rsplit("/", 1)[-1].replace(":", "-") or "model"
    canonical = (canonical_by_upstream or {}).get(upstream)
    if canonical:
        return canonical
    card_mode = (mode or "chat").lower()
    if stem not in occupied:
        return stem
    present = {
        str(value or "chat").lower()
        for value in (occupied_modes or {}).get(stem, ())
    }
    if not present or card_mode in present:
        return stem
    qualified = f"{stem}-{card_mode.replace('_', '-')}"
    if qualified not in occupied:
        return qualified
    provider = upstream.replace("/", "-").replace(":", "-")
    provider_qualified = f"{provider}-{card_mode.replace('_', '-')}"
    if provider_qualified not in occupied:
        return provider_qualified
    return stem


def plan(
    existing: Sequence[Mapping[str, object]],
    discovered: Iterable[object],
    credentials: Iterable[Mapping[str, object]],
    config: Config,
    *,
    cursor: int = 0,
    banned: Iterable[str] = (),
    retired: Iterable[str] = (),
    aliases: Iterable[str] = (),
) -> dict:
    """Plan bounded creates and owned missing-operation updates.

    Identity is ``credential + upstream ID + provider + exact API base``. A
    same-named deployment on another credential is never considered present.
    Manual rows are never edited. ``cursor`` rotates the bounded work window so
    a catalogue larger than the per-run cap is eventually reconciled.
    """
    credential_row(credentials, config.credential)
    provider = _provider(config.provider)
    base = _base(config.api_base)
    if not isinstance(cursor, int) or cursor < 0:
        raise CatalogSyncError("catalogue cursor is invalid")
    unique_ids: set[str] = set()
    unidentified = 0
    for row in existing:
        info = row.get("model_info")
        identifier = info.get("id") if isinstance(info, Mapping) else None
        if isinstance(identifier, str) and identifier:
            unique_ids.add(identifier)
        else:
            unidentified += 1
    registry_count = len(unique_ids) + unidentified
    if registry_count > config.max_registry:
        raise CatalogSyncError("registry ceiling exceeded")

    cards = list(discovered)
    ids = model_ids(cards)
    modes = {}
    for card in cards:
        if isinstance(card, Mapping) and isinstance(card.get("id"), str):
            mode = card.get("mode")
            if isinstance(mode, str) and mode in {"chat", "embedding", "image_generation", "video_generation",
                        "audio_transcription", "audio_speech", "rerank"}:
                modes[card["id"].strip()] = mode
    if not ids:
        raise CatalogSyncError("model_list_empty")
    occupied = {str(row.get("model_name")) for row in existing if row.get("model_name")}
    occupied_modes: dict[str, set[str]] = {}
    for row in existing:
        name = row.get("model_name")
        info = row.get("model_info")
        if isinstance(name, str) and name:
            mode = info.get("mode") if isinstance(info, Mapping) else None
            occupied_modes.setdefault(name, set()).add(str(mode or "chat").lower())
    alias_sources = set(aliases) | set(retirements.derived_aliases([dict(row) for row in existing]))
    canonical_by_upstream: dict[str, str] = {}
    for row in existing:
        name = row.get("model_name")
        info = row.get("model_info")
        params = row.get("litellm_params")
        upstream = _upstream(row)
        if (
            isinstance(name, str)
            and upstream
            and isinstance(info, Mapping)
            and isinstance(params, Mapping)
            and info.get("model_group_alias") is not True
            and (info.get("mode") == modes[upstream] if upstream in modes
                 else info.get("mode") in (None, "chat"))
            and name == str(info.get("base_model") or name)
            and name not in alias_sources
            and name not in canonical_by_upstream
        ):
            canonical_by_upstream[upstream] = name
    by_identity: dict[tuple[str, str, str, str], Mapping[str, object]] = {}
    transport_base = _route_base(provider, base)
    for row in existing:
        params = row.get("litellm_params")
        if not isinstance(params, Mapping):
            continue
        key = (
            str(params.get("litellm_credential_name") or ""),
            _upstream(row),
            str(params.get("custom_llm_provider") or ""),
            str(params.get("api_base") or ""),
        )
        by_identity[key] = row

    ordered = ids[cursor:] + ids[:cursor] if ids else []
    missing = [
        upstream for upstream in ordered
        if (config.credential, upstream, provider, transport_base) not in by_identity
    ]
    banned_names, retired_names = set(banned), set(retired)
    eligible: list[tuple[str, str]] = []
    omitted: list[dict] = []
    for upstream in missing:
        public = _public_name(
            upstream, occupied, canonical_by_upstream,
            mode=modes.get(upstream), occupied_modes=occupied_modes,
        )
        identities = {upstream, public}
        reasons = []
        if identities & banned_names:
            reasons.append("operator_banned")
        if identities & retired_names:
            reasons.append("retired")
        if reasons:
            omitted.append({"upstream": upstream, "model": public, "reasons": reasons})
            continue
        occupied.add(public)
        eligible.append((upstream, public))
    updates: list[dict] = []
    conflicts: list[dict] = []
    seen_updates: set[str] = set()
    for row in existing:
        params = row.get("litellm_params")
        info = row.get("model_info")
        upstream = _upstream(row)
        if not isinstance(params, Mapping) or not isinstance(info, Mapping) or upstream not in modes:
            continue
        if (params.get("litellm_credential_name"), params.get("custom_llm_provider"),
                params.get("api_base")) != (config.credential, provider, transport_base):
            continue
        if info.get("mode") == modes[upstream]:
            continue
        if {upstream, str(row.get("model_name") or "")} & (banned_names | retired_names):
            continue
        identifier = info.get("id")
        group_conflict = any(
            sibling.get("model_name") == row.get("model_name")
            and isinstance(sibling_info := sibling.get("model_info"), Mapping)
            and (sibling_info.get("mode") or modes.get(_upstream(sibling)))
                not in (None, modes[upstream])
            for sibling in existing
        )
        if (info.get(OWNER_MARKER) != OWNER_VALUE or info.get("mode") is not None
                or not isinstance(identifier, str) or not identifier or group_conflict):
            conflicts.append({"upstream": upstream, "error": "operation_metadata_conflict"})
            continue
        if identifier not in seen_updates:
            updates.append({"action": "update", "upstream": upstream, "body": {
                "model_name": row.get("model_name"),
                "litellm_params": {key: params.get(key) for key in (
                    "model", "custom_llm_provider", "api_base", "litellm_credential_name")},
                "model_info": {"id": identifier, "mode": modes[upstream],
                               OWNER_MARKER: OWNER_VALUE,
                               "cliproxy_upstream_model": info.get("cliproxy_upstream_model")},
            }})
            seen_updates.add(identifier)
    actions: list[dict] = updates[:config.max_per_run]
    selected = eligible[:max(0, config.max_per_run - len(actions))]
    creates = 0
    for upstream, public in selected:
        info = {
            **({"mode": modes[upstream]} if upstream in modes else {}),
            "base_model": public,
            "litellm_provider": provider,
            OWNER_MARKER: OWNER_VALUE,
            "cliproxy_upstream_model": upstream,
        }
        body = {
            "model_name": public,
            "litellm_params": catalog.reasoning_effort_allowed(catalog.prompt_cache_drop({
                "model": _route_model(provider, upstream),
                "custom_llm_provider": provider,
                "api_base": transport_base,
                "litellm_credential_name": config.credential,
                "order": 1,
            }), info),
            "model_info": info,
        }
        actions.append({"action": "create", "upstream": upstream, "body": body})
        creates += 1

    if registry_count + creates > config.max_registry:
        raise CatalogSyncError("registry ceiling would be exceeded")
    next_cursor = (cursor + len(selected)) % len(ids) if ids else 0
    return {
        "actions": actions,
        "discovered": len(ids),
        "selected": len(actions),
        "next_cursor": next_cursor,
        "pending": max(0, len(eligible) + len(updates) - len(actions)),
        "created": creates,
        "conflicts": conflicts,
        "omitted": omitted,
    }


def _reconcile(
    client: GatewayClient,
    rows: Sequence[Mapping[str, object]],
    credentials: Iterable[Mapping[str, object]],
    config: Config,
    discovered: Iterable[object] | Callable[[], Iterable[object]],
    *,
    apply: bool = False,
    cursor: int = 0,
    targets: Iterable[str] | None = None,
    banned: Iterable[str] = (),
    retired: Iterable[str] = (),
    aliases: Iterable[str] = (),
) -> dict:
    """Preview or apply bounded operations and verify exact identity and requested mode."""
    credential_row(credentials, config.credential)
    items = list(discovered() if callable(discovered) else discovered)
    advertised_count = len(model_ids(items))
    if targets is not None:
        wanted = {target for target in targets if isinstance(target, str) and target}
        discovered_ids = set(model_ids(items))
        missing = sorted(wanted - discovered_ids)
        items = [
            item for item in items
            if (item if isinstance(item, str) else item.get("id")
                if isinstance(item, Mapping) else None) in wanted
        ]
        if missing:
            return {
                "actions": [],
                "discovered": len(discovered_ids),
                "selected": 0,
                "next_cursor": cursor,
                "pending": 0,
                "created": 0,
                "verified": [],
                "errors": [
                    {"upstream": identifier, "error": "target_not_discovered"}
                    for identifier in missing
                ],
                "applied": 0,
            }
    report = plan(rows, items, credentials, config, cursor=cursor,
                  banned=banned, retired=retired, aliases=aliases)
    report["advertised"] = advertised_count
    report["verified"] = []
    report["errors"] = list(report["conflicts"])
    if not apply:
        return report
    for action in report["actions"]:
        body = action["body"]
        updating = action["action"] == "update"
        identifier = body["model_info"].get("id")
        if updating:
            result = client.patch(f"/model/{quote(identifier, safe='')}/update",
                                  {"model_info": {"mode": body["model_info"]["mode"]}})
        else:
            result = client.post("/model/new", body)
        if not isinstance(result, dict) or result.get("error_status") is not None:
            status = result.get("error_status") if isinstance(result, dict) else None
            operation = action["action"]
            category = f"{operation}_{status}" if type(status) is int else f"{operation}_failed"
            report["errors"].append({"upstream": action["upstream"], "error": category})
            continue
        if not updating:
            result_info = result.get("model_info")
            identifier = result.get("model_id") or (result_info.get("id") if isinstance(result_info, dict) else None)
        if not isinstance(identifier, str) or not identifier:
            report["errors"].append({"upstream": action["upstream"], "error": "missing_id"})
            continue
        verified = False
        category = "deployment_readback_invalid"
        # Registry workers can briefly return the pre-create catalogue. Recheck
        # the returned ID once; never retry the create to repair readback lag.
        for _ in range(2):
            readback = client.get("/model/info")
            live = readback.get("data") if isinstance(readback, Mapping) else None
            if not isinstance(live, list):
                category = "deployment_readback_invalid"
                continue
            matches = [
                row for row in live
                if isinstance(row, Mapping)
                and isinstance(row.get("model_info"), Mapping)
                and row["model_info"].get("id") == identifier
            ]
            verified = len(matches) == 1 and _matches_body(matches[0], body)
            if verified:
                break
            category = "deployment_readback_mismatch"
        if verified:
            report["verified"].append(identifier)
        else:
            report["errors"].append({"upstream": action["upstream"],
                                     "deployment_id": identifier,
                                     "error": category})
    report["applied"] = len(report["verified"])
    return report


def sync_report(home: Path, report: Mapping[str, object]) -> dict:
    """Atomically persist a redacted catalogue report for scheduled runs."""
    home.mkdir(parents=True, exist_ok=True)
    path = home / "cliproxy-catalog-sync-report.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, sort_keys=True, ensure_ascii=False) + "\n")
    temporary.replace(path)
    return dict(report)


def sync(
    client: GatewayClient,
    home: Path,
    rows: Sequence[Mapping[str, object]],
    *,
    apply: bool = False,
    discover: Callable[[], Iterable[object]] | None = None,
    targets: Iterable[str] | None = None,
) -> dict:
    """Discover through the saved credential and reconcile a bounded catalogue."""
    try:
        banned = operator_bans.load(home / operator_bans.DEFAULT_FILENAME)
    except (OSError, ValueError):
        return sync_report(home, {"skipped": "operator_bans_unreadable"})
    try:
        retired = retirements.retired_now(home)
    except (OSError, ValueError):
        return sync_report(home, {"skipped": "retirements_unreadable"})
    try:
        selected = Config.from_env()
    except CatalogSyncError as error:
        return sync_report(home, {"skipped": _safe_error(str(error))})
    credentials_response = client.get("/credentials")
    credentials = (
        credentials_response.get("credentials")
        if isinstance(credentials_response, Mapping) else None
    )
    if not isinstance(credentials, list):
        return sync_report(home, {"skipped": "credentials_unavailable"})
    try:
        saved = credential_row(credentials, selected.credential)
        saved_provider, saved_base = _credential_transport(saved)
        transport = _transport_from_rows(rows, selected.credential)
        provider = saved_provider or selected.provider or (transport[0] if transport else "")
        base = saved_base or selected.api_base or (transport[1] if transport else "")
        selected = replace(selected, provider=provider, api_base=base)
        # Validate all routing inputs before invoking Docker or the proxy.
        _provider(selected.provider)
        _base(selected.api_base)
        aliases = retirements.current_aliases(client)
        if aliases is None:
            return sync_report(home, {"skipped": "router_settings_unavailable"})
        if discover is None:
            from .extra_catalogs import proxy_models

            discovered = proxy_models(selected.api_base, credential=selected.credential, include_cards=True)
        else:
            discovered = list(discover())
        report = _reconcile(
            client, rows, credentials, selected, discovered,
            apply=apply, targets=targets, banned=banned, retired=retired, aliases=aliases,
        )
    except CatalogSyncError as error:
        report = {"skipped": _safe_error(str(error))}
    except (ImportError, OSError, RuntimeError, ValueError):
        report = {"skipped": "discovery_failed"}
    return sync_report(home, report)


def _safe_error(error: str) -> str:
    """Map internal validation failures to stable external report categories."""
    if error in {
        "credential_missing_or_ambiguous", "model_list_empty", "registry ceiling exceeded",
        "registry ceiling would be exceeded", "CLIProxyAPI provider is not configured",
        "CLIProxyAPI transport is invalid", "CLIProxyAPI transport is not trusted",
    }:
        return error.replace(" ", "_")
    return "catalogue_validation_failed"


def _matches_body(row: Mapping[str, object], body: Mapping[str, object]) -> bool:
    """Verify the exact identity fields that make a route reachable."""
    params = row.get("litellm_params")
    expected = body.get("litellm_params")
    info = row.get("model_info")
    expected_info = body.get("model_info")
    if not all(isinstance(value, Mapping) for value in (params, expected, info, expected_info)):
        return False
    assert isinstance(params, Mapping)
    assert isinstance(expected, Mapping)
    assert isinstance(info, Mapping)
    assert isinstance(expected_info, Mapping)
    return (
        row.get("model_name") == body.get("model_name")
        and all(params.get(key) == expected.get(key)
                for key in ("model", "custom_llm_provider", "api_base",
                            "litellm_credential_name"))
        and all(info.get(key) == expected_info.get(key)
                for key in (OWNER_MARKER, "cliproxy_upstream_model"))
        and ("mode" not in expected_info or info.get("mode") == expected_info["mode"])
    )
