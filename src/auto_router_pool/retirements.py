"""Dated retirement notices for models, and what to do when a date passes.

A model does not disappear from a catalogue: the provider announces a shutdown
date while the id keeps answering, then one day the route is gone. Treating
"retired" as an undated name list therefore kills a model the moment the notice
is recorded, and treating it as a probe failure keeps routing to a group until
its first live request fails.

So a retirement is a *notice with a date and a source*, kept in
``<home>/model-retirements.json``:

    {"models": {"gpt-4o": {"model": "gpt-4o", "retires_at": "2027-01-14",
                           "replacement": "gpt-5.1", "source": "azure-openai",
                           "first_seen": "2026-12-01T…", "last_seen": "…"}}}

Notices are collected from whatever a provider publishes in its own model list
(Azure/Foundry ``deprecation.inference`` + ``lifecycleStatus``, Anthropic
``lifecycle``/``deprecated_at``, an OpenAI-compatible ``shutdown_date`` or
``expires_at``), and from ``<home>/auto-pool-retirements.json`` for providers
that only publish a web page. A dated notice keeps the model routable until the
date; the date itself only stops new registrations and routing. Deleting the
deployments is a separate, applied step that never touches a manually written
route -- an announcement is not permission to remove an operator's work.

The legacy undated ``retired-commercial-models.json`` list is still honoured: a
name in it is retired now, because that file has no date to wait for.
"""
from __future__ import annotations

import datetime
import json
import os
import re
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

from . import contracts, jsonstore

LEDGER_FILE = "model-retirements.json"
DECLARED_FILE = "auto-pool-retirements.json"
LEGACY_FILE = "retired-commercial-models.json"
REPORT_FILE = "model-retirement-report.json"
LITELLM_CATALOG_URL = (
    "https://raw.githubusercontent.com/BerriAI/litellm/main/"
    "model_prices_and_context_window.json"
)
LITELLM_CATALOG_CACHE = "litellm-retirement-catalog.json"
CATALOG_MAX_BYTES = 64 * 1024 * 1024
# The alias decision outlives the deployment that justified it: a deleted
# model's mode cannot be re-read, so a failed alias write has to be retryable
# from what was decided before the delete.
REPLACEMENT_FILE = "auto-pool-retirement-replacements.json"
LEAD_DAYS = 30

# A *retirement* date stops inference. Azure names its inference shutdown
# ``deprecation.inference``; other catalogues use one of these keys.
RETIREMENT_DATE_KEYS = (
    "retirement_date", "retirementDate", "retire_at", "retireAt",
    "shutdown_date", "shutdownDate", "expiration_date", "expirationDate",
    "expires_at", "expiresAt", "end_of_life", "endOfLife", "eol_date",
)
# Dates that only mark the start of a notice period: the model still serves.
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
# Deployments this package created. Only the exact key/value pair grants
# permission to delete: another tool's ``inventory_sync`` is not this package's
# work, and a retirement announcement is not permission to remove it.
OWNER_MARKERS = (
    ("auto_pool_catalog", "auto_pool_catalog"),
    ("experientiallabs_sync", "experientiallabs-sync-v1"),
    ("cursor_chat_sync", "cursor-chat-base-sync-v1"),
    ("anthropic_api_sync", "anthropic-api-sync-v1"),
    ("lmstudio_sync", "lmstudio-sync-v1"),
    ("cliproxy_route_sync", "cliproxy-route-sync-v1"),
    # Existing deployments from the former model-specific sync remain owned.
    ("cliproxy_argon_sync", "cliproxy-argon-sync-v1"),
    ("credential_auto_sync", "credential-auto-sync-v1"),
)

_RETIRED_STAGES = frozenset({
    "retired", "shutdown", "shut", "decommissioned", "removed", "eol",
    "endoflife", "offline", "gone",
})
_DEPRECATED_STAGES = frozenset({"deprecated", "deprecating", "legacy", "sunset"})


def _first(mapping: dict, keys) -> object:
    """Return the first alias value that is neither missing nor an empty string or list."""
    for key in keys:
        value = mapping.get(key)
        if value not in (None, "", []):
            return value
    return None


def parse_date(value) -> datetime.date | None:
    """An ISO date or datetime, never a guess from prose."""
    if isinstance(value, datetime.datetime):
        return value.date()
    if isinstance(value, datetime.date):
        return value
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    try:
        return datetime.date.fromisoformat(text[:10])
    except ValueError:
        pass
    try:
        return datetime.datetime.fromisoformat(
            text.replace("Z", "+00:00")
        ).date()
    except ValueError:
        return None


def normalise_stage(value) -> str | None:
    """Map a provider's lifecycle word onto ``retired``/``deprecated``.

    ``active``, ``preview`` and ``generally available`` return ``None``: a
    notice is a claim that something is going away, so a healthy stage never
    clears one that is already recorded.
    """
    if not isinstance(value, str):
        return None
    clean = re.sub(r"[^a-z]", "", value.lower())
    if clean in _RETIRED_STAGES:
        return "retired"
    if clean in _DEPRECATED_STAGES:
        return "deprecated"
    return None


def notice_from_item(item: dict) -> dict:
    """Read the retirement fields of one provider model object.

    Returns an empty dict when the object says nothing about a lifecycle, so a
    normal catalogue row never creates a notice.
    """
    if not isinstance(item, dict):
        return {}
    retires = None
    deprecation = item.get("deprecation")
    if isinstance(deprecation, dict):
        retires = parse_date(deprecation.get("inference"))
    if retires is None:
        retires = parse_date(_first(item, RETIREMENT_DATE_KEYS))
    notice: dict = {}
    if retires:
        notice["retires_at"] = retires.isoformat()
    deprecated = parse_date(_first(item, DEPRECATION_DATE_KEYS))
    if deprecated:
        notice["deprecated_at"] = deprecated.isoformat()
        source = item.get("deprecation_source")
        if isinstance(source, str) and source.startswith(("https://", "http://")):
            notice["source_url"] = source
    stage = normalise_stage(_first(item, LIFECYCLE_KEYS))
    if stage:
        notice["stage"] = stage
    replacement = _first(item, REPLACEMENT_KEYS)
    if isinstance(replacement, str) and replacement.strip():
        notice["replacement"] = replacement.strip()
    return notice


def _catalogue_source(record: dict, *, trusted_source: str | None = None) -> str | None:
    """Trust lifecycle evidence only from a call-site-approved catalogue origin."""
    raw_provider = record.get("provider")
    provider = (raw_provider.strip().lower().replace("-", "_")
                if isinstance(raw_provider, str) else "")
    # LiteLLM's metadata is authoritative only when this function's caller
    # proves it came from the pinned official fetch, never from a record label.
    if provider == "litellm":
        return provider if trusted_source == LITELLM_CATALOG_URL else None
    if provider == "google_ai_studio":
        provider = "gemini"
    base = record.get("api_base")
    # Provider-confirmed discovery records may omit transport metadata.
    if base is None:
        return provider if provider in {"openai", "anthropic", "gemini", "azure", "azure_openai"} else None
    if not isinstance(base, str) or not base.strip():
        return None
    try:
        parsed = urllib.parse.urlparse(base)
        host = (parsed.hostname or "").lower().rstrip(".")
        port = parsed.port
    except (ValueError, UnicodeError):
        return None
    if (parsed.scheme.lower() != "https" or port not in (None, 443)
            or parsed.username is not None or parsed.password is not None):
        return None
    canonical = {
        "openai": {"api.openai.com"},
        "anthropic": {"api.anthropic.com"},
        "gemini": {"generativelanguage.googleapis.com"},
    }
    if provider in {"azure", "azure_openai"}:
        # Azure uses resource-scoped hosts; the suffix boundary prevents
        # attacker-controlled ``openai.azure.com.example`` lookalikes.
        if any(host.endswith("." + suffix) for suffix in
               ("openai.azure.com", "services.ai.azure.com")):
            return provider
        return None
    # A blank provider is acceptable only when the TLS origin independently
    # identifies a canonical provider; arbitrary endpoints still fail closed.
    if not provider:
        for candidate, hosts in canonical.items():
            if host in hosts:
                return candidate
        return None
    return provider if host in canonical.get(provider, set()) else None


def _same_authority(left: str, right: str) -> bool:
    """Compare URL authorities while treating an omitted HTTPS port as 443."""
    try:
        a, b = urllib.parse.urlparse(left), urllib.parse.urlparse(right)
        if a.scheme.lower() != b.scheme.lower() or a.username or a.password or b.username or b.password:
            return False
        a_port = a.port if a.port is not None else (443 if a.scheme.lower() == "https" else None)
        b_port = b.port if b.port is not None else (443 if b.scheme.lower() == "https" else None)
        return (
            (a.hostname or "").lower().rstrip(".") == (b.hostname or "").lower().rstrip(".")
            and a_port == b_port
        )
    except (ValueError, UnicodeError):
        return False


class _PinnedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject redirects that would make pinned catalogue data untrusted."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _same_authority(req.full_url, newurl):
            raise ValueError("LiteLLM catalogue redirected to another authority")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def collect(discovered, *, trusted_source: str | None = None) -> list[dict]:
    """Notices from credential catalogue discovery records."""
    notices: list[dict] = []
    for record in discovered or []:
        if not isinstance(record, dict) or record.get("error"):
            continue
        provider = _catalogue_source(record, trusted_source=trusted_source)
        if provider is None:
            continue
        for item in record.get("notices") or []:
            if not isinstance(item, dict):
                continue
            model = str(item.get("model") or "").strip()
            if not model or len(model) > 256:
                continue
            notice = {"model": model}
            if provider:
                notice["source"] = provider
            for key in ("retires_at", "deprecated_at", "stage", "replacement", "source_url"):
                value = item.get(key)
                if isinstance(value, str) and value.strip():
                    notice[key] = value.strip()
            usable = (
                notice.get("retires_at") or notice.get("deprecated_at")
                or notice.get("replacement") or normalise_stage(notice.get("stage"))
            )
            if usable:
                notices.append(notice)
    return notices


def load_declared(path: Path) -> list[dict]:
    """Operator-written notices, the bridge for a web-page-only provider.

    A malformed entry is an error, not a skipped line: an operator who wrote a
    retirement date should learn that it was not understood.
    """
    if not path.exists():
        return []
    payload = json.loads(path.read_text() or "{}")
    entries = payload.get("models", []) if isinstance(payload, dict) else payload
    if not isinstance(entries, list):
        raise ValueError("retirement declarations must be a list or {models: []}")
    out = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f"retirement entry must be an object: {entry!r}")
        model = str(entry.get("model") or "").strip()
        if not model:
            raise ValueError(f"retirement entry needs model: {entry!r}")
        notice = {"model": model, "source": str(entry.get("source") or "declaration")[:200]}
        date = parse_date(entry.get("retires_at") or entry.get("retirement_date"))
        if date:
            notice["retires_at"] = date.isoformat()
        stage = "retired" if entry.get("retired") is True else normalise_stage(entry.get("stage"))
        if stage:
            notice["stage"] = stage
        replacement = entry.get("replacement")
        if isinstance(replacement, str) and replacement.strip():
            notice["replacement"] = replacement.strip()
        if not (notice.get("retires_at") or notice.get("stage")):
            raise ValueError(f"retirement entry needs retires_at or stage: {entry!r}")
        out.append(notice)
    return out


def load_ledger(path: Path) -> dict:
    """Read and validate retirement records, returning an empty model ledger when absent."""
    if not path.exists():
        return {"models": {}}
    payload = json.loads(path.read_text() or "{}")
    if not isinstance(payload, dict) or not isinstance(payload.get("models", {}), dict):
        raise ValueError("retirement ledger is invalid")
    models = payload.get("models") or {}
    for model, entry in models.items():
        if not isinstance(entry, dict):
            raise ValueError(f"retirement ledger entry is invalid: {model}")
    return {"models": models, "updated_at": payload.get("updated_at")}


def write_atomic(path: Path, payload) -> None:
    """Write sorted JSON through a temporary sibling and replace the destination atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".")
    try:
        with os.fdopen(descriptor, "w") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def merge(entries: dict, notices: list[dict], now: str) -> int:
    """Fold notices into the ledger, keeping first sighting and provenance."""
    added = 0
    for notice in notices:
        model = str(notice.get("model") or "").strip()
        if not model:
            continue
        entry = entries.get(model)
        if entry is None:
            entry = {"model": model, "first_seen": now}
            entries[model] = entry
            added += 1
        entry["last_seen"] = now
        for key in ("retires_at", "deprecated_at", "stage", "replacement", "source", "source_url"):
            value = notice.get(key)
            if not isinstance(value, str) or not value.strip():
                continue
            if key == "stage":
                stage = normalise_stage(value)
                if stage is None:
                    continue
                value = stage
            entry[key] = value.strip()
    return added


def absorb(home: Path, discovered, now: str | None = None,
           *, trusted_source: str | None = None) -> dict:
    """Record notices from a discovery with explicitly bound provenance."""
    notices = collect(discovered, trusted_source=trusted_source)
    if not notices:
        return {"recorded": 0, "added": 0, "tracked": len(load_ledger(home / LEDGER_FILE)["models"])}
    stamp = now or datetime.datetime.now(datetime.timezone.utc).isoformat()
    ledger = load_ledger(home / LEDGER_FILE)
    added = merge(ledger["models"], notices, stamp)
    ledger["updated_at"] = stamp
    write_atomic(home / LEDGER_FILE, ledger)
    return {"recorded": len(notices), "added": added, "tracked": len(ledger["models"])}


def merged_entries(home: Path) -> dict[str, dict]:
    """Ledger notices with the operator's declarations layered on top."""
    entries = dict(load_ledger(home / LEDGER_FILE)["models"])
    for notice in load_declared(home / DECLARED_FILE):
        model = notice["model"]
        entry = entries.setdefault(model, {"model": model, "first_seen": None})
        entry.update({key: value for key, value in notice.items() if key != "model"})
    return entries


def effective_stage(entry: dict, today: datetime.date) -> str:
    """``retired`` | ``scheduled`` | ``deprecated`` | ``active`` for one entry."""
    if entry.get("stage") == "retired":
        return "retired"
    retires = parse_date(entry.get("retires_at"))
    if retires is not None:
        return "retired" if retires <= today else "scheduled"
    if entry.get("stage") == "deprecated":
        return "deprecated"
    return "active"


def today_utc() -> datetime.date:
    """Return today's calendar date in UTC for lifecycle comparisons."""
    return datetime.datetime.now(datetime.timezone.utc).date()


def report(home: Path, today: datetime.date | None = None,
           lead_days: int = LEAD_DAYS) -> dict:
    """Every dated notice, bucketed by what the operator has to do now."""
    day = today or today_utc()
    scheduled: list[dict] = []
    expired: list[dict] = []
    deprecated: list[dict] = []
    for model, entry in sorted(merged_entries(home).items()):
        stage = effective_stage(entry, day)
        deprecated_date = parse_date(entry.get("deprecated_at"))
        if stage == "active" and deprecated_date is None:
            continue
        if stage == "active":
            stage = "deprecated"
        record: dict = {"model": model, "stage": stage}
        if entry.get("source"):
            record["source"] = entry["source"]
        if entry.get("replacement"):
            record["replacement"] = entry["replacement"]
        if entry.get("source_url"):
            record["source_url"] = entry["source_url"]
        date = parse_date(entry.get("retires_at"))
        if date is not None:
            record["retires_at"] = date.isoformat()
            record["days_left"] = (date - day).days
            record["notice_due"] = 0 <= (date - day).days <= lead_days
        if deprecated_date is not None:
            record["deprecated_at"] = deprecated_date.isoformat()
        if stage == "retired":
            expired.append(record)
        elif stage == "scheduled":
            scheduled.append(record)
        else:
            deprecated.append(record)
    # Soonest first: a report is read to act on the next date, not to browse.
    for bucket in (scheduled, expired, deprecated):
        bucket.sort(key=lambda record: (record.get("retires_at") or "", record["model"]))
    return {
        "checked_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "today": day.isoformat(),
        "lead_days": lead_days,
        "scheduled": scheduled,
        "notice_due": [record for record in scheduled if record["notice_due"]],
        "expired": expired,
        "deprecated": deprecated,
    }


def retired_now(home: Path, today: datetime.date | None = None) -> set[str]:
    """Model ids that must not be registered or routed any more.

    Includes the legacy undated list, whose names mean "retired already".
    """
    day = today or today_utc()
    names: set[str] = set()
    legacy = home / LEGACY_FILE
    if legacy.exists():
        payload = json.loads(legacy.read_text() or "[]")
        if not isinstance(payload, list) or any(
            not isinstance(item, str) or not item for item in payload
        ):
            raise ValueError(f"{LEGACY_FILE} is invalid")
        names.update(payload)
    for model, entry in merged_entries(home).items():
        if effective_stage(entry, day) == "retired":
            names.add(model)
    return names


def _tokens(name: str) -> set[str]:
    # Family words only: a version number in the name is not a family signal.
    """Extract lowercase alphabetic family tokens while excluding version numbers."""
    return {part for part in re.split(r"[^a-z]+", name.lower()) if part}


def _version_key(name: str) -> tuple[int, ...]:
    """Extract numeric version components in their order of appearance in the name."""
    return tuple(int(part) for part in re.findall(r"\d+", name))


def _is_alias_row(name: str, params: dict, info: dict, shared: bool) -> bool:
    """Whether this row is a redirect rather than the deployment itself.

    LiteLLM repeats the target deployment under every alias name, so a shared id
    says only that *some* name is a redirect. The deployment declares its own
    name in ``model_info.key`` and in the upstream route, and that is the name a
    replacement may point at; the rest are redirects. When nothing declares a
    name, a shared id cannot be attributed, so every row is treated as a
    redirect -- as before -- rather than double-counting one deployment.
    """
    if not shared:
        return False
    route = str(params.get("model") or "")
    own = {str(info.get("key") or ""), route.rsplit("/", 1)[-1]} - {""}
    if not own:
        return True
    return name not in own


def _registered_index(rows: list[dict]) -> tuple[dict, dict, set, set, set]:
    """Mode, credentials, routers, pool members and live groups."""
    modes: dict[str, str] = {}
    creds: dict[str, set[str]] = {}
    routers: set[str] = set()
    pool: set[str] = set()
    alive: set[str] = set()
    id_names: dict[str, set[str]] = {}
    for row in rows:
        identifier = (row.get("model_info") or {}).get("id")
        if identifier:
            id_names.setdefault(identifier, set()).add(str(row.get("model_name") or ""))
    for row in rows:
        name = str(row.get("model_name") or "")
        if not name:
            continue
        params = row.get("litellm_params") or {}
        info = row.get("model_info") or {}
        config = params.get("complexity_router_config")
        if config:
            routers.add(name)
            for entries in (config.get("tiers") or {}).values():
                pool.update(entries)
            continue
        identifier = info.get("id")
        if not identifier:
            continue
        shared = len(id_names.get(identifier, ())) > 1
        if _is_alias_row(name, params, info, shared):
            # An alias has no deployment of its own; its name is a redirect.
            continue
        if not info.get("blocked"):
            alive.add(name)
        modes.setdefault(name, str(info.get("mode") or "chat").lower())
        credential = params.get("litellm_credential_name")
        if isinstance(credential, str) and credential:
            creds.setdefault(name, set()).add(credential)
    return modes, creds, routers, pool, alive


def suggest_replacement(name: str, rows: list[dict], retired: set[str]) -> dict | None:
    """A registered model to move to when the provider names no successor.

    Ranked by shared name tokens (so a family stays together), then by sharing
    the retired model's credential, then by being one the routers already use,
    then by the newest version. A retired model is never suggested.
    """
    modes, creds, routers, pool, alive = _registered_index(rows)
    mode = modes.get(name)
    if mode is None:
        return None
    wanted = _tokens(name)
    credentials = creds.get(name, set())
    best = None
    for candidate, candidate_mode in modes.items():
        if (
            candidate == name or candidate in retired or candidate in routers
            or candidate.startswith("__") or candidate_mode != mode
            # A group whose every deployment is blocked answers nothing; an
            # alias onto it would fail the call it was created to preserve.
            or candidate not in alive
        ):
            continue
        key = (
            len(wanted & _tokens(candidate)),
            bool(creds.get(candidate, set()) & credentials),
            candidate in pool,
            _version_key(candidate),
            candidate,
        )
        if best is None or key > best[0]:
            best = (key, candidate)
    if best is None:
        return None
    shared, same_credential, in_pool, _, candidate = best[0]
    reason = (
        "same_credential" if same_credential
        else "pool_member" if in_pool else "same_mode"
    )
    return {"model": candidate, "reason": reason}


def load_replacements(home: Path) -> dict[str, str]:
    """Saved ``retired name -> replacement`` decisions from earlier runs."""
    path = home / REPLACEMENT_FILE
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text() or "{}")
    except ValueError:
        return {}
    if not isinstance(payload, dict):
        return {}
    return {
        name: target
        for name, target in payload.items()
        if isinstance(name, str) and name and isinstance(target, str) and target
    }


def save_replacements(home: Path, decisions: dict[str, str]) -> None:
    """Atomically persist the sorted retired-model replacement decisions."""
    write_atomic(home / REPLACEMENT_FILE, dict(sorted(decisions.items())))


def attach_replacements(report: dict, rows: list[dict], retired: set[str]) -> None:
    """Add the provider's successor, or a measured local stand-in."""
    # Provisional, not merely present: a successor whose deployments are all
    # blocked would turn a working name into a failing one.
    _, _, _, _, registered = _registered_index(rows)
    for bucket in ("scheduled", "expired"):
        for record in report.get(bucket) or []:
            if record.get("replacement"):
                record["replacement_registered"] = record["replacement"] in registered
            found = suggest_replacement(record["model"], rows, retired)
            if found and found["model"] != record.get("replacement"):
                record["suggested_replacement"] = found


def derived_aliases(rows: list[dict]) -> dict[str, str]:
    """Alias names inferred from the registry when the alias map is unreadable.

    LiteLLM repeats a target's deployment under each alias name and the target
    is the name the deployment declares for itself, so redirects can still be
    identified without ``/router/settings``. The target is not recovered -- the
    value is empty -- which is enough to keep a redirect out of probes and
    tiers, the two things an unreadable map used to leak into.
    """
    id_names: dict[str, set[str]] = {}
    params_by_name: dict[str, dict] = {}
    info_by_name: dict[str, dict] = {}
    for row in rows:
        name = str(row.get("model_name") or "")
        identifier = (row.get("model_info") or {}).get("id")
        if not name or not identifier:
            continue
        id_names.setdefault(identifier, set()).add(name)
        params_by_name.setdefault(name, row.get("litellm_params") or {})
        info_by_name.setdefault(name, row.get("model_info") or {})
    aliases: dict[str, str] = {}
    for names in id_names.values():
        if len(names) < 2:
            continue
        for name in names:
            if _is_alias_row(name, params_by_name[name], info_by_name[name], True):
                aliases[name] = ""
    return aliases


def current_aliases(client) -> dict | None:
    """The alias map already on the proxy, or ``None`` when unreadable.

    ``None`` must block the write: an empty map would replace unrelated
    aliases that were never ours to remove.
    """
    state = client.get("/router/settings")
    if state.get("error_status") is not None:
        return None
    values = state.get("current_values") or state
    aliases = values.get("model_group_alias")
    if aliases is None:
        return {}
    return aliases if isinstance(aliases, dict) else None


def _successor(record: dict, saved: dict | None = None) -> str | None:
    """The provider's registered successor, else the local stand-in.

    ``saved`` is the decision recorded before the deployment was deleted. A
    retired model's mode can only be read while a deployment of it still exists,
    so the decision has to outlive the deletion for a retried alias write.
    """
    if record.get("replacement_registered"):
        return record["replacement"]
    suggestion = record.get("suggested_replacement") or {}
    if suggestion.get("model"):
        return suggestion["model"]
    return (saved or {}).get(str(record.get("model") or ""))


def retirement_replacements(retirement_report: dict) -> dict[str, str]:
    """Build ``retired model -> replacement`` from the report's expired entries.

    Uses the provider's declared ``replacement`` first, then falls back to the
    locally suggested replacement. A replacement is only included when it names
    a real group, never a guess.
    """
    replacements: dict[str, str] = {}
    for record in retirement_report.get("expired", []):
        model = str(record.get("model") or "").strip()
        if not model:
            continue
        # P7: only use the provider's declared replacement when it is registered;
        # otherwise fall back to the locally suggested replacement.
        replacement = None
        if record.get("replacement_registered") is True:
            replacement = record.get("replacement")
        if not replacement:
            suggestion = record.get("suggested_replacement") or {}
            replacement = suggestion.get("model")
        if isinstance(replacement, str) and replacement.strip():
            replacements[model] = replacement.strip()
    return replacements


def _window(info: dict) -> int | None:
    """A deployment's stated input window, or ``None`` when it states none."""
    value = info.get("max_input_tokens")
    return value if type(value) is int and value > 0 else None


def _chain_compatible(source: str, target: str, rows: list[dict],
                      alias_names: set[str], removed: set[str]) -> bool:
    """Whether ``target`` still serves the contract ``source`` served.

    A successor recorded for an intermediate hop was judged against that hop,
    not against ``source``. Compatibility is shown only from ``source``'s own
    rows -- alias projections repeat another group's deployment -- so a source
    with no row left cannot show it. The target's serving deployments must give
    every operation and output family the source gave, tool calls and reasoning
    when the source took them, and an input window at least as large.
    """
    served = [
        contracts.deployment(row) for row in rows
        if str(row.get("model_name") or "") == source and source not in alias_names
    ]
    if not served or any(
        item.get("conflict")
        for record in served for item in record["operations"].values()
    ):
        return False
    operations = {
        (operation, item["output"])
        for record in served for operation, item in record["operations"].items()
    }
    if not operations:
        return False
    tools = any(
        record["tools"] == contracts.SUPPORTED
        or record["tool_evidence"] == contracts.ADVERTISED
        for record in served
    )
    reasoning = any(record["reasoning"] == contracts.SUPPORTED for record in served)
    target_rows = [
        row for row in rows
        if str(row.get("model_name") or "") == target
        and (row.get("model_info") or {}).get("id") not in removed
        and not (row.get("model_info") or {}).get("blocked")
    ]
    evidence = [contracts.deployment(row) for row in target_rows]
    for operation, output in operations:
        contract = (
            contracts.text(tools=tools, operation=operation, reasoning=reasoning)
            if output == contracts.TEXT else contracts.media(output, operation)
        )
        if not contracts.admitted(contract, {"deployments": evidence}):
            return False
    windows = [
        _window(row.get("model_info") or {}) for row in rows
        if str(row.get("model_name") or "") == source
    ]
    needed = max((window for window in windows if window), default=None)
    if needed is not None and any(
        (_window(row.get("model_info") or {}) or 0) < needed for row in target_rows
    ):
        return False
    return True


def redirect_plan(
    report: dict,
    rows: list[dict],
    retired: set[str],
    removed_ids: set[str] | None = None,
    existing: dict | None = None,
    saved: dict | None = None,
) -> dict:
    """Alias an expired group name onto a live replacement group.

    A call to the retired name is rewritten by LiteLLM before dispatch, so a
    client that pins ``gpt-4`` keeps working after its deployments are gone.
    The alias is only written when the retired name has no deployment left: a
    surviving manual route is the operator's answer and must win. An alias is
    dropped once its source is serving again or its target is not live.
    """
    removed = set(removed_ids or ())
    alias_names = set((existing or {}).keys())
    id_names: dict[str, set[str]] = {}
    for row in rows:
        identifier = (row.get("model_info") or {}).get("id")
        if identifier:
            id_names.setdefault(identifier, set()).add(str(row.get("model_name") or ""))
    surviving: set[str] = set()
    # ``alive`` is what an alias may point at: a group that still has a
    # deployment which is neither removed nor blocked. Only alias rows are
    # excluded by name -- a manual deployment that happens to share an id with
    # one is still a route the operator kept.
    alive: set[str] = set()
    for row in rows:
        name = str(row.get("model_name") or "")
        info = row.get("model_info") or {}
        if name in alias_names:
            continue
        if info.get("id") and info["id"] not in removed:
            surviving.add(name)
            if not info.get("blocked"):
                alive.add(name)

    by_model = {record["model"]: record for record in report.get("expired") or []}
    registered = {
        str(row.get("model_name") or "")
        for row in rows
        if (row.get("model_info") or {}).get("id")
        and (row.get("model_info") or {}).get("id") not in removed
        and str(row.get("model_name") or "") not in alias_names
    }
    known = {
        str(row.get("model_name") or "")
        for row in rows
        if str(row.get("model_name") or "") not in alias_names
        and isinstance(identifier := (row.get("model_info") or {}).get("id"), str)
        and len(id_names.get(identifier, ())) == 1
    }

    def resolve(name: str) -> str | None:
        """Follow recorded successor links to a live non-retired group, rejecting cycles."""
        seen = {name}
        target = _successor(by_model.get(name) or {"model": name}, saved)
        hops = 1
        while target:
            if target in seen:
                return None
            seen.add(target)
            if target not in retired and target in alive:
                # Past the first hop the successor was chosen for another
                # model: without contract evidence for ``name`` it stays
                # ``no_replacement`` rather than a guessed alias.
                if hops > 1 and not _chain_compatible(
                    name, target, rows, alias_names, removed,
                ):
                    return None
                return target
            # A saved decision outlives the roster it came from: the group it
            # names can be blocked or gone by the time the alias write is
            # retried. Follow its own saved successor rather than writing an
            # alias onto a dead group.
            # The chain is followed through the same saved decisions: the first
            # hop's recorded successor may itself have been recorded before its
            # deployment was deleted.
            target = _successor(by_model.get(target) or {"model": target}, saved)
            hops += 1
        return None

    aliases = {
        str(source): str(target)
        for source, target in (existing or {}).items()
        if isinstance(source, str) and isinstance(target, str)
    }
    actions: list[dict] = []

    # Stale aliases: only ones for a retired name are ours to judge. An
    # unrelated operator alias is left alone even if its target is unusual.
    for source in sorted(aliases):
        target = aliases[source]
        if source not in retired:
            continue
        if source in surviving or target in retired or target not in registered:
            actions.append({"from": source, "to": target, "action": "would_clear"})
            del aliases[source]

    # A saved decision outlives the record it came from: the deployment may be
    # long deleted while its alias write is still owed.
    for name in sorted(set(by_model) | set(saved or {})):
        record = by_model.get(name) or {"model": name}
        # A group deleted before this feature existed is still known by its
        # provider successor; a name the proxy never carried is not aliased on
        # a guess alone.
        if name in surviving or (
            name not in known and not record.get("replacement_registered")
            and name not in (saved or {})
        ):
            continue
        target = resolve(name)
        if not target:
            if name in aliases:
                continue
            actions.append({"from": name, "action": "no_replacement"})
            continue
        if aliases.get(name) == target:
            continue
        aliases[name] = target
        actions.append({"from": name, "to": target, "action": "would_alias"})

    return {"aliases": aliases, "actions": actions}


def apply_redirects(client, aliases: dict, actions: list[dict], apply: bool) -> None:
    """Write the alias map and verify it was read back unchanged."""
    if apply and actions:
        written = client.post(
            "/config/update", {"router_settings": {"model_group_alias": aliases}}
        )
        status = written.get("error_status")
        if status is not None:
            for action in actions:
                action.update(action="failed", detail=f"error_{status}")
            return
        state = client.get("/router/settings")
        if state.get("error_status") is not None:
            for action in actions:
                action.update(action="failed", detail="readback_failed")
            return
        values = state.get("current_values") or state
        actual = values.get("model_group_alias") or {}
        if actual != aliases:
            for action in actions:
                action.update(action="failed", detail="readback_mismatch")
            return
    for action in actions:
        if action["action"] == "would_alias":
            action["action"] = "aliased" if apply else "would_alias"
        elif action["action"] == "would_clear":
            action["action"] = "cleared" if apply else "would_clear"


def _owned(info: dict) -> bool:
    """Whether this package created the deployment (so it may remove it)."""
    return any(info.get(key) == marker for key, marker in OWNER_MARKERS)


def _router_groups(rows: list[dict]) -> set[str]:
    """Model groups a managed complexity router still offers as a tier entry."""
    groups: set[str] = set()
    for row in rows:
        config = (row.get("litellm_params") or {}).get("complexity_router_config") or {}
        for entries in (config.get("tiers") or {}).values():
            groups.update(str(entry) for entry in entries or ())
    return groups


def retire_expired(client, rows: list[dict], names: set[str],
                   apply: bool = False, aliases: set[str] | None = None) -> dict:
    """Delete auto-registered deployments of retired models, never manual ones.

    A manual route is the operator's decision; a retirement announcement is not
    permission to remove it. It is reported so the operator can act, and the
    router stops selecting it either way.
    """
    removed: list[dict] = []
    manual: list[dict] = []
    failed: list[dict] = []
    retained: list[dict] = []
    routed = _router_groups(rows)
    id_names: dict[str, set[str]] = {}
    for row in rows:
        name = str(row.get("model_name") or "")
        # An alias row repeats its target's id under the retired name, so it
        # cannot be what makes an id look duplicated.
        if aliases and name in aliases:
            continue
        identifier = (row.get("model_info") or {}).get("id")
        if identifier:
            id_names.setdefault(identifier, set()).add(name)
    for row in rows:
        name = str(row.get("model_name") or "")
        params = row.get("litellm_params") or {}
        info = row.get("model_info") or {}
        route = str(params.get("model") or "")
        tail = route.split("/", 1)[1] if "/" in route else route
        if name not in names and tail not in names:
            continue
        identifier = info.get("id")
        if not isinstance(identifier, str) or not identifier:
            continue
        # LiteLLM repeats an aliased deployment under the alias name. Deleting
        # through that name would remove the successor's deployment instead.
        if (aliases and name in aliases) or len(id_names.get(identifier, ())) > 1:
            continue
        if not _owned(info):
            manual.append({"model": name, "deployment": identifier})
            continue
        # Deleting a group a router tier still names leaves the router pointing
        # at a deployment that no longer exists; the tier refresh has to drop it
        # first, so keep the deployment and say why.
        if name in routed or tail in routed:
            retained.append({
                "model": name, "deployment": identifier,
                "detail": "router_tier_reference",
            })
            continue
        if apply:
            result = client.post("/model/delete", {"id": identifier})
            status = result.get("error_status")
            if status is not None:
                failed.append({
                    "model": name, "deployment": identifier,
                    "detail": f"error_{status}",
                })
                continue
        removed.append({
            "model": name, "deployment": identifier,
            "action": "deleted" if apply else "would_delete",
        })
    return {
        "retired": removed, "manual_retained": manual,
        "retained": retained, "failed": failed,
    }


def litellm_catalog_notices(home: Path, *, refresh: bool = False, fetcher=None,
                            now: float | None = None) -> dict:
    """Read LiteLLM's dated deprecation metadata and record it as non-terminal."""
    path = home / LITELLM_CATALOG_CACHE
    stamp = time.time() if now is None else now
    cached = jsonstore.read(path, {}) or {}
    fetched_at = None
    try:
        if isinstance(cached, dict) and cached.get("source") == LITELLM_CATALOG_URL:
            fetched_at = datetime.datetime.fromisoformat(
                str(cached["fetched_at"]).replace("Z", "+00:00")
            ).timestamp()
    except (KeyError, TypeError, ValueError):
        pass
    if not refresh and fetched_at is not None and 0 <= stamp - fetched_at < 86400:
        payload = cached.get("catalog")
        source_action = "cached"
    else:
        try:
            if fetcher:
                payload = fetcher(LITELLM_CATALOG_URL)
            else:
                request = urllib.request.Request(
                    LITELLM_CATALOG_URL,
                    headers={"Accept": "application/json", "User-Agent": "auto-router-pool"},
                )
                opener = urllib.request.build_opener(_PinnedRedirectHandler)
                with opener.open(request, timeout=45) as response:
                    raw = response.read(CATALOG_MAX_BYTES + 1)
                if len(raw) > CATALOG_MAX_BYTES:
                    raise ValueError("LiteLLM catalogue exceeds 64 MiB")
                payload = json.loads(raw)
            if not isinstance(payload, dict) or not payload:
                raise ValueError("LiteLLM catalogue is empty or malformed")
            fetched_at = stamp
            source_action = "refreshed"
            jsonstore.write_atomic(path, {
                "source": LITELLM_CATALOG_URL,
                "fetched_at": datetime.datetime.fromtimestamp(
                    fetched_at, datetime.timezone.utc
                ).isoformat(),
                "catalog": payload,
            })
        except Exception as error:
            return {"error": str(error)[:200], "source": LITELLM_CATALOG_URL}
    if not isinstance(payload, dict):
        return {"error": "LiteLLM catalogue cache is malformed", "source": LITELLM_CATALOG_URL}
    notices = []
    for model_id, item in payload.items():
        if not isinstance(item, dict) or not item.get("deprecation_date"):
            continue
        notice = notice_from_item({
            **item,
            "id": model_id,
            "deprecated_at": item.get("deprecation_date"),
            "deprecation_source": item.get("deprecation_source"),
            "lifecycle": "deprecated",
        })
        if notice.get("deprecated_at"):
            notices.append({"model": str(model_id), **notice})
    return {
        "source": LITELLM_CATALOG_URL,
        "source_action": source_action,
        "catalog_models": len(payload),
        "deprecation_notices": len(notices),
        "notices": notices,
    }


def sync(client, rows: list[dict], home: Path, apply: bool = False,
         today: datetime.date | None = None) -> dict:
    """Report LiteLLM deprecation notices and remove expired, owned deployments."""
    catalogue = litellm_catalog_notices(home)
    if catalogue.get("error"):
        raise ValueError("LiteLLM retirement catalogue unavailable: " + catalogue["error"])
    absorbed = absorb(home, [{
        "provider": "litellm",
        "notices": catalogue["notices"],
    }], trusted_source=LITELLM_CATALOG_URL)
    result = report(home, today)
    result["litellm_catalog"] = {
        key: value for key, value in catalogue.items() if key != "notices"
    }
    result["litellm_notices"] = absorbed
    names = retired_now(home, today)
    attach_replacements(result, rows, names)
    # A name retired by the undated legacy list has no notice record to carry a
    # successor, so give it one while its deployments are still readable.
    noticed = {record["model"] for record in result["expired"]}
    for name in sorted(names - noticed):
        if not any(str(row.get("model_name") or "") == name for row in rows):
            continue
        found = suggest_replacement(name, rows, names)
        if found:
            result["expired"].append({
                "model": name, "stage": "retired", "suggested_replacement": found,
            })
    result["expired"].sort(
        key=lambda record: (record.get("retires_at") or "9999", record["model"])
    )
    # Record every alias decision *before* anything is deleted. The decision
    # comes from the deployment that still exists right now; once it is gone
    # ``suggest_replacement`` has no mode to match, and a failed alias write
    # would stay failed forever.
    decisions = load_replacements(home)
    for record in result["expired"]:
        target = _successor(record)
        if target and target != record["model"]:
            decisions[record["model"]] = target
    save_replacements(home, decisions)

    existing = current_aliases(client)
    aliases = set(existing or {})
    result.update(retire_expired(client, rows, names, apply=apply, aliases=aliases))
    removed = {record["deployment"] for record in result["retired"]}
    if existing is None:
        result["redirects"] = [{"action": "skipped",
                                "detail": "router_settings_unavailable"}]
    else:
        plan = redirect_plan(
            result, rows, names, removed_ids=removed, existing=existing,
            saved=decisions,
        )
        apply_redirects(client, plan["aliases"], plan["actions"], apply)
        result["redirects"] = plan["actions"]
        if apply:
            # A written alias is the recovery state now; keep only the decisions
            # that still have a write to retry.
            aliased = {
                action["from"] for action in plan["actions"]
                if action.get("action") == "aliased"
            }
            if aliased:
                remaining = {k: v for k, v in decisions.items() if k not in aliased}
                # A hop another pending chain points at has to outlive its own
                # successful write: dropping ``b -> c`` because ``b`` is now
                # aliased would leave ``a -> b`` resolving to a name whose
                # deployment is already deleted.
                # Every hop reachable from a pending chain, not just one: an
                # ``a -> b -> c -> d`` chain whose ``a`` was skipped keeps its
                # tail, because ``a`` still resolves through ``b`` and ``c``.
                kept: dict[str, str] = {}
                pending = list(remaining.values())
                while pending:
                    hop = pending.pop()
                    if hop in kept or hop not in decisions:
                        continue
                    kept[hop] = decisions[hop]
                    pending.append(decisions[hop])
                save_replacements(home, {**remaining, **kept})
    result["retired_models"] = sorted(names)
    write_atomic(home / REPORT_FILE, result)
    return result
