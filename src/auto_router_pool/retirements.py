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
from pathlib import Path

LEDGER_FILE = "model-retirements.json"
DECLARED_FILE = "auto-pool-retirements.json"
LEGACY_FILE = "retired-commercial-models.json"
REPORT_FILE = "model-retirement-report.json"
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
OWNER_KEYS = ("auto_pool_catalog",)

_RETIRED_STAGES = frozenset({
    "retired", "shutdown", "shut", "decommissioned", "removed", "eol",
    "endoflife", "offline", "gone",
})
_DEPRECATED_STAGES = frozenset({"deprecated", "deprecating", "legacy", "sunset"})


def _first(mapping: dict, keys) -> object:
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
    stage = normalise_stage(_first(item, LIFECYCLE_KEYS))
    if stage:
        notice["stage"] = stage
    replacement = _first(item, REPLACEMENT_KEYS)
    if isinstance(replacement, str) and replacement.strip():
        notice["replacement"] = replacement.strip()
    return notice


def collect(discovered) -> list[dict]:
    """Notices from credential catalogue discovery records."""
    notices: list[dict] = []
    for record in discovered or []:
        if not isinstance(record, dict) or record.get("error"):
            continue
        provider = str(record.get("provider") or "").strip().lower()
        for item in record.get("notices") or []:
            if not isinstance(item, dict):
                continue
            model = str(item.get("model") or "").strip()
            if not model or len(model) > 256:
                continue
            notice = {"model": model, "source": provider or "credential"}
            for key in ("retires_at", "deprecated_at", "stage", "replacement"):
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
        for key in ("retires_at", "deprecated_at", "stage", "replacement", "source"):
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


def absorb(home: Path, discovered, now: str | None = None) -> dict:
    """Record the notices a catalogue discovery just published."""
    notices = collect(discovered)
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
        if stage == "active":
            continue
        record = {"model": model, "stage": stage}
        if entry.get("source"):
            record["source"] = entry["source"]
        if entry.get("replacement"):
            record["replacement"] = entry["replacement"]
        date = parse_date(entry.get("retires_at"))
        if date is not None:
            record["retires_at"] = date.isoformat()
            record["days_left"] = (date - day).days
            record["notice_due"] = 0 <= (date - day).days <= lead_days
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
    return {part for part in re.split(r"[^a-z]+", name.lower()) if part}


def _version_key(name: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", name))


def _registered_index(rows: list[dict]) -> tuple[dict, dict, set, set]:
    """Mode, credentials, router groups and pool members from the registry."""
    modes: dict[str, str] = {}
    creds: dict[str, set[str]] = {}
    routers: set[str] = set()
    pool: set[str] = set()
    for row in rows:
        name = str(row.get("model_name") or "")
        if not name:
            continue
        params = row.get("litellm_params") or {}
        config = params.get("complexity_router_config")
        if config:
            routers.add(name)
            for entries in (config.get("tiers") or {}).values():
                pool.update(entries)
            continue
        info = row.get("model_info") or {}
        modes.setdefault(name, str(info.get("mode") or "chat").lower())
        credential = params.get("litellm_credential_name")
        if isinstance(credential, str) and credential:
            creds.setdefault(name, set()).add(credential)
    return modes, creds, routers, pool


def suggest_replacement(name: str, rows: list[dict], retired: set[str]) -> dict | None:
    """A registered model to move to when the provider names no successor.

    Ranked by shared name tokens (so a family stays together), then by sharing
    the retired model's credential, then by being one the routers already use,
    then by the newest version. A retired model is never suggested.
    """
    modes, creds, routers, pool = _registered_index(rows)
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


def attach_replacements(report: dict, rows: list[dict], retired: set[str]) -> None:
    """Add the provider's successor, or a measured local stand-in."""
    registered = {str(row.get("model_name") or "") for row in rows}
    for bucket in ("scheduled", "expired"):
        for record in report.get(bucket) or []:
            if record.get("replacement"):
                record["replacement_registered"] = record["replacement"] in registered
                continue
            found = suggest_replacement(record["model"], rows, retired)
            if found:
                record["suggested_replacement"] = found


def _owned(info: dict) -> bool:
    """Whether this package created the deployment (so it may remove it)."""
    for key in OWNER_KEYS:
        if info.get(key):
            return True
    return any(
        str(key).endswith("_sync") and isinstance(value, str) and value
        for key, value in info.items()
    )


def retire_expired(client, rows: list[dict], names: set[str],
                   apply: bool = False) -> dict:
    """Delete auto-registered deployments of retired models, never manual ones.

    A manual route is the operator's decision; a retirement announcement is not
    permission to remove it. It is reported so the operator can act, and the
    router stops selecting it either way.
    """
    removed: list[dict] = []
    manual: list[dict] = []
    failed: list[dict] = []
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
        if not _owned(info):
            manual.append({"model": name, "deployment": identifier})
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
    return {"retired": removed, "manual_retained": manual, "failed": failed}


def sync(client, rows: list[dict], home: Path, apply: bool = False,
         today: datetime.date | None = None) -> dict:
    """Report the ledger and remove expired, auto-registered deployments."""
    result = report(home, today)
    names = retired_now(home, today)
    attach_replacements(result, rows, names)
    result.update(retire_expired(client, rows, names, apply=apply))
    result["retired_models"] = sorted(names)
    write_atomic(home / REPORT_FILE, result)
    return result
