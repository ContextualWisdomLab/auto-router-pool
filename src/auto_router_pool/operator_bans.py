"""Exact-identity operator bans that survive automated recovery and refreshes."""
from __future__ import annotations

import json
from pathlib import Path


MARKER = "auto_pool_manual_block"
DEFAULT_FILENAME = "auto-pool-bans.json"
# Where each catalogue sync records the upstream id of a route it registered.
UPSTREAM_FIELDS = (
    "lmstudio_model_id", "cliproxy_upstream_model",
    "credential_auto_sync_model_id", "openrouter_stealth_id",
)


def load(path: Path) -> set[str]:
    """Load an optional exact-name ban list; malformed input raises."""
    if not path.exists():
        return set()
    value = json.loads(path.read_text())
    if isinstance(value, list):
        entries = value
    elif isinstance(value, dict) and set(value) == {"models"}:
        entries = value["models"]
    else:
        raise ValueError("operator ban list must be a JSON string list")
    if not isinstance(entries, list) or any(
        not isinstance(item, str) or not item.strip() or item != item.strip()
        for item in entries
    ):
        raise ValueError("operator ban list entries must be non-empty strings")
    return set(entries)


def upstream_banned(banned, upstream) -> bool:
    """Match an upstream id exactly, or its provider-qualified tail.

    A routing suffix is not an identity, so ``model`` never matches
    ``vendor/model-openrouter``; ban that id (or its tail) to exclude it.
    """
    if not banned or not isinstance(upstream, str):
        return False
    tail = upstream.rsplit("/", 1)[-1]
    return upstream in banned or tail in banned


def matching(rows: list[dict], banned: set[str]) -> list[dict]:
    """Return rows banned by exact public name or by their synced upstream id.

    The catalogue planners refuse a banned upstream id, so a route they
    registered before the ban has to match here or it would keep serving.
    """
    def banned_row(row):
        info = row.get("model_info") or {}
        if row.get("model_name") in banned or any(
            upstream_banned(banned, info.get(field)) for field in UPSTREAM_FIELDS
        ):
            return True
        # Only the credential planner folds a tag (``:free``) into its id.
        # Strip the tag from the whole id before matching, so a ban on
        # ``vendor/model`` catches ``vendor/model:free``; matching only the
        # stripped tail would miss the provider-qualified ban.
        uid = info.get("credential_auto_sync_model_id")
        if isinstance(uid, str) and upstream_banned(
            banned, uid.split(":", 1)[0]
        ):
            return True
        # A Cursor route stores ``upstream|public``; the public half is the
        # model name already checked above, the upstream half is an identity
        # a ban can name (``cursor-grok-4.6`` for public ``grok-4.6``).
        identity = info.get("cursor_chat_identity")
        return isinstance(identity, str) and upstream_banned(
            banned, identity.split("|", 1)[0]
        )

    return [row for row in rows if banned_row(row)]


def _held(row: dict) -> bool:
    info = row.get("model_info") or {}
    return bool(info.get("blocked") and info.get(MARKER))


def _readback(client, banned: set[str], expected: set[str]) -> tuple[list[dict], list[dict]]:
    """Read the registry back; return it and the matching rows not yet held.

    Blocked is not enough: recovery guards an upstream-only ban by the marker
    alone, so a matching row counts only when it is blocked and marked.
    """
    fresh = client.get("/model/info")
    read_rows = fresh.get("data") if isinstance(fresh, dict) else None
    if not isinstance(read_rows, list):
        raise ValueError("operator ban readback failed")
    held = {str((row.get("model_info") or {}).get("id")) for row in read_rows if _held(row)}
    if expected.difference(held):
        raise ValueError("operator ban readback failed")
    return read_rows, [row for row in matching(read_rows, banned) if not _held(row)]


def enforce(client, rows: list[dict], banned: set[str], *, apply: bool) -> list[dict]:
    """Block every matching deployment, preserving registrations and identity.

    A banned route registered after the snapshot gets the same block and mark
    in one more pass. If a matching row is still not held after that pass, the
    readback fails, and the run stops before any router write.

    A preview writes nothing and leaves the caller's rows untouched, but the
    rows it returns are the planning view: matching deployments read as
    blocked and marked there, so a preview plan excludes a banned model
    exactly as the applied run would, and a later apply on the caller's
    original rows still sends the real block call.
    """
    actions = []
    expected_deployments: set[str] = set()

    def ban(row: dict) -> None:
        info = row.get("model_info") or {}
        if apply:
            row["model_info"] = info
        deployment = info.get("id")
        if not deployment:
            raise ValueError(f"banned deployment missing id: {row.get('model_name')}")
        expected_deployments.add(str(deployment))
        if apply:
            # Set the marker first so that if the block fails, the deployment
            # is left marked-but-not-blocked (which recovery will not unblock,
            # since it checks blocked=True before deciding to unblock).
            result = client.patch(
                f"/model/{deployment}/update", {"model_info": {MARKER: True}}
            )
            if result.get("error_status") is not None:
                raise ValueError(f"failed to mark banned deployment {row.get('model_name')}")
        if apply and not info.get("blocked"):
            result = client.post("/model/block", {"model_id": deployment})
            if result.get("error_status") is not None:
                raise ValueError(f"failed to block banned deployment {row.get('model_name')}")
        # Keep the in-memory plan truthful only when we actually applied.
        if apply:
            info["blocked"] = True
            info[MARKER] = True
        actions.append({"model": row.get("model_name"), "deployment": deployment,
                        "action": "blocked" if apply else "would_block"})

    matched = matching(rows, banned)
    for row in matched:
        ban(row)
    if not apply:
        hit = {id(row) for row in matched}
        return [
            {**row, "model_info": {
                **(row.get("model_info") or {}), "blocked": True, MARKER: True,
            }} if id(row) in hit else row
            for row in rows
        ]
    read_rows, late = _readback(client, banned, expected_deployments)
    if late:
        # Registered after the snapshot: ban it now rather than leave it serving.
        for row in late:
            ban(row)
        read_rows, late = _readback(client, banned, expected_deployments)
        if late:
            raise ValueError("operator ban readback failed: new unmarked sibling")
    return read_rows
