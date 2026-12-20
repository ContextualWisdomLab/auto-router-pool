"""Exact-identity operator bans that survive automated recovery and refreshes."""
from __future__ import annotations

import json
from pathlib import Path

MARKER = "auto_pool_manual_block"
DEFAULT_FILENAME = "auto-pool-bans.json"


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


def matching(rows: list[dict], banned: set[str]) -> list[dict]:
    """Return only rows whose exact public model name is operator-banned."""
    return [row for row in rows if row.get("model_name") in banned]


def enforce(client, rows: list[dict], banned: set[str], *, apply: bool) -> list[dict]:
    """Block every matching deployment, preserving registrations and identity."""
    actions = []
    expected_deployments: set[str] = set()
    for row in matching(rows, banned):
        info = row.setdefault("model_info", {})
        deployment = info.get("id")
        if not deployment:
            raise ValueError(f"banned deployment missing id: {row.get('model_name')}")
        expected_deployments.add(str(deployment))
        if apply and not info.get("blocked"):
            result = client.post("/model/block", {"model_id": deployment})
            if result.get("error_status") is not None:
                raise ValueError(f"failed to block banned deployment {row.get('model_name')}")
        if apply:
            result = client.patch(
                f"/model/{deployment}/update", {"model_info": {MARKER: True}}
            )
            if result.get("error_status") is not None:
                raise ValueError(f"failed to mark banned deployment {row.get('model_name')}")
        # Keep the in-memory plan truthful in preview too; only remote writes
        # are gated by apply.
        info["blocked"] = True
        info[MARKER] = True
        actions.append({"model": row.get("model_name"), "deployment": deployment,
                        "action": "blocked" if apply else "would_block"})
    if apply:
        fresh = client.get("/model/info")
        read_rows = fresh.get("data") if isinstance(fresh, dict) else None
        if not isinstance(read_rows, list):
            raise ValueError("operator ban readback failed")
        readback = {
            str((row.get("model_info") or {}).get("id")): row
            for row in read_rows
            if (row.get("model_info") or {}).get("id") is not None
        }
        if expected_deployments.difference({
            deployment for deployment, row in readback.items()
            if (row.get("model_info") or {}).get("blocked")
            and (row.get("model_info") or {}).get(MARKER)
        }):
            raise ValueError("operator ban readback failed")
        # A new sibling may have appeared after the initial snapshot. It must
        # not make the same banned group eligible through the other deployment.
        if any(
            row.get("model_name") in banned
            and not (row.get("model_info") or {}).get("blocked")
            for row in read_rows
        ):
            raise ValueError("operator ban readback failed: new unblocked sibling")
        return read_rows
    return rows
