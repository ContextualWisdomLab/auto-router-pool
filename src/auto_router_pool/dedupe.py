"""Collapse deployments that describe one route.

Two rows with the same group name, upstream model, base URL, credential and
order are one route written twice. LiteLLM then picks between them uniformly,
so part of the traffic takes a path nobody chose, and every count the pool
reports -- coverage, ``redundant()``, the provider catalogues' registry ceiling
-- is measured against inflated numbers.

The decision is a program over each route group::

    minimise   rows deleted
    s.t.       one row per (group, upstream, base, credential, order)
               only an owned row may be deleted
               an unowned row is an operator contract and is kept

So the survivor is the owned row that records the most about itself, and a
route made only of unowned rows is reported, never touched. A deletion that
fails is reported rather than raised: one dead row must not stop the sweep.

This removes debt; it does not stop the debt being written. That fix belongs in
the writer that re-registered a drifted row instead of updating it.
"""

from __future__ import annotations

# A row is owned when it carries one of these facts. The provider catalogues
# stamp ``<name>_sync``; the catalogue sync stamps ``auto_pool_catalog``.
OWNERSHIP_KEYS = ("auto_pool_catalog",)


def owners(row: dict) -> dict:
    """The ownership markers a row carries, as ``{key: value}``."""
    info = row.get("model_info") or {}
    found = {}
    for key, value in info.items():
        if not isinstance(value, str) or not value:
            continue
        if key in OWNERSHIP_KEYS or key.endswith("_sync"):
            found[key] = value
    return found


def route(row: dict) -> tuple:
    """The five fields that make two deployments the same route."""
    params = row.get("litellm_params") or {}
    return (
        row.get("model_name"),
        params.get("model"),
        params.get("api_base"),
        params.get("litellm_credential_name"),
        params.get("order"),
    )


def identifier(row: dict):
    """The deployment id of one registry row.

    :param row: one ``/model/info`` row
    """
    return (row.get("model_info") or {}).get("id")


def plan(rows: list[dict]) -> list[dict]:
    """One record per route that holds more than one row.

    ``drop`` is empty when the route carries no ownership marker at all, which
    makes an operator-pinned duplicate visible without agreeing to delete it.
    """
    from .limits import is_router
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        # A router is a configuration row that is updated in place, never a
        # duplicate deployment to delete and re-register.
        if is_router(row):
            continue
        groups.setdefault(route(row), []).append(row)
    report = []
    for key, members in sorted(groups.items(), key=lambda item: str(item[0])):
        if len(members) < 2:
            continue
        marked = [row for row in members if owners(row)]
        unowned = len(members) - len(marked)
        if not marked:
            report.append({
                "model": key[0],
                "keep": None,
                "drop": [],
                "unowned": unowned,
                "reason": "no ownership marker; operator contract",
            })
            continue
        # The row that records the most about itself is the one worth keeping;
        # the id breaks a tie so two runs of this program agree.
        marked.sort(key=lambda row: (-len(row.get("model_info") or {}), str(identifier(row))))
        report.append({
            "model": key[0],
            "keep": identifier(marked[0]),
            "drop": [identifier(row) for row in marked[1:]],
            "unowned": unowned,
            "reason": f"{len(marked)} owned rows on one route",
        })
    return report


def apply(client, groups: list[dict]) -> dict:
    """Delete every row a plan marked, one request per row."""
    deleted = failed = 0
    actions = []
    for group in groups:
        for deployment in group.get("drop") or []:
            if not deployment:
                continue
            response = client.post("/model/delete", {"id": deployment})
            status = response.get("error_status") if isinstance(response, dict) else None
            if status in (None, 404):
                deleted += 1
                actions.append({
                    "model": group.get("model"), "id": deployment, "action": "deleted",
                })
            else:
                failed += 1
                actions.append({
                    "model": group.get("model"), "id": deployment,
                    "action": "delete_failed", "detail": f"error_{status}",
                })
    return {"deleted": deleted, "failed": failed, "actions": actions}


def run(client, rows: list[dict], apply_write: bool = False) -> dict:
    """Preview (default) or delete duplicate deployments, then report."""
    groups = plan(rows)
    victims = sum(len(group.get("drop") or []) for group in groups)
    summary = {
        "routes": len(groups),
        "duplicates": victims,
        "unowned_routes": sum(1 for group in groups if not group.get("drop")),
        "groups": groups,
    }
    if apply_write and victims:
        summary.update(apply(client, groups))
    return summary
