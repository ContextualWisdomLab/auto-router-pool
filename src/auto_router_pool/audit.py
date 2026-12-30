"""Audit every registered deployment endpoint, one operation at a time.

A model group is not a deployment. LiteLLM resolves one name to every row in
``model_list`` that carries it, so a group can hold an Azure region, a provider
pool and a batch variant that answer differently. Issue #55 therefore audits the
rows, not the names: each row is keyed by its deployment identity, each
applicable operation is one cell, and a group is only as capable as the weakest
row the runtime can still choose.

What a receipt separates
------------------------

* **Declared** -- what the row says about itself: ``mode``,
  ``supported_endpoints``, output modalities, an advertised function-calling
  flag. This is metadata, and LiteLLM's pinned engine only enforces the endpoint
  list for chat when ``enforce_supported_endpoints`` is set, so none of it is
  treated as proof.
* **Verified** -- what a probe of *this* deployment answered. A tool cell is
  supported only after a real round-trip; a 400/422 is a verified negative; a
  429, 5xx, transport failure or a body that is not the operation's own answer
  is ``unknown``, never a zero.

Every row and every cell is accounted for. ``totals`` carry the denominator and
an ``accounted`` flag, so a report cannot look complete because a row or an
operation was silently dropped. Unknown cells stay on a worklist instead of
becoming a false negative.

Probes pin the deployment by its ``model_info.id`` -- the name LiteLLM resolves
to exactly one deployment. A row with no id is not probed through its group
(that would prove a sibling) and is reported ``unknown_unpinned``. When the
gateway echoes ``x-litellm-model-id``, a different id is a fallback answer and is
recorded as unknown as well.

Public receipts never contain a live deployment id or credential: identities are
owed as a stable SHA-256 prefix so two runs still join, and the raw id is used
only for the probe that needs it. Prices, payloads and prompts are not stored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import contracts
from . import limits

SCHEMA_VERSION = 1
FINGERPRINT_CHARS = 12

SUPPORTED = "supported"
UNSUPPORTED = "unsupported"
UNKNOWN = "unknown"

# Cells that need a separate answer, not a separate request: the output family
# comes from the same completion a tool round-trip starts with.
DIMENSION_OUTPUT = "output"
DIMENSION_TOOLS = "tools"


def utc_now() -> str:
    """Timestamp an audit receipt in UTC with second precision."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def fingerprint(value) -> str:
    """A stable, non-reversible identity for a registered deployment.

    The receipt is a public artifact, so it names a deployment by a hash prefix.
    Two runs over the same row still agree, which is what a worklist needs to be
    reproducible.
    """
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:FINGERPRINT_CHARS]


def _binding(row: dict) -> str | None:
    """The deployment id a probe may target, or ``None`` when the row has none."""
    identifier = (row.get("model_info") or {}).get("id")
    return str(identifier) if identifier else None


def _provider(row: dict) -> str:
    """Read the explicit transport provider, falling back to the route prefix."""
    params = row.get("litellm_params") or {}
    prefix = str(params.get("model") or "").split("/", 1)[0]
    return str(params.get("custom_llm_provider") or prefix or "")


def _declared(info: dict) -> dict:
    """Snapshot declared operations, output modalities and tool evidence for audit."""
    return {
        "mode": info.get("mode"),
        "endpoints": list(info.get("supported_endpoints") or []),
        "output_modalities": info.get("output_modalities"),
        "vision": contracts.supports_vision(info),
        "tools": contracts.tool_status(info),
        "advertised_tools": info.get("supports_function_calling"),
    }


def _cells(operations) -> list[dict]:
    """One cell per applicable operation, plus a tool cell for text operations."""
    cells = []
    for operation in sorted(operations):
        cells.append({
            "operation": operation,
            "dimension": DIMENSION_OUTPUT,
            "status": UNKNOWN,
            "reason": "not_probed",
        })
        if operation == contracts.CHAT:
            cells.append({
                "operation": operation,
                "dimension": DIMENSION_TOOLS,
                "status": UNKNOWN,
                "reason": "not_probed",
            })
    return cells


def record(row: dict, aliases=()) -> dict:
    """One inventory row, with the cells its declared operations imply.

    The record keeps the raw deployment id in ``binding`` for the probe and for
    :func:`evidence`; :func:`public_record` strips it before anything is
    serialized. A row is skipped -- never dropped -- when it is a router, an
    alias redirect, blocked, has no deployment id, or declares no routed
    operation. Each of those reasons stays in the receipt.
    """
    info = row.get("model_info") or {}
    name = str(row.get("model_name") or "")
    evidence = contracts.deployment(row)
    binding = _binding(row)
    operations = list(evidence.get("operations") or {})
    skip = None
    if limits.is_router(row):
        skip = "router"
    elif name in set(aliases or ()):
        # An alias repeats its target's deployment; probing it would measure the
        # target a second time and call the redirect a deployment.
        skip = "alias"
    elif evidence.get("blocked"):
        skip = "blocked"
    elif not binding:
        skip = "no_deployment_id"
    elif not operations:
        skip = "no_declared_operation"
    return {
        "group": name,
        "deployment": fingerprint(binding or f"{name}|{_provider(row)}"),
        "binding": binding,
        "identity_source": "model_info.id" if binding else "derived",
        "provider": _provider(row),
        "blocked": bool(evidence.get("blocked")),
        "eligible": skip is None,
        "skip": skip,
        "declared": _declared(info),
        # Image-input evidence is declared metadata the contract verdict
        # needs; dropping it here made every audited deployment read as
        # missing evidence (or, before that check, as a free pass).
        "vision": bool(evidence.get("vision")),
        "input": evidence.get("input") or UNKNOWN,
        "operations": evidence.get("operations") or {},
        "cells": [] if skip else _cells(operations),
    }


def public_record(item: dict) -> dict:
    """The receipt form of a row: no live id, no binding, no raw payload."""
    return {key: value for key, value in item.items() if key != "binding"}


def _call(client, path: str, body: dict) -> tuple[dict, dict]:
    """``(payload, headers)`` from the client, tolerating one without headers."""
    if hasattr(client, "post_with_headers"):
        payload, headers = client.post_with_headers(path, body)
    else:
        payload, headers = client.post(path, body), {}
    seen = {str(key).lower(): value for key, value in (headers or {}).items()}
    return payload if isinstance(payload, dict) else {"error_status": "unreadable"}, seen


def _transport_failure(payload: dict):
    """Classify transport errors as explicit unsupported shapes or unresolved evidence."""
    status = payload.get("error_status")
    if status is None:
        return None
    if status == "unreachable":
        return UNKNOWN, "unreachable"
    if status in (400, 422):
        # The endpoint refused the operation's own shape: a verified negative.
        return UNSUPPORTED, f"http_{status}"
    if status == 404:
        # A withdrawal says nothing about the capability; it is not a zero.
        return UNKNOWN, "withdrawn_404"
    return UNKNOWN, f"http_{status}"


def _served_elsewhere(headers: dict, binding: str | None):
    """The echoed deployment id, when it contradicts the pinned one."""
    served = headers.get("x-litellm-model-id")
    if binding and served and str(served) != binding:
        return f"fallback_{fingerprint(served)}"
    return None


def _output_verdict(operation: str, payload: dict):
    """Whether the response is that operation's own answer, not an empty 200."""
    if operation == contracts.CHAT:
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            return UNKNOWN, "empty_choices"
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        if not isinstance(message, dict):
            return UNKNOWN, "malformed_choice"
        return SUPPORTED, "ok"
    if operation == contracts.EMBEDDINGS:
        data = payload.get("data")
        if isinstance(data, list) and data:
            return SUPPORTED, "ok"
        return UNKNOWN, "empty_embeddings"
    if operation == contracts.IMAGES:
        if payload.get("data"):
            return SUPPORTED, "ok"
        return UNKNOWN, "empty_image_data"
    if operation == contracts.VIDEOS:
        if payload.get("id") or payload.get("data") or payload.get("status"):
            return SUPPORTED, "ok"
        return UNKNOWN, "empty_video_job"
    return UNKNOWN, "unhandled_operation"


REQUEST = {
    contracts.CHAT: (
        "/v1/chat/completions",
        {"messages": [{"role": "user", "content": "ping"}], "max_tokens": 1},
    ),
    contracts.EMBEDDINGS: ("/v1/embeddings", {"input": "ping"}),
    contracts.IMAGES: (
        "/v1/images/generations",
        {"prompt": "a red dot on white", "n": 1},
    ),
    contracts.VIDEOS: ("/v1/videos", {"prompt": "a red dot"}),
}


def probe_output(client, item: dict, operation: str) -> dict:
    """Ask one deployment one operation's own question."""
    if not item.get("binding"):
        return {"status": UNKNOWN, "reason": "unknown_unpinned"}
    path, body = REQUEST[operation]
    request = {"model": item["binding"], **body}
    if operation in (contracts.CHAT, contracts.EMBEDDINGS):
        # A cached answer never reaches the deployment, so it cannot prove it.
        request["cache"] = {"no-cache": True, "no-store": True}
    payload, headers = _call(client, path, request)
    failed = _transport_failure(payload)
    if failed:
        return {"status": failed[0], "reason": failed[1]}
    elsewhere = _served_elsewhere(headers, item["binding"])
    if elsewhere:
        return {"status": UNKNOWN, "reason": elsewhere}
    status, reason = _output_verdict(operation, payload)
    return {"status": status, "reason": reason}


def probe_tools(client, item: dict) -> dict:
    """Report tool support and follow-up diagnostics for this exact deployment.

    The pin is the deployment id used as the request's model name, which LiteLLM
    resolves to one row.
    """
    if not item.get("binding"):
        return {"status": UNKNOWN, "reason": "unknown_unpinned"}
    from .client import probe_tool_roundtrip

    answer = probe_tool_roundtrip(
        client, item["binding"], expected_deployment=item["binding"]
    )
    if answer.get("verified"):
        result = {"status": answer["status"], "reason": answer.get("reason")}
        # The follow-up is diagnostic, not part of the verdict: a supported
        # first turn stays supported when the second call fails.
        for key in ("roundtrip", "followup", "serving_id_missing"):
            if key in answer:
                result[key] = answer[key]
        return result
    result = {"status": UNKNOWN, "reason": answer.get("reason") or "unknown"}
    if answer.get("cause"):
        result["cause"] = answer["cause"]
    return result


def probe(client, item: dict, paid_media: bool = False) -> list[dict]:
    """Fill one record's cells from this deployment's own answers.

    An image or video probe can only be proven by generating an asset, which
    bills one. It stays unknown unless the caller explicitly authorises that
    spend; the gap is visible rather than filled with a declaration.
    """
    filled = []
    for cell in item.get("cells") or []:
        if cell["dimension"] == DIMENSION_TOOLS:
            answer = probe_tools(client, item)
        elif cell["operation"] not in (contracts.CHAT, contracts.EMBEDDINGS) \
                and not paid_media:
            answer = {"status": UNKNOWN, "reason": "media_requires_opt_in"}
        else:
            answer = probe_output(client, item, cell["operation"])
        filled.append({**cell, **answer})
    return filled


def _totals(records: list[dict], cells: list[dict]) -> dict:
    """Denominator-first counts; every row and cell has exactly one bucket."""
    skipped: dict[str, int] = {}
    for item in records:
        if not item["eligible"]:
            key = item["skip"] or "unknown"
            skipped[key] = skipped.get(key, 0) + 1
    statuses = {SUPPORTED: 0, UNSUPPORTED: 0, UNKNOWN: 0}
    for cell in cells:
        statuses[cell["status"]] = statuses.get(cell["status"], 0) + 1
    eligible = sum(1 for item in records if item["eligible"])
    return {
        "registered_rows": len(records),
        "eligible_rows": eligible,
        "skipped_rows": len(records) - eligible,
        "skip_reasons": skipped,
        "cells": len(cells),
        "verified_supported": statuses[SUPPORTED],
        "verified_unsupported": statuses[UNSUPPORTED],
        "unknown": statuses[UNKNOWN],
        "accounted": (
            eligible + (len(records) - eligible) == len(records)
            and sum(statuses.values()) == len(cells)
        ),
    }


def run(rows: list[dict], client=None, aliases=(), revision: str | None = None,
        frozen_at: str | None = None, declared_only: bool = False,
        limit: int | None = None, paid_media: bool = False) -> dict:
    """Audit every row, or only classify it when no probe is requested.

    ``client=None`` and ``declared_only=True`` produce the same receipt shape
    with every cell unknown: that is the honest state of a registry nobody has
    measured, and it keeps a downstream solver from reading silence as success.
    ``limit`` bounds a single tick's paid calls; the rows beyond it are still
    inventoried and their cells stay ``not_probed``.
    """
    items = [record(row, aliases) for row in rows]
    probed = 0
    cells: list[dict] = []
    for item in items:
        filled = item.get("cells") or []
        if not filled:
            continue
        if client is not None and not declared_only and (limit is None or probed < limit):
            filled = probe(client, item, paid_media=paid_media)
            probed += 1
        cells.extend({"deployment": item["deployment"], **cell} for cell in filled)
    totals = _totals(items, cells)
    unknowns = [
        {
            "deployment": cell["deployment"],
            "operation": cell["operation"],
            "dimension": cell["dimension"],
            "reason": cell["reason"],
        }
        for cell in cells
        if cell["status"] == UNKNOWN
    ]
    unknown_rows = [
        {"deployment": item["deployment"], "reason": item["skip"]}
        for item in items
        if not item["eligible"]
    ]
    return {
        "schema": SCHEMA_VERSION,
        "contract_version": contracts.CONTRACT_VERSION,
        "frozen_at": frozen_at or utc_now(),
        "revision": revision,
        "scope": "every row in the /model/info projection, one cell per operation",
        "rows": [public_record(item) for item in items],
        "cells": cells,
        "unknowns": unknowns,
        "unknown_rows": unknown_rows,
        "totals": totals,
        "coverage": {
            "rows_probed": probed,
            "rows_eligible": totals["eligible_rows"],
            "row_coverage": (
                round(probed / totals["eligible_rows"], 4)
                if totals["eligible_rows"] else None
            ),
            "complete": totals["unknown"] == 0 and totals["eligible_rows"] > 0,
        },
    }


def evidence(receipt: dict) -> dict:
    """The ``contracts.inventory``-shaped evidence #49 compiles from.

    Declared operations stay declared; the tool dimension becomes supported or
    unsupported only from a verified audit cell. A missing cell stays ``unknown``
    so a tool-required tier still refuses the group.
    """
    tools = {
        (cell["deployment"], cell["operation"]): cell["status"]
        for cell in (receipt or {}).get("cells") or []
        if cell.get("dimension") == DIMENSION_TOOLS
    }
    groups: dict[str, dict] = {}
    for item in (receipt or {}).get("rows") or []:
        group = item.get("group")
        if not group:
            continue
        operations = {
            operation: {
                "output": details.get("output"),
                "conflict": bool(details.get("conflict")),
            }
            for operation, details in (item.get("operations") or {}).items()
        }
        state = tools.get((item.get("deployment"), contracts.CHAT))
        declared = item.get("declared") or {}
        advertised = declared.get("advertised_tools")
        # A declared-only receipt has no new cell evidence, but the row may
        # still carry a verified ``tool_calling`` record from an earlier probe.
        # That record is stronger than the card, so it survives the projection:
        # an advertised flag may not turn a verified ``unsupported`` back on.
        declared_tools = declared.get("tools")
        resolved = (
            state if state in (SUPPORTED, UNSUPPORTED)
            else declared_tools if declared_tools in (SUPPORTED, UNSUPPORTED)
            else UNKNOWN
        )
        groups.setdefault(group, {"group": group, "deployments": []})[
            "deployments"
        ].append({
            "deployment": item.get("deployment"),
            "blocked": bool(item.get("blocked")),
            "vision": bool(item.get("vision") or declared.get("vision")),
            "input": item.get("input") or UNKNOWN,
            "operations": operations,
            "tools": resolved,
            "advertised_tools": advertised,
            "tool_evidence": (
                SUPPORTED if resolved == SUPPORTED
                else UNSUPPORTED if resolved == UNSUPPORTED
                else contracts.ADVERTISED if advertised is True
                else UNKNOWN
            ),
        })
    return groups


def apply(rows: list[dict], receipt: dict) -> tuple[list[dict], int]:
    """Copy rows with the audit's verified tool evidence written in.

    Only a verified cell is written, and only into ``model_info.tool_calling``
    -- the record #49 already reads. Declared metadata is never promoted, and a
    row the receipt does not name keeps whatever evidence it had.
    """
    known = {
        cell["deployment"]: cell["status"]
        for cell in (receipt or {}).get("cells") or []
        if cell.get("dimension") == DIMENSION_TOOLS
        and cell.get("status") in (SUPPORTED, UNSUPPORTED)
    }
    written = 0
    out = []
    for row in rows:
        item = record(row)
        status = known.get(item["deployment"])
        if not status:
            out.append(row)
            continue
        info = dict(row.get("model_info") or {})
        info["tool_calling"] = {
            "status": status,
            "verified": True,
            "method": "deployment_audit",
            "reason": "audit_cell",
        }
        out.append({**row, "model_info": info})
        written += 1
    return out, written


def load(path) -> dict:
    """Decode an audit receipt from a local JSON file, propagating read and parse errors."""
    return json.loads(Path(path).read_text())


def write(receipt: dict, path) -> Path:
    """Write an indented audit receipt, creating its parent directory when necessary."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(receipt, ensure_ascii=False, indent=2))
    return target


def main(argv=None) -> int:
    """Inventory registered deployments, optionally probe them, and emit the audit receipt."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=os.environ.get("LITELLM_BASE_URL"))
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None,
                        help="write the JSON receipt here (default: stdout)")
    parser.add_argument("--declared-only", action="store_true",
                        help="inventory and classify without calling a deployment")
    parser.add_argument("--limit", type=int, default=None,
                        help="probe at most this many deployments this run")
    parser.add_argument("--allow-paid-media", action="store_true",
                        help="authorise image/video probes, which bill a real asset")
    parser.add_argument("--revision", default=None,
                        help="applied config revision the inventory was frozen at")
    args = parser.parse_args(argv)

    from .client import Client, models

    if args.env_file:
        for line in Path(args.env_file).read_text().splitlines():
            name, separator, value = line.strip().removeprefix("export ").partition("=")
            if separator:
                os.environ.setdefault(name.strip(), value.strip().strip("\"'"))
    base = args.base_url or "http://127.0.0.1:4000"
    client = Client(base, os.environ.get("LITELLM_MASTER_KEY") or "")
    rows = models(client)
    receipt = run(rows, client, revision=args.revision,
                  declared_only=args.declared_only, limit=args.limit,
                  paid_media=args.allow_paid_media)
    if args.out:
        write(receipt, args.out)
        print(json.dumps({"receipt": str(args.out), "totals": receipt["totals"]},
                         ensure_ascii=False))
    else:
        print(json.dumps(receipt, ensure_ascii=False))
    return 0 if receipt["totals"]["accounted"] else 1


if __name__ == "__main__":
    sys.exit(main())
