"""Per-attempt routing traces and an auditable task cost reconciliation.

The gateway's ``/spend/logs/v2`` export answers "what did this row cost", not
"what did this task cost": one task is a draft, a judge, maybe an escalation and
a retry, and a failed attempt can still be billed. Issue #50 therefore keeps a
redacted *trace ledger* -- one record per attempt -- and reconciles it per task,
so a total is the sum of the attempts that actually happened, not of a 500-row
model-group summary.

What a record holds
-------------------

Only the fields the reconciliation needs, all identities hashed: task, request,
parent request and deployment are SHA-256 prefixes (the same scheme as the
capability audit, so two runs still join). ``stage``, ``capability`` and
``reason`` are restricted to slugs, so an upstream error message -- which may
quote a prompt -- can never reach the file. Payloads, prompts, credentials,
billing records and infrastructure names are never stored.

Token accounting
----------------

The bill is not one number. Anthropic reports cache reads and writes *outside*
``input_tokens``; OpenAI reports them *inside* the input total, with the cached
piece under ``prompt_tokens_details``. Applying one summing rule to both double
counts one provider and undercounts the other, which is why ``normalize_usage``
returns four disjoint buckets -- uncached input, cache read, cache write, output
-- and keeps reasoning as a *memo* of the output it is already part of. The
``inclusive_input`` flag records which contract the row followed so the
normalization is checkable instead of assumed.

Cost sources
------------

A gateway ``spend`` value is derived from a price table, so ``price_estimate``
is the default label. ``invoice`` is written only when the row says the amount
came from a provider invoice (``cost_source``). A missing cost stays missing:
it is counted as unpriced, never summed as zero, and a failed attempt without a
price is counted as unbilled rather than free.

Export and cursor
-----------------

``export`` walks ``/spend/logs/v2`` page by page, stops on a short page, a
declared last page, the 10,000-row truncation header or a page budget, and
persists a cursor for the window. A stopped export is ``complete=False`` with
the next page recorded, so the next run resumes instead of silently reporting a
partial sum as the total. Duplicate rows from overlapping pages are kept once;
a duplicate that disagrees with the first copy is counted as a conflict and
makes the report incomplete, because the two copies cannot both be exact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode

from . import jsonstore

SCHEMA_VERSION = 1
FINGERPRINT_CHARS = 12
CURRENCY = "USD"
TOKEN = "token"

# Billing categories and the unit each is charged in. ``reasoning`` is a subset
# of ``output`` on every provider that reports it, so it is memo only.
BILLING_UNITS = {
    "input": TOKEN,
    "cache_read": TOKEN,
    "cache_write": TOKEN,
    "output": TOKEN,
    "reasoning": TOKEN,
}
USAGE_BUCKETS = ("input", "cache_read", "cache_write", "output")

INVOICE = "invoice"
PRICE_ESTIMATE = "price_estimate"
COST_SOURCES = (INVOICE, PRICE_ESTIMATE)

SUCCESS = "success"
FAILURE = "failure"
UNKNOWN = "unknown"

STAGES = ("draft", "judge", "escalation", "revision", "answer", "other")
REASONS = (
    "rate_limit", "timeout", "server_error", "invalid_request",
    "incompatible_output", "fallback", "budget", "cancelled", "other",
)

# Where the labels live in a spend row. These are metadata keys an operator
# writes; nothing else in a row is read as a label.
META_TASK = ("task_id", "task", "eval_task")
META_PARENT = ("parent_request_id", "parent_attempt_id", "parent")
META_ATTEMPT = ("attempt", "attempt_ordinal", "ordinal")
META_STAGE = ("stage", "attempt_stage")
META_CAPABILITY = ("capability_family", "capability")
META_REASON = ("retry_reason", "fallback_reason", "reason")

PUBLIC_FIELDS = (
    "schema", "task", "request", "parent", "trace", "attempt", "stage",
    "capability", "reason", "deployment", "status", "started", "duration_ms",
    "cost", "currency", "cost_source", "usage", "billed_tokens",
)


def utc_now() -> str:
    """Timestamp a ledger export in UTC with second precision."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def fingerprint(value) -> str:
    """A stable, non-reversible identity for a task, request or deployment.

    The ledger is a publishable artifact, so identities are owed as a SHA-256
    prefix: two runs over the same rows still join, and a published file never
    names a live request or deployment.
    """
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:FINGERPRINT_CHARS]


def _moment(value) -> datetime | None:
    """A UTC timestamp from an epoch number or an ISO string."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return datetime.fromtimestamp(float(value), timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _epoch(value) -> float | None:
    """Convert a recognized timestamp into epoch seconds, or None when invalid."""
    moment = _moment(value)
    return moment.timestamp() if moment else None


def _stamp(value) -> str | None:
    """Normalize a recognized timestamp to an ISO string with millisecond precision."""
    moment = _moment(value)
    return moment.isoformat(timespec="milliseconds") if moment else None


def _int(value) -> int:
    """Read a positive finite numeric count as an integer, using zero for invalid counts."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    if not math.isfinite(value) or value <= 0:
        return 0
    return int(value)


def _number(value) -> float | None:
    """Read a finite nonnegative numeric amount, preserving missing values as None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return float(value)


def _slug(value, allowed: tuple[str, ...] | None = None, limit: int = 32) -> str | None:
    """A short, payload-free label; unknown values collapse to ``other``."""
    if value is None:
        return None
    text = "".join(
        character if character.isalnum() else "_" for character in str(value).strip().lower()
    ).strip("_")[:limit]
    if not text:
        return None
    if allowed is not None:
        if text in allowed:
            return text
        for word in ("rate", "timeout", "server", "invalid", "incompat", "fallback",
                     "budget", "cancel"):
            if word in text:
                return {
                    "rate": "rate_limit", "timeout": "timeout",
                    "server": "server_error", "invalid": "invalid_request",
                    "incompat": "incompatible_output", "fallback": "fallback",
                    "budget": "budget", "cancel": "cancelled",
                }[word]
        return "other"
    return text


def _first(mapping: dict, keys: tuple[str, ...]):
    """Return the first present, non-None alias value from a mapping."""
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _details(usage: dict, *names: str) -> dict:
    """Return the first dictionary-valued usage-details alias, or an empty dictionary."""
    for name in names:
        value = usage.get(name)
        if isinstance(value, dict):
            return value
    return {}


def normalize_usage(entry: dict) -> dict:
    """Token buckets the bill can be summed from without double counting.

    ``prompt_tokens`` is treated as *inclusive* when the row carries the
    OpenAI-style ``cached_tokens`` / ``prompt_tokens_details`` marker, and as
    the uncached tail when it instead carries Anthropic's separate
    ``cache_read_input_tokens`` / ``cache_creation_input_tokens`` fields. The
    returned ``inclusive_input`` flag says which contract was applied.

    ``billed_tokens`` is the sum of the four disjoint buckets, so it excludes the
    reasoning memo. It is not a cost: prices differ per bucket, and a provider's
    invoice is the only actual charge.
    """
    raw_usage = entry.get("usage")
    usage = raw_usage if isinstance(raw_usage, dict) else entry
    prompt = _int(usage.get("prompt_tokens"))
    if not prompt:
        prompt = _int(entry.get("prompt_tokens"))
    completion = _int(usage.get("completion_tokens"))
    if not completion:
        completion = _int(entry.get("completion_tokens"))
    details = _details(usage, "prompt_tokens_details", "input_tokens_details")
    output_details = _details(usage, "completion_tokens_details", "output_tokens_details")

    inclusive = "cached_tokens" in usage or bool(details)
    if inclusive:
        cache_read = _int(usage.get("cached_tokens", details.get("cached_tokens")))
        cache_write = _int(
            usage.get("cache_write_tokens", details.get("cache_write_tokens"))
        )
        if not cache_write:
            cache_write = _int(usage.get("cache_creation_tokens"))
        # OpenAI's input_tokens includes both cache buckets; only the remainder
        # is billed at the ordinary input rate.
        input_uncached = max(0, prompt - cache_read - cache_write)
    else:
        # Anthropic's input_tokens is the tail after the last cache breakpoint,
        # so the cache counts are additional, not components.
        cache_read = _int(
            usage.get("cache_read_input_tokens", entry.get("cache_read_input_tokens"))
        )
        cache_write = _int(
            usage.get("cache_creation_input_tokens", entry.get("cache_creation_input_tokens"))
        )
        input_uncached = prompt

    reasoning = _int(usage.get("reasoning_tokens", output_details.get("reasoning_tokens")))
    return {
        "input": input_uncached,
        "cache_read": cache_read,
        "cache_write": cache_write,
        "output": completion,
        "reasoning": min(reasoning, completion),
        "inclusive_input": inclusive,
        "billed_tokens": input_uncached + cache_read + cache_write + completion,
    }


def _status(entry: dict) -> str:
    """Normalize known success and failure labels while leaving uncertain statuses unknown."""
    raw = str(entry.get("status") or "").strip().lower()
    if raw in ("success", "succeeded", "ok", "complete"):
        return SUCCESS
    if raw in ("failure", "failed", "error", "timeout", "cancelled", "canceled"):
        return FAILURE
    if raw in ("", "unknown", "none", "null"):
        return UNKNOWN
    if "fail" in raw or "error" in raw:
        return FAILURE
    return UNKNOWN


def _cost(entry: dict) -> tuple[float | None, str | None]:
    """``(amount, source)``; the gateway's price-table figure is an estimate."""
    amount = _number(entry.get("spend"))
    if amount is None:
        amount = _number(entry.get("response_cost"))
    if amount is None:
        amount = _number(entry.get("cost"))
    stated = str(entry.get("cost_source") or "").strip().lower()
    if amount is None:
        return None, None
    if stated in COST_SOURCES:
        return amount, stated
    # A provider can return its own charge; anything else is LiteLLM's price
    # table multiplied by usage, which is an estimate of the invoice.
    if stated in ("provider", "provider_reported", "charged"):
        return amount, INVOICE
    return amount, PRICE_ESTIMATE


def _duration(entry: dict) -> int | None:
    """Read explicit milliseconds or derive elapsed time from an ordered timestamp pair."""
    value = entry.get("request_duration_ms")
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
        return int(value)
    start = _epoch(entry.get("startTime") or entry.get("start_time"))
    end = _epoch(entry.get("endTime") or entry.get("end_time"))
    if start is not None and end is not None and end >= start:
        return int(round((end - start) * 1000))
    return None


def record(entry: dict, *, task=None, stage=None, ordinal=None, parent=None,
           capability=None, reason=None) -> dict:
    """One redacted attempt record from a spend-log row.

    Explicit arguments win over metadata, and metadata wins over inference. A
    task that the row does not name stays ``None`` -- it is reported as unjoined
    rather than given the session id, because a session can hold several tasks
    and merging them would pay one task's attempts into another's total.
    """
    raw_meta = entry.get("metadata")
    meta = raw_meta if isinstance(raw_meta, dict) else {}
    raw_task = task if task is not None else _first(meta, META_TASK)
    raw_parent = parent if parent is not None else _first(meta, META_PARENT)
    raw_attempt = ordinal if ordinal is not None else _first(meta, META_ATTEMPT)
    raw_stage = stage if stage is not None else _first(meta, META_STAGE)
    raw_capability = capability if capability is not None else _first(meta, META_CAPABILITY)
    raw_reason = reason if reason is not None else _first(meta, META_REASON)

    request_id = entry.get("request_id") or entry.get("id") or entry.get("litellm_call_id")
    trace_id = entry.get("trace_id") or meta.get("trace_id") or entry.get("litellm_trace_id")
    params = entry.get("litellm_params")
    info = params.get("model_info") if isinstance(params, dict) else None
    deployment = (
        entry.get("model_id")
        or (info or {}).get("id")
        or meta.get("deployment_id")
    )
    amount, source = _cost(entry)
    usage = normalize_usage(entry)
    ordinal_value = None
    if isinstance(raw_attempt, (int, float)) and not isinstance(raw_attempt, bool):
        if raw_attempt >= 0:
            ordinal_value = int(raw_attempt)
    elif isinstance(raw_attempt, str) and raw_attempt.strip().isdigit():
        ordinal_value = int(raw_attempt.strip())

    item = {
        "schema": SCHEMA_VERSION,
        "task": fingerprint(raw_task) if raw_task not in (None, "") else None,
        "request": fingerprint(request_id) if request_id not in (None, "") else None,
        "parent": fingerprint(raw_parent) if raw_parent not in (None, "") else None,
        "trace": (
            fingerprint(trace_id) if trace_id not in (None, "")
            else fingerprint(request_id) if request_id not in (None, "") else None
        ),
        "attempt": ordinal_value,
        "stage": _slug(raw_stage, STAGES) or "other",
        "capability": _slug(raw_capability),
        "reason": _slug(raw_reason, REASONS),
        "deployment": fingerprint(deployment) if deployment not in (None, "") else None,
        "status": _status(entry),
        "started": _stamp(entry.get("startTime") or entry.get("start_time")),
        "duration_ms": _duration(entry),
        "cost": amount,
        "currency": _currency(entry),
        "cost_source": source,
        "usage": usage,
        "billed_tokens": usage["billed_tokens"],
    }
    return {field: item[field] for field in PUBLIC_FIELDS}


def _currency(entry: dict) -> str:
    """Normalize a three-letter currency code, falling back to the ledger currency."""
    text = str(entry.get("currency") or CURRENCY).strip().upper()
    return text if len(text) == 3 and text.isalpha() else CURRENCY


def _key(item: dict) -> tuple:
    """Identity of one attempt, independent of the page it arrived on."""
    if item.get("request"):
        return ("request", item["request"])
    return (
        "fields", item.get("task"), item.get("trace"), item.get("stage"),
        item.get("started"), item.get("deployment"),
    )


def dedupe(records) -> tuple[list[dict], int, int]:
    """``(kept, duplicates, conflicts)``.

    Overlapping export pages repeat the same request id verbatim; that is one
    attempt, not two. A repeated id whose content differs is a conflict: the
    copies cannot both be exact, so the first is kept and the report is marked
    incomplete instead of letting one version silently win the total.
    """
    kept: dict[tuple, dict] = {}
    duplicates = conflicts = 0
    for item in records or ():
        key = _key(item)
        seen = kept.get(key)
        if seen is None:
            kept[key] = item
            continue
        duplicates += 1
        if seen != item:
            conflicts += 1
    return list(kept.values()), duplicates, conflicts


def _overlap(left: dict, right: dict) -> bool:
    """Test whether two timestamped attempt intervals overlap strictly in time."""
    start = _moment(left.get("started"))
    other = _moment(right.get("started"))
    if start is None or other is None:
        return False
    left_end = start + timedelta(milliseconds=left.get("duration_ms") or 0)
    right_end = other + timedelta(milliseconds=right.get("duration_ms") or 0)
    return start < right_end and other < left_end


def join(records) -> dict:
    """Group attempts into task chains, ordered, with parents resolved.

    The ordering is the start time, not the arrival order: pages are newest
    first, and a retry can be logged before the row it retried. An explicit
    ordinal wins when present. A parent that is not in the export is dangling --
    the chain is incomplete rather than silently treated as a root.
    """
    kept, duplicates, conflicts = dedupe(records)
    groups: dict[str, list[dict]] = {}
    unjoined: list[dict] = []
    for item in kept:
        task = item.get("task")
        if not task:
            unjoined.append(item)
        else:
            groups.setdefault(task, []).append(item)

    chains = []
    for task, attempts in groups.items():
        ordered = sorted(
            attempts,
            key=lambda item: (item.get("started") or "", item.get("request") or ""),
        )
        requests = {item.get("request") for item in ordered if item.get("request")}
        ordinals = [item.get("attempt") for item in ordered if item.get("attempt") is not None]
        ordinal_collision = len(set(ordinals)) < len(ordinals)
        dangling = [
            item.get("parent") for item in ordered
            if item.get("parent") and item.get("parent") not in requests
        ]
        overlaps = sum(
            1
            for index, item in enumerate(ordered)
            for later in ordered[index + 1:]
            if _overlap(item, later)
        )
        chain = []
        for position, item in enumerate(ordered, 1):
            chain.append({**item, "ordinal": item.get("attempt") or position})
        chains.append({
            "task": task,
            "attempts": len(chain),
            "chain": chain,
            "dangling_parents": dangling,
            "concurrent": bool(ordinal_collision or overlaps),
            "overlaps": overlaps,
            "complete": not dangling,
        })
    return {
        "chains": chains,
        "unjoined": unjoined,
        "duplicates": duplicates,
        "conflicts": conflicts,
    }


def _task_report(chain: dict) -> dict:
    """Summarize a joined attempt chain with separate invoice, estimate and missing-cost totals."""
    attempts = chain["chain"]
    cost = {INVOICE: 0.0, PRICE_ESTIMATE: 0.0}
    priced = unpriced = 0
    for item in attempts:
        amount, source = item.get("cost"), item.get("cost_source")
        if amount is None:
            unpriced += 1
            continue
        priced += 1
        if source in cost:
            cost[source] += amount
    failures = [item for item in attempts if item.get("status") == FAILURE]
    successes = [item for item in attempts if item.get("status") == SUCCESS]
    # A failed attempt that was still billed is a cost the task owes; one with
    # no price is unbilled, which is not the same as free.
    paid_failures = sum(1 for item in failures if item.get("cost") is not None)
    unbilled_failures = sum(1 for item in failures if item.get("cost") is None)
    last = attempts[-1] if attempts else {}
    stages = {}
    for item in attempts:
        stages[item.get("stage") or "other"] = stages.get(item.get("stage") or "other", 0) + 1
    return {
        "task": chain["task"],
        "attempts": len(attempts),
        "stages": stages,
        "successes": len(successes),
        "failures": len(failures),
        "paid_failures": paid_failures,
        "unbilled_failures": unbilled_failures,
        "priced_attempts": priced,
        "unpriced_attempts": unpriced,
        "cost": {
            "invoice": round(cost[INVOICE], 9),
            "price_estimate": round(cost[PRICE_ESTIMATE], 9),
            "unpriced": unpriced,
        },
        "final_status": last.get("status") or UNKNOWN,
        "outcome": (
            SUCCESS if successes and last.get("status") != FAILURE
            else FAILURE if failures and not successes
            else UNKNOWN
        ),
        "dangling_parents": len(chain["dangling_parents"]),
        "concurrent": chain["concurrent"],
        "complete": chain["complete"],
        "chain": attempts,
    }


def reconcile(records, *, export: dict | None = None) -> dict:
    """The task-level report: costs by source, gaps counted, never zero-filled."""
    joined = join(records)
    tasks = [_task_report(chain) for chain in joined["chains"]]
    totals = {
        "events": sum(task["attempts"] for task in tasks),
        "tasks": len(tasks),
        "invoice": round(sum(task["cost"]["invoice"] for task in tasks), 9),
        "price_estimate": round(
            sum(task["cost"]["price_estimate"] for task in tasks), 9
        ),
        "unpriced_attempts": sum(task["unpriced_attempts"] for task in tasks),
        "paid_failures": sum(task["paid_failures"] for task in tasks),
        "unbilled_failures": sum(task["unbilled_failures"] for task in tasks),
        "cache_read_tokens": sum(
            item["usage"]["cache_read"] for task in tasks for item in task["chain"]
        ),
        "cache_write_tokens": sum(
            item["usage"]["cache_write"] for task in tasks for item in task["chain"]
        ),
        "reasoning_tokens": sum(
            item["usage"]["reasoning"] for task in tasks for item in task["chain"]
        ),
        "duplicates": joined["duplicates"],
        "conflicts": joined["conflicts"],
    }
    unjoined = len(joined["unjoined"])
    dangling = sum(task["dangling_parents"] for task in tasks)
    # Concurrency is a shape, not a hole: two stages can legitimately overlap,
    # and both are counted. Only a chain that cannot be resolved is incomplete.
    incomplete = [task["task"] for task in tasks if not task["complete"]]
    export_complete = None if export is None else bool(export.get("complete"))
    return {
        "schema": SCHEMA_VERSION,
        "generated_at": utc_now(),
        "billing_units": dict(BILLING_UNITS),
        "tasks": tasks,
        "totals": totals,
        "coverage": {
            "events": len(records or ()),
            "kept": totals["events"],
            "unjoined_attempts": unjoined,
            "dangling_parents": dangling,
            "duplicates": joined["duplicates"],
            "conflicts": joined["conflicts"],
            "incomplete_tasks": incomplete,
            "export_complete": export_complete,
            "complete": bool(
                tasks
                and not unjoined
                and not dangling
                and not joined["conflicts"]
                and export_complete is not False
                and not incomplete
            ),
        },
        "export": export,
        "limitations": [
            "cost is the gateway's price-table estimate unless the row states an invoice",
            "a missing cost is counted as unpriced, never as zero",
            "a task is joined only by an explicit task_id in the row metadata",
            "token buckets follow the row's own provider contract (inclusive_input flag)",
        ],
    }


def read(path) -> list[dict]:
    """Records from a JSONL ledger; a malformed line raises rather than vanishes."""
    target = Path(path)
    if not target.exists():
        return []
    records = []
    for number, line in enumerate(target.read_text().splitlines(), 1):
        text = line.strip()
        if not text:
            continue
        try:
            records.append(json.loads(text))
        except ValueError as error:
            raise ValueError(f"{target}:{number}: {error}") from error
    return records


def write(records, path) -> Path:
    """Replace the ledger atomically, one canonical JSON object per line."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(
        json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in records
    )
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(text)
    os.replace(temporary, target)
    return target


def _rows(payload) -> tuple[list[dict], int | None, str | None]:
    """Decode spend-log rows and pagination metadata, returning transport errors separately."""
    if isinstance(payload, list):
        return payload, None, None
    if not isinstance(payload, dict):
        return [], None, "bad_payload"
    if payload.get("error_status") is not None:
        return [], None, str(payload.get("error_status"))
    data = payload.get("data")
    rows = data if isinstance(data, list) else []
    total = payload.get("total_pages") or payload.get("total")
    if isinstance(total, bool) or not isinstance(total, int):
        total = None
    return rows, total, None


def _truncated(headers: dict) -> bool:
    """Read the gateway header indicating that a spend-log export was truncated."""
    value = str((headers or {}).get("x-litellm-spend-logs-truncated") or "").lower()
    return value in ("1", "true", "yes")


def _window(days: int, now: datetime | None) -> tuple[str, str]:
    """Build an inclusive-through-today date window with an exclusive end date."""
    today = (now or datetime.now(timezone.utc)).date()
    start = today - timedelta(days=max(0, days))
    # ``end_date`` is exclusive, and today's traffic must be included.
    return start.isoformat(), (today + timedelta(days=1)).isoformat()


def export(client, path, *, days: int = 1, page_size: int = 1000,
           max_pages: int | None = None, cursor_path=None,
           now: datetime | None = None) -> dict:
    """Fetch spend rows into a redacted ledger, resuming from a durable cursor.

    Every stop condition is explicit: a short page, the declared last page, the
    truncation header, or the page budget. Anything but a natural end leaves
    ``complete=False`` and records the next page, so a rerun continues the same
    window instead of recomputing the confidence from a smaller export.
    """
    target = Path(path)
    page_size = max(1, int(page_size))
    start, end = _window(days, now)
    cursor_file = Path(cursor_path) if cursor_path else target.with_suffix(
        target.suffix + ".cursor.json"
    )
    previous = jsonstore.read(cursor_file, default={}) or {}
    same_window = (
        previous.get("window_start") == start
        and previous.get("window_end") == end
        and previous.get("page_size") == page_size
    )
    next_page = int(previous.get("next_page") or 1) if same_window else 1
    if next_page < 1:
        next_page = 1

    existing = read(target)
    fetched: list[dict] = []
    pages = 0
    total_pages = None
    error = None
    truncated = False
    reached_end = False
    page = next_page
    next_page = page
    while True:
        params = {
            "start_date": start,
            "end_date": end,
            "page": page,
            "page_size": page_size,
            "exclude_internal_health_checks": "true",
        }
        payload, headers = client.request_with_headers("/spend/logs/v2?" + urlencode(params))
        rows, total_pages, error = _rows(payload)
        if error:
            # The failed page itself is the cursor: a rerun retries it rather
            # than skipping rows it never read.
            next_page = page
            break
        pages += 1
        fetched.extend(record(row) for row in rows)
        if _truncated(headers):
            truncated = True
            next_page = page + 1
            break
        if len(rows) < page_size:
            reached_end = True
            next_page = page + 1
            break
        if total_pages is not None and page >= total_pages:
            reached_end = True
            next_page = page + 1
            break
        next_page = page + 1
        if max_pages is not None and pages >= max_pages:
            break
        page += 1

    merged, duplicates, conflicts = dedupe([*existing, *fetched])
    complete = bool(error is None and not truncated and reached_end and pages > 0)
    write(merged, target)
    cursor = {
        "schema": SCHEMA_VERSION,
        "window_start": start,
        "window_end": end,
        "page_size": page_size,
        "next_page": next_page,
        "complete": complete,
        "updated_at": utc_now(),
    }
    jsonstore.write_atomic(cursor_file, cursor)
    return {
        "window": {"start": start, "end": end},
        "pages": pages,
        "fetched_rows": len(fetched),
        "kept_rows": len(merged),
        "duplicates": duplicates,
        "conflicts": conflicts,
        "truncated": truncated,
        "complete": complete,
        "next_page": None if complete else next_page,
        "error": error,
        "cursor": str(cursor_file),
    }


def main(argv=None) -> int:
    """Optionally export spend logs, reconcile the local ledger and emit a cost/outcome report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True,
                        help="redacted JSONL trace ledger (read, or written by --export)")
    parser.add_argument("--report", type=Path, default=None,
                        help="write the reconciliation JSON here (default: stdout)")
    parser.add_argument("--export", action="store_true",
                        help="fetch /spend/logs/v2 into the ledger before reconciling")
    parser.add_argument("--days", type=int, default=1,
                        help="export window length in days (default: today)")
    parser.add_argument("--page-size", type=int, default=1000)
    parser.add_argument("--max-pages", type=int, default=None,
                        help="stop after this many pages, leaving a resumable cursor")
    parser.add_argument("--base-url", default=os.environ.get("LITELLM_BASE_URL"))
    parser.add_argument("--env-file", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.env_file:
        for line in Path(args.env_file).read_text().splitlines():
            name, separator, value = line.strip().removeprefix("export ").partition("=")
            if separator:
                os.environ.setdefault(name.strip(), value.strip().strip("\"'"))

    exported = None
    if args.export:
        from .client import Client

        base = args.base_url or "http://127.0.0.1:4000"
        client = Client(base, os.environ.get("LITELLM_MASTER_KEY") or "")
        exported = export(
            client, args.ledger, days=args.days, page_size=args.page_size,
            max_pages=args.max_pages,
        )
    report = reconcile(read(args.ledger), export=exported)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({
            "report": str(args.report),
            "totals": report["totals"],
            "coverage": report["coverage"],
        }, ensure_ascii=False))
    else:
        print(json.dumps(report, ensure_ascii=False))
    if exported and exported.get("error"):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
