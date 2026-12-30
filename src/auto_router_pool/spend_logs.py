"""Read spend logs from the gateway's PostgreSQL database directly.

The HTTP ``/spend/logs/v2`` route walks the same table through the gateway's
event loop, which becomes the slowest phase of a refresh on a busy gateway and
competes with the requests the gateway is serving.  The gateway's own
maintenance jobs already execute short read-only PostgreSQL queries inside the
LiteLLM container; this module is the read-only spend-log equivalent.

PgCat runs in transaction pooling mode, so no prepared statements or session
state may leak between queries: every call opens a fresh connection with
``prepare_threshold=None`` and ``autocommit=True`` and closes it immediately.
"""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone

from .extra_catalogs import litellm_container

DB_SPEND_SCRIPT = r'''
import json, os, sys, time
from urllib.parse import urlsplit, urlunsplit
import psycopg

days = int(sys.argv[1])
models = json.loads(sys.argv[2])
limit = int(sys.argv[3])
mode = sys.argv[4] if len(sys.argv) > 4 else "all"
u = urlsplit(os.environ["DATABASE_URL"])
if mode == "provider_risk_shadow":
    # Shadow provider-risk aggregate: per-deployment attempts and quota
    # failures over the window, hourly-capped failure counts, train/valid
    # splits for prior-strength selection, last quota failure and success,
    # plus label/attribution audit counts.  Aggregated in SQL; no error
    # message text leaves PostgreSQL.
    words = json.loads(sys.argv[5]) if len(sys.argv) > 5 else []
    end_epoch = float(sys.argv[6]) if len(sys.argv) > 6 and float(sys.argv[6]) > 0 else time.time()
    escaped = [
        "%" + str(word).lower().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        for word in words
    ]
    message = "LOWER(COALESCE(metadata->'error_information'->>'error_message', ''))"
    matched = (
        "EXISTS (SELECT 1 FROM unnest(%s::text[]) AS pattern(p) "
        "WHERE " + message + " LIKE pattern.p ESCAPE E'\\\\')"
    )
    base = (
        'WITH base AS ('
        'SELECT model_id, model_group, status, "startTime" AS ts, '
        "(status = 'failure' AND " + matched + ") AS quota_failure, "
        "(status = 'failure' AND " + message + " LIKE '%%quota%%' AND NOT "
        + matched + ") AS quota_word_unmatched "
        'FROM "LiteLLM_SpendLogs" '
        'WHERE "startTime" >= (to_timestamp(%s) AT TIME ZONE $$UTC$$) '
        '- make_interval(days => %s) '
        'AND "startTime" < (to_timestamp(%s) AT TIME ZONE $$UTC$$) '
        ') '
    )
    deployment_sql = base + (
        'SELECT model_id, '
        '(array_agg(model_group ORDER BY ts DESC))[1], '
        'COUNT(*), '
        'COUNT(*) FILTER (WHERE quota_failure), '
        "COUNT(DISTINCT CASE WHEN quota_failure THEN date_trunc('hour', ts) END), "
        'COUNT(*) FILTER (WHERE ts < (to_timestamp(%s) AT TIME ZONE $$UTC$$) '
        '- make_interval(days => 2)), '
        "COUNT(DISTINCT CASE WHEN quota_failure AND ts < "
        "(to_timestamp(%s) AT TIME ZONE $$UTC$$) - make_interval(days => 2) "
        "THEN date_trunc('hour', ts) END), "
        'COUNT(*) FILTER (WHERE ts >= (to_timestamp(%s) AT TIME ZONE $$UTC$$) '
        '- make_interval(days => 2)), '
        "COUNT(DISTINCT CASE WHEN quota_failure AND ts >= "
        "(to_timestamp(%s) AT TIME ZONE $$UTC$$) - make_interval(days => 2) "
        "THEN date_trunc('hour', ts) END), "
        'MAX(ts) FILTER (WHERE quota_failure), '
        "MAX(ts) FILTER (WHERE status IN ('success', 'successful')) "
        'FROM base '
        "WHERE model_id IS NOT NULL AND model_id <> '' "
        'GROUP BY model_id'
    )
    audit_sql = base + (
        'SELECT COUNT(*), '
        "COUNT(*) FILTER (WHERE model_id IS NULL OR model_id = ''), "
        "COUNT(*) FILTER (WHERE (model_id IS NULL OR model_id = '') "
        "AND status = 'failure'), "
        "COUNT(*) FILTER (WHERE (model_id IS NULL OR model_id = '') "
        'AND quota_failure), '
        "COUNT(*) FILTER (WHERE (model_id IS NULL OR model_id = '') "
        "AND model_group = 'auto' AND quota_failure), "
        'COUNT(*) FILTER (WHERE quota_word_unmatched), '
        "COUNT(*) FILTER (WHERE quota_word_unmatched "
        "AND model_id IS NOT NULL AND model_id <> ''), "
        "COUNT(*) FILTER (WHERE quota_word_unmatched "
        "AND (model_id IS NULL OR model_id = '')), "
        'COUNT(*) FILTER (WHERE quota_failure), '
        "COUNT(DISTINCT model_id) FILTER (WHERE model_id IS NOT NULL AND model_id <> '') "
        'FROM base'
    )
    base_params = [escaped, escaped, end_epoch, days, end_epoch]
    deployment_params = base_params + [end_epoch] * 4
    with psycopg.connect(
        urlunsplit((u.scheme, u.netloc, u.path, "", "")),
        connect_timeout=5,
        prepare_threshold=None,
        autocommit=True,
        options="-c statement_timeout=60000 -c default_transaction_read_only=on",
    ) as conn:
        conn.execute('BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY')
        deployment_rows = conn.execute(deployment_sql, deployment_params).fetchall()
        audit_row = conn.execute(audit_sql, base_params).fetchone()
        conn.execute('COMMIT')
    out = []
    for row in deployment_rows:
        out.append({
            "kind": "deployment",
            "model_id": row[0],
            "model_group": row[1],
            "n": int(row[2] or 0),
            "k_raw": int(row[3] or 0),
            "k_capped": int(row[4] or 0),
            "n_train": int(row[5] or 0),
            "k_capped_train": int(row[6] or 0),
            "n_valid": int(row[7] or 0),
            "k_capped_valid": int(row[8] or 0),
            "last_quota_failure_at": (
                row[9].isoformat() + "+00:00" if row[9] else None),
            "last_success_at": (
                row[10].isoformat() + "+00:00" if row[10] else None),
        })
    audit_keys = [
        "attempts", "attempts_missing_model_id", "failures_missing_model_id",
        "quota_failures_missing_model_id",
        "quota_failures_missing_model_id_auto_group",
        "quota_word_unmatched_failures",
        "quota_word_unmatched_with_model_id",
        "quota_word_unmatched_missing_model_id",
        "quota_failures_matched", "deployments_with_model_id",
    ]
    out.append({
        "kind": "audit",
        **{key: int(value or 0) for key, value in zip(audit_keys, audit_row)},
    })
    print(json.dumps(out))
    sys.exit(0)
if mode == "quota":
    # Quota evidence is a count per deployment, aggregated in the database: no
    # row limit can truncate it and no metadata payload leaves PostgreSQL.
    words = json.loads(sys.argv[5]) if len(sys.argv) > 5 else []
    # Escape LIKE metacharacters and the escape character itself so a phrase
    # matches literally rather than broadening into a wildcard search.
    escaped = [
        "%" + str(word).lower().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        for word in words
    ]
    sql = (
        'SELECT model_group, model_id, COUNT(*) '
        'FROM "LiteLLM_SpendLogs" '
        'WHERE "startTime" AT TIME ZONE $$UTC$$ >= CURRENT_TIMESTAMP - make_interval(days => %s) '
        "AND status = 'failure' "
        # LIKE ANY(array) takes no ESCAPE clause in PostgreSQL; unnest the
        # patterns so each one is a plain LIKE with its escape character.
        "AND EXISTS (SELECT 1 FROM unnest(%s::text[]) AS pattern(p) "
        "WHERE LOWER(COALESCE(metadata->'error_information'->>'error_message', '')) "
        "LIKE pattern.p ESCAPE E'\\\\') "
    )
    params = [days, escaped]
    if models:
        sql += 'AND model = ANY(%s) '
        params.append(models)
    sql += 'GROUP BY model_group, model_id'
    with psycopg.connect(
        urlunsplit((u.scheme, u.netloc, u.path, "", "")),
        connect_timeout=5,
        prepare_threshold=None,
        autocommit=True,
        options="-c statement_timeout=60000 -c default_transaction_read_only=on",
    ) as conn:
        rows = conn.execute(sql, params).fetchall() if words else []
    print(json.dumps([
        {"model_group": group, "model_id": identifier, "status": "failure",
         "quota_count": int(count or 0)}
        for group, identifier, count in rows
    ]))
    sys.exit(0)
columns = (
    'request_id, call_type, spend, total_tokens, prompt_tokens, '
    'completion_tokens, "startTime" AS start_time, model, model_id, '
    'model_group, metadata, status, litellm_call_id'
)
# Reliability counts need status and identity, not full metadata.
if mode in ("limits", "traffic", "reliability"):
    columns = (
        'request_id, call_type, spend, total_tokens, prompt_tokens, '
        'completion_tokens, "startTime" AS start_time, model, model_id, '
        'model_group, NULL::jsonb AS metadata, status, litellm_call_id'
    )
sql = (
    'SELECT ' + columns + ' '
    'FROM "LiteLLM_SpendLogs" '
    'WHERE "startTime" AT TIME ZONE $$UTC$$ >= CURRENT_TIMESTAMP - make_interval(days => %s) '
    "AND NOT (status = 'success' AND COALESCE(prompt_tokens, 0) <= 20 "
    "AND COALESCE(completion_tokens, 0) <= 5) "
)
params = [days]
if mode == "calibrate":
    sql += (
        "AND COALESCE(metadata #>> '{routing_decision,tier_litellm_params,reasoning_effort}', '') <> '' "
    )
if models:
    sql += 'AND model = ANY(%s) '
    params.append(models)
sql += 'ORDER BY "startTime" DESC LIMIT %s'
params.append(limit)
with psycopg.connect(
    urlunsplit((u.scheme, u.netloc, u.path, "", "")),
    connect_timeout=5,
    prepare_threshold=None,
    autocommit=True,
    options="-c statement_timeout=60000 -c default_transaction_read_only=on",
) as conn:
    rows = conn.execute(sql, params).fetchall()
out = []
for row in rows:
    start = row[6]
    out.append({
        "request_id": row[0],
        "call_type": row[1],
        "spend": row[2],
        "total_tokens": row[3],
        "prompt_tokens": row[4],
        "completion_tokens": row[5],
        "startTime": start.isoformat() + "+00:00" if start else None,
        "model": row[7],
        "model_id": row[8],
        "model_group": row[9],
        "metadata": row[10],
        "status": row[11],
        "litellm_call_id": row[12],
    })
print(json.dumps(out))
'''


def fetch(days: int = 7, models=None, limit: int = 20000, mode: str = "all",
          runner=subprocess.run, words=(), end_epoch: float | None = None) -> list[dict] | None:
    """Return spend-log rows from PostgreSQL, or ``None`` if the read failed.

    ``models`` is an optional list of upstream model ids.  The rows use the
    same field names as the ``/spend/logs/v2`` payload so calibration, limits
    and traffic guards consume one shape. ``mode`` avoids metadata for limits,
    traffic and reliability, and restricts calibration to rows with effort
    readings. ``quota`` returns ``{model_group, model_id, quota_count}`` per
    deployment, counted in SQL over every failure whose message contains one of
    ``words``, so the count is never truncated by ``limit``.
    ``provider_risk_shadow`` returns per-deployment attempt and quota-failure
    aggregates plus one audit row, for shadow evaluation only.
    """
    request_models = sorted({str(model) for model in models or () if model})
    try:
        completed = runner(
            ["docker", "exec", "-i", litellm_container(), "python", "-",
             str(int(days)), json.dumps(request_models), str(int(limit)), str(mode),
             json.dumps([str(word) for word in words or ()]),
             str(float(end_epoch) if end_epoch else 0)],
            input=DB_SPEND_SCRIPT,
            text=True,
            capture_output=True,
            timeout=90,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    try:
        parsed = json.loads(completed.stdout)
    except ValueError:
        return None
    return parsed if isinstance(parsed, list) else None


def recent(entries, cutoff: datetime, now: datetime | None = None) -> list[dict]:
    """Keep rows newer than ``cutoff`` using the ISO timestamp already emitted."""
    del now
    kept = []
    for entry in entries or []:
        raw = entry.get("startTime")
        if not isinstance(raw, str):
            continue
        try:
            stamp = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            continue
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        if stamp >= cutoff:
            kept.append(entry)
    return kept


DB_WORTH_SCRIPT = r'''
import json, os, sys, time
from urllib.parse import urlsplit, urlunsplit
import psycopg

ids = json.loads(sys.argv[1])
start = float(sys.argv[2])
end = float(sys.argv[3])
u = urlsplit(os.environ["DATABASE_URL"])
# "startTime" is a naive timestamp holding UTC, as DB_SPEND_SCRIPT's
# AT TIME ZONE $$UTC$$ comparison states; bounds arrive as epoch seconds.
sql = (
    'SELECT status, COUNT(*), COALESCE(SUM(spend), 0) '
    'FROM "LiteLLM_SpendLogs" '
    'WHERE model_id = ANY(%s) '
    'AND "startTime" >= (to_timestamp(%s) AT TIME ZONE $$UTC$$) '
    'AND "startTime" < (to_timestamp(%s) AT TIME ZONE $$UTC$$) '
    'GROUP BY status'
)
with psycopg.connect(
    urlunsplit((u.scheme, u.netloc, u.path, "", "")),
    connect_timeout=5,
    prepare_threshold=None,
    autocommit=True,
    options="-c statement_timeout=60000 -c default_transaction_read_only=on",
) as conn:
    rows = conn.execute(sql, [ids, start, end]).fetchall()
print(json.dumps([
    {"status": status, "calls": int(count or 0), "spend": float(spend or 0)}
    for status, count, spend in rows
]))
'''


def spend_between(deployment_ids, start: float, end: float,
                  runner=subprocess.run) -> dict | None:
    """LiteLLM spend-log USD for ``deployment_ids`` in ``[start, end)``.

    Aggregated in PostgreSQL by status, so no row limit truncates a busy
    window. ``success_usd`` is the worth a subscription window delivered
    at list prices; ``failure_usd`` is reported beside it, never folded
    in. ``None`` means the read failed or there is nothing to attribute
    spend to -- unmeasured, not zero.
    """
    ids = sorted({str(dep) for dep in deployment_ids or () if dep})
    if not ids or end <= start:
        return None
    try:
        completed = runner(
            ["docker", "exec", "-i", litellm_container(), "python", "-",
             json.dumps(ids), repr(float(start)), repr(float(end))],
            input=DB_WORTH_SCRIPT,
            text=True,
            capture_output=True,
            timeout=90,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    try:
        rows = json.loads(completed.stdout)
    except ValueError:
        return None
    if not isinstance(rows, list):
        return None
    out = {"success_usd": 0.0, "failure_usd": 0.0, "calls": 0,
           "deployments": len(ids)}
    for row in rows:
        if not isinstance(row, dict):
            continue
        out["calls"] += int(row.get("calls") or 0)
        key = "success_usd" if row.get("status") == "success" else "failure_usd"
        out[key] += float(row.get("spend") or 0.0)
    return out


DB_HOURLY_SCRIPT = r'''
import json, os, sys, time
from urllib.parse import urlsplit, urlunsplit
import psycopg
days = int(sys.argv[1])
u = urlsplit(os.environ["DATABASE_URL"])
sql = (
    "SELECT date_trunc('hour', \"startTime\" AT TIME ZONE $$UTC$$ "
    "AT TIME ZONE $$Asia/Seoul$$) AS h, "
    "COALESCE(SUM(total_tokens), 0) "
    'FROM "LiteLLM_SpendLogs" '
    'WHERE "startTime" AT TIME ZONE $$UTC$$ >= '
    "CURRENT_TIMESTAMP - make_interval(days => %s) "
    "AND status = 'success' GROUP BY h ORDER BY h"
)
with psycopg.connect(
    urlunsplit((u.scheme, u.netloc, u.path, "", "")),
    connect_timeout=5,
    prepare_threshold=None,
    autocommit=True,
    options="-c statement_timeout=60000 -c default_transaction_read_only=on",
) as conn:
    rows = conn.execute(sql, [days]).fetchall()
print(json.dumps([[r[0].isoformat(), float(r[1] or 0)] for r in rows]))
'''


def hourly_tokens(days: int = 35, runner=subprocess.run):
    """``[(epoch_seconds, tokens)]`` hourly success demand, or None.

    Aggregated in PostgreSQL by KST hour: at most ``days * 24`` rows,
    no row limit truncates it. Feeds ``demand.fit_demand``; ``None``
    means unmeasured and the fixed profile fallback applies.
    """
    try:
        completed = runner(
            ["docker", "exec", "-i", litellm_container(), "python", "-",
             str(int(days))],
            input=DB_HOURLY_SCRIPT, text=True, capture_output=True,
            timeout=90)
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    try:
        rows = json.loads(completed.stdout)
    except ValueError:
        return None
    if not isinstance(rows, list):
        return None
    from datetime import timedelta, timezone
    kst = timezone(timedelta(hours=9))
    out = []
    for row in rows:
        try:
            stamp = datetime.fromisoformat(str(row[0]))
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=kst)
            out.append((stamp.timestamp(), float(row[1])))
        except (TypeError, ValueError, IndexError):
            continue
    return out or None


DB_FALLBACK_SCRIPT = r'''
import json, os, sys, time
from urllib.parse import urlsplit, urlunsplit
import psycopg
days = int(sys.argv[1])
u = urlsplit(os.environ["DATABASE_URL"])
fallback = (
    "(COALESCE((metadata->>'attempted_fallbacks')::int, 0) > 0 "
    "OR COALESCE(metadata->'routing_decision'->>'cause', '') "
    "LIKE '%%fallback%%')"
)
sql = (
    "SELECT model, COALESCE(SUM(total_tokens), 0), "
    "COALESCE(SUM(total_tokens) FILTER (WHERE " + fallback + "), 0) "
    'FROM "LiteLLM_SpendLogs" '
    'WHERE "startTime" AT TIME ZONE $$UTC$$ >= '
    "CURRENT_TIMESTAMP - make_interval(days => %s) "
    "AND status = 'success' GROUP BY model"
)
with psycopg.connect(
    urlunsplit((u.scheme, u.netloc, u.path, "", "")),
    connect_timeout=5,
    prepare_threshold=None,
    autocommit=True,
    options="-c statement_timeout=60000 -c default_transaction_read_only=on",
) as conn:
    rows = conn.execute(sql, [days]).fetchall()
print(json.dumps([[r[0], float(r[1] or 0), float(r[2] or 0)] for r in rows]))
'''


def fallback_shares(days: int = 7, runner=subprocess.run):
    """``{upstream model: fallback token share}`` over ``days``, or None.

    A call counts as fallback-drawn when LiteLLM attempted fallbacks
    before it succeeded or the routing decision cause names a
    fallback (classifier/health/default). Aggregated in PostgreSQL.
    ``None`` means unmeasured: no reserve is invented.
    """
    try:
        completed = runner(
            ["docker", "exec", "-i", litellm_container(), "python", "-",
             str(int(days))],
            input=DB_FALLBACK_SCRIPT, text=True, capture_output=True,
            timeout=90)
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    try:
        rows = json.loads(completed.stdout)
    except ValueError:
        return None
    if not isinstance(rows, list):
        return None
    out = {}
    for row in rows:
        try:
            model, total, fallback = str(row[0]), float(row[1]), float(row[2])
        except (TypeError, ValueError, IndexError):
            continue
        if total > 0:
            out[model] = min(1.0, max(0.0, fallback / total))
            out[model.rsplit("/", 1)[-1]] = out[model]
    return out or None


RUNAWAY_MIN_COMPLETION = 8192
RUNAWAY_CAP_VALUES = (8192, 16384, 32768, 65536, 131072)


def is_runaway_row(completion_tokens, reasoning_tokens, content_chars=None) -> bool:
    """Whether one successful row shows the reasoning-runaway shape.

    SpendLogs carries no ``finish_reason`` and no requested ``max_tokens``
    for the serving group (checked 2026-12-30 over 84,595 successful rows
    from the prior 2 days: neither field appears in ``metadata`` or
    ``response``), so truncation is read from two proxies:

    - all-reasoning output: at least ``RUNAWAY_MIN_COMPLETION`` completion
      tokens and reasoning tokens covering all of them, so the model
      thought until it stopped and answered nothing; and
    - exact power-of-two cap pile-up with no answer content: completion
      tokens landing exactly on a common client/provider cap while the
      response carries no content. A long answer that fills a client
      cap is answered generation, not a loop, so the cap alone never
      condemns a row with content (adversarial review 2026-12-30: of
      14 non-router cap-only rows in the incident window, the single
      row with content was exactly that shape).

    A normal long answer is neither: 57,874 completion tokens with 1,000
    reasoning tokens is long generation, not a loop, and a fixed
    ``completion_tokens >= 16384`` rule would have condemned it (that
    group ran 5.41% past 16384 over 7 days with no cap pile-up).
    ``DB_RUNAWAY_SCRIPT`` mirrors this predicate in SQL.
    """
    try:
        completion = int(completion_tokens or 0)
    except (TypeError, ValueError):
        return False
    if completion < RUNAWAY_MIN_COMPLETION:
        return False
    if completion in RUNAWAY_CAP_VALUES and not content_chars:
        return True
    try:
        reasoning = int(reasoning_tokens or 0)
    except (TypeError, ValueError):
        return False
    return reasoning >= completion


DB_RUNAWAY_SCRIPT = r'''
import json, os, sys, time
from urllib.parse import urlsplit, urlunsplit
import psycopg
days = int(sys.argv[1])
u = urlsplit(os.environ["DATABASE_URL"])
reasoning = (
    "CASE WHEN metadata->'usage_object'->'completion_tokens_details'"
    "->>'reasoning_tokens' ~ '^[0-9]+$' "
    "THEN (metadata->'usage_object'->'completion_tokens_details'"
    "->>'reasoning_tokens')::bigint ELSE 0 END"
)
content_len = (
    "COALESCE(length(response->'choices'->0->'message'->>'content'), 0)"
)
runaway = (
    "((COALESCE(completion_tokens, 0) IN (8192, 16384, 32768, 65536, 131072) "
    "AND " + content_len + " = 0) "
    "OR (COALESCE(completion_tokens, 0) >= 8192 AND " + reasoning +
    " >= completion_tokens))"
)
sql = (
    "SELECT model_group, COUNT(*), "
    "COUNT(*) FILTER (WHERE " + runaway + ") "
    'FROM "LiteLLM_SpendLogs" '
    'WHERE "startTime" AT TIME ZONE $$UTC$$ >= '
    "CURRENT_TIMESTAMP - make_interval(days => %s) "
    "AND status IN ('success', 'successful') "
    "AND model_group IS NOT NULL AND model_group <> '' "
    "GROUP BY model_group"
)
with psycopg.connect(
    urlunsplit((u.scheme, u.netloc, u.path, "", "")),
    connect_timeout=5,
    prepare_threshold=None,
    autocommit=True,
    options="-c statement_timeout=60000 -c default_transaction_read_only=on",
) as conn:
    rows = conn.execute(sql, [days]).fetchall()
print(json.dumps([
    {"model_group": r[0], "n": int(r[1] or 0), "runaway": int(r[2] or 0)}
    for r in rows
]))
'''


def terminal_runaway(days: int = 7, runner=subprocess.run):
    """``{model_group: {n, runaway}}`` successful-row counts, or ``None``.

    Aggregated in PostgreSQL over ``days`` so no row limit truncates a
    busy window. ``runaway`` counts rows matching ``is_runaway_row``.
    ``None`` means the read failed: unmeasured, and the caller must not
    treat absence of failure evidence as qualification (ADR 0039).
    """
    try:
        completed = runner(
            ["docker", "exec", "-i", litellm_container(), "python", "-",
             str(int(days))],
            input=DB_RUNAWAY_SCRIPT, text=True, capture_output=True,
            timeout=90)
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    try:
        rows = json.loads(completed.stdout)
    except ValueError:
        return None
    if not isinstance(rows, list):
        return None
    out = {}
    for row in rows:
        if not isinstance(row, dict) or not row.get("model_group"):
            continue
        out[str(row["model_group"])] = {
            "n": int(row.get("n") or 0),
            "runaway": int(row.get("runaway") or 0),
        }
    return out
