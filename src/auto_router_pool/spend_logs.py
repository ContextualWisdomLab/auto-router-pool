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
import json, os, sys
from urllib.parse import urlsplit, urlunsplit
import psycopg

days = int(sys.argv[1])
models = json.loads(sys.argv[2])
limit = int(sys.argv[3])
mode = sys.argv[4] if len(sys.argv) > 4 else "all"
u = urlsplit(os.environ["DATABASE_URL"])
columns = (
    'request_id, call_type, spend, total_tokens, prompt_tokens, '
    'completion_tokens, "startTime" AS start_time, model, model_id, '
    'model_group, metadata, status, litellm_call_id'
)
if mode in ("limits", "traffic"):
    columns = (
        'request_id, call_type, spend, total_tokens, prompt_tokens, '
        'completion_tokens, "startTime" AS start_time, model, model_id, '
        'model_group, NULL::jsonb AS metadata, status, litellm_call_id'
    )
elif mode == "reliability":
    # Quota-exhaustion evidence is read from failed rows' metadata
    # (error_information.error_message), so keep the metadata column instead of
    # NULLing it: NULL metadata makes ``quota_exhausted`` always False and the
    # whole provider-risk dimension unreachable on the DB path.
    columns = (
        'request_id, call_type, spend, total_tokens, prompt_tokens, '
        'completion_tokens, "startTime" AS start_time, model, model_id, '
        'model_group, metadata, status, litellm_call_id'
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
          runner=subprocess.run) -> list[dict] | None:
    """Return spend-log rows from PostgreSQL, or ``None`` if the read failed.

    ``models`` is an optional list of upstream model ids.  The rows use the
    same field names as the ``/spend/logs/v2`` payload so calibration, limits
    and traffic guards consume one shape.  ``mode`` lets callers avoid reading
    the large metadata column (limits/traffic) or restrict the query to rows
    that actually carry an effort reading (calibrate).
    """
    request_models = sorted({str(model) for model in models or () if model})
    try:
        completed = runner(
            ["docker", "exec", "-i", litellm_container(), "python", "-",
             str(int(days)), json.dumps(request_models), str(int(limit)), str(mode)],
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
