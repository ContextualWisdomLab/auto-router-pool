#!/usr/bin/env python3
"""Today's spend, split between the router pool and everything else.

The pool's purpose is that traffic lands on the cheapest model that clears the
quality floor. That claim is only checkable against the gateway's own ledger, so
this prints the share each served model took, with the router groups separated
from direct calls: a spike inside `auto` is the pool concentrating, a spike
elsewhere is a client naming an expensive model itself.

Usage: scripts/spend-share.py [YYYY-MM-DD]
Reads LITELLM_MASTER_KEY from the environment or from the gateway's .env file.
"""

from __future__ import annotations

import collections
import datetime
import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

GATEWAY = os.environ.get("GATEWAY_URL", "http://127.0.0.1:4000")
ROUTERS = {"auto", "auto-strix", "auto-classify", "auto-advisor", "auto-security"}
ENV_FILE = Path(os.environ.get("GATEWAY_ENV", Path.home() / ".config/agent-gateway/.env"))


def token() -> str:
    key = os.environ.get("LITELLM_MASTER_KEY")
    if key:
        return key
    for line in ENV_FILE.read_text().splitlines():
        if line.startswith("LITELLM_MASTER_KEY="):
            return line.split("=", 1)[1].strip().strip("\"'")
    raise SystemExit("LITELLM_MASTER_KEY is not set")


def rows(day: str) -> list[dict]:
    # ``end_date`` is exclusive, so the window is the day itself.
    following = (datetime.date.fromisoformat(day) + datetime.timedelta(days=1)).isoformat()
    query = urllib.parse.urlencode(
        {"start_date": day, "end_date": following, "page_size": 500}
    )
    request = urllib.request.Request(
        f"{GATEWAY}/spend/logs/v2?{query}", headers={"Authorization": f"Bearer {token()}"}
    )
    body = json.load(urllib.request.urlopen(request, timeout=90))
    return body if isinstance(body, list) else body.get("data", [])


def main() -> int:
    day = sys.argv[1] if len(sys.argv) > 1 else datetime.date.today().isoformat()
    entries = rows(day)
    spend: collections.Counter = collections.Counter()
    calls: collections.Counter = collections.Counter()
    for entry in entries:
        group = str(entry.get("model_group") or "?")
        spend[group] += float(entry.get("spend") or 0)
        calls[group] += 1
    total = sum(spend.values())
    pool = sum(value for group, value in spend.items() if group in ROUTERS)
    print(f"{day}: {len(entries)} calls, ${total:.4f}")
    print(f"  pool   ${pool:.4f}  {100 * pool / total if total else 0:.1f}%  "
          f"{sum(n for g, n in calls.items() if g in ROUTERS)} calls")
    for group, value in spend.most_common(10):
        kind = "pool " if group in ROUTERS else "other"
        share = 100 * value / total if total else 0
        print(f"  {kind} {group:26s} ${value:8.4f} {share:5.1f}%  {calls[group]:4d} calls")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
