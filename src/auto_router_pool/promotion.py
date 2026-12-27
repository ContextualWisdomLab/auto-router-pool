"""Atomic promotion receipts for a validated routing plan.

A merge is not a deployment, and a sync is not a deployment. This module writes
neither: it checks the conditions under which a reviewed plan may be published,
and it records what the *next naturally scheduled* job actually read back.

The publish path is a compare-and-swap. The plan names the incumbent's config
digest; if the live gateway no longer carries that digest, the promotion aborts
before writing, because another writer moved the configuration. After the write
the applied digest is read again; a mismatch restores the incumbent and reports
the failure instead of leaving a partial plan live.

A scheduled receipt is accepted only when the run was triggered by the schedule,
started in UTC at or after the promotion, exited successfully, and both the
applied and read-back digests equal the reviewed plan. A manual run is not
evidence of the next scheduled load, and a sync alone proves nothing.

Cohort gates are predeclared stop thresholds, not an after-the-fact judgement.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from fractions import Fraction


class PromotionError(ValueError):
    """A promotion precondition is not met; nothing is published."""


PLAN_FIELDS = (
    "revision", "plan_digest", "config_digest", "incumbent_revision",
    "incumbent_config_digest", "promoted_at", "cohort", "stop",
)
STOP_FIELDS = (
    "capability_violations", "reliability_drop", "latency_p95_ratio",
    "cost_ratio", "unknown_configured_state",
)


def canonical(value) -> str:
    """Deterministic JSON for a digest, independent of key insertion order."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def config_digest(config) -> str:
    """SHA-256 of the exact configuration object, not of a rendered summary."""
    return "sha256:" + hashlib.sha256(canonical(config).encode("utf-8")).hexdigest()


def validate_plan(plan: dict) -> dict:
    """Refuse a plan that cannot be audited or rolled back.

    ``promoted_at`` must be an unambiguous instant (an ISO timestamp with a
    UTC offset). The scheduled readback compares every receipt against it, so a
    plan whose start cannot be read is refused here, before ``promote`` reads or
    writes anything, rather than being published and then failing its proof.
    """
    if not isinstance(plan, dict):
        raise PromotionError("plan_not_an_object")
    missing = [name for name in PLAN_FIELDS if not plan.get(name)]
    if missing:
        raise PromotionError("plan_missing:" + ",".join(missing))
    missing = [name for name in STOP_FIELDS if name not in plan["stop"]]
    if missing:
        raise PromotionError("stop_missing:" + ",".join(missing))
    try:
        _instant(plan["promoted_at"])
    except (ValueError, OverflowError):
        raise PromotionError("promotion_start_invalid") from None
    if plan["revision"] == plan["incumbent_revision"]:
        raise PromotionError("revision_not_forward")
    if plan["config_digest"] == plan["incumbent_config_digest"]:
        raise PromotionError("config_digest_unchanged")
    return plan


def _git(repo, *args) -> subprocess.CompletedProcess:
    """Run Git in the selected repository and capture output without raising on a nonzero exit."""
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True, text=True, check=False,
    )


def checkout_receipt(repo, revision: str, incumbent_revision: str | None = None,
                     run=_git) -> dict:
    """Prove the authorized checkout is exactly the reviewed revision.

    ``git status --porcelain`` must be empty: a dirty or untracked file is an
    unrelated change the promotion would otherwise carry. When an incumbent is
    named, the reviewed revision must descend from it, so the merge is a
    fast-forward rather than a rewrite.
    """
    head = run(repo, "rev-parse", "HEAD")
    if head.returncode != 0:
        raise PromotionError("checkout_unreadable")
    actual = head.stdout.strip()
    if actual != revision:
        raise PromotionError("revision_mismatch")
    status = run(repo, "status", "--porcelain")
    if status.returncode != 0:
        raise PromotionError("checkout_unreadable")
    if status.stdout.strip():
        raise PromotionError("dirty_checkout")
    fast_forward = None
    if incumbent_revision:
        ancestry = run(
            repo, "merge-base", "--is-ancestor", incumbent_revision, revision
        )
        if ancestry.returncode != 0:
            raise PromotionError("not_fast_forward")
        fast_forward = True
    return {
        "revision": revision,
        "clean": True,
        "fast_forward": fast_forward,
    }


def promote(client, plan: dict, read, write, restore) -> dict:
    """Publish one reviewed plan with a compare-and-swap and readback.

    ``read`` returns the live configuration object, ``write`` publishes the
    reviewed plan, and ``restore`` puts the incumbent back. The functions are
    injected so the swap can be tested without a gateway. The write is never
    attempted when the live digest is not the one the plan reviewed.
    """
    validate_plan(plan)
    before = config_digest(read(client))
    if before != plan["incumbent_config_digest"]:
        return {
            "applied": False,
            "reason": "incumbent_changed",
            "observed_digest": before,
        }
    write(client, plan)
    after = config_digest(read(client))
    if after != plan["config_digest"]:
        restore(client, plan)
        restored = config_digest(read(client))
        return {
            "applied": False,
            "reason": "readback_mismatch",
            "observed_digest": after,
            "restored": restored == plan["incumbent_config_digest"],
            "restored_digest": restored,
        }
    return {
        "applied": True,
        "revision": plan["revision"],
        "config_digest": after,
    }


# The fraction belongs to the time of day: ``HH:MM:SS`` must follow the date-time
# separator. A character before ``HH`` that is a sign or a digit means the
# ``HH:MM:SS`` is a UTC offset (``+01:00:00``), whose fraction is not accepted.
_FRACTION = re.compile(r"(?<=[^-+0-9][0-9]{2}:[0-9]{2}:[0-9]{2})[.,]([0-9]+)")
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
# Failure causes in the one order a receipt reports them, so a reason string
# never depends on which check ran first or on input order.
_PROBLEM_ORDER = ("exit_status", "revision", "applied_digest", "readback_digest")


def _instant(value) -> Fraction:
    """Parse an unambiguous timestamp to exact UTC seconds since the epoch.

    The fractional second is read from the text as a rational number instead of
    being handed to ``datetime.fromisoformat``: that parser accepts seven or more
    fractional digits only from Python 3.11 and then truncates them to
    microseconds, so ``.0000001Z`` and ``.0000009Z`` collapsed to one instant on
    3.11+ and were refused on 3.10. Parsing the fraction here makes the order of
    two starts, and their order against ``promoted_at``, identical on every
    supported Python. The accepted grammar is an ISO date and time, an optional
    fraction of the time-of-day second (``.`` or ``,`` and digits, extended
    ``HH:MM:SS.f`` only), and a UTC offset that is ``Z`` or ``+/-HH:MM`` with
    optional whole ``:SS``. A fraction of the offset (``+01:00:00.5``) is not
    read as a fraction of the time, which would shift the instant by the offset's
    seconds; it is refused. A missing value, a missing UTC offset, or a fraction
    in any other position raises ``ValueError``.
    """
    if not isinstance(value, str):
        raise ValueError("timestamp_missing")
    fraction = Fraction(0)
    match = _FRACTION.search(value)
    if match:
        digits = match.group(1)
        fraction = Fraction(int(digits), 10 ** len(digits))
        value = value[:match.start()] + value[match.end():]
    if re.search(r"[.,]", value):
        raise ValueError("timestamp_fraction_unsupported")
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    parsed = datetime.fromisoformat(value)
    if parsed.utcoffset() is None:
        raise ValueError("timestamp_missing_timezone")
    delta = parsed.astimezone(timezone.utc) - _EPOCH
    return Fraction(delta.days * 86400 + delta.seconds) + fraction


def _problems(item: dict, plan: dict) -> list[str]:
    """Why one scheduled receipt does not prove the reviewed plan, in fixed order."""
    failed = {
        "exit_status": item.get("exit_status") != 0,
        "revision": item.get("revision") != plan["revision"],
        "applied_digest": item.get("applied_digest") != plan["config_digest"],
        "readback_digest": item.get("readback_digest") != plan["config_digest"],
    }
    return [name for name in _PROBLEM_ORDER if failed[name]]


def _receipt_key(item: dict) -> str:
    """A stable text key for a receipt, so choosing among equals ignores input order."""
    return json.dumps(item, sort_keys=True, default=repr, ensure_ascii=False)


def scheduled_receipt(receipts, plan: dict) -> dict:
    """The first naturally scheduled run that read the reviewed plan.

    Manual runs, disabled workflows and a run that started before the promotion
    are not this receipt. The next scheduled run is the one that proves the
    default branch was actually loaded, so the caller does not force-run the
    scheduler to manufacture evidence.

    Receipts are ordered by their exact started instant (see ``_instant``). A
    scheduled row that is not an object, or whose start cannot be read, fails
    closed (``scheduled_receipt_invalid`` / ``scheduled_start_invalid``): it
    could be the earliest run, so a later success must not hide it.

    Several scheduled runs can share the earliest instant, and then time cannot
    tell them apart, so the result must not depend on input order:

    * all of them prove the plan: verified, reporting the receipt with the
      smallest stable key;
    * none does: not verified, ``reason`` is every distinct cause joined by
      ``+`` in fixed order, and no receipt is selected;
    * they disagree: not verified with ``equal_earliest_conflict`` and no
      receipt is selected.
    """
    validate_plan(plan)
    promoted = _instant(plan["promoted_at"])
    eligible = []
    try:
        rows = iter(() if receipts is None else receipts)
    except TypeError:
        return {"verified": False, "reason": "scheduled_receipt_invalid",
                "receipt": None}
    for item in rows:
        if not isinstance(item, dict):
            return {"verified": False, "reason": "scheduled_receipt_invalid",
                    "receipt": None}
        if item.get("trigger") != "schedule":
            continue
        try:
            started = _instant(item.get("started_at"))
        except (ValueError, OverflowError):
            return {"verified": False, "reason": "scheduled_start_invalid",
                    "receipt": None}
        if started >= promoted:
            eligible.append((started, item))
    if not eligible:
        return {"verified": False, "reason": "no_scheduled_run", "receipt": None}
    earliest = min(started for started, _ in eligible)
    group = [item for started, item in eligible if started == earliest]
    causes = [_problems(item, plan) for item in group]
    if not any(causes):
        return {"verified": True, "reason": "ok",
                "receipt": min(group, key=_receipt_key)}
    if len(group) == 1:
        return {"verified": False, "reason": "+".join(causes[0]),
                "receipt": group[0]}
    if all(causes):
        union = {name for cause in causes for name in cause}
        return {"verified": False,
                "reason": "+".join(n for n in _PROBLEM_ORDER if n in union),
                "receipt": None}
    return {"verified": False, "reason": "equal_earliest_conflict",
            "receipt": None}


def cohort_decision(metrics: dict, stop: dict) -> dict:
    """Expand or restore the incumbent from predeclared stop thresholds.

    A missing metric is ``unknown_configured_state``: an unobserved cohort is
    not a healthy one, and a promotion that cannot see its own state stops
    rather than expanding.
    """
    breaches = []
    if (metrics.get("capability_violations") or 0) > stop["capability_violations"]:
        breaches.append("capability_violations")
    if metrics.get("reliability_drop") is None:
        breaches.append("unknown_configured_state")
    elif metrics["reliability_drop"] > stop["reliability_drop"]:
        breaches.append("reliability_drop")
    latency = metrics.get("latency_p95_ratio")
    if latency is None:
        if "unknown_configured_state" not in breaches:
            breaches.append("unknown_configured_state")
    elif latency > stop["latency_p95_ratio"]:
        breaches.append("latency_p95_ratio")
    cost = metrics.get("cost_ratio")
    if cost is None:
        if "unknown_configured_state" not in breaches:
            breaches.append("unknown_configured_state")
    elif cost > stop["cost_ratio"]:
        breaches.append("cost_ratio")
    if stop["unknown_configured_state"] and metrics.get("configured") is False:
        breaches.append("unknown_configured_state")
    return {
        "decision": "restore" if breaches else "expand",
        "breaches": sorted(set(breaches)),
    }
