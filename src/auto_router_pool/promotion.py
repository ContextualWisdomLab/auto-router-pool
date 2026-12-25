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
import subprocess
from datetime import datetime, timezone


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
    """Refuse a plan that cannot be audited or rolled back."""
    if not isinstance(plan, dict):
        raise PromotionError("plan_not_an_object")
    missing = [name for name in PLAN_FIELDS if not plan.get(name)]
    if missing:
        raise PromotionError("plan_missing:" + ",".join(missing))
    missing = [name for name in STOP_FIELDS if name not in plan["stop"]]
    if missing:
        raise PromotionError("stop_missing:" + ",".join(missing))
    if plan["revision"] == plan["incumbent_revision"]:
        raise PromotionError("revision_not_forward")
    if plan["config_digest"] == plan["incumbent_config_digest"]:
        raise PromotionError("config_digest_unchanged")
    return plan


def _git(repo, *args) -> subprocess.CompletedProcess:
    """Auto-generated docstring."""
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


def _utc(value: str | None) -> datetime:
    """Parse an unambiguous instant and normalize it to UTC."""
    if not isinstance(value, str):
        raise ValueError("timestamp_missing")
    parsed = datetime.fromisoformat(value.removesuffix("Z") + "+00:00"
                                    if value.endswith("Z") else value)
    if parsed.utcoffset() is None:
        raise ValueError("timestamp_missing_timezone")
    return parsed.astimezone(timezone.utc)


def scheduled_receipt(receipts, plan: dict) -> dict:
    """The first naturally scheduled run that read the reviewed plan.

    Manual runs, disabled workflows and a run that started before the promotion
    are not this receipt. The next scheduled run is the one that proves the
    default branch was actually loaded, so the caller does not force-run the
    scheduler to manufacture evidence.

    Receipts are ordered by their started instant (UTC). When several scheduled
    runs share the earliest instant at or after the promotion they cannot be
    distinguished by time alone: if they disagree about whether the run read the
    reviewed plan cleanly, verification is fail-closed (verified=False) instead
    of letting the result depend on input order.
    """
    validate_plan(plan)
    try:
        promoted = _utc(plan["promoted_at"])
    except (ValueError, OverflowError):
        raise PromotionError("promotion_start_invalid") from None
    ordered = []
    for item in receipts or ():
        if item.get("trigger") != "schedule":
            continue
        try:
            started = _utc(item.get("started_at"))
        except (ValueError, OverflowError):
            return {"verified": False, "reason": "scheduled_start_invalid",
                    "receipt": None}
        if started >= promoted:
            ordered.append((started, item))
    if not ordered:
        return {"verified": False, "reason": "no_scheduled_run", "receipt": None}
    ordered.sort(key=lambda pair: pair[0])
    earliest = ordered[0][0]
    earliest_group = [item for started, item in ordered if started == earliest]

    results = []
    for item in earliest_group:
        problems = []
        if item.get("exit_status") != 0:
            problems.append("exit_status")
        if item.get("revision") != plan["revision"]:
            problems.append("revision")
        if item.get("applied_digest") != plan["config_digest"]:
            problems.append("applied_digest")
        if item.get("readback_digest") != plan["config_digest"]:
            problems.append("readback_digest")
        results.append((not problems,
                        "ok" if not problems else "+".join(problems), item))
    # Receipts at the same earliest instant are indistinguishable by time. If
    # they disagree, fail closed so the result cannot depend on input order.
    if len({verified for verified, _, _ in results}) > 1:
        return {
            "verified": False,
            "reason": "equal_earliest_conflict",
            "receipt": earliest_group[0],
        }
    verified, reason, item = results[0]
    return {"verified": verified, "reason": reason, "receipt": item}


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
