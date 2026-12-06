"""Deterministic receipts for a compiled routing plan.

A plan is only auditable if two runs can be compared field by field. This
module writes the comparison, never a policy:

* ``tier_diff`` reports which tiers added, removed, re-ordered or re-runged a
  member between two plans, with sorted keys so the same pair always serialises
  the same way;
* ``role_feasibility`` reports the chosen model per role, its measured slack
  above every floor coordinate, any coordinate it did not measure, its
  measured capacity and the source of the price the role was ordered by;
* ``price_source`` names the authority behind a price -- what the gateway
  billed, the pinned list price, or the benchmark ladder -- because two plans
  can differ only in where a number came from.

Nothing here ranks a candidate or relaxes a constraint. It only makes an
existing decision legible.
"""
from __future__ import annotations


def price_source(model, effort=None, ladders=None, prices=None,
                 measured=None, scored_via=()) -> str:
    """Where the price ordering this model came from.

    The sources are the ones ``tiers._run_cost`` uses, in the same authority
    order. ``scored_via`` means the ladder was borrowed from a base model:
    scores may be borrowed, a bill may not, so such a model is ``unpriced``.
    """
    if model in (measured or {}):
        return "measured"
    if model in (prices or {}):
        return "pinned"
    if model in set(scored_via or ()):
        return "unpriced"
    variants = (ladders or {}).get(model) or {}
    if not variants:
        return "unpriced"
    return "ladder"


def role_feasibility(assigned, floors, capacities=None, rates=None,
                     prices=None, ladders=None, measured=None,
                     scored_via=()) -> dict:
    """``{role: receipt}`` for every role of a solved assignment.

    ``assigned`` is :func:`assign.roles`'s return value. ``floors`` maps a role
    to its floor: a construct vector when the task scale exists, otherwise the
    serving index. A negative slack or a missing construct is reported as
    ``feasible: False``; nothing is clamped to zero, because a below-floor value
    rounded up would hide the very constraint that rejected a candidate.
    """
    report = {}
    for role in sorted(assigned or {}):
        value = assigned[role]
        if not value:
            report[role] = {
                "feasible": False,
                "reason": "no admissible candidate",
            }
            continue
        model, _, index, rung = value
        dims = (rung or {}).get("dims") or {}
        floor = (floors or {}).get(role)
        missing: list[str] = []
        slack: dict[str, float] = {}
        if isinstance(floor, dict):
            missing = sorted(name for name in floor if name not in dims)
            slack = {
                name: round(dims[name] - floor[name], 3)
                for name in sorted(floor)
                if name in dims
            }
        elif isinstance(floor, (int, float)) and index is not None:
            slack = {"intel": round(index - float(floor), 3)}
        capacity = (capacities or {}).get(model) or {}
        rate = (rates or {}).get(model) or {}
        report[role] = {
            "model": model,
            "effort": (rung or {}).get("effort"),
            "feasible": not missing and all(value >= 0 for value in slack.values()),
            "index": None if index is None else round(index, 3),
            "floor": floor,
            "slack": slack,
            "missing_evidence": missing,
            "capacity": {
                name: capacity[name]
                for name in ("tpm", "rpm", "turns")
                if capacity.get(name) is not None
            },
            "success": (
                None if rate.get("rate") is None else round(float(rate["rate"]), 3)
            ),
            "price_source": price_source(
                model, (rung or {}).get("effort"), ladders, prices,
                measured, scored_via,
            ),
        }
    return report


def tier_diff(before, after) -> dict:
    """Deterministic difference between two tier plans.

    A plan is ``{router: {tier: [(model, effort)]}}``.

    A reordering is reported because a tier is a fallback list: the same members
    tried in a different order is a different price decision. Every list is
    sorted by model or by tier name, so an unchanged plan yields exactly
    ``{"changed": False, "routers": {}}`` and a changed one yields the same JSON
    on every run.
    """
    before = before or {}
    after = after or {}
    routers = {}
    for router in sorted(set(before) | set(after)):
        was = before.get(router) or {}
        now = after.get(router) or {}
        tiers = {}
        for tier in sorted(set(was) | set(now)):
            old = dict(was.get(tier) or [])
            new = dict(now.get(tier) or [])
            added = [model for model in sorted(new) if model not in old]
            removed = [model for model in sorted(old) if model not in new]
            changed = [
                {"model": model, "from": old[model], "to": new[model]}
                for model in sorted(new)
                if model in old and old[model] != new[model]
            ]
            shared_was = [model for model, _ in (was.get(tier) or []) if model in new]
            shared_now = [model for model, _ in (now.get(tier) or []) if model in old]
            reordered = shared_was != shared_now
            if not (added or removed or changed or reordered):
                continue
            tiers[tier] = {
                "added": added,
                "removed": removed,
                "changed": changed,
                "reordered": reordered,
            }
        if tiers:
            routers[router] = tiers
    return {"changed": bool(routers), "routers": routers}
