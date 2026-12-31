"""Failure-driven escalation: runtime ladder and next-solve inputs.

Two paths, one measured roster:

**Runtime path.** A failed request escalates only through what LiteLLM already
serves: the tier's own fallback list (``tier_model_configs``) and the
router-level tier handoffs. This module never writes a deployment setting; it
derives, for each published tier, the escalation chain a failed request would
climb and reports where the published fallback graph cannot express that climb
(``escalation_blocked``). The runtime contract is:

- one failed call retries the same tier's next entry (LiteLLM's own fallback),
- a tier exhausted hands off to the next tier (``apply.ensure_tier_fallbacks``),
- the taxonomy fixes which direction is "up": quality ascends
  ``T_SIMPLE < T_CHAT < T_CODE_LOW < T_CODE < T_OPS < FRONTIER_LOW <
  FRONTIER``; media tiers are terminal and never escalate to text.

**Refresh path.** The same failures are recorded per tick into
``<home>/escalation-failures.json`` and compiled into the next solve as inputs
of the *same* linear program, never as a post-filter:

- a quality miss raises the tier's floor by one measured resolution step per
  recorded miss band (``assign.resolution``, never a written-down constant),
- a rung whose failure share the log measured becomes a cost multiplier in the
  objective, like the existing reliability rate,
- a (group, effort) combination measured as never answering is excluded, the
  same rule ``spend_logs`` already applies pool-wide.

Nothing here removes a model by name or suffix, and a missing history file is
an empty history, not an outage.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import NamedTuple

from .capabilities import EFFORT_ORDER

# Escalation direction over the task taxonomy, weakest to strongest. Media
# tiers are excluded: a generator cannot answer a text request, so a failed
# image or video task has no text rung to climb to.
TASK_ESCALATION_ORDER = (
    "명시 정보 추출·단순 분류·고정 규칙 처리",
    "대화·요약·번역·창작 텍스트",
    "코드 작업 낮은 노력",
    "코드·데이터·도구 사용",
    "복잡한 코딩·시스템 설계·기업 지식 업무",
    "최고난도 추론 낮은 노력",
    "최고난도 추론·심층 연구·복잡한 장기 작업",
)


class FailureType:
    """The failure taxonomy the escalation rules act on."""

    HTTP_4XX = "http_4xx"          # structural: bad request, unsupported param
    HTTP_429 = "http_429"          # rate limit: retryable in place, not escalation
    HTTP_5XX = "http_5xx"          # upstream error: retryable, then escalate
    TIMEOUT = "timeout"            # no answer in the budget
    EMPTY_RESPONSE = "empty_response"  # 200 with no usable content
    QUALITY_MISS = "quality_miss"  # answered but below the task's quality bar


#: Failure types that mean "this rung cannot serve the task" and therefore
#: justify escalation after the in-place retries LiteLLM already performs.
ESCALATING = frozenset({
    FailureType.HTTP_5XX, FailureType.TIMEOUT,
    FailureType.EMPTY_RESPONSE, FailureType.QUALITY_MISS,
})

#: Failure types that never justify escalation on their own: a 4xx is
#: structural (escalating cannot fix a bad request) and a 429 is a rate limit
#: LiteLLM's cooldown already handles.
NON_ESCALATING = frozenset({FailureType.HTTP_4XX, FailureType.HTTP_429})


class Failure(NamedTuple):
    """One observed failed or quality-missing call at one (group, effort) rung."""

    group: str
    effort: str
    failure_type: str
    tier: str | None = None
    timestamp: str | None = None

    @property
    def key(self) -> str:
        return "%s@%s" % (self.group, self.effort or "default")


# --------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------

def classify_failure(status: int | None = None, *, timed_out: bool = False,
                     empty: bool = False, quality_miss: bool = False,
                     ) -> str:
    """Map one call's observable outcome to a :class:`FailureType` value.

    Precedence mirrors what the call itself proves: an explicit quality miss
    outranks a bare 200 with no content, and a status code is only consulted
    when nothing about the answer itself was observed. ``None`` with no other
    signal is not classifiable and returns an empty string -- an unknown is
    never reported as an escalation-worthy failure.
    """
    if quality_miss:
        return FailureType.QUALITY_MISS
    if empty:
        return FailureType.EMPTY_RESPONSE
    if timed_out:
        return FailureType.TIMEOUT
    if status is None:
        return ""
    if status == 429:
        return FailureType.HTTP_429
    if 500 <= status <= 599:
        return FailureType.HTTP_5XX
    if 400 <= status <= 499:
        return FailureType.HTTP_4XX
    return ""


def escalates(failure_type: str) -> bool:
    """Whether this failure type justifies moving to a stronger rung."""
    return failure_type in ESCALATING


# --------------------------------------------------------------------------
# Runtime path: derive, never write
# --------------------------------------------------------------------------

def _rung_rank(effort: str | None) -> int:
    try:
        return EFFORT_ORDER.index(effort or "")
    except ValueError:
        return -1


def runtime_escalation_ladder(tier_map: dict) -> dict:
    """Per published task tier, the escalation chain a failed request climbs.

    The chain is ordered weakest to strongest by the taxonomy -- it is the
    climb order this planner reports, not a copy of LiteLLM's fallback list,
    which walks the tier's published order. Every step is a member the tier
    (or the next tier up) already publishes, so following the chain needs no
    configuration change; whether the next tier is actually reachable is the
    published tier handoff's decision, which this report derives from the
    tier map alone and does not verify. A tier with no stronger published
    tier reports ``escalation_blocked: terminal``; a tier whose next step is
    only a weaker or equal rung reports ``escalation_blocked:
    no_higher_rung``.

    Returns ``{tier: {"chain": [(model, effort), ...], "next_tier": name|None,
    "blocked": reason|None}}``. Read-only: nothing here touches the registry.
    """
    published = [t for t in TASK_ESCALATION_ORDER if t in (tier_map or {})]
    out: dict = {}
    for index, tier in enumerate(published):
        entries = [entry for entry in (tier_map.get(tier) or []) if entry]
        chain = sorted(entries, key=lambda entry: _rung_rank(entry[1]))
        next_tier = published[index + 1] if index + 1 < len(published) else None
        blocked = None
        if not next_tier:
            blocked = "terminal"
        elif not entries:
            blocked = "empty_tier"
        elif not any(
            _rung_rank(entry[1]) > _rung_rank(chain[-1][1])
            for entry in (tier_map.get(next_tier) or []) if entry
        ):
            blocked = "no_higher_rung"
        out[tier] = {
            "chain": chain,
            "next_tier": next_tier,
            "blocked": blocked,
        }
    return out


def should_escalate(failure_type: str, *, retry_count: int,
                    min_retries: int = 2, cooldown_active: bool = False,
                    upper_tier_available: bool = True) -> bool:
    """The escalation decision for one observed failure.

    Rules, in the order the runtime sees them:

    1. The failure type must be escalation-worthy (``ESCALATING``): a 4xx is
       structural and a 429 is LiteLLM's cooldown's job.
    2. LiteLLM must have exhausted its own in-place retries first
       (``retry_count >= min_retries``); escalation never replaces a retry.
    3. A deployment in cooldown is not asked again in place -- the handoff
       moves on -- but escalation is not withheld for it, because the cooldown
       is deployment state, not a quality verdict.
    4. Escalation needs a stronger published tier to climb to; without one the
       request retries or fails inside its own tier.
    """
    if not escalates(failure_type):
        return False
    if retry_count < min_retries:
        return False
    return upper_tier_available


# --------------------------------------------------------------------------
# Refresh path: history in, solve inputs out
# --------------------------------------------------------------------------

HISTORY_FILE = "escalation-failures.json"


def _clean_entry(entry: dict) -> dict | None:
    """Validate a history entry's structure and counts; return entry or None."""
    if not isinstance(entry, dict):
        return None
    failures = entry.get("failures")
    types = entry.get("types")
    if not isinstance(failures, int) or isinstance(failures, bool):
        return None
    if failures < 0:
        return None
    if not isinstance(types, dict) or not all(
            isinstance(count, int) and not isinstance(count, bool)
            and count >= 0
            for count in types.values()):
        return None
    misses_by_tier = entry.get("misses_by_tier")
    if misses_by_tier is not None and (
            not isinstance(misses_by_tier, dict) or not all(
                isinstance(count, int) and not isinstance(count, bool)
                and count >= 0
                for count in misses_by_tier.values())):
        return None
    successes = entry.get("successes")
    if successes is not None and (
            not isinstance(successes, int) or isinstance(successes, bool)
            or successes < 0):
        return None
    return entry


def history_path(home: str | os.PathLike) -> Path:
    return Path(home) / HISTORY_FILE


def load_history(home: str | os.PathLike) -> dict:
    """The recorded failure counts, keyed ``group@effort``.

    An unreadable or missing file is an empty history: escalation evidence is
    additive, and a structurally invalid entry is dropped — it proves nothing,
    and solve_inputs must never see counts it cannot read. Valid sibling
    entries survive.
    """
    path = history_path(home)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v for k, v in data.items() if _clean_entry(v) is not None}


def record(history: dict, failure: Failure) -> dict:
    """Add one failure to a history dict (mutates and returns it)."""
    entry = history.setdefault(
        failure.key,
        {"failures": 0, "types": {}, "tier": failure.tier},
    )
    entry["failures"] += 1
    entry["types"][failure.failure_type] = (
        entry["types"].get(failure.failure_type, 0) + 1
    )
    if failure.tier and not entry.get("tier"):
        entry["tier"] = failure.tier
    if failure.tier and failure.failure_type == FailureType.QUALITY_MISS:
        misses = entry.setdefault("misses_by_tier", {})
        misses[failure.tier] = misses.get(failure.tier, 0) + 1
    return history


def save_history(home: str | os.PathLike, history: dict) -> bool:
    """Persist the history atomically; a failure to write is reported, not raised."""
    path = history_path(home)
    tmp = path.with_suffix(".json.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(history, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        return False
    return True


def solve_inputs(history: dict, *, resolution_step: float | None = None,
                 quality_miss_share: float | None = None,
                 cost_multiplier_cap: float | None = None,
                 ) -> dict:
    """Compile failure history into inputs of the next role/tier solve.

    ``resolution_step`` is the measured ``assign.resolution`` the caller
    computed for its own ladders; when it is ``None`` no floor can be derived
    from the roster, so quality misses are reported but raise no floor (a
    missing measurement never invents a band).

    Returns::

        {
          "floor_bumps": {tier: steps},            # quality floors to raise
          "cost_multipliers": {"group@effort": factor},  # cost inflation
          "excluded": ["group@effort"],            # measured as never answering
          "unmeasured": ["group@effort"],          # failures, no success data
        }

    Results are per ``(group, effort)`` combination, never per group: the
    ADR 0039 refresh path excludes the combination that recorded the failures,
    so one effort's evidence neither bars nor prices its sibling efforts and
    JSON item order cannot change the outcome. A combination whose recorded
    failures are all escalation-worthy and whose successes the caller did not
    supply is reported under ``unmeasured``; the caller decides exclusion from
    its own success data, the same rule the pool-wide reliability pass follows.
    Exclusion needs the caller's success evidence: a combination that answered
    and still escalated twice or more leaves the next solve's candidate set,
    while an unmeasured one stays only a report.
    """
    floor_bumps: dict[str, int] = {}
    multipliers: dict[str, float] = {}
    excluded: list[str] = []
    for key, entry in (history or {}).items():
        if _clean_entry(entry) is None:
            continue
        types: dict = entry.get("types") or {}
        misses = int(types.get(FailureType.QUALITY_MISS, 0))
        # Only escalation-worthy failures inflate cost or exclude a candidate:
        # a rate limit or a structural 4xx is handled by cooldown and repair,
        # not by dropping the model from the pool.
        escalating_total = sum(int(types.get(kind, 0)) for kind in ESCALATING)
        total = int(entry.get("failures") or 0)
        if not total:
            continue
        # Quality misses raise the recorded tier's floor by one measured
        # resolution step per miss: the roster proves the step, the miss
        # proves the demand. A history that records per-tier misses keeps
        # them separate; an older flat entry attributes its misses to the
        # one tier it recorded.
        by_tier = entry.get("misses_by_tier")
        if isinstance(by_tier, dict) and by_tier:
            per_tier = {tier: count for tier, count in by_tier.items()
                        if isinstance(tier, str)
                        and isinstance(count, int)
                        and not isinstance(count, bool)}
        elif misses and entry.get("tier"):
            per_tier = {entry["tier"]: misses}
        else:
            per_tier = {}
        if per_tier and resolution_step is not None:
            for tier, count in per_tier.items():
                steps = count if quality_miss_share is None else max(
                    1, int(round(count * quality_miss_share)))
                floor_bumps[tier] = floor_bumps.get(tier, 0) + steps
        # Cost inflation is the expected-cost view of the same fact the
        # reliability pass prices: paying run price for a call that did not
        # answer. Measured failures with no success evidence are unmeasured,
        # not infinite; exclusion stays the caller's measured-rate decision.
        successes = int(entry.get("successes") or 0)
        attempts = total + successes
        share = escalating_total / attempts if attempts else 0.0
        multiplier = 1.0 + share
        if cost_multiplier_cap is not None:
            multiplier = min(multiplier, cost_multiplier_cap)
        multipliers[key] = multiplier
        if escalating_total >= 2 and entry.get("successes") is not None:
            excluded.append(key)
    return {
        "floor_bumps": floor_bumps,
        "cost_multipliers": multipliers,
        "excluded": excluded,
        "unmeasured": sorted(_unmeasured_groups(history)),
    }


def _unmeasured_groups(history: dict) -> set:
    """Combinations whose recorded escalations carry no success evidence."""
    groups = set()
    for key, entry in (history or {}).items():
        if _clean_entry(entry) is None:
            continue
        types = entry.get("types") or {}
        recorded = [kind for kind, count in types.items() if count]
        if recorded and all(escalates(kind) for kind in recorded) \
                and entry.get("successes") is None:
            groups.add(key)
    return groups
