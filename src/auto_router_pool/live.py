"""Keep fallback chains live and ending on a self-selected resort.

The resort is never hardcoded: it is the cheapest model from a family the auto
tiers do not already use, with an unblocked deployment and a window above the
128k pool floor. An incumbent keeps the role while it still qualifies, so a
harmless price change cannot churn the graph. No inference is performed.

A chat resort must also be *measured*: the caller supplies the set of groups
with instruction and reasoning construct evidence (direct AA or
equipercentile-linked), and a group outside that set may be neither the chat
terminal nor a non-member hop in a chat chain. Coding-only benchmark
evidence, however strong, does not qualify a model as the general resort,
because the resort must answer whatever request reaches it (ADR 0029). When
no measured candidate exists the write is refused, fail-closed, rather than
ending every chain on an unmeasured model. Media families keep their own
eligibility: AA constructs are text constructs.

Measured evidence is not enough on its own. A group whose recent successful
traffic shows the reasoning-runaway shape -- output consumed entirely by
reasoning, or piling up exactly on a completion cap -- is disqualified as
the chat resort and as a non-member chat hop however strong its constructs
are (ADR 0041). The caller supplies per-group SpendLogs counts; no counts
supplied qualifies nobody, the same fail-closed shape as ``measured``.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import AbstractSet, Mapping

from .apply import VERIFY_DELAYS
from .cli import Settings
from .client import Client, deployment_health, models
from .limits import is_router
from .operator_bans import matching as banned_deployments
from . import operator_bans
from .operator_bans import MARKER
from .pool import MIN_INPUT_TOKENS, row_kind

MAX_TERMINAL_PROBES = 12

# Reasoning-runaway disqualification (ADR 0039). The window matches the
# spend-log reads elsewhere in the package and is short enough that a
# group which stops looping requalifies within a week. The ceiling is
# 0.5% of successful rows: on 2026-12-30 the incident group ran
# 79/3,772 = 2.09% over 7 days while the next real group ran
# 1/510 = 0.20%, so the ceiling sits in a tenfold gap and means at most
# one runaway in every 200 calls the resort answers. The minimum sample
# plus the Wilson lower bound keep a small-sample blip (1/100 = 1.00%
# raw) from disqualifying anyone: the bound, not the raw rate, must
# clear the ceiling.
RUNAWAY_WINDOW_DAYS = 7
RUNAWAY_RATE_CEILING = 0.005
RUNAWAY_MIN_SAMPLE = 200

FAMILIES = (("gpt-", "openai"), ("claude-", "anthropic"),
            ("gemini-", "gemini"), ("grok-", "xai"))


def family(name: str) -> str | None:
    """Map recognized model-name prefixes to their configured fallback family label."""
    for prefix, label in FAMILIES:
        if name.startswith(prefix):
            return label
    return None


def edges_from(entries) -> dict[str, list[str]]:
    """Convert the gateway fallback-list representation into a source-to-target graph."""
    out = {}
    for entry in entries or []:
        source, targets = next(iter(entry.items()))
        out[source] = list(targets)
    return out


def group_facts(rows: list[dict]) -> dict[str, dict]:
    """Deployment count, unblocked count and largest declared window per group."""
    facts: dict[str, dict] = {}
    for row in rows:
        name = row["model_name"]
        info = row.get("model_info") or {}
        fact = facts.setdefault(name, {"unblocked": 0, "total": 0, "window": 0})
        fact["total"] += 1
        if not info.get("blocked"):
            fact["unblocked"] += 1
        cap = info.get("max_input_tokens")
        if type(cap) is int and cap > 0:
            fact["window"] = max(fact["window"], cap)
    return facts


def group_kinds(rows: list[dict], catalog: dict | None = None) -> dict[str, str]:
    """``group -> API family``, because a fallback may not change family.

    The 128k floor is a chat requirement: an image or video group declares a
    small or absent context and would otherwise never qualify as a target,
    which is how chat resorts ended up behind media groups. A group is as
    specialised as its most specialised deployment, so a chat guest row of an
    image model cannot pull the group back into the chat graph. ``catalog`` is
    the same reference the tier planner used, so both writers classify alike.
    Blocked status does not change a deployment's family: counting only
    unblocked rows would flip a chat+video group between ``chat`` and
    ``video`` as deployments block and unblock, and a blocked video sibling
    would stop making the group unresolved exactly while it is blocked.
    """
    families: dict[str, set[str]] = {}
    for row in rows:
        families.setdefault(row["model_name"], set()).add(row_kind(row, catalog))
    # Chat and responses deployments both answer a text turn, so a group holding
    # only those two is one text group, not an unresolved family.
    return {
        name: next(iter(kinds)) if len(kinds) == 1
        else "chat" if kinds == {"chat", "responses"} else "mixed"
        for name, kinds in families.items()
    }


def usable(name: str, facts: dict, kind: str = "chat") -> bool:
    """A target must be routable at all: live, and for chat above the floor."""
    fact = facts.get(name)
    if not fact or fact["unblocked"] <= 0:
        return False
    return kind != "chat" or fact["window"] >= MIN_INPUT_TOKENS


def _router_names(rows: list[dict]) -> set[str]:
    """Public group names of complexity routers declared in ``rows``."""
    return {
        str(row["model_name"])
        for row in rows
        if is_router(row) and row.get("model_name")
    }


def tier_members(rows: list[dict]) -> set[str]:
    """Models the managed routers can actually select."""
    members: set[str] = set()
    for row in rows:
        if not is_router(row):
            continue
        config = (row.get("litellm_params") or {}).get("complexity_router_config") or {}
        for names in (config.get("tiers") or {}).values():
            members.update(names)
    return members


def tier_handoffs(rows: list[dict], catalog: dict | None = None) -> dict[str, list[str]]:
    """``source -> later members of its own tier``, in the router's order.

    A tier list is a pool, not a chain: LiteLLM picks one entry at random, and a
    group whose deployments are all cooling down answers 429 before the next
    entry is ever considered. The handoff therefore has to be a fallback edge,
    and it has to come from the tier order rather than a written list.

    Only later members are returned. Wrapping the last member back to the first
    would close a cycle, and a cycle makes the fallback walk repeat a tier it has
    already exhausted; the last member simply drops to the resort chain instead.
    """
    out: dict[str, list[str]] = {}
    kinds = group_kinds(rows, catalog)
    for row in rows:
        if not is_router(row):
            continue
        config = (row.get("litellm_params") or {}).get("complexity_router_config") or {}
        tiers = config.get("tiers") or {}
        for name in sorted(tiers):
            order = list(dict.fromkeys(entry for entry in tiers[name] or () if entry))
            # A tier should already be one family; grouping by family keeps a
            # mis-built tier from creating a chat-to-image handoff anyway.
            families: dict[str, list[str]] = {}
            for entry in order:
                kind = kinds.get(entry, "chat")
                if kind != "mixed":
                    families.setdefault(kind, []).append(entry)
            for same_kind in families.values():
                if len(same_kind) < 2:
                    continue
                for index, source in enumerate(same_kind):
                    for target in same_kind[index + 1:]:
                        if target in (out.get(source) or ()):
                            continue
                        # Two tiers can order the same pair in opposite
                        # directions. Both edges exist only if the handoff graph
                        # itself can reach ``source`` from ``target``, and such a
                        # pair is a cycle.
                        if _handoff_reaches(out, target, source):
                            continue
                        out.setdefault(source, []).append(target)
    return out


def _handoff_reaches(edges: dict[str, list[str]], start: str, goal: str) -> bool:
    """Whether ``goal`` is already reachable from ``start`` through handoffs."""
    seen, stack = set(), [start]
    while stack:
        node = stack.pop()
        if node == goal:
            return True
        if node in seen:
            continue
        seen.add(node)
        stack.extend(edges.get(node) or ())
    return False


def blended_price(prices: dict, name: str) -> float | None:
    """Return the sum of declared input and output token prices when both are numeric."""
    entry = prices.get(name) or {}
    pin, pout = entry.get("input_cost_per_token"), entry.get("output_cost_per_token")
    if not isinstance(pin, (int, float)) or isinstance(pin, bool):
        return None
    if not isinstance(pout, (int, float)) or isinstance(pout, bool):
        return None
    return float(pin) + float(pout)


def cooling_groups(rows: list[dict], cooling_ids: AbstractSet[str]) -> set[str]:
    """Model groups whose every unblocked deployment is currently in cooldown."""
    if not cooling_ids:
        return set()
    by_name: dict[str, list[str]] = {}
    for row in rows:
        name = row.get("model_name")
        info = row.get("model_info") or {}
        identifier = info.get("id")
        if name and identifier and not info.get("blocked"):
            by_name.setdefault(str(name), []).append(str(identifier))
    return {
        name for name, ids in by_name.items()
        if ids and all(identifier in cooling_ids for identifier in ids)
    }


def cliproxy_cooling_groups(
    rows: list[dict],
    homes: tuple[Path | None, ...],
    *,
    now: float | None = None,
) -> set[str]:
    """Groups whose every unblocked deployment is covered by an active CLIProxyAPI cooldown."""
    now_ts = time.time() if now is None else float(now)
    cooling_ids: set[str] = set()
    cooling_upstreams: set[str] = set()
    def _index_ids(home_dir: Path) -> set[str]:
        index_path = home_dir / "cliproxy-rate-limit-episode-index.json"
        if not index_path.exists():
            return set()
        try:
            index_payload = json.loads(index_path.read_text())
        except (OSError, ValueError):
            return set()
        if not isinstance(index_payload, dict):
            return set()
        raw = index_payload.get("deployments")
        if not isinstance(raw, list):
            return set()
        return {item for item in raw if isinstance(item, str) and item}

    seen_paths: set[Path] = set()
    for home in homes:
        if home is None:
            continue
        home_dir = Path(home)
        v2_path = home_dir / "cliproxy-rate-limit-episodes-v2.json"
        v1_path = home_dir / "cliproxy-rate-limit-state.json"
        path = v2_path if v2_path.exists() else (v1_path if v1_path.exists() else None)
        if path is None:
            # A failed first v2 write can leave only the ID inventory behind.
            cooling_ids.update(_index_ids(home_dir))
            continue
        if path in seen_paths:
            continue
        seen_paths.add(path)
        try:
            payload = json.loads(path.read_text())
        except (OSError, ValueError):
            # A readable v1 can still describe past episodes when v2 is torn;
            # otherwise preserve the v2 ID inventory so terminal selection fails
            # closed rather than dropping active cooldown holds.
            if path == v2_path:
                cooling_ids.update(_index_ids(home_dir))
            if path == v2_path and v1_path.exists() and v1_path not in seen_paths:
                path = v1_path
                seen_paths.add(path)
                try:
                    payload = json.loads(path.read_text())
                except (OSError, ValueError):
                    continue
            else:
                continue
        if not isinstance(payload, dict):
            if path == v2_path:
                cooling_ids.update(_index_ids(home_dir))
            continue
        entries = payload.get("deployments")
        if isinstance(entries, dict):
            # v2: any persisted rate-limit episode keeps that deployment in the
            # cooling set until a probe verifies recovery and clears it;
            # next_probe_at is only a retry schedule, never proof of recovery.
            for identifier, entry in entries.items():
                if not isinstance(entry, dict):
                    continue
                state = entry.get("state")
                availability_held = entry.get("availability_held") is True
                if availability_held or state in {
                    "cooling", "not_recovering",
                    "budget_exhausted", "upstream_error", "unmeasured",
                }:
                    if isinstance(identifier, str) and identifier:
                        cooling_ids.add(identifier)
                        cooling_upstreams.add(str(entry.get("upstream") or ""))
            continue
        if path == v2_path:
            # A v2 document without a deployments map is as unreadable as a
            # torn one; a valid empty map above never consults the inventory.
            cooling_ids.update(_index_ids(home_dir))
            continue
        # v1 compatibility while a deployment may still be running old code.
        entries = payload.get("models")
        if not isinstance(entries, dict):
            continue
        for upstream, entry in entries.items():
            if not isinstance(entry, dict):
                continue
            expected = entry.get("expected_release")
            stuck = bool(entry.get("stuck"))
            active = stuck or (
                isinstance(expected, (int, float))
                and not isinstance(expected, bool)
                and float(expected) > now_ts
            )
            if not active:
                continue
            cooling_upstreams.add(str(upstream))
            for identifier in entry.get("deployments") or ():
                if isinstance(identifier, str) and identifier:
                    cooling_ids.add(identifier)
    if not cooling_ids and not cooling_upstreams:
        return set()
    by_name: dict[str, list[dict]] = {}
    for row in rows:
        name = row.get("model_name")
        info = row.get("model_info") or {}
        if name and not info.get("blocked"):
            by_name.setdefault(str(name), []).append(row)

    def _row_cooling(row: dict) -> bool:
        info = row.get("model_info") or {}
        params = row.get("litellm_params") or {}
        identifier = str(info.get("id") or "")
        if identifier and identifier in cooling_ids:
            return True
        if params.get("litellm_credential_name") == "cliproxyapi-shared":
            upstream = str(params.get("model") or "").split("/", 1)[-1]
            if upstream in cooling_upstreams:
                return True
        return False

    return {
        name for name, group in by_name.items()
        if group and all(_row_cooling(row) for row in group)
    }


def _evidence_ok(measured, name: str, floor: float | None = None) -> bool:
    """Whether name carries concept evidence, optionally above a floor.

    measured is either a set of evidenced groups or a mapping of group
    to its AA-scale value (direct index or equipercentile-linked, see
    linking). None is no evidence supplied and qualifies nobody.
    A floor judges the value numerically: a coding-only model whose linked
    value sits below the pool median is not the general resort, while the
    same model may still compete where its construct is the requirement.
    """
    if measured is None or name not in measured:
        return False
    if floor is None:
        return True
    value = measured.get(name) if isinstance(measured, Mapping) else None
    return isinstance(value, (int, float)) and value >= floor


def _wilson_lower_bound(successes: int, total: int, z: float = 1.96) -> float:
    """95% Wilson score lower bound for a binomial rate."""
    if total <= 0:
        return 0.0
    rate = successes / total
    denominator = 1 + z * z / total
    centre = rate + z * z / (2 * total)
    margin = z * ((rate * (1 - rate) + z * z / (4 * total)) / total) ** 0.5
    return max(0.0, (centre - margin) / denominator)


def runaway_exclusions(runaway) -> dict[str, dict]:
    """Groups disqualified by observed runaway rate, with the facts.

    ``runaway`` maps group to ``{"n": successful rows, "runaway": rows
    matching spend_logs.is_runaway_row}`` over RUNAWAY_WINDOW_DAYS. A
    group is excluded only when the sample is at least
    RUNAWAY_MIN_SAMPLE and the Wilson lower bound of its rate clears
    RUNAWAY_RATE_CEILING, so exclusion is a measured fact about the
    group, not a small-sample accident. A group with no rows is not
    excluded: qualification comes from construct evidence, and this
    gate only removes groups observed failing. ``None`` (no read)
    excludes nobody here; callers fail closed on ``None`` itself.
    """
    excluded = {}
    for name, counts in (runaway or {}).items():
        if not isinstance(counts, Mapping):
            continue
        total = int(counts.get("n") or 0)
        hits = int(counts.get("runaway") or 0)
        if total < RUNAWAY_MIN_SAMPLE or hits <= 0:
            continue
        lower = _wilson_lower_bound(hits, total)
        if lower > RUNAWAY_RATE_CEILING:
            excluded[str(name)] = {
                "n": total,
                "runaway": hits,
                "rate": hits / total,
                "lower_bound": lower,
            }
    return excluded


def choose_terminal(
    rows: list[dict],
    prices: dict,
    solvers: set[str],
    current: str | None = None,
    kind: str = "chat",
    catalog: dict | None = None,
    cooling: AbstractSet[str] = frozenset(),
    banned: AbstractSet[str] = frozenset(),
    measured=None,
    quality_floor: float | None = None,
    runaway=None,
) -> tuple[str | None, dict]:
    """Pick the last-resort model of one family, with the facts behind it.

    measured names the groups with AA construct evidence. For chat it is
    a hard qualification, not a ranking term: an unmeasured group is never
    chosen, and measured=None (no evidence supplied) qualifies nobody,
    so a caller that cannot read the evidence fails closed instead of
    silently reverting to price-only selection. Media kinds are exempt;
    their eligibility is governed by modality benchmarks, not AA text
    constructs.

    runaway carries per-group SpendLogs runaway counts (see
    runaway_exclusions). For chat it is the same shape of hard
    qualification: runaway=None (the read failed or was never made)
    qualifies nobody, and a group observed looping past the ceiling is
    never chosen however cheap or well measured it is (ADR 0039).
    """
    facts = group_facts(rows)
    kinds = group_kinds(rows, catalog)
    routers = _router_names(rows)
    used = {family(name) for name in solvers}
    deprioritized = set(cooling or ())
    looping = runaway_exclusions(runaway)

    def qualifies(name: str) -> bool:
        """Require a live non-router group of the requested family outside the solver set."""
        return (
            kinds.get(name, "chat") == kind
            and (kind != "chat" or _evidence_ok(measured, name, quality_floor))
            and (kind != "chat" or (runaway is not None and name not in looping))
            and usable(name, facts, kind)
            and name not in solvers
            and name not in banned
            and name not in routers
            and not name.startswith("__")
        )

    candidates = [name for name in facts if qualifies(name)]
    if not candidates:
        return None, {}

    def rank(name: str):
        """Order terminal candidates by active availability, unused family, known price, cost and count."""
        price = blended_price(prices, name)
        return (
            name in deprioritized,
            family(name) is None or family(name) in used,
            price is None,
            price or 0.0,
            -facts[name]["unblocked"],
            name,
        )

    best = min(candidates, key=rank)
    # Stability: keep the incumbent while it still ranks in the same class
    # (including not being in cooldown when a non-cooling option exists).
    if current in candidates and rank(current)[:3] == rank(best)[:3]:
        best = current
    return best, facts[best]


def required(terminals: dict[str, str], rows: list[dict], prices: dict,
             extra: frozenset = frozenset(),
             catalog: dict | None = None,
             exclude: frozenset = frozenset(),
             cooling: AbstractSet[str] = frozenset(),
             measured=None, runaway=None) -> dict[str, list[str]]:
    """Chains the pool has to carry, derived from the roster instead of a list.

    ``terminals`` maps an API family to its last-resort group. A chain exists
    for every group a managed router can select, plus any source that already
    has one, and every chain stays inside its source's family: a chat resort
    behind an image group is a 400, not a retry. Targets are ordered the way the
    terminal was chosen -- same family first, then cheapest, then the liveliest
    -- so a hop stays inside one price class, and the family's terminal is last.

    ``exclude`` names groups that are redirects rather than deployments (a
    retired model moved to an alias). They may be neither a source nor a hop:
    the alias resolves before dispatch, so an edge through one only hides which
    deployment served the call.

    A terminal keeps no chain of its own on purpose: it is the end of its graph.
    A tier's later members lead each chain (see ``tier_handoffs``) and the
    terminal hop closes it, so a cooling tier member hands to its sibling rather
    than leaving the tier on the first failure.
    """
    facts = group_facts(rows)
    kinds = group_kinds(rows, catalog)
    routers = _router_names(rows)
    members = tier_members(rows)
    handoffs = tier_handoffs(rows, catalog)
    skip = set(exclude) | set(terminals.values())
    sources = (members | set(extra)) - skip
    chains: dict[str, list[str]] = {}
    deprioritized = set(cooling or ())
    looping = runaway_exclusions(runaway)
    for source in sorted(sources):
        kind = kinds.get(source, "chat")
        if kind == "mixed":
            continue
        terminal = terminals.get(kind)
        if not terminal or terminal == source:
            continue
        used = {family(terminal)}

        def rank(name: str, used=used):
            """Order fallback candidates by non-cooling state, unused family, known price, cost and count."""
            price = blended_price(prices, name)
            return (
                name in deprioritized,
                family(name) in used,
                price is None,
                price or 0.0,
                -facts.get(name, {}).get("unblocked", 0),
                name,
            )

        # The resort tail is built from groups that are not sources: a tier
        # member in it would make ``a -> [b, ...]`` and ``b -> [a, ...]`` at
        # once, and two legacy chains could point at each other the same way.
        # Either shape lets a fallback walk re-enter a group it just exhausted.
        live = sorted(
            (
                name for name, fact in facts.items()
                if kinds.get(name, "chat") == kind
                and (kind != "chat" or _evidence_ok(measured, name))
                and (kind != "chat" or (runaway is not None and name not in looping))
                and usable(name, facts, kind)
                and name != terminal
                and name not in skip
                and name not in members
                and name not in sources
                and name not in routers
                and not name.startswith("__")
            ),
            key=rank,
        )
        # The tier's later members come first so a cooling group hands over to a
        # score-equal sibling; the family's terminal still ends every walk.
        chains[source] = list(dict.fromkeys(
            [name for name in handoffs.get(source, []) if name != terminal and name not in skip]
            + live[:3] + [terminal]
        ))
    return chains


def alias_names(settings: dict) -> set[str]:
    """Groups that are only a redirect: a retired model moved to an alias."""
    aliases = settings.get("model_group_alias")
    return {str(name) for name in aliases} if isinstance(aliases, dict) else set()


def _planning_rows(rows: list[dict], banned: AbstractSet[str]) -> list[dict]:
    """Copy rows with banned deployments marked blocked, for selection only.

    A ban can name an upstream id, not only the public group name, so the
    group-name checks below cannot see it. Marking the deployment (not the
    whole group) keeps a group with an allowed deployment selectable while
    a group whose deployments are all banned stops being usable. The
    caller's rows and the remote state are untouched.
    """
    if not banned:
        return rows
    hit = {id(row) for row in banned_deployments(rows, set(banned))}
    if not hit:
        return rows
    return [
        {**row, "model_info": {**(row.get("model_info") or {}), "blocked": True}}
        if id(row) in hit else row
        for row in rows
    ]


def sanitize(
    rows: list[dict],
    settings: dict,
    prices: dict,
    incumbent: str | None = None,
    *,
    cooling: AbstractSet[str] = frozenset(),
    banned: AbstractSet[str] = frozenset(),
    measured=None,
    quality_floor: float | None = None,
    runaway=None,
) -> dict:
    """Return fallbacks with dead or operator-banned targets removed, one family per chain.

    Chat chains may end only on a measured terminal and may hop only
    through measured non-member groups (see choose_terminal), and a
    group observed in a reasoning runaway past the ADR 0039 ceiling is
    neither. Tier
    handoffs to later members of the source tier are exempt: the planner
    already measured those members for the tier itself.
    """
    banned = frozenset(banned or ())
    rows = _planning_rows(rows, banned)
    facts = group_facts(rows)
    kinds = group_kinds(rows, prices)
    aliases = alias_names(settings)
    alive = {name: fact["unblocked"] > 0 for name, fact in facts.items()}
    edges = edges_from(settings.get("fallbacks"))
    changes = []
    # An alias is a redirect, not a deployment: it may not be a fallback source
    # and no chain may point at it. The router rewrites the name before dispatch,
    # so an edge through one hides which deployment answered. Any such edge is
    # drift left by an earlier writer.
    for source, targets in list(edges.items()):
        kept = [target for target in targets if target not in aliases]
        if source in aliases:
            changes.append({"source": source, "before": targets, "after": [],
                            "reason": "alias_redirect"})
            del edges[source]
        elif kept != targets:
            changes.append({"source": source, "before": targets, "after": kept,
                            "reason": "alias_redirect"})
            edges[source] = kept
    # A fallback source that has no deployment at all is a stale key in the
    # gateway graph: no request can reach it, and keeping it hides the fact
    # that the model was removed or renamed.
    for source, targets in list(edges.items()):
        if source in facts:
            continue
        changes.append({"source": source, "before": targets, "after": [],
                        "reason": "source_missing"})
        del edges[source]
    if incumbent is None:
        counts = Counter(target for targets in edges.values() for target in targets)
        # Every chain ends on the same group, so the most common target is the
        # incumbent -- and several groups tie when the chains are alike. Break
        # the tie by name: insertion order follows the graph we are about to
        # rewrite, and would flip the terminal back and forth each run.
        top = max(counts.values()) if counts else 0
        incumbent = min(
            (name for name, count in counts.items() if count == top), default=None
        )
    deprioritized = set(cooling or ())
    looping = runaway_exclusions(runaway)
    terminal, fact = choose_terminal(
        rows, prices, tier_members(rows) | aliases, incumbent,
        catalog=prices, cooling=deprioritized, banned=banned,
        measured=measured, quality_floor=quality_floor, runaway=runaway,
    )
    if not terminal:
        # Fail closed: a chain ending on a dead model is worse than no write.
        raise ValueError("no live model qualifies as a terminal fallback resort")
    terminals = {"chat": terminal}
    handoffs = tier_handoffs(rows, prices)
    if aliases:
        # A tier that still names a redirect must not hand a fallback to it, or
        # through it; the planner drops aliases when it rebuilds the tier.
        handoffs = {
            source: [target for target in targets if target not in aliases]
            for source, targets in handoffs.items()
            if source not in aliases
        }
    # A media tier may have no group outside its own members, so its terminal is
    # chosen from the whole family rather than only from non-solvers. It may not
    # be a handoff source: a terminal is the end of the graph, while the tier
    # pass keeps writing forward handoffs from a member with later siblings.
    handoff_sources = set(handoffs)
    families = {kinds.get(source, "chat")
                for source in tier_members(rows) | set(edges)}
    for kind in sorted(families - {"chat", "mixed"}):
        chosen, _ = choose_terminal(
            rows, prices, handoff_sources | aliases, kind=kind,
            catalog=prices, cooling=deprioritized, banned=banned,
            measured=measured, runaway=runaway,
        )
        if not chosen:
            chosen, _ = choose_terminal(
                rows, prices, aliases, kind=kind,
                catalog=prices, cooling=deprioritized, banned=banned,
                measured=measured,
            )
        if chosen:
            terminals[kind] = chosen

    wanted_chains = required(
        terminals, rows, prices, frozenset(edges),
        catalog=prices, exclude=frozenset(aliases) | banned, cooling=deprioritized,
        measured=measured, runaway=runaway,
    )
    # Every deployed chat group must have a way out when its own deployments
    # cool down, even if no router tier names it today. A group that exists in
    # the registry but has no fallback is a dead end for a direct caller. These
    # late chains target only non-sources or the resort, so they cannot close
    # a cycle through an existing chain.
    routers = _router_names(rows)
    deployed_chat = {
        name for name, fact in facts.items()
        if fact["total"] > 0
        and kinds.get(name, "chat") == "chat"
        and name not in aliases
        and name not in banned
        and name not in routers
        and not name.startswith("__")
    }
    existing_sources = set(wanted_chains) | set(terminals.values()) | set(aliases)
    existing_targets = {
        target for chain in wanted_chains.values() for target in chain
    } | set(terminals.values())
    # A model already used as a fallback target is part of the graph; giving it
    # a chain would also destabilise an existing chain that lands on it (the
    # next run would no longer see it as a non-source target).
    missing_sources = deployed_chat - existing_sources - existing_targets
    for source in sorted(missing_sources):
        terminal = terminals.get("chat")
        if not terminal or terminal == source:
            continue
        used = {family(terminal)}

        def rank(name):
            price = blended_price(prices, name)
            return (
                name in deprioritized,
                family(name) in used,
                price is None,
                price or 0.0,
                -facts.get(name, {}).get("unblocked", 0),
                name,
            )

        candidates = sorted(
            (
                name for name, fact in facts.items()
                if kinds.get(name, "chat") == "chat"
                and _evidence_ok(measured, name)
                and runaway is not None and name not in looping
                and usable(name, facts, "chat")
                and name != terminal
                and name not in existing_sources
                and name not in missing_sources
                and name not in banned
                and name not in routers
                and not name.startswith("__")
            ),
            key=rank,
        )
        wanted_chains[source] = candidates[:3] + [terminal]
    for source, wanted in wanted_chains.items():
        kind = kinds.get(source, "chat")
        current = edges.get(source, [])
        # Exact on purpose: stale resort hops, sub-floor targets and targets of
        # another family do not linger.
        filtered = [
            target for target in wanted
            if (usable(target, facts, kind) and target not in banned
                and kinds.get(target, "chat") == kind and target != source)
        ]
        if not filtered and source not in terminals.values():
            filtered = [terminals[kind]] if kind in terminals else []
        if filtered != current:
            # A resort tail reordered on its own is not a change worth a write:
            # its order follows the inferred terminal, which can shift between
            # runs. The sibling-first prefix is different -- it is the handoff
            # policy, so a chain that does not lead with it is rewritten.
            # Only *this* source's later members are siblings: the last member
            # of a tier is nobody's handoff key, but it is still a sibling of
            # every member before it.
            siblings = [
                target for target in filtered
                if target in (handoffs.get(source) or ())
            ]
            if set(filtered) == set(current) and current[:len(siblings)] == siblings:
                filtered = current
        if filtered != current:
            changes.append({"source": source, "before": current, "after": filtered})
            edges[source] = filtered

    for source, targets in list(edges.items()):
        kind = kinds.get(source, "chat")
        if kind == "mixed":
            changes.append({"source": source, "before": targets, "after": [],
                            "reason": "unresolved_family"})
            del edges[source]
            continue
        fallback = terminals.get(kind)
        if source in terminals.values():
            # A terminal ends its family's graph. Clearing its chain is a real
            # change, not something to assume away by emptying the edge before
            # the diff is taken.
            if targets:
                changes.append({"source": source, "before": targets, "after": [],
                                "reason": "terminal_chain_cleared"})
                edges[source] = []
            continue
        members = tier_members(rows)
        healthy = [
            target for target in targets
            if (usable(target, facts, kind) and target not in banned
                and target != source and kinds.get(target, "chat") == kind
                and target not in aliases
                and (kind != "chat" or target in members
                     or (_evidence_ok(measured, target)
                         and runaway is not None and target not in looping)))
        ]
        if targets and not healthy:
            new = [fallback] if fallback else []
            changes.append({"source": source, "before": targets, "after": new,
                            "reason": "all_targets_blocked"})
            edges[source] = new
        elif healthy != [target for target in targets if target != source]:
            new = healthy or ([fallback] if fallback else [])
            if new != targets:
                changes.append({"source": source, "before": targets, "after": new,
                                "reason": "strip_blocked_or_cross_family"})
                edges[source] = new

    return {
        "terminal": terminal,
        "terminals": terminals,
        "terminal_family": family(terminal),
        "terminal_unblocked": fact["unblocked"],
        "terminal_window": fact["window"],
        "fallbacks": [
            {source: edges[source]} for source in sorted(edges) if edges[source]
        ],
        "changes": changes,
        "alive": alive,
        "runaway_excluded": looping,
    }


def verify(fallbacks: list[dict], alive: dict, terminals: dict[str, str]) -> None:
    """Reject chains without a live target and terminals that still carry outgoing fallbacks."""
    graph = edges_from(fallbacks)
    for source in graph:
        if not any(alive.get(target) for target in graph.get(source, [])):
            raise ValueError(f"{source} still has no alive fallback")
    for terminal in set(terminals.values()):
        if graph.get(terminal):
            raise ValueError("terminal resort kept its own chain")


def seed_unblock(
    client, rows: list[dict], seeds: dict, banned=frozenset(), *, apply: bool = False
) -> list[str]:
    """Unblock a fully blocked seed, without overriding operator blocks."""
    id_to_row = {row["model_info"]["id"]: row for row in rows}
    unblocked = []
    banned = set(banned)
    for model_name, deployment_id in seeds.items():
        if model_name == "reason" or model_name in banned:
            continue
        row = id_to_row.get(deployment_id)
        if not row or row["model_name"] != model_name:
            continue
        # A route registered under another public name but a banned upstream id.
        if banned and operator_bans.matching([row], banned):
            continue
        info = row.get("model_info") or {}
        if not info.get("blocked"):
            continue
        # A stored operator marker is durable; omission from the current ban
        # list is not an explicit unban request.
        if info.get(MARKER):
            continue
        if any(not (r.get("model_info") or {}).get("blocked")
               for r in rows if r["model_name"] == model_name):
            continue
        if apply:
            client.post(f"/model/{deployment_id}/update", {"model_info": {"blocked": False}})
        unblocked.append(model_name)
    return unblocked


def _verify_readback(
    client,
    alive: dict,
    terminals: dict[str, str],
    *,
    verify_delays: tuple[float, ...] | None = None,
    sleep=time.sleep,
) -> tuple[dict[str, list[str]] | None, dict | None]:
    """Read back ``/router/settings`` with bounded retries for multi-replica sync."""
    delays = (
        VERIFY_DELAYS
        if verify_delays is None and isinstance(getattr(client, "base", None), str)
        else tuple(verify_delays or ())
    )
    last_error: Exception | None = None
    for attempt in range(len(delays) + 1):
        after = client.get("/router/settings")
        if after.get("error_status"):
            if attempt < len(delays):
                sleep(delays[attempt])
                continue
            return None, {"error": "readback failed", "status": after["error_status"]}
        after_values = after.get("current_values", after)
        if not isinstance(after_values, dict):
            return None, {"error": "router settings readback malformed"}
        raw_fallbacks = after_values.get("fallbacks")
        fallback_rows = raw_fallbacks if isinstance(raw_fallbacks, list) else []
        try:
            verify(fallback_rows, alive, terminals)
            return edges_from(fallback_rows), None
        except ValueError as error:
            last_error = error
            if attempt < len(delays):
                sleep(delays[attempt])
    assert last_error is not None
    raise last_error


def _probe_live_terminal(
    client,
    rows: list[dict],
    current_values: dict,
    prices: dict,
    cooling: AbstractSet[str],
    *,
    health=deployment_health,
    max_probes: int = MAX_TERMINAL_PROBES,
    banned: AbstractSet[str] = frozenset(),
    measured=None,
    quality_floor: float | None = None,
    runaway=None,
) -> tuple[dict, list[str]]:
    """Verify the selected chat terminal answers ``ok``; skip unhealthy candidates.

    Bounded to ``max_probes`` distinct groups so one expired credential (e.g.
    ``cursor-chat-bridge``) or cooling terminal cannot receive hundreds of
    fallback chains while a healthy candidate exists. Falls back cleanly to the
    initial non-cooling plan if every probed candidate fails.
    """
    unhealthy: list[str] = []
    initial = sanitize(rows, current_values, prices, cooling=cooling, banned=banned,
                       measured=measured, quality_floor=quality_floor,
                       runaway=runaway)
    result = initial
    by_name: dict[str, list[str]] = {}
    for row in _planning_rows(rows, banned):
        name = row.get("model_name")
        info = row.get("model_info") or {}
        identifier = info.get("id")
        if name and identifier and not info.get("blocked"):
            by_name.setdefault(str(name), []).append(str(identifier))

    seen: set[str] = set()
    for _ in range(max_probes):
        candidate = result.get("terminal")
        if not candidate or candidate in seen:
            break
        seen.add(candidate)
        deployment_ids = by_name.get(candidate, [])
        if any(health(client, mid, timeout=15) == "ok" for mid in deployment_ids[:2]):
            return result, unhealthy
        unhealthy.append(candidate)
        result = sanitize(
            rows, current_values, prices,
            cooling=set(cooling) | set(unhealthy), banned=banned,
            measured=measured, quality_floor=quality_floor, runaway=runaway,
        )
    return initial, unhealthy


def main(argv=None) -> int:
    """Preview or apply family-safe fallback reconciliation and verify the resulting graph."""
    parser = argparse.ArgumentParser(description="Keep every fallback chain live.")
    parser.add_argument("--apply", action="store_true", help="write (default: preview)")
    parser.add_argument("--base-url", default="http://127.0.0.1:4000")
    parser.add_argument("--home", type=Path, default=None)
    parser.add_argument("--env-file", type=Path, default=None, help="file with KEY=VALUE secrets")
    parser.add_argument("--prices", type=Path, default=None, help="pinned LiteLLM price map")
    parser.add_argument("--seed-file", type=Path, default=None,
                        help='JSON {"group": "deployment-id"} to unblock when fully blocked')
    args = parser.parse_args(argv)

    settings = Settings.from_env(args.env_file)
    if args.home:
        settings.home = args.home
    try:
        from .operator_bans import load as load_bans, DEFAULT_FILENAME
        banned = load_bans(settings.home / DEFAULT_FILENAME)
    except (OSError, ValueError) as error:
        print(json.dumps({"error": "operator_bans_unreadable", "detail": str(error)[:200]}))
        return 1
    settings.litellm_base = args.base_url
    if not settings.key:
        print(json.dumps({"error": "missing environment", "names": ["LITELLM_MASTER_KEY"]}))
        return 1
    # Observed-failure evidence for terminal eligibility (ADR 0039),
    # read before any write this run may make -- including seed
    # unblocking -- so a failed read leaves the gateway untouched.
    # An unreadable SpendLogs is no evidence, and no evidence fails
    # closed: the existing graph is left untouched and the run reports
    # the failure, rather than re-electing a resort that may be the
    # group observed looping. A transient database failure therefore
    # delays a terminal change; it never silently requalifies anyone.
    from . import spend_logs

    runaway = spend_logs.terminal_runaway(days=RUNAWAY_WINDOW_DAYS)
    if runaway is None:
        print(json.dumps({"error": "spend_logs_unreadable",
                          "detail": "terminal runaway evidence unavailable"}))
        return 1
    client = Client(settings.litellm_base, settings.key)
    rows = models(client)
    seeded: list[str] = []
    if args.seed_file and args.seed_file.exists():
        seed_payload = json.loads(args.seed_file.read_text())
        if not isinstance(seed_payload, dict):
            print(json.dumps({"error": "seed_file_not_object"}))
            return 1
        seeded = seed_unblock(client, rows, seed_payload, frozenset(banned), apply=args.apply)
        if seeded:
            # Re-read so a seeded deployment counts towards the terminal proof.
            rows = models(client)
    state = client.get("/router/settings")
    current_values = state.get("current_values", state)
    if not isinstance(current_values, dict):
        print(json.dumps({"error": "router settings malformed"}))
        return 1
    if state.get("error_status"):
        print(json.dumps({"error": "router settings unavailable",
                          "status": state["error_status"]}))
        return 1
    prices = json.loads(args.prices.read_text()) if args.prices and args.prices.exists() else {}
    from .maintenance import cooldown_lookup

    try:
        cooling_ids, _ = cooldown_lookup(rows)
    except Exception:
        cooling_ids = set()
    state_homes = (
        settings.home,
        args.env_file.parent if args.env_file else None,
        args.prices.parent if args.prices else None,
    )
    cooling = cooling_groups(rows, cooling_ids) | cliproxy_cooling_groups(rows, state_homes)
    # Concept evidence for terminal eligibility: direct AA measurements
    # plus equipercentile-linked external benchmarks (linking.py, ADR 0029).
    # An unreadable cache is no evidence, and no evidence fails closed in
    # choose_terminal rather than reverting to price-only selection.
    from . import linking

    # The live-fallbacks cron passes no --home, so settings.home can be the
    # stale default state directory while the refresh tick maintains the
    # cache beside the env and price files. Each state file is resolved
    # from the homes that actually hold it, in the same order cooling
    # uses: the evidence file in particular is not read from the AA
    # cache's home, which falls back to the stale default when no cache
    # exists anywhere and would miss evidence beside the env/price files.
    def _read_state(filename):
        # Freshest copy wins: a stale cache in the default home must not
        # shadow the refresh-maintained one beside the env/price files.
        best = None
        for home in state_homes:
            if home is None:
                continue
            path = Path(home) / filename
            try:
                payload = json.loads(path.read_text())
                stamp = path.stat().st_mtime
            except (OSError, ValueError):
                continue
            if isinstance(payload, dict) and (best is None or stamp > best[0]):
                best = (stamp, payload, Path(home))
        if best is None:
            return {}, settings.home
        return best[1], best[2]

    aa_cache, _ = _read_state("auto-pool-aa-cache.json")
    loaded, _ = _read_state("auto-pool-base-models.json")
    _, evidence_home = _read_state(linking.EVIDENCE_FILENAME)
    base_models = {str(k): str(v) for k, v in loaded.items()}
    reference = linking.aa_reference(aa_cache)
    # Fixed reference population: a composite-less AA model's linked value
    # is derived from the population pinned in the evidence file, so cache
    # growth cannot move it (linking.py). No pin falls back to the live
    # cache, as a malformed pin does for external evidence; a pinned
    # reference without its task-distribution pin makes no linked value.
    pinned_reference, pinned_distributions = linking.load_pinned_population(
        evidence_home / linking.EVIDENCE_FILENAME)
    evidence = linking.merge_evidence(
        linking.aa_evidence(rows, aa_cache, base_models,
                            fixed_reference=pinned_reference,
                            fixed_distributions=pinned_distributions),
        linking.load_external_evidence(
            evidence_home / linking.EVIDENCE_FILENAME, reference),
    )
    # Only groups measured on instruction and reasoning may end a chat
    # chain (linking.TERMINAL_CONSTRUCTS); coding/agentic-only evidence
    # keeps competing where those constructs are the requirement.
    measured = linking.terminal_evidence(evidence)
    # First quartile of the AA reference distribution: the resort may be
    # cheap, but it may not sit in the bottom quartile of measured models.
    # The median was tried first and left no healthy candidate once
    # cooling groups were excluded (2026-12-29 preview).
    quality_floor = (
        reference[round(0.25 * (len(reference) - 1))] if reference else None
    )
    result, unhealthy_skipped = _probe_live_terminal(
        client, rows, current_values, prices, cooling, banned=frozenset(banned),
        measured=measured, quality_floor=quality_floor, runaway=runaway,
    )
    report = {
        "terminal": result["terminal"],
        "terminals": result["terminals"],
        "terminal_family": result["terminal_family"],
        "terminal_unblocked": result["terminal_unblocked"],
        "terminal_window": result["terminal_window"],
        "cooling_groups": sorted(cooling),
        "terminal_unhealthy_skipped": unhealthy_skipped,
        "seeded": seeded,
        "evidence_groups": len(evidence),
        "quality_floor": quality_floor,
        "terminal_value": measured.get(result["terminal"]),
        "terminal_constructs": sorted(
            evidence.get(result["terminal"], {}).get("constructs", [])),
        "terminal_linked": bool(
            evidence.get(result["terminal"], {}).get("linked")),
        "runaway_window_days": RUNAWAY_WINDOW_DAYS,
        "runaway_rate_ceiling": RUNAWAY_RATE_CEILING,
        "runaway_excluded": {
            name: {
                "n": facts["n"],
                "runaway": facts["runaway"],
                "rate": round(facts["rate"], 6),
                "lower_bound": round(facts["lower_bound"], 6),
            }
            for name, facts in sorted(result["runaway_excluded"].items())
        },
        "terminal_runaway": runaway.get(result["terminal"]),
    }
    if not args.apply or not result["changes"]:
        print(json.dumps({"applied": False, "changed": len(result["changes"]), **report}))
        return 0

    written = client.post("/config/update", {"router_settings": {"fallbacks": result["fallbacks"]}})
    if isinstance(written, dict) and written.get("error_status") is not None:
        print(json.dumps({"error": "fallback update failed", "status": written["error_status"]}))
        return 1
    actual, err = _verify_readback(client, result["alive"], result["terminals"])
    if err is not None:
        print(json.dumps(err))
        return 1
    assert actual is not None
    print(json.dumps({
        "applied": True,
        "changed": len(result["changes"]),
        **report,
        "resort_chain": actual.get(result["terminal"]),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
