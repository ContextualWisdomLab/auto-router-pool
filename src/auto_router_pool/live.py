"""Keep fallback chains live and ending on a self-selected resort.

The resort is never hardcoded: it is the cheapest model from a family the auto
tiers do not already use, with an unblocked deployment and a window above the
128k pool floor. An incumbent keeps the role while it still qualifies, so a
harmless price change cannot churn the graph. No inference is performed.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .cli import Settings
from .client import Client, models
from .pool import MIN_INPUT_TOKENS
from .tiers import ROUTERS

FAMILIES = (("gpt-", "openai"), ("claude-", "anthropic"),
            ("gemini-", "gemini"), ("grok-", "xai"))


def family(name: str) -> str | None:
    for prefix, label in FAMILIES:
        if name.startswith(prefix):
            return label
    return None


def edges_from(entries) -> dict[str, list[str]]:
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


def usable(name: str, facts: dict) -> bool:
    """A target must be routable at all: live and above the 128k floor."""
    fact = facts.get(name)
    return bool(fact and fact["unblocked"] > 0 and fact["window"] >= MIN_INPUT_TOKENS)


def tier_members(rows: list[dict]) -> set[str]:
    """Models the managed routers can actually select."""
    members: set[str] = set()
    for row in rows:
        if row["model_name"] not in ROUTERS:
            continue
        config = (row.get("litellm_params") or {}).get("complexity_router_config") or {}
        for names in (config.get("tiers") or {}).values():
            members.update(names)
    return members


def tier_handoffs(rows: list[dict]) -> dict[str, list[str]]:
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
    for row in rows:
        if row["model_name"] not in ROUTERS:
            continue
        config = (row.get("litellm_params") or {}).get("complexity_router_config") or {}
        tiers = config.get("tiers") or {}
        for name in sorted(tiers):
            order = list(dict.fromkeys(entry for entry in tiers[name] or () if entry))
            if len(order) < 2:
                continue
            for index, source in enumerate(order):
                for target in order[index + 1:]:
                    if target in (out.get(source) or ()):
                        continue
                    # Two tiers can order the same pair in opposite directions.
                    # Both edges exist only if the handoff graph itself can reach
                    # ``source`` from ``target``, and such a pair is a cycle.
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
    entry = prices.get(name) or {}
    pin, pout = entry.get("input_cost_per_token"), entry.get("output_cost_per_token")
    if type(pin) not in (int, float) or type(pout) not in (int, float):
        return None
    return pin + pout


def choose_terminal(
    rows: list[dict],
    prices: dict,
    solvers: set[str],
    current: str | None = None,
) -> tuple[str | None, dict]:
    """Pick the last-resort model, returning it with the facts that justify it."""
    facts = group_facts(rows)
    used = {family(name) for name in solvers}

    def qualifies(name: str) -> bool:
        fact = facts.get(name)
        return (
            fact is not None
            and fact["unblocked"] > 0
            and fact["window"] >= MIN_INPUT_TOKENS
            and name not in solvers
            and not name.startswith(("__", "auto"))
        )

    candidates = [name for name in facts if qualifies(name)]
    if not candidates:
        return None, {}

    def rank(name: str):
        price = blended_price(prices, name)
        return (
            family(name) is None or family(name) in used,
            price is None,
            price or 0.0,
            -facts[name]["unblocked"],
            name,
        )

    best = min(candidates, key=rank)
    # Stability: keep the incumbent while it still ranks in the same class.
    if current in candidates and rank(current)[:2] == rank(best)[:2]:
        best = current
    return best, facts[best]


def required(terminal: str, rows: list[dict], prices: dict,
             extra: frozenset = frozenset()) -> dict[str, list[str]]:
    """Chains the pool has to carry, derived from the roster instead of a list.

    A chain exists for every group a managed router can select, plus any source
    that already has one: the resort hop is a property of the graph, not of four
    model names somebody wrote down. Targets are ordered the way the terminal was
    chosen -- same family first, then cheapest, then the liveliest -- so a hop
    stays inside one price class, and the terminal itself is last.

    The resort keeps no chain of its own on purpose: it is the end of the graph.
    A tier's later members lead each chain (see ``tier_handoffs``) and the resort
    hop closes it, so a cooling tier member hands to its sibling rather than
    leaving the tier on the first failure.
    """
    facts = group_facts(rows)
    used = {family(terminal)}

    def rank(name: str):
        price = blended_price(prices, name)
        return (
            family(name) in used,
            price is None,
            price or 0.0,
            -facts.get(name, {}).get("unblocked", 0),
            name,
        )

    members = tier_members(rows)
    handoffs = tier_handoffs(rows)
    sources = (members | set(extra)) - {terminal}
    # The resort tail is built from groups that are not sources: a tier member
    # in it would make ``a -> [b, ...]`` and ``b -> [a, ...]`` at once, and two
    # legacy chains could point at each other the same way. Either shape lets a
    # fallback walk re-enter a group it has just exhausted.
    live = sorted(
        (
            name for name, fact in facts.items()
            if usable(name, facts)
            and name != terminal
            and name not in members
            and name not in sources
            and not name.startswith(("__", "auto"))
        ),
        key=rank,
    )
    return {
        # The tier's later members come first so a cooling group hands over to a
        # score-equal sibling; the resort chain still terminates every walk.
        source: list(dict.fromkeys(
            [name for name in handoffs.get(source, []) if name != terminal]
            + live[:3] + [terminal]
        ))
        for source in sorted(sources)
    }


def sanitize(rows: list[dict], settings: dict, prices: dict, incumbent: str | None = None) -> dict:
    """Return fallbacks with dead targets removed and every chain ending live."""
    facts = group_facts(rows)
    alive = {name: fact["unblocked"] > 0 for name, fact in facts.items()}
    edges = edges_from(settings.get("fallbacks"))
    if incumbent is None:
        counts = Counter(target for targets in edges.values() for target in targets)
        incumbent = counts.most_common(1)[0][0] if counts else None
    terminal, fact = choose_terminal(rows, prices, tier_members(rows), incumbent)
    if not terminal:
        # Fail closed: a chain ending on a dead model is worse than no write.
        raise ValueError("no live model qualifies as a terminal fallback resort")

    edges[terminal] = []
    changes = []
    handoff_names = set(tier_handoffs(rows))
    for source, wanted in required(terminal, rows, prices, frozenset(edges)).items():
        current = edges.get(source, [])
        # Exact on purpose: stale resort hops and sub-floor targets do not linger.
        filtered = [target for target in wanted if usable(target, facts) and target != source]
        if not filtered and source != terminal:
            filtered = [terminal]
        if filtered != current:
            # A resort tail reordered on its own is not a change worth a write:
            # its order follows the inferred terminal, which can shift between
            # runs. The sibling-first prefix is different -- it is the handoff
            # policy, so a chain that does not lead with it is rewritten.
            siblings = [target for target in filtered if target in handoff_names]
            if set(filtered) == set(current) and current[:len(siblings)] == siblings:
                filtered = current
        if filtered != current:
            changes.append({"source": source, "before": current, "after": filtered})
            edges[source] = filtered

    for source, targets in list(edges.items()):
        healthy = [target for target in targets if usable(target, facts) and target != source]
        if targets and not healthy and source != terminal:
            changes.append({"source": source, "before": targets, "after": [terminal],
                            "reason": "all_targets_blocked"})
            edges[source] = [terminal]
        elif healthy != [target for target in targets if target != source]:
            new = healthy or ([terminal] if source != terminal else [])
            if new != targets:
                changes.append({"source": source, "before": targets, "after": new,
                                "reason": "strip_blocked"})
                edges[source] = new

    return {
        "terminal": terminal,
        "terminal_family": family(terminal),
        "terminal_unblocked": fact["unblocked"],
        "terminal_window": fact["window"],
        "fallbacks": [
            {source: edges[source]} for source in sorted(edges) if edges[source]
        ],
        "changes": changes,
        "alive": alive,
    }


def verify(fallbacks: list[dict], alive: dict, terminal: str) -> None:
    graph = edges_from(fallbacks)
    for source in graph:
        if not any(alive.get(target) for target in graph.get(source, [])):
            raise ValueError(f"{source} still has no alive fallback")
    if graph.get(terminal):
        raise ValueError("terminal resort kept its own chain")


def seed_unblock(client, rows: list[dict], seeds: dict) -> list[str]:
    """Unblock the seeded deployment of a group that is otherwise fully blocked."""
    id_to_row = {row["model_info"]["id"]: row for row in rows}
    unblocked = []
    for model_name, deployment_id in seeds.items():
        if model_name == "reason":
            continue
        row = id_to_row.get(deployment_id)
        if not row or row["model_name"] != model_name:
            continue
        if not (row.get("model_info") or {}).get("blocked"):
            continue
        if any(not (r.get("model_info") or {}).get("blocked")
               for r in rows if r["model_name"] == model_name):
            continue
        client.post(f"/model/{deployment_id}/update", {"model_info": {"blocked": False}})
        unblocked.append(model_name)
    return unblocked


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Keep every fallback chain live.")
    parser.add_argument("--apply", action="store_true", help="write (default: preview)")
    parser.add_argument("--base-url", default="http://127.0.0.1:4000")
    parser.add_argument("--env-file", type=Path, default=None, help="file with KEY=VALUE secrets")
    parser.add_argument("--prices", type=Path, default=None, help="pinned LiteLLM price map")
    parser.add_argument("--seed-file", type=Path, default=None,
                        help='JSON {"group": "deployment-id"} to unblock when fully blocked')
    args = parser.parse_args(argv)

    settings = Settings.from_env(args.env_file)
    settings.litellm_base = args.base_url
    if not settings.key:
        print(json.dumps({"error": "missing environment", "names": ["LITELLM_MASTER_KEY"]}))
        return 1
    client = Client(settings.litellm_base, settings.key)
    rows = models(client)
    seeded: list[str] = []
    if args.seed_file and args.seed_file.exists():
        seeded = seed_unblock(client, rows, json.loads(args.seed_file.read_text()))
        if seeded:
            # Re-read so a seeded deployment counts towards the terminal proof.
            rows = models(client)
    state = client.get("/router/settings")
    if state.get("error_status"):
        print(json.dumps({"error": "router settings unavailable",
                          "status": state["error_status"]}))
        return 1
    prices = json.loads(args.prices.read_text()) if args.prices and args.prices.exists() else {}
    result = sanitize(rows, state.get("current_values", state), prices)
    report = {
        "terminal": result["terminal"],
        "terminal_family": result["terminal_family"],
        "terminal_unblocked": result["terminal_unblocked"],
        "terminal_window": result["terminal_window"],
        "seeded": seeded,
    }
    if not args.apply or not result["changes"]:
        print(json.dumps({"applied": False, "changed": len(result["changes"]), **report}))
        return 0

    client.post("/config/update", {"router_settings": {"fallbacks": result["fallbacks"]}})
    after = client.get("/router/settings")
    if after.get("error_status"):
        print(json.dumps({"error": "readback failed", "status": after["error_status"]}))
        return 1
    actual = edges_from(after.get("current_values", after).get("fallbacks"))
    verify(after.get("current_values", after).get("fallbacks"), result["alive"], result["terminal"])
    print(json.dumps({
        "applied": True,
        "changed": len(result["changes"]),
        **report,
        "resort_chain": actual.get(result["terminal"]),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
