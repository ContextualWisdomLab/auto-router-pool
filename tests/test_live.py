import contextlib
import io
import json
import tempfile
import types
import unittest
from pathlib import Path
from typing import ClassVar
from unittest import mock

from auto_router_pool import live


def row(name, blocked=False, window=500000, mode=None):
    info = {"blocked": blocked, "max_input_tokens": window}
    params = {}
    if mode:
        info["mode"] = mode
    if name in {"auto", "auto-classify"}:
        params["complexity_router_config"] = {"tiers": {}}
    return {"model_name": name, "model_info": info, "litellm_params": params}


def router(solvers, tier="SIMPLE"):
    return {
        "model_name": "auto",
        "model_info": {},
        "litellm_params": {"complexity_router_config": {"tiers": {tier: list(solvers)}}},
    }


class _Measured(dict):
    """Every fixture group carries concept evidence above any floor."""

    def __contains__(self, name):
        return True

    def get(self, name, default=None):
        return 99.0


MEASURED = _Measured()

PRICES = {
    "gpt-6-luna": {"input_cost_per_token": 1e-7, "output_cost_per_token": 5e-7},
    "gemini-3.8-flash": {"input_cost_per_token": 7.5e-7, "output_cost_per_token": 3.75e-6},
    "claude-sonnet-5-5": {"input_cost_per_token": 2e-6, "output_cost_per_token": 1e-5},
    "grok-4.6": {"input_cost_per_token": 1e-6, "output_cost_per_token": 1e-5},
}


class UpstreamBanTest(unittest.TestCase):
    def rows(self):
        banned = row("gpt-6-luna")
        banned["model_info"]["id"] = "dep-banned"
        banned["model_info"]["lmstudio_model_id"] = "org/denied"
        allowed = row("gemini-3.8-flash")
        allowed["model_info"]["id"] = "dep-allowed"
        return [banned, allowed]

    def test_an_upstream_banned_group_is_not_the_terminal(self):
        # gpt-6-luna is the cheapest candidate; only the upstream ban
        # removes it, since its public name is not banned.
        result = live.sanitize(
            self.rows(), {"fallbacks": []}, PRICES,
            banned=frozenset({"org/denied"}), measured=MEASURED, runaway={},
        )
        self.assertEqual(result["terminal"], "gemini-3.8-flash")
        self.assertNotIn(
            "gpt-6-luna",
            {t for chain in result["fallbacks"] for t in chain.values() for t in t},
        )

    def test_a_group_with_an_allowed_deployment_stays_selectable(self):
        rows = self.rows()
        sibling = row("gpt-6-luna")
        sibling["model_info"]["id"] = "dep-sibling"
        rows.append(sibling)
        result = live.sanitize(
            rows, {"fallbacks": []}, PRICES, banned=frozenset({"org/denied"}),
            measured=MEASURED, runaway={},
        )
        self.assertEqual(result["terminal"], "gpt-6-luna")
        # The caller's rows are not mutated by the planning view.
        self.assertFalse(rows[0]["model_info"]["blocked"])


class FamilyTest(unittest.TestCase):
    def test_prefixes(self):
        self.assertEqual(live.family("gpt-6-luna"), "openai")
        self.assertEqual(live.family("claude-opus-5-5"), "anthropic")
        self.assertEqual(live.family("gemini-3.8-flash"), "gemini")
        self.assertEqual(live.family("grok-4.7"), "xai")
        self.assertIsNone(live.family("laguna-xs-2.1"))


class ChooseTerminalTest(unittest.TestCase):
    def test_prefers_a_family_the_tiers_do_not_use(self):
        rows = [row("gpt-6-luna"), row("gpt-6-luna"), row("gemini-3.8-flash"),
                row("gemini-3.8-flash"), row("gpt-6.2-sol")]
        chosen, _ = live.choose_terminal(rows, PRICES, {"gpt-6.2-sol"}, measured=MEASURED, runaway={})
        self.assertEqual(chosen, "gemini-3.8-flash")

    def test_cheapest_inside_the_preferred_family(self):
        rows = [row("gemini-3.8-flash"), row("gemini-3.8-flash"),
                row("claude-sonnet-5-5"), row("claude-sonnet-5-5")]
        chosen, _ = live.choose_terminal(rows, PRICES, set(), measured=MEASURED, runaway={})
        self.assertEqual(chosen, "gemini-3.8-flash")

    def test_window_below_the_pool_floor_is_rejected(self):
        rows = [row("gemini-3.8-flash", window=65536), row("gemini-3.8-flash", window=65536)]
        self.assertEqual(live.choose_terminal(rows, PRICES, set(), measured=MEASURED, runaway={}), (None, {}))

    def test_a_solver_is_never_the_terminal(self):
        rows = [row("gpt-6-luna"), row("gpt-6-luna")]
        self.assertEqual(live.choose_terminal(rows, PRICES, {"gpt-6-luna"}, measured=MEASURED, runaway={}), (None, {}))

    def test_internal_and_router_groups_are_excluded(self):
        custom_router = {
            "model_name": "smart-pool",
            "model_info": {"blocked": False, "max_input_tokens": 500000},
            "litellm_params": {"complexity_router_config": {"tiers": {"SIMPLE": ["gpt-6-luna"]}}},
        }
        rows = [row("__advisor_fable"), row("__advisor_fable"),
                row("auto-classify"), row("auto-classify"),
                custom_router]
        self.assertEqual(live.choose_terminal(rows, PRICES, set(), measured=MEASURED, runaway={}), (None, {}))
        self.assertEqual(live.tier_members(rows), {"gpt-6-luna"})

    def test_incumbent_is_kept_while_it_qualifies(self):
        rows = [row("gemini-3.8-flash"), row("gemini-3.8-flash"),
                row("claude-sonnet-5-5"), row("claude-sonnet-5-5")]
        chosen, _ = live.choose_terminal(rows, PRICES, set(), current="claude-sonnet-5-5", measured=MEASURED, runaway={})
        self.assertEqual(chosen, "claude-sonnet-5-5")

    def test_dead_incumbent_is_replaced(self):
        rows = [row("gemini-3.8-flash"), row("gemini-3.8-flash"),
                row("claude-sonnet-5-5", blocked=True), row("claude-sonnet-5-5", blocked=True)]
        chosen, _ = live.choose_terminal(rows, PRICES, set(), current="claude-sonnet-5-5", measured=MEASURED, runaway={})
        self.assertEqual(chosen, "gemini-3.8-flash")

    def test_facts_report_the_justification(self):
        rows = [row("gemini-3.8-flash"), row("gemini-3.8-flash", window=1048576),
                row("gemini-3.8-flash", blocked=True)]
        chosen, fact = live.choose_terminal(rows, PRICES, set(), measured=MEASURED, runaway={})
        self.assertEqual(chosen, "gemini-3.8-flash")
        self.assertEqual(fact["unblocked"], 2)
        self.assertEqual(fact["window"], 1048576)


class RequiredTest(unittest.TestCase):
    def rows(self):
        return [
            router(["gpt-6.2-sol", "claude-sonnet-5-5"]),
            row("gpt-6.2-sol"), row("claude-sonnet-5-5"), row("gemini-3.8-flash"),
        ]

    def test_every_required_chain_ends_on_the_terminal(self):
        for terminal in ("gemini-3.8-flash", "claude-sonnet-5-5"):
            chains = live.required({"chat": terminal}, self.rows(), PRICES, measured=MEASURED, runaway={})
            self.assertTrue(chains)
            for source, targets in chains.items():
                self.assertEqual(targets[-1], terminal, source)
                self.assertNotEqual(source, terminal)

    def test_the_chains_come_from_the_roster_not_a_written_list(self):
        # A model nobody listed gets a chain because a router can select it.
        rows = self.rows() + [router(["fresh-model"]), row("fresh-model")]
        chains = live.required({"chat": "gemini-3.8-flash"}, rows, PRICES, measured=MEASURED, runaway={})
        self.assertIn("fresh-model", chains)
        self.assertIn("gpt-6.2-sol", chains)

    def test_a_source_outside_the_tiers_keeps_its_chain(self):
        chains = live.required({"chat": "gemini-3.8-flash"}, self.rows(), PRICES,
                               frozenset({"legacy-source"}), measured=MEASURED, runaway={})
        self.assertIn("legacy-source", chains)

    def test_without_a_roster_there_are_no_chains(self):
        self.assertEqual(live.required({"chat": "gemini-3.8-flash"}, [], PRICES, measured=MEASURED, runaway={}), {})


class TierHandoffTest(unittest.TestCase):
    def test_handoffs_are_the_later_members_of_the_same_tier(self):
        rows = [router(["a", "b", "c"])]
        self.assertEqual(live.tier_handoffs(rows), {"a": ["b", "c"], "b": ["c"]})

    def test_a_single_member_tier_has_no_handoff(self):
        self.assertEqual(live.tier_handoffs([router(["only"])]), {})

    def test_the_last_member_does_not_wrap_to_the_first(self):
        # A cycle would make the fallback walk retry an exhausted tier.
        handoffs = live.tier_handoffs([router(["a", "b"])])
        self.assertNotIn("b", handoffs)
        self.assertNotIn("a", handoffs.get("b", []))


class TierChainTest(unittest.TestCase):
    def rows(self):
        return [router(["a", "b"]), row("a"), row("b"),
                row("gemini-3.8-flash"), row("claude-sonnet-5-5")]

    def test_a_tier_member_is_not_in_the_other_member_resort_tail(self):
        # ``a -> [b, ...]`` and ``b -> [a, ...]`` would let a fallback walk
        # re-enter the group it just exhausted.
        chains = live.required({"chat": "gemini-3.8-flash"}, self.rows(), PRICES, measured=MEASURED, runaway={})
        self.assertEqual(chains["a"][0], "b")
        self.assertNotIn("a", chains["b"])

    def test_a_pair_two_tiers_order_both_ways_gets_one_edge(self):
        # Tier A is [x, y] and tier B is [y, x]: both directions are "later",
        # so the handoff graph itself has to refuse the cycle.
        tiers = {"model_name": "auto", "model_info": {},
                 "litellm_params": {"complexity_router_config":
                                    {"tiers": {"A": ["x", "y"], "B": ["y", "x"]}}}}
        handoffs = live.tier_handoffs([tiers, row("x"), row("y")])
        forward = "y" in handoffs.get("x", [])
        backward = "x" in handoffs.get("y", [])
        self.assertTrue(forward != backward)

    def test_the_last_tier_member_is_still_a_sibling(self):
        # In [a, b] only ``a`` is a handoff *key*, but ``b`` is still the sibling
        # a chain has to lead with; leading with the resort must be rewritten.
        rows = [router(["a", "b"]), row("a"), row("b"),
                row("gemini-3.8-flash"), row("claude-sonnet-5-5")]
        settings = {"fallbacks": [{"a": ["gemini-3.8-flash", "b"]}]}
        result = live.sanitize(rows, settings, PRICES, measured=MEASURED, runaway={})
        self.assertEqual(live.edges_from(result["fallbacks"])["a"][0], "b")

    def test_the_handoff_leads_the_chain(self):
        chains = live.required({"chat": "gemini-3.8-flash"}, self.rows(), PRICES, measured=MEASURED, runaway={})
        self.assertEqual(chains["a"][0], "b")

    def test_a_sibling_first_reorder_is_written(self):
        settings = {"fallbacks": [{"a": ["claude-sonnet-5-5", "b"]},
                                  {"b": ["gemini-3.8-flash"]}]}
        result = live.sanitize(self.rows(), settings, PRICES, measured=MEASURED, runaway={})
        graph = live.edges_from(result["fallbacks"])
        # The members are the same, but the sibling no longer leads: the order
        # is the handoff policy, so it is not left to the gateway.
        self.assertEqual(graph["a"][0], "b")


class SanitizeTest(unittest.TestCase):
    def rows(self, dead_terminal_blocked=True):
        return [
            router(["gpt-6.2-sol"]),
            row("gpt-6.2-sol"),
            row("gemini-3.8-flash"),
            row("claude-sonnet-5-5"),
            row("grok-4.7", blocked=dead_terminal_blocked),
        ]

    def test_strips_blocked_targets_and_ends_chains_on_the_resort(self):
        settings = {"fallbacks": [{"gpt-6.2-sol": ["grok-4.7"]},
                                  {"gemini-3.8-flash": ["grok-4.7"]}]}
        result = live.sanitize(self.rows(), settings, PRICES, measured=MEASURED, runaway={})
        self.assertEqual(result["terminal"], "gemini-3.8-flash")
        graph = live.edges_from(result["fallbacks"])
        # The chain is the live price-class neighbour, then the resort itself.
        self.assertEqual(graph["gpt-6.2-sol"], ["claude-sonnet-5-5", "gemini-3.8-flash"])
        self.assertNotIn("gemini-3.8-flash", graph)

    def test_keeps_a_live_target_and_drops_the_dead_one(self):
        settings = {"fallbacks": [{"gpt-6.2-sol": ["claude-sonnet-5-5", "grok-4.7"]}]}
        result = live.sanitize(self.rows(), settings, PRICES, measured=MEASURED, runaway={})
        chain = live.edges_from(result["fallbacks"])["gpt-6.2-sol"]
        # The live target survives, the dead one is gone, the resort ends it.
        self.assertIn("claude-sonnet-5-5", chain)
        self.assertNotIn("grok-4.7", chain)
        self.assertEqual(chain[-1], result["terminal"])

    def test_is_idempotent(self):
        settings = {"fallbacks": [{"gpt-6.2-sol": ["grok-4.7"]}]}
        first = live.sanitize(self.rows(), settings, PRICES, measured=MEASURED, runaway={})
        second = live.sanitize(self.rows(), {"fallbacks": first["fallbacks"]}, PRICES, measured=MEASURED, runaway={})
        self.assertEqual(second["changes"], [])
        self.assertEqual(first["fallbacks"], second["fallbacks"])

    def test_targets_below_the_floor_are_stripped(self):
        rows = self.rows() + [row("laguna-xs-2.1", window=65536)]
        settings = {"fallbacks": [{"gpt-6.2-sol": ["gemini-3.8-flash", "laguna-xs-2.1"]}]}
        result = live.sanitize(rows, settings, PRICES, measured=MEASURED, runaway={})
        chain = live.edges_from(result["fallbacks"])["gpt-6.2-sol"]
        self.assertNotIn("laguna-xs-2.1", chain)
        self.assertEqual(chain[-1], "gemini-3.8-flash")

    def test_required_chain_is_exact(self):
        rows = self.rows() + [row("claude-haiku-5-5"), row("gpt-6-luna"), row("gpt-6.1-sol")]
        settings = {"fallbacks": [{"claude-haiku-5-5": ["stale-model", "gpt-6-luna"]}]}
        result = live.sanitize(rows, settings, PRICES, measured=MEASURED, runaway={})
        chain = live.edges_from(result["fallbacks"])["claude-haiku-5-5"]
        # Exact: a stale hop does not survive just because it was already there.
        self.assertNotIn("stale-model", chain)
        self.assertEqual(chain[-1], result["terminal"])

    def test_a_tier_handoff_survives_as_the_first_target(self):
        rows = [router(["gpt-6.2-sol", "claude-sonnet-5-5"]),
                row("gpt-6.2-sol"), row("claude-sonnet-5-5"), row("gemini-3.8-flash")]
        # The written graph points straight at the resort; the tier says the
        # score-equal sibling comes first, so a cooling member lands there.
        settings = {"fallbacks": [{"gpt-6.2-sol": ["gemini-3.8-flash"]}]}
        result = live.sanitize(rows, settings, PRICES, measured=MEASURED, runaway={})
        chain = live.edges_from(result["fallbacks"])["gpt-6.2-sol"]
        self.assertEqual(chain[0], "claude-sonnet-5-5")
        self.assertEqual(chain[-1], result["terminal"])

    def test_a_handoff_to_a_dead_sibling_still_ends_on_the_resort(self):
        rows = [router(["gpt-6.2-sol", "claude-sonnet-5-5"]),
                row("gpt-6.2-sol"), row("claude-sonnet-5-5", blocked=True),
                row("gemini-3.8-flash")]
        result = live.sanitize(rows, {"fallbacks": []}, PRICES, measured=MEASURED, runaway={})
        chain = live.edges_from(result["fallbacks"])["gpt-6.2-sol"]
        self.assertNotIn("claude-sonnet-5-5", chain)
        self.assertEqual(chain[-1], result["terminal"])

    def test_the_inferred_incumbent_does_not_depend_on_edge_order(self):
        # Both ends appear once, so the counts tie. Insertion order follows the
        # graph the run is about to rewrite; the name has to break the tie or
        # the terminal flips and the whole graph is rewritten every tick.
        rows = [router(["a"]), row("a"),
                row("gemini-3.8-flash"), row("claude-sonnet-5-5")]
        forwards = live.sanitize(
            rows, {"fallbacks": [{"a": ["claude-sonnet-5-5", "gemini-3.8-flash"]}]}, PRICES
        , measured=MEASURED, runaway={})
        backwards = live.sanitize(
            rows, {"fallbacks": [{"a": ["gemini-3.8-flash", "claude-sonnet-5-5"]}]}, PRICES
        , measured=MEASURED, runaway={})
        self.assertEqual(forwards["terminal"], "claude-sonnet-5-5")
        self.assertEqual(backwards["terminal"], forwards["terminal"])

    def test_fails_closed_without_a_qualified_resort(self):
        rows = [router(["gpt-6.2-sol"]), row("gpt-6.2-sol"), row("grok-4.7", blocked=True)]
        with self.assertRaises(ValueError):
            live.sanitize(rows, {"fallbacks": [{"gpt-6.2-sol": ["grok-4.7"]}]}, PRICES, measured=MEASURED, runaway={})

    def test_bans_are_excluded_from_terminals_and_fallback_targets(self):
        rows = [
            router(["gpt-6.2-sol"]),
            row("gpt-6.2-sol"),
            row("gemini-3.8-flash"),
            row("claude-sonnet-5-5"),
            row("banned-terminal"),
            row("banned-neighbor"),
        ]
        settings = {"fallbacks": [
            {"gpt-6.2-sol": ["banned-neighbor", "claude-sonnet-5-5"]},
        ]}
        result = live.sanitize(
            rows, settings, PRICES,
            banned={"banned-terminal", "banned-neighbor"},
        measured=MEASURED, runaway={})
        graph = live.edges_from(result["fallbacks"])
        self.assertNotIn("banned-terminal", result["terminals"].values())
        self.assertNotIn("banned-neighbor", graph["gpt-6.2-sol"])
        self.assertNotIn(result["terminal"], {"banned-terminal", "banned-neighbor"})



class CrossFamilyTest(unittest.TestCase):
    """A fallback may not change the API family it was written for."""

    def rows(self):
        return [
            router(["gpt-6.2-sol"], tier="CHAT"),
            router(["img-a", "img-b"], tier="IMAGE"),
            row("gpt-6.2-sol"), row("gemini-3.8-flash"),
            row("img-a", window=0, mode="image_generation"),
            row("img-b", window=0, mode="image_generation"),
        ]

    def test_a_mixed_deployment_group_is_not_a_text_fallback(self):
        rows = [router(["chat", "mixed"]), row("chat"), row("mixed"),
                row("mixed", mode="video_generation")]
        self.assertEqual(live.group_kinds(rows)["mixed"], "mixed")
        self.assertEqual(live.tier_handoffs(rows), {})

    def test_chat_and_responses_groups_keep_their_tier_handoff(self):
        # Both deployments answer a text turn, so the group is text and the
        # A -> B failover is kept (in either deployment order); a live video
        # sibling still makes the group unresolved.
        for order in (("chat", "responses"), ("responses", "chat")):
            rows = [router(["a", "b"])]
            for name in ("a", "b"):
                rows += [row(name, mode=mode) for mode in order]
            self.assertEqual(live.group_kinds(rows)["a"], "chat")
            self.assertEqual(live.tier_handoffs(rows), {"a": ["b"]})
        rows = [router(["a", "b"]), row("a"), row("a", mode="responses"),
                row("a", mode="video_generation"), row("b")]
        self.assertEqual(live.group_kinds(rows)["a"], "mixed")
        self.assertEqual(live.tier_handoffs(rows), {})

    def test_fully_blocked_video_group_preserves_video_family(self):
        rows = [
            row("vid-only", window=0, mode="video_generation", blocked=True),
            row("chat-live"),
        ]
        self.assertEqual(live.group_kinds(rows)["vid-only"], "video")

    def test_blocked_sibling_kind_still_classifies_the_group(self):
        # Blocked status must not flip the family: a chat group with a
        # blocked video (or image) sibling is unresolved in both blocked
        # states, not ``chat`` while the media deployment is blocked and
        # ``mixed``/``video`` once it unblocks.
        for mode in ("video_generation", "image_generation"):
            chat_live = [row("g"), row("g", mode=mode, blocked=True)]
            media_live = [row("g", blocked=True), row("g", mode=mode)]
            for rows in (chat_live, media_live):
                self.assertEqual(live.group_kinds(rows)["g"], "mixed", mode)

    def test_a_mixed_tier_never_bridges_families(self):
        tiers = {"model_name": "auto", "model_info": {},
                 "litellm_params": {"complexity_router_config":
                                    {"tiers": {"IMAGE": ["img-a", "gpt-6.2-sol"]}}}}
        rows = [tiers, row("img-a", window=0, mode="image_generation"), row("gpt-6.2-sol")]
        self.assertEqual(live.tier_handoffs(rows), {})

    def test_an_image_chain_never_ends_on_a_chat_model(self):
        result = live.sanitize(self.rows(), {"fallbacks": [{"img-a": ["gpt-6.2-sol"]}]}, PRICES, measured=MEASURED, runaway={})
        graph = live.edges_from(result["fallbacks"])
        # The terminal is the last member, so the tier handoff still points at
        # it instead of the two writers disagreeing about the direction.
        self.assertEqual(result["terminals"]["image"], "img-b")
        self.assertEqual(graph.get("img-a"), ["img-b"])
        self.assertNotIn("img-b", graph)

    def test_a_chat_chain_does_not_point_at_a_media_group(self):
        result = live.sanitize(self.rows(), {"fallbacks": [{"gpt-6.2-sol": ["img-a"]}]}, PRICES, measured=MEASURED, runaway={})
        chain = live.edges_from(result["fallbacks"])["gpt-6.2-sol"]
        self.assertNotIn("img-a", chain)
        self.assertEqual(chain, ["gemini-3.8-flash"])

    def test_an_alias_is_neither_a_fallback_source_nor_a_target(self):
        # ``old-eol`` is a retired name the router redirects before dispatch, so
        # an edge through it only hides which deployment answered.
        rows = [router(["a"]), row("a"),
                row("gemini-3.8-flash"), row("claude-sonnet-5-5")]
        settings = {
            "fallbacks": [{"old-eol": ["gemini-3.8-flash"]},
                          {"a": ["old-eol", "claude-sonnet-5-5"]}],
            "model_group_alias": {"old-eol": "gemini-3.8-flash"},
        }
        result = live.sanitize(rows, settings, PRICES, measured=MEASURED, runaway={})
        graph = live.edges_from(result["fallbacks"])
        self.assertNotIn("old-eol", graph)
        for targets in graph.values():
            self.assertNotIn("old-eol", targets)
        self.assertIn("alias_redirect", {c.get("reason") for c in result["changes"]})

    def test_an_alias_is_never_the_terminal(self):
        rows = [row("gemini-3.8-flash"), row("claude-sonnet-5-5"), row("alias-model")]
        settings = {"fallbacks": [],
                    "model_group_alias": {"alias-model": "gemini-3.8-flash"}}
        result = live.sanitize(rows, settings, PRICES, measured=MEASURED, runaway={})
        self.assertNotEqual(result["terminal"], "alias-model")
        self.assertNotIn("alias-model", result["terminals"].values())

    def test_clearing_a_terminals_chain_is_recorded(self):
        rows = [router(["a", "b"]), row("a"), row("b"), row("gemini-3.8-flash")]
        settings = {"fallbacks": [{"gemini-3.8-flash": ["claude-sonnet-5-5"]}]}
        result = live.sanitize(rows, settings, PRICES, measured=MEASURED, runaway={})
        self.assertEqual(result["terminal"], "gemini-3.8-flash")
        self.assertIn(
            {"source": "gemini-3.8-flash", "before": ["claude-sonnet-5-5"],
             "after": [], "reason": "terminal_chain_cleared"},
            result["changes"],
        )

    def test_a_media_group_does_not_need_the_chat_context_floor(self):
        rows = [row("img-a", window=0, mode="image_generation")]
        facts = live.group_facts(rows)
        self.assertFalse(live.usable("img-a", facts))
        self.assertTrue(live.usable("img-a", facts, "image"))

    def test_verify_readback_retries_stale_replica_until_converged(self):
        class LaggingClient:
            def __init__(self):
                self.calls = 0

            def get(self, path):
                self.calls += 1
                if self.calls == 1:
                    return {"current_values": {"fallbacks": [{"a": ["dead"]}]}}
                return {"current_values": {"fallbacks": [{"a": ["live-term"]}]}}

        sleeps = []
        client = LaggingClient()
        actual, err = live._verify_readback(
            client,
            {"a": True, "dead": False, "live-term": True},
            {"chat": "live-term"},
            verify_delays=(0.25, 0.5),
            sleep=sleeps.append,
        )
        self.assertIsNone(err)
        self.assertEqual(actual, {"a": ["live-term"]})
        self.assertEqual(sleeps, [0.25])

    def test_cooling_incumbent_is_replaced_by_non_cooling_terminal(self):
        rows = [
            {"model_name": "gpt-6-luna", "model_info": {"id": "g1", "blocked": False, "max_input_tokens": 500000}},
            {"model_name": "gemini-3.8-flash", "model_info": {"id": "m1", "blocked": False, "max_input_tokens": 500000}},
            {"model_name": "gemini-3.8-flash", "model_info": {"id": "m2", "blocked": False, "max_input_tokens": 500000}},
        ]
        # Partial cooldown on gemini-3.8-flash (m1 cooling, m2 live) does NOT mark it cooling.
        cooling = live.cooling_groups(rows, {"g1", "m1"})
        self.assertEqual(cooling, {"gpt-6-luna"})
        chosen, _ = live.choose_terminal(
            rows, PRICES, set(), current="gpt-6-luna", cooling=cooling
        , measured=MEASURED, runaway={})
        self.assertEqual(chosen, "gemini-3.8-flash")

    def test_cliproxy_cooling_groups_reads_active_release_state(self):
        rows = [{
            "model_name": "gpt-5.6-luna",
            "litellm_params": {"model": "openai/gpt-5.6-luna", "litellm_credential_name": "cliproxyapi-shared"},
            "model_info": {"id": "d1", "blocked": False, "max_input_tokens": 500000},
        }]
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "cliproxy-rate-limit-state.json").write_text(json.dumps({
                "models": {
                    "gpt-5.6-luna": {
                        "deployments": ["d1"],
                        "expected_release": 2000.0,
                        "stuck": False,
                    }
                }
            }))
            self.assertEqual(live.cliproxy_cooling_groups(rows, (home,), now=1500.0), {"gpt-5.6-luna"})
            self.assertEqual(live.cliproxy_cooling_groups(rows, (home,), now=2500.0), set())

    def test_cliproxy_cooling_groups_falls_back_to_v1_when_v2_is_torn(self):
        rows = [{
            "model_name": "gpt-6-luna",
            "litellm_params": {"model": "openai/gpt-6-luna", "litellm_credential_name": "cliproxyapi-shared"},
            "model_info": {"id": "d1", "blocked": False, "max_input_tokens": 500000},
        }]
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "cliproxy-rate-limit-episodes-v2.json").write_text("not-json{")
            (home / "cliproxy-rate-limit-state.json").write_text(json.dumps({
                "models": {"gpt-6-luna": {"deployments": ["d1"], "expected_release": 2000.0,
                                          "stuck": False}},
            }))
            # The readable v1 copy keeps the home's cooldown basis alive.
            self.assertEqual(live.cliproxy_cooling_groups(rows, (home,), now=1500.0), {"gpt-6-luna"})
            self.assertEqual(live.cliproxy_cooling_groups(rows, (home,), now=2500.0), set())
            # Both torn: no basis is invented.
            (home / "cliproxy-rate-limit-state.json").write_text("also-broken[")
            self.assertEqual(live.cliproxy_cooling_groups(rows, (home,), now=1500.0), set())

    def test_cliproxy_cooling_groups_uses_the_index_without_a_usable_v2(self):
        rows = [{"model_name": "g", "model_info": {"id": "d1"},
                 "litellm_params": {"model": "openai/u"}}]
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "cliproxy-rate-limit-episode-index.json").write_text(
                json.dumps({"version": 2, "deployments": ["d1"]}))
            # The first v2 write failed: only the inventory exists.
            self.assertEqual(live.cliproxy_cooling_groups(rows, (home,), now=0.0), {"g"})
            v2 = home / "cliproxy-rate-limit-episodes-v2.json"
            v2.write_text(json.dumps({"version": 2, "deployments": []}))
            self.assertEqual(live.cliproxy_cooling_groups(rows, (home,), now=0.0), {"g"})
            # A valid empty map is authoritative over a stale inventory.
            v2.write_text(json.dumps({"version": 2, "deployments": {}}))
            self.assertEqual(live.cliproxy_cooling_groups(rows, (home,), now=0.0), set())

    def test_cliproxy_cooling_groups_reads_per_deployment_v2_episodes(self):
        rows = [{
            "model_name": "gpt-6-luna",
            "litellm_params": {"model": "openai/gpt-6-luna", "litellm_credential_name": "cliproxyapi-shared"},
            "model_info": {"id": "d1", "blocked": False, "max_input_tokens": 500000},
        }]
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "cliproxy-rate-limit-episodes-v2.json").write_text(json.dumps({
                "version": 2,
                "deployments": {
                    "d1": {"deployment": "d1", "model": "gpt-6-luna", "upstream": "gpt-6-luna",
                           "state": "not_recovering", "availability_held": True, "started_at": 1000.0},
                },
            }))
            self.assertEqual(live.cliproxy_cooling_groups(rows, (home,), now=1500.0), {"gpt-6-luna"})
            (home / "cliproxy-rate-limit-episodes-v2.json").write_text(json.dumps({
                "version": 2,
                "deployments": {
                    "d1": {"deployment": "d1", "model": "gpt-6-luna", "upstream": "gpt-6-luna",
                           "state": "cooling", "availability_held": False,
                           "started_at": 1000.0, "announced_reset_at": 2000.0,
                           "next_probe_at": 2100.0},
                },
            }))
            self.assertEqual(live.cliproxy_cooling_groups(rows, (home,), now=1500.0), {"gpt-6-luna"})
            # next_probe_at is only a re-probe schedule, not proof of recovery;
            # a persisted cooling episode stays cooling until cleared.
            self.assertEqual(live.cliproxy_cooling_groups(rows, (home,), now=2500.0), {"gpt-6-luna"})

    def test_cliproxy_cooling_groups_fails_closed_via_index_when_v2_unreadable_or_nondict(self):
        rows = [{
            "model_name": "gpt-6-luna",
            "litellm_params": {"model": "openai/gpt-6-luna", "litellm_credential_name": "cliproxyapi-shared"},
            "model_info": {"id": "d1", "blocked": False, "max_input_tokens": 500000},
        }]
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "cliproxy-rate-limit-episode-index.json").write_text(
                json.dumps({"version": 2, "deployments": ["d1"]})
            )
            (home / "cliproxy-rate-limit-episodes-v2.json").write_text("broken{json")
            self.assertEqual(live.cliproxy_cooling_groups(rows, (home,), now=1500.0), {"gpt-6-luna"})
            (home / "cliproxy-rate-limit-episodes-v2.json").write_text("[]")
            self.assertEqual(live.cliproxy_cooling_groups(rows, (home,), now=1500.0), {"gpt-6-luna"})

    def test_probe_live_terminal_skips_unhealthy_candidates(self):
        rows = [
            router(["claude-sonnet-5-5"]),
            {"model_name": "claude-sonnet-5-5", "model_info": {"id": "s1", "blocked": False, "max_input_tokens": 500000}},
            {"model_name": "gpt-6-luna", "model_info": {"id": "g1", "blocked": False, "max_input_tokens": 500000}},
            {"model_name": "gemini-3.8-flash", "model_info": {"id": "m1", "blocked": False, "max_input_tokens": 500000}},
        ]
        probed = []

        def fake_health(client, mid, timeout=15):
            probed.append(mid)
            return "ok" if mid == "m1" else "unhealthy"

        result, skipped = live._probe_live_terminal(
            None, rows, {"fallbacks": []}, PRICES, frozenset(), health=fake_health
        , measured=MEASURED, runaway={})
        self.assertEqual(probed, ["g1", "m1"])
        self.assertEqual(skipped, ["gpt-6-luna"])
        self.assertEqual(result["terminal"], "gemini-3.8-flash")


class SeedUnblockTest(unittest.TestCase):
    def test_manual_block_marker_survives_missing_ban_list(self):
        deployment = row("alpha", blocked=True)
        deployment["model_info"]["id"] = "a"
        deployment["model_info"]["auto_pool_manual_block"] = True

        class Client:
            def post(self, *args):
                raise AssertionError("manual block must not be cleared")

        self.assertEqual(
            live.seed_unblock(Client(), [deployment], {"alpha": "a"}, apply=True), []
        )

    def test_a_banned_seed_stays_blocked_and_its_neighbour_recovers(self):
        rows = []
        for name in ("alpha", "alpha-extra"):
            deployment = row(name, blocked=True)
            deployment["model_info"]["id"] = name
            rows.append(deployment)
        calls = []

        class Client:
            def post(self, path, body):
                calls.append(path)
                return {}

        unblocked = live.seed_unblock(
            Client(), rows, {"alpha": "alpha", "alpha-extra": "alpha-extra"},
            banned={"alpha"}, apply=True,
        )
        self.assertEqual(unblocked, ["alpha-extra"])
        self.assertEqual(calls, ["/model/alpha-extra/update"])

    def test_a_seed_whose_upstream_identity_is_banned_stays_blocked(self):
        deployment = row("alpha", blocked=True)
        deployment["model_info"]["id"] = "a"
        deployment["model_info"]["lmstudio_model_id"] = "org/foo"

        class Client:
            def post(self, *args):
                raise AssertionError("an upstream-banned seed must not be unblocked")

        self.assertEqual(
            live.seed_unblock(Client(), [deployment], {"alpha": "a"}, banned={"foo"}, apply=True),
            [],
        )


class MainEvidenceHomeTest(unittest.TestCase):
    def test_evidence_resolved_from_env_home_without_aa_cache(self):
        # No AA cache in any state home: the pinned/external evidence file
        # beside the env file must still be found, instead of reading it
        # from the stale default settings.home the cache lookup fell back to.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stale = root / "stale"
            env_home = root / "env"
            price_home = root / "prices"
            for home in (stale, env_home, price_home):
                home.mkdir()
            board = [float(i) for i in range(0, 101, 10)]
            (env_home / "auto-pool-benchmark-evidence.json").write_text(
                json.dumps({
                    "reference_population": {
                        "values": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]},
                    "entries": [
                        {"model": "gemini-3.8-flash", "benchmark": benchmark,
                         "score": 50, "reporter": "third_party",
                         "board": board}
                        for benchmark in ("hle", "ifbench")
                    ],
                }))
            (env_home / "gateway.env").write_text("")
            prices = price_home / "prices.json"
            prices.write_text(json.dumps(PRICES))
            rows = [router(["gpt-6.2-sol"]), row("gpt-6.2-sol"),
                    row("gemini-3.8-flash"), row("gemini-3.8-flash")]
            for index, item in enumerate(rows):
                item["model_info"]["id"] = f"id-{index}"

            class Client:
                def __init__(self, base, key):
                    pass

                def get(self, path, timeout=None):
                    if path.startswith("/health"):
                        return {"healthy_endpoints": [{}]}
                    return {"current_values": {"fallbacks": []}}

            settings = types.SimpleNamespace(
                home=stale, key="test-key", litellm_base="http://x")
            stdout = io.StringIO()
            with mock.patch.object(live.Settings, "from_env",
                                   return_value=settings), \
                    mock.patch.object(live, "Client", Client), \
                    mock.patch.object(live, "models", return_value=rows), \
                    mock.patch("auto_router_pool.spend_logs.terminal_runaway",
                               return_value={}), \
                    contextlib.redirect_stdout(stdout):
                code = live.main([
                    "--home", str(stale),
                    "--env-file", str(env_home / "gateway.env"),
                    "--prices", str(prices),
                ])
            self.assertEqual(code, 0)
            report = json.loads(stdout.getvalue())
            self.assertEqual(report["evidence_groups"], 1)
            self.assertEqual(report["terminal"], "gemini-3.8-flash")




class TerminalEvidenceTest(unittest.TestCase):
    """ADR 0029: no concept evidence, no general resort; floor is numeric."""

    def rows(self):
        return [row("laguna-xs-2.1"), row("laguna-xs-2.1"),
                row("gemini-3.8-flash"), row("gemini-3.8-flash")]

    def test_unmeasured_only_candidates_choose_no_terminal(self):
        self.assertEqual(
            live.choose_terminal(self.rows(), PRICES, set(), measured={}),
            (None, {}),
        )
        self.assertEqual(
            live.choose_terminal(self.rows(), PRICES, set(), measured=None),
            (None, {}),
        )

    def test_measured_candidate_is_chosen_over_cheaper_unmeasured(self):
        chosen, _ = live.choose_terminal(
            self.rows(), PRICES, set(),
            measured={"gemini-3.8-flash": 50.0}, runaway={},
        )
        self.assertEqual(chosen, "gemini-3.8-flash")

    def test_linked_value_below_floor_is_not_the_general_resort(self):
        chosen, _ = live.choose_terminal(
            self.rows(), PRICES, set(),
            measured={"laguna-xs-2.1": 27.56, "gemini-3.8-flash": 50.0}, runaway={},
            quality_floor=43.16,
        )
        self.assertEqual(chosen, "gemini-3.8-flash")
        chosen, _ = live.choose_terminal(
            self.rows(), PRICES, set(),
            measured={"laguna-xs-2.1": 27.56}, runaway={},
            quality_floor=43.16,
        )
        self.assertIsNone(chosen)

    def test_unmeasured_hop_is_stripped_from_chat_chain(self):
        rows = [router(["gpt-6.2-sol"]), row("gpt-6.2-sol"),
                row("laguna-xs-2.1"), row("gemini-3.8-flash")]
        result = live.sanitize(
            rows,
            {"fallbacks": [{"gpt-6.2-sol": ["laguna-xs-2.1", "gemini-3.8-flash"]}]},
            PRICES,
            measured={"gpt-6.2-sol": 53.8, "gemini-3.8-flash": 50.0}, runaway={},
            quality_floor=43.16,
        )
        graph = live.edges_from(result["fallbacks"])
        self.assertNotIn("laguna-xs-2.1", graph["gpt-6.2-sol"])
        self.assertEqual(result["terminal"], "gemini-3.8-flash")


class TerminalRunawayTest(unittest.TestCase):
    """ADR 0039: observed reasoning runaway disqualifies the chat resort."""

    # Both groups are family-less, so rank falls to price: laguna is the
    # cheaper candidate and wins unless the runaway gate removes it.
    PRICES_BOTH: ClassVar = {
        "laguna-xs-2.1": {"input_cost_per_token": 1e-8,
                          "output_cost_per_token": 1e-8},
        "gemini-3.8-flash": {"input_cost_per_token": 7.5e-7,
                             "output_cost_per_token": 3.75e-6},
    }

    def rows(self):
        return [row("laguna-xs-2.1"), row("laguna-xs-2.1"),
                row("gemini-3.8-flash"), row("gemini-3.8-flash")]

    MEASURED_BOTH: ClassVar = {"laguna-xs-2.1": 50.0, "gemini-3.8-flash": 50.0}

    def test_high_runaway_rate_candidate_is_excluded(self):
        # 79/3772 = 2.09% over 7 days: the 2026-12-30 nemotron shape.
        runaway = {"laguna-xs-2.1": {"n": 3772, "runaway": 79},
                   "gemini-3.8-flash": {"n": 3772, "runaway": 1}}
        chosen, _ = live.choose_terminal(
            self.rows(), self.PRICES_BOTH, {"gemini-3.8-pro"},
            measured=self.MEASURED_BOTH, runaway=runaway)
        self.assertEqual(chosen, "gemini-3.8-flash")

    def test_incumbent_with_high_runaway_rate_is_replaced(self):
        runaway = {"laguna-xs-2.1": {"n": 3772, "runaway": 79}}
        chosen, _ = live.choose_terminal(
            self.rows(), self.PRICES_BOTH, {"gemini-3.8-pro"}, current="laguna-xs-2.1",
            measured=self.MEASURED_BOTH, runaway=runaway)
        self.assertEqual(chosen, "gemini-3.8-flash")

    def test_small_sample_is_not_excluded(self):
        # 1/100 = 1.00% raw, but the sample cannot prove the ceiling.
        runaway = {"laguna-xs-2.1": {"n": 100, "runaway": 1}}
        chosen, _ = live.choose_terminal(
            self.rows(), self.PRICES_BOTH, {"gemini-3.8-pro"},
            measured=self.MEASURED_BOTH, runaway=runaway)
        self.assertEqual(chosen, "laguna-xs-2.1")

    def test_rate_below_ceiling_is_not_excluded(self):
        # 1/510 = 0.20%: the next-highest real group on 2026-12-30.
        runaway = {"laguna-xs-2.1": {"n": 510, "runaway": 1}}
        chosen, _ = live.choose_terminal(
            self.rows(), self.PRICES_BOTH, {"gemini-3.8-pro"},
            measured=self.MEASURED_BOTH, runaway=runaway)
        self.assertEqual(chosen, "laguna-xs-2.1")

    def test_no_runaway_evidence_fails_closed_for_chat(self):
        chosen, _ = live.choose_terminal(
            self.rows(), self.PRICES_BOTH, {"gemini-3.8-pro"}, measured=self.MEASURED_BOTH,
            runaway=None)
        self.assertIsNone(chosen)

    def test_runaway_row_distinguishes_normal_long_generation(self):
        from auto_router_pool.spend_logs import is_runaway_row
        # Normal long answer: far past 16384, mostly answer tokens.
        self.assertFalse(is_runaway_row(57874, 1000))
        self.assertFalse(is_runaway_row(20000, 5000))
        # Reasoning consumed the whole output: nothing was answered.
        self.assertTrue(is_runaway_row(16384, 16384))
        self.assertTrue(is_runaway_row(19768, 19768))
        # Exact power-of-two cap with no answer content is truncation.
        self.assertTrue(is_runaway_row(16384, None, content_chars=0))
        # A long answer that fills a client cap is not a reasoning loop:
        # the cap alone must not condemn answered generation.
        self.assertFalse(is_runaway_row(16384, 100, content_chars=5000))
        self.assertFalse(is_runaway_row(8192, 7949, content_chars=786))
        # Short all-reasoning replies are not the failure shape.
        self.assertFalse(is_runaway_row(500, 500))

    def test_runaway_hop_is_stripped_from_chat_chain(self):
        rows = [router(["gpt-6.2-sol"]), row("gpt-6.2-sol"),
                row("laguna-xs-2.1"), row("gemini-3.8-flash")]
        result = live.sanitize(
            rows,
            {"fallbacks": [{"gpt-6.2-sol": ["laguna-xs-2.1", "gemini-3.8-flash"]}]},
            PRICES,
            measured={"gpt-6.2-sol": 53.8, "laguna-xs-2.1": 50.0,
                      "gemini-3.8-flash": 50.0},
            runaway={"laguna-xs-2.1": {"n": 3772, "runaway": 79}},
        )
        graph = live.edges_from(result["fallbacks"])
        self.assertNotIn("laguna-xs-2.1", graph["gpt-6.2-sol"])
        self.assertEqual(result["terminal"], "gemini-3.8-flash")

    def test_sanitize_is_idempotent_with_runaway_exclusion(self):
        rows = [router(["gpt-6.2-sol"]), row("gpt-6.2-sol"),
                row("laguna-xs-2.1"), row("gemini-3.8-flash")]
        kwargs = {
            "measured": {"gpt-6.2-sol": 53.8, "laguna-xs-2.1": 50.0,
                         "gemini-3.8-flash": 50.0},
            "runaway": {"laguna-xs-2.1": {"n": 3772, "runaway": 79}},
        }
        first = live.sanitize(rows, {"fallbacks": []}, PRICES, **kwargs)
        second = live.sanitize(
            rows, {"fallbacks": first["fallbacks"]}, PRICES, **kwargs)
        self.assertEqual(second["fallbacks"], first["fallbacks"])
        self.assertEqual(second["changes"], [])


class MainRunawayEvidenceTest(unittest.TestCase):
    def test_unreadable_spend_logs_fails_closed_without_writing(self):
        rows = [router(["gpt-6.2-sol"]), row("gpt-6.2-sol"),
                row("gemini-3.8-flash", blocked=True),
                row("gemini-3.8-flash", blocked=True)]
        for index, item in enumerate(rows):
            item["model_info"]["id"] = f"id-{index}"
        posts = []

        class Client:
            def __init__(self, base, key):
                pass

            def get(self, path, timeout=None):
                return {"current_values": {"fallbacks": []}}

            def post(self, path, body):
                posts.append(path)
                return {}

        with tempfile.TemporaryDirectory() as directory:
            settings = types.SimpleNamespace(
                home=Path(directory), key="test-key", litellm_base="http://x")
            seed = Path(directory) / "seed.json"
            seed.write_text(json.dumps({"gemini-3.8-flash": "id-2"}))
            stdout = io.StringIO()
            with mock.patch.object(live.Settings, "from_env",
                                   return_value=settings), \
                    mock.patch.object(live, "Client", Client), \
                    mock.patch.object(live, "models", return_value=rows), \
                    mock.patch("auto_router_pool.spend_logs.terminal_runaway",
                               return_value=None), \
                    contextlib.redirect_stdout(stdout):
                code = live.main(["--apply", "--home", directory,
                                  "--seed-file", str(seed)])
            self.assertEqual(code, 1)
            self.assertEqual(posts, [])
            self.assertEqual(json.loads(stdout.getvalue())["error"],
                             "spend_logs_unreadable")

if __name__ == "__main__":
    unittest.main()
