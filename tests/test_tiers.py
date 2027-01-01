import unittest
from typing import ClassVar
from unittest import mock

from auto_router_pool import assign, tiers
from auto_router_pool.catalog import strip_routing_suffix


def setUpModule():
    """Install the measured token mix every price in these tests is weighted by.

    The pool refuses to price a run without a measurement, so the fixture is a
    mix a log would have produced: no module writes a default of its own.
    """
    assign.set_token_mix({"in": 24.0, "out": 6.0})


def ladder(**pairs):
    return {effort: {"index": index, "in": 1, "out": 1} for effort, index in pairs.items()}


class RedundancyTest(unittest.TestCase):
    def test_a_tier_with_one_member_on_one_deployment_is_withheld(self):
        # A fallback list with nothing behind its first choice is a single point
        # of failure: when that deployment cools down the group has no route.
        gaps = []
        kept = tiers.redundant(
            {"top": [("only", "max")], "light": [("a", "low"), ("b", "low")]},
            {"only": 1, "a": 1, "b": 1}, gaps,
        )
        self.assertEqual(list(kept), ["light"])
        self.assertEqual(gaps[0]["tier"], "top")
        self.assertEqual(gaps[0]["reason"], "one deployment and no fallback")

    def test_a_second_deployment_is_a_fallback_unit(self):
        kept = tiers.redundant({"top": [("only", "max")]}, {"only": 2})
        self.assertEqual(kept, {"top": [("only", "max")]})

    def test_a_second_member_is_a_fallback_unit(self):
        kept = tiers.redundant(
            {"top": [("one", "max"), ("two", "high")]}, {"one": 1, "two": 1},
        )
        self.assertEqual(kept["top"], [("one", "max"), ("two", "high")])

    def test_task_anchor_coverage_reports_missing_required_dimensions(self):
        # Missing constructs are reported per tier; they do not justify using
        # an unrelated aggregate score as that tier's floor.
        missing = tiers.task_anchor_gaps(
            "auto",
            {"budget": {"agentic": 70.0},
             "primary": {"agentic": 80.0},
             "premium": {"agentic": 90.0}},
        )
        self.assertTrue(missing)
        self.assertTrue(any("code" in item["missing"] for item in missing))
        self.assertTrue(all(item["tier"] != tiers.T_IMAGE for item in missing))

    def test_complete_task_anchor_coverage_selects_task_program(self):
        floors = {
            "budget": {"instruction": 20.0, "broad": 25.0},
            "primary": {"code": 70.0, "agentic": 75.0,
                        "multimodal": 50.0},
            "premium": {"code": 80.0, "agentic": 85.0,
                        "knowledge": 60.0, "calendar": 55.0,
                        "reasoning": 80.0, "science": 70.0},
        }
        self.assertEqual(tiers.task_anchor_gaps("auto", floors), [])

    def test_missing_calendar_scores_withhold_operations_without_weakening_its_floor(self):
        shared = {"code": 80.0, "agentic": 80.0, "knowledge": 80.0}
        full = {**shared, "calendar": 0.0}
        task = {name: {"max": {"index": 80.0, "in": 1, "out": 1, "dims": dims}}
                for name, dims in (("measured", full), ("missing", shared))}
        gaps, receipts = [], []

        def solve(floor):
            return tiers.routers(
                "missing", "measured", "missing", "measured", (), ladders=task,
                task_ladders={"auto": task}, task_floors={"auto": {"premium": floor}},
                gaps=gaps, constraints=receipts,
            )["auto"]

        self.assertEqual(solve(full)[tiers.T_OPS], [("measured", "high")])
        receipt = next(r for r in receipts if r.get("tier") == tiers.T_OPS)
        rejected = next(r for r in receipt["members"] if r["model"] == "missing")
        self.assertEqual(rejected["missing"], ["calendar"])
        self.assertNotIn(tiers.T_OPS, solve(shared))
        gap = next(g for g in gaps if g.get("tier") == tiers.T_OPS)
        self.assertEqual(gap["missing_evidence"], ["calendar"])
        self.assertEqual(gap["kept"], [])

    def test_partial_task_anchors_keep_complete_tiers_and_withhold_incomplete_ones(self):
        aggregate = {
            "p": ladder(max=60.0), "m": ladder(max=65.0),
            "b": ladder(max=30.0), "r": ladder(max=55.0),
            "task-hero": ladder(max=20.0), "aggregate-hero": ladder(max=99.0),
        }
        task = {
            "p": {"max": {"index": 60.0, "in": 1, "out": 1,
                           "dims": {"code": 60.0, "agentic": 60.0}}},
            "m": {"max": {"index": 65.0, "in": 1, "out": 1,
                           "dims": {"code": 65.0, "agentic": 65.0}}},
            "b": {"max": {"index": 30.0, "in": 1, "out": 1,
                           "dims": {"instruction": 30.0}}},
            "r": {"max": {"index": 55.0, "in": 1, "out": 1,
                           "dims": {"code": 55.0, "agentic": 55.0}}},
            "task-hero": {"max": {"index": 20.0, "in": 1, "out": 1,
                                   "dims": {"code": 90.0, "agentic": 90.0}}},
            "aggregate-hero": {"max": {"index": 99.0, "in": 1, "out": 1,
                                        "dims": {"code": 40.0, "agentic": 40.0}}},
        }
        gaps, constraints = [], []
        result = tiers.routers(
            "p", "m", "b", "r", (), ladders=aggregate, band=2.0,
            floors={"budget": 30.0, "primary": 60.0, "premium": 65.0},
            task_ladders={"auto": task},
            task_floors={"auto": {
                "primary": {"code": 88.0, "agentic": 88.0},
                "premium": {"code": 65.0, "agentic": 65.0},
                "budget": {"code": 30.0},
            }},
            gaps=gaps, constraints=constraints,
        )["auto"]
        code_models = [entry[0] for entry in result[tiers.T_CODE]]
        self.assertIn("task-hero", code_models)
        self.assertNotIn("aggregate-hero", code_models)
        self.assertNotIn(tiers.T_SIMPLE, result)
        simple_gap = next(gap for gap in gaps if gap["tier"] == tiers.T_SIMPLE)
        self.assertEqual(simple_gap["missing_evidence"], ["instruction"])
        code_receipt = next(
            receipt for receipt in constraints
            if receipt.get("router") == "auto"
            and receipt.get("tier") == tiers.T_CODE
        )
        self.assertEqual(code_receipt["floor"], {"code": 88.0, "agentic": 88.0})

    def test_explicit_empty_task_caps_do_not_inherit_aggregate_price_ratios(self):
        """Task winners compete on USD without an unrelated aggregate ratio ceiling."""
        aggregate = {
            "p": ladder(max=60.0), "m": ladder(max=65.0),
            "b": ladder(max=30.0), "r": ladder(max=55.0),
            "winner": ladder(max=20.0),
        }
        task = {
            name: {"max": {**rungs["max"], "dims": {
                "instruction": 90.0 if name == "winner" else 40.0,
            }}}
            for name, rungs in aggregate.items()
        }
        result = tiers.routers(
            "p", "m", "b", "r", (), ladders=aggregate,
            floors={"budget": 30.0, "primary": 60.0, "premium": 65.0},
            caps={role: (0.01, 0.01)
                  for role in ("budget", "primary", "premium")},
            task_ladders={"auto": task}, task_caps={"auto": {}},
            task_floors={"auto": {role: {"instruction": 90.0}
                                  for role in ("budget", "primary", "premium")}},
        )["auto"]
        self.assertEqual(result[tiers.T_SIMPLE], [("winner", "low")])

    def test_provider_effort_constraints_reach_compilation_and_growth(self):
        """A measured low rung is not publishable when live deployments only accept high."""
        ladders = {
            name: {"low": {"index": 80.0, "in": 0.1, "out": 0.1},
                   "high": {"index": 90.0, "in": 1.0, "out": 1.0}}
            for name in ("p", "m", "b", "r", "extra")
        }
        result = tiers.routers(
            "p", "m", "b", "r", (), ladders=ladders,
            floors={"budget": 80.0, "primary": 80.0, "premium": 80.0},
            effort_support={name: {"high"} for name in ladders},
        )
        simple = result["auto"][tiers.T_SIMPLE]
        self.assertTrue(simple)
        self.assertTrue(all(effort == "high" for _, effort in simple))
        self.assertIn(("extra", "high"), simple)

    def test_zero_quality_floor_is_preserved_against_negative_supplement(self):
        """A present zero remains a measurement when combining independent floors."""
        result = tiers.derived_tiers(
            "auto", {tiers.T_CODE: [("good", "max")]},
            {"good": {"max": {"index": 1.0, "in": 1.0, "out": 1.0,
                                "dims": {"code": 0.0, "agentic": 0.0}}},
             "low": {"max": {"index": 1.0, "in": 0.1, "out": 0.1,
                               "dims": {"code": -0.5, "agentic": -0.5}}}},
            {"primary": {"code": 0.0, "agentic": 0.0}}, None, lambda *_: True,
            quality_floors={"code": -1.0, "agentic": -1.0},
        )
        self.assertEqual(result[tiers.T_CODE], [("good", "medium")])

    def test_a_media_tier_is_never_withheld(self):
        # The text fallback tier cannot serve an image request, so withdrawing
        # the modality tier would reject the request instead of degrading it.
        kept = tiers.redundant(
            {
                tiers.T_IMAGE: [("dalle", "max")],
                "top": [("only", "max")],
                "light": [("a", "low"), ("b", "low")],
            },
            {"dalle": 1, "only": 1, "a": 1, "b": 1},
        )
        self.assertEqual(list(kept), [tiers.T_IMAGE, "light"])

    def test_a_vision_tier_with_one_live_unit_is_never_withheld(self):
        # #276 negative test: the text fallback cannot serve an image
        # request, so one live vision unit stays published; a vision tier
        # whose only unit is dead is still withheld.
        kept = tiers.redundant(
            {
                tiers.T_VISION: [("eye", "medium")],
                tiers.T_CHAT: [("a", "low"), ("b", "low")],
            },
            {"eye": 1, "a": 1, "b": 1},
        )
        self.assertEqual(kept[tiers.T_VISION], [("eye", "medium")])
        gaps = []
        kept = tiers.redundant(
            {
                tiers.T_VISION: [("eye", "medium")],
                tiers.T_CHAT: [("a", "low"), ("b", "low")],
            },
            {"eye": 0, "a": 1, "b": 1},
            gaps,
        )
        self.assertNotIn(tiers.T_VISION, kept)
        self.assertEqual(gaps[0]["tier"], tiers.T_VISION)

    def test_media_tiers_alone_do_not_withhold_every_text_tier(self):
        gaps = []
        plan = {
            tiers.T_IMAGE: [("dalle", None)],
            tiers.T_VIDEO: [("grok", None)],
            "top": [("only", "max")],
        }
        kept = tiers.redundant(plan, {"dalle": 1, "grok": 1, "only": 1}, gaps)
        self.assertEqual(kept, plan)
        self.assertEqual(gaps[0]["tier"], "*")

    def test_min_tiers_keeps_measured_tiers_when_withholding_drops_below_floor(self):
        gaps = []
        plan = {
            tiers.T_CHAT: [("a", "high"), ("b", "high")],
            tiers.T_CODE: [("sol", "medium")],
            tiers.T_OPS: [("astra", "high")],
        }
        kept = tiers.redundant(
            plan, {"a": 1, "b": 1, "sol": 1, "astra": 1}, gaps,
            min_tiers=tiers.MIN_TIERS,
        )
        self.assertEqual(kept, plan)
        self.assertEqual(gaps[0]["tier"], "*")

    def test_min_tiers_ignores_media_tiers_when_counting_text_floor(self):
        gaps = []
        plan = {
            tiers.T_CHAT: [("a", "high"), ("b", "high")],
            tiers.T_CODE: [("sol", "medium")],
            tiers.T_OPS: [("astra", "high")],
            tiers.T_VIDEO: [("grok", None)],
        }
        kept = tiers.redundant(
            plan, {"a": 1, "b": 1, "sol": 1, "astra": 1, "grok": 1}, gaps,
            min_tiers=tiers.MIN_TIERS,
        )
        self.assertEqual(kept, plan)
        self.assertEqual(gaps[0]["tier"], "*")

    def test_min_tiers_withholds_single_unit_tiers_when_enough_text_tiers_remain(self):
        gaps = []
        plan = {
            tiers.T_CHAT: [("a", "high"), ("b", "high")],
            tiers.T_CODE: [("c", "medium"), ("d", "medium")],
            tiers.T_OPS: [("astra", "high")],
        }
        kept = tiers.redundant(
            plan, {"a": 1, "b": 1, "c": 1, "d": 1, "astra": 1}, gaps,
            min_tiers=tiers.MIN_TIERS,
        )
        self.assertEqual(list(kept), [tiers.T_CHAT, tiers.T_CODE])
        self.assertEqual([item["tier"] for item in gaps], [tiers.T_OPS])

    def test_withholding_every_tier_falls_back_to_the_measured_map(self):
        # An empty router dispatches nothing at all, which is worse than the
        # risk being avoided, so the plan is published and the gap is reported.
        gaps = []
        plan = {"top": [("only", "max")]}
        self.assertEqual(tiers.redundant(plan, {"only": 1}, gaps), plan)
        self.assertEqual(gaps[0]["tier"], "*")


class RoutersTest(unittest.TestCase):
    def setUp(self):
        self.routers = tiers.routers(
            "primary", "premium", "budget", "runner-up", ("micro-a", "micro-b")
        )

    def test_expected_tier_counts(self):
        # Media tiers are absent until a deployment of that modality exists,
        # and the frontier tier is withheld without a measurement to place.
        self.assertEqual(len(self.routers["auto"]), 7)
        self.assertEqual(len(self.routers["auto-classify"]), 4)
        self.assertEqual(len(self.routers["auto-security"]), 4)
        self.assertEqual(len(self.routers["auto-advisor"]), 4)

    def test_no_router_exceeds_the_engine_cap(self):
        for name, tier_map in self.routers.items():
            self.assertGreaterEqual(len(tier_map), tiers.MIN_TIERS, name)
            self.assertLessEqual(len(tier_map), tiers.MAX_TIERS, name)

    def test_every_published_tier_has_a_model(self):
        for tier_map in self.routers.values():
            for tier, entries in tier_map.items():
                self.assertTrue(entries, tier)

    def test_every_auto_tier_is_described_exactly_once(self):
        published = set(self.routers["auto"])
        self.assertTrue(published <= set(tiers.AUTO))
        self.assertEqual(len(tiers.AUTO), len(set(tiers.AUTO)))
        for tier in published:
            self.assertIn(tier, tiers.AUTO_DEFINITIONS)

    def test_definitions_and_examples_cover_the_taxonomy(self):
        # MECE at the contract level: every shipped name is defined exactly once
        # with its own text and its own example. Pricing is not per tier any
        # more -- it is the pool's measured token mix -- so there is no profile
        # table that a tier could be missing from.
        self.assertEqual(set(tiers.AUTO), set(tiers.AUTO_DEFINITIONS))
        self.assertEqual(set(tiers.AUTO), set(tiers.AUTO_EXAMPLES))
        self.assertEqual(
            len(set(tiers.AUTO_DEFINITIONS.values())), len(tiers.AUTO_DEFINITIONS)
        )

    def test_no_empty_model_names(self):
        for tier_map in self.routers.values():
            for tier, entries in tier_map.items():
                for model, _ in entries:
                    self.assertTrue(model, tier)

    def test_no_duplicate_model_inside_a_tier(self):
        for tier_map in self.routers.values():
            for tier, entries in tier_map.items():
                names = [model for model, _ in entries]
                self.assertEqual(len(names), len(set(names)), tier)

    def test_efforts_are_known(self):
        allowed = {"low", "medium", "high", "xhigh", "max"}
        for tier_map in self.routers.values():
            for entries in tier_map.values():
                for _, effort in entries:
                    self.assertIn(effort, allowed)

    def test_frontier_is_withheld_without_a_measurement(self):
        # No template means no top tier until the roster can place one.
        self.assertNotIn(tiers.FRONTIER, self.routers["auto"])

    def test_light_tier_does_not_use_low_effort_for_budget(self):
        simple = self.routers["auto"][tiers.T_SIMPLE]
        self.assertEqual(simple[0], ("budget", "medium"))

    def test_contract_covers_exactly_the_published_tiers(self):
        built = tiers.policies(self.routers)
        defined = [item["name"] for item in built["auto"]["tier_definitions"]]
        self.assertEqual(defined, list(self.routers["auto"]))
        self.assertIn(built["auto"]["fallback_tier"], defined)
        self.assertTrue(built["auto"]["classification_examples"])

    def test_contract_fallback_tier_prefers_text_over_media(self):
        built = tiers.contract(
            {tiers.T_VIDEO: [("v", None)], tiers.T_CODE: [("c", "medium")]},
            tiers.AUTO_DEFINITIONS, tiers.AUTO_EXAMPLES,
            tiers.T_CHAT,
        )
        self.assertEqual(built["fallback_tier"], tiers.T_CODE)

    def test_focus_routers_do_not_define_their_own_tiers(self):
        # Focus templates keep their severity taxonomy and must not carry custom
        # definitions or a private prompt.
        built = tiers.policies(self.routers)
        for name in ("auto-security", "auto-advisor"):
            self.assertNotIn("tier_definitions", built[name])
            self.assertNotIn("classification_prompt", built[name])

    def test_policies_use_tier_taxonomy_not_a_builtin_router_name(self):
        # A router label is chosen by the operator; the task taxonomy decides
        # which contract it receives.
        maps = {
            "my-primary": self.routers["auto"],
            "my-focus": self.routers["auto-security"],
        }
        built = tiers.policies(maps)
        self.assertIn("tier_definitions", built["my-primary"])
        self.assertNotIn("tier_definitions", built["my-focus"])
        self.assertIn("classification_prompt", built["my-primary"])
        self.assertNotIn("classification_prompt", built["my-focus"])

    def test_every_router_classifies_every_request(self):
        for name, settings in tiers.policies(self.routers).items():
            self.assertEqual(settings["classification_mode"], "every_request", name)
            self.assertFalse(settings["session_affinity"], name)

    def test_free_models_do_not_reorder_the_classification_group(self):
        # Classification is judged on label stability, not price, so a free
        # deployment must not lead its model group there.
        ladders = {
            "primary": {"high": {"index": 55.0, "in": 3, "out": 15}},
            "runner": {"high": {"index": 50.0, "in": 3, "out": 15}},
            "free": {"high": {"index": 52.0, "in": 3, "out": 15}},
        }
        plain = tiers.routers(
            "primary", "premium", "budget", "runner", ("micro",), ladders=ladders, band=3.0
        )
        boosted = tiers.routers(
            "primary", "premium", "budget", "runner", ("micro",),
            ladders=ladders, band=3.0, free_models={"free"},
        )
        self.assertEqual(plain["auto-classify"], boosted["auto-classify"])
        self.assertTrue(
            any(chain and chain[0][0] == "free" for chain in boosted["auto"].values())
        )

    def test_focus_routers_use_the_shipped_tiers(self):
        for name in ("auto-classify", "auto-security", "auto-advisor"):
            self.assertEqual(tuple(self.routers[name]), tiers.SHIPPED, name)

    def test_security_keeps_a_code_literate_light_tier(self):
        simple = self.routers["auto-security"]["SIMPLE"]
        self.assertEqual(simple[0], ("budget", "medium"))
        self.assertIn(("primary", "low"), simple)

    def test_monitoring_starts_on_the_budget_model(self):
        self.assertEqual(self.routers["auto-advisor"]["SIMPLE"][0], ("budget", "medium"))
        self.assertEqual(self.routers["auto-advisor"]["COMPLEX"][0], ("primary", "medium"))

    def test_unavailable_groups_do_not_enter_compiled_tiers(self):
        ladders = {
            "p": ladder(max=60.0), "m": ladder(max=65.0),
            "b": ladder(max=30.0), "r": ladder(max=55.0),
            "cooling": ladder(max=64.0),
        }
        planned = tiers.routers(
            "p", "m", "b", "r", (), ladders=ladders, band=3.0,
            floors={"budget": 30.0, "primary": 60.0, "premium": 65.0},
            unavailable={"cooling"},
        )
        self.assertNotIn(
            "cooling",
            [model for model, _ in tiers.members(
                ladders, 30.0, unavailable={"cooling"},
            )],
        )
        self.assertFalse(any(
            model == "cooling"
            for tier_map in planned.values()
            for entries in tier_map.values()
            for model, _ in entries
        ))

    def test_tier_membership_comes_from_the_roster_not_a_template(self):
        ladders = {
            "p": ladder(max=55.0),
            "m": ladder(max=60.0),
            "b": ladder(max=45.0),
            "r": ladder(max=50.0),
            "extra": ladder(max=52.0),
            "weak": ladder(max=40.0),
        }
        routers = tiers.routers(
            "p", "m", "b", "r", (), ladders=ladders, band=3.0,
            floors={"budget": 40.0, "primary": 50.0, "premium": 57.0},
        )
        code = [model for model, _ in routers["auto"][tiers.T_CODE]]
        self.assertIn("extra", code)
        self.assertIn("r", code)
        # p is 5 points above the primary floor, beyond the roster's measured
        # resolution of 2: it is not a same-score fallback for this cell.
        self.assertNotIn("p", code)
        self.assertNotIn("weak", code)

    def test_a_rung_within_the_roster_resolution_joins_the_tier(self):
        # The floor is the primary role's serving rung. "near" measures 0.1
        # below it, which the roster cannot separate (its finest step is 0.2),
        # so the tier admits it; "far" is a full step and a half below, which the
        # roster does resolve, so it stays out. Nothing here is a constant.
        ladders = {
            "p": ladder(low=54.7, medium=54.9),
            "m": ladder(low=59.8, medium=60.0),
            "b": ladder(low=30.0, medium=30.2),
            "r": ladder(low=48.0, medium=48.2),
            "near": ladder(low=54.6, medium=54.8),
            "far": ladder(low=54.4, medium=54.6),
        }
        routers = tiers.routers(
            "p", "m", "b", "r", (), ladders=ladders, band=0.2,
            floors={"budget": 30.0, "primary": 54.9, "premium": 59.0},
        )
        code = [model for model, _ in routers["auto"][tiers.T_CODE]]
        self.assertIn("near", code)
        self.assertNotIn("far", code)

    def test_a_complete_task_scale_sets_tier_membership(self):
        # Aggregate index says the opposite: hero is weak overall but strongest
        # on the task, weak is strong overall but fails the task floor.
        aggregate = {
            "p": ladder(max=60.0), "m": ladder(max=65.0), "b": ladder(max=30.0),
            "r": ladder(max=55.0), "hero": ladder(max=40.0), "weak": ladder(max=70.0),
        }
        task = {
            "p": ladder(max=60.0), "m": ladder(max=65.0), "b": ladder(max=30.0),
            "r": ladder(max=55.0), "hero": ladder(max=90.0), "weak": ladder(max=10.0),
        }
        routers = tiers.routers(
            "p", "m", "b", "r", (), ladders=aggregate, band=3.0,
            floors={"budget": 30.0, "primary": 60.0, "premium": 65.0},
            task_ladders={"auto": task},
            task_floors={"auto": {"budget": 30.0, "primary": 90.0, "premium": 65.0}},
        )
        code = [model for model, _ in routers["auto"][tiers.T_CODE]]
        self.assertIn("hero", code)
        self.assertNotIn("weak", code)

    def test_a_short_tier_widens_by_the_smallest_reported_relaxation(self):
        # Nothing reaches the primary floor (60), but the budget anchor (30)
        # sits below it, so the code tier relaxes its floor just far enough to
        # hold a fallback list (to 40, the second-best model) and reports the
        # amount instead of being withheld.
        ladders = {
            "p": ladder(max=40.0), "m": ladder(max=45.0),
            "b": ladder(max=30.0), "r": ladder(max=35.0),
        }
        gaps, relaxations, constraints = [], [], []
        routers = tiers.routers(
            "p", "m", "b", "r", (), ladders=ladders, band=3.0,
            floors={"budget": 30.0, "primary": 60.0, "premium": 65.0},
            gaps=gaps, relaxations=relaxations, constraints=constraints,
        )
        code = [model for model, _ in routers["auto"][tiers.T_CODE]]
        self.assertEqual(sorted(code), ["m", "p"])
        constraint = next(r for r in constraints
                          if r["router"] == "auto" and r["tier"] == tiers.T_CODE)
        admitted = {r["model"]: r for r in constraint["members"] if r["admitted"]}
        self.assertEqual(sorted(admitted), sorted(code))
        self.assertEqual(admitted["p"]["effort"], "max")
        self.assertEqual(admitted["p"]["strict"]["reason"], "below_floor")
        self.assertEqual(admitted["p"]["relaxed"], ["floor:intel"])
        self.assertNotIn("reason", admitted["p"])
        receipt = next(
            item for item in relaxations
            if item["router"] == "auto" and item["tier"] == tiers.T_CODE
        )
        self.assertEqual(receipt["role"], "primary")
        self.assertEqual(receipt["want"], 2)
        floor = [entry for entry in receipt["relaxed"]
                 if entry["constraint"] == "floor:intel"]
        # One rung per model means no measured resolution, so no slack: the
        # amount is the floor (60) minus the weaker admitted model (40).
        self.assertAlmostEqual(floor[0]["amount"], 20.0)
        self.assertFalse([gap for gap in gaps if gap["tier"] == tiers.T_CODE])

    def test_an_unfillable_bottom_tier_is_withheld_and_says_why(self):
        # The only anchor is the floor itself: there is no measured tier below
        # to relax towards, so the tier is withheld and the floor reported.
        ladders = {
            "p": ladder(max=40.0), "m": ladder(max=45.0),
            "b": ladder(max=30.0), "r": ladder(max=35.0),
        }
        gaps, relaxations = [], []
        routers = tiers.routers(
            "p", "m", "b", "r", (), ladders=ladders, band=3.0,
            floors={"budget": 60.0, "primary": 60.0, "premium": 65.0},
            gaps=gaps, relaxations=relaxations,
        )
        self.assertNotIn(tiers.T_CODE, routers["auto"])
        reported = [gap for gap in gaps if gap["tier"] == tiers.T_CODE]
        self.assertEqual(len(reported), 1)
        self.assertEqual(reported[0]["role"], "primary")
        self.assertEqual(reported[0]["floor"], 60.0)
        self.assertEqual(reported[0]["router"], "auto")
        self.assertEqual(reported[0]["candidates"], len(ladders))
        self.assertEqual(reported[0]["kept"], [])
        receipt = next(
            item for item in relaxations
            if item["router"] == "auto" and item["tier"] == tiers.T_CODE
        )
        self.assertEqual(receipt["status"], "unrelaxable")
        self.assertIn("floor_limit:intel", receipt["unrelaxable"][0]["reasons"])

    def test_a_filled_tier_reports_no_gap(self):
        ladders = {
            "p": ladder(max=60.0), "m": ladder(max=65.0),
            "b": ladder(max=30.0), "r": ladder(max=55.0),
        }
        gaps = []
        tiers.routers(
            "p", "m", "b", "r", (), ladders=ladders, band=3.0,
            floors={"budget": 30.0, "primary": 58.0, "premium": 60.0},
            gaps=gaps,
        )
        # The top tier is a placement question, not a floor question: its gap
        # (if any) is reported separately and never reuses a template.
        self.assertEqual([gap for gap in gaps if gap["tier"] != tiers.FRONTIER], [])

    def test_top_tier_comes_from_the_placement_not_a_peak_effort_template(self):
        # With no ladder there is nothing to place, so the tier is withheld.
        routers = tiers.routers("primary", "premium", "budget", "runner-up", ())
        self.assertNotIn(tiers.FRONTIER, routers["auto"])
        self.assertEqual(
            routers["auto-security"]["REASONING"][0], ("premium", "xhigh")
        )

    def test_provider_risk_keeps_a_weak_provider_off_the_general_routers(self):
        # Two rosters measure identically and cost the same. The weak provider
        # (a 5-hour usage cap) takes the row x[m] <= 0 on every general router,
        # so one exhausted quota cannot darken every tier of ``auto`` at once;
        # the security router's LP weighs the same model in its objective
        # instead of banning it, so it stays routable exactly there.
        ladders = {
            name: {"high": {"index": 60.0, "in": 1.0, "out": 1.0}}
            for name in ("kimi", "sol")
        }
        risk = {"kimi": 0.0, "sol": 1.0}
        routers = tiers.routers(
            "kimi", "kimi", "kimi", "kimi", (),
            ladders=ladders,
            floors={"budget": 40.0, "primary": 40.0, "premium": 40.0},
            band=3.0,
            provider_risk=risk, risk_cap=0.0,
        )
        for router in ("auto", "auto-classify", "auto-advisor"):
            published = {
                model
                for entries in routers[router].values()
                for model, _ in entries
            }
            self.assertEqual(published, {"sol"}, router)
        self.assertNotEqual(routers["auto-security"], {})
        security_members = {
            model
            for entries in routers["auto-security"].values()
            for model, _ in entries
        }
        self.assertIn("kimi", security_members)

    def test_top_gap_names_provider_risk_not_contract_rejection(self):
        ladders = {"kimi": {"high": {"index": 60.0, "in": 1.0, "out": 1.0}}}
        gaps = []
        kept = tiers._top(
            ("premium",), {"premium": "kimi"}, ladders, None, None,
            gaps=gaps, provider_risk={"kimi": 0.0}, risk_cap=0.0,
        )
        self.assertEqual(kept, [])
        self.assertEqual(len(gaps), 1)
        self.assertNotIn("contract_rejected", gaps[0])
        self.assertEqual(gaps[0]["excluded"],
                         [{"model": "kimi", "reasons": ["provider_risk_cap"]}])
        self.assertNotIn("contract", gaps[0]["reason"])

    def test_micro_reinsertion_respects_the_provider_risk_cap(self):
        # ``--micro`` puts a model back into the light tier after the program
        # ran; the cap that kept it out of the program must keep it out here,
        # while the security router (no tier risk) still accepts it.
        ladders = {
            name: {"high": {"index": 60.0, "in": 1.0, "out": 1.0}}
            for name in ("kimi", "sol")
        }
        routers = tiers.routers(
            "sol", "sol", "sol", "sol", ("kimi",),
            ladders=ladders,
            floors={"budget": 40.0, "primary": 40.0, "premium": 40.0},
            band=3.0,
            provider_risk={"kimi": 0.0, "sol": 1.0}, risk_cap=0.0,
        )
        for router in ("auto", "auto-classify", "auto-advisor"):
            published = {
                model for entries in routers[router].values()
                for model, _ in entries
            }
            self.assertNotIn("kimi", published, router)

    def test_micro_reinsertion_respects_supported_efforts(self):
        # 2026-12-30: the micro seed put gpt-5.6-luna into the light
        # tier at low, a rung its deployments do not accept
        # (none/medium/high/xhigh), and the writer refused auto and
        # auto-classify. The seed serves at the highest accepted rung
        # at or below the band; a group accepting nothing at or below
        # low is not seeded.
        ladders = {"sol": {"high": {"index": 60.0, "in": 1.0, "out": 1.0}}}
        routers = tiers.routers(
            "sol", "sol", "sol", "sol", ("luna", "high-only"),
            ladders=ladders,
            floors={"budget": 40.0, "primary": 40.0, "premium": 40.0},
            band=3.0,
            effort_support={
                "luna": {"none", "medium", "high", "xhigh"},
                "high-only": {"high"},
            },
        )
        for router in ("auto", "auto-classify"):
            entries = [
                entry
                for tier_entries in routers[router].values()
                for entry in tier_entries
            ]
            self.assertIn(("luna", "none"), entries, router)
            self.assertNotIn(("luna", "low"), entries, router)
            self.assertNotIn(
                "high-only", [model for model, _ in entries], router)

    def test_provider_risk_with_no_weak_model_changes_nothing(self):
        ladders = {
            name: {"high": {"index": 60.0, "in": 1.0, "out": 1.0}}
            for name in ("kimi", "sol")
        }
        base = tiers.routers(
            "kimi", "kimi", "kimi", "kimi", (),
            ladders=ladders,
            floors={"budget": 40.0, "primary": 40.0, "premium": 40.0},
            band=3.0,
        )
        with_risk = tiers.routers(
            "kimi", "kimi", "kimi", "kimi", (),
            ladders=ladders,
            floors={"budget": 40.0, "primary": 40.0, "premium": 40.0},
            band=3.0,
            provider_risk={"kimi": 1.0, "sol": 1.0}, risk_cap=0.0,
        )
        self.assertEqual(base, with_risk)


class RequiredScoreTest(unittest.TestCase):
    def test_partial_score_does_not_publish_strix_complex(self):
        ladder_with_code = {name: {"high": {
            "index": 80, "in": 1, "out": 1, "dims": {"code": 80},
        }} for name in ("primary", "premium", "budget", "runner-up")}
        gaps = []
        built = tiers.routers(
            "primary", "premium", "budget", "runner-up",
            ladders=ladder_with_code,
            floors={"budget": 40, "primary": 60, "premium": 70},
            task_ladders={"auto-strix": ladder_with_code},
            task_floors={"auto-strix": {
                "budget": {"code": 40}, "primary": {"code": 60},
                "premium": {"code": 70},
            }},
            gaps=gaps,
        )
        self.assertNotIn("COMPLEX", built["auto-strix"])
        self.assertTrue(any(
            gap.get("router") == "auto-strix" and gap.get("tier") == "COMPLEX"
            and gap.get("missing_evidence") == ["agentic"]
            for gap in gaps
        ))


class MediaTierTest(unittest.TestCase):
    """The media family is solved, but a chat router never publishes it."""

    def auto_tiers(self, specialized):
        return tiers.auto_tiers(
            "primary", "premium", "budget", "runner-up", (), None, None,
            specialized,
        )

    def routers(self, specialized):
        return tiers.routers(
            "primary", "premium", "budget", "runner-up", (),
            specialized=specialized,
        )["auto"]

    def test_media_tiers_hold_only_their_own_modality(self):
        built = self.auto_tiers({"image": ["painter"], "video": ["filmer"]})
        self.assertEqual(built[tiers.T_IMAGE], [("painter", None)])
        self.assertEqual(built[tiers.T_VIDEO], [("filmer", None)])

    def test_a_chat_router_does_not_publish_media_tiers(self):
        built = self.routers({"image": ["painter"], "video": ["filmer"]})
        self.assertNotIn(tiers.T_IMAGE, built)
        self.assertNotIn(tiers.T_VIDEO, built)

    def test_text_tiers_never_fall_back_to_a_generator(self):
        built = self.auto_tiers({"image": ["painter"], "video": ["filmer"]})
        for tier, entries in built.items():
            if tier in tiers.MEDIA_TIERS:
                continue
            self.assertNotIn("painter", [model for model, _ in entries], tier)
            self.assertNotIn("filmer", [model for model, _ in entries], tier)

    def test_media_tiers_disappear_without_a_deployment(self):
        built = self.auto_tiers({"image": [], "video": []})
        self.assertNotIn(tiers.T_IMAGE, built)
        self.assertNotIn(tiers.T_VIDEO, built)

    def test_media_entries_carry_no_effort(self):
        built = self.auto_tiers({"image": ["painter"], "video": []})
        _, configs = tiers.build(built)
        self.assertEqual(configs[tiers.T_IMAGE][0]["litellm_params"], {})


class TopEffortTest(unittest.TestCase):
    def test_picks_highest_measured_index(self):
        self.assertEqual(
            tiers.top_effort({"xhigh": {"index": 50.0}, "max": {"index": 49.2}}),
            "xhigh",
        )
        self.assertEqual(
            tiers.top_effort({"xhigh": {"index": 23.5}, "max": {"index": 27.9}}),
            "max",
        )

    def test_empty_ladder_falls_back_to_xhigh(self):
        self.assertEqual(tiers.top_effort({}), "xhigh")


class BuildTest(unittest.TestCase):
    def test_build_matches_litellm_shape(self):
        tier_map = {"SIMPLE": [("a", "low"), ("b", "medium")]}
        built, configs = tiers.build(tier_map)
        self.assertEqual(built, {"SIMPLE": ["a", "b"]})
        self.assertEqual(
            configs["SIMPLE"][1],
            {"model_name": "b", "litellm_params": {
                "reasoning_effort": "medium",
                "allowed_openai_params": ["reasoning_effort"],
            }},
        )

    def test_build_dedupes_registered_spellings_by_canonical_name(self):
        # A deployment registered under two spellings, e.g. ``foo`` and
        # ``foo-openrouter``, must appear once in the tier under its canonical
        # name (Graphify PRRT_kwDOV1FUMs7I8_-4).
        tier_map = {"SIMPLE": [("foo", "high"), ("foo-openrouter", "low")]}
        built, configs = tiers.build(tier_map)
        self.assertEqual(built, {"SIMPLE": ["foo"]})
        self.assertEqual([e["model_name"] for e in configs["SIMPLE"]], ["foo"])

    def test_build_publishes_canonical_name_never_the_routing_suffix(self):
        # A suffixed entry is serialized under its stripped name so
        # apply.plan's serialization comparison succeeds
        # (Graphify PRRT_kwDOV1FUMs7I8_-9, ADR 0008).
        tier_map = {"SIMPLE": [("lfm-3-1.7b-openrouter", "high")]}
        built, configs = tiers.build(tier_map)
        self.assertEqual(built, {"SIMPLE": ["lfm-3-1.7b"]})
        self.assertEqual(configs["SIMPLE"][0]["model_name"], "lfm-3-1.7b")
        self.assertEqual(
            [(strip_routing_suffix(m), e or None) for m, e in tier_map["SIMPLE"]],
            [(i["model_name"], i["litellm_params"].get("reasoning_effort"))
             for i in configs["SIMPLE"]],
        )

    def test_build_strips_routing_suffix_from_existing_tier_entries(self):
        tier_map = {"SIMPLE": [("lfm-3-1.7b-openrouter", "max"),
                               ("lfm-3-1.7b", "max"),
                               ("llama-nim", "high")]}
        built, configs = tiers.build(tier_map)
        # Canonical names only: the suffix is never published and the canonical
        # name already present in the tier is not duplicated (ADR 0008).
        self.assertEqual(built, {"SIMPLE": ["lfm-3-1.7b", "llama"]})
        self.assertEqual(
            configs["SIMPLE"][0],
            {"model_name": "lfm-3-1.7b",
             "litellm_params": {
                 "reasoning_effort": "max",
                 "allowed_openai_params": ["reasoning_effort"],
             }},
        )
        self.assertEqual(
            configs["SIMPLE"][1]["litellm_params"], {
                "reasoning_effort": "high",
                "allowed_openai_params": ["reasoning_effort"],
            }
        )

    def test_build_supports_fall_back_to_canonical_name(self):
        tier_map = {"SIMPLE": [("lfm-3-1.7b-openrouter", "medium")]}
        _, configs = tiers.build(
            tier_map, {"lfm-3-1.7b": {"low", "high", "max"}})
        self.assertEqual(
            configs["SIMPLE"][0]["litellm_params"], {
                "reasoning_effort": "high",
                "allowed_openai_params": ["reasoning_effort"],
            }
        )

    def test_an_undeclared_solved_effort_is_not_published(self):
        tier_map = {"SIMPLE": [("k-exaone", "medium"), ("other", "medium")]}
        # Empty allowed set = explicit negative provider evidence: every solved
        # rung is unsafe for k-exaone, so it is not published at all.
        _, configs = tiers.build(tier_map, {"k-exaone": set(), "other": {"medium"}})
        self.assertNotIn("k-exaone", configs["SIMPLE"])
        self.assertEqual(
            configs["SIMPLE"][0]["litellm_params"], {
                "reasoning_effort": "medium",
                "allowed_openai_params": ["reasoning_effort"],
            }
        )

    def test_unsupported_xhigh_moves_to_max(self):
        self.assertEqual(tiers.clamp_effort("xhigh", {"low", "high", "max"}), "max")

    def test_unsupported_none_moves_to_adjacent_minimal(self):
        # A sonnet ladder starts at minimal and rejects none; publishing
        # the solved ``none`` rung verbatim is the reported failure.
        allowed = {"minimal", "low", "medium", "high", "xhigh", "max"}
        self.assertEqual(tiers.clamp_effort("none", allowed), "minimal")
        _, configs = tiers.build({"SIMPLE": [("sonnet", "none")]}, {"sonnet": allowed})
        self.assertEqual(
            configs["SIMPLE"][0]["litellm_params"]["reasoning_effort"], "minimal")

    def test_unknown_effort_is_not_published(self):
        self.assertIsNone(tiers.clamp_effort("turbo", {"low", "high"}))
        self.assertIsNone(tiers.clamp_effort("high", {"turbo"}))

    def test_native_reasoning_model_omits_allowed_openai_params(self):
        tier_map = {"COMPLEX": [("claude-sonnet-5-5-high", "high"), ("other", "high")]}
        _, configs = tiers.build(
            tier_map,
            native_reasoning_models={"claude-sonnet-5-5-high"},
        )
        self.assertEqual(
            configs["COMPLEX"][0]["litellm_params"],
            {"reasoning_effort": "high"},
        )
        self.assertEqual(
            configs["COMPLEX"][1]["litellm_params"],
            {
                "reasoning_effort": "high",
                "allowed_openai_params": ["reasoning_effort"],
            },
        )

    def test_single_micro_model_still_builds(self):
        routers = tiers.routers("p", "m", "b", "r", ("only-one",))
        for entries in routers["auto"].values():
            self.assertTrue(all(name for name, _ in entries))




class ClampEffortPropertyTest(unittest.TestCase):
    def test_supported_effort_unchanged(self):
        from auto_router_pool.tiers import clamp_effort
        for eff in ("low", "medium", "high", "max"):
            self.assertEqual(clamp_effort(eff, {eff}), eff)

    def test_empty_allowed_rejects_effort(self):
        from auto_router_pool.tiers import clamp_effort
        self.assertEqual(clamp_effort("high", None), "high")
        self.assertIsNone(clamp_effort("high", set()))

    def test_result_in_allowed(self):
        from auto_router_pool.tiers import clamp_effort
        allowed = {"low", "high", "max"}
        for eff in ("medium", "xhigh", "low"):
            r = clamp_effort(eff, allowed)
            self.assertIn(r, allowed)




class TemplateKeyIdentityTest(unittest.TestCase):
    def test_template_key_distinguishes_strix_advisor_and_partial_classify(self):
        four = {"SIMPLE": [], "MEDIUM": [], "COMPLEX": [], "REASONING": []}
        self.assertEqual(tiers._template_key("auto-classify", four), "auto-classify")
        self.assertEqual(tiers._template_key("auto-strix", four), "auto-strix")
        self.assertEqual(tiers._template_key("auto-advisor", four), "auto-advisor")
        # Withholding a tier still keeps auto-classify's identity.
        partial = {"SIMPLE": [], "MEDIUM": [], "COMPLEX": []}
        self.assertEqual(tiers._template_key("auto-classify", partial), "auto-classify")
        # Unknown operator router sharing the 4-tier vocabulary never gets classify order-pinning.
        self.assertNotEqual(tiers._template_key("custom-router", four), "auto-classify")




class UnlabelledSeverityTemplateKeyTest(unittest.TestCase):
    def test_unlabelled_severity_router_does_not_resolve_to_auto_strix(self):
        severity_map = {
            "SIMPLE": [], "MEDIUM": [], "COMPLEX": [], "REASONING": [],
        }
        self.assertEqual(tiers._template_key("custom-router", severity_map), "auto-advisor")
        self.assertEqual(tiers._template_key("auto-strix", severity_map), "auto-strix")
class ReplaceRetiredInTiersTest(unittest.TestCase):
    def test_retired_member_replaced_by_floor_clearing_successor(self):
        tier_map = {
            tiers.T_CHAT: [("retired-model", "medium"), ("other-model", "medium")],
        }
        replacements = {"retired-model": "replacement-model"}
        evidence = {"replacement-model": {"deployments": [{
            "deployment": "replacement-id", "blocked": False,
            "operations": {"/v1/chat/completions": {"output": "text", "conflict": False}},
            "tools": "supported", "reasoning": "supported", "vision": False,
        }]}}
        ladders = {
            "replacement-model": {
                "medium": {"index": 60.0, "in": 1, "out": 1,
                           "dims": {"broad": 60}},
            },
        }
        out, _ = tiers.replace_retired_in_tiers(
            tier_map, replacements, retired={"retired-model"},
            floors={"auto": {tiers.T_CHAT: {"broad": 50.0}}},
            ladders=ladders, evidence=evidence,
        )
        out = out.get("auto", out)
        self.assertEqual(out[tiers.T_CHAT], [("replacement-model", "medium"), ("other-model", "medium")])

    def test_retired_member_dropped_when_successor_below_floor(self):
        tier_map = {
            tiers.T_CHAT: [("retired-model", "medium")],
        }
        replacements = {"retired-model": "replacement-model"}
        ladders = {
            "replacement-model": {
                "medium": {"index": 40.0, "in": 1, "out": 1},
            },
        }
        out, _ = tiers.replace_retired_in_tiers(
            tier_map, replacements, retired={"retired-model"},
            floors={tiers.T_CHAT: 50.0}, ladders=ladders,
        )
        self.assertEqual(out, {tiers.T_CHAT: []})

    def test_retired_member_dropped_when_successor_retired(self):
        tier_map = {
            tiers.T_CHAT: [("retired-model", "medium")],
        }
        replacements = {"retired-model": "also-retired"}
        out, _ = tiers.replace_retired_in_tiers(
            tier_map, replacements, retired={"retired-model", "also-retired"},
        )
        self.assertEqual(out, {tiers.T_CHAT: []})

    def test_retired_member_dropped_when_no_floor_or_ladders(self):
        tier_map = {
            tiers.T_CHAT: [("retired-model", "medium")],
        }
        replacements = {"retired-model": "replacement-model"}
        out, receipts = tiers.replace_retired_in_tiers(
            tier_map, replacements, retired={"retired-model"},
        )
        out = out.get("auto", out)
        self.assertEqual(out, {tiers.T_CHAT: []})
        self.assertIn("no_measured_rungs", receipts[0]["reasons"])

    def test_floor_check_uses_the_exact_served_effort_rung(self):
        tier_map = {tiers.T_CHAT: [("retired-model", "medium")]}
        ladders = {
            "replacement-model": {
                "high": {"index": 60.0, "dims": {"broad": 60.0}, "in": 1.0, "out": 1.0},
                "medium": {"index": 40.0, "dims": {"broad": 40.0}, "in": 1.0, "out": 1.0},
            },
        }
        evidence = {"replacement-model": {"deployments": [{
            "deployment": "replacement-deployment", "blocked": False,
            "operations": {"/v1/chat/completions": {"output": "text", "conflict": False}},
            "tools": "supported", "reasoning": "supported", "vision": False,
        }]}}
        contract = {"version": 2, "operation": "/v1/chat/completions", "output": "text",
                    "forbidden": ("image", "video", "embedding"), "tools": "required",
                    "vision": False, "reasoning": False}
        dropped, _ = tiers.replace_retired_in_tiers(
            tier_map, {"retired-model": "replacement-model"},
            retired={"retired-model"}, floors={tiers.T_CHAT: {"broad": 50.0}}, ladders=ladders,
            evidence=evidence, contracts_by_tier={"auto": {tiers.T_CHAT: contract}},
        )
        self.assertEqual(dropped, {tiers.T_CHAT: []})
        ladders["replacement-model"]["high"]["index"] = 45.0
        ladders["replacement-model"]["high"]["dims"]["broad"] = 45.0
        ladders["replacement-model"]["medium"]["index"] = 55.0
        ladders["replacement-model"]["medium"]["dims"]["broad"] = 55.0
        replaced, _ = tiers.replace_retired_in_tiers(
            tier_map, {"retired-model": "replacement-model"},
            retired={"retired-model"}, floors={tiers.T_CHAT: {"broad": 50.0}}, ladders=ladders,
            evidence=evidence, contracts_by_tier={"auto": {tiers.T_CHAT: contract}},
        )
        self.assertEqual(replaced.get(tiers.T_CHAT, []), [("replacement-model", "medium")])

    def test_replacement_requires_an_exact_supported_effort(self):
        out, _ = tiers.replace_retired_in_tiers(
            {tiers.T_CHAT: [("retired-model", "medium")]},
            {"retired-model": "replacement-model"},
            retired={"retired-model"},
            ladders={"replacement-model": {"max": {"index": 60.0}}},
            effort_support={"replacement-model": {"max"}},
        )
        self.assertEqual(out, {tiers.T_CHAT: []})

    def test_replacement_program_uses_every_required_construct_and_cheapest_rung(self):
        plan, receipts = tiers.replace_retired_in_tiers(
            {tiers.T_CODE: [("retired", "medium")]},
            {"retired": "candidate"}, retired={"retired"},
            ladders={"candidate": {
                "medium": {"index": 60, "in": 2, "out": 2,
                            "dims": {"code": 90, "agentic": 70}},
                "high": {"index": 60, "in": 1, "out": 1,
                         "dims": {"code": 90, "agentic": 45}},
            }},
            evidence={"candidate": {"deployments": [{
                "deployment": "candidate-live", "blocked": False,
                "operations": {"/v1/chat/completions": {"output": "text", "conflict": False}},
                "tools": "supported", "reasoning": "supported", "vision": False,
            }]}},
            contracts_by_tier={tiers.T_CODE: {"version": 2,
                "operation": "/v1/chat/completions", "output": "text",
                "forbidden": ("image", "video", "embedding"),
                "tools": "required", "vision": False,
                "reasoning": False}},
            floors={tiers.T_CODE: {"code": 80, "agentic": 60}},
            effort_support={"candidate": {"medium", "high", "max"}},
        )
        self.assertEqual(plan.get(tiers.T_CODE, []), [("candidate", "medium")])
        self.assertEqual(receipts[0]["selected_effort"], "medium")
        self.assertAlmostEqual(receipts[0]["price_usd"], 0.06)

    def test_replacement_program_reports_each_inadmissible_reason(self):
        plan, receipts = tiers.replace_retired_in_tiers(
            {tiers.T_CODE: [("retired", "medium")]},
            {"retired": "candidate"}, retired={"retired"},
            ladders={"candidate": {"medium": {
                "index": 60, "in": 1, "out": 1,
                "dims": {"code": 90, "agentic": 40},
            }}},
            evidence={"candidate": {"deployments": [{
                "deployment": "candidate-live", "blocked": False,
                "operations": {"/v1/chat/completions": {"output": "text", "conflict": False}},
                "tools": "unknown", "reasoning": "supported", "vision": False,
            }]}},
            contracts_by_tier={tiers.T_CODE: {"version": 2,
                "operation": "/v1/chat/completions", "output": "text",
                "forbidden": ("image", "video", "embedding"),
                "tools": "required", "vision": False,
                "reasoning": False}},
            floors={tiers.T_CODE: {"code": 80, "agentic": 60}},
            effort_support={"candidate": {"medium"}},
        )
        self.assertEqual(plan.get(tiers.T_CODE, []), [])
        reasons = set(receipts[0]["reasons"])
        self.assertIn("below_floor:agentic", reasons)
        self.assertTrue(any(reason.startswith("tools_unknown:") for reason in reasons))

    def test_duplicate_successor_deduplicated(self):
        tier_map = {
            tiers.T_CHAT: [("retired-model", "medium"), ("replacement-model", "medium")],
        }
        replacements = {"retired-model": "replacement-model"}
        out, _ = tiers.replace_retired_in_tiers(
            tier_map, replacements, retired={"retired-model"},
        )
        self.assertEqual(out.get("auto", out)[tiers.T_CHAT], [("replacement-model", "medium")])

    def test_preserves_empty_tier_keys_for_downstream_derivation(self):
        out, receipts = tiers.replace_retired_in_tiers(
            {tiers.T_CHAT: []}, {"old": "new"}, retired={"old"}, mix={"in": 1, "out": 1})
        self.assertEqual(out, {tiers.T_CHAT: []})
        self.assertEqual(receipts, [])

    def test_retired_media_is_not_copied_to_published_tier(self):
        out, receipts = tiers.replace_retired_in_tiers(
            {tiers.T_IMAGE: [("old-image", None), ("healthy-image", None)]},
            {"old-image": "new-image"}, retired={"old-image"},
            specialized={"image": ["new-image", "healthy-image"]},
            mix={"in": 1, "out": 1},
        )
        self.assertEqual(out[tiers.T_IMAGE], [("healthy-image", None)])
        self.assertEqual(receipts[0]["action"], "dropped")
        self.assertIn("no_measured_rungs", receipts[0]["reasons"])

    def test_gateway_price_per_token_is_converted_using_thousands_of_tokens(self):
        evidence = {"candidate": {"deployments": [{
            "deployment": "live", "blocked": False,
            "operations": {"/v1/chat/completions": {"output": "text", "conflict": False}},
            "tools": "supported", "reasoning": "supported", "vision": False,
        }]}}
        kwargs = {
            "tier_map": {tiers.T_CHAT: [("old", "medium")]},
            "replacements": {"old": "candidate"}, "retired": {"old"},
            "ladders": {"candidate": {"medium": {"index": 60, "in": 2, "out": 4}}},
            "floors": {tiers.T_CHAT: 50}, "evidence": evidence, "mix": {"in": 2, "out": 3},
        }
        _, priced = tiers.replace_retired_in_tiers(**kwargs, prices={"candidate": (2e-6, 4e-6)})
        self.assertAlmostEqual(priced[0]["price_usd"], 0.016)
        _, billed = tiers.replace_retired_in_tiers(**kwargs, measured={"candidate": 2e-6})
        self.assertAlmostEqual(billed[0]["price_usd"], 0.010)

    def test_successor_requires_every_independent_gate(self):
        from itertools import product

        for registered, available, supported, above, priced in product((False, True), repeat=5):
            with self.subTest(gates=(registered, available, supported, above, priced)):
                plan, receipts = tiers.replace_retired_in_tiers(
                    {tiers.T_CODE: [("old", "medium")]}, {"old": "new"},
                    floors={tiers.T_CODE: {"code": 50, "agentic": 50}},
                    ladders={"new": {"medium": {"dims": {"code": 60, "agentic": 60 if above else 40},
                                                "in": 1 if priced else None, "out": 1}}},
                    evidence={"new": {"deployments": [{"deployment": "d", "blocked": False,
                        "operations": {"/v1/chat/completions": {"output": "text", "conflict": False}},
                        "tools": "supported", "reasoning": "supported", "vision": False,
                    }] if registered else []}},
                    unavailable=() if available else ("new",),
                    effort_support={"new": {"medium"} if supported else {"high"}},
                    mix={"in": 1, "out": 1},
                )
                allowed = all((registered, available, supported, above, priced))
                self.assertEqual(plan[tiers.T_CODE], [("new", "medium")] if allowed else [])
                self.assertEqual(receipts[0]["action"], "replaced" if allowed else "dropped")

    def test_replacement_key_alone_restores_previous_entry_for_replacement(self):
        # The expired report (replacements) and the retired-now set are
        # read separately, so a replacement key need not appear in
        # retired_models. Its previous tier entry must still be restored
        # into the current map, or the successor is never attempted and
        # no gap names the loss.
        gaps = []
        plan = tiers.routers(
            "p", "m", "b", "r", replacements={"old": "new"},
            previous_tiers={"auto": {tiers.T_CHAT: [("old", "medium")]}},
            mix={"in": 1, "out": 1}, gaps=gaps,
        )
        self.assertNotIn(
            "old", [name for name, _ in plan["auto"].get(tiers.T_CHAT, [])])
        self.assertTrue(any(
            gap.get("reason") == "retirement_replacement"
            and gap.get("retired") == "old"
            for gap in gaps
        ), gaps)

    def test_previous_unreachable_media_tier_stays_withheld(self):
        plan = tiers.routers(
            "p", "m", "b", "r", retired_models={"old"},
            previous_tiers={"auto": {tiers.T_IMAGE: [("old", None)]}},
            mix={"in": 1, "out": 1},
        )
        self.assertNotIn(tiers.T_IMAGE, plan["auto"])

    def test_empty_tier_map(self):
        self.assertEqual(tiers.replace_retired_in_tiers({}, {})[0], {})

    def test_no_replacements_returns_tier_map(self):
        tier_map = {tiers.T_CHAT: [("model-a", "medium")]}
        out, _ = tiers.replace_retired_in_tiers(tier_map, {}, retired=set())
        self.assertEqual(out.get("auto", out).get(tiers.T_CHAT), tier_map[tiers.T_CHAT])
class FrontierRelaxationTest(unittest.TestCase):
    def setUp(self):
        from auto_router_pool import assign

        previous = assign.TOKEN_MIX
        assign.set_token_mix({"in": 1.0, "out": 1.0})
        self.addCleanup(assign.set_token_mix, previous)

    def test_frontier_never_relaxes_below_the_premium_anchor(self):
        # Premium and primary share the frontier's own level, so the tier
        # beneath the frontier sits at its floor: the budget model may not be
        # pulled up into the frontier even though a weaker anchor exists.
        ladders = {"top": ladder(max=60.0), "low": ladder(max=30.0)}
        relaxations = []
        routers = tiers.routers(
            "top", "top", "low", "top", (), ladders=ladders,
            floors={"budget": 30.0, "primary": 60.0, "premium": 60.0},
            relaxations=relaxations,
        )
        self.assertEqual(routers["auto"][tiers.FRONTIER], [("top", "max")])
        # The shortfall is still reported, with the rule that stopped it.
        receipt = next(item for item in relaxations if item["tier"] == tiers.FRONTIER)
        self.assertEqual(receipt["status"], "unrelaxable")
        self.assertEqual(receipt["members"], ["top"])
        self.assertEqual(receipt["relaxed"], [])
        self.assertEqual(receipt["unrelaxable"][0]["short_by"], 1)
        self.assertIn("floor_limit:intel", receipt["unrelaxable"][0]["reasons"])

    def test_frontier_widens_down_to_the_premium_anchor(self):
        ladders = {
            "top": ladder(max=60.0), "next": ladder(max=55.0),
            "low": ladder(max=30.0),
        }
        relaxations = []
        routers = tiers.routers(
            "top", "next", "low", "next", (), ladders=ladders,
            floors={"budget": 30.0, "primary": 50.0, "premium": 52.0},
            relaxations=relaxations,
        )
        frontier = [model for model, _ in routers["auto"][tiers.FRONTIER]]
        self.assertEqual(sorted(frontier), ["next", "top"])
        receipt = next(item for item in relaxations if item["tier"] == tiers.FRONTIER)
        self.assertEqual(receipt["role"], "frontier")
        self.assertEqual(receipt["relaxed"][0]["constraint"], "floor:intel")
        self.assertAlmostEqual(receipt["relaxed"][0]["amount"], 5.0)

    def test_frontier_widening_respects_operator_quality_floors(self):
        ladders = {
            "top": {"max": {"index": 60.0, "in": 1.0, "out": 1.0,
                            "dims": {"intel": 60.0, "safety": 9.0}}},
            "next": {"max": {"index": 55.0, "in": 1.0, "out": 1.0,
                             "dims": {"intel": 55.0, "safety": 1.0}}},
            "low": ladder(max=30.0),
        }
        relaxations = []
        kept = tiers._relax_top(
            ["top"], ladders, None, None, (), None, "auto", tiers.FRONTIER,
            None, (), None, None, relaxations, [("top", "max")],
            floors={"premium": 52.0, "budget": 30.0},
            quality_floors={"safety": 5.0},
        )
        self.assertEqual(kept, [("top", "max")])
        self.assertIn("quality_floor:safety", relaxations[0]["unrelaxable"][0]["reasons"])

    def test_frontier_floor_ignores_a_contract_rejected_role_model(self):
        # The rejected premium (90) must not set the frontier floor: the floor
        # comes from the admitted primary (80), so a 65 model can join down to
        # the 60 budget anchor.
        ladders = {
            "rejected": ladder(max=90.0), "primary": ladder(max=80.0),
            "mid": ladder(max=65.0),
        }
        evidence = tiers.contracts.inventory([
            {"model_name": name, "model_info": {
                "id": name, "mode": "chat", "supports_reasoning": True,
                "tool_calling": {"status": "supported", "verified": True,
                                 "method": "tool_roundtrip"},
            }} for name in ("primary", "mid")
        ])
        relaxations, excluded = [], []
        kept = tiers._frontier(
            "rejected", "primary", "primary", ladders, None, evidence=evidence,
            excluded=excluded, relaxations=relaxations, floors={"budget": 60.0},
        )
        self.assertEqual([entry["model"] for entry in excluded], ["rejected"])
        self.assertEqual(sorted(model for model, _ in kept), ["mid", "primary"])
        self.assertAlmostEqual(relaxations[0]["relaxed"][0]["amount"], 15.0)

    def test_derived_relaxation_does_not_stack_slack_past_the_anchor(self):
        # floor 90, measured slack 5, anchor below 80: the strict program
        # already reaches 85, so the relaxation may add only 5 more -- a 77
        # model stays out even though 90 - 5 - 77 = 8 < 10.
        self.assertEqual(tiers._relaxable({"intel": 10.0}, 5.0), {"intel": 5.0})
        self.assertEqual(tiers._relaxable({"code": 3.0}, {"code": 5.0}), {"code": 0.0})
        self.assertEqual(tiers._relaxable({"code": 3.0}, {}), {"code": 3.0})
        # The capped limit is what the widened membership program receives, so
        # the 77-point model is excluded from the relaxed tier, not merely
        # counted in the arithmetic: 85 - 77 = 8 exceeds the 5 left.
        ladders = {
            "anchor": ladder(max=80.0),
            "weak": ladder(max=77.0),
        }
        report = assign.relax_members(
            ladders, 90.0, {"in": 24.0, "out": 6.0},
            slack=5.0, scale={"intel": 10.0},
            limit=tiers._relaxable({"intel": 10.0}, 5.0), want=2,
        )
        self.assertNotIn("weak", [model for model, _ in report["members"]])
        self.assertIn("floor_limit:intel", report["unrelaxable"][0]["reasons"])

    @staticmethod
    def _frontier_rung(code, reasoning=60.0, price=1.0):
        """One rung measured on the frontier's constructs plus ``code``."""
        return {"max": {"index": reasoning, "in": price, "out": price, "dims": {
            "reasoning": reasoning, "science": reasoning, "agentic": reasoning,
            "code": code,
        }}}

    def test_strict_frontier_drops_a_member_below_an_operator_floor(self):
        # All three sit in the frontier band, so the strict placement is long
        # enough and the relaxation never runs: the operator floor has to be a
        # row of the strict program itself, not only of the widening.
        ladders = {
            "top": self._frontier_rung(code=9.0, price=1.0),
            "mid": self._frontier_rung(code=9.0, price=2.0),
            "bad": self._frontier_rung(code=1.0, price=3.0),
        }
        kept = tiers._frontier(
            "top", "mid", "bad", ladders, None, quality_floors={"code": 5.0},
        )
        self.assertEqual(sorted(model for model, _ in kept), ["mid", "top"])

    def test_a_model_below_an_operator_floor_does_not_set_the_frontier_target(self):
        # "bad" is the strongest on the frontier's constructs but fails the
        # operator floor. It must not set the band the others are measured
        # against: with it out, the two compliant models are the frontier.
        ladders = {
            "bad": self._frontier_rung(code=1.0, reasoning=70.0),
            "good1": self._frontier_rung(code=9.0, price=1.0),
            "good2": self._frontier_rung(code=9.0, price=2.0),
            "near": self._frontier_rung(code=9.0, reasoning=69.0),
        }
        kept = tiers._frontier(
            "bad", "good1", "good2", ladders, None, quality_floors={"code": 5.0},
        )
        self.assertEqual(sorted(model for model, _ in kept), ["good1", "good2"])

    def test_relaxed_order_prices_an_indexless_member_by_its_measured_cost(self):
        # A task-vector tier admits a rung with no aggregate index. The relaxed
        # order must use that rung's own measured price like the strict order
        # does, not read it as infinitely expensive and push it behind a dearer
        # indexed member.
        ladders = {
            "cheap": {"max": {"index": None, "in": 1.0, "out": 1.0,
                              "dims": {"code": 70.0}}},
            "dear": {"max": {"index": 90.0, "in": 20.0, "out": 20.0,
                             "dims": {"code": 80.0}}},
        }
        ordered = tiers._order_like_members(
            [("dear", "max"), ("cheap", "max")], ladders, {"in": 1.0, "out": 1.0},
        )
        self.assertEqual(ordered, [("cheap", "max"), ("dear", "max")])

    def test_frontier_without_a_rated_role_model_is_left_alone(self):
        ladders = {"top": ladder(max=60.0), "other": ladder(max=59.0)}
        kept = tiers._relax_top(
            ["missing"], ladders, None, None, (), None, "auto", tiers.FRONTIER,
            None, (), None, None, [], [],
        )
        self.assertEqual(kept, [])

    def test_relax_top_quality_floors_block_a_member_below_floor_setting_the_floor(self):
        # bad carries the highest code score but fails quality_floors code=5,
        # so it must neither set the frontier floor nor join the widened tier;
        # the floor comes from good alone, mirroring place's candidate set.
        ladders = {
            "bad": {"max": {"index": 70.0, "dims": {"code": 1.0}, "in": 1, "out": 1}},
            "good": {"max": {"index": 55.0, "dims": {"code": 9.0}, "in": 1, "out": 1}},
        }
        relaxations = []
        kept = tiers._relax_top(
            ["bad", "good"], ladders, None, None, (), ("code",), "auto",
            tiers.FRONTIER, None, (), None, None, relaxations, [],
            quality_floors={"code": 5.0},
        )
        self.assertEqual(kept, [("good", "max")])
        self.assertNotIn("bad", [model for model, _ in kept])
        self.assertEqual(len(relaxations), 1)
        self.assertEqual(relaxations[0]["members"], ["good"])
        self.assertEqual(relaxations[0]["status"], "unrelaxable")
        self.assertEqual(relaxations[0]["unrelaxable"][0]["short_by"], 1)

    def test_frontier_receipt_retains_attempted_relaxation_when_size_is_unchanged(self):
        relaxed = [{"constraint": "floor:intel", "amount": 5.0}]
        receipts = []
        with mock.patch.object(tiers, "relax_members", return_value={
            "status": "relaxed_short", "want": 2, "members": [("other", "max")],
            "relaxations": relaxed, "unrelaxable": [{"short_by": 1}],
        }):
            kept = tiers._relax_top(
                ["top"], {"top": ladder(max=60.0)}, None, None, (), None, "auto",
                tiers.FRONTIER, None, (), None, None, receipts, [("top", "max")],
            )
        self.assertEqual(kept, [("top", "max")])
        self.assertEqual(receipts[0]["relaxed"], relaxed)
        self.assertFalse(receipts[0]["adopted"])

    def test_frontier_names_contract_and_availability_blocks_on_measured_models(self):
        receipts = []
        kept = tiers._frontier(
            "offline", "no-tools", "no-tools",
            {"offline": ladder(max=60.0), "no-tools": ladder(max=61.0)}, None,
            evidence={}, unavailable={"offline"}, relaxations=receipts,
        )
        self.assertEqual(kept, [])
        gap = receipts[0]["unrelaxable"][0]
        self.assertEqual(gap["constraint"], "min_members")
        self.assertIn("availability_zero", gap["reasons"])
        self.assertIn("contract", gap["reasons"])
        self.assertNotIn("no_measurable_rung", gap["reasons"])

    def test_relax_top_no_measurable_rung_records_unrelaxable_receipt(self):
        # ghost carries no measurable rung on the tier's construct, so rungs is
        # empty and the early return still reports why the tier stayed short.
        ladders = {"ghost": {"max": {"index": 40.0, "in": 1, "out": 1}}}
        relaxations = []
        kept = tiers._relax_top(
            ["ghost"], ladders, None, None, (), ("code",), "auto", tiers.FRONTIER,
            None, (), None, None, relaxations, [],
            quality_floors={"code": 5.0},
        )
        self.assertEqual(kept, [])
        self.assertEqual(len(relaxations), 1)
        receipt = relaxations[0]
        self.assertEqual(receipt["status"], "unrelaxable")
        self.assertEqual(receipt["members"], [])
        self.assertEqual(receipt["unrelaxable"][0]["constraint"], "no_measurable_rung")
        self.assertEqual(receipt["unrelaxable"][0]["reasons"], ["no_measurable_rung"])
        self.assertEqual(receipt["unrelaxable"][0]["short_by"], 2)

    def test_relax_top_names_quality_floors_when_they_block_every_rung(self):
        # Both candidates measure the frontier dimension but fail the operator
        # floor, so the receipt names quality_floor:code, not a missing
        # measurement.
        ladders = {
            "low1": {"max": {"index": 60.0, "in": 1, "out": 1,
                             "dims": {"code": 1.0}}},
            "low2": {"max": {"index": 55.0, "in": 1, "out": 1,
                             "dims": {"code": 2.0}}},
        }
        relaxations = []
        kept = tiers._relax_top(
            ["low1", "low2"], ladders, None, None, (), ("code",), "auto",
            tiers.FRONTIER, None, (), None, None, relaxations, [],
            quality_floors={"code": 5.0},
        )
        self.assertEqual(kept, [])
        self.assertEqual(len(relaxations), 1)
        receipt = relaxations[0]
        self.assertEqual(receipt["status"], "unrelaxable")
        self.assertEqual(
            receipt["unrelaxable"][0]["reasons"], ["quality_floor:code"],
        )
        self.assertEqual(receipt["unrelaxable"][0]["short_by"], 2)

    def test_relax_top_applies_quality_floors_per_rung_not_per_model(self):
        # A model with one passing effort and one failing effort still
        # contributes the clearing effort to the widening floor; a failing rung
        # must not remove its sibling rung.
        ladders = {
            "mixed": {
                "max": {"index": 70.0, "dims": {"code": 1.0}, "in": 1, "out": 1},
                "high": {"index": 55.0, "dims": {"code": 9.0}, "in": 1, "out": 1},
            },
            "good": {"max": {"index": 55.0, "dims": {"code": 9.0}, "in": 1, "out": 1}},
        }
        relaxations = []
        kept = tiers._relax_top(
            ["mixed"], ladders, None, None, (), ("code",), "auto",
            tiers.FRONTIER, None, (), None, None, relaxations, [],
            quality_floors={"code": 5.0},
        )
        # Only mixed can set the floor; good is a non-role widening candidate.
        by_model = dict(kept)
        self.assertEqual(by_model, {"mixed": "high", "good": "max"})

    def test_relax_top_milp_failure_still_reports_unresolved_receipt(self):
        # When the MILP cannot run, the relaxed tier still surfaces an
        # unresolved receipt instead of disappearing from the report.
        ladders = {
            "a": {"max": {"index": 60.0, "dims": {"intel": 60.0}, "in": 1, "out": 1}},
            "b": {"max": {"index": 58.0, "dims": {"intel": 58.0}, "in": 1, "out": 1}},
        }
        relaxations = []
        with mock.patch("auto_router_pool.optimize._solver", return_value=None):
            kept = tiers._relax_top(
                ["a", "b"], ladders, None, None, (), ("intel",), "auto",
                tiers.FRONTIER, None, (), None, None, relaxations, [("a", "max")],
            )
        self.assertEqual(kept, [("a", "max")])
        self.assertEqual(len(relaxations), 1)
        self.assertEqual(relaxations[0]["status"], "unresolved")
        self.assertEqual(relaxations[0]["members"], ["a"])


class TemperatureContractTest(unittest.TestCase):
    def test_tier_model_configs_never_carry_sampling_parameters(self):
        """Temperature is a deployment's own parameter, never a tier setting.

        A deployment inherits ``temperature`` only from a sibling deployment
        (``extra_catalogs.INHERIT_PARAM_FIELDS``) and declares support through
        ``supported_openai_params``; the tier config carries the solved effort
        and nothing else, so a router never forces a sampling value.
        """
        from auto_router_pool import extra_catalogs

        self.assertIn("temperature", extra_catalogs.INHERIT_PARAM_FIELDS)
        _, configs = tiers.build(
            {"t": [("a", "high"), ("b", None), ("c", "low")]},
            {"a": {"high"}, "c": {"low"}},
            native_reasoning_models={"c"},
        )
        keys = {
            key for entries in configs.values() for entry in entries
            for key in entry["litellm_params"]
        }
        self.assertLessEqual(keys, {"reasoning_effort", "allowed_openai_params"})




class CheapFirstTest(unittest.TestCase):
    LADDERS: ClassVar[dict] = {
        "pricey": {"max": {"index": 60, "in": 10.0, "out": 30.0}},
        "cheap": {"max": {"index": 59, "in": 0.1, "out": 0.2}},
        "free": {"max": {"index": 58, "in": 0.0, "out": 0.0}},
    }

    def test_fallbacks_are_ordered_free_then_cheapest(self):
        tier_map = {"SIMPLE": [("pricey", "max"), ("cheap", "max"), ("free", "max")]}
        ordered = tiers._cheap_first(
            tier_map, None, self.LADDERS, {"free"}
        )
        self.assertEqual(
            [name for name, _ in ordered["SIMPLE"]], ["free", "cheap", "pricey"]
        )

    def test_membership_and_effort_are_unchanged(self):
        tier_map = {"SIMPLE": [("pricey", "max"), ("cheap", "max")]}
        ordered = tiers._cheap_first(tier_map, None, self.LADDERS)
        self.assertEqual(set(ordered["SIMPLE"]), set(tier_map["SIMPLE"]))

    def test_frontier_keeps_the_lp_placement_order(self):
        # The hardest tier must keep at least one top model first: cost ordering
        # there would send deep work to whichever model measured a high rung.
        tier_map = {tiers.FRONTIER: [("pricey", "xhigh"), ("cheap", "max")]}
        ordered = tiers._cheap_first(tier_map, None, self.LADDERS)
        self.assertEqual(ordered[tiers.FRONTIER], tier_map[tiers.FRONTIER])

    def test_media_tiers_keep_their_generator_order(self):
        tier_map = {tiers.T_IMAGE: [("pricey", None), ("cheap", None)]}
        ordered = tiers._cheap_first(tier_map, None, self.LADDERS)
        self.assertEqual(ordered[tiers.T_IMAGE], tier_map[tiers.T_IMAGE])

    def test_an_unrated_model_goes_last(self):
        tier_map = {"SIMPLE": [("unrated", "low"), ("cheap", "max")]}
        ordered = tiers._cheap_first(tier_map, None, self.LADDERS)
        self.assertEqual([name for name, _ in ordered["SIMPLE"]], ["cheap", "unrated"])


class PinnedPriceOrderTest(unittest.TestCase):
    def test_an_unrated_model_is_ordered_by_its_pinned_token_price(self):
        tier_map = {"SIMPLE": [("pricey", "low"), ("cheap-unrated", "low")]}
        ordered = tiers._cheap_first(
            tier_map, None, {},
            prices={"pricey": (1e-5, 1e-5), "cheap-unrated": (1e-8, 1e-8)},
        )
        self.assertEqual(
            [name for name, _ in ordered["SIMPLE"]], ["cheap-unrated", "pricey"]
        )

    def test_unknown_price_keeps_the_measured_order_after_known_ones(self):
        tier_map = {"SIMPLE": [("unknown", "low"), ("rated", "max")]}
        ladders = {"rated": {"max": {"index": 50, "in": 0.1, "out": 0.2}}}
        ordered = tiers._cheap_first(tier_map, None, ladders)
        self.assertEqual([name for name, _ in ordered["SIMPLE"]], ["rated", "unknown"])


class MeasuredPriceOrderTest(unittest.TestCase):
    LADDERS: ClassVar[dict] = {
        "rated": {"max": {"index": 50, "in": 1e-5, "out": 2e-5}},
    }

    def test_the_price_the_gateway_billed_beats_the_benchmark_table(self):
        # The benchmark says "rated" is dear; the probe was billed almost
        # nothing for it. The measurement wins.
        tier_map = {"SIMPLE": [("rated", "max"), ("pinned", "max")]}
        ordered = tiers._cheap_first(
            tier_map, None, self.LADDERS,
            prices={"pinned": (8e-6, 8e-6)},
            measured={"rated": 1e-9},
        )
        self.assertEqual([name for name, _ in ordered["SIMPLE"]], ["rated", "pinned"])

    def test_equal_measured_prices_keep_the_lp_order(self):
        tier_map = {"SIMPLE": [("second", "max"), ("first", "max")]}
        ordered = tiers._cheap_first(
            tier_map, None, {},
            measured={"second": 1e-9, "first": 1e-9},
        )
        self.assertEqual([name for name, _ in ordered["SIMPLE"]], ["second", "first"])

    def test_a_group_scored_through_another_model_is_not_priced_from_its_ladder(self):
        # The ladder belongs to the base model, so its price describes a
        # different deployment; the group keeps its LP position instead of
        # borrowing a position from a benchmark page.
        tier_map = {"SIMPLE": [("alias", "max"), ("own", "max")]}
        ladders = {
            "alias": {"max": {"index": 50, "in": 1e-5, "out": 2e-5}},
            "own": {"max": {"index": 50, "in": 1e-6, "out": 2e-6}},
        }
        ordered = tiers._cheap_first(
            tier_map, None, ladders, scored_via={"alias"}
        )
        self.assertEqual([name for name, _ in ordered["SIMPLE"]], ["own", "alias"])


class ZeroUnitTextTierTest(unittest.TestCase):
    def test_a_known_empty_text_tier_is_never_published(self):
        plan = {
            "대화·요약·번역·창작 텍스트": [("gpt-6-luna", "low")],
            "복잡한 코딩·시스템 설계·기업 지식 업무": [("a", "low"), ("b", "low")],
            "이미지 생성·편집": [("image", None)],
        }
        kept = tiers.redundant(plan, {"gpt-6-luna": 0, "a": 1, "b": 1})
        self.assertNotIn("대화·요약·번역·창작 텍스트", kept)
        self.assertIn("복잡한 코딩·시스템 설계·기업 지식 업무", kept)
        self.assertIn("이미지 생성·편집", kept)

    def test_zero_live_text_tiers_leave_only_media(self):
        plan = {
            "대화·요약·번역·창작 텍스트": [("gpt-6-luna", "low")],
            "이미지 생성·편집": [("image", None)],
        }
        kept = tiers.redundant(plan, {"gpt-6-luna": 0, "image": 2})
        self.assertNotIn("대화·요약·번역·창작 텍스트", kept)
        self.assertIn("이미지 생성·편집", kept)
        self.assertFalse(tiers.publishable("auto", kept))


def chat_row(name, tools=True):
    return {
        "model_name": name,
        "model_info": {
            "id": name,
            "mode": "chat",
            "supports_function_calling": tools,
        },
    }


class ExplorationSlotTest(unittest.TestCase):
    """Unmeasured candidates are reported, never random production peers."""

    def test_unmeasured_models_are_reported_but_never_join_production_tiers(self):
        tier_map = {
            tiers.T_SIMPLE: [("measured", "high")],
            tiers.T_CODE: [("measured", "high")],
            tiers.T_IMAGE: [("image", "high")],
        }
        receipts = []
        result = tiers.add_exploration(
            "auto", tier_map, ["stealth-a", "stealth-b", "stealth-c"],
            constraints=receipts,
        )
        self.assertIs(result, tier_map)
        self.assertEqual(tier_map[tiers.T_SIMPLE], [("measured", "high")])
        self.assertEqual(tier_map[tiers.T_CODE], [("measured", "high")])
        self.assertEqual(tier_map[tiers.T_IMAGE], [("image", "high")])
        self.assertEqual(
            receipts[0]["exploration_candidates"], ["stealth-a", "stealth-b"]
        )
        self.assertEqual(receipts[0]["candidate_count"], 3)
        self.assertTrue(receipts[0]["truncated"])
        self.assertFalse(receipts[0]["feasible"])

    def test_empty_tier_is_not_populated_by_exploration_report(self):
        tier_map = {tiers.T_CODE: []}
        receipts = []
        tiers.add_exploration(
            "auto", tier_map, ["stealth-a"], constraints=receipts,
        )
        self.assertEqual(tier_map, {tiers.T_CODE: []})
        self.assertEqual(receipts[0]["exploration_candidates"], ["stealth-a"])

    def test_report_only_candidates_do_not_need_or_bypass_a_contract(self):
        tier_map = {tiers.T_CODE: [("measured", "high")]}
        receipts = []
        tiers.add_exploration(
            "auto", tier_map, ["no-tools"], receipts,
        )
        self.assertEqual(tier_map[tiers.T_CODE], [("measured", "high")])
        self.assertEqual(receipts[0]["exploration_candidates"], ["no-tools"])

    def test_custom_operator_label_uses_taxonomy_not_name(self):
        # ``redundant`` and ``derived_tiers`` must follow the tier taxonomy even
        # when the operator labels the router something other than ``auto``.
        plan = {
            tiers.T_IMAGE: [("img", "high")],
            tiers.T_SIMPLE: [("a", "low"), ("b", "low")],
        }
        kept = tiers.redundant(plan, {"img": 1, "a": 1, "b": 1}, router="custom-router")
        self.assertIn(tiers.T_IMAGE, kept)
        self.assertIn(tiers.T_SIMPLE, kept)

        ladders = {
            "a": {"low": {"index": 10.0, "in": 0.1, "out": 0.2}},
        }
        with mock.patch.dict(tiers.TIER_FLOORS, {"custom-router": {tiers.T_SIMPLE: "budget"}}):
            out = tiers.derived_tiers(
                "custom-router",
                {tiers.T_SIMPLE: [("a", "low")]},
                ladders,
                {"budget": 10.0},
                {"in": 1.0, "out": 1.0},
                lambda _tier, _model: True,
                micro=("tiny",),
            )
        self.assertEqual(out[tiers.T_SIMPLE][0], ("tiny", "low"))


class CatchAllSentenceTest(unittest.TestCase):
    def test_a_latin_fallback_identifier_keeps_the_word_tier(self):
        prompt = tiers.classifier_prompt({"chat": [], "code": []}, "chat")
        self.assertIn("어느 tier에도 확신이 없으면 chat tier로 분류합니다", prompt)
        self.assertNotIn("chat로 분류합니다", prompt)


class EscalationPathTest(unittest.TestCase):
    """A failed request promotes one published band up, never sideways or down."""

    def test_the_path_names_only_published_tiers_above_the_failure(self):
        path = tiers.escalation_path(
            {tiers.T_SIMPLE, tiers.T_CHAT, tiers.T_CODE, tiers.T_OPS},
            tiers.T_CHAT,
        )
        self.assertEqual(path, [tiers.T_CODE, tiers.T_OPS])

    def test_a_withheld_tier_is_not_a_promotable_band(self):
        # T_OPS withheld this tick: the escalation skips it instead of
        # publishing a route nothing serves.
        path = tiers.escalation_path(
            {tiers.T_CODE, tiers.FRONTIER}, tiers.T_CODE
        )
        self.assertEqual(path, [tiers.FRONTIER])

    def test_the_top_band_is_the_retry_cap(self):
        self.assertEqual(tiers.escalation_path({tiers.FRONTIER}, tiers.FRONTIER), [])

    def test_media_tiers_never_appear_in_an_escalation_path(self):
        path = tiers.escalation_path(
            {tiers.T_SIMPLE, tiers.T_IMAGE, tiers.T_VIDEO, tiers.FRONTIER},
            tiers.T_SIMPLE,
        )
        self.assertEqual(path, [tiers.FRONTIER])

    def test_a_media_failure_does_not_escalate_into_text_tiers(self):
        # Media kinds have no strength order: an image that failed is not
        # "harder text", so its path is empty and the request is retried
        # inside its own kind (or nowhere).
        self.assertEqual(
            tiers.escalation_path(
                {tiers.T_SIMPLE, tiers.T_CHAT, tiers.FRONTIER, tiers.T_IMAGE},
                tiers.T_IMAGE,
            ),
            [],
        )

    def test_an_unknown_failed_tier_escalates_nowhere(self):
        # A tier name the order does not know (typo, retired label) must fail
        # closed: no path, never "every text tier".
        self.assertEqual(
            tiers.escalation_path(
                {tiers.T_SIMPLE, tiers.T_CHAT, tiers.FRONTIER}, "없는 tier"
            ),
            [],
        )


class EscalationPromptTest(unittest.TestCase):
    """The decision layer's instructions carry the hit, failure and promotion rules."""

    PROMPT = tiers.classifier_prompt({tiers.T_SIMPLE, tiers.T_CHAT, tiers.T_CODE}, tiers.T_CHAT)

    def test_the_prompt_states_the_hit_criterion(self):
        self.assertIn("hit", self.PROMPT)

    def test_the_prompt_states_the_failure_criterion_and_the_promotion_rule(self):
        self.assertIn("실패로 판정", self.PROMPT)
        self.assertIn("실패한 모델·노력 조합을 다시 고르지", self.PROMPT)
        self.assertIn("한 단계 위 tier", self.PROMPT)

    def test_the_prompt_states_the_retry_cap(self):
        self.assertIn("최상위 tier가 재시도 상한입니다", self.PROMPT)

    def test_hold_instruction_when_failed_is_frontier(self):
        # When failed tier is FRONTIER (top text tier), the prompt should
        # include a "hold at top tier" instruction instead of promotion.
        prompt = tiers.classifier_prompt(
            {tiers.T_SIMPLE, tiers.T_CHAT, tiers.T_CODE, tiers.FRONTIER},
            tiers.T_CHAT,
            failed=tiers.FRONTIER
        )
        # Should contain the hold instruction naming the top published tier
        self.assertIn(tiers.FRONTIER, prompt)
        self.assertIn("는 최상위 tier이므로 거기서 실패하면", prompt)
        self.assertIn("더 이상 승급하지 않고 그 tier를 유지합니다", prompt)
        # Should NOT contain the promotion clause
        self.assertNotIn("한 단계 위 tier", prompt)

    def test_hold_instruction_when_failed_is_not_frontier_and_no_path(self):
        # When failed tier is not FRONTIER and no escalation path exists,
        # the prompt should include a "hold current tier" instruction.
        # This tests the fix for issue where failed != FRONTIER got no
        # retry-cap instruction at all.
        prompt = tiers.classifier_prompt(
            {tiers.T_SIMPLE, tiers.T_CHAT},  # No tiers above T_CHAT
            tiers.T_CHAT,
            failed=tiers.T_CHAT
        )
        # Should contain the hold instruction for current tier
        self.assertIn("현재 tier를 유지합니다", prompt)
        self.assertIn("재시도 상한입니다", prompt)
        # Should NOT contain the promotion clause
        self.assertNotIn("한 단계 위 tier", prompt)

    def test_no_hold_at_unpublished_tier(self):
        # When failed tier is FRONTIER but FRONTIER is not published,
        # the prompt should NOT tell the classifier to hold at FRONTIER.
        # This tests the fix for issue where prompt told classifier to
        # hold an unpublished tier.
        prompt = tiers.classifier_prompt(
            {tiers.T_SIMPLE, tiers.T_CHAT, tiers.T_CODE},  # FRONTIER not published
            tiers.T_CHAT,
            failed=tiers.FRONTIER  # But failed tier is FRONTIER
        )
        # Should contain the generic hold instruction, not FRONTIER-specific
        self.assertIn("현재 tier를 유지합니다", prompt)
        # Should NOT contain the FRONTIER-specific instruction
        self.assertNotIn("최상위 tier인 " + tiers.FRONTIER, prompt)

    def test_static_contract_holds_when_no_upper_tier_is_published(self):
        # The static contract (failed omitted) cannot know which (model,
        # effort) failed, so its promotion sentence is only truthful when
        # the published ladder has a rung above some published tier; with a
        # single text tier there is nothing to promote to and the hold
        # wording is the contract's truth.
        single = tiers.classifier_prompt({tiers.T_SIMPLE})
        self.assertNotIn("한 단계 위 tier", single)
        self.assertIn("더 높은 tier가 발행되지 않았으므로", single)
        self.assertIn("현재 tier를 유지합니다", single)
        ladder = tiers.classifier_prompt(
            {tiers.T_SIMPLE, tiers.T_CHAT, tiers.T_CODE})
        self.assertIn("한 단계 위 tier", ladder)


if __name__ == "__main__":
    unittest.main()
