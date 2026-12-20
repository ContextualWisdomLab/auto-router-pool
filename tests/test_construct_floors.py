import unittest

from auto_router_pool import assign, tiers


def setUpModule():
    assign.set_token_mix({"in": 20.0, "out": 5.0})


def rung(index, **dims):
    return {"index": index, "in": 1.0, "out": 2.0, "dims": dims}


class ConstructFloorTest(unittest.TestCase):
    """#51: every required construct is a row of the admission program."""

    def test_independent_quality_floor_is_retained_without_double_slack(self):
        ladders = {
            "cheap": {"max": {"index": 50, "in": 0.1, "out": 0.1,
                                 "dims": {"code": 80, "agentic": 80, "suitability": 79}}},
            "qualified": {"max": {"index": 50, "in": 1, "out": 1,
                                     "dims": {"code": 80, "agentic": 80, "suitability": 80}}},
            "unknown": {"max": {"index": 50, "in": 0, "out": 0,
                                   "dims": {"code": 80, "agentic": 80}}},
        }
        receipt = []
        built = tiers.derived_tiers(
            "auto", {tiers.T_CODE: []}, ladders,
            {"primary": {"code": 80, "agentic": 80}},
            {"in": 20, "out": 5}, lambda tier, model: True,
            quality_floors={"suitability": 80}, constraints=receipt,
        )
        self.assertEqual(built[tiers.T_CODE], [("qualified", "max")])
        self.assertEqual(receipt[0]["slack"]["suitability"], 0)
        grown = assign.grow(built, ladders)
        self.assertEqual(grown[tiers.T_CODE], [("qualified", "max")])

    def test_independent_evaluations_do_not_invent_a_linked_task_scale(self):
        """Aggregate plus independent quality can be constrained without a base form."""
        ladders = {
            "cheap": {"max": {"index": 50, "in": 0.1, "out": 0.1,
                                 "dims": {"intel": 50, "suitability": 79}}},
            "good": {"max": {"index": 50, "in": 1, "out": 1,
                                "dims": {"intel": 50, "suitability": 80}}},
        }
        built = tiers.derived_tiers(
            "auto", {tiers.T_CODE: []}, ladders, {"primary": 50},
            {"in": 20, "out": 5}, lambda tier, model: True,
            quality_floors={"suitability": 80},
        )
        self.assertEqual(built[tiers.T_CODE], [("good", "max")])

    def test_a_cheap_candidate_that_never_measured_agentic_is_not_admitted(self):
        # The anchor's rung reports code only. The old tier narrowed itself to
        # code and admitted the cheapest candidate, which had measured code but
        # no agentic score at all. T_CODE requires both, so the incomplete
        # floor withholds the tier instead of changing what it is defined on.
        ladders = {
            "anchor": {"max": rung(60.0, code=75.0)},
            "cheap": {"max": rung(55.0, code=90.0)},
            "good": {"max": rung(62.0, code=76.0, agentic=74.0)},
        }
        gaps = []
        built = tiers.derived_tiers(
            "auto", {tiers.T_CODE: []}, ladders,
            {"primary": {"code": 75.0}}, {"in": 20.0, "out": 5.0},
            lambda tier, model: True, gaps=gaps,
        )
        self.assertNotIn(tiers.T_CODE, built)
        gap = [item for item in gaps if item["tier"] == tiers.T_CODE][0]
        self.assertEqual(gap["missing_evidence"], ["agentic"])
        self.assertEqual(gap["kept"], [])

    def test_a_below_floor_fallback_can_join_only_with_reported_relaxation(self):
        # The cheaper fallback is below the measured agentic floor, so the LP
        # must report its exact slack before admitting it for the requested width.
        ladders = {
            "anchor": {"max": rung(60.0, code=76.0, agentic=75.0)},
            "cheap": {"max": rung(55.0, code=99.0, agentic=40.0)},
        }
        constraints = []
        built = tiers.derived_tiers(
            "auto", {tiers.T_CODE: []}, ladders,
            {"primary": {"code": 75.0, "agentic": 70.0}},
            {"in": 20.0, "out": 5.0}, lambda tier, model: True,
            constraints=constraints,
        )
        self.assertEqual(
            [model for model, _ in built[tiers.T_CODE]], ["anchor", "cheap"]
        )
        receipt = constraints[0]
        self.assertTrue(receipt["feasible"])
        self.assertEqual(
            [(item["constraint"], item["amount"]) for item in receipt["relaxed"]],
            [("floor:agentic", 30.0), ("ceiling:code", 1.0)],
        )

    def test_an_infeasible_construct_floor_is_relaxed_and_reported(self):
        # The required construct vector stays intact, but the infeasible floor
        # yields only through the elastic LP's explicit floor slack.
        ladders = {
            "anchor": {"max": rung(60.0, code=60.0, agentic=60.0)},
            "cheap": {"max": rung(55.0, code=61.0, agentic=61.0)},
        }
        constraints = []
        built = tiers.derived_tiers(
            "auto", {tiers.T_CODE: []}, ladders,
            {"primary": {"code": 95.0, "agentic": 95.0}},
            {"in": 20.0, "out": 5.0}, lambda tier, model: True,
            constraints=constraints,
        )
        self.assertIn(tiers.T_CODE, built)
        self.assertEqual(
            [model for model, _ in built[tiers.T_CODE]], ["anchor", "cheap"]
        )
        self.assertTrue(constraints[0]["feasible"])
        relaxed = constraints[0]["relaxed"]
        self.assertEqual(
            [item["constraint"] for item in relaxed],
            ["floor:agentic", "floor:code"],
        )
        self.assertEqual(
            [item["amount"] for item in relaxed], [35.0, 35.0]
        )

    def test_a_model_far_above_the_floor_is_not_a_same_score_fallback(self):
        # The tier is one score cell within the roster's measured resolution.
        # A model far stronger than the anchor is not interchangeable with it.
        ladders = {
            "anchor": {"max": rung(50.0, instruction=70.0)},
            "near": {"max": rung(50.0, instruction=75.0)},
            "far": {"max": rung(50.0, instruction=95.0)},
        }
        built = tiers.derived_tiers(
            "auto", {tiers.T_SIMPLE: []}, ladders,
            {"budget": {"instruction": 70.0}},
            {"in": 20.0, "out": 5.0}, lambda tier, model: True,
        )
        kept = [model for model, _ in built[tiers.T_SIMPLE]]
        self.assertIn("anchor", kept)
        self.assertIn("near", kept)
        self.assertNotIn("far", kept)

    def test_a_missing_construct_is_not_reported_as_an_empty_keep(self):
        # The admission receipt names every candidate: admitted ones with their
        # slack, rejected ones with the coordinate they did not measure.
        ladders = {
            "anchor": {"max": rung(60.0, code=76.0, agentic=75.0)},
            "blind": {"max": rung(50.0, code=80.0)},
        }
        constraints = []
        tiers.derived_tiers(
            "auto", {tiers.T_CODE: []}, ladders,
            {"primary": {"code": 75.0, "agentic": 70.0}},
            {"in": 20.0, "out": 5.0}, lambda tier, model: True,
            constraints=constraints,
        )
        receipt = constraints[0]
        blind = [item for item in receipt["members"] if item["model"] == "blind"][0]
        self.assertEqual(blind["reason"], "missing_measure")
        self.assertEqual(blind["missing"], ["agentic"])
        anchor = [
            item for item in receipt["members"] if item["model"] == "anchor"
        ][0]
        self.assertEqual(anchor["slack"], {"code": 1.0, "agentic": 5.0})

    def test_the_top_tier_is_withheld_when_a_construct_is_unmeasured(self):
        # The frontier requires reasoning, science and agentic. A ladder that
        # measures only reasoning cannot certify the vector, so the tier is
        # withheld instead of being narrowed to the one available coordinate.
        ladders = {
            "p": {"max": rung(70.0, reasoning=90.0)},
            "m": {"max": rung(72.0, reasoning=91.0)},
            "b": {"max": rung(40.0, reasoning=50.0)},
            "r": {"max": rung(60.0, reasoning=70.0)},
        }
        gaps = []
        built = tiers.routers(
            "p", "m", "b", "r", (), ladders=ladders,
            floors={"budget": 40.0, "primary": 70.0, "premium": 72.0},
            gaps=gaps,
        )
        self.assertNotIn(tiers.FRONTIER, built["auto"])
        gap = [item for item in gaps if item["tier"] == tiers.FRONTIER][0]
        self.assertIn("agentic", gap["missing_evidence"])


if __name__ == "__main__":
    unittest.main()


class MergeDirectionTest(unittest.TestCase):
    """The audit's merge direction decides whether a name may be substituted."""

    def test_a_reversed_merge_is_not_treated_as_a_lower_bound(self):
        from auto_router_pool import cli

        merged = {"agentic": {"into": "code", "direction": "reversed"}}
        # A reversed overlap says high agentic is low code. Substituting code
        # would invert the inequality, so no substitution is made and the tier
        # keeps its original coordinate (withheld if unmeasured).
        self.assertEqual(cli.merge_survivors(merged), {})

    def test_a_same_direction_chain_resolves_to_its_final_survivor(self):
        from auto_router_pool import cli

        merged = {
            "agentic": {"into": "code", "direction": "same"},
            "science": {"into": "agentic", "direction": "same"},
        }
        survivors = cli.merge_survivors(merged)
        self.assertEqual(
            survivors, {"agentic": "code", "science": "code"}
        )
        self.assertEqual(
            tiers._canonical(("science", "agentic"), survivors), ("code",)
        )

    def test_a_router_links_a_survivor_its_own_map_never_listed(self):
        from auto_router_pool import cli

        # auto-advisor asks for broad; the audit merged broad into code. The
        # ladder must still link code, not withhold the tier as unmeasured.
        self.assertEqual(
            cli.linked_dimensions(
                "auto-advisor", {"code"}, {"broad": "code"}
            ),
            {"code": tiers.TASK_DIMENSIONS["code"]},
        )


class GrowCapTest(unittest.TestCase):
    def test_growth_carries_the_tier_price_cap(self):
        ladders = {
            "anchor": {"max": {"index": 50, "in": 1, "out": 1}},
            "cheap": {"max": {"index": 50, "in": 0.01, "out": 0.01}},
            "dear": {"max": {"index": 50, "in": 100, "out": 100}},
        }
        plan = {"SIMPLE": [("anchor", "max")]}
        uncapped = assign.grow(plan, ladders, band=1.0)
        self.assertEqual(
            set(uncapped["SIMPLE"]), {("anchor", "max"), ("cheap", "max"),
                                     ("dear", "max")}
        )
        capped = assign.grow(
            plan, ladders, band=1.0, caps=lambda tier: (0.1, 0.1)
        )
        names = {model for model, _ in capped["SIMPLE"]}
        self.assertIn("cheap", names)
        self.assertNotIn("dear", names)
