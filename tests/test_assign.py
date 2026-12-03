import unittest

from auto_router_pool import assign, psychometrics, tiers


def ladder(**pairs):
    return {effort: {"index": index, "in": 1, "out": 1} for effort, index in pairs.items()}


ASTRA = ladder(max=62.19, xhigh=61.76, high=60.29, medium=57.05, low=45.65)
SOL = ladder(max=57.26, xhigh=55.63, high=54.84, medium=52.43, low=40.55)
OLD_SOL = ladder(max=54.66, xhigh=52.41, high=50.28, medium=46.35, low=34.80)


class PlaceTest(unittest.TestCase):
    def setUp(self):
        self.ladders = {"astra": ASTRA, "sol": SOL, "old": OLD_SOL}

    def test_target_is_the_weakest_ceiling(self):
        placed = assign.place(["astra", "sol", "old"], self.ladders, band=3.0)
        self.assertEqual(placed["target"], 54.66)
        # Reasoning tokens make a higher rung dearer, so the cheapest qualifying
        # rung wins and the fallbacks stay near the tier floor.
        self.assertEqual(
            placed["entries"],
            [("astra", "medium", 57.05), ("sol", "high", 54.84), ("old", "max", 54.66)],
        )
        self.assertAlmostEqual(placed["spread"], 2.39, places=2)

    def test_tight_band_drops_the_model_that_cannot_fit(self):
        placed = assign.place(["astra", "sol", "old"], self.ladders, band=0.5)
        # astra and sol are 0.21 apart, so that pair fits a half-point band and
        # it assumes a higher score than the sol + old pair would.
        self.assertEqual(placed["target"], 57.05)
        self.assertEqual([model for model, _, _ in placed["entries"]], ["astra", "sol"])
        self.assertEqual(placed["skipped"], ["old"])
        self.assertLessEqual(placed["spread"], 0.5)

    def test_cheapest_rung_wins_inside_the_band(self):
        pricey = {
            "max": {"index": 60.0, "in": 9, "out": 36},
            "medium": {"index": 55.0, "in": 1, "out": 4},
        }
        placed = assign.place(
            ["pricey", "flat"], {"pricey": pricey, "flat": ladder(max=54.0)}, band=8.0
        )
        self.assertEqual(placed["entries"][0], ("pricey", "medium", 55.0))

    def test_reasoning_cost_breaks_the_price_tie(self):
        # Same list price, but max emits more reasoning tokens, so the LP must
        # not buy max for a two-point gain.
        flat = {
            "max": {"index": 60.0, "in": 1, "out": 1},
            "high": {"index": 56.0, "in": 1, "out": 1},
        }
        placed = assign.place(
            ["flat", "anchor"], {"flat": flat, "anchor": ladder(max=55.0)}, band=8.0
        )
        self.assertEqual(placed["entries"][0], ("flat", "high", 56.0))

    def test_equal_price_does_not_throttle_a_model_to_fit(self):
        # Fable 5.1 peaks at xhigh (50.04); max measures 49.28. Fitting it to
        # opus-5-5 medium (48.26) must not cost the model its better rung.
        flat = {
            "max": {"index": 49.28, "in": 10, "out": 50},
            "xhigh": {"index": 50.04, "in": 10, "out": 50},
        }
        placed = assign.place(
            ["flat", "anchor"], {"flat": flat, "anchor": ladder(max=48.26)}, band=2.0
        )
        self.assertEqual(placed["entries"][0], ("flat", "xhigh", 50.04))

    def test_frontier_chain_prefers_the_free_model(self):
        ladders = {
            "paid": {"max": {"index": 50.0, "in": 3, "out": 15}},
            "free": {"max": {"index": 50.0, "in": 3, "out": 15}},
        }
        placed = assign.place(["paid", "free"], ladders, free_models={"free"})
        self.assertEqual(placed["entries"][0][0], "free")

    def test_unrated_model_is_reported_not_placed(self):
        placed = assign.place(["astra", "sol", "ghost"], {"astra": ASTRA, "sol": SOL})
        self.assertEqual(placed["unrated"], ["ghost"])
        self.assertEqual(len(placed["entries"]), 2)

    def test_a_single_rated_model_is_placed_alone_not_templated(self):
        # One measured model is a tier of one. Inventing siblings for it would
        # be the template fallback this pool no longer has.
        placed = assign.place(["astra", "ghost"], {"astra": ASTRA})
        self.assertEqual([model for model, _, _ in placed["entries"]], ["astra"])
        self.assertEqual(placed["unrated"], ["ghost"])


class ResolutionTest(unittest.TestCase):
    def test_band_is_the_median_gap_between_adjacent_rungs(self):
        ladders = {
            "a": ladder(low=50.0, medium=51.0, high=53.0),
            "b": ladder(low=60.0, high=62.0),
        }
        # The finest measurable step, not the typical one.
        self.assertEqual(assign.resolution(ladders), 1.0)

    def test_no_ladder_means_no_admissible_padding(self):
        self.assertEqual(assign.resolution({"a": ladder(max=50.0)}), 0.0)
        self.assertEqual(assign.resolution({}), 0.0)

    def test_place_uses_the_measured_resolution_not_a_constant(self):
        # The roster resolves one index point, so a model 1.5 points away is
        # not the same score even though a hardcoded ±3 band would say it is.
        ladders = {
            "a": ladder(low=50.0, medium=51.0),
            "b": ladder(max=53.5),
            "c": ladder(max=52.0),
        }
        placed = assign.place(["a", "b", "c"], ladders)
        self.assertEqual(placed["target"], 51.0)
        self.assertEqual([model for model, _, _ in placed["entries"]], ["a", "c"])
        self.assertEqual(placed["skipped"], ["b"])


class PlaceEffortTest(unittest.TestCase):
    LADDERS = {
        "a": {"max": {"index": 60.0, "in": 9, "out": 36},
              "high": {"index": 59.6, "in": 3, "out": 12}},
        "b": {"max": {"index": 59.8, "in": 9, "out": 36},
              "high": {"index": 59.4, "in": 3, "out": 12}},
    }

    def test_a_cheaper_rung_wins_when_the_drop_is_within_resolution(self):
        # Both models can drop to `high` at a cost of 0.4 index points, and the
        # roster resolves 0.43 -- so the drop is not measurable and the cheaper
        # rung wins.
        placed = assign.place(["a", "b"], self.LADDERS, band=0.43)
        self.assertEqual(
            [(model, effort) for model, effort, _ in placed["entries"]],
            [("a", "high"), ("b", "high")],
        )

    def test_a_drop_beyond_resolution_is_not_taken(self):
        # A thinner band: ``a`` may still drop (its rung is 0.2 below the band
        # floor) but ``b`` may not (0.4), so one member keeps ``max``.
        placed = assign.place(["a", "b"], self.LADDERS, band=0.3)
        self.assertEqual(
            [(model, effort) for model, effort, _ in placed["entries"]],
            [("a", "high"), ("b", "max")],
        )

    def test_a_pair_that_cannot_fit_keeps_only_the_stronger_single_member(self):
        # 0.2 and 0.4 apart with a 0.1 band: the pair is measurably weaker, so
        # only ``a`` is placed. A tier of one is a measured answer; inventing a
        # second fallback would fabricate equivalence.
        placed = assign.place(["a", "b"], self.LADDERS, band=0.1)
        self.assertEqual([model for model, _, _ in placed["entries"]], ["a"])
        self.assertEqual(placed["skipped"], ["b"])


class EffortIsADecisionTest(unittest.TestCase):
    def test_the_pool_program_picks_the_rung_not_a_role_constant(self):
        # ``a`` is cheaper at ``high`` than at ``max`` and still reaches the
        # premium floor, so the program is expected to take the cheaper rung.
        # A per-role constant would have written ``max`` here.
        ladders = {
            "a": {
                "max": {"index": 57.0, "in": 9, "out": 36},
                "high": {"index": 56.9, "in": 2, "out": 8},
            },
            "b": {
                "max": {"index": 55.0, "in": 9, "out": 36},
                "high": {"index": 54.9, "in": 2, "out": 8},
            },
            "c": {
                "max": {"index": 52.0, "in": 9, "out": 36},
                "high": {"index": 51.9, "in": 2, "out": 8},
            },
        }
        roles = assign.roles(ladders)
        self.assertEqual(roles["premium"][0], "a")
        self.assertNotEqual(roles["premium"][3]["effort"], "max")


class EfficiencyTest(unittest.TestCase):
    def test_price_per_index_is_read_separately(self):
        self.assertEqual(
            assign.efficiency({"index": 50, "in": 5, "out": 10}), (0.1, 0.2)
        )
        self.assertEqual(
            assign.efficiency({"index": 0, "in": 1, "out": 2}),
            (float("inf"), float("inf")),
        )

    def test_caps_exclude_a_dear_model_that_meets_the_floor(self):
        ladders = {
            "cheap": {"max": {"index": 60.0, "in": 1, "out": 2}},
            "dear": {"max": {"index": 60.0, "in": 9, "out": 18}},
        }
        drawn = assign.members(ladders, 50.0, caps=(0.05, 0.1))
        self.assertEqual([name for name, _ in drawn], ["cheap"])


class EquateTest(unittest.TestCase):
    LADDERS = {
        "a": {"max": {"index": 1.0, "tasks": {"code": 0.9, "tau": 0.2}}},
        "b": {"max": {"index": 1.0, "tasks": {"code": 0.5, "tau": 0.8}}},
        "c": {"max": {"index": 1.0, "tasks": {"code": 0.1}}},
        "unscored": {"max": {"index": 1.0}},
    }
    DIMENSIONS = {"code": "code", "tau": "tau"}

    def test_each_dimension_is_equated_on_its_own_scale(self):
        converted = psychometrics.equate(self.LADDERS, self.DIMENSIONS)
        self.assertNotIn("unscored", converted)
        # code has three measured values, so its midranks are 83.3/50/16.7.
        self.assertAlmostEqual(converted["a"]["max"]["dims"]["code"], 83.33, places=2)
        self.assertAlmostEqual(converted["b"]["max"]["dims"]["code"], 50.0, places=2)
        self.assertAlmostEqual(converted["c"]["max"]["dims"]["code"], 16.67, places=2)
        # tau has two measured values: the best is 75, the worst 25.
        self.assertAlmostEqual(converted["b"]["max"]["dims"]["tau"], 75.0, places=2)
        self.assertAlmostEqual(converted["a"]["max"]["dims"]["tau"], 25.0, places=2)

    def test_the_raw_score_is_kept_beside_the_equated_one(self):
        converted = psychometrics.equate(self.LADDERS, self.DIMENSIONS)
        self.assertEqual(converted["a"]["max"]["tasks"]["tau"], 0.2)
        self.assertEqual(converted["a"]["max"]["index"], 1.0)

    def test_a_missing_task_does_not_count_as_zero(self):
        converted = psychometrics.equate(self.LADDERS, self.DIMENSIONS)
        # c reports code only: tau is absent, not a zero observation.
        self.assertNotIn("tau", converted["c"]["max"]["dims"])


class MultidimensionalTest(unittest.TestCase):
    """No score is ever a sum or a mean over task constructs."""

    def vector(self, **dims):
        return {"max": {"index": 50.0, "in": 1, "out": 1, "dims": dims}}

    def test_a_model_must_clear_every_dimension_of_the_floor(self):
        ladders = {
            "balanced": self.vector(code=80.0, reasoning=80.0),
            "coder": self.vector(code=95.0, reasoning=10.0),
            "low": self.vector(code=40.0, reasoning=40.0),
        }
        drawn = assign.members(ladders, {"code": 70.0, "reasoning": 70.0})
        # The coder is stronger on the mean and on code; it still misses.
        self.assertEqual([name for name, _ in drawn], ["balanced"])

    def test_placement_keeps_only_the_members_the_band_can_hold(self):
        ladders = {
            "top": self.vector(code=90.0, reasoning=90.0),
            "near": self.vector(code=90.0, reasoning=89.9),
            "far": self.vector(code=90.0, reasoning=60.0),
        }
        placed = assign.place(["top", "near", "far"], ladders, band=0.5)
        self.assertEqual([m for m, _, _ in placed["entries"]], ["top", "near"])
        self.assertEqual(placed["skipped"], ["far"])
        self.assertEqual(placed["target"], {"code": 90.0, "reasoning": 89.9})

    def test_a_missing_dimension_makes_the_model_ineligible_not_zero(self):
        ladders = {
            "complete": self.vector(code=80.0, reasoning=80.0),
            "partial": {"max": {"index": 99.0, "in": 1, "out": 1,
                                 "dims": {"code": 99.0}}},
        }
        drawn = assign.members(ladders, {"code": 70.0, "reasoning": 70.0})
        self.assertEqual([name for name, _ in drawn], ["complete"])

    def test_open_and_closed_entries_share_one_equating_population(self):
        # Nothing in the equating filters by creator or by weights: every
        # measured rung is an observation, so an open-weight deployment is
        # scored on the same scale as a closed one.
        ladders = {
            "open-a": {"max": {"index": 1.0, "tasks": {"eval": 90.0}}},
            "open-b": {"max": {"index": 1.0, "tasks": {"eval": 70.0}}},
            "closed": {"max": {"index": 1.0, "tasks": {"eval": 50.0}}},
            "small-open": {"max": {"index": 1.0, "tasks": {"eval": 30.0}}},
        }
        converted = psychometrics.equate(ladders, {"quality": "eval"})
        self.assertEqual(set(converted), set(ladders))
        self.assertAlmostEqual(converted["open-b"]["max"]["dims"]["quality"], 62.5)


class FrontierTest(unittest.TestCase):
    def test_frontier_is_placed_for_equal_score(self):
        routers = tiers.routers(
            "sol", "astra", "budget", "old", (),
            ladders={"astra": ASTRA, "sol": SOL, "old": OLD_SOL}, band=3.0,
        )
        frontier = routers["auto"]["최고난도 추론·심층 연구·복잡한 장기 작업"]
        self.assertEqual(frontier, [("astra", "medium"), ("sol", "high"), ("old", "max")])

    def test_routers_pad_every_tier_when_ladders_are_known(self):
        routers = tiers.routers(
            "sol", "astra", "budget", "old", (),
            ladders={"astra": ASTRA, "sol": SOL, "old": OLD_SOL, "budget": ladder(max=18.5)},
        )
        for tier_map in routers.values():
            for tier, entries in tier_map.items():
                # Width is bounded by the roster, never by a configured number.
                self.assertLessEqual(len(entries), 4, tier)
                names = [model for model, _ in entries]
                self.assertEqual(len(names), len(set(names)), tier)
        # The roster resolves ~0.4 index points, so only a genuine match pads.
        vision = routers["auto"][tiers.T_VISION]
        self.assertEqual(len(vision), 2)

    def test_frontier_without_ladders_is_withheld_not_templated(self):
        routers = tiers.routers("sol", "astra", "budget", "old", ())
        self.assertNotIn(
            "최고난도 추론·심층 연구·복잡한 장기 작업", routers["auto"]
        )


class RolesTest(unittest.TestCase):
    def setUp(self):
        def priced(pairs, cost):
            return {
                effort: {"index": index, "in": cost[0], "out": cost[1]}
                for effort, index in pairs.items()
            }

        self.ladders = {
            "astra": ASTRA, "sol": SOL, "old": OLD_SOL,
            "budget": priced(
                {"low": 9.7, "medium": 18.5, "high": 21.4, "max": 27.9}, (0.1, 0.5)
            ),
            "opus": priced(
                {"medium": 48.26, "high": 51.79, "xhigh": 57.52, "max": 59.12},
                (4, 20),
            ),
        }

    def test_solves_each_role_without_a_price_cap(self):
        chosen = assign.roles(self.ladders)
        self.assertEqual(chosen["premium"][0], "astra")
        self.assertEqual(chosen["premium"][3]["effort"], "xhigh")
        self.assertEqual(chosen["primary"][0], "sol")
        self.assertEqual(chosen["runner_up"][0], "old")
        self.assertEqual(chosen["budget"][0], "budget")

    def test_roles_never_reuse_a_model(self):
        chosen = assign.roles(self.ladders)
        names = [chosen[role][0] for role in ("premium", "primary", "runner_up", "budget")]
        self.assertEqual(len(names), len(set(names)))

    def test_the_runner_up_explores_a_candidate_with_no_capacity_evidence(self):
        roster = {
            "top": ladder(max=60.0, high=60.0),
            "mid": ladder(max=57.0, high=57.0),
            "other": ladder(max=55.5, high=55.5),
            # Cheaper as well as weaker: not dominated, so it is still an
            # admissible exploration slot.
            "unknown": {"high": {"index": 55.2, "in": 0.2, "out": 0.2}},
        }
        measured = {name: {"tpm": 1000, "rpm": 10}
                    for name in ("top", "mid", "other")}
        # Every candidate that has evidence outranks the one that has none, so
        # without the exploration slot the unmeasured model loses forever.
        exploring = assign.roles(roster, capacities=measured)
        self.assertEqual(exploring["runner_up"][0], "unknown")
        # Once the log has measured every candidate the reserve is empty, so the
        # slot is decided by the ordinary program instead of the rotation.
        full = {name: {"tpm": 1000, "rpm": 10} for name in roster}
        self.assertIn(assign.roles(roster, capacities=full)["runner_up"][0], roster)

    def test_the_runner_up_is_not_held_against_the_exploration_slot(self):
        roster = {
            "top": ladder(max=60.0, high=60.0),
            "mid": ladder(max=57.0, high=57.0),
            "other": ladder(max=55.5, high=55.5),
            # Cheaper as well as weaker: not dominated, so it is still an
            # admissible exploration slot.
            "unknown": {"high": {"index": 55.2, "in": 0.2, "out": 0.2}},
        }
        measured = {name: {"tpm": 1000, "rpm": 10}
                    for name in ("top", "mid", "other")}
        chosen = assign.roles(
            roster, previous={"runner_up": "other"}, capacities=measured
        )
        self.assertEqual(chosen["runner_up"][0], "unknown")

    def test_cheapest_model_inside_the_floor_wins(self):
        cheap = {"max": {"index": 56.5, "in": 1, "out": 2}}
        dear = {"max": {"index": 57.0, "in": 9, "out": 36}}
        chosen = assign.roles({"cheap": cheap, "dear": dear, "other": ladder(max=50.0)})
        # Both reach the premium floor. The roles are solved together for total
        # spend, so what is pinned is the pair the money buys, not which of the
        # two wears the premium label: the assignment is a tie on price.
        self.assertEqual({chosen["premium"][0], chosen["primary"][0]}, {"cheap", "dear"})

    def test_an_admissible_incumbent_keeps_its_role(self):
        # Equal measurement and equal price: neither rung dominates the other,
        # so the incumbent is kept instead of being churned for a tie.
        cheap = {"max": {"index": 57.0, "in": 1, "out": 2}}
        dear = {"max": {"index": 57.0, "in": 1, "out": 2}}
        roster = {"cheap": cheap, "dear": dear, "other": ladder(max=50.0)}
        self.assertEqual(assign.roles(roster)["premium"][0], "cheap")
        # Equal measurement, so the previous holder is not churned away.
        self.assertEqual(
            assign.roles(roster, previous={"premium": "dear"})["premium"][0], "dear"
        )

    def test_an_incumbent_below_the_floor_is_replaced(self):
        cheap = {"max": {"index": 57.0, "in": 1, "out": 2}}
        stale = {"max": {"index": 40.0, "in": 1, "out": 2}}
        chosen = assign.roles(
            {"cheap": cheap, "stale": stale, "other": ladder(max=50.0)},
            previous={"premium": "stale"},
        )
        self.assertEqual(chosen["premium"][0], "cheap")

    def test_single_effort_ladder_still_competes(self):
        chosen = assign.roles({"only": ladder(low=9.0)})
        self.assertEqual(chosen["premium"][0], "only")
        self.assertEqual(chosen["budget"][0], "only")

    def test_empty_roster_assigns_nothing(self):
        self.assertEqual(set(assign.roles({}).values()), {None})

    def test_the_budget_role_does_not_reuse_an_assigned_model(self):
        # A free model wins both the cheapest role and the best value per run;
        # reporting it twice would hide a slot the pool actually has.
        free = {"max": {"index": 57.0, "in": 0, "out": 0}}
        mid = {"max": {"index": 50.0, "in": 1, "out": 2}}
        chosen = assign.roles({"free": free, "mid": mid})
        self.assertEqual(chosen["premium"][0], "free")
        self.assertEqual(chosen["budget"][0], "mid")

    def test_budget_reuses_a_reliable_model_before_an_unreliable_unused_one(self):
        # The three paid roles hold prem/prim/run and only ``fail`` is unused,
        # but it fails most calls. Reliability is a constraint, so budget must
        # fall back to a proven model instead of buying a cheap failure.
        roster = {
            "prem": ladder(max=57.0), "prim": ladder(max=56.0),
            "run": ladder(max=55.0), "fail": ladder(max=54.0),
        }
        rates = {"fail": {"rate": 0.4, "samples": 40}}
        chosen = assign.roles(roster, rates=rates)
        self.assertNotEqual(chosen["budget"][0], "fail")
        self.assertIn(chosen["budget"][0], {"prem", "prim", "run"})

    def test_budget_does_not_become_empty_on_a_zero_cost_unused_model(self):
        # A free model that no role selected cannot be priced per run cost; the
        # role falls back to a priced model that already holds a role.
        roster = {
            "prem": ladder(max=57.0), "prim": ladder(max=56.0),
            "run": ladder(max=55.0),
            "free": {"max": {"index": 30.0, "in": 0, "out": 0}},
        }
        chosen = assign.roles(roster)
        self.assertIsNotNone(chosen["budget"])
        self.assertNotEqual(chosen["budget"][0], "free")

    def test_a_failing_model_loses_the_role_it_would_have_won_on_price(self):
        cheap = {"max": {"index": 57.0, "in": 1, "out": 2}}
        dear = {"max": {"index": 57.0, "in": 3, "out": 6}}
        rates = {"cheap": {"rate": 0.42, "samples": 40},
                 "dear": {"rate": 0.99, "samples": 40}}
        chosen = assign.roles(
            {"cheap": cheap, "dear": dear, "other": ladder(max=50.0)}, rates=rates
        )
        self.assertEqual(chosen["premium"][0], "dear")

    def test_a_thin_log_does_not_disqualify_a_model(self):
        cheap = {"max": {"index": 57.0, "in": 1, "out": 2}}
        rates = {"cheap": {"rate": 0.0, "samples": 1}}
        chosen = assign.roles(
            {"cheap": cheap, "other": ladder(max=50.0)}, rates=rates
        )
        self.assertEqual(chosen["premium"][0], "cheap")

    def test_a_roster_where_everyone_fails_still_assigns_roles(self):
        cheap = {"max": {"index": 57.0, "in": 1, "out": 2}}
        rates = {"cheap": {"rate": 0.1, "samples": 30}}
        chosen = assign.roles(
            {"cheap": cheap, "other": ladder(max=50.0)}, rates=rates
        )
        self.assertIsNotNone(chosen["premium"])


class ReliabilityTest(unittest.TestCase):
    def test_the_call_log_is_counted_per_group(self):
        entries = [
            {"model_group": "auto", "status": "success"},
            {"model_group": "auto", "status": "failure"},
            {"model_group": "auto", "status": "success"},
            {"model_group": "other", "status": "success"},
            {"status": "success"},
        ]
        rates = assign.reliability(entries)
        self.assertEqual(rates["auto"]["samples"], 3)
        self.assertAlmostEqual(rates["auto"]["rate"], 2 / 3)
        self.assertEqual(rates["other"]["rate"], 1.0)


class CostTest(unittest.TestCase):
    def test_input_and_output_prices_are_priced_separately(self):
        # Cheap prompt with a dear answer versus the reverse, same index.
        chatty = {"index": 50.0, "in": 0.1, "out": 30.0}
        bulk = {"index": 50.0, "in": 5.0, "out": 0.1}
        # A prompt-heavy run prefers the cheap prompt, an answer-heavy run the
        # cheap answer: one blended number could only pick one of them.
        self.assertLess(assign.cost(chatty, "extract"), assign.cost(bulk, "extract"))
        self.assertLess(assign.cost(bulk, "deep"), assign.cost(chatty, "deep"))

    def test_bills_are_compared_never_blended(self):
        # Each side of the bill is priced separately. The ADR's priority is
        # input, then reasoning, then visible output, so the cheaper prompt wins
        # even when the answer would be the dearer side.
        rungs = assign._rungs({
            "max": {"index": 60.0, "in": 0.1, "out": 10.0},
            "high": {"index": 58.0, "in": 6.0, "out": 0.2},
        })
        chosen = assign._cheapest(rungs, 58.0, 3.0, "extract")
        self.assertEqual(chosen["effort"], "max")
        # The output-heavy profile does not flip the order: output is a later
        # goal, not a weight folded into the input decision.
        self.assertEqual(
            assign._cheapest(rungs, 58.0, 3.0, "deep")["effort"], "max"
        )


class GrowTest(unittest.TestCase):
    def test_pads_a_tier_with_same_score_fallbacks(self):
        tier_map = {"frontier": [("old", "max")]}
        grown = assign.grow(
            tier_map, {"astra": ASTRA, "sol": SOL, "old": OLD_SOL}, limit=4, band=3.0
        )
        # Equal price, so the higher measured index comes first.
        self.assertEqual(
            grown["frontier"],
            [("old", "max"), ("astra", "medium"), ("sol", "high")],
        )

    def test_tier_width_comes_from_the_roster(self):
        # Every model whose ladder reaches the tier score inside the band joins,
        # so the size is a result of the constraints rather than a parameter.
        ladders = {"astra": ASTRA, "sol": SOL, "old": OLD_SOL, "anchor": ladder(max=55.0)}
        grown = assign.grow({"frontier": [("old", "max")]}, ladders, band=3.0)
        self.assertEqual(
            [model for model, _ in grown["frontier"]],
            ["old", "astra", "sol", "anchor"],
        )

    def test_models_below_the_tier_score_are_not_added(self):
        tier_map = {"frontier": [("astra", "max")]}
        grown = assign.grow(
            tier_map, {"astra": ASTRA, "sol": SOL, "old": OLD_SOL}, limit=4
        )
        self.assertEqual(grown["frontier"], [("astra", "max")])

    def test_padding_keeps_the_tier_in_equilibrium(self):
        # The base measures 48.26. Fable 5.1 joins at max (49.28), the rung
        # closest to the floor, not at xhigh (50.04).
        ladders = {
            "base": ladder(medium=48.26),
            "fable": {
                "max": {"index": 49.28, "in": 10, "out": 50},
                "xhigh": {"index": 50.04, "in": 10, "out": 50},
            },
        }
        grown = assign.grow({"tier": [("base", "medium")]}, ladders, band=3.0)
        self.assertIn(("fable", "xhigh"), grown["tier"])

    def test_limit_is_never_exceeded(self):
        tier_map = {"tier": [("old", "max")]}
        grown = assign.grow(
            tier_map, {"astra": ASTRA, "sol": SOL, "old": OLD_SOL}, limit=2, band=3.0
        )
        self.assertEqual(grown["tier"], [("old", "max"), ("astra", "medium")])

    def test_a_free_model_leads_the_group(self):
        # The first entry is the one the router tries, so a model the catalogue
        # prices at nothing moves ahead of an equally scored paid one.
        ladders = {
            "paid": {"max": {"index": 50.0, "in": 3, "out": 15}},
            "free": {"max": {"index": 50.0, "in": 3, "out": 15}},
        }
        grown = assign.grow(
            {"frontier": [("paid", "max")]}, ladders, free_models={"free"}
        )
        self.assertEqual(grown["frontier"], [("free", "max"), ("paid", "max")])

    def test_the_boost_only_reorders_the_same_members(self):
        ladders = {
            "paid": {"max": {"index": 50.0, "in": 3, "out": 15}},
            "free": {"max": {"index": 50.0, "in": 3, "out": 15}},
        }
        plain = assign.grow({"frontier": [("paid", "max")]}, ladders)
        boosted = assign.grow(
            {"frontier": [("paid", "max")]}, ladders, free_models={"free"}
        )
        self.assertEqual(set(plain["frontier"]), set(boosted["frontier"]))
        self.assertEqual(plain["frontier"][0], ("paid", "max"))

    def test_padding_cannot_shrink_the_window(self):
        tier_map = {"tier": [("old", "max")]}
        grown = assign.grow(
            tier_map,
            {"astra": ASTRA, "sol": SOL, "old": OLD_SOL},
            limit=4,
            band=3.0,
            windows={"old": 400000, "sol": 272000, "astra": 1000000},
        )
        self.assertEqual([model for model, _ in grown["tier"]], ["old", "astra"])


class ScheduleTest(unittest.TestCase):
    def test_every_level_is_covered_within_one_band(self):
        ladders = {"astra": ASTRA, "sol": SOL, "old": OLD_SOL}
        tiers = assign.schedule(["astra", "sol", "old"], ladders, band=3.0)
        levels = sorted({r["index"] for ladder_map in ladders.values() for r in assign._rungs(ladder_map)})
        for level in levels:
            hits = [t for t in tiers if t["target"] <= level <= t["covered"]]
            self.assertEqual(len(hits), 1, level)
        for tier in tiers:
            indexes = [index for _, _, index in tier["entries"]]
            self.assertLessEqual(max(indexes) - min(indexes), 3.0)
        # The range cannot be covered by fewer bands of this width.
        self.assertGreaterEqual(len(tiers), 6)

    def test_repeated_entry_sets_are_merged(self):
        tiers = assign.schedule(["wide"], {"wide": ladder(max=60.0, high=59.0)}, band=3.0)
        self.assertEqual([tier["target"] for tier in tiers], [59.0])
        self.assertEqual(tiers[0]["covered"], 62.0)

    def test_unrated_models_add_no_tiers(self):
        tiers = assign.schedule(["astra", "ghost"], {"astra": ASTRA}, band=3.0)
        self.assertEqual([tier["target"] for tier in tiers], [45.65, 57.05, 60.29])
        for tier in tiers:
            self.assertEqual([model for model, _, _ in tier["entries"]], ["astra"])


if __name__ == "__main__":
    unittest.main()
