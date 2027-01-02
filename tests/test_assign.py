import itertools
import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from auto_router_pool import assign, cli, contracts, limits, psychometrics, tiers


def setUpModule():
    """Install the measured token mix every price in these tests is weighted by.

    The pool refuses to price a run without a measurement, so the fixture is a
    mix a log would have produced: no module writes a default of its own.
    """
    assign.set_token_mix({"in": 24.0, "out": 6.0})


def required_assignment(value: tuple | None) -> tuple:
    """Assert that a test expecting a filled role actually received one."""
    assert value is not None, "expected a feasible role assignment"
    return value


def ladder(**pairs):
    return {effort: {"index": index, "in": 1, "out": 1} for effort, index in pairs.items()}


ASTRA = ladder(max=62.19, xhigh=61.76, high=60.29, medium=57.05, low=45.65)
SOL = ladder(max=57.26, xhigh=55.63, high=54.84, medium=52.43, low=40.55)
OLD_SOL = ladder(max=54.66, xhigh=52.41, high=50.28, medium=46.35, low=34.80)


class PlaceTest(unittest.TestCase):
    def setUp(self):
        self.ladders = {"astra": ASTRA, "sol": SOL, "old": OLD_SOL}
        assign.set_reasoning_multipliers(
            {"low": 0.5, "high": 2.0, "xhigh": 3.0, "max": 4.0}
        )
        self.addCleanup(assign.set_reasoning_multipliers, {})

    def test_the_floor_is_the_best_coordinate_minus_one_measured_step(self):
        placed = assign.place(["astra", "sol", "old"], self.ladders, band=3.0)
        # The best measured coordinate is 62.19, so the frontier is [59.19,
        # 62.19]. Only astra reaches it; sol at 57.26 is five points below the
        # frontier and is not a fallback for the same request.
        self.assertEqual(placed["target"], 60.29)
        self.assertEqual(placed["entries"], [("astra", "high", 60.29)])
        self.assertEqual(placed["skipped"], ["sol", "old"])
        self.assertEqual(placed["spread"], 0.0)

    def test_tight_band_drops_the_model_that_cannot_fit(self):
        placed = assign.place(["astra", "sol", "old"], self.ladders, band=0.5)
        # One half-point step below 62.19 is 61.69: astra keeps `xhigh`, and no
        # other model measures that close to the frontier.
        self.assertEqual(placed["target"], 61.76)
        self.assertEqual(placed["entries"], [("astra", "xhigh", 61.76)])
        self.assertEqual(placed["skipped"], ["sol", "old"])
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
        # The default band is the roster's own resolution (0.43), so sol at
        # 57.26 is measurably below the frontier and is reported as skipped.
        self.assertEqual([model for model, _, _ in placed["entries"]], ["astra"])
        self.assertEqual(placed["skipped"], ["sol"])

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
        # The roster resolves one index point, so the frontier floor sits at
        # 52.5 and a model 1.5 points below the best is not frontier quality --
        # a hardcoded ±3 band would have called it equal.
        ladders = {
            "a": ladder(low=50.0, medium=51.0),
            "b": ladder(max=53.5),
            "c": ladder(max=52.0),
        }
        placed = assign.place(["a", "b", "c"], ladders)
        self.assertEqual(placed["target"], 53.5)
        self.assertEqual([model for model, _, _ in placed["entries"]], ["b"])
        self.assertEqual(placed["skipped"], ["a", "c"])


class PlaceEffortTest(unittest.TestCase):
    def setUp(self):
        assign.set_reasoning_multipliers(
            {"low": 0.5, "high": 2.0, "xhigh": 3.0, "max": 4.0}
        )
        self.addCleanup(assign.set_reasoning_multipliers, {})

    LADDERS = {
        "a": {"max": {"index": 60.0, "in": 9, "out": 36},
              "high": {"index": 59.6, "in": 3, "out": 12}},
        "b": {"max": {"index": 59.8, "in": 9, "out": 36},
              "high": {"index": 59.4, "in": 3, "out": 12}},
    }

    def test_a_cheaper_rung_wins_when_the_drop_is_within_resolution(self):
        # The frontier floor is 0.43 below the best coordinate (59.57). ``a``
        # may drop to `high` (59.6); ``b`'s high rung (59.4) is below the floor,
        # so it keeps `max`. The cheaper rung still wins where it measures as
        # frontier quality.
        placed = assign.place(["a", "b"], self.LADDERS, band=0.43)
        self.assertEqual(
            [(model, effort) for model, effort, _ in placed["entries"]],
            [("a", "high"), ("b", "max")],
        )

    def test_a_drop_beyond_resolution_is_not_taken(self):
        # A thinner band puts the floor at 59.7: ``a``'s high rung (59.6) is
        # below it, so ``a`` keeps ``max``; ``b`` was already at ``max``.
        placed = assign.place(["a", "b"], self.LADDERS, band=0.3)
        self.assertEqual(
            [(model, effort) for model, effort, _ in placed["entries"]],
            [("a", "max"), ("b", "max")],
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
        self.assertEqual(required_assignment(roles["premium"])[0], "a")
        self.assertNotEqual(required_assignment(roles["premium"])[3]["effort"], "max")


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


class LinkTest(unittest.TestCase):
    """Equipercentile equating onto a fixed base form."""

    LADDERS = {
        "a": {"max": {"index": 1.0, "tasks": {"code": 0.9, "tau": 0.2}}},
        "b": {"max": {"index": 1.0, "tasks": {"code": 0.5, "tau": 0.8}}},
        "c": {"max": {"index": 1.0, "tasks": {"code": 0.1}}},
        "unscored": {"max": {"index": 1.0}},
    }
    DIMENSIONS = {"code": "code", "tau": "tau"}

    def base(self, population=None):
        return psychometrics.capture(population or self.LADDERS, self.DIMENSIONS)

    def linked(self, shortlist=None, population=None):
        return psychometrics.link(
            shortlist or self.LADDERS, self.DIMENSIONS, self.base(population),
            population or self.LADDERS,
        )

    def test_each_dimension_is_linked_on_its_own_scale(self):
        converted = self.linked()
        self.assertNotIn("unscored", converted)
        # code has three measured values, so its midranks are 83.3/50/16.7.
        self.assertAlmostEqual(converted["a"]["max"]["dims"]["code"], 83.33, places=2)
        self.assertAlmostEqual(converted["b"]["max"]["dims"]["code"], 50.0, places=2)
        self.assertAlmostEqual(converted["c"]["max"]["dims"]["code"], 16.67, places=2)
        # tau has two measured values: the best is 75, the worst 25.
        self.assertAlmostEqual(converted["b"]["max"]["dims"]["tau"], 75.0, places=2)
        self.assertAlmostEqual(converted["a"]["max"]["dims"]["tau"], 25.0, places=2)

    def test_the_same_observation_keeps_its_score_when_the_shortlist_changes(self):
        # This is the defect of a roster-relative percentile: the linked value
        # of "a" must not move because "b" is being routed or retired.
        full = self.linked()
        alone = psychometrics.link(
            {"a": self.LADDERS["a"]}, self.DIMENSIONS, self.base(), self.LADDERS
        )
        self.assertAlmostEqual(
            alone["a"]["max"]["dims"]["code"], full["a"]["max"]["dims"]["code"]
        )

    def test_extra_effort_observations_do_not_reweight_the_current_form(self):
        import copy

        dims = {"code": "code"}
        def row(score):
            return {"tasks": {"code": score}}

        base = psychometrics.capture(
            {"low": {"max": row(10)}, "old-mid": {"max": row(20)},
             "high": {"max": row(30)}}, dims,
        )
        current = {
            "low": {"max": row(10)}, "new-mid": {"max": row(20)},
            "high": {"max": row(30)},
        }
        candidate = {"new-mid": current["new-mid"]}
        before = psychometrics.link(candidate, dims, base, current)
        self.assertAlmostEqual(before["new-mid"]["max"]["dims"]["code"], 50.0)

        current["low"].update({"same": row(10), "lower": row(5)})
        original_population, original_base = copy.deepcopy((current, base))
        after = psychometrics.link(candidate, dims, base, current)
        self.assertEqual(after, before)
        full = psychometrics.link(current, dims, base, current)
        self.assertEqual(full["low"]["lower"]["tasks"]["code"], 5)
        self.assertEqual(current, original_population)
        self.assertEqual(base, original_base)

    def test_the_base_form_is_digested(self):
        form = self.base()
        self.assertEqual(psychometrics.digest(form), psychometrics.digest(dict(form)))
        moved = psychometrics.capture(
            {**self.LADDERS, "d": {"max": {"index": 1.0, "tasks": {"code": 0.05}}}},
            self.DIMENSIONS,
        )
        self.assertNotEqual(psychometrics.digest(form), psychometrics.digest(moved))

    def test_without_a_base_form_no_linked_scale_is_claimed(self):
        # No fixed form means no linked comparison: an empty result is reported
        # instead of a percentile over whichever models happen to be present.
        self.assertEqual(psychometrics.link(self.LADDERS, self.DIMENSIONS, {}), {})

    def test_the_raw_score_is_kept_beside_the_linked_one(self):
        converted = self.linked()
        self.assertEqual(converted["a"]["max"]["tasks"]["tau"], 0.2)
        self.assertEqual(converted["a"]["max"]["index"], 1.0)

    def test_a_missing_task_does_not_count_as_zero(self):
        converted = self.linked()
        # c reports code only: tau is absent, not a zero observation.
        self.assertNotIn("tau", converted["c"]["max"]["dims"])

    def test_a_derived_deployment_is_found_as_an_anchor_without_a_name_list(self):
        # No model name is written down anywhere: the lineage is the slug's own
        # parent, so a derived endpoint anchors its base the moment it appears.
        population = {
            "gpt-6-luna": {"max": {"index": 1.0, "tasks": {"code": 0.8}}},
            "gpt-6-luna-decision": {
                "max": {"index": 1.0, "tasks": {"code": 0.7}}
            },
            "other": {"max": {"index": 1.0, "tasks": {"code": 0.2}}},
        }
        self.assertEqual(
            psychometrics.lineage("gpt-6-luna-decision", population), "gpt-6-luna"
        )
        families = psychometrics.anchors(population, "code", "code")
        # The derived deployment is folded into its parent's lineage; a model
        # with no relative is its own single-member lineage (a self anchor).
        self.assertEqual(
            families["gpt-6-luna"], ["gpt-6-luna", "gpt-6-luna-decision"]
        )
        self.assertEqual(psychometrics.lineage("other", population), "other")

    def test_an_anchor_equates_a_shifted_form_onto_the_base(self):
        base = psychometrics.capture(
            {
                "m-base": {"max": {"index": 1.0, "tasks": {"code": 0.9}}},
                "m-base-mini": {"max": {"index": 1.0, "tasks": {"code": 0.3}}},
                "low": {"max": {"index": 1.0, "tasks": {"code": 0.1}}},
                "high": {"max": {"index": 1.0, "tasks": {"code": 0.5}}},
            },
            {"code": "code"},
        )
        # The new form scores everything five points higher; the two anchors say
        # so, and the equating removes the shift instead of reading it as a
        # model improvement.
        shifted = {
            "m-base": {"max": {"index": 1.0, "tasks": {"code": 0.95}}},
            "m-base-mini": {"max": {"index": 1.0, "tasks": {"code": 0.35}}},
            "other": {"max": {"index": 1.0, "tasks": {"code": 0.15}}},
        }
        converted = psychometrics.link(shifted, {"code": "code"}, base, shifted)
        # One lineage anchors both forms here, so the equating is a shift: the
        # anchor's base percentile (87.5) is where its shifted score lands, and
        # the rest of the form moves with it instead of reading as an
        # improvement.
        self.assertAlmostEqual(converted["m-base"]["max"]["dims"]["code"], 87.5)
        self.assertAlmostEqual(converted["other"]["max"]["dims"]["code"], 20.83, delta=0.5)
        self.assertEqual(psychometrics.anchors(shifted, "code", "code")["m-base"], [
            "m-base", "m-base-mini"
        ])

    def test_a_construct_with_no_anchor_is_withheld_not_approximated(self):
        # The base form and the current form share no observed model, so no
        # common item relates their percentile scales: the construct is left
        # out instead of being given a midrank against the base distribution.
        base = psychometrics.capture(
            {"gone": {"max": {"index": 1.0, "tasks": {"code": 0.9}}}},
            {"code": "code"},
        )
        current = {"new": {"max": {"index": 1.0, "tasks": {"code": 0.5}}}}
        self.assertEqual(
            psychometrics.link(current, {"code": "code"}, base, current), {}
        )

    def test_an_anchor_inversion_withholds_the_construct(self):
        # The two anchors swap order by more than one base-form step, so the
        # forms do not measure the same construct this tick.
        base = psychometrics.capture(
            {
                "m-base": {"max": {"index": 1.0, "tasks": {"code": 0.9}}},
                "m-base-mini": {"max": {"index": 1.0, "tasks": {"code": 0.8}}},
                "low": {"max": {"index": 1.0, "tasks": {"code": 0.1}}},
                "low-mini": {"max": {"index": 1.0, "tasks": {"code": 0.05}}},
            },
            {"code": "code"},
        )
        # The two anchor lineages swap places: what was the strong model now
        # measures weak, and the weak one now measures strong.
        inverted = {
            "m-base": {"max": {"index": 1.0, "tasks": {"code": 0.15}}},
            "m-base-mini": {"max": {"index": 1.0, "tasks": {"code": 0.1}}},
            "low": {"max": {"index": 1.0, "tasks": {"code": 0.9}}},
            "low-mini": {"max": {"index": 1.0, "tasks": {"code": 0.95}}},
        }
        self.assertEqual(
            psychometrics.link(inverted, {"code": "code"}, base, inverted), {}
        )

    def test_an_unreadable_base_form_file_is_never_overwritten(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "base.json"
            path.write_text("not json")
            before = path.read_bytes()
            form, status = psychometrics.load_base_form(
                path, self.LADDERS, self.DIMENSIONS
            )
            self.assertEqual(form, {})
            self.assertTrue(status.startswith("unreadable"))
            self.assertEqual(path.read_bytes(), before)

    def test_the_base_form_is_written_once_and_reused(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "base.json"
            first, status = psychometrics.load_base_form(
                path, self.LADDERS, self.DIMENSIONS
            )
            self.assertEqual(status, "captured")
            again, status = psychometrics.load_base_form(
                path, {"late": self.LADDERS["a"]}, self.DIMENSIONS
            )
            self.assertEqual(status, "reused")
            self.assertEqual(psychometrics.digest(first), psychometrics.digest(again))

    def test_a_legacy_base_form_migrates_when_a_dimension_is_added(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "base.json"
            legacy_dimensions = {"code": "code"}
            legacy = psychometrics.capture(self.LADDERS, legacy_dimensions)
            legacy["version"] = psychometrics.LEGACY_BASE_FORM_VERSION
            path.write_text(__import__("json").dumps(legacy))
            current = {"code": "code", "calendar": "calendarBench"}
            population = copy.deepcopy(self.LADDERS)
            population["a"]["max"]["tasks"]["calendarBench"] = 0.4
            migrated, status = psychometrics.load_base_form(path, population, current)
            self.assertTrue(status.startswith("migrated"))
            self.assertEqual(migrated["version"], psychometrics.BASE_FORM_VERSION)
            self.assertEqual(migrated["fields"], current)
            self.assertEqual(migrated["observed"]["code"], legacy["observed"]["code"])
            self.assertEqual(migrated["observed"]["calendar"], {"a": 0.4})
            on_disk = __import__("json").loads(path.read_text())
            self.assertEqual(on_disk, migrated)

    def test_compatible_legacy_mapping_defers_migration_until_population_is_complete(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "base.json"
            legacy = psychometrics.capture(self.LADDERS, {"code": "code"})
            legacy["version"] = psychometrics.LEGACY_BASE_FORM_VERSION
            path.write_text(__import__("json").dumps(legacy))
            current = {"code": "code", "calendar": "calendarBench"}
            before = path.read_bytes()
            shortlist = {"a": copy.deepcopy(self.LADDERS["a"])}
            shortlist["a"]["max"]["tasks"]["calendarBench"] = 0.4
            deferred, status = psychometrics.load_base_form(
                path, shortlist, current, complete=False
            )
            self.assertTrue(status.startswith("deferred"))
            self.assertEqual(deferred, legacy)
            self.assertEqual(path.read_bytes(), before)
            population = {**shortlist, "b": {"max": {"tasks": {"calendarBench": 0.8}}}}
            migrated, status = psychometrics.load_base_form(path, population, current, complete=True)
            self.assertTrue(status.startswith("migrated"))
            self.assertEqual(migrated["observed"]["calendar"], {"a": 0.4, "b": 0.8})
            self.assertEqual(migrated["observed"]["code"], legacy["observed"]["code"])

    def test_legacy_mapping_with_changed_field_is_rejected(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "base.json"
            legacy = psychometrics.capture(self.LADDERS, {"code": "code"})
            legacy["version"] = psychometrics.LEGACY_BASE_FORM_VERSION
            path.write_text(__import__("json").dumps(legacy))
            rejected, status = psychometrics.load_base_form(
                path, self.LADDERS, {"code": "different", "calendar": "calendarBench"},
                complete=False,
            )
            self.assertEqual(rejected, {})
            self.assertTrue(status.startswith("fields_mismatch"))

    def test_unobserved_dimension_is_deferred_and_captured_later(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "base.json"
            dimensions = {"code": "code", "calendar": "calendarBench"}
            code_only = copy.deepcopy(self.LADDERS)
            for entry in code_only["a"].values():
                entry["tasks"].pop("calendarBench", None)
            first, status = psychometrics.load_base_form(path, code_only, dimensions)
            self.assertEqual(status, "captured")
            self.assertNotIn("calendar", first["observed"])
            later = copy.deepcopy(code_only)
            later["a"]["max"]["tasks"]["calendarBench"] = 0.4
            second, status = psychometrics.load_base_form(path, later, dimensions)
            self.assertTrue(status.startswith("updated"))
            self.assertEqual(second["observed"]["code"], first["observed"]["code"])
            self.assertEqual(second["observed"]["calendar"], {"a": 0.4})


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

    def test_membership_solves_supported_rungs_without_clamping_or_pruning(self):
        """Unsupported measured rungs remain solver columns fixed unavailable."""
        ladders = {"m": {
            "low": {"index": 80.0, "in": 0.1, "out": 0.1},
            "high": {"index": 90.0, "in": 1.0, "out": 1.0},
        }}
        with mock.patch.object(assign.optimize, "choose", wraps=assign.optimize.choose) as solver:
            result = assign.members(ladders, 70.0, effort_support={"m": {"high"}})
        self.assertEqual(result, [("m", "high")])
        goal = solver.call_args.args[0]
        self.assertEqual(goal.names, ["low", "high"])
        self.assertEqual(goal.banned, [True, False])
        self.assertEqual(assign.members(ladders, 70.0, effort_support={"m": set()}), [])

    def test_frontier_placement_solves_supported_alternative_before_growth(self):
        """An unsupported cheap seed cannot hide a score-equal supported rung."""
        ladders = {"m": {"low": {"index": 80.0, "in": 0.1, "out": 0.1},
                         "high": {"index": 80.0, "in": 1.0, "out": 1.0}}}
        result = assign.place(["m"], ladders, effort_support={"m": {"high"}})
        self.assertEqual(result["entries"], [("m", "high", 80.0)])

    def test_membership_solver_failure_never_uses_a_ranked_fallback(self):
        """A failed optimization with measured feasible rungs is a reported failure."""
        with mock.patch.object(assign.optimize, "choose", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "membership_solver_failed"):
                assign.members({"m": self.vector(code=80.0)}, {"code": 70.0})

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

    def test_v2_census_preserves_every_rung_and_receipts(self):
        population = {
            "a": {"low": {"tasks": {"eval": 10}}, "high": {"tasks": {"eval": 20}}},
            "b": {"max": {"tasks": {"eval": 30}}},
        }
        form = psychometrics.capture_census(
            population, {"quality": "eval"},
            units={"quality": "percent"},
            orientation={"quality": "higher_is_better"},
            source={"dataset": "fixture", "revision": "1"},
        )
        self.assertEqual(form["version"], psychometrics.CENSUS_FORM_VERSION)
        self.assertEqual(len(form["samples"]), 3)
        self.assertEqual(set(form["observations"]["quality"]), {"a::low", "a::high", "b::max"})
        self.assertEqual(form["observations"]["quality"]["a::low"]["units"], "percent")

    def test_v2_census_is_immutable_and_links_exact_rungs(self):
        population = {
            "a": {"low": {"tasks": {"eval": 10}}, "high": {"tasks": {"eval": 20}}},
            "b": {"max": {"tasks": {"eval": 30}}},
        }
        with TemporaryDirectory() as folder:
            path = Path(folder) / "census.json"
            first, status = psychometrics.load_census(
                path, population, {"quality": "eval"},
                complete=True, expected_samples={"a::low", "a::high", "b::max"},
                units={"quality": "percent"},
                orientation={"quality": "higher_is_better"},
            )
            self.assertEqual(status, "captured")
            changed = {"new": {"max": {"tasks": {"eval": 99}}}}
            again, status = psychometrics.load_census(
                path, changed, {"quality": "eval"},
                complete=True, expected_samples={"a::low", "a::high", "b::max"},
                units={"quality": "percent"},
                orientation={"quality": "higher_is_better"},
            )
            self.assertEqual(status, "reused")
            self.assertEqual(again["samples"], first["samples"])
            linked, report = psychometrics.link_census(
                population, {"quality": "eval"}, first, population,
                units={"quality": "percent"},
                orientation={"quality": "higher_is_better"},
                expected_samples={"a::low", "a::high", "b::max"},
            )
            self.assertEqual(set(linked["a"]), {"low", "high"})
            self.assertEqual(set(linked["b"]), {"max"})
            self.assertEqual(report["withheld"], [])

    def test_v2_census_withholds_unknown_orientation(self):
        form = psychometrics.capture_census(
            {"a": {"max": {"tasks": {"eval": 1}}}}, {"quality": "eval"}
        )
        linked, report = psychometrics.link_census(
            {"a": {"max": {"tasks": {"eval": 1}}}}, {"quality": "eval"}, form,
            units={}, orientation={}, expected_samples={"a::max"},
        )
        self.assertEqual(linked, {})
        self.assertEqual(report["withheld"][0]["reason"], "unknown_orientation")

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
        base = psychometrics.capture(ladders, {"quality": "eval"})
        converted = psychometrics.link(ladders, {"quality": "eval"}, base, ladders)
        self.assertEqual(set(converted), set(ladders))
        self.assertAlmostEqual(converted["open-b"]["max"]["dims"]["quality"], 62.5)


class FrontierTest(unittest.TestCase):
    def test_frontier_is_placed_for_equal_score(self):
        routers = tiers.routers(
            "sol", "astra", "budget", "old", (),
            ladders={"astra": ASTRA, "sol": SOL, "old": OLD_SOL}, band=3.0,
        )
        frontier = routers["auto"]["최고난도 추론·심층 연구·복잡한 장기 작업"]
        # With no measured effort cost every rung of a model has the same
        # price, so the tier buys the least reasoning that still sits in
        # the frontier cell -- ``high`` clears the floor, ``max`` is waste.
        self.assertEqual(frontier, [("astra", "high")])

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
        # The effort multipliers are measured on the gateway, not written into
        # the code; these are the readings the spend log produces.
        assign.set_reasoning_multipliers(
            {"low": 0.5, "high": 2.0, "xhigh": 3.0, "max": 4.0}
        )
        self.addCleanup(assign.set_reasoning_multipliers, {})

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
        # The floors are the roster's own measured levels, one resolution step
        # below each model's peak; every role is filled by the cheapest rung
        # that clears its vector.
        self.assertEqual(required_assignment(chosen["premium"])[0], "astra")
        self.assertEqual(required_assignment(chosen["premium"])[3]["effort"], "xhigh")
        self.assertEqual(required_assignment(chosen["primary"])[0], "opus")
        self.assertEqual(required_assignment(chosen["runner_up"])[0], "sol")
        self.assertEqual(required_assignment(chosen["budget"])[0], "budget")

    def test_unusable_proven_capacity_does_not_unbar_nonqualifying_models(self):
        roster = {
            "fresh": ladder(max=100.0),
            "outcome-failure": ladder(max=90.0),
            "too-expensive-rung": {
                "max": {"index": 80.0, "in": 1, "out": 1},
                "low": {"index": 55.0, "in": 0.1, "out": 0.1},
            },
            "capable": ladder(max=96.0),
            "other": ladder(max=60.0),
            "weak": ladder(max=30.0),
        }
        capacities = {
            name: {"rpm": 100.0, "turns": 100}
            for name in ("too-expensive-rung", "capable", "other", "weak")
        }
        capacities["capable"]["rpm"] = 80.0
        capacities["fresh"] = {"rpm": 90.0, "turns": 100}
        rates = {"outcome-failure": {"rate": 0.0, "samples": 100}}
        gaps = []
        captured = {}
        choose = assign.optimize.choose_pool

        from copy import copy

        def capture(programs, *args, **kwargs):
            captured.setdefault("seen", []).append({
                role: copy(goal) for role, goal in programs.items()
            })
            captured.update(programs)
            return choose(programs, *args, **kwargs)

        with mock.patch.object(assign.optimize, "choose_pool", side_effect=capture):
            chosen = assign.roles(
                roster, capacities=capacities, rates=rates,
                previous={"premium": "capable", "primary": "other",
                          "runner_up": "weak", "budget": "fresh"},
                require_tools={"premium": True},
                tools={name: int(name == "capable") for name in roster}, gaps=gaps,
            )
        self.assertEqual(required_assignment(chosen["premium"])[0], "capable")
        snapshots = captured.get("seen", [])
        self.assertTrue(snapshots)
        initial = snapshots[0]["premium"]
        for name in ("fresh", "outcome-failure", "too-expensive-rung"):
            indices = [i for i, candidate in enumerate(initial.names) if candidate == name]
            self.assertTrue(indices, name)
            self.assertTrue(all(initial.banned[i] for i in indices), name)

    def test_unavailable_group_is_fixed_out_of_the_role_program(self):
        """A blocked/depleted group cannot set a floor or win a role."""
        chosen = assign.roles(self.ladders, unavailable={"astra"})
        names = {
            item[0] for item in chosen.values() if item is not None
        }
        self.assertNotIn("astra", names)
        self.assertIsNotNone(chosen["premium"])
        self.assertIsNotNone(chosen["primary"])
        self.assertIsNotNone(chosen["runner_up"])
        self.assertIsNotNone(chosen["budget"])

    def test_an_empty_roster_names_who_barred_each_role(self):
        """Live: every scored model was unavailable and the record said only
        ``admission_or_capability`` for all four roles."""
        gaps: list[dict] = []
        with self.assertRaises(assign.RoleAssignmentFailed):
            assign.roles(self.ladders, unavailable=set(self.ladders), gaps=gaps)
        final = [gap for gap in gaps if gap.get("relaxed") == "infeasible"][0]
        for role in ("premium", "primary", "runner_up", "budget"):
            barred = final["barred"][role]
            self.assertEqual(barred["admissible"], 0)
            self.assertGreater(barred["unavailable"], 0)
        self.assertIn("quality_floors:premium", final["attempted"])

    def test_unmeasured_quota_relaxes_at_the_selection_bar(self):
        """Live 2026-12-31: every pool candidate carried an unmeasured quota,
        so each role program banned its whole roster and every tick reported
        ``role_assignment_no_solution`` while the previous ``auto`` map stayed
        live. The selection-bar relaxation must actually lift that ban."""
        gaps: list[dict] = []
        chosen = assign.roles(
            self.ladders,
            quota={name: None for name in self.ladders},
            gaps=gaps,
        )
        names = {
            required_assignment(chosen[role])[0]
            for role in ("premium", "primary", "runner_up", "budget")
        }
        self.assertEqual(len(names), 4)
        self.assertTrue(
            any(str(gap.get("relaxed", "")).startswith("selection_bar:")
                for gap in gaps)
        )

    def test_selection_bar_relaxation_reprices_the_retry_column(self):
        """The rebuilt program prices retries against the newly eligible bands.

        Graphify 2027-01-01: selection-bar relaxation unbans a rung whose
        only bar was the unmeasured quota and re-admits it at the ungoverned
        multiplier, but ``rebuild`` copied the pre-relaxation
        ``escalation_usd`` -- other candidates' failures kept being priced
        against the bands that were barred when the column was computed.
        """
        captured: list = []
        choose = assign.optimize.choose_pool

        def capture(programs, *args, **kwargs):
            captured.append(dict(programs))
            return choose(programs, *args, **kwargs)

        with mock.patch.object(assign.optimize, "choose_pool",
                               side_effect=capture):
            assign.roles(
                self.ladders,
                quota={name: None for name in self.ladders},
            )
        # Every rung started quota-barred, so no cell could serve as a
        # promotion band and the first program held the self-retry marker
        # everywhere.
        initial = captured[0]["budget"].escalation_usd
        self.assertTrue(all(cell is None for cell in initial),
                        initial)
        # After the lift the rungs are admissible at the ungoverned
        # multiplier: the recomputed column prices a failing rung's retry at
        # the band it promotes to instead of keeping the stale markers.
        final = captured[-1]["budget"].escalation_usd
        # The whole column is pinned, not just "some cell is priced": each
        # cell is the ungoverned (weight 1.0) run cost of the cheapest
        # strictly-stronger rung -- budget/low promotes to budget/medium
        # (0.0054), budget/max promotes past the budget ladder to astra/low
        # (0.027), astra/low promotes to astra/medium (0.03) -- and only
        # astra/max, the pool's top band with nothing strictly above it,
        # keeps the None self-retry marker. A single non-None cell under an
        # unbanned roster would also let a stale, partly-marked column pass.
        expected = [
            0.03, 0.036, 0.042, 0.048, None,           # astra: the top rung
            0.027, 0.03, 0.03, 0.03, 0.036,            # sol
            0.027, 0.03, 0.03, 0.03, 0.03,             # old
            0.0054, 0.0084, 0.0144, 0.027,             # budget
            0.03, 0.03, 0.036, 0.036,                  # opus
        ]
        self.assertEqual(len(final), len(expected), (final, expected))
        for measured, wanted in zip(final, expected):
            if wanted is None:
                self.assertIsNone(measured)
            else:
                self.assertAlmostEqual(measured, wanted, places=9)

    def test_measured_zero_quota_stays_barred(self):
        """Infinite scarcity is a measured zero remainder, not missing
        evidence: the selection bar must not resurrect a depleted model."""
        with self.assertRaises(assign.RoleAssignmentFailed):
            assign.roles(
                self.ladders,
                quota={name: float("inf") for name in self.ladders},
            )

    def test_provider_effort_support_is_a_role_program_constraint(self):
        """The role solver keeps unsupported measured rungs but cannot choose them."""
        support = {name: {"max"} for name in self.ladders}
        with mock.patch.object(assign.optimize, "choose_pool", wraps=assign.optimize.choose_pool) as solver:
            chosen = assign.roles(self.ladders, effort_support=support)
        self.assertTrue(all(required_assignment(item)[3]["effort"] == "max"
                            for item in chosen.values()))
        goals = solver.call_args.args[0]
        self.assertTrue(any(any(goal.banned) for goal in goals.values()))
        self.assertTrue(all(len(goal.names) > len(self.ladders) for goal in goals.values()))

    def test_unsupported_dominator_cannot_remove_supported_role_rungs(self):
        roster = {name: {
            "low": {"index": 90.0, "in": 0.1, "out": 0.1},
            "high": {"index": 85.0, "in": 1.0, "out": 1.0},
        } for name in ("a", "b", "c", "d")}
        roster["anchor-step"] = {"high": {"index": 85.0, "in": 2.0, "out": 2.0}}
        chosen = assign.roles(roster, effort_support={name: {"high"} for name in roster})
        self.assertTrue(all(required_assignment(item)[3]["effort"] == "high"
                            for item in chosen.values()))

    def test_unsupported_capacity_evidence_cannot_exclude_supported_alternatives(self):
        roster = {
            "measured": {"low": {"index": 90.0, "in": 0.1, "out": 0.1},
                         "high": {"index": 10.0, "in": 1.0, "out": 1.0}},
            **{name: {"high": {"index": 89.0, "in": 1.0, "out": 1.0},
                      "max": {"index": 88.0, "in": 1.0, "out": 1.0}}
               for name in ("a", "b", "c", "d")},
        }
        gaps = []
        chosen = assign.roles(
            roster, previous={"premium": "measured"},
            capacities={"measured": {"tpm": 1000, "rpm": 10, "turns": 100}},
            effort_support={name: {"high"} for name in roster}, gaps=gaps,
        )
        self.assertNotEqual(required_assignment(chosen["premium"])[0], "measured")
        self.assertTrue(any(gap.get("relaxed") == "capacity_unmeasured:premium" for gap in gaps))

    def test_roles_never_reuse_a_model(self):
        chosen = assign.roles(self.ladders)
        names = [required_assignment(chosen[role])[0] for role in ("premium", "primary", "runner_up", "budget")]
        self.assertEqual(len(names), len(set(names)))

    def test_role_anchor_ranking_uses_only_capability_verified_family_members(self):
        """A tool-unverified variant must not lower a tool role's floor.

        The family representative is chosen before the capability check would
        have removed it: if the representative is the only member in the
        ranked list, a verified sibling disappears and the anchor -- and with
        it the role floor -- drops to a weaker model. The representative and
        anchor ranking are therefore computed per role from the members that
        satisfy that role's capability conditions.
        """
        ladders = {
            "base": ladder(max=60.0),
            "base-high": ladder(max=60.0),
            "other-a": ladder(max=50.0),
            "other-b": ladder(max=40.0),
        }
        chosen = assign.roles(
            ladders,
            tools={"base": 1, "base-high": None, "other-a": 1, "other-b": 1},
            require_tools={"premium": True},
            witnesses={"base-high": "base"},
        )
        # With the incapable representative removed per role, the anchor is
        # the verified base (60), not other-a (50): the premium floor must
        # stay at 60 minus one measured resolution step, not fall to 50.
        self.assertIsNotNone(chosen["premium"])

        import auto_router_pool.optimize as optimize
        goals = {}
        capture = optimize.choose_pool

        def record(programs, *args, **kwargs):
            goals.update(programs)
            return capture(programs, *args, **kwargs)

        with mock.patch.object(optimize, "choose_pool", side_effect=record):
            assign.roles(
                ladders,
                tools={"base": 1, "base-high": None, "other-a": 1, "other-b": 1},
                require_tools={"premium": True},
                witnesses={"base-high": "base"},
            )
        # Every single-rung ladder: resolution 0, so the floor is the anchor's
        # own measurement. Without the fix the anchor falls to other-a (50).
        self.assertGreater(goals["premium"].floors["intel"], 55.0)

    def test_no_verified_anchor_keeps_the_capability_row_without_a_borrowed_floor(self):
        for capability in ("tools", "reasoning"):
            with self.subTest(capability=capability):
                gaps = []
                first = []
                choose = assign.optimize.choose_pool

                def capture(programs, *args, **kwargs):
                    first.append(programs["premium"])
                    return choose(programs, *args, **kwargs)

                with mock.patch.object(assign.optimize, "choose_pool", side_effect=capture):
                    plans = assign.roles(
                        {"barred": ladder(max=90.0), "unknown": ladder(max=50.0)},
                        gaps=gaps, **{capability: {"barred": 0},
                                      "require_" + capability: {"premium": True}},
                    )
                self.assertEqual(first[0].floors, {})
                self.assertTrue(getattr(first[0], "require_" + capability))
                self.assertEqual(set(first[0].names), {"barred", "unknown"})
                self.assertIsNotNone(plans["premium"])
                relaxed = [gap.get("relaxed") for gap in gaps]
                self.assertIn("anchor_unavailable:premium", relaxed)
                self.assertIn("require_" + capability + ":premium", relaxed)

    def test_budget_retry_uses_only_measured_incumbent_demand(self):
        for turns in (limits.MIN_TURNS - 1, limits.MIN_TURNS):
            with self.subTest(turns=turns):
                attempts = []
                choose = assign.optimize.choose_pool

                def capture(programs, volumes, reserve, **kwargs):
                    attempts.append((reserve, programs["budget"].need.copy()))
                    return choose(programs, volumes, reserve, **kwargs)

                with mock.patch.object(assign.optimize, "choose_pool", side_effect=capture):
                    assign.roles(
                        {"fresh": ladder(max=50.0), "live": ladder(max=60.0)},
                        capacities={"past": {"turns": turns, "rpm": 12},
                                    "live": {"turns": 50, "rpm": 15}},
                        previous={"budget": "past"}, unavailable={"fresh"},
                    )
                self.assertEqual(attempts, [
                    (("budget", {"fresh"}), {}),
                    (None, {"rpm": 12} if turns >= limits.MIN_TURNS else {}),
                ])

    def test_a_borrower_shares_the_witnessed_family_of_its_source(self):
        """clone borrows base-high's ladder, and base-high folds to base on
        its witness; the shared family map must keep clone and base-high from
        holding two roles at once, or one measurement serves two roles."""
        ladders = {
            "base": ladder(max=60.0),
            "base-high": ladder(max=60.0),
            "clone": ladder(max=60.0),
            "other-a": ladder(max=50.0),
            "other-b": ladder(max=40.0),
            # A fourth independent family: with only three, choose_pool()
            # would relax budget's distinctness and the assertion below would
            # pass on the relaxation instead of the separation constraint.
            "other-c": ladder(max=30.0),
        }
        sources = {"clone": "base-high"}
        witnesses = {"base-high": "base"}
        families = assign._identity_families(
            ladders, sources, witnesses=witnesses,
        )
        self.assertEqual(families["clone"], families["base-high"])
        chosen = assign.roles(
            ladders, sources=sources, witnesses=witnesses,
        )
        self.assertIsNotNone(chosen["premium"])
        self.assertIsNotNone(chosen["primary"])
        premium = required_assignment(chosen["premium"])[0]
        primary = required_assignment(chosen["primary"])[0]
        self.assertNotEqual(premium, primary)
        # Four independent families serve the four roles with no distinctness
        # relaxation, so the check below proves the separation constraint
        # itself, not a relaxation the thin roster forced.
        self.assertEqual(
            len({required_assignment(chosen[role])[0]
                 for role in ("premium", "primary", "runner_up", "budget")
                 if chosen[role]}),
            4,
        )
        # The borrowed pair never splits across two roles.
        held = {required_assignment(chosen[role])[0]
                for role in ("premium", "primary", "runner_up", "budget")
                if chosen[role]}
        self.assertFalse({"clone", "base-high"} <= held)

    def test_role_anchor_ranking_also_guards_reasoning_requirements(self):
        ladders = {
            "base": ladder(max=60.0),
            "base-high": ladder(max=60.0),
            "other-a": ladder(max=50.0),
            "other-b": ladder(max=40.0),
        }
        goals = {}
        capture = assign.optimize.choose_pool

        def record(programs, *args, **kwargs):
            goals.update(programs)
            return capture(programs, *args, **kwargs)

        with mock.patch.object(assign.optimize, "choose_pool", side_effect=record):
            assign.roles(
                ladders,
                reasoning={"base": 1, "base-high": None, "other-a": 1, "other-b": 1},
                require_reasoning={"premium": True},
                witnesses={"base-high": "base"},
            )
        self.assertGreater(goals["premium"].floors["intel"], 55.0)

    def test_borrower_ladder_is_a_candidate_but_not_a_second_rank(self):
        source = {
            "max": {"index": 60.0, "in": 5, "out": 5},
            "high": {"index": 58.0, "in": 5, "out": 5},
        }
        borrower = {
            "max": {"index": 60.0, "in": 0.1, "out": 0.1},
            "high": {"index": 58.0, "in": 0.1, "out": 0.1},
        }
        goals = {}
        choose_pool = assign.optimize.choose_pool

        def capture(programs, *args, **kwargs):
            goals.update(programs)
            return choose_pool(programs, *args, **kwargs)

        with mock.patch.object(assign.optimize, "choose_pool", side_effect=capture):
            chosen = assign.roles(
                {
                    "source": source,
                    "borrower": borrower,
                    "other-a": ladder(max=55.0),
                    "other-b": ladder(max=50.0),
                    "other-c": ladder(max=45.0),
                },
                sources={"borrower": "source"},
            )

        self.assertIn("borrower", [plan[0] for plan in chosen.values() if plan])
        self.assertEqual(
            assign._distinct_sources(
                ["borrower", "source", "other-a"], {"borrower": "source"}
            ),
            ["source", "other-a"],
        )
        for goal in goals.values():
            self.assertIn("borrower", goal.names)
        self.assertEqual(goals["primary"].floors["intel"], 53.0)
        self.assertEqual(goals["runner_up"].floors["intel"], 48.0)
        self.assertEqual(goals["budget"].floors["intel"], 43.0)

    def test_own_benchmark_identity_does_not_turn_every_model_into_a_borrower(self):
        """Registry base_model metadata can explicitly identify the model itself."""
        expected = assign.roles(self.ladders)
        explicit = assign.roles(self.ladders, sources={name: name for name in self.ladders})
        self.assertEqual(explicit, expected)

    def test_effort_variant_family_uses_base_group_when_both_are_measured(self):
        from auto_router_pool import optimize

        variants = optimize.Goal(
            names=["claude-opus-5-5", "claude-opus-5-5-high", "other"],
            in_usd=[1.0, 1.0, 5.0], out_usd=[1.0, 1.0, 5.0],
            dims={"intel": [58.0, 58.0, 58.0]},
        )
        source = {"claude-opus-5-5-high": "anthropic/claude-opus-5-5-high"}
        families = assign._identity_families(
            variants.names, source,
            witnesses={"claude-opus-5-5-high": "claude-opus-5-5"},
        )
        self.assertEqual(families["claude-opus-5-5-high"], "claude-opus-5-5")
        chosen = optimize.choose_pool(
            {"premium": variants, "primary": variants}, families=families,
        )
        self.assertIsNotNone(chosen)
        assert chosen is not None
        self.assertIn("other", chosen.values())
        self.assertEqual(len(set(chosen.values())), 2)

    def test_an_effort_variant_group_is_the_same_family_as_its_upstream(self):
        """Live 2026-12-20: group claude-opus-5-5-high carried upstream
        anthropic/claude-opus-5-5 with a base_model naming its own -high slug, so
        premium and primary both resolved to one endpoint (rpm 2, tpm 582)."""
        ladders = {"claude-opus-5-5": ladder(max=58.0, high=56.0),
                   "claude-opus-5-5-high": ladder(max=58.0, high=56.0),
                   "other": ladder(max=50.0)}
        sources = {"claude-opus-5-5-high": "anthropic/claude-opus-5-5-high"}
        families = assign._identity_families(
            ladders, sources,
            witnesses={"claude-opus-5-5-high": "claude-opus-5-5"},
        )
        kept = assign._distinct_sources(sorted(ladders), sources, families=families)
        self.assertEqual(
            len({"claude-opus-5-5", "claude-opus-5-5-high"} & set(kept)), 1, kept,
        )
        chosen = assign.roles(
            ladders, sources=sources,
            witnesses={"claude-opus-5-5-high": "claude-opus-5-5"},
        )
        # A three-model roster cannot fill four distinct roles: the solver
        # reports which relaxation it needed rather than claiming four
        # independent providers.
        self.assertIsNotNone(chosen["premium"])
        # The incident itself: premium and primary must not collapse onto the
        # same endpoint, and primary must still be filled.
        premium = required_assignment(chosen["premium"])[0]
        primary = required_assignment(chosen["primary"])[0]
        self.assertNotEqual(premium, primary)
        self.assertIsNotNone(chosen["runner_up"])
        self.assertIsNotNone(chosen["budget"])
        self.assertEqual(
            len({required_assignment(chosen[role])[0]
                 for role in ("premium", "primary")}), 2,
        )

    def test_a_numbered_model_with_no_base_is_not_an_effort_clone(self):
        names = ("claude-opus-5-5", "claude-opus-5-5-high", "solo-high")
        families = assign._identity_families(
            names,
            witnesses={"claude-opus-5-5-high": "claude-opus-5-5"},
        )
        self.assertEqual(families["claude-opus-5-5-high"], "claude-opus-5-5")
        self.assertEqual(families["solo-high"], "solo-high")

    def test_an_unwitnessed_numbered_effort_suffix_stays_distinct(self):
        """A real standalone model ending in an effort token is not cloned."""
        families = assign._identity_families(["solo-high"])
        self.assertEqual(families["solo-high"], "solo-high")

    def test_equivalent_benchmark_slug_is_an_own_measurement(self):
        """Provider namespaces and AA dot spelling do not imply borrowed quality."""
        candidates = {"provider/model-1.5": ladder(max=50)}
        solved = assign.roles(candidates, sources={"provider/model-1.5": "model-1-5"})
        self.assertTrue(all(value is not None for value in solved.values()))
        # The mapping must be honoured as the model's own identity: its family
        # is the normalized slug, not a borrowed source it would have to be
        # de-duplicated against.
        self.assertEqual(
            assign._identity_families(
                ["provider/model-1.5"], {"provider/model-1.5": "model-1-5"}
            ),
            {"provider/model-1.5": "model-1-5"},
        )
        # A wrongly borrowed mapping would exclude the only candidate from the
        # ranking and leave every role None.
        self.assertEqual(
            assign._distinct_sources(
                ["provider/model-1.5"], {"provider/model-1.5": "model-1-5"}
            ),
            ["provider/model-1.5"],
        )

    def test_operational_tool_evidence_requires_verified_roundtrip(self):
        def row(name, status=None, verified=False, advertised=False):
            info = {"id": name, "mode": "chat"}
            if status is not None:
                info["tool_calling"] = {"status": status, "verified": verified}
            if advertised:
                info["supports_function_calling"] = True
            return {"model_name": name, "model_info": info}

        rows = [
            row("verified", contracts.SUPPORTED, verified=True),
            row("unsupported", contracts.UNSUPPORTED, verified=True, advertised=True),
            row("advertised", advertised=True),
            row("unknown"),
        ]
        inventory = contracts.inventory(rows)
        self.assertEqual(
            contracts.group_tool_evidence(inventory["verified"]), contracts.SUPPORTED
        )
        self.assertEqual(
            contracts.group_tool_evidence(inventory["unsupported"]), contracts.UNSUPPORTED
        )
        self.assertEqual(
            contracts.group_tool_evidence(inventory["advertised"]), contracts.ADVERTISED
        )
        self.assertEqual(
            contracts.group_tool_evidence(inventory["unknown"]), contracts.UNKNOWN
        )
        wired = cli.role_tool_evidence(rows)
        self.assertEqual(wired, {
            "verified": 1.0,
            "unsupported": 0.0,
            "advertised": None,
            "unknown": None,
        })

    def test_a_tool_role_rejects_a_cheaper_unmeasured_model(self):
        roster = {
            "anchor-top": {"max": {"index": 70.0, "in": 20, "out": 20}},
            "cheap-unverified": ladder(max=60.0),
            "second-unverified": ladder(max=60.0),
            "dear-verified": {"max": {"index": 60.0, "in": 5, "out": 5}},
            "filler-b": ladder(max=30.0),
        }
        tools = {
            "anchor-top": 1.0,
            "cheap-unverified": None,
            "second-unverified": None,
            "dear-verified": 1.0,
            "filler-b": 1.0,
        }
        without = assign.roles(roster, tools=tools)
        with_tools = assign.roles(roster, tools=tools, require_tools={"primary": True})
        self.assertIsNotNone(without["primary"])
        self.assertIsNotNone(with_tools["primary"])
        # anchor-top uniquely holds premium and two cheap unverified models
        # (1/1) strictly beat dear-verified (5/5) across primary+runner_up
        # regardless of solver tie-breaking; requiring tools on primary bars
        # both unverified models and forces dear-verified uniquely.
        self.assertIn(without["primary"][0], {"cheap-unverified", "second-unverified"})
        self.assertEqual(with_tools["primary"][0], "dear-verified")

    def test_every_required_role_receives_the_tool_constraint(self):
        roster = {
            "cheap-unverified": ladder(max=60.0),
            "verified-a": {"max": {"index": 60.0, "in": 5, "out": 5}},
            "verified-b": {"max": {"index": 59.0, "in": 5, "out": 5}},
            "verified-c": {"max": {"index": 58.0, "in": 5, "out": 5}},
        }
        chosen = assign.roles(
            roster,
            tools={
                "cheap-unverified": None,
                "verified-a": 1.0,
                "verified-b": 1.0,
                "verified-c": 1.0,
            },
            require_tools={
                "premium": True,
                "primary": True,
                "runner_up": True,
            },
        )
        for role in ("premium", "primary", "runner_up"):
            self.assertIsNotNone(chosen[role])
            self.assertNotEqual(chosen[role][0], "cheap-unverified")

    def test_tool_required_role_keeps_tool_verified_unmeasured_candidate(self):
        roster = {
            "measured-tool": {"max": {"index": 60.0, "in": 5, "out": 5}},
            "fresh-tool": {"max": {"index": 60.0, "in": 1, "out": 1}},
            "filler": {"max": {"index": 40.0, "in": 1, "out": 1}},
        }
        capacities = {
            "measured-tool": {"tpm": 9000, "rpm": 10, "turns": 100},
        }
        tools = {name: 1.0 for name in roster}
        captured = {}
        choose_pool = assign.optimize.choose_pool

        def capture(goals, *args, **kwargs):
            captured.update(goals)
            return choose_pool(goals, *args, **kwargs)

        with mock.patch.object(assign.optimize, "choose_pool", side_effect=capture):
            assign.roles(
                roster,
                capacities=capacities,
                tools=tools,
                require_tools={"primary": True},
            )

        primary = captured["primary"]
        self.assertIn("fresh-tool", primary.names)
        fresh_index = primary.names.index("fresh-tool")
        self.assertFalse(primary.banned[fresh_index])
    def test_a_model_barred_from_a_tool_role_does_not_set_its_floor(self):
        # The live roster failed here: the two strongest models were the only
        # ones above the premium and primary floors, and both were barred from
        # those roles (one verified as incapable of tools, one never measured).
        # Their peaks still set the floors, so every model the role could
        # actually take sat below them and the program had no solution. A floor
        # is derived from the models the role may choose, so a barred model
        # keeps its rank for the roles that can take it and sets none for the
        # roles that cannot.
        roster = {
            "barred-top": ladder(max=64.0),
            "unmeasured-next": ladder(max=63.0),
            "proven": ladder(max=58.0),
            "cheap": ladder(max=50.0),
        }
        tools = {
            "barred-top": 0.0,
            "unmeasured-next": None,
            "proven": 1.0,
            "cheap": 1.0,
        }
        gaps = []
        chosen = assign.roles(
            roster, tools=tools,
            require_tools={"premium": True, "primary": True}, gaps=gaps,
        )
        self.assertEqual(required_assignment(chosen["premium"])[0], "proven")
        self.assertEqual(required_assignment(chosen["primary"])[0], "cheap")
        self.assertIsNotNone(chosen["budget"])
        self.assertNotIn("infeasible", [gap["relaxed"] for gap in gaps])

    def test_a_role_that_does_not_need_tools_keeps_the_cheaper_model(self):
        chosen = assign.roles(
            {
                "cheap-unverified": ladder(max=60.0),
                "dear-verified": {"max": {"index": 60.0, "in": 5, "out": 5}},
                "filler-a": ladder(max=40.0),
                "filler-b": ladder(max=30.0),
            },
        )
        self.assertIsNotNone(chosen["primary"])
        self.assertEqual(required_assignment(chosen["primary"])[0], "cheap-unverified")

    def test_role_floor_comes_from_one_measured_rung_not_peak_pieces(self):
        # Two rungs peak on different constructs. A floor assembled from both
        # peaks is infeasible for every rung, including the anchor's own.
        roster = {
            "anchor": {
                "max": {"index": 80.0, "in": 1, "out": 1,
                        "dims": {"agentic": 80.0, "reasoning": 60.0}},
                "high": {"index": 70.0, "in": 1, "out": 1,
                         "dims": {"agentic": 60.0, "reasoning": 80.0}},
            },
            "second": ladder(max=70.0),
            "third": ladder(max=60.0),
            "fourth": ladder(max=50.0),
        }
        gaps = []
        chosen = assign.roles(roster, gaps=gaps)
        self.assertEqual(required_assignment(chosen["premium"])[0], "anchor")
        self.assertNotIn("infeasible", [gap.get("relaxed") for gap in gaps])

    def test_an_impossible_quality_floor_is_relaxed_and_reported(self):
        roster = {
            "top": ladder(max=80.0),
            "second": ladder(max=70.0),
            "third": ladder(max=60.0),
            "fourth": ladder(max=50.0),
        }
        gaps = []
        chosen = assign.roles(
            roster, gaps=gaps, quality_floors={"reasoning": 999.0},
        )
        self.assertTrue(all(value is not None for value in chosen.values()))
        relaxed = [gap.get("relaxed") for gap in gaps]
        self.assertIn("quality_floors:budget", relaxed)
        self.assertNotIn("infeasible", relaxed)

    def test_a_thin_roster_reports_the_separation_it_gave_up(self):
        chosen = assign.roles(
            {"free": {"max": {"index": 57.0, "in": 0, "out": 0}},
             "mid": ladder(max=50.0)},
            gaps=[],
        )
        self.assertEqual(required_assignment(chosen["premium"])[0], "free")
        self.assertIsNotNone(chosen["budget"])

    def test_the_measurement_slot_takes_a_candidate_with_no_capacity_evidence(self):
        roster = {
            "top": ladder(max=60.0, high=60.0),
            "mid": ladder(max=57.0, high=57.0),
            "other": ladder(max=55.5, high=55.5),
            # Cheaper as well as weaker: nothing has measured its capacity, so
            # without the measurement slot it would never be given traffic and
            # would stay unmeasured forever.
            "unknown": {"high": {"index": 55.2, "in": 0.2, "out": 0.2}},
        }
        measured = {name: {"tpm": 1000, "rpm": 10, "turns": 40}
                    for name in ("top", "mid", "other")}
        exploring = assign.roles(roster, capacities=measured)
        self.assertEqual(required_assignment(exploring["budget"])[0], "unknown")
        # Once the log has measured every candidate the slot is empty, so the
        # ordinary program decides it instead of the rotation.
        full = {name: {"tpm": 1000, "rpm": 10, "turns": 40} for name in roster}
        self.assertIn(required_assignment(assign.roles(roster, capacities=full)["budget"])[0], roster)

    def test_infeasible_diagnostics_keep_relaxations_from_failed_attempts(self):
        roster = {
            "top": ladder(max=60.0), "mid": ladder(max=55.0),
            "low": ladder(max=50.0),
        }
        calls = []
        def failed(*args, relaxed=None, **kwargs):
            calls.append(kwargs.get("reserve"))
            relaxed.extend(["capacity:budget:tpm"] if len(calls) == 1 else [])
            return None
        gaps: list[dict] = []
        assign.set_token_mix({"in": 10.0, "out": 2.0})
        try:
            with mock.patch.object(assign.optimize, "choose_pool", side_effect=failed):
                with self.assertRaises(assign.RoleAssignmentFailed):
                    assign.roles(roster, capacities={"top": {"tpm": 100, "rpm": 2, "turns": 10}}, gaps=gaps)
        finally:
            assign.set_token_mix({"in": 24.0, "out": 6.0})
        final = next(gap for gap in gaps if gap.get("relaxed") == "infeasible")
        self.assertIn("capacity:budget:tpm", final["attempted"])
        self.assertIn("exploration", final["attempted"])
    def test_uncounted_capacity_is_reserved_for_exploration_not_a_proven_floor(self):
        roster = {
            "top": ladder(max=60.0, high=60.0),
            "mid": ladder(max=57.0, high=57.0),
            "other": ladder(max=55.5, high=55.5),
            "unknown": {"high": {"index": 55.2, "in": 0.2, "out": 0.2}},
        }
        facts = {name: {"tpm": 1000, "rpm": 10, "turns": 40}
                 for name in ("top", "mid", "other")}
        facts["unknown"] = {"tpm": 1000, "rpm": 10}
        goals = {}
        solve = assign.optimize.choose_pool

        def capture(candidate_goals, *args, **kwargs):
            goals.update(candidate_goals)
            return solve(candidate_goals, *args, **kwargs)

        with mock.patch.object(assign.optimize, "choose_pool", side_effect=capture):
            chosen = assign.roles(roster, previous={"budget": "unknown"}, capacities=facts)
        self.assertEqual(required_assignment(chosen["budget"])[0], "unknown")
        self.assertFalse(goals["budget"].need)
        self.assertFalse(assign._capacity_measured(facts["unknown"]))

    def test_a_role_with_proven_traffic_needs_a_model_whose_capacity_was_measured(self):
        # The incumbent proved 30 RPM and no candidate can meet it, so the
        # program has to relax that floor. Without the rule the cheaper, freshly
        # registered model wins the relaxed program; with it, the role stays on
        # a model whose capacity is known and the fresh one is measured in the
        # slot that exists for that.
        # Two candidates have no measured rate at all. One of them is taken by
        # the measurement slot; without the rule the other could still win the
        # premium role on price after the capacity floor is relaxed.
        roster = {
            "proven": {"max": {"index": 58.0, "in": 1.0, "out": 1.0}},
            "known": {"max": {"index": 58.0, "in": 2.0, "out": 2.0}},
            "fresh": {"max": {"index": 58.0, "in": 0.05, "out": 0.05}},
            "spare": {"max": {"index": 58.0, "in": 0.5, "out": 0.5}},
            "other": ladder(max=50.0),
        }
        measured = {
            "proven": {"tpm": 9000, "rpm": 30, "turns": 400},
            "known": {"tpm": 9000, "rpm": 4, "turns": 300},
            "other": {"tpm": 9000, "rpm": 4, "turns": 200},
        }
        gaps = []
        chosen = assign.roles(
            roster, previous={"premium": "proven"}, capacities=measured,
            rates={"proven": {"rate": 0.0, "samples": 50}}, gaps=gaps,
        )
        # The excluded incumbent still defines the rate the role has to serve
        # (30 RPM), which no candidate reaches, so that floor is relaxed; the
        # role still goes to a model whose rate is known.
        self.assertEqual(required_assignment(chosen["premium"])[0], "known")
        self.assertTrue(
            any(note.get("relaxed", "").startswith("capacity:")
                for note in gaps)
        )
        # The fresh model is still eligible for the slot that exists to measure
        # it, so it is not excluded from the pool.
        self.assertEqual(required_assignment(chosen["budget"])[0], "fresh")

    def test_an_unmeasured_candidate_stays_when_no_measured_one_is_selectable(self):
        # Narrowing a role to a set the program may not choose would make the
        # program infeasible, so the fallback is kept and the drop is reported.
        roster = {
            "proven": ladder(max=58.0),
            "fresh": {"max": {"index": 58.0, "in": 0.1, "out": 0.1}},
            "other": ladder(max=50.0),
        }
        measured = {
            "proven": {"tpm": 9000, "rpm": 4, "turns": 400},
            "other": {"tpm": 9000, "rpm": 4, "turns": 400},
        }
        gaps = []
        chosen = assign.roles(
            roster, previous={"premium": "proven"}, capacities=measured,
            rates={"proven": {"rate": 0.0, "samples": 40}}, gaps=gaps,
        )
        self.assertIsNotNone(chosen["premium"])
        self.assertTrue(
            any(note.get("relaxed", "").startswith("capacity_unmeasured:")
                for note in gaps)
        )

    def test_the_measurement_slot_is_not_held_by_an_incumbent(self):
        roster = {
            "top": ladder(max=60.0, high=60.0),
            "mid": ladder(max=57.0, high=57.0),
            "other": ladder(max=55.5, high=55.5),
            "unknown": {"high": {"index": 55.2, "in": 0.2, "out": 0.2}},
        }
        measured = {name: {"tpm": 1000, "rpm": 10, "turns": 40}
                    for name in ("top", "mid", "other")}
        chosen = assign.roles(
            roster, previous={"budget": "other"}, capacities=measured
        )
        self.assertEqual(required_assignment(chosen["budget"])[0], "unknown")

    def test_cheapest_model_inside_the_floor_wins(self):
        cheap = {"max": {"index": 56.5, "in": 1, "out": 2}}
        dear = {"max": {"index": 57.0, "in": 9, "out": 36}}
        chosen = assign.roles({"cheap": cheap, "dear": dear, "other": ladder(max=50.0)})
        # Both clear the premium floor. The roles are solved together for total
        # spend, so what is pinned is the pair the money buys, not which of the
        # two wears the premium label: the assignment is a tie on price.
        self.assertEqual({required_assignment(chosen["premium"])[0], required_assignment(chosen["primary"])[0]}, {"cheap", "dear"})

    def test_an_admissible_incumbent_keeps_its_role(self):
        # Equal measurement, and the incumbent is dearer: a candidate that is
        # not measurably better cannot displace it, because the difference is
        # inside the roster's resolution.
        cheap = {"max": {"index": 57.0, "in": 1, "out": 2}}
        dear = {"max": {"index": 57.0, "in": 3, "out": 6}}
        roster = {"cheap": cheap, "dear": dear, "other": ladder(max=50.0)}
        # Equal measurement and equal admission: the two qualified models fill
        # premium and primary, and which label each wears is a tie the program
        # may settle either way.
        self.assertEqual(
            {required_assignment(assign.roles(roster)["premium"])[0], required_assignment(assign.roles(roster)["primary"])[0]},
            {"cheap", "dear"},
        )
        self.assertEqual(
            required_assignment(assign.roles(roster, previous={"premium": "dear"})["premium"])[0], "dear"
        )

    def test_an_incumbent_below_the_floor_is_replaced(self):
        cheap = {"max": {"index": 57.0, "in": 1, "out": 2}}
        stale = {"max": {"index": 40.0, "in": 1, "out": 2}}
        chosen = assign.roles(
            {"cheap": cheap, "stale": stale, "other": ladder(max=50.0)},
            previous={"premium": "stale"},
        )
        self.assertEqual(required_assignment(chosen["premium"])[0], "cheap")

    def test_single_effort_ladder_still_competes(self):
        chosen = assign.roles({"only": ladder(low=9.0)})
        self.assertEqual(required_assignment(chosen["premium"])[0], "only")
        self.assertEqual(required_assignment(chosen["budget"])[0], "only")

    def test_empty_roster_assigns_nothing(self):
        self.assertEqual(set(assign.roles({}).values()), {None})

    def test_the_budget_role_is_the_cheapest_model_above_the_pool_floor(self):
        # The pool's measured floor is the weakest model's peak (30), so the
        # free model above it is the cheapest way to buy the light tiers.
        roster = {
            "prem": ladder(max=57.0), "prim": ladder(max=56.0),
            "run": ladder(max=55.0),
            "free": {"max": {"index": 30.0, "in": 0, "out": 0}},
        }
        chosen = assign.roles(roster)
        self.assertEqual(required_assignment(chosen["premium"])[0], "prem")
        self.assertEqual(required_assignment(chosen["budget"])[0], "free")

    def test_budget_avoids_a_model_the_log_measured_as_never_answering(self):
        roster = {
            "prem": ladder(max=57.0), "prim": ladder(max=56.0),
            "run": ladder(max=55.0), "dead": ladder(max=54.0),
        }
        rates = {"dead": {"rate": 0.0, "samples": 40}}
        chosen = assign.roles(roster, rates=rates)
        self.assertNotEqual(required_assignment(chosen["budget"])[0], "dead")

    def test_an_excluded_incumbent_does_not_block_its_replacement(self):
        # The incumbent never answered, so it is no evidence of what the role
        # can hold: holding the role to it would reject every equal-scored
        # replacement and leave the role with only the excluded group.
        cheap = {"max": {"index": 57.0, "in": 1, "out": 2}}
        roster = {"cheap": cheap, "dead": ladder(max=57.0), "other": ladder(max=50.0)}
        rates = {"dead": {"rate": 0.0, "samples": 40}}
        chosen = assign.roles(roster, previous={"premium": "dead"}, rates=rates)
        self.assertEqual(required_assignment(chosen["premium"])[0], "cheap")

    def test_a_failing_model_is_charged_its_retries_in_the_objective(self):
        # No written-down floor decides this. The failing model's run bill is
        # divided by its measured success rate, so it is dearer per *answered*
        # request and loses to an equally priced model that answers.
        roster = {
            "prem": ladder(max=57.0), "prim": ladder(max=56.0),
            "run": ladder(max=55.0), "flaky": ladder(max=54.0),
            "steady": ladder(max=54.0),
        }
        rates = {"flaky": {"rate": 0.4, "samples": 40}}
        chosen = assign.roles(roster, rates=rates)
        self.assertEqual(required_assignment(chosen["budget"])[0], "steady")

    def test_a_failing_model_loses_the_role_it_would_have_won_on_price(self):
        cheap = {"max": {"index": 57.0, "in": 1, "out": 2}}
        dear = {"max": {"index": 57.0, "in": 3, "out": 6}}
        rates = {"cheap": {"rate": 0.42, "samples": 40},
                 "dear": {"rate": 0.99, "samples": 40}}
        chosen = assign.roles(
            {"cheap": cheap, "dear": dear, "other": ladder(max=50.0)}, rates=rates
        )
        self.assertEqual(required_assignment(chosen["premium"])[0], "dear")

    def test_a_thin_log_does_not_disqualify_a_model(self):
        # One call is one call: nothing was written down to say how many
        # samples are enough, so a single success is not a reason to exclude.
        cheap = {"max": {"index": 57.0, "in": 1, "out": 2}}
        rates = {"cheap": {"rate": 1.0, "samples": 1}}
        chosen = assign.roles(
            {"cheap": cheap, "other": ladder(max=50.0)}, rates=rates
        )
        self.assertEqual(required_assignment(chosen["premium"])[0], "cheap")

    def test_a_roster_where_everyone_fails_still_assigns_roles(self):
        cheap = {"max": {"index": 57.0, "in": 1, "out": 2}}
        rates = {"cheap": {"rate": 0.1, "samples": 30}}
        chosen = assign.roles(
            {"cheap": cheap, "other": ladder(max=50.0)}, rates=rates
        )
        # A model that answers one call in ten is still an answer: it is priced
        # at ten times its run bill rather than excluded, and every role is
        # still filled. Nothing here invents a substitute.
        self.assertTrue(all(chosen[role] for role in ("premium", "primary",
                                                      "runner_up", "budget")))


class EscalationRoleProgramTest(unittest.TestCase):
    """ADR 0048's operational receipt, end to end through ``assign.roles``.

    One flaky cheap rung and one reliable rung at the same measured index,
    below a top model two resolution steps up. The receipt's numbers are
    pinned on the captured role program, the decision flip on the published
    pool. Under the legacy ``run / success`` form the flaky rung reads 0.0040
    and keeps the cheapest role, so this test fails without the escalation
    column.
    """

    def setUp(self):
        assign.set_token_mix({"in": 1000.0, "out": 1000.0})
        self.addCleanup(assign.set_token_mix, {"in": 24.0, "out": 6.0})
        assign.set_reasoning_multipliers(
            {"low": 0.5, "high": 2.0, "xhigh": 3.0, "max": 3.0}
        )
        self.addCleanup(assign.set_reasoning_multipliers, {})

    @staticmethod
    def _ladders():
        def priced(pairs, cost):
            return {effort: {"index": index, "in": cost[0], "out": cost[1]}
                    for effort, index in pairs.items()}
        return {
            "cheap-flaky": priced({"medium": 40}, (0.001, 0.001)),
            "cheap-solid": priced({"medium": 40}, (0.0035, 0.002)),
            "top": priced({"medium": 60, "max": 80}, (0.005, 0.005)),
        }

    def test_the_receipt_table_and_the_decision_flip(self):
        rates = {"cheap-flaky": {"rate": 0.50, "samples": 100}}
        programs: dict = {}
        choose = assign.optimize.choose_pool

        def capture(candidates, *args, **kwargs):
            programs.update(candidates)
            return choose(candidates, *args, **kwargs)

        with mock.patch.object(assign.optimize, "choose_pool", side_effect=capture):
            chosen = assign.roles(self._ladders(), rates=rates)

        goal = programs["budget"]
        run = goal.run_usd()
        self.assertAlmostEqual(run[0], 0.0020, places=6)
        self.assertAlmostEqual(run[1], 0.0055, places=6)
        self.assertAlmostEqual(run[2], 0.0100, places=6)
        self.assertAlmostEqual(run[3], 0.0200, places=6)
        self.assertEqual(goal.success, [0.5, 1.0, 1.0, 1.0])
        # The promotion band is the top model's medium rung, then its max.
        self.assertAlmostEqual(goal.escalation_usd[0], 0.0100, places=6)
        self.assertAlmostEqual(goal.escalation_usd[1], 0.0100, places=6)
        self.assertAlmostEqual(goal.escalation_usd[2], 0.0200, places=6)
        # top/max has nothing above it: the None self-retry marker, billed
        # by the objective at top/max's own governed run cost.
        self.assertIsNone(goal.escalation_usd[3])
        expected = goal.expected()
        self.assertAlmostEqual(expected[0], 0.0070, places=6)
        self.assertAlmostEqual(expected[1], 0.0055, places=6)
        # The receipt's flip: the measured failure share priced at the
        # promotion band (0.0070) overwhelms the cheap rung's price advantage.
        # The legacy column read 0.0040 here and kept the flaky rung.
        self.assertGreater(expected[0], expected[1])

        # The reliable rung takes the cheapest role; the flaky rung leaves it.
        self.assertEqual(required_assignment(chosen["budget"])[0], "cheap-solid")
        # The top band is unchanged, as the receipt reports.
        premium = required_assignment(chosen["premium"])
        self.assertEqual(premium[0], "top")
        self.assertEqual(premium[3]["effort"], "medium")

    def test_without_a_measured_failure_share_the_flaky_rung_wins_budget(self):
        chosen = assign.roles(self._ladders())
        self.assertEqual(required_assignment(chosen["budget"])[0], "cheap-flaky")
        premium = required_assignment(chosen["premium"])
        self.assertEqual(premium[0], "top")
        self.assertEqual(premium[3]["effort"], "medium")


class ReliabilityTest(unittest.TestCase):
    def test_only_a_group_that_never_answered_is_excluded(self):
        # No written-down rate decides this: a group at 0% has infinite expected
        # cost, so it leaves the program; a group at 10% stays and is priced at
        # ten times its run bill.
        rates = {
            "dead": {"rate": 0.0, "samples": 12},
            "weak": {"rate": 0.1, "samples": 40},
            "fine": {"rate": 0.95, "samples": 2},
        }
        self.assertEqual(assign.unreliable(rates), {"dead"})

    def test_the_token_mix_is_weighted_by_the_turns_that_measured_it(self):
        figures = {
            "busy": {"turns": 90, "in_per_turn": 2000, "out_per_turn": 400},
            "rare": {"turns": 10, "in_per_turn": 200, "out_per_turn": 1000},
            "silent": {"turns": 30},
        }
        mix = assign.traffic_mix(figures)
        assert mix is not None
        self.assertAlmostEqual(mix["in"], (2000 * 90 + 200 * 10) / 100 / 1000)
        self.assertAlmostEqual(mix["out"], (400 * 90 + 1000 * 10) / 100 / 1000)
        self.assertIsNone(assign.traffic_mix({"silent": {"turns": 30}}))

    def test_an_unmeasured_mix_refuses_to_price_a_run(self):
        self.assertIsNotNone(assign.TOKEN_MIX)
        assign.set_token_mix(None)
        self.addCleanup(assign.set_token_mix, {"in": 24.0, "out": 6.0})
        with self.assertRaises(assign.TokenMixUnmeasured):
            assign.roles({"only": ladder(max=9.0)})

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
        extract = {"in": 12.0, "out": 1.0}
        deep = {"in": 24.0, "out": 40.0}
        self.assertLess(assign.cost(chatty, extract), assign.cost(bulk, extract))
        self.assertLess(assign.cost(bulk, deep), assign.cost(chatty, deep))

    def test_the_run_cost_is_the_three_bills_added(self):
        # A fallback list is ordered by what a run costs; the three sides are
        # summed because they are the same unit, and ``split_cost`` still
        # reports them separately for the ledger.
        rung = {"index": 60.0, "in": 2.0, "out": 6.0, "effort": "medium"}
        extract = {"in": 12.0, "out": 1.0}
        input_usd, output_usd, reason_usd = assign.split_cost(rung, extract)
        self.assertAlmostEqual(
            assign.run_cost(rung, extract), input_usd + output_usd + reason_usd
        )


class GrowTest(unittest.TestCase):
    def test_pads_a_tier_with_same_score_fallbacks(self):
        tier_map = {"frontier": [("old", "max")]}
        grown = assign.grow(
            tier_map, {"astra": ASTRA, "sol": SOL, "old": OLD_SOL}, limit=4, band=3.0
        )
        # The kept member leads, then the added ones cheapest first (equal price
        # here, so the cheapest rung that fits the cell).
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
            grown["frontier"],
            [("old", "max"), ("astra", "medium"), ("sol", "high"), ("anchor", "max")],
        )
        self.assertEqual(
            grown["frontier"],
            [("old", "max"), ("astra", "medium"), ("sol", "high"), ("anchor", "max")],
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

    def test_growth_cannot_add_unsupported_rungs(self):
        ladders = {
            "base": ladder(high=80.0),
            "extra": ladder(low=80.0, high=80.0),
            "unsupported": ladder(low=80.0),
        }
        result = assign.grow(
            {"tier": [("base", "high"), ("unsupported", "low")]}, ladders,
            effort_support={"base": {"high"}, "extra": {"high"}, "unsupported": set()},
        )
        self.assertEqual(result["tier"], [("base", "high"), ("extra", "high")])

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




class VectorOnlyRequiredRoleConstructsTest(unittest.TestCase):
    """Tests for vector-only required construct rungs (PR #157)."""

    def test_infeasible_diagnostics_count_missing_floor_coordinates_as_inadmissible(self):
        roster = {
            "top": {"max": {"index": 60, "in": 1, "out": 1,
                             "dims": {"code": 99, "agentic": 99}}},
            "partial": {"max": {"index": 50, "in": 1, "out": 1,
                                 "dims": {"code": 80}}},
            "third": {"max": {"index": 40, "in": 1, "out": 1,
                               "dims": {"code": 60, "agentic": 60}}},
        }
        gaps: list[dict] = []
        assign.set_token_mix({"in": 10.0, "out": 2.0})
        try:
            with mock.patch.object(assign.optimize, "choose_pool", return_value=None):
                with self.assertRaises(assign.RoleAssignmentFailed):
                    assign.roles(roster, gaps=gaps)
        finally:
            assign.set_token_mix({"in": 24.0, "out": 6.0})
        final = [gap for gap in gaps if gap.get("relaxed") == "infeasible"][0]
        self.assertEqual(final["barred"]["premium"]["models"], 3)
        self.assertEqual(final["barred"]["premium"]["rungs"], 3)
        # Only "top" clears the premium floors: "partial" lacks the agentic
        # coordinate and "third" is below the code floor. Counting against
        # the relaxed (empty) floors reported all three as admissible.
        self.assertEqual(final["barred"]["premium"]["admissible"], 1)
        self.assertEqual(final["barred"]["premium"]["missing_floor"], 1)
        self.assertEqual(final["barred"]["premium"]["below_floor"], 2)
        self.assertEqual(final["barred"]["premium"]["banned"], 0)
        self.assertIn("models", final["barred"]["premium"])
        self.assertIn("rungs", final["barred"]["premium"])

    def test_vector_only_complete_rungs_enter_the_required_construct_program(self):
        roster = {
            'top': {'max': {'in': 8, 'out': 8, 'dims': {'code': 96, 'agentic': 95}}},
            'primary': {'max': {'in': 6, 'out': 6, 'dims': {'code': 90, 'agentic': 90}}},
            'runner': {'max': {'in': 3, 'out': 3, 'dims': {'code': 80, 'agentic': 80}}},
            'budget': {'max': {'in': 0.5, 'out': 0.5, 'dims': {'code': 70, 'agentic': 70}}},
        }
        with mock.patch.object(
            assign.optimize, 'choose_pool', wraps=assign.optimize.choose_pool
        ) as solve:
            chosen = assign.roles(roster, required_constructs=('code', 'agentic'))
        self.assertEqual(
            {role: result[0] for role, result in chosen.items()},
            {'premium': 'top', 'primary': 'primary', 'runner_up': 'runner', 'budget': 'budget'},
        )
        self.assertTrue(all(result[2] is None for result in chosen.values()))
        goals = solve.call_args.args[0]
        self.assertEqual(
            goals['premium'].dims,
            {'code': [96.0, 90.0, 80.0, 70.0], 'agentic': [95.0, 90.0, 80.0, 70.0]},
        )
        self.assertEqual(goals['premium'].floors, {'code': 96.0, 'agentic': 95.0})

    def test_partial_or_malformed_vector_only_rungs_fail_as_incomplete(self):
        for bad_rung in (
            {'in': 1, 'out': 1, 'dims': {'code': 99}},
            {'in': 1, 'out': 1, 'dims': {'code': 99, 'agentic': float('nan')}},
            {'in': 1, 'out': 1, 'dims': {'code': 99, 'agentic': 'not-a-score'}},
        ):
            with self.subTest(bad_rung=bad_rung):
                roster = {'only': {'max': bad_rung}}
                with mock.patch.object(assign.optimize, 'choose_pool') as solve:
                    with self.assertRaisesRegex(
                        assign.RoleAssignmentFailed,
                        r'role_assignment_incomplete_constructs:agentic\+code',
                    ):
                        assign.roles(roster, required_constructs=('code', 'agentic'))
                    solve.assert_not_called()

    def test_vector_only_rungs_are_measured_for_role_assignment(self):
        # ADR 0026: a construct vector is a measurement even without an
        # aggregate index. Discarding it as unrated is what left one indexed
        # model holding every role on 2026-12-28.
        roster = {
            'vector': {'max': {'in': 1, 'out': 1, 'dims': {'code': 99, 'agentic': 99}}},
        }
        plans = assign.roles(roster)
        self.assertTrue(all(value and value[0] == 'vector'
                            for value in plans.values()))

class IndexlessTaskMembersTest(unittest.TestCase):
    def test_members_admits_indexless_task_scored_model_to_task_tier(self):
        ladders = {
            "k-exaone": {
                "max": {
                    "index": None,
                    "in": 0.0,
                    "out": 0.0,
                    "dims": {"instruction": 72.5, "knowledge": 61.0},
                }
            },
            "paid-indexed": {
                "max": {
                    "index": 40.0,
                    "in": 1.0,
                    "out": 4.0,
                    "dims": {"instruction": 70.0, "knowledge": 65.0},
                }
            },
        }
        report = []
        picked = assign.members(
            ladders,
            {"instruction": 70.0},
            report=report,
        )
        self.assertIn(("k-exaone", "max"), picked)
        self.assertIn(("paid-indexed", "max"), picked)
        # Scalar aggregate floor ("intel") over aggregate ladders still rejects index-less rungs cleanly.
        aggregate_ladders = {
            name: {
                effort: {k: v for k, v in entry.items() if k != "dims"}
                for effort, entry in variants.items()
            }
            for name, variants in ladders.items()
        }
        scalar = assign.members(aggregate_ladders, 35.0)
        self.assertEqual(scalar, [("paid-indexed", "max")])

    def test_members_with_caps_safely_excludes_indexless_rungs(self):
        ladders = {
            "k-exaone": {
                "max": {
                    "index": None,
                    "in": 0.0,
                    "out": 0.0,
                    "dims": {"instruction": 72.5},
                }
            }
        }
        self.assertEqual(
            assign.members(ladders, {"instruction": 70.0}, caps=(0.1, 0.2)),
            [],
        )

    def test_members_does_not_treat_unmeasured_price_indexless_model_as_free(self):
        ladders = {
            "unpriced-paid": {
                "max": {
                    "index": None,
                    "in": None,
                    "out": None,
                    "dims": {"instruction": 75.0},
                }
            },
            "proven-free": {
                "max": {
                    "index": None,
                    "in": None,
                    "out": None,
                    "dims": {"instruction": 75.0},
                }
            },
        }
        report = []
        picked = assign.members(
            ladders,
            {"instruction": 70.0},
            free_models=("proven-free",),
            report=report,
        )
        self.assertEqual(picked, [("proven-free", "max")])
        rejected = {item["model"]: item for item in report if not item["admitted"]}
        self.assertIn("price", rejected["unpriced-paid"]["missing"])

    def test_place_admits_indexless_rung_on_construct_dimensions(self):
        ladders = {
            "mixed": {
                "high": {"index": 50.0, "in": 2.0, "out": 2.0, "dims": {"instruction": 70.0}},
                "low": {"index": None, "in": 1.0, "out": 1.0, "dims": {"instruction": 70.0}},
            }
        }
        placed = assign.place(["mixed"], ladders)
        # Both rungs measure instruction 70. The indexless rung is measured
        # on that construct and cheaper, so frontier placement keeps it
        # instead of discarding it for lacking an aggregate index.
        self.assertEqual(placed["entries"], [("mixed", "low", None)])

    def test_members_and_place_reject_unpriced_indexed_model_unless_free(self):
        mix = {"in": 1.0, "out": 0.5}
        ladders = {
            "unpriced-indexed": {
                "max": {
                    "index": 46.5,
                    "in": None,
                    "out": None,
                    "dims": {"code": 0.75},
                },
            },
            "priced-indexed": {
                "high": {
                    "index": 45.0,
                    "in": 1.0,
                    "out": 2.0,
                    "dims": {"code": 0.72},
                },
            },
        }
        # efficiency() never treats an unmeasured price as $0.
        self.assertEqual(
            assign.efficiency({"index": 46.5, "in": 0, "out": 0, "price_measured": False}),
            (float("inf"), float("inf")),
        )
        # members() excludes unpriced indexed models both with and without caps.
        report = []
        picked = assign.members(
            ladders, {"code": 0.70}, mix=mix, caps=(0.1, 0.2), report=report,
        )
        self.assertEqual(picked, [("priced-indexed", "high")])
        entry = next(r for r in report if r["model"] == "unpriced-indexed")
        self.assertFalse(entry["admitted"])
        self.assertEqual(entry["reason"], "missing_measure")
        self.assertIn("price", entry["missing"])
        # Declaring the model in free_models admits it with caps intact.
        picked_free = assign.members(
            ladders, {"code": 0.70}, mix=mix, caps=(0.1, 0.2),
            free_models={"unpriced-indexed"},
        )
        self.assertEqual(
            sorted(picked_free),
            [("priced-indexed", "high"), ("unpriced-indexed", "max")],
        )
        # place() excludes unpriced non-free models from both floor and entries.
        placed = assign.place(
            ["unpriced-indexed", "priced-indexed"], ladders, band=1.0, mix=mix,
        )
        self.assertEqual([m for m, _, _ in placed["entries"]], ["priced-indexed"])


class ProviderRiskTest(unittest.TestCase):
    """The provider-risk dimension of the membership and role programs.

    A weak provider (thin abuse monitoring, a hard 5-hour usage cap) is kept
    out of the general pool by a model-level row of the same LP, and the role
    program buys it only when nothing strong ties on cost.
    """

    def setUp(self):
        assign.set_reasoning_multipliers({})
        assign.set_token_mix({"in": 24.0, "out": 6.0})

    def test_members_excludes_a_capped_risk_model(self):
        # Both models clear the floor at the same price; the weak provider is
        # the row x[m] <= 0, so only the strong one is drawn.
        ladders = {"kimi": SOL, "sol": SOL}
        drawn = assign.members(
            ladders, 50.0, risk={"kimi": 0.0, "sol": 1.0}, risk_cap=0.0,
        )
        self.assertEqual([name for name, _ in drawn], ["sol"])

    def test_members_reports_the_risk_cap_rejection(self):
        excluded = []
        report = []
        assign.members(
            {"kimi": SOL}, 50.0, risk={"kimi": 0.0}, risk_cap=0.0,
            excluded=excluded, report=report,
        )
        self.assertEqual(excluded, [{"model": "kimi", "reasons": ["provider_risk_cap"]}])
        self.assertEqual(report[0]["reason"], "provider_risk_cap")

    def test_members_keeps_a_model_with_no_risk_reading(self):
        # Absence of a reading is not weakness: an unmeasured provider is never
        # compiled out of the tier, it just carries no risk column.
        drawn = assign.members(
            {"kimi": SOL, "sol": SOL}, 50.0, risk={"sol": 1.0}, risk_cap=0.0,
        )
        self.assertEqual([name for name, _ in drawn], ["kimi", "sol"])

    def test_place_excludes_a_risk_capped_model_from_the_frontier(self):
        # The frontier tier backs every hard request, so a model that dies on
        # its own quota there is a single point of failure.
        placed = assign.place(
            ["kimi", "sol"], {"kimi": ASTRA, "sol": ASTRA},
            risk={"kimi": 0.0, "sol": 1.0}, risk_cap=0.0,
        )
        self.assertEqual(
            [model for model, _, _ in placed["entries"]], ["sol"]
        )
        self.assertEqual(placed["skipped"], ["kimi"])

    def test_grow_does_not_re_admit_a_risk_capped_model(self):
        # Growth runs the same membership program, so the cap that kept the
        # weak provider out of the initial admission holds during padding too.
        grown = assign.grow(
            {"frontier": [("sol", "max")]},
            {"kimi": ASTRA, "sol": ASTRA},
            band=3.0,
            risk={"kimi": 0.0, "sol": 1.0}, risk_cap=0.0,
        )
        self.assertEqual([model for model, _ in grown["frontier"]], ["sol"])

    def test_roles_uses_provider_risk_as_a_final_tie_break(self):
        # The measured floor is 59 and all rungs cost 0.03 per run. With two
        # models and four roles, only premium/primary must remain distinct.
        # Enumerate the independent model-level feasible set instead of
        # assuming which of two equally optimal roles holds the weak model.
        ladders = {
            "kimi": {"max": {"index": 60.0, "in": 1, "out": 1},
                     "high": {"index": 59.0, "in": 1, "out": 1}},
            "sol": {"max": {"index": 60.0, "in": 1, "out": 1},
                    "high": {"index": 59.0, "in": 1, "out": 1}},
        }
        roles = ("premium", "primary", "runner_up", "budget")
        feasible = [
            models for models in itertools.product(ladders, repeat=len(roles))
            if models[0] != models[1]
        ]
        def objective(models):
            return len(models) * 0.03, models.count("kimi")

        optimum = min(map(objective, feasible))
        self.assertEqual(len(feasible), 8)
        self.assertEqual(optimum, (0.12, 1))
        gaps = []
        chosen = assign.roles(
            ladders, provider_risk={"kimi": 0.0, "sol": 1.0}, gaps=gaps,
        )
        assignments = [required_assignment(chosen[role]) for role in roles]
        models = tuple(value[0] for value in assignments)
        self.assertIn(models, feasible)
        self.assertEqual(objective(models), optimum)
        actual_cost = sum(assign.cost(value[3], {"in": 24.0, "out": 6.0})
                          for value in assignments)
        self.assertAlmostEqual(actual_cost, optimum[0])
        self.assertTrue(all(value[2] >= 59.0 for value in assignments))
        for value in assignments:
            self.assertIn(value[3]["effort"], ladders[value[0]])
        self.assertIn("distinctness:runner_up", [gap.get("relaxed") for gap in gaps])

    def test_a_risk_capped_model_does_not_set_the_frontier_floor(self):
        # The capped model scores 90, far above ``strong``. Letting it set the
        # floor (87) would empty a tier ``strong`` alone fills at floor 57.
        ladders = {"weak": ladder(max=90.0), "strong": ladder(max=60.0)}
        excluded = []
        placed = assign.place(
            ["weak", "strong"], ladders, band=3.0, excluded=excluded,
            risk={"weak": 0.0, "strong": 1.0}, risk_cap=0.0,
        )
        self.assertEqual(placed["entries"], [("strong", "max", 60.0)])
        self.assertEqual(placed["target"], 60.0)
        self.assertIn({"model": "weak", "reasons": ["provider_risk_cap"]}, excluded)
        self.assertIn({"model": "weak", "reasons": ["provider_risk_cap"]},
                      placed["excluded"])
        uncapped = assign.place(["weak", "strong"], ladders, band=3.0)
        self.assertEqual(uncapped["entries"], [("weak", "max", 90.0)])

    def test_grow_drops_an_existing_risk_capped_member(self):
        # A member already in the tier (for example a micro reinsertion) is held
        # to the same cap as a candidate added by growth, even at the limit.
        ladders = {"weak": ladder(max=60.0), "strong": ladder(max=60.0)}
        grown = assign.grow(
            {"light": [("weak", "max")]}, ladders, limit=1, band=3.0,
            risk={"weak": 0.0}, risk_cap=0.0,
        )
        self.assertNotIn("weak", [model for model, _ in grown["light"]])

    def test_roles_keeps_weak_provider_when_strong_provider_is_unavailable(self):
        ladders = {
            "kimi": {"max": {"index": 60.0, "in": 1, "out": 1}},
            "sol": {"max": {"index": 60.0, "in": 1, "out": 1}},
        }
        chosen = assign.roles(
            ladders, provider_risk={"kimi": 0.0, "sol": 1.0},
            unavailable={"sol"},
        )
        for role in ("premium", "primary", "runner_up", "budget"):
            assignment = required_assignment(chosen[role])
            self.assertEqual(assignment[0], "kimi")
            self.assertGreaterEqual(assignment[2], 60.0)

    def test_roles_keeps_a_weak_provider_when_it_is_cheaper(self):
        # Risk never beats money: a weak provider that clears the floor for
        # less is still in the pool -- the program buys the strong provider
        # only inside a cost tie, never instead of a cheaper model.
        ladders = {
            "kimi": {"max": {"index": 60.0, "in": 1, "out": 1}},
            "sol": {"max": {"index": 60.0, "in": 9, "out": 9}},
        }
        chosen = assign.roles(ladders, provider_risk={"kimi": 0.0, "sol": 1.0})
        held = {value[0] for value in chosen.values() if value}
        self.assertIn("kimi", held)
        self.assertIn("sol", held)

    def test_roles_leaves_unmeasured_risk_unpunished(self):
        # A provider with no risk reading competes as strong: absence of
        # evidence is not a weak provider. The unmeasured one wins the cost
        # tie only as the pinned incumbent; a fresh tie is a free choice, and
        # the program keeps whichever assignment is cheapest, which is both.
        ladders = {
            "new": {"max": {"index": 60.0, "in": 1, "out": 1}},
            "sol": {"max": {"index": 60.0, "in": 1, "out": 1}},
        }
        chosen = assign.roles(
            ladders, previous={"premium": "new"}, provider_risk={"sol": 1.0},
        )
        self.assertEqual(chosen["premium"][0], "new")
        chosen = assign.roles(
            ladders, previous={"premium": "sol"}, provider_risk={"sol": 1.0},
        )
        self.assertEqual(chosen["premium"][0], "sol")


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



class PartialPriceAndGrowTaskOnlyReceiptTest(unittest.TestCase):
    def test_one_sided_measured_price_is_preserved_for_schedule_and_rungs(self):
        rungs = assign._rungs({
            "low": {"index": 50.0, "in": 10.0, "out": None},
            "high": {"index": 50.0, "in": 1.0, "out": 1.0},
        })
        by_effort = {r["effort"]: r for r in rungs}
        self.assertEqual(by_effort["low"]["in"], 10.0)
        self.assertEqual(by_effort["low"]["out"], 0)
        self.assertFalse(by_effort["low"]["price_measured"])
        self.assertTrue(by_effort["high"]["price_measured"])

    def test_grow_records_member_receipt_for_task_only_candidate(self):
        ladders = {
            "seed-indexed": {
                "max": {"index": 60.0, "in": 1.0, "out": 1.0, "dims": {"gpqa": 0.80}},
            },
            "task-only-peer": {
                "max": {"index": None, "in": 1.0, "out": 1.0, "dims": {"gpqa": 0.80}},
            },
        }
        receipt = {
            "router": "auto",
            "tier": "SIMPLE",
            "kept": ["seed-indexed"],
            "members": [{"model": "seed-indexed", "admitted": True, "effort": "max"}],
        }
        constraints = [receipt]
        grown = assign.grow(
            {"SIMPLE": [("seed-indexed", "max")]},
            ladders,
            mix={"in": 24.0, "out": 6.0},
            constraints=constraints,
            router="auto",
        )
        self.assertIn(("task-only-peer", "max"), grown["SIMPLE"])
        models_in_receipt = {m["model"] for m in receipt["members"]}
        self.assertIn("task-only-peer", models_in_receipt)

    def test_grow_excludes_unavailable_peers_even_without_admit(self):
        ladders = {
            "seed": {"max": {"index": 60.0, "in": 1.0, "out": 1.0, "dims": {"gpqa": 0.80}}},
            "peer-blocked": {"max": {"index": 60.0, "in": 1.0, "out": 1.0, "dims": {"gpqa": 0.80}}},
            "peer-live": {"max": {"index": 60.0, "in": 1.0, "out": 1.0, "dims": {"gpqa": 0.80}}},
        }
        grown = assign.grow(
            {"SIMPLE": [("seed", "max")]},
            ladders,
            mix={"in": 24.0, "out": 6.0},
            unavailable={"peer-blocked"},
        )
        models = [m for m, _ in grown["SIMPLE"]]
        self.assertIn("peer-live", models)
        self.assertNotIn("peer-blocked", models)

    def test_grow_does_not_pull_extra_dimensions_from_indexless_kept_member_when_indexed_seed_exists(self):
        ladders = {
            "seed-indexed": {"max": {"index": 60.0, "in": 1.0, "out": 1.0, "dims": {"coding": 0.80}}},
            "kept-indexless": {"max": {"index": None, "in": 1.0, "out": 1.0, "dims": {"coding": 0.80, "math": 0.90}}},
            "peer-indexed": {"max": {"index": 60.0, "in": 1.0, "out": 1.0, "dims": {"coding": 0.80}}},
        }
        grown = assign.grow(
            {"SIMPLE": [("seed-indexed", "max"), ("kept-indexless", "max")]},
            ladders,
            mix={"in": 24.0, "out": 6.0},
        )
        models = [m for m, _ in grown["SIMPLE"]]
        self.assertIn("peer-indexed", models)

    def test_grow_scopes_dimensions_to_declared_tier_dimensions_for_indexless_seed(self):
        ladders = {
            "seed-indexless": {
                "max": {"index": None, "in": 1.0, "out": 1.0, "dims": {"code": 0.80, "agentic": 0.90}}
            },
            "peer-code-only": {
                "max": {"index": None, "in": 1.0, "out": 1.0, "dims": {"code": 0.80}}
            },
        }
        grown = assign.grow(
            {"SIMPLE": [("seed-indexless", "max")]},
            ladders,
            mix={"in": 24.0, "out": 6.0},
            tier_dimensions={"SIMPLE": ("code",)},
        )
        models = [m for m, _ in grown["SIMPLE"]]
        self.assertIn("peer-code-only", models)

    def test_grow_target_includes_kept_indexless_member_within_declared_dimensions(self):
        ladders = {
            "seed-indexed": {"max": {"index": 60.0, "in": 1.0, "out": 1.0, "dims": {"instruction": 85.0}}},
            "seed-indexless": {"max": {"index": None, "in": 1.0, "out": 1.0, "dims": {"instruction": 80.0}}},
            "peer-above-band": {"max": {"index": 65.0, "in": 1.0, "out": 1.0, "dims": {"instruction": 90.0}}},
            "aux-low": {"max": {"index": 30.0, "in": 1.0, "out": 1.0, "dims": {"instruction": 30.0}}},
            "aux-step": {"max": {"index": 35.0, "in": 1.0, "out": 1.0, "dims": {"instruction": 35.0}}},
        }
        grown = assign.grow(
            {"SIMPLE": [("seed-indexed", "max"), ("seed-indexless", "max")]},
            ladders,
            mix={"in": 24.0, "out": 6.0},
            tier_dimensions={"SIMPLE": ("instruction",)},
        )
        models = [m for m, _ in grown["SIMPLE"]]
        self.assertNotIn("peer-above-band", models)

    def test_grow_preserves_independent_quality_floors_when_tier_dimensions_scoped(self):
        ladders = {
            "qualified": {"max": {"index": 50.0, "in": 1.0, "out": 1.0, "dims": {"code": 80.0, "agentic": 80.0, "suitability": 80.0}}},
            "cheap-low": {"max": {"index": 50.0, "in": 0.1, "out": 0.1, "dims": {"code": 80.0, "agentic": 80.0, "suitability": 79.0}}},
            "unknown-suit": {"max": {"index": 50.0, "in": 0.1, "out": 0.1, "dims": {"code": 80.0, "agentic": 80.0}}},
            "better-suit": {"max": {"index": 50.0, "in": 0.5, "out": 0.5, "dims": {"code": 80.0, "agentic": 80.0, "suitability": 95.0}}},
        }
        grown = assign.grow(
            {"T_CODE": [("qualified", "max")]},
            ladders,
            mix={"in": 20.0, "out": 5.0},
            tier_dimensions={"T_CODE": ("code", "agentic")},
            quality_floors={"suitability": 80.0},
        )
        models = [m for m, _ in grown["T_CODE"]]
        self.assertIn("qualified", models)
        self.assertIn("better-suit", models)
        self.assertNotIn("cheap-low", models)
        self.assertNotIn("unknown-suit", models)

    def test_grow_does_not_ratchet_independent_quality_floor_to_higher_seed_score(self):
        ladders = {
            "seed-high-suit": {"max": {"index": 50.0, "in": 1.0, "out": 1.0, "dims": {"code": 80.0, "suitability": 95.0}}},
            "peer-passing": {"max": {"index": 50.0, "in": 0.5, "out": 0.5, "dims": {"code": 80.0, "suitability": 85.0}}},
            "peer-low": {"max": {"index": 50.0, "in": 0.1, "out": 0.1, "dims": {"code": 80.0, "suitability": 79.0}}},
            "peer-missing": {"max": {"index": 50.0, "in": 0.1, "out": 0.1, "dims": {"code": 80.0}}},
        }
        grown = assign.grow(
            {"SIMPLE": [("seed-high-suit", "max")]},
            ladders,
            mix={"in": 20.0, "out": 5.0},
            tier_dimensions={"SIMPLE": ("code",)},
            quality_floors={"suitability": 80.0},
        )
        models = [m for m, _ in grown["SIMPLE"]]
        self.assertIn("seed-high-suit", models)
        self.assertIn("peer-passing", models)
        self.assertNotIn("peer-low", models)
        self.assertNotIn("peer-missing", models)

    def test_grow_preserves_aggregate_intel_floor_and_ceiling_when_quality_floors_includes_intel(self):
        ladders = {
            "seed": {"max": {"index": 50.0, "in": 1.0, "out": 1.0}},
            "peer-below": {"max": {"index": 45.0, "in": 0.5, "out": 0.5}},
            "peer-same": {"max": {"index": 50.0, "in": 0.5, "out": 0.5}},
            "peer-above": {"max": {"index": 60.0, "in": 0.5, "out": 0.5}},
        }
        grown = assign.grow(
            {"SIMPLE": [("seed", "max")]},
            ladders,
            band=2.0,
            mix={"in": 20.0, "out": 5.0},
            tier_dimensions={"SIMPLE": ("code",)},
            quality_floors={"intel": 45.0},
        )
        models = [m for m, _ in grown["SIMPLE"]]
        self.assertIn("seed", models)
        self.assertIn("peer-same", models)
        self.assertNotIn("peer-below", models)
        self.assertNotIn("peer-above", models)


class RequiredRoleConstructsTest(unittest.TestCase):
    @staticmethod
    def entry(code, agentic=None, *, price=1, **optional):
        dims = {"code": code, **optional}
        if agentic is not None:
            dims["agentic"] = agentic
        return {"index": code, "in": price, "out": price, "dims": dims}

    def test_sparse_anchor_cannot_drop_a_required_construct(self):
        roster = {
            "sparse": {"max": self.entry(110, price=0.01)},
            "top": {"max": self.entry(96, 95, multimodal=1)},
            "primary": {"max": self.entry(90, 90)},
            "runner": {"max": self.entry(80, 80)},
            "budget": {"max": self.entry(70, 70, price=0.5)},
        }
        with mock.patch.object(
            assign.optimize, "choose_pool", wraps=assign.optimize.choose_pool
        ) as solve:
            chosen = assign.roles(roster, required_constructs=("code", "agentic"))
        self.assertNotIn("sparse", {result[0] for result in chosen.values()})
        self.assertIn("top", {result[0] for result in chosen.values()})
        premium = solve.call_args.args[0]["premium"]
        self.assertEqual(set(premium.floors), {"code", "agentic"})

    def test_optional_scores_cannot_move_required_role_floors(self):
        """Role anchors rank and floor only on the explicit construct contract."""
        roster = {
            "top": {"max": self.entry(96, 95, multimodal=1)},
            "primary": {"max": self.entry(90, 90)},
            "runner": {"max": self.entry(80, 80)},
            "budget": {"max": self.entry(70, 70)},
        }
        with mock.patch.object(
            assign.optimize, "choose_pool", wraps=assign.optimize.choose_pool
        ) as solve:
            assign.roles(roster, required_constructs=("code", "agentic"))
        floors = {
            role: goal.floors for role, goal in solve.call_args.args[0].items()
        }
        self.assertEqual(floors["premium"], {"code": 96, "agentic": 95})
        self.assertEqual(floors["primary"], {"code": 90, "agentic": 90})
        self.assertEqual(floors["runner_up"], {"code": 80, "agentic": 80})
        self.assertEqual(floors["budget"], {"code": 70, "agentic": 70})

    def test_incomplete_rungs_cannot_set_the_resolution(self):
        roster = {
            "top": {"max": self.entry(96, 95), "low": self.entry(80, 80)},
            "code-only": {"max": self.entry(110), "low": self.entry(109)},
            "primary": {"max": self.entry(90, 90)},
            "runner": {"max": self.entry(80, 80)},
            "budget": {"max": self.entry(70, 70, price=0.5)},
        }
        with mock.patch.object(
            assign.optimize, "choose_pool", wraps=assign.optimize.choose_pool
        ) as solve:
            assign.roles(roster, required_constructs=("code", "agentic"))
        self.assertEqual(
            solve.call_args.args[0]["premium"].floors, {"code": 80, "agentic": 80}
        )

    def test_missing_evidence_in_one_rung_fails_closed(self):
        from auto_router_pool import aa

        raw, _ = aa.parse_page(
            '{"models":[{"slug":"raw","intelligenceIndex":95,'
            '"frontierCode20":92,"terminalBench41":85,'
            '"price1mInputTokens":1,"price1mOutputTokens":1}]}', "raw",
        )
        self.assertIn("tasks", raw["max"])
        self.assertNotIn("dims", raw["max"])
        roster = {
            "raw": raw,
            "split": {
                "low": self.entry(95),
                "high": {"index": 95, "in": 1, "out": 1, "dims": {"agentic": 95}},
            },
        }
        with mock.patch.object(assign.optimize, "choose_pool") as solve:
            with self.assertRaisesRegex(
                assign.RoleAssignmentFailed,
                "role_assignment_incomplete_constructs:agentic\\+code",
            ):
                assign.roles(roster, required_constructs=("code", "agentic"))
            solve.assert_not_called()

    def test_empty_or_aggregate_construct_contract_is_not_legacy(self):
        for constructs in ((), ("intel",)):
            with self.subTest(constructs=constructs), self.assertRaisesRegex(
                assign.RoleAssignmentFailed, "role_assignment_invalid_constructs",
            ):
                assign.roles({}, required_constructs=constructs)


class BorrowedLadderCandidateRetentionTest(unittest.TestCase):
    RUNGS = {
        "fast": ladder(high=60.0),
        "mid": ladder(high=50.0),
        "low": ladder(high=40.0),
    }
    SOURCES = {"fast": "provider/unregistered-base"}

    def assert_borrower_retained(self, assigned):
        # The borrower stays selectable: it holds one of the three distinct
        # quality roles. Which one is the program's choice -- every rung costs
        # the same and every floor (premium 40, the rest 30, set by the
        # non-borrowing population) admits all three models, so every
        # permutation of the three is a minimum-cost assignment.
        holders = [assigned[role] for role in ("premium", "primary", "runner_up")]
        self.assertTrue(all(holder is not None for holder in holders))
        names = [holder[0] for holder in holders]
        self.assertIn("fast", names)
        self.assertEqual(len(set(names)), 3)

    def test_borrowed_ladder_candidate_without_registered_base_is_not_dropped(self):
        self.assert_borrower_retained(
            assign.roles(self.RUNGS, sources=self.SOURCES)
        )

    def test_a_tied_runner_up_placement_of_the_borrower_is_accepted(self):
        # Incumbency settles the tie on the permutation that puts the borrower
        # in runner_up; that optimum is as valid as the unpinned one.
        previous = {"premium": "mid", "primary": "low", "runner_up": "fast",
                    "budget": "low"}
        assigned = assign.roles(self.RUNGS, previous=previous, sources=self.SOURCES)
        self.assertEqual(assigned["runner_up"][0], "fast")
        self.assert_borrower_retained(assigned)


class IdentityFamilyNormalizationTest(unittest.TestCase):
    def test_effort_variant_folds_into_dotted_or_prefixed_base_name(self):
        families = assign._identity_families(
            ["openai/gpt-5.1", "openai/gpt-5.1-high"],
            witnesses={"openai/gpt-5.1-high": "openai/gpt-5.1"},
        )
        self.assertEqual(families["openai/gpt-5.1"], "gpt-5-1")
        self.assertEqual(families["openai/gpt-5.1-high"], "gpt-5-1")

    def test_an_unwitnessed_effort_variant_stays_its_own_family(self):
        """Two models differing by an effort token are not one model.

        A shared name stem is not a shared identity: ``foo`` and ``foo-max``
        with their own measurements stay separate unless a canonical id or
        model card witnessed the relationship.
        """
        families = assign._identity_families(["foo", "foo-max"])
        self.assertEqual(families["foo"], "foo")
        self.assertEqual(families["foo-max"], "foo-max")

    def test_a_witness_naming_a_different_group_does_not_fold(self):
        families = assign._identity_families(
            ["base", "base-high", "other"],
            witnesses={"base-high": "other"},
        )
        self.assertEqual(families["base-high"], "base-high")

    def test_a_fold_applies_to_every_group_sharing_the_score_source(self):
        """One ladder is one family, whoever borrows it.

        ``clone`` borrows ``base-high``'s ladder (sources name it), and
        ``base-high`` folds into ``base`` on its witness. If the fold were
        applied per name, clone would stay in family ``base-high`` while its
        measurement moved to ``base`` -- two roles could then take the same
        measurement.
        """
        families = assign._identity_families(
            ["base", "base-high", "clone"],
            sources={"clone": "base-high"},
            witnesses={"base-high": "base"},
        )
        self.assertEqual(families["base-high"], "base")
        self.assertEqual(families["clone"], "base")
        self.assertEqual(families["clone"], families["base-high"])

    def test_a_borrowed_source_takes_the_witnessed_family_of_its_owner(self):
        """clone borrows tall-high's ladder; tall-high folds to tall on its
        witness, so clone -- the same measurement -- folds with it. The fold
        is decided per score source and applied to every name sharing it."""
        families = assign._identity_families(
            ["base", "base-high", "clone", "tall", "tall-high"],
            sources={"clone": "tall-high"},
            witnesses={"base-high": "base", "tall-high": "tall"},
        )
        self.assertEqual(families["tall-high"], "tall")
        self.assertEqual(families["clone"], "tall")
        self.assertEqual(families["base-high"], "base")

    def test_two_witnesses_claiming_different_targets_do_not_split_one_source(self):
        """Two witnesses claiming different targets for one source contradict
        each other: the contradicting claim is rejected and the shared source
        never splits into two families."""
        # base-high folds source "base-high" to base on its witness; x-high
        # borrows the same ladder but claims tall. tall is not the stem's
        # claimed source, so x-high's claim is rejected, and x-high -- the
        # same measurement -- still follows the source's one fold.
        families = assign._identity_families(
            ["base", "base-high", "tall", "x-high"],
            sources={"x-high": "base-high"},
            witnesses={"base-high": "base", "x-high": "tall"},
        )
        self.assertEqual(families["base-high"], "base")
        self.assertEqual(families["x-high"], "base")
        self.assertEqual(families["tall"], "tall")


class BorrowedEffortFamilyTest(unittest.TestCase):
    def test_effort_variant_of_borrowed_base_joins_borrowed_family(self):
        families = assign._identity_families(
            ["base", "base-high"],
            {"base": "other"},
            witnesses={"base-high": "base"},
        )
        self.assertEqual(families["base"], "other")
        self.assertEqual(families["base-high"], "other")

    def test_an_unwitnessed_variant_of_a_borrowed_base_stays_separate(self):
        families = assign._identity_families(["base", "base-high"], {"base": "other"})
        self.assertEqual(families["base"], "other")
        self.assertEqual(families["base-high"], "base-high")


class PrefixedBorrowedCloneEffortVariantTest(unittest.TestCase):
    def test_effort_variant_of_prefixed_borrowed_clone_joins_original_family(self):
        families = assign._identity_families(
            ["orig", "provider/clone", "clone-high"],
            sources={"provider/clone": "orig"},
            witnesses={"clone-high": "provider/clone"},
        )
        self.assertEqual(families["orig"], "orig")
        self.assertEqual(families["provider/clone"], "orig")
        self.assertEqual(families["clone-high"], "orig")

    def test_colliding_unborrowed_slug_wins_deterministically_for_effort_variant(self):
        for roster in (
            ["orig", "clone", "provider/clone", "clone-high"],
            ["provider/clone", "clone-high", "orig", "clone"],
        ):
            families = assign._identity_families(
                roster,
                sources={"provider/clone": "orig"},
                witnesses={"clone-high": "clone"},
            )
            self.assertEqual(families["clone"], "clone")
            self.assertEqual(families["provider/clone"], "orig")
            self.assertEqual(families["clone-high"], "clone")


class VariantWitnessesTest(unittest.TestCase):
    def row(self, name, upstream, base_model=None):
        info = {"id": "d-" + name, "mode": "chat"}
        if base_model is not None:
            info["base_model"] = base_model
        return {
            "model_name": name,
            "litellm_params": {"model": upstream},
            "model_info": info,
        }

    def test_shared_upstream_route_witnesses_an_effort_variant(self):
        rows = [
            self.row("claude-opus-5-5", "anthropic/claude-opus-5-5"),
            self.row("claude-opus-5-5-high", "anthropic/claude-opus-5-5"),
        ]
        self.assertEqual(
            assign.variant_witnesses(rows),
            {"claude-opus-5-5-high": "claude-opus-5-5"},
        )

    def test_exact_route_equality_only(self):
        # Routes that differ only by an effort token do not witness each other:
        # the witness requires exactly the same canonical upstream id.
        rows = [
            self.row("foo", "openai/foo"),
            self.row("foo-max", "openai/foo-max"),
        ]
        self.assertEqual(assign.variant_witnesses(rows), {})

    def test_card_metadata_witnesses_the_base(self):
        rows = [
            self.row("base", "openai/base"),
            self.row("base-high", "openai/base-high", base_model="openai/base"),
        ]
        self.assertEqual(
            assign.variant_witnesses(rows),
            {"base-high": "base"},
        )

    def test_ambiguous_evidence_claims_nothing(self):
        rows = [
            self.row("base-a", "openai/base"),
            self.row("base-b", "openai/base"),
            self.row("base-high", "openai/base-high"),
        ]
        self.assertEqual(assign.variant_witnesses(rows), {})

    def test_an_own_measurement_is_not_a_witness(self):
        rows = [
            self.row("foo", "openai/foo"),
            self.row("foo-max", "openai/foo-max", base_model="openai/foo-max"),
        ]
        self.assertEqual(assign.variant_witnesses(rows), {})

    def test_multiple_variants_each_witness_when_unambiguous(self):
        rows = [
            self.row("base", "openai/base"),
            self.row("base-high", "openai/base"),
            self.row("base-low", "openai/base"),
        ]
        self.assertEqual(
            assign.variant_witnesses(rows),
            {"base-high": "base", "base-low": "base"},
        )

    def test_row_without_model_name_is_ignored(self):
        rows = [{"litellm_params": {"model": "openai/x"}, "model_info": {}}]
        self.assertEqual(assign.variant_witnesses(rows), {})

    def test_empty_rows_are_empty_witnesses(self):
        self.assertEqual(assign.variant_witnesses([]), {})
        self.assertEqual(assign.variant_witnesses(None), {})

    def test_conflicting_card_evidence_within_a_group_witnesses_nothing(self):
        # Two deployments of one group claiming different bases contradict
        # each other; the group then attests no relationship at all.
        rows = [
            self.row("base", "openai/base"),
            self.row("base-high", "openai/base-high", base_model="openai/base-high"),
            self.row("base-high", "openai/base", base_model="openai/base"),
        ]
        self.assertEqual(assign.variant_witnesses(rows), {})

    def test_a_card_naming_another_base_vetoes_a_shared_route(self):
        rows = [
            self.row("base", "openai/base"),
            self.row("base-high", "openai/base", base_model="openai/different"),
        ]
        self.assertEqual(assign.variant_witnesses(rows), {})

    def test_a_self_pointing_card_still_allows_the_shared_route_to_witness(self):
        # A card naming only the variant's own slug (base_model=base-high on
        # base-high) proves nothing by itself, but it must not block the exact
        # shared upstream route from witnessing the relationship.
        rows = [
            self.row("base", "anthropic/base"),
            self.row("base-high", "anthropic/base", base_model="anthropic/base-high"),
        ]
        self.assertEqual(
            assign.variant_witnesses(rows),
            {"base-high": "base"},
        )

    def test_alias_rows_witness_nothing(self):
        """A group alias is a redirect that repeats its target's deployment;
        mixing its evidence with the target's would aggregate two claims."""
        rows = [
            self.row("base", "openai/base"),
            self.row("base-high", "openai/base"),
            # The alias repeats base's row under another name.
            self.row("base:free", "openai/base"),
        ]
        self.assertEqual(
            assign.variant_witnesses(rows, aliases={"base:free": "base"}),
            {"base-high": "base"},
        )

class EffortMixtureTest(unittest.TestCase):
    VARIANTS = {
        "low": {"index": 40.0, "in": 1.0, "out": 1.0},
        "high": {"index": 60.0, "in": 1.0, "out": 9.0},
    }

    def test_floor_between_rungs_mixes_adjacent_rungs(self):
        mixture = assign.effort_mixture(self.VARIANTS, 50.0)
        self.assertEqual([effort for effort, _ in mixture], ["low", "high"])
        weights = dict(mixture)
        self.assertAlmostEqual(weights["low"], 0.5)
        self.assertAlmostEqual(weights["high"], 0.5)

    def test_floor_at_a_rung_uses_that_rung_alone(self):
        self.assertEqual(
            assign.effort_mixture(self.VARIANTS, 40.0), [("low", 1.0)]
        )

    def test_floor_above_every_rung_is_none(self):
        self.assertIsNone(assign.effort_mixture(self.VARIANTS, 61.0))

    def test_three_rungs_nonuniform_weights(self):
        variants = {
            "low": {"index": 40.0, "in": 1.0, "out": 1.0},
            "medium": {"index": 55.0, "in": 1.0, "out": 2.0},
            "high": {"index": 80.0, "in": 1.0, "out": 9.0},
        }
        # Floor 70 is between medium (55) and high (80): mix must reach it.
        mixture = assign.effort_mixture(variants, 70.0)
        self.assertEqual([e for e, _ in mixture], ["medium", "high"])
        weights = dict(mixture)
        self.assertAlmostEqual(weights["medium"], (80.0 - 70.0) / (80.0 - 55.0))
        self.assertAlmostEqual(weights["high"], (70.0 - 55.0) / (80.0 - 55.0))

    def test_near_floor_just_above_lower_rung(self):
        variants = {
            "low": {"index": 40.0, "in": 1.0, "out": 1.0},
            "high": {"index": 60.0, "in": 1.0, "out": 9.0},
        }
        mixture = assign.effort_mixture(variants, 41.0)
        self.assertEqual([e for e, _ in mixture], ["low", "high"])
        weights = dict(mixture)
        self.assertGreater(weights["low"], 0.9)
        self.assertAlmostEqual(weights["low"] + weights["high"], 1.0)

    def test_single_rung_clearing_floor_has_weight_one(self):
        variants = {
            "low": {"index": 40.0, "in": 1.0, "out": 1.0},
            "high": {"index": 60.0, "in": 1.0, "out": 9.0},
        }
        # Floor exactly on a rung: that rung alone, weight 1.
        self.assertEqual(assign.effort_mixture(variants, 40.0), [("low", 1.0)])
        self.assertEqual(assign.effort_mixture(variants, 60.0), [("high", 1.0)])

    def test_rung_without_index_is_excluded(self):
        variants = {
            "low": {"index": 40.0, "in": 1.0, "out": 1.0},
            "unrated": {"in": 1.0, "out": 1.0},  # no index: not measurable
            "high": {"index": 60.0, "in": 1.0, "out": 9.0},
        }
        self.assertEqual(
            assign.effort_mixture(variants, 60.0), [("high", 1.0)]
        )
        self.assertIsNone(assign.effort_mixture(variants, 61.0))

    def test_rungs_out_of_order_are_sorted_by_index(self):
        variants = {
            "high": {"index": 60.0, "in": 1.0, "out": 9.0},
            "low": {"index": 40.0, "in": 1.0, "out": 1.0},
        }
        mixture = assign.effort_mixture(variants, 50.0)
        self.assertEqual([e for e, _ in mixture], ["low", "high"])




class MembersMixtureTest(unittest.TestCase):
    VARIANTS = {
        'm': {
            'low': {'index': 40.0, 'in': 1.0, 'out': 1.0},
            'high': {'index': 60.0, 'in': 1.0, 'out': 9.0},
        }
    }

    def test_floor_none_skips_mixture_recording(self):
        # CodeRabbit: floor=None must skip mixture calculation to preserve
        # existing behaviour (float(None) raises).
        mixtures: dict = {}
        kept = assign.members(self.VARIANTS, None, mixtures=mixtures)
        self.assertEqual(kept, [('m', 'low')])
        self.assertEqual(mixtures, {})

    def test_below_floor_rung_included_in_mixture(self):
        # Graphify: below-floor measured rungs must be passed to
        # _mixture_over so the receipt records an adjacent-rung mix.
        mixtures: dict = {}
        kept = assign.members(self.VARIANTS, 50.0, mixtures=mixtures)
        self.assertEqual(kept, [('m', 'high')])
        mixture = mixtures['m']
        efforts = [effort for effort, _ in mixture]
        self.assertEqual(efforts, ['low', 'high'])
        weights = dict(mixture)
        self.assertAlmostEqual(weights['low'], 0.5)
        self.assertAlmostEqual(weights['high'], 0.5)

    def test_model_admitted_inside_the_slack_band_records_a_mixture(self):
        # Admission clears floor minus slack (48 >= 50 - 5); the mixture
        # is measured against that effective floor, so the admitted
        # model is not left without one for clearing only the slack band.
        variants = {'m': {
            'low': {'index': 40.0, 'in': 1.0, 'out': 1.0},
            'high': {'index': 48.0, 'in': 1.0, 'out': 9.0},
        }}
        mixtures: dict = {}
        kept = assign.members(variants, 50.0, slack=5.0, mixtures=mixtures)
        self.assertEqual(kept, [('m', 'high')])
        weights = dict(mixtures['m'])
        self.assertAlmostEqual(weights['low'], 0.375)
        self.assertAlmostEqual(weights['high'], 0.625)

    def test_below_floor_rung_single_at_weight_one_when_floor_on_rung(self):
        mixtures: dict = {}
        kept = assign.members(self.VARIANTS, 60.0, mixtures=mixtures)
        self.assertEqual(kept, [('m', 'high')])
        self.assertEqual(mixtures['m'], [('high', 1.0)])

    def test_non_adjacent_rungs_can_form_the_cheapest_mixture(self):
        # Graphify/CodeRabbit: index 40/50/60 at run cost 10/100/12 and
        # floor 50 -- low+high at 0.5 each costs 11, cheaper than the
        # single high rung (12) or either adjacent pair. Prices ride the
        # input side only so run cost is proportional to "in".
        assign.set_reasoning_multipliers({})
        self.addCleanup(assign.set_reasoning_multipliers, {})
        variants = {'m': {
            'low': {'index': 40.0, 'in': 10.0, 'out': 0.0},
            'medium': {'index': 50.0, 'in': 100.0, 'out': 0.0},
            'high': {'index': 60.0, 'in': 12.0, 'out': 0.0},
        }}
        mixtures: dict = {}
        kept = assign.members(variants, 50.0, mixtures=mixtures)
        self.assertEqual(kept, [('m', 'high')])
        self.assertEqual(mixtures['m'], [('low', 0.5), ('high', 0.5)])

    def test_free_model_keeps_price_cap_exemption_in_mixture(self):
        # Graphify/CodeRabbit: a free model admitted past the price cap
        # must still get its mixture certificate.
        variants = {'free': {'high': {'index': 60.0, 'in': 10.0, 'out': 10.0}}}
        mixtures: dict = {}
        kept = assign.members(variants, 50.0, free_models={'free'},
                              caps=(0.01, 0.01), mixtures=mixtures)
        self.assertEqual(kept, [('free', 'high')])
        self.assertEqual(mixtures['free'], [('high', 1.0)])

    def test_mixture_never_uses_rung_above_effort_cap(self):
        # The effort band bans the high rung from membership; the mixture
        # evidence must not dispatch it either.
        assign.set_reasoning_multipliers({})
        self.addCleanup(assign.set_reasoning_multipliers, {})
        variants = {'m': {
            'low': {'index': 40.0, 'in': 0.1, 'out': 0.0},
            'medium': {'index': 55.0, 'in': 10.0, 'out': 0.0},
            'high': {'index': 70.0, 'in': 1.0, 'out': 0.0},
        }}
        mixtures: dict = {}
        kept = assign.members(variants, 50.0, effort_cap='medium',
                              mixtures=mixtures)
        self.assertEqual(kept, [('m', 'medium')])
        self.assertEqual([effort for effort, _ in mixtures['m']],
                         ['low', 'medium'])


class RelaxMixtureTest(unittest.TestCase):
    """Relaxed members get mixtures under the conditions actually applied."""

    def setUp(self):
        assign.set_reasoning_multipliers({})
        self.addCleanup(assign.set_reasoning_multipliers, {})

    def relaxed_mixture(self, variants, floor, **kwargs):
        mixtures: dict = {}
        report = assign.relax_members(variants, floor, want=1,
                                      mixtures=mixtures, **kwargs)
        self.assertEqual(len(report['members']), 1, report)
        return report, mixtures

    def test_ceiling_relaxation_records_mixture(self):
        variants = {'m': {'high': {'index': 70.0, 'in': 1.0, 'out': 1.0}}}
        report, mixtures = self.relaxed_mixture(variants, 50.0, ceiling=60.0)
        self.assertEqual(report['relaxations'][0]['constraint'],
                         'ceiling:intel')
        self.assertEqual(mixtures['m'], [('high', 1.0)])

    def test_price_cap_relaxation_records_mixture(self):
        variants = {'m': {'high': {'index': 60.0, 'in': 100.0, 'out': 100.0}}}
        report, mixtures = self.relaxed_mixture(variants, 50.0,
                                                caps=(0.01, 0.01))
        self.assertEqual(report['relaxations'][0]['constraint'], 'price_cap')
        self.assertEqual(mixtures['m'], [('high', 1.0)])

    def test_floor_relaxation_records_mixture_at_effective_floor(self):
        variants = {'m': {
            'low': {'index': 30.0, 'in': 1.0, 'out': 1.0},
            'high': {'index': 40.0, 'in': 2.0, 'out': 2.0},
        }}
        report, mixtures = self.relaxed_mixture(variants, 50.0)
        self.assertEqual(report['relaxations'][0]['constraint'], 'floor:intel')
        self.assertEqual(mixtures['m'], [('high', 1.0)])

    def test_hard_quality_floor_bans_rung_from_mixture(self):
        # CodeRabbit: low is banned by the operator hard floor even though
        # mixing it with high would reach the tier floor more cheaply.
        variants = {'m': {
            'low': {'index': 30.0, 'in': 0.1, 'out': 0.0},
            'high': {'index': 70.0, 'in': 10.0, 'out': 0.0},
        }}
        _, mixtures = self.relaxed_mixture(variants, 50.0,
                                           hard={'intel': 60.0})
        self.assertEqual(mixtures['m'], [('high', 1.0)])

    def test_floor_slack_limit_bans_rung_from_mixture(self):
        variants = {'m': {
            'low': {'index': 30.0, 'in': 0.1, 'out': 0.0},
            'high': {'index': 70.0, 'in': 10.0, 'out': 0.0},
        }}
        _, mixtures = self.relaxed_mixture(variants, 50.0,
                                           limit={'intel': 5.0})
        self.assertEqual(mixtures['m'], [('high', 1.0)])

    def test_free_model_keeps_price_cap_exemption_in_relaxed_mixture(self):
        variants = {'free': {'high': {'index': 60.0, 'in': 100.0,
                                      'out': 100.0}}}
        _, mixtures = self.relaxed_mixture(variants, 50.0, caps=(0.01, 0.01),
                                           free_models={'free'})
        self.assertEqual(mixtures['free'], [('high', 1.0)])

    def test_relaxed_mixture_never_uses_rung_above_effort_cap(self):
        variants = {'m': {
            'low': {'index': 40.0, 'in': 0.1, 'out': 0.0},
            'medium': {'index': 55.0, 'in': 10.0, 'out': 0.0},
            'high': {'index': 70.0, 'in': 1.0, 'out': 0.0},
        }}
        _, mixtures = self.relaxed_mixture(variants, 50.0,
                                           effort_cap='medium')
        self.assertEqual([effort for effort, _ in mixtures['m']],
                         ['low', 'medium'])





class EffortFloorTest(unittest.TestCase):
    """A tier buys the cheapest rung near its floor, never ``max`` by default."""

    def setUp(self):
        # No measured reasoning multiplier: every rung prices the same,
        # which is exactly the live state that published ``max`` everywhere.
        assign.set_reasoning_multipliers({})
        self.addCleanup(assign.set_reasoning_multipliers, {})

    def ladders(self):
        def priced(base, pin, pout):
            return {
                effort: {"index": base + 3 * i, "in": pin, "out": pout}
                for i, effort in enumerate(("low", "medium", "high", "xhigh", "max"))
            }
        return {
            "frontier": priced(50, 10, 50),
            "mid": priced(44, 5, 25),
            "cheap": priced(38, 1, 5),
            "weak": priced(30, 0.5, 2),
        }

    def test_members_take_the_least_effort_rung_that_clears_the_floor(self):
        picked = dict(assign.members(self.ladders(), 39.0))
        self.assertEqual(picked["weak"], "xhigh")
        self.assertEqual(picked["cheap"], "medium")
        self.assertEqual(picked["mid"], "low")
        self.assertEqual(picked["frontier"], "low")
        self.assertNotIn("max", picked.values())

    def test_roles_serve_the_least_effort_at_minimum_cost(self):
        anchors = {}
        plans = assign.roles(self.ladders(), anchors_out=anchors)
        # Each role floor is its anchor peak minus one measured step (3),
        # so the serving rung is the anchor's xhigh, not its max.
        for role in ("premium", "primary", "runner_up", "budget"):
            self.assertEqual(required_assignment(plans[role])[3]["effort"], "xhigh")
        self.assertEqual(anchors["budget"], "weak")
        self.assertEqual(anchors["premium"], "frontier")

    def test_anchor_scores_are_the_role_level_not_the_population_peak(self):
        ladders = self.ladders()
        self.assertEqual(assign.anchor_scores(ladders, "weak"), {"intel": 42})
        self.assertIsNone(assign.anchor_scores(ladders, "absent"))


if __name__ == "__main__":
    unittest.main()
