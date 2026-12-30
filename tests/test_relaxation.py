"""Properties of the tier-membership relaxation and the capacity figure.

``hypothesis`` is not a dependency of this project, so the properties are
checked against a brute-force oracle over many small seeded instances: every
subset of admissible rungs is enumerated, which is exhaustive for each
instance and fast because the instances are small.
"""
from __future__ import annotations

import itertools
import random
import unittest

from auto_router_pool import assign, limits, optimize
from auto_router_pool.optimize import Rung

TOLERANCE = 1e-5


def _weight(scale, dimension):
    step = float((scale or {}).get(dimension) or 0.0)
    return 1.0 / step if step > 0 else 1.0


def _admissible(rung, floor, slack, limit):
    """The column bans ``relax_membership`` applies, restated independently."""
    if rung.banned is not None:
        return False
    if any(d not in rung.scores for d in floor):
        return False
    for dimension, bound in (limit or {}).items():
        if dimension in floor:
            gap = floor[dimension] - slack.get(dimension, 0.0) - rung.scores[dimension]
            if gap > bound + 1e-12:
                return False
    return True


def _cost(chosen, floor, slack, ceiling, scale, usable=(), limit=None):
    """``(scalarised, money, floor slack, ceiling slack)`` (ADR 0034)."""
    floor_cost = sum(
        max([floor[d] - slack.get(d, 0.0) - r.scores[d] for r in chosen] + [0.0])
        * _weight(scale, d)
        for d in floor
    )
    ceil_cost = sum(
        max([r.scores[d] - ceiling[d] for r in chosen if d in r.scores] + [0.0])
        * _weight(scale, d)
        for d in ceiling
    )
    money = sum(float(r.cost) for r in chosen)
    scalarised = money
    for d in floor:
        ratios = [float(r.cost) / float(r.scores[d]) for r in usable
                  if float(r.scores.get(d) or 0.0) > 0]
        lam = max(ratios) / max(1, len(floor)) if ratios else 0.0
        scalarised += lam * max(
            [floor[d] - slack.get(d, 0.0) - r.scores[d] for r in chosen] + [0.0])
    unlimited = sum(
        max([floor[d] - slack.get(d, 0.0) - r.scores[d] for r in chosen] + [0.0])
        * _weight(scale, d) for d in floor if d not in (limit or {}))
    return unlimited, scalarised, money, floor_cost, ceil_cost


def _oracle(rungs, floor, slack, ceiling, scale, want, fixed, limit):
    """Lexicographic optimum of (scalarised, money, slack, ceiling)."""
    usable = [r for r in rungs if _admissible(r, floor, slack, limit)]
    models = sorted({r.model for r in usable})
    target = min(want, len(models))
    pinned = set(fixed)
    options = [[None] + [r for r in usable if r.model == m] for m in models]
    best = None
    for pick in itertools.product(*options):
        chosen = [r for r in pick if r is not None]
        if len(chosen) < target:
            continue
        if not pinned <= {(r.model, r.effort) for r in chosen}:
            continue
        value = _cost(chosen, floor, slack, ceiling, scale, usable, limit)
        if best is None or value < best:
            best = value
    return target, best


def _report_cost(report, scale):
    objective = report["objective"]
    return (objective["unlimited_slack_steps"], objective["scalarised"],
            objective["money"], objective["floor_slack_steps"],
            objective["ceiling_slack_steps"])


def _instance(seed):
    """A small random roster: up to 4 models, 1-2 rungs, 1-2 constructs."""
    rng = random.Random(seed)
    dims = ["a", "b"][: rng.randint(1, 2)]
    rungs = []
    for model in "wxyz"[: rng.randint(1, 4)]:
        for effort in ("low", "high")[: rng.randint(1, 2)]:
            scores = {d: float(rng.randint(0, 10)) for d in dims if rng.random() > 0.1}
            banned = rng.choice([None] * 6 + ["contract", "availability_zero"])
            rungs.append(Rung(model, effort, scores, cost=rng.random(),
                              capacity=(rng.randint(0, 50), rng.randint(0, 5000)),
                              banned=banned))
    floor = {d: float(rng.randint(3, 10)) for d in dims}
    slack = {d: float(rng.choice([0, 0, 1])) for d in dims}
    ceiling = {d: floor[d] + rng.randint(0, 3) for d in dims if rng.random() > 0.5}
    scale = {d: float(rng.choice([0, 1, 2])) for d in dims}
    limit = {d: float(rng.randint(0, 6)) for d in dims if rng.random() > 0.4}
    want = rng.randint(1, 3)
    return rungs, floor, slack, ceiling, scale, want, limit


class RelaxMembershipPropertyTest(unittest.TestCase):
    SEEDS = range(250)

    def test_relaxation_is_minimal_and_never_touches_safety_rows(self):
        for seed in self.SEEDS:
            rungs, floor, slack, ceiling, scale, want, limit = _instance(seed)
            # A member the strict program admitted is fixed: pick one
            # admissible rung that already clears the floor, if any.
            clear = [
                r for r in rungs if _admissible(r, floor, slack, limit)
                and all(r.scores[d] >= floor[d] - slack[d] for d in floor)
                and all(r.scores.get(d, 0) <= ceiling[d] for d in ceiling)
            ]
            fixed = [(clear[0].model, clear[0].effort)] if clear and seed % 2 else []
            with self.subTest(seed=seed):
                report = optimize.relax_membership(
                    rungs, floor, slack, ceiling, want=want, scale=scale,
                    fixed=fixed, limit=limit,
                )
                target, best = _oracle(
                    rungs, floor, slack, ceiling, scale, want, fixed, limit,
                )
                self.assertEqual(report["target"], target)
                members = report["members"]
                by_key = {(r.model, r.effort): r for r in rungs}
                # Safety rows: a banned or measurement-less column is never chosen.
                for key in members:
                    self.assertTrue(_admissible(by_key[key], floor, slack, limit), key)
                # One rung per model, and enough members.
                self.assertEqual(len({m for m, _ in members}), len(members))
                self.assertGreaterEqual(len(members), target)
                # Fixed members keep their rung.
                for key in fixed:
                    self.assertIn(key, members)
                if not target:
                    self.assertEqual(members, [])
                    continue
                self.assertIsNotNone(best)
                assert best is not None
                got = _report_cost(report, scale)
                # Money first, then performance: the whole lexicographic
                # objective equals the enumerated optimum, and the
                # Pareto improvement program proves no admissible
                # membership dominates the chosen one.
                for index in range(5):
                    self.assertAlmostEqual(got[index], best[index], delta=1e-4)
                self.assertLessEqual(report["pareto"]["improvement"], 1e-6)
                if want > target:
                    self.assertEqual(report["unrelaxable"][0]["short_by"], want - target)

    def test_feasible_program_needs_no_relaxation(self):
        rungs = [Rung("x", "high", {"a": 8.0}), Rung("y", "high", {"a": 9.0})]
        report = optimize.relax_membership(rungs, {"a": 7.0}, want=2)
        self.assertEqual(report["status"], "feasible")
        self.assertEqual(report["relaxations"], [])
        self.assertEqual(sorted(report["members"]), [("x", "high"), ("y", "high")])

    def test_ceiling_widens_before_floor(self):
        # One model above the cell, one below the floor: the ceiling is the
        # cheaper relaxation, so the floor is kept.
        rungs = [
            Rung("in", "high", {"a": 5.0}),
            Rung("above", "high", {"a": 7.0}),
            Rung("below", "high", {"a": 3.0}),
        ]
        report = optimize.relax_membership(
            rungs, {"a": 5.0}, ceiling={"a": 6.0}, want=2,
        )
        self.assertEqual(report["status"], "relaxed")
        self.assertEqual([e["constraint"] for e in report["relaxations"]], ["ceiling:a"])
        self.assertIn(("above", "high"), report["members"])

    def test_capacity_breaks_a_quality_tie(self):
        rungs = [
            Rung("anchor", "high", {"a": 9.0}),
            Rung("slow", "high", {"a": 4.0}, capacity=(10, 100)),
            Rung("fast", "high", {"a": 4.0}, capacity=(100, 1000)),
        ]
        report = optimize.relax_membership(rungs, {"a": 8.0}, want=2)
        self.assertIn(("fast", "high"), report["members"])

    def test_no_admissible_candidate_is_unrelaxable_with_reasons(self):
        rungs = [
            Rung("x", "high", {"a": 9.0}, banned="contract"),
            Rung("y", "high", {}),
        ]
        report = optimize.relax_membership(rungs, {"a": 5.0}, want=2)
        self.assertEqual(report["status"], "unrelaxable")
        self.assertEqual(report["unrelaxable"][0]["reasons"], ["contract", "missing_measure"])
        self.assertEqual(report["unrelaxable"][0]["excluded"],
                         {"x": ["contract"], "y": ["missing_measure"]})

    def test_zero_want_is_trivially_feasible(self):
        report = optimize.relax_membership([], {"a": 1.0}, want=0)
        self.assertEqual(report["status"], "feasible")

    def test_relaxed_short_when_some_models_are_barred(self):
        rungs = [
            Rung("x", "high", {"a": 3.0}),
            Rung("y", "high", {"a": 9.0}, banned="availability_zero"),
        ]
        report = optimize.relax_membership(rungs, {"a": 5.0}, want=2)
        self.assertEqual(report["status"], "relaxed_short")
        self.assertEqual(report["members"], [("x", "high")])

    def test_floor_limit_bars_a_model_weaker_than_the_tier_below(self):
        rungs = [Rung("x", "high", {"a": 9.0}), Rung("y", "high", {"a": 2.0})]
        report = optimize.relax_membership(
            rungs, {"a": 8.0}, want=2, limit={"a": 3.0, "unused": 1.0},
        )
        self.assertEqual(report["members"], [("x", "high")])
        self.assertIn("floor_limit:a", report["unrelaxable"][0]["reasons"])

    def test_fixed_member_banned_by_floor_limit_is_reported(self):
        # y is the strict placement's fixed member, but its score sits below
        # the anchor bound so the floor_limit row pins its column at zero and
        # the tier is filled with x alone. The ban is named explicitly instead
        # of swapping the fixed member out silently.
        rungs = [Rung("x", "high", {"a": 9.0}), Rung("y", "high", {"a": 2.0})]
        report = optimize.relax_membership(
            rungs, {"a": 8.0}, want=1, limit={"a": 3.0},
            fixed=[("y", "high")],
        )
        self.assertEqual(report["members"], [("x", "high")])
        fixed_entry = next(
            e for e in report["unrelaxable"] if e["constraint"] == "fixed_ban"
        )
        self.assertEqual(fixed_entry["excluded"], {"y": ["floor_limit:a"]})
        self.assertEqual(report["status"], "feasible")

    def test_fixed_ban_is_not_a_shortfall_when_a_relaxed_member_fills_the_tier(self):
        report = optimize.relax_membership(
            [Rung("fixed", "high", {"a": 2.0}), Rung("other", "high", {"a": 7.0})],
            {"a": 8.0}, want=1, limit={"a": 3.0}, fixed=[("fixed", "high")],
        )
        self.assertEqual(report["members"], [("other", "high")])
        self.assertEqual(report["status"], "relaxed")
        self.assertEqual(report["unrelaxable"][0]["constraint"], "fixed_ban")

    def test_shortfall_names_banned_efforts_without_excluding_admitted_model(self):
        report = optimize.relax_membership([
            Rung("x", "high", {"a": 6.0}),
            Rung("x", "low", {"a": 6.0}, banned="unsupported_effort"),
            Rung("y", "high", {"a": 6.0}, banned="contract"),
        ], {"a": 5.0}, want=2)
        gap = report["unrelaxable"][0]
        self.assertEqual(gap["reasons"], ["contract", "unsupported_effort"])
        self.assertEqual(gap["excluded"], {"y": ["contract"]})
        self.assertEqual(report["members"], [("x", "high")])

    def test_without_a_solver_the_report_is_unresolved(self):
        from unittest import mock

        with mock.patch.object(optimize, "_solver", return_value=None):
            report = optimize.relax_membership(
                [Rung("x", "high", {"a": 1.0})], {"a": 5.0}, want=1,
            )
        self.assertEqual(report["status"], "unresolved")

    def test_a_failed_stage_is_unresolved_not_raised(self):
        from unittest import mock

        solver = optimize._solver()
        assert solver is not None
        milp, bounds, constraint = solver

        def failing(*args, **kwargs):
            result = milp(*args, **kwargs)
            result.success = False
            return result

        with mock.patch.object(optimize, "_solver", return_value=(failing, bounds, constraint)):
            report = optimize.relax_membership(
                [Rung("x", "high", {"a": 1.0})], {"a": 5.0}, want=1,
            )
        self.assertEqual(report["status"], "unresolved")


def _ladder(index, dims=None, cin=1.0, cout=1.0, effort="max"):
    entry = {"index": index, "in": cin, "out": cout}
    if dims:
        entry["dims"] = dims
    return {effort: entry}


class RelaxMembersTest(unittest.TestCase):
    MIX = {"in": 1.0, "out": 1.0}

    def test_safety_rows_are_never_relaxed(self):
        ladders = {
            "anchor": _ladder(60.0),
            "rejected": _ladder(55.0),
            "cooling": _ladder(55.0),
            "wrong_effort": _ladder(55.0),
            "below_hard": _ladder(55.0, dims={"intel": 55.0, "code": 1.0}),
            "allowed": _ladder(40.0),
        }
        report = assign.relax_members(
            ladders, 59.0, self.MIX,
            admit=lambda name: ["tools_unsupported"] if name == "rejected" else [],
            unavailable={"cooling"},
            effort_support={"wrong_effort": {"low"}},
            hard={"code": 5.0},
            want=2,
        )
        names = [model for model, _ in report["members"]]
        self.assertNotIn("rejected", names)
        self.assertNotIn("cooling", names)
        self.assertNotIn("wrong_effort", names)
        self.assertNotIn("below_hard", names)

    def test_hard_floor_bans_rungs_without_the_measure(self):
        ladders = {"a": _ladder(60.0), "b": _ladder(50.0)}
        report = assign.relax_members(ladders, 59.0, self.MIX, hard={"code": 1.0}, want=2)
        self.assertEqual(report["status"], "unrelaxable")
        self.assertEqual(report["members"], [])

    def test_price_cap_stands_while_the_tier_can_fill(self):
        # ADR 0034: the price-per-index cap is a cost constraint. A dear
        # model that clears the floor does not outbid it with strength;
        # the floor relaxes to the cheaper sufficient member instead.
        ladders = {
            "cheap": _ladder(60.0, cin=0.1, cout=0.1),
            "dear": _ladder(60.0, cin=100.0, cout=100.0),
            "weak": _ladder(40.0, cin=0.1, cout=0.1),
        }
        report = assign.relax_members(
            ladders, 59.0, self.MIX, caps=(0.01, 0.01), want=2,
            allow=lambda name: bool(name),
        )
        self.assertNotIn(
            "price_cap", [e["constraint"] for e in report["relaxations"]])
        self.assertEqual(sorted(m for m, _ in report["members"]), ["cheap", "weak"])
        self.assertEqual(report["status"], "relaxed")
        self.assertLessEqual(report["pareto"]["improvement"], 1e-6)

    def test_cap_relaxation_that_still_falls_short_reports_both_facts(self):
        report = assign.relax_members(
            {"dear": _ladder(60.0, cin=100, cout=100)}, 59.0, self.MIX,
            caps=(0.01, 0.01), want=2,
        )
        self.assertEqual(report["members"], [("dear", "max")])
        self.assertEqual(report["relaxations"][0]["constraint"], "price_cap")
        self.assertEqual(report["unrelaxable"][0]["short_by"], 1)
        self.assertEqual(report["status"], "relaxed_short")

    def test_unsolved_uncapped_program_cannot_displace_the_capped_result(self):
        from unittest import mock

        original = optimize.relax_membership
        attempts = []

        def solve(*args, **kwargs):
            result = original(*args, **kwargs)
            attempts.append(result)
            if len(attempts) == 2:
                result.update(status="unresolved", members=[], relaxations=[])
            return result

        with mock.patch.object(optimize, "relax_membership", side_effect=solve):
            report = assign.relax_members(
                {"cheap": _ladder(60.0, cin=0.1, cout=0.1), "dear": _ladder(60.0)},
                59.0, self.MIX, caps=(0.01, 0.01), want=2,
            )
        self.assertEqual(len(attempts), 2)
        self.assertEqual(report["members"], [("cheap", "max")])
        self.assertEqual(report["status"], "unrelaxable")

    def test_price_cap_kept_when_dropping_it_does_not_help(self):
        ladders = {
            "cheap": _ladder(60.0, cin=0.1, cout=0.1),
            "weak": _ladder(40.0, cin=0.1, cout=0.1),
        }
        report = assign.relax_members(ladders, 59.0, self.MIX, caps=(1.0, 1.0), want=2)
        self.assertNotIn("price_cap", [e["constraint"] for e in report["relaxations"]])

    def test_allow_and_vector_floor(self):
        ladders = {
            "a": _ladder(60.0, dims={"code": 9.0}),
            "b": _ladder(60.0, dims={"code": 4.0}),
            "media": _ladder(60.0, dims={"code": 9.0}),
        }
        report = assign.relax_members(
            ladders, {"code": 8.0}, self.MIX, want=2,
            allow=lambda name: name != "media", scale={"code": 1.0},
            capacity={"b": (10.0, 1000.0)},
        )
        self.assertEqual(sorted(m for m, _ in report["members"]), ["a", "b"])
        self.assertEqual(report["relaxations"][0], {
            "constraint": "floor:code", "amount": 4.0,
            "reason": "fewer than 2 models clear the floor",
        })


class RelaxMembersStrictParityTest(unittest.TestCase):
    """The widened program admits nothing the strict ``members`` would ban."""

    MIX = {"in": 1.0, "out": 1.0}

    def test_unmeasured_price_is_banned_unless_free(self):
        ladders = {
            "anchor": _ladder(60.0),
            "unpriced": {"max": {"index": 59.0}},
            "freebie": {"max": {"index": 58.0}},
        }
        report = assign.relax_members(ladders, 59.5, self.MIX, want=3)
        names = [m for m, _ in report["members"]]
        self.assertNotIn("unpriced", names)
        self.assertNotIn("freebie", names)
        self.assertIn("missing_measure", report["unrelaxable"][0]["reasons"])
        report = assign.relax_members(
            ladders, 59.5, self.MIX, want=3, free_models={"freebie"},
        )
        self.assertIn("freebie", [m for m, _ in report["members"]])
        self.assertNotIn("unpriced", [m for m, _ in report["members"]])

    def test_free_member_keeps_its_price_cap_exemption(self):
        ladders = {
            "free-a": _ladder(60.0, cin=100.0, cout=100.0),
            "b": _ladder(59.0, cin=0.1, cout=0.1),
        }
        report = assign.relax_members(
            ladders, 59.5, self.MIX, caps=(1.0, 1.0), want=2,
            free_models={"free-a"}, fixed=[("free-a", "max")],
        )
        self.assertIn(("free-a", "max"), report["members"])
        self.assertNotIn("price_cap", [e["constraint"] for e in report["relaxations"]])

    def test_dropping_the_price_cap_keeps_the_zero_index_ban(self):
        # ``members`` bans a rung with no measured index whenever caps apply;
        # dropping the cap as a relaxation drops only the cap, so the
        # zero-index ban must survive it.
        ladders = {
            "dear": _ladder(80.0, dims={"code": 80.0}, cin=100.0, cout=100.0),
            "unmeasured": {"max": {"index": 0.0, "in": 1.0, "out": 1.0,
                                   "dims": {"code": 80.0}}},
        }
        report = assign.relax_members(
            ladders, {"code": 70.0}, self.MIX, caps=(0.01, 0.01), want=2,
        )
        self.assertEqual(report["members"], [("dear", "max")])
        self.assertIn("unmeasured", report["unrelaxable"][0]["excluded"])
        self.assertEqual(
            report["unrelaxable"][0]["excluded"]["unmeasured"], ["price_cap"],
        )

    def test_indexless_task_member_stays_a_column(self):
        ladders = {
            "task-only": {"max": {"index": None, "in": 1.0, "out": 1.0,
                                  "dims": {"code": 70.0}}},
            "b": _ladder(50.0, dims={"code": 65.0}),
            "c": _ladder(50.0, dims={"code": 66.0}),
        }
        report = assign.relax_members(
            ladders, {"code": 68.0}, self.MIX, want=2,
            fixed=[("task-only", "max")], limit={"code": 8.0},
        )
        self.assertIn(("task-only", "max"), report["members"])
        self.assertEqual(len(report["members"]), 2)

    def test_aggregate_floor_still_rejects_indexless_rungs(self):
        ladders = {
            "task-only": {"max": {"index": None, "in": 1.0, "out": 1.0,
                                  "dims": {"code": 70.0}}},
            "a": _ladder(60.0),
        }
        report = assign.relax_members(ladders, 59.0, self.MIX, want=2)
        self.assertEqual(report["members"], [("a", "max")])


class UsableCapacityTest(unittest.TestCase):
    @staticmethod
    def row(name, ident, credential="k1", model=None, rpm=None, tpm=None,
            blocked=False, params=None):
        info = {"id": ident}
        if rpm is not None:
            info["rpm"] = rpm
        if tpm is not None:
            info["tpm"] = tpm
        if blocked:
            info["blocked"] = True
        litellm = {"model": model or f"openai/{name}", "litellm_credential_name": credential}
        litellm.update(params or {})
        return {"model_name": name, "model_info": info, "litellm_params": litellm}

    def test_shared_allowance_counts_once_and_separate_ones_add(self):
        rows = [
            self.row("g", "1", rpm=10, tpm=1000),
            self.row("g", "2", rpm=30, tpm=500),          # same credential/model
            self.row("g", "3", credential="k2", rpm=5),  # separate allowance
        ]
        figure = limits.usable_capacity(rows, ["g"])
        self.assertEqual((figure["rpm"], figure["tpm"]), (35, 1000))
        self.assertEqual(figure["allowances"], 2)

    def test_blocked_and_unmeasured_are_named_and_add_nothing(self):
        rows = [
            self.row("g", "live", rpm=10),
            self.row("g", "cool", rpm=99, blocked=True),
            self.row("g", "bare"),
            self.row("g", "param-blocked", params={"blocked": True}),
            self.row("other", "x", rpm=500),
            {"model_name": "auto", "litellm_params": {"model": "auto_router/auto"}},
            "not a row",
        ]
        figure = limits.usable_capacity(rows, ["g", "auto"])
        self.assertEqual(figure["rpm"], 10)
        self.assertEqual(figure["blocked"], ["cool", "param-blocked"])
        self.assertEqual(figure["unmeasured"], ["bare"])

    def test_measured_group_capacity_fills_missing_rates_and_raises_stale_ones(self):
        rows = [
            self.row("g", "1", rpm=10, tpm=1000),
            self.row("g", "2", rpm=20, tpm=500),
        ]
        figure = limits.usable_capacity(
            rows, ["g"], measured={"g": {"rpm": 35, "tpm": 4000, "turns": 40}},
        )
        self.assertEqual((figure["rpm"], figure["tpm"]), (35, 4000))
        self.assertEqual(figure["allowances"], 1)
        self.assertEqual(figure["unmeasured"], [])

    def test_measured_capacity_fills_a_blank_rate(self):
        rows = [self.row("g", "1", rpm=10)]
        figure = limits.usable_capacity(
            rows, ["g"], measured={"g": {"rpm": 35, "tpm": 4000, "turns": 40}},
        )
        self.assertEqual((figure["rpm"], figure["tpm"]), (35, 4000))

    def test_deployment_readings_do_not_transfer_a_cooldown_to_a_live_sibling(self):
        rows = [self.row("g", "live"), self.row("g", "cool", blocked=True)]
        figure = limits.usable_capacity(
            rows, ["g"], measured={"g": {"rpm": 500, "tpm": 8000, "turns": 40}},
            deployments={"live": {"rpm": 7, "turns": 40}, "cool": {"rpm": 493, "tpm": 8000, "turns": 40}},
        )
        self.assertEqual((figure["rpm"], figure["tpm"]), (7, 0))
        self.assertEqual(figure["blocked"], ["cool"])
        self.assertEqual(figure["unmeasured"], [])

    def test_group_readings_never_count_missing_blocked_or_thin_samples(self):
        rows = [self.row("g", "1", blocked=True), self.row("other", "2")]
        fact = {"rpm": 50, "tpm": 500}
        figure = limits.usable_capacity(
            rows, ["g", "absent", "other"],
            measured={"g": fact, "absent": fact, "other": {**fact, "turns": 1}},
        )
        self.assertEqual((figure["rpm"], figure["tpm"]), (0, 0))
        self.assertEqual(figure["unmeasured"], ["2"])

    def test_independent_measured_allowances_add_and_shared_ones_count_once(self):
        rows = [self.row("a", "1", model="one"), self.row("b", "2", model="one"),
                self.row("c", "3", model="two", tpm=100)]
        figure = limits.usable_capacity(
            rows, ["a", "b", "c"], measured={"a": {"rpm": 11, "turns": 40},
                                             "b": {"rpm": 9, "turns": 40},
                                             "c": {"rpm": 5, "tpm": 10, "turns": 40}},
            headroom=0.5,
        )
        self.assertEqual((figure["rpm"], figure["tpm"]), (8, 50))
        self.assertEqual(figure["allowances"], 2)
        self.assertEqual(figure["unmeasured"], [])

    def test_overlapping_group_evidence_is_solved_over_shared_allowances(self):
        # x+y >= 10, x+z >= 9, y+w >= 9: choosing the largest group alone
        # understates capacity; summing all three would count x and y twice.
        rows = [self.row(name, name + key, credential=key, model="same")
                for name, keys in (("a", "xy"), ("b", "xz"), ("c", "yw"))
                for key in keys]
        figure = limits.usable_capacity(
            rows, ["a", "b", "c"], measured={"a": {"rpm": 10, "turns": 40},
                                             "b": {"rpm": 9, "turns": 40},
                                             "c": {"rpm": 9, "turns": 40}},
        )
        self.assertEqual(figure["rpm"], 18)

    def test_group_total_is_not_copied_to_each_deployment_or_rounded_up(self):
        rows = [self.row("g", "1"), self.row("g", "2", credential="another")]
        figure = limits.usable_capacity(rows, ["g"], measured={"g": {"rpm": 35, "turns": 40}})
        self.assertEqual(figure["rpm"], 35)
        self.assertEqual(limits.usable_capacity(
            rows, ["g"], measured={"g": {"rpm": 35, "turns": 40}},
            deployments={"1": {"rpm": 30, "turns": 40}, "2": {"rpm": 10, "turns": 40}},
        )["rpm"], 40)

    def test_rate_stated_on_litellm_params_counts(self):
        rows = [self.row("g", "1", params={"rpm": 40})]
        figure = limits.usable_capacity(rows, ["g"])
        self.assertEqual(figure["rpm"], 40)
        self.assertEqual(figure["unmeasured"], [])

    def test_the_smaller_of_two_stated_ceilings_binds(self):
        # LiteLLM enforces either value as the ceiling, so planning on the
        # larger would overstate what the deployment can actually take.
        for info, params in ((1000, 5000), (5000, 1000)):
            with self.subTest(info=info, params=params):
                rows = [self.row("g", "1", tpm=info, params={"tpm": params})]
                self.assertEqual(limits.usable_capacity(rows, ["g"])["tpm"], 1000)

    def test_headroom_scales_down(self):
        rows = [self.row("g", "1", rpm=9, tpm=99)]
        figure = limits.usable_capacity(rows, ["g"], headroom=0.5)
        self.assertEqual((figure["rpm"], figure["tpm"]), (4, 49))
        self.assertEqual(figure["headroom"], 0.5)

    def test_allowance_falls_back_to_api_base_then_deployment(self):
        by_base = {"model_name": "g", "litellm_params": {"api_base": "http://h", "model": "m"}}
        self.assertEqual(limits._allowance_key(by_base), ("http://h", "m"))
        first = self.row("g", "d1", credential=None, rpm=10)
        second = self.row("g", "d2", credential=None, rpm=30)
        figure = limits.usable_capacity([first, second, dict(first)], ["g"])
        self.assertEqual((figure["rpm"], figure["allowances"]), (40, 2))


if __name__ == "__main__":
    unittest.main()
