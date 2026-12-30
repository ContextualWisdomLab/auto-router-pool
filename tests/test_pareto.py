"""Cost minimisation and performance maximisation as one program (ADR 0034).

The decision variable is model x reasoning_effort. A chosen combination
is correct only when the Pareto improvement program -- maximise the
normalised improvement in money and slack subject to being no dearer
and no weaker in every coordinate -- has optimum zero. A positive
optimum names a cheaper-and-better combination the solver missed.
"""
from __future__ import annotations

import unittest

from auto_router_pool import assign, optimize
from auto_router_pool.optimize import Rung


class ParetoImprovementTest(unittest.TestCase):
    # Live 2026-12-30 code-tier shape at the measured token mix:
    # astra low index 38.63 at $1.2002/run, sol low 35.91 at $0.3001,
    # terra low 25.02 at $0.1500, scarcity 116.78 on every model.
    RUNGS = [
        Rung("astra", "low", {"intel": 38.63}, cost=1.2002 * 116.78),
        Rung("sol", "low", {"intel": 35.91}, cost=0.3001 * 116.78),
        Rung("terra", "low", {"intel": 25.02}, cost=0.1500 * 116.78),
        Rung("luna", "low", {"intel": 8.92}, cost=0.0150 * 116.78),
    ]
    FLOOR = {"intel": 61.46}
    LIMIT = {"intel": 61.46 - 16.28}

    def test_cheapest_sufficient_members_win_over_strongest(self):
        report = optimize.relax_membership(
            self.RUNGS, self.FLOOR, want=2, limit=self.LIMIT)
        self.assertEqual(
            sorted(report["members"]), [("sol", "low"), ("terra", "low")])
        self.assertAlmostEqual(
            report["objective"]["money"], (0.3001 + 0.1500) * 116.78, places=6)
        self.assertLessEqual(report["pareto"]["improvement"], 1e-6)
        self.assertFalse(report["pareto"]["dominating"])

    def test_improvement_program_names_a_dominating_combination(self):
        # The pre-0034 solution sol+astra is dominated on money at no
        # worse slack only by a combination that is also stronger;
        # terra+sol is cheaper but weaker, so it is not dominance.
        # A dearer-and-weaker chosen pair must be caught exactly.
        chosen = [("astra", "low"), ("terra", "low")]
        result = optimize.pareto_improvement(
            self.RUNGS, chosen, self.FLOOR, limit=self.LIMIT)
        self.assertTrue(result["dominating"])
        self.assertGreater(result["improvement"], 0)
        # sol+terra: same weakest member (same slack), far cheaper.
        self.assertEqual(
            sorted(result["members"]), [("sol", "low"), ("terra", "low")])
        self.assertLess(result["money"], (1.2002 + 0.1500) * 116.78)
        self.assertAlmostEqual(
            result["floor_slack_steps"], 61.46 - 25.02, places=6)

    def test_improvement_is_zero_for_the_strongest_pair(self):
        result = optimize.pareto_improvement(
            self.RUNGS, [("astra", "low"), ("sol", "low")],
            self.FLOOR, limit=self.LIMIT)
        self.assertLessEqual(result["improvement"], 1e-6)
        self.assertFalse(result["dominating"])

    def test_performance_maximised_at_equal_money(self):
        rungs = [
            Rung("weak", "low", {"a": 5.0}, cost=1.0),
            Rung("strong", "low", {"a": 9.0}, cost=1.0),
            Rung("mid", "low", {"a": 7.0}, cost=1.0),
        ]
        report = optimize.relax_membership(rungs, {"a": 10.0}, want=2)
        self.assertEqual(
            sorted(report["members"]), [("mid", "low"), ("strong", "low")])
        self.assertLessEqual(report["pareto"]["improvement"], 1e-6)


class QuotaResourceConstraintTest(unittest.TestCase):
    MIX = {"in": 147.58, "out": 0.49}

    def _ladder(self, index, cin, cout):
        return {"low": {"index": index, "in": cin, "out": cout}}

    def test_dear_governed_extra_reserved_without_a_sustainable_member(self):
        # Every model carries scarcity 116.78 (one shared window), so
        # no member is sustainable; the tier keeps its two cheapest
        # members and reserves the dear governed extra.
        ladders = {
            "astra": self._ladder(38.63, 8.0, 40.0),
            "sol": self._ladder(35.91, 2.0, 10.0),
            "terra": self._ladder(25.02, 1.0, 5.0),
        }
        quota = {name: 116.78 for name in ladders}
        picked = assign.members(ladders, 20.0, self.MIX, quota=quota)
        self.assertEqual(
            sorted(model for model, _ in picked), ["sol", "terra"])

    def test_redundancy_minimum_is_never_reserved_away(self):
        ladders = {
            "astra": self._ladder(38.63, 8.0, 40.0),
            "sol": self._ladder(35.91, 2.0, 10.0),
        }
        quota = {name: 116.78 for name in ladders}
        picked = assign.members(ladders, 20.0, self.MIX, quota=quota)
        self.assertEqual(
            sorted(model for model, _ in picked), ["astra", "sol"])


class RolePerformanceStageTest(unittest.TestCase):
    def test_strongest_member_of_the_minimum_cost_set_wins(self):
        goal = optimize.Goal(
            names=["weak", "strong"],
            in_usd=[1.0, 1.0], out_usd=[0.0, 0.0],
            dims={"a": [5.0, 9.0]}, floors={"a": 5.0},
            efforts=[1.0, 1.0],
        )
        picked = optimize.choose_pool({"primary": goal})
        self.assertEqual(picked, {"primary": "strong"})

    def test_performance_never_outbids_money(self):
        goal = optimize.Goal(
            names=["cheap", "strong"],
            in_usd=[1.0, 4.0], out_usd=[0.0, 0.0],
            dims={"a": [5.0, 9.0]}, floors={"a": 5.0},
            efforts=[1.0, 1.0],
        )
        picked = optimize.choose_pool({"primary": goal})
        self.assertEqual(picked, {"primary": "cheap"})


if __name__ == "__main__":
    unittest.main()
