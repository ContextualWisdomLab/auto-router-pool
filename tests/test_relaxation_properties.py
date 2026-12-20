import itertools
import random
import unittest

from auto_router_pool import optimize


class ElasticMembershipPropertyTest(unittest.TestCase):
    """Generated small programs are checked against exhaustive enumeration."""

    def instances(self):
        rng = random.Random(173)
        for _ in range(64):
            floor = {"x": rng.randrange(4, 10), "y": rng.randrange(4, 10)}
            ceiling = {
                dimension: value + rng.randrange(0, 3)
                for dimension, value in floor.items()
            }
            rungs = [
                optimize.Rung(
                    model,
                    effort,
                    {dimension: rng.randrange(0, 13) for dimension in floor},
                    cost=float(rng.randrange(1, 5)),
                    banned="operator_ban" if rng.random() < 0.15 else None,
                )
                for model in ("a", "b", "c")
                for effort in ("low", "high")
            ]
            yield rungs, floor, ceiling, rng.randrange(1, 5)

    @staticmethod
    def exhaustive(rungs, floor, ceiling, want):
        by_model = {
            model: [rung for rung in rungs if rung.model == model and not rung.banned]
            for model in sorted({rung.model for rung in rungs})
        }
        admissible = {model for model, choices in by_model.items() if choices}
        target = min(want, len(admissible))
        objectives = []
        for selection in itertools.product(
            *([None, *by_model[model]] for model in sorted(by_model))
        ):
            chosen = [rung for rung in selection if rung is not None]
            if len(chosen) < target:
                continue
            floor_slack = sum(
                max([floor[dimension] - rung.scores[dimension] for rung in chosen] + [0])
                for dimension in floor
            )
            ceiling_slack = sum(
                max([rung.scores[dimension] - ceiling[dimension] for rung in chosen] + [0])
                for dimension in ceiling
            )
            objectives.append((floor_slack, ceiling_slack))
        return target, min(objectives) if objectives else None

    @staticmethod
    def slack(report, rungs, floor, ceiling):
        selected = set(report["members"])
        chosen = [rung for rung in rungs if (rung.model, rung.effort) in selected]
        return (
            sum(
                max([floor[dimension] - rung.scores[dimension] for rung in chosen] + [0])
                for dimension in floor
            ),
            sum(
                max([rung.scores[dimension] - ceiling[dimension] for rung in chosen] + [0])
                for dimension in ceiling
            ),
        )

    def test_generated_instances_are_feasible_or_name_the_unrelaxable_constraint(self):
        for rungs, floor, ceiling, want in self.instances():
            with self.subTest(floor=floor, ceiling=ceiling, want=want):
                report = optimize.relax_membership(
                    rungs, floor, ceiling=ceiling, want=want
                )
                target, optimum = self.exhaustive(rungs, floor, ceiling, want)
                if target < want:
                    self.assertIn(
                        report["status"], {"unrelaxable", "relaxed_short"}
                    )
                    self.assertEqual(report["unrelaxable"][0]["constraint"], "min_members")
                    self.assertEqual(report["unrelaxable"][0]["short_by"], want - target)
                else:
                    self.assertIn(report["status"], {"feasible", "relaxed"})
                    self.assertEqual(report["unrelaxable"], [])
                    self.assertIsNotNone(optimum)

    def test_generated_relaxations_are_minimal_and_deterministic(self):
        for rungs, floor, ceiling, want in self.instances():
            with self.subTest(floor=floor, ceiling=ceiling, want=want):
                first = optimize.relax_membership(
                    rungs, floor, ceiling=ceiling, want=want
                )
                reordered = optimize.relax_membership(
                    list(reversed(rungs)), floor, ceiling=ceiling, want=want
                )
                self.assertEqual(first, reordered)
                target, optimum = self.exhaustive(rungs, floor, ceiling, want)
                if target:
                    self.assertEqual(self.slack(first, rungs, floor, ceiling), optimum)

    def test_safety_bans_are_never_elastic(self):
        reasons = (
            "tools_unsupported", "modality_unsupported", "retired",
            "operator_ban", "budget_blocked", "quality_floor:reasoning",
        )
        rungs = [
            optimize.Rung(
                reason, "max", {"x": 100.0}, banned=reason
            )
            for reason in reasons
        ]
        report = optimize.relax_membership(rungs, {"x": 10.0}, want=2)
        self.assertEqual(report["members"], [])
        self.assertEqual(report["status"], "unrelaxable")
        self.assertEqual(report["unrelaxable"][0]["reasons"], sorted(reasons))
