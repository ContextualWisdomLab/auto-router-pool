import unittest

from auto_router_pool import evaluation


def protocol(**overrides):
    value = {
        "version": 1,
        "frozen_at": "2026-12-06",
        "dataset": {
            "name": "synthetic-holdout",
            "split": "test",
            "digest": "sha256:fixture",
            "task_ids": ["t1", "t2", "t3"],
        },
        "arms": [
            {"name": "single", "mode": "single", "models": ["cheap"]},
            {"name": "cascade", "mode": "cascade", "models": ["cheap", "strong"]},
        ],
        "baseline": "single",
        "caps": {"time_s": 600, "tokens": 200000, "tool_calls": 32,
                 "cost_usd": 1.0},
        "rubric": "all required changes and no regression",
        "exclusions": ["contaminated", "broken_problem"],
        "thresholds": {"resolved_delta": 0.1, "noninferiority_margin": 0.0,
                       "alpha": 0.0},
        "bootstrap": {"resamples": 200, "seed": 7},
        "seed": 7,
    }
    value.update(overrides)
    value["digest"] = evaluation.digest(value)
    return value


def record(arm, task, attempt=1, resolved=False, cost=0.01, **extra):
    value = {
        "arm": arm,
        "task": task,
        "attempt": attempt,
        "stage": "draft",
        "resolved": resolved,
        "cost_actual": cost,
        "cost_estimated": cost,
        "duration_ms": 100,
        "violation": None,
        "missing": False,
    }
    value.update(extra)
    return value


class ProtocolTest(unittest.TestCase):
    def test_a_complete_protocol_validates(self):
        self.assertEqual(evaluation.validate(protocol())["baseline"], "single")

    def test_a_missing_threshold_is_refused(self):
        broken = protocol()
        broken["thresholds"].pop("alpha")
        broken["digest"] = evaluation.digest(broken)
        with self.assertRaisesRegex(evaluation.ProtocolError, "thresholds_missing"):
            evaluation.validate(broken)

    def test_a_changed_body_breaks_its_digest(self):
        changed = protocol()
        changed["thresholds"]["resolved_delta"] = 0.0
        with self.assertRaisesRegex(evaluation.ProtocolError, "digest_mismatch"):
            evaluation.validate(changed)

    def test_duplicate_task_ids_are_refused(self):
        broken = protocol()
        broken["dataset"]["task_ids"] = ["t1", "t1"]
        broken["digest"] = evaluation.digest(broken)
        with self.assertRaisesRegex(evaluation.ProtocolError, "duplicate_task"):
            evaluation.validate(broken)


class ReportTest(unittest.TestCase):
    def ledger(self, rows):
        ledger = evaluation.Ledger()
        for row in rows:
            ledger.add(**row)
        return ledger

    def test_paired_denominator_uses_only_tasks_both_arms_attempted(self):
        ledger = self.ledger([
            record("single", "t1", resolved=True),
            record("single", "t2", resolved=False),
            record("cascade", "t1", resolved=True),
            record("cascade", "t2", resolved=True),
            record("cascade", "t3", resolved=True),
        ])
        report = evaluation.report(protocol(), ledger)
        self.assertEqual(report["paired"]["cascade"]["paired_tasks"], 2)
        self.assertEqual(report["arms"]["single"]["attempted"], 2)
        self.assertEqual(report["arms"]["cascade"]["attempted"], 3)

    def test_actual_and_estimated_cost_are_never_blended(self):
        ledger = self.ledger([
            record("single", "t1", resolved=True, cost=0.02,
                   cost_estimated=0.01),
            record("single", "t2", resolved=False, cost=0.03,
                   cost_estimated=0.05),
        ])
        report = evaluation.report(protocol(), ledger)
        arm = report["arms"]["single"]
        self.assertEqual(arm["cost_actual"], 0.05)
        self.assertEqual(arm["cost_estimated"], 0.06)
        self.assertEqual(arm["cost_per_resolved"], 0.05)
        self.assertEqual(arm["unpriced_attempts"], 0)

    def test_the_last_attempt_is_the_task_outcome(self):
        ledger = self.ledger([
            record("single", "t1", attempt=1, resolved=True),
            record("single", "t1", attempt=2, resolved=False),
        ])
        report = evaluation.report(protocol(), ledger)
        self.assertEqual(report["arms"]["single"]["resolved"], 0)

    def test_a_capability_violation_blocks_go_even_with_a_gain(self):
        ledger = self.ledger([
            record("single", "t1", resolved=False),
            record("single", "t2", resolved=False),
            record("single", "t3", resolved=False),
            record("cascade", "t1", resolved=True),
            record("cascade", "t2", resolved=True),
            record("cascade", "t3", resolved=True, violation="modality"),
        ])
        report = evaluation.report(protocol(), ledger)
        self.assertEqual(report["paired"]["cascade"]["paired_tasks"], 3)
        self.assertEqual(report["violations"], 1)
        self.assertEqual(report["decision"], "no-go")

    def test_a_complete_gain_passes_the_preregistered_gate(self):
        ledger = self.ledger([
            record("single", "t1", resolved=False),
            record("single", "t2", resolved=False),
            record("single", "t3", resolved=False),
            record("cascade", "t1", resolved=True),
            record("cascade", "t2", resolved=True),
            record("cascade", "t3", resolved=True),
        ])
        report = evaluation.report(protocol(), ledger)
        self.assertTrue(report["go"])
        self.assertEqual(report["improvements"], ["cascade"])
        self.assertEqual(
            report["paired"]["cascade"]["resolved_delta"], 1.0
        )

    def test_an_incomplete_denominator_is_no_go(self):
        ledger = self.ledger([
            record("single", "t1", resolved=True),
            record("cascade", "t1", resolved=True),
        ])
        report = evaluation.report(protocol(), ledger)
        self.assertFalse(report["coverage_ok"])
        self.assertEqual(report["decision"], "no-go")

    def test_the_interval_is_reproducible(self):
        ledger = self.ledger([
            record("single", "t1", resolved=False),
            record("single", "t2", resolved=False),
            record("cascade", "t1", resolved=True),
            record("cascade", "t2", resolved=False),
        ])
        first = evaluation.report(protocol(), ledger)["paired"]["cascade"]
        second = evaluation.report(protocol(), ledger)["paired"]["cascade"]
        self.assertEqual(first["resolved_interval"], second["resolved_interval"])


if __name__ == "__main__":
    unittest.main()
