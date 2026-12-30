"""Shadow provider-risk evaluation: evidence only, allocation unchanged."""
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from auto_router_pool import assign, cli, provider_risk_shadow as shadow, spend_logs


NOW = datetime(2026, 12, 30, 9, 0, tzinfo=timezone.utc)


def deployment(model_id, n, k_raw, k_capped, **extra):
    row = {
        "model_id": model_id,
        "model_group": "auto",
        "n": n,
        "k_raw": k_raw,
        "k_capped": k_capped,
        "n_train": n,
        "k_capped_train": k_capped,
        "n_valid": 0,
        "k_capped_valid": 0,
        "last_quota_failure_at": None,
        "last_success_at": "2026-12-30T08:00:00+00:00",
    }
    row.update(extra)
    return row


ROWS = [
    {"model_name": "kimi", "model_info": {"id": "dep-kimi"},
     "litellm_params": {"model": "moonshot/kimi"}},
    {"model_name": "sol", "model_info": {"id": "dep-sol"},
     "litellm_params": {"model": "openai/sol"}},
]


class BetaQuantileTest(unittest.TestCase):
    def test_upper_bound_known_values(self):
        # Beta(1, 1) is uniform; Beta(2, 2) is symmetric around 0.5.
        self.assertAlmostEqual(shadow.beta_quantile(0.95, 1.0, 1.0), 0.95, places=6)
        self.assertAlmostEqual(shadow.beta_quantile(0.5, 2.0, 2.0), 0.5, places=6)
        self.assertGreater(
            shadow.beta_quantile(0.95, 2.0, 98.0),
            shadow.beta_quantile(0.95, 1.0, 99.0),
        )


class EvaluateTest(unittest.TestCase):
    def evaluate(self, deployments, binary=None):
        return shadow.evaluate(
            deployments, ROWS, binary or {}, audit={"attempts": 10}, now=NOW)

    def test_no_attempts_is_unmeasured_not_strong(self):
        record = self.evaluate([deployment("dep-kimi", 0, 0, 0)])
        entry = record["deployments"][0]
        self.assertFalse(entry["measured"])
        self.assertIsNone(entry["score"])
        self.assertIsNone(entry["failure_probability_upper95"])
        self.assertEqual(entry["unmeasured_reason"], "no_attempts_in_window")
        self.assertFalse(entry["candidate_excluded_shadow"])

    def test_hourly_capped_count_drives_score_not_raw_count(self):
        # One exhausted window retried 500 times inside a few hours: raw k is
        # huge, capped k is the number of distinct failure hours.
        record = self.evaluate([
            deployment("dep-kimi", 10000, 500, 3),
            deployment("dep-sol", 10000, 0, 0),
        ])
        kimi = record["deployments"][0]
        self.assertEqual(kimi["quota_failures_raw"], 500)
        self.assertEqual(kimi["quota_failures_hourly_capped"], 3)
        self.assertLess(kimi["failure_probability_mean"], 0.01)

    def test_current_exhaustion_is_state_not_probability(self):
        record = self.evaluate([
            deployment(
                "dep-kimi", 10000, 1, 1,
                last_quota_failure_at="2026-12-30T08:30:00+00:00",
                last_success_at="2026-12-30T08:00:00+00:00",
            ),
        ])
        entry = record["deployments"][0]
        self.assertTrue(entry["currently_exhausted"])
        # The probability stays the measured rate; it is not forced to 1.
        self.assertLess(entry["failure_probability_mean"], 0.01)
        self.assertGreater(entry["score"], 0.99)

    def test_candidate_exclusion_uses_upper_bound(self):
        record = self.evaluate([
            deployment("dep-kimi", 100, 20, 20),
            deployment("dep-sol", 100000, 0, 0),
        ], binary={"kimi": 0.0})
        kimi, sol = record["deployments"]
        self.assertGreater(kimi["failure_probability_upper95"], 0.003)
        self.assertTrue(kimi["candidate_excluded_shadow"])
        self.assertFalse(sol["candidate_excluded_shadow"])
        summary = record["summary"]
        self.assertEqual(summary["candidate_excluded_groups_shadow"], 1)
        self.assertEqual(summary["binary_excluded_groups_live"], 1)
        self.assertEqual(summary["both_excluded_groups"], 1)
        self.assertEqual(summary["candidate_only_groups"], 0)
        self.assertEqual(summary["binary_only_groups"], 0)

    def test_prior_strength_uses_only_window_splits(self):
        # Validation rows decide the strength; a deployment that only exists
        # in validation cannot change the train-fitted mean, and nothing in
        # the record reads past the evaluation instant.
        deployments = [
            deployment("dep-kimi", 1000, 10, 10,
                       n_train=800, k_capped_train=8,
                       n_valid=200, k_capped_valid=2),
            deployment("dep-sol", 1000, 0, 0,
                       n_train=800, k_capped_train=0,
                       n_valid=200, k_capped_valid=0),
        ]
        prior = shadow.choose_prior(deployments)
        self.assertIn(prior["strength"], shadow.PRIOR_STRENGTH_CANDIDATES)
        self.assertEqual(prior["train_attempts"], 1600)
        self.assertEqual(
            prior["method"],
            "nested_time_split_first5d_train_last2d_validation",
        )
        record = self.evaluate(deployments)
        self.assertEqual(record["window_end_utc"], NOW.isoformat())
        self.assertEqual(record["evaluated_at_kst"], "2026-12-30T18:00:00+09:00")


class AllocationInvarianceTest(unittest.TestCase):
    def setUp(self):
        assign.set_reasoning_multipliers({})
        assign.set_token_mix({"in": 24.0, "out": 6.0})

    def test_shadow_record_does_not_change_binary_allocation_input(self):
        # The live input is provider_risk_from_quota alone.  Evaluating and
        # recording the shadow score must leave that mapping untouched, and
        # the membership program fed with it must draw the same members.
        calibration = {
            "quota_exhausted": {"kimi": 3},
            "quota_exhausted_deployments": {"dep-kimi": 3},
        }
        binary = cli.provider_risk_from_quota(calibration, ROWS)
        ladders = {
            "kimi": {"max": {"index": 60.0, "in": 1, "out": 1}},
            "sol": {"max": {"index": 60.0, "in": 1, "out": 1}},
        }
        before = assign.members(ladders, 50.0, risk=binary, risk_cap=0.0)
        with tempfile.TemporaryDirectory() as home:
            fetched = [
                {"kind": "deployment", **deployment("dep-kimi", 100, 3, 3)},
                {"kind": "deployment", **deployment("dep-sol", 100, 0, 0)},
                {"kind": "audit", "attempts": 200},
            ]
            with mock.patch(
                    "auto_router_pool.spend_logs.fetch", return_value=fetched):
                report = cli.record_provider_risk_shadow(
                    ROWS, binary, None, Path(home))
            self.assertEqual(report["recorded"], 1)
            lines = (Path(home) / shadow.HISTORY_FILE).read_text().splitlines()
            self.assertEqual(len(lines), 1)
            record = json.loads(lines[0])
            self.assertEqual(
                record["live_allocation_input"],
                "binary_provider_risk_from_quota_unchanged",
            )
        after = assign.members(ladders, 50.0, risk=binary, risk_cap=0.0)
        self.assertEqual(binary, {"kimi": 0.0})
        self.assertEqual([name for name, _ in before], [name for name, _ in after])
        self.assertEqual([name for name, _ in after], ["sol"])

    def test_unreadable_spend_logs_records_nothing(self):
        with tempfile.TemporaryDirectory() as home:
            with mock.patch(
                    "auto_router_pool.spend_logs.fetch", return_value=None):
                report = cli.record_provider_risk_shadow(
                    ROWS, {"kimi": 0.0}, None, Path(home))
            self.assertEqual(report, {"recorded": 0, "error": "spend_logs_unreadable"})
            self.assertFalse((Path(home) / shadow.HISTORY_FILE).exists())


if __name__ == "__main__":
    unittest.main()


class WindowBoundTest(unittest.TestCase):
    def test_shadow_query_is_half_open_and_one_snapshot(self):
        script = spend_logs.DB_SPEND_SCRIPT
        self.assertIn(
            "\'AND \"startTime\" < (to_timestamp(%s) AT TIME ZONE $$UTC$$) \'", 
            script,
        )
        self.assertIn("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY", script)

    def test_record_passes_one_evaluation_instant_to_query_and_receipt(self):
        captured = {}

        def fake_fetch(**kwargs):
            captured.update(kwargs)
            return [{"kind": "audit", "attempts": 0}]

        with tempfile.TemporaryDirectory() as home:
            with mock.patch(
                    "auto_router_pool.spend_logs.fetch", side_effect=fake_fetch):
                report = cli.record_provider_risk_shadow(
                    ROWS, {}, None, Path(home))
            record = json.loads(
                (Path(home) / shadow.HISTORY_FILE).read_text().splitlines()[0])
        self.assertEqual(report["recorded"], 1)
        self.assertGreater(captured["end_epoch"], 0)
        window_end = datetime.fromisoformat(record["window_end_utc"])
        self.assertAlmostEqual(
            window_end.timestamp(), captured["end_epoch"], places=6)
