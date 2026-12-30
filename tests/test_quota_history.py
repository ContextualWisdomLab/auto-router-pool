import json
import tempfile
import unittest
from pathlib import Path

from auto_router_pool import quota_history, spend_logs
from auto_router_pool.cli import subscription_deployment_ids

WEEK = 7 * 86400
# A weekly window announced to reset at T0 + WEEK, observed at 100%.
T0 = 1_798_000_000.0


def codex(used, reset_at, plan="pro", window=WEEK):
    return {"codex": {"accounts": [{
        "file": "codex-abc-person@example.com-pro.json",
        "plan_type": plan,
        "windows": {"primary_window": {
            "used_percent": used, "reset_at": reset_at,
            "limit_window_seconds": window}},
    }]}, "claude": {"accounts": []}}


def lines(home):
    path = Path(home) / quota_history.HISTORY_FILE
    return [json.loads(line) for line in path.read_text().splitlines()]


class QuotaHistoryTest(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp()
        self.worth_calls = []

    def worth(self, provider, start, end):
        self.worth_calls.append((provider, start, end))
        return {"success_usd": 1374.47, "failure_usd": 14.05, "calls": 10508}

    def test_first_observation_records_window_start_and_worth(self):
        report = quota_history.record(
            self.home, codex(100.0, T0 + WEEK),
            worth_fn=self.worth, now=T0 + 3600)
        self.assertEqual(report["recorded"], 1)
        (event,) = lines(self.home)
        self.assertEqual(event["event"], "window_observed")
        self.assertEqual(event["window_start_epoch"], T0)
        self.assertEqual(event["reset_observed_at"], event["window_start"])
        self.assertEqual(event["worth_usd"], 1374.47)
        self.assertEqual(event["worth_full_window_usd"], 1374.47)
        self.assertNotIn("example.com", json.dumps(event))
        self.assertEqual(self.worth_calls, [("codex", T0, T0 + 3600)])

    def test_early_reset_appends_event_with_closing_window_worth(self):
        quota_history.record(
            self.home, codex(100.0, T0 + WEEK),
            worth_fn=self.worth, now=T0 + 3600)
        # Reset a day early: the new window starts at T0 + 6 days and
        # announces its reset one window later, at 0% used.
        new_start = T0 + 6 * 86400
        report = quota_history.record(
            self.home, codex(0.0, new_start + WEEK),
            worth_fn=self.worth, now=new_start + 1800)
        self.assertEqual(len(report["resets"]), 1)
        self.assertEqual(report["resets"][0]["worth_usd"], 1374.47)
        events = lines(self.home)
        self.assertEqual([e["event"] for e in events],
                         ["window_observed", "reset"])
        reset = events[1]
        self.assertTrue(reset["early"])
        self.assertEqual(reset["window_start_epoch"], new_start)
        self.assertEqual(reset["previous_used_percent"], 100.0)
        # Worth is measured over the closing window, start to actual reset.
        self.assertEqual(self.worth_calls[-1], ("codex", T0, new_start))
        # The earlier line is untouched: the history is append-only.
        self.assertEqual(events[0]["used_percent"], 100.0)

    def test_identical_reading_is_not_reappended_and_use_is_observed(self):
        quota_history.record(self.home, codex(10.0, T0 + WEEK),
                             worth_fn=self.worth, now=T0 + 3600)
        again = quota_history.record(self.home, codex(10.0, T0 + WEEK),
                                     worth_fn=self.worth, now=T0 + 7200)
        self.assertEqual(again["recorded"], 0)
        moved = quota_history.record(self.home, codex(25.0, T0 + WEEK),
                                     worth_fn=self.worth, now=T0 + 7300)
        self.assertEqual(moved["recorded"], 1)
        self.assertEqual([e["event"] for e in lines(self.home)],
                         ["window_observed", "observed"])
        # Worth is only measured on window/reset events, not every tick.
        self.assertEqual(len(self.worth_calls), 1)

    def test_provider_clock_jitter_is_not_a_reset_or_a_new_line(self):
        quota_history.record(self.home, codex(1.0, T0 + WEEK),
                             worth_fn=self.worth, now=T0 + 3600)
        report = quota_history.record(
            self.home, codex(1.0, T0 + WEEK - 1),
            worth_fn=self.worth, now=T0 + 7200)
        self.assertEqual(report, {"recorded": 0, "resets": []})
        self.assertEqual(len(lines(self.home)), 1)

    def test_partial_window_worth_extrapolates_full_window(self):
        quota_history.record(self.home, codex(50.0, T0 + WEEK),
                             worth_fn=self.worth, now=T0 + 3600)
        (event,) = lines(self.home)
        self.assertEqual(event["worth_full_window_usd"], 2748.94)

    def test_free_account_records_reset_without_attributed_worth(self):
        quota_history.record(
            self.home, codex(100.0, T0 + WEEK, plan="free"),
            worth_fn=self.worth, now=T0 + 3600)
        (event,) = lines(self.home)
        self.assertIsNone(event["worth_usd"])
        self.assertEqual(event["worth_reason"], "free_account_not_governing")
        self.assertEqual(self.worth_calls, [])

    def test_unreadable_spend_log_is_unmeasured_not_zero(self):
        quota_history.record(self.home, codex(100.0, T0 + WEEK),
                             worth_fn=lambda *args: None, now=T0 + 3600)
        (event,) = lines(self.home)
        self.assertIsNone(event["worth_usd"])
        self.assertEqual(event["worth_reason"], "spend_log_unreadable")

    def test_claude_window_reset_by_used_share_fall(self):
        quotas = {"codex": {"accounts": []}, "claude": {"accounts": [{
            "file": "claude-abc.json",
            "windows": {
                "five_hour": {"utilization": 80.0, "resets_at": None},
                "seven_day": {"utilization": 100.0,
                              "resets_at": "2026-12-31T13:00:00+00:00"},
            }}]}}
        quota_history.record(self.home, quotas, worth_fn=self.worth, now=T0)
        quotas["claude"]["accounts"][0]["windows"]["five_hour"] = {
            "utilization": 0.0, "resets_at": None}
        report = quota_history.record(
            self.home, quotas, worth_fn=self.worth, now=T0 + 3600)
        self.assertEqual(len(report["resets"]), 1)
        self.assertEqual(report["resets"][0]["window"], "five_hour")
        seven = [e for e in lines(self.home) if e["window"] == "seven_day"]
        self.assertEqual(seven[0]["window_seconds"], float(WEEK))


class SpendBetweenTest(unittest.TestCase):
    def test_aggregates_by_status_without_live_database(self):
        seen = {}

        class Done:
            returncode = 0
            stdout = json.dumps([
                {"status": "success", "calls": 3, "spend": 10.5},
                {"status": "failure", "calls": 2, "spend": 0.25},
            ])

        def runner(argv, **kwargs):
            seen["argv"] = argv
            return Done()

        out = spend_logs.spend_between(["b", "a", "a"], 100.0, 200.0,
                                       runner=runner)
        self.assertEqual(out, {"success_usd": 10.5, "failure_usd": 0.25,
                               "calls": 5, "deployments": 2})
        self.assertEqual(json.loads(seen["argv"][-3]), ["a", "b"])

    def test_no_deployments_is_unmeasured(self):
        self.assertIsNone(spend_logs.spend_between([], 100.0, 200.0))
        self.assertIsNone(spend_logs.spend_between(["a"], 200.0, 100.0))


class SubscriptionDeploymentIdsTest(unittest.TestCase):
    def test_native_subscription_deployments_only(self):
        rows = [
            {"model_name": "gpt-x", "model_info": {"id": "1"},
             "litellm_params": {"model": "openai/gpt-x",
                                "litellm_credential_name": "cliproxyapi-shared"}},
            {"model_name": "claude-y", "model_info": {"id": "2"},
             "litellm_params": {"model": "openai/devin/claude-y",
                                "litellm_credential_name": "cliproxyapi-shared"}},
            {"model_name": "other", "model_info": {"id": "3"},
             "litellm_params": {"model": "openai/gpt-x",
                                "litellm_credential_name": "metered"}},
        ]
        owners = {"gpt-x": "openai", "devin/claude-y": "anthropic"}
        self.assertEqual(subscription_deployment_ids(rows, owners),
                         {"codex": ["1"], "claude": []})


if __name__ == "__main__":
    unittest.main()
