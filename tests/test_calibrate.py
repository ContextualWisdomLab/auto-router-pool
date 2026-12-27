import contextlib
import io
import json
import sys
import unittest
from unittest import mock

from auto_router_pool import assign, calibrate


def setUpModule():
    """Install the measured token mix every price in these tests is weighted by.

    The pool refuses to price a run without a measurement, so the fixture is a
    mix a log would have produced: no module writes a default of its own.
    """
    assign.set_token_mix({"in": 24.0, "out": 6.0})


def entry(model, effort, tokens, samples=1):
    rows = []
    for _ in range(samples):
        rows.append({
            "model": model,
            "completion_tokens": tokens,
            "metadata": {
                "routing_decision": {"tier_litellm_params": {"reasoning_effort": effort}}
            },
        })
    return rows


class MultiplierTest(unittest.TestCase):
    def test_ratios_are_measured_per_model_against_medium(self):
        rows = (
            entry("a", "medium", 100, 30) + entry("a", "high", 135, 30)
            + entry("b", "medium", 200, 30) + entry("b", "max", 520, 30)
            + entry("c", "medium", 100, 30) + entry("c", "high", 135, 30)
            + entry("d", "medium", 100, 30) + entry("d", "max", 260, 30)
        )
        result = calibrate.multipliers(rows, min_samples=30)
        self.assertEqual(result["multipliers"]["medium"], 1.0)
        self.assertEqual(result["multipliers"]["high"], 1.35)
        self.assertEqual(result["multipliers"]["max"], 2.6)
        self.assertEqual(result["samples"]["high"], 2)

    def test_a_noisy_dip_is_made_monotonic(self):
        rows = (
            entry("a", "medium", 100, 30) + entry("a", "high", 140, 30)
            + entry("a", "xhigh", 120, 30) + entry("a", "max", 300, 30)
            + entry("b", "medium", 100, 30) + entry("b", "high", 140, 30)
            + entry("b", "xhigh", 120, 30) + entry("b", "max", 300, 30)
        )
        result = calibrate.multipliers(rows, min_samples=30)
        self.assertGreaterEqual(
            result["multipliers"]["xhigh"], result["multipliers"]["high"]
        )

    def test_a_sparse_rung_is_reported_as_unmeasured_not_defaulted(self):
        # One model's three calls are task mix, not the effort ladder. The rung
        # is left unmeasured; no written-down 4x stands in for the reading.
        rows = entry("a", "medium", 100, 30) + entry("a", "max", 300, 3)
        result = calibrate.multipliers(rows, min_samples=30)
        self.assertIsNone(result["multipliers"]["max"])
        self.assertIn("max", result["unmeasured"])

    def test_metadata_can_be_a_json_string(self):
        row = {
            "model": "a",
            "completion_tokens": 10,
            "metadata": json.dumps({
                "routing_decision": {"tier_litellm_params": {"reasoning_effort": "high"}}
            }),
        }
        self.assertEqual(calibrate.effort_of(row), "high")


class QuotaRiskTest(unittest.TestCase):
    """Provider risk measured from the spend log, not written down."""

    def test_quota_exhaustion_is_reported_per_group(self):
        class Fake:
            def get(self, path, timeout=None):
                return {"data": [
                    {
                        "model": "kimi", "model_group": "kimi",
                        "status": "failure",
                        "metadata": {"error_information": {
                            "error_code": 429,
                            "error_message": "You have reached your 5-hour usage limit on this model",
                        }},
                    },
                    {
                        "model": "kimi", "model_group": "kimi",
                        "status": "failure",
                        "metadata": {"error_information": {
                            "error_code": 429,
                            "error_message": "rate limit exceeded",
                        }},
                    },
                    {
                        "model": "sol", "model_group": "sol",
                        "status": "success",
                    },
                ]}

        result = calibrate.calibrate(Fake(), min_samples=1)
        self.assertEqual(result["quota_exhausted"], {"kimi": 1})

    def test_no_quota_signal_maps_nothing(self):
        class Fake:
            def get(self, path, timeout=None):
                return {"data": [
                    {
                        "model": "sol", "model_group": "sol",
                        "status": "failure",
                        "metadata": {"error_information": {
                            "error_code": 429,
                            "error_message": "rate limit exceeded",
                        }},
                    },
                ]}

        result = calibrate.calibrate(Fake(), min_samples=1)
        self.assertEqual(result["quota_exhausted"], {})


class RecentTest(unittest.TestCase):
    def entry_at(self, moment):
        return {"model_group": "g", "status": "success",
                "model_id": "id", "startTime": f"2026-12-0{moment}+00:00"}

    def test_only_the_last_day_survives(self):
        # A rate is a claim about the provider *now*; a five-day-old burst is
        # not evidence that the provider allows it today.
        now = 1796212800.0  # 2026-12-02T12:00:00Z
        kept = calibrate.recent(
            [self.entry_at(1), self.entry_at(2)], hours=24, now=now
        )
        self.assertEqual([row["startTime"] for row in kept], ["2026-12-02+00:00"])

    def test_an_unreadable_timestamp_is_kept(self):
        kept = calibrate.recent([{"startTime": "not a date"}], now=1796256000.0)
        self.assertEqual(len(kept), 1)


class FetchTest(unittest.TestCase):
    def test_pages_stop_at_a_short_page(self):
        calls = []

        class Fake:
            def get(self, path, timeout=None):
                calls.append(path)
                page = int(path.split("page=")[1].split("&")[0])
                return {"data": [{"model": "a"}] * (500 if page == 1 else 2)}

        entries, error = calibrate.fetch_logs(Fake(), days=1)
        self.assertEqual(len(entries), 502)
        self.assertIsNone(error)
        self.assertEqual(len(calls), 2)

    def test_explicit_models_scope_every_query(self):
        calls = []

        class Fake:
            def get(self, path, timeout=None):
                calls.append(path)
                return {"data": [{"model": "a"}]}

        calibrate.fetch_logs(Fake(), days=1, models=["a", "b"], spread=False)
        # The queries run on a thread pool, so only the set and count are fixed.
        self.assertEqual(len(calls), 2)
        self.assertEqual(
            sorted(call.split("model=")[1].split("&")[0] for call in calls),
            ["a", "b"],
        )

    def test_api_error_is_reported_not_raised(self):
        class Fake:
            def get(self, path, timeout=None):
                return {"error_status": 500}

        entries, error = calibrate.fetch_logs(Fake(), days=1)
        self.assertEqual(entries, [])
        self.assertEqual(error, "500")


class ApplyTest(unittest.TestCase):
    def tearDown(self):
        assign.set_reasoning_multipliers({})

    def test_calibrated_multipliers_change_the_run_price(self):
        rung = {"index": 50.0, "in": 0, "out": 10, "effort": "max"}
        chat = {"in": 4.0, "out": 3.0}
        before = assign.cost(rung, chat)
        assign.set_reasoning_multipliers({"max": 2.5})
        after = assign.cost(rung, chat)
        self.assertAlmostEqual(after, before * 2.5)


class DbReliabilityTest(unittest.TestCase):
    """A failure row without routing metadata must still lower the rate.

    The calibration slice keeps only rows carrying
    ``routing_decision.tier_litellm_params.reasoning_effort``; failed requests
    never carry it. Computing ``result["groups"]`` from that slice read a
    100% success rate out of a week that logged one failure per success, so
    the DB path reads reliability from a separate unfiltered slice.
    """

    def test_a_failure_without_metadata_lowers_the_rate(self):
        from auto_router_pool import spend_logs

        success = {
            "model": "up-a", "model_group": "auto", "status": "success",
            "completion_tokens": 10,
            "metadata": {"routing_decision": {
                "tier_litellm_params": {"reasoning_effort": "medium"}}},
        }
        failure = {"model": "up-a", "model_group": "auto", "status": "failure"}
        calls = []

        def fake_fetch(*args, **kwargs):
            calls.append(kwargs.get("mode"))
            if kwargs.get("mode") == "reliability":
                return [success, failure]
            return [success]

        with mock.patch.object(spend_logs, "fetch", side_effect=fake_fetch):
            result = calibrate.calibrate(
                None, days=7, models=["up-a"], db=True
            )
        self.assertIn("reliability", calls)
        self.assertEqual(result["groups"]["auto"]["samples"], 2)
        self.assertAlmostEqual(result["groups"]["auto"]["rate"], 0.5)


class DbQuotaRiskTest(unittest.TestCase):
    """Quota evidence is read separately from the metadata-free reliability slice."""

    def test_quota_slice_detects_failure_metadata(self):
        from auto_router_pool import spend_logs

        success = {
            "model": "up-a", "model_group": "auto", "status": "success",
            "completion_tokens": 10,
        }
        failure = {
            "model": "up-a", "model_group": "auto", "status": "failure",
            "metadata": {"error_information": {
                "error_code": 429,
                "error_message": "quota will reset at 17:00",
            }},
        }
        calls = []

        def fake_fetch(*args, **kwargs):
            calls.append(kwargs.get("mode"))
            if kwargs.get("mode") == "quota":
                return [failure]
            return [success]

        with mock.patch.object(spend_logs, "fetch", side_effect=fake_fetch):
            result = calibrate.calibrate(
                None, days=7, models=["up-a"], db=True
            )
        self.assertEqual(calls, ["calibrate", "reliability", "quota"])
        self.assertEqual(result["quota_exhausted"], {"auto": 1})

    def test_null_metadata_does_not_detect_quota(self):
        from auto_router_pool import spend_logs

        success = {
            "model": "up-a", "model_group": "auto", "status": "success",
            "completion_tokens": 10,
        }
        failure = {
            "model": "up-a", "model_group": "auto", "status": "failure",
            "metadata": None,
        }
        calls = []

        def fake_fetch(*args, **kwargs):
            calls.append(kwargs.get("mode"))
            if kwargs.get("mode") == "quota":
                return [failure]
            return [success]

        with mock.patch.object(spend_logs, "fetch", side_effect=fake_fetch):
            result = calibrate.calibrate(
                None, days=7, models=["up-a"], db=True
            )
        self.assertEqual(calls, ["calibrate", "reliability", "quota"])
        self.assertEqual(result["quota_exhausted"], {})


class DbProjectionTest(unittest.TestCase):
    def query(self, mode):
        from auto_router_pool.spend_logs import DB_SPEND_SCRIPT

        observed = {}

        class Connection:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def execute(self, sql, params):
                observed["sql"] = sql
                observed["params"] = params
                return self

            def fetchall(self):
                return []

        psycopg = mock.Mock()
        psycopg.connect.return_value = Connection()
        with mock.patch.dict(sys.modules, {"psycopg": psycopg}), \
             mock.patch.dict("os.environ", {"DATABASE_URL": "postgresql://localhost/test"}), \
             mock.patch.object(sys, "argv", ["-", "7", '["up-a"]', "12000", mode]), \
             contextlib.redirect_stdout(io.StringIO()):
            exec(DB_SPEND_SCRIPT, {})
        return observed["sql"], observed["params"]

    def test_reliability_avoids_metadata_while_quota_keeps_failure_evidence(self):
        reliability, reliability_params = self.query("reliability")
        quota, quota_params = self.query("quota")
        self.assertIn("NULL::jsonb AS metadata", reliability.split("FROM")[0])
        self.assertNotIn("NULL::jsonb AS metadata", quota.split("FROM")[0])
        self.assertIn("model_group, metadata, status", quota.split("FROM")[0])
        self.assertIn("status = 'failure'", quota.split("WHERE")[1])
        self.assertEqual(reliability_params, [7, ["up-a"], 12000])
        self.assertEqual(quota_params, reliability_params)


if __name__ == "__main__":
    unittest.main()


