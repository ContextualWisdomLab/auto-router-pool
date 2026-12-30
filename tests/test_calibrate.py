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
    """Quota evidence is a separate, database-aggregated reading."""

    def run_calibration(self, quota_rows):
        from auto_router_pool import spend_logs

        success = {
            "model": "up-a", "model_group": "auto", "status": "success",
            "completion_tokens": 10,
        }
        calls = []

        def fake_fetch(*args, **kwargs):
            calls.append(kwargs.get("mode"))
            if kwargs.get("mode") == "quota":
                return quota_rows
            return [success]

        with mock.patch.object(spend_logs, "fetch", side_effect=fake_fetch):
            result = calibrate.calibrate(None, days=7, models=["up-a"], db=True)
        self.assertEqual(calls, ["calibrate", "reliability", "quota"])
        return result

    def test_quota_counts_are_read_from_the_aggregated_slice(self):
        result = self.run_calibration([{
            "model_group": "auto", "model_id": "dep-1", "model": "up-a",
            "status": "failure", "quota_count": 3,
        }])
        self.assertEqual(result["quota_exhausted"], {"auto": 3})
        self.assertEqual(result["quota_exhausted_deployments"], {"dep-1": 3})

    def test_no_quota_rows_maps_nothing(self):
        result = self.run_calibration([])
        self.assertEqual(result["quota_exhausted"], {})
        self.assertEqual(result["quota_exhausted_deployments"], {})


class QuotaScopeTest(unittest.TestCase):
    """Quota evidence covers the whole roster, not the effort-sample cap."""

    def scopes(self, **kwargs):
        from auto_router_pool import spend_logs

        seen = {}

        def fake_fetch(*args, **options):
            seen[options.get("mode")] = options.get("models")
            return []

        with mock.patch.object(spend_logs, "fetch", side_effect=fake_fetch):
            calibrate.calibrate(None, db=True, **kwargs)
        return seen

    def test_a_model_past_the_sample_cap_is_still_queried_for_quota(self):
        roster = ["up-%02d" % index for index in range(45)]
        seen = self.scopes(models=roster)
        self.assertEqual(len(seen["calibrate"]), 40)
        self.assertEqual(sorted(seen["quota"]), sorted(roster))
        self.assertIn("up-44", seen["quota"])

    def test_discovery_does_not_limit_quota_to_models_with_effort_records(self):
        self.assertIsNone(self.scopes()["quota"])


class HttpQuotaCoverageTest(unittest.TestCase):
    def test_every_failure_page_is_read_not_the_spread_sample(self):
        # Six full failure pages; a quota failure sits only on the last one.
        # The multipliers sample spread pages, but quota evidence must read the
        # whole failure listing the route serves.
        quota_failure = {
            "model": "up-a", "model_group": "kimi", "model_id": "dep-1",
            "status": "failure",
            "metadata": {"error_information": {
                "error_code": 429, "error_message": "quota will reset at 17:00",
            }},
        }
        other = {"model": "up-a", "model_group": "kimi", "model_id": "dep-1",
                 "status": "failure"}
        seen = []

        class Fake:
            def get(self, path, timeout=None):
                page = int(path.split("page=")[1].split("&")[0])
                failures = "status_filter=failure" in path
                if failures:
                    seen.append(page)
                    data = [other] * calibrate.PAGE_SIZE
                    if page == 6:
                        data = [quota_failure]
                    return {"data": data, "total_pages": 6}
                return {"data": [{"model": "up-a", "status": "success"}],
                        "total_pages": 1}

        result = calibrate.calibrate(Fake(), min_samples=1, models=["up-a"])
        self.assertEqual(seen, [1, 2, 3, 4, 5, 6])
        self.assertEqual(result["quota_exhausted"], {"kimi": 1})


    def test_http_page_limit_is_reported_as_incomplete(self):
        class Fake:
            def get(self, path, timeout=None):
                if "status_filter=failure" in path:
                    return {"data": [{"status": "failure"}] * calibrate.PAGE_SIZE,
                            "total_pages": 25}
                return {"data": [{"model": "up-a", "status": "success"}]}

        result = calibrate.calibrate(Fake(), models=["up-a"])
        self.assertEqual(result["error"], "spend_logs_truncated")

    def test_capped_server_count_is_reported_even_with_short_page(self):
        class Fake:
            def get(self, path, timeout=None):
                if "status_filter=failure" in path:
                    return {"data": [], "total_pages": 1, "total_is_capped": True}
                return {"data": [{"model": "up-a", "status": "success"}]}

        result = calibrate.calibrate(Fake(), models=["up-a"])
        self.assertEqual(result["error"], "spend_logs_truncated")


class RouterQuotaAttributionTest(unittest.TestCase):
    def test_router_logged_failure_is_attributed_to_its_deployment(self):
        # The row's group is the router; only ``model_id`` names the provider.
        class Fake:
            def get(self, path, timeout=None):
                return {"data": [{
                    "model": "up-a", "model_group": "auto", "model_id": "dep-1",
                    "status": "failure",
                    "metadata": {"error_information": {
                        "error_code": 429,
                        "error_message": "quota will reset at 17:00",
                    }},
                }]}

        result = calibrate.calibrate(Fake(), min_samples=1)
        self.assertEqual(result["quota_exhausted_deployments"], {"dep-1": 1})

    def test_cli_maps_deployments_to_public_groups_and_never_a_router(self):
        from auto_router_pool import cli

        rows = [
            {"model_name": "auto", "model_info": {"id": "r"},
             "litellm_params": {"complexity_router_config": {"tiers": {}}}},
            {"model_name": "kimi", "model_info": {"id": "dep-1"}},
            {"model_name": "sol", "model_info": {"id": "dep-2"}},
        ]
        calibration = {
            "quota_exhausted": {"auto": 1},
            "quota_exhausted_deployments": {"dep-1": 1},
        }
        self.assertEqual(cli.provider_risk_from_quota(calibration, rows), {"kimi": 0.0})

    def test_one_deployment_does_not_penalize_unrelated_upstream_siblings(self):
        from auto_router_pool import cli

        rows = [
            {"model_name": "auto", "model_info": {"id": "router"},
             "litellm_params": {"complexity_router_config": {"tiers": {}}}},
            {"model_name": "kimi", "model_info": {"id": "dep-1"},
             "litellm_params": {"model": "vendor/model"}},
            {"model_name": "sol", "model_info": {"id": "dep-2"},
             "litellm_params": {"model": "vendor/model"}},
            {"model_name": "old-kimi", "model_info": {"id": "dep-1"},
             "litellm_params": {"model": "vendor/model"}},
        ]
        calibration = {
            "quota_exhausted": {"auto": 1},
            "quota_exhausted_deployments": {"dep-1": 1, "retired": 2},
            "quota_exhausted_upstream_models": {"vendor/model": 1},
        }
        unmapped = {}
        self.assertEqual(
            cli.provider_risk_from_quota(
                calibration, rows, aliases={"old-kimi": "kimi"},
                unmapped_out=unmapped,
            ),
            {"kimi": 0.0},
        )
        self.assertEqual(unmapped, {"retired": 2})
        self.assertNotIn("quota_exhausted_unmapped", calibration)

    def test_router_row_without_deployment_reports_unmapped_count(self):
        class Fake:
            def get(self, path, timeout=None):
                return {"data": [{
                    "model": "up-a", "model_group": "smart-pool", "status": "failure",
                    "metadata": {"error_information": {
                        "error_message": "quota will reset at 17:00",
                    }},
                }]}

        result = calibrate.calibrate(Fake(), router_names={"smart-pool"})
        self.assertEqual(result["quota_exhausted"], {})
        self.assertEqual(result["quota_exhausted_missing_model_id"], 1)


class DbProjectionTest(unittest.TestCase):
    def query(self, mode, words=()):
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
             mock.patch.object(sys, "argv", ["-", "7", '["up-a"]', "12000", mode,
                                             json.dumps(list(words))]), \
             contextlib.redirect_stdout(io.StringIO()), \
             contextlib.suppress(SystemExit):
            exec(DB_SPEND_SCRIPT, {})
        return observed["sql"], observed["params"]

    def test_reliability_avoids_metadata(self):
        reliability, params = self.query("reliability")
        self.assertIn("NULL::jsonb AS metadata", reliability.split("FROM")[0])
        self.assertEqual(params, [7, ["up-a"], 12000])

    def test_quota_is_counted_in_sql_without_a_row_limit(self):
        quota, params = self.query("quota", words=["quota will reset"])
        head = quota.split("FROM")[0]
        self.assertIn("COUNT(*)", head)
        self.assertNotIn("metadata", head)
        self.assertIn("status = 'failure'", quota)
        self.assertIn("GROUP BY model_group, model_id", quota)
        self.assertNotIn("LIMIT", quota)
        self.assertEqual(params, [7, ["%quota will reset%"], ["up-a"]])

    def test_quota_like_pattern_escapes_percent_and_underscore(self):
        quota, params = self.query("quota", words=["quota_will_reset", "rate_limit%"])
        # PostgreSQL gives LIKE ANY(array) no ESCAPE clause; the patterns
        # are unnested so each is a plain LIKE carrying its escape.
        self.assertIn("unnest(%s::text[])", quota)
        self.assertIn("LIKE pattern.p ESCAPE E'\\\\'", quota)
        self.assertNotIn("LIKE ANY", quota)
        self.assertEqual(
            params,
            [7, ["%quota\\_will\\_reset%", "%rate\\_limit\\%%"], ["up-a"]],
        )




if __name__ == "__main__":
    unittest.main()
