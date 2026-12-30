import unittest
from unittest import mock

from auto_router_pool import tuning


def entry(ok=True, ms=1000, model_id="d1", group="auto"):
    return {
        "status": "success" if ok else "failure",
        "request_duration_ms": ms,
        "model_id": model_id,
        "model_group": group,
    }


class SummaryTest(unittest.TestCase):
    def test_status_and_latency_are_split_per_deployment_and_group(self):
        summary = tuning.summarise([
            entry(), entry(ms=3000), entry(ok=False), entry(model_id="d2", group="other"),
        ])
        self.assertEqual((summary["total"], summary["failures"]), (4, 1))
        self.assertEqual(summary["deployments"]["d1"]["ok"], 2)
        self.assertEqual(summary["deployments"]["d1"]["bad"], 1)
        self.assertEqual(summary["p50_ms"], 1000)
        self.assertEqual(summary["p95_ms"], 3000)


class ProposeTest(unittest.TestCase):
    def summary(self, total=100, failures=5, latencies=None):
        rows = [entry(ms=ms) for ms in (latencies or [1000])]
        rows += [entry(ok=False, ms=1000)] * failures
        rows += [entry(ms=1000)] * max(0, total - len(rows))
        return tuning.summarise(rows)

    def test_low_failure_rate_buys_one_retry_and_a_short_cooldown(self):
        result = tuning.propose(self.summary(), {"routing_strategy": "simple-shuffle"})
        settings = result["settings"]
        self.assertEqual(settings["num_retries"], 1)
        self.assertEqual(settings["allowed_fails"], 1)
        self.assertEqual(settings["timeout"], 30)
        self.assertEqual(settings["cooldown_time"], 15)

    def test_high_failure_rate_buys_more_retries_and_tolerance(self):
        result = tuning.propose(self.summary(failures=30), {})
        self.assertEqual(result["settings"]["num_retries"], 3)
        self.assertEqual(result["settings"]["allowed_fails"], 5)

    def test_a_p50_inside_the_cap_is_not_read_as_over_it(self):
        # 1200ms rounds down to 1s. Comparing the rounded value to the reading
        # reported a cap breach that never happened.
        result = tuning.propose(self.summary(latencies=[1200]), {})
        self.assertEqual(result["settings"]["retry_after"], 1)
        self.assertNotIn("retry_after", result["skipped_keys"])

    def test_a_p50_over_the_cap_is_skipped(self):
        result = tuning.propose(self.summary(total=100, latencies=[45000] * 100), {})
        self.assertNotIn("retry_after", result["settings"])
        self.assertEqual(result["skipped_keys"]["retry_after"],
                         "cap_below_observed_p50")

    def test_thin_sample_changes_nothing(self):
        result = tuning.propose(self.summary(total=10), {})
        self.assertEqual(result["settings"], {})
        self.assertEqual(result["skipped"], "insufficient_samples")

    def test_latency_spread_justifies_latency_routing(self):
        rows = [entry(model_id="slow", ms=4000), entry(model_id="fast", ms=500)]
        rows += [entry(model_id="slow", ms=4000) for _ in range(20)]
        rows += [entry(model_id="fast", ms=500) for _ in range(20)]
        result = tuning.propose(tuning.summarise(rows), {})
        self.assertEqual(result["settings"]["routing_strategy"], "latency-based-routing")

    def test_equal_latency_keeps_the_current_strategy(self):
        rows = [entry(model_id="a"), entry(model_id="b")] * 20
        result = tuning.propose(tuning.summarise(rows), {"routing_strategy": "simple-shuffle"})
        self.assertEqual(result["settings"]["routing_strategy"], "simple-shuffle")

    def test_a_cap_never_shortens_a_limit_below_measured_latency(self):
        # 700s calls finished successfully. A 10-minute timeout would fail
        # work that currently works, so it is not proposed. Cooldown is bench
        # time, not request duration: it is capped at one rate-limit minute
        # however large p95 is, because waiting out a cooldown inflates p95.
        rows = [entry(ms=700000) for _ in range(40)]
        result = tuning.propose(
            tuning.summarise(rows), {"timeout": 900, "cooldown_time": 300}
        )
        self.assertNotIn("timeout", result["settings"])
        self.assertEqual(result["settings"]["cooldown_time"], 60)
        self.assertEqual(result["skipped_keys"]["timeout"], "cap_below_observed_p99")
        self.assertNotIn("cooldown_time", result["skipped_keys"])

    def test_an_ordinary_latency_floor_is_still_written(self):
        result = tuning.propose(self.summary(latencies=[1000]), {})
        self.assertEqual(result["skipped_keys"], {})
        self.assertEqual(result["settings"]["timeout"], 30)

    def test_a_working_timeout_is_never_shortened(self):
        # p99 sees only calls that finished; a long stream still in flight is
        # not evidence that the current ceiling is too high.
        result = tuning.propose(
            self.summary(), {"routing_strategy": "simple-shuffle", "timeout": 1200}
        )
        self.assertEqual(result["settings"]["timeout"], 1200)


class QuotaTuneTest(unittest.TestCase):
    """A provider quota that ran out turns into a settings change, with readback."""

    class Client:
        def __init__(self, values, fail=False):
            self.values = dict(values)
            self.posts = []
            self.fail = fail
            self.deployments = {}

        def get(self, path, timeout=None) -> dict:
            if path == "/model/info":
                return {
                    "data": [
                        {
                            "model_info": {
                                "id": name,
                                "num_retries": info.get("num_retries", 2),
                                "allowed_fails": info.get("allowed_fails", 5),
                            }
                        }
                        for name, info in self.deployments.items()
                    ]
                }
            return {"current_values": dict(self.values)}

        def post(self, path, body, timeout=None):
            self.posts.append((path, body))
            if self.fail:
                return {"error_status": 500}
            self.values.update(body["router_settings"])
            return {"ok": True}

        def patch(self, path, body, timeout=None):
            self.posts.append((path, body))
            if self.fail:
                return {"error_status": 500}
            identifier = path.strip("/").split("/")[1]
            info = self.deployments.setdefault(identifier, {})
            info.update(body.get("model_info", {}))
            return {"ok": True}

    def test_quota_exhaustion_scopes_the_retry_budget_to_the_spent_deployment(self):
        # One spent provider must not strip retries from every other
        # deployment on the router. ``kimi-1`` carries the 5-hour quota; the
        # healthy deployment keeps its measured retry budget, and the
        # router-wide settings are untouched because nothing else failed.
        client = self.Client({"num_retries": 0, "allowed_fails": 1})
        client.deployments = {
            "kimi-1": {"num_retries": 2, "allowed_fails": 5},
            "healthy": {"num_retries": 2, "allowed_fails": 5},
        }
        entries = [
            entry(model_id="healthy") for _ in range(40)
        ] + [
            failed(429, "quota will reset in 2h", model_id="kimi-1")
            for _ in range(40)
        ]
        with mock.patch.object(tuning, "fetch_logs", return_value=(entries, None)):
            report = tuning.tune(client, apply=True)
        self.assertTrue(report["applied"])
        # Router-wide keys only carry measured latency settings; the retry
        # budget is scoped to the spent deployment and never touches
        # /config/update.
        self.assertNotIn("num_retries", report["changes"])
        self.assertNotIn("allowed_fails", report["changes"])
        self.assertEqual(
            report["per_deployment"],
            {"kimi-1": {"num_retries": 0, "allowed_fails": 1}},
        )
        posts = [path for path, _ in client.posts]
        self.assertIn("/model/kimi-1/update", posts)
        patch_body = dict(next(body for path, body in client.posts
                             if path == "/model/kimi-1/update"))
        self.assertEqual(patch_body.get("model_info"), {"num_retries": 0, "allowed_fails": 1})

    def test_quiet_window_still_patches_the_spent_deployment(self):
        # Low traffic: the router-wide proposal is insufficient_samples, but
        # the quota evidence comes from the failure-only read and the spent
        # deployment's retry patch must still be applied and read back.
        client = self.Client({"num_retries": 2, "allowed_fails": 5})
        client.deployments = {"kimi-1": {"num_retries": 2, "allowed_fails": 5}}
        entries = [failed(429, "quota will reset in 2h", model_id="kimi-1")
                   for _ in range(3)]
        with mock.patch.object(tuning, "fetch_logs", return_value=(entries, None)):
            report = tuning.tune(client, apply=True)
        self.assertEqual(report["skipped"], "insufficient_samples")
        self.assertTrue(report["applied"], report)
        self.assertEqual(report["changes"], {})
        self.assertEqual(
            report["per_deployment"],
            {"kimi-1": {"num_retries": 0, "allowed_fails": 1}},
        )
        self.assertEqual(client.deployments["kimi-1"],
                         {"num_retries": 0, "allowed_fails": 1})
        self.assertNotIn("/config/update", [path for path, _ in client.posts])

    def test_no_quota_signal_leaves_the_retry_budget_measured(self):
        client = self.Client({"num_retries": 0})
        entries = [entry() for _ in range(40)]
        with mock.patch.object(tuning, "fetch_logs", return_value=(entries, None)):
            report = tuning.tune(client, apply=False)
        self.assertNotIn("num_retries", report["changes"])
        self.assertEqual(report["evidence"]["quota_exhausted"], {})


class ApplyTest(unittest.TestCase):
    class Client:
        def __init__(self, values, fail=False):
            self.values = dict(values)
            self.posts = []
            self.fail = fail

        def get(self, path, timeout=None) -> dict:
            if path.startswith("/spend/logs/v2"):
                raise AssertionError("logs are injected")
            return {"current_values": dict(self.values)}

        def post(self, path, body, timeout=None):
            self.posts.append((path, body))
            if self.fail:
                return {"error_status": 500}
            self.values.update(body["router_settings"])
            return {"ok": True}

    def run_tune(self, client):
        entries = [entry() for _ in range(40)]
        with mock.patch.object(tuning, "fetch_logs", return_value=(entries, None)):
            return tuning.tune(client, apply=True)

    def test_only_changed_keys_are_written_and_verified(self):
        client = self.Client({
            "num_retries": 2, "allowed_fails": 1, "timeout": 30,
            "cooldown_time": 15, "retry_after": 1,
            "routing_strategy": "simple-shuffle", "enable_weighted_failover": False,
        })
        report = self.run_tune(client)
        self.assertTrue(report["applied"])
        self.assertEqual(report["changes"], {"num_retries": 0})
        self.assertEqual(client.posts[0][0], "/config/update")

    def test_a_failed_write_is_reported_not_raised(self):
        client = self.Client({"num_retries": 2}, fail=True)
        report = self.run_tune(client)
        self.assertFalse(report["applied"])
        self.assertEqual(report["error"], "update_failed")

    def test_failures_of_a_blocked_deployment_do_not_drive_retries(self):
        outer = self

        class Client(outer.Client):
            def get(self, path, timeout=None):
                if path == "/model/info":
                    return {"data": [{"model_info": {"id": "dead", "blocked": True}}]}
                return super().get(path, timeout)

        entries = [entry() for _ in range(40)]
        entries += [entry(ok=False, model_id="dead") for _ in range(40)]
        with mock.patch.object(tuning, "fetch_logs", return_value=(entries, None)):
            report = tuning.tune(Client({"num_retries": 0}), apply=False)
        self.assertEqual(report["excluded_blocked"], 1)
        self.assertEqual(report["evidence"]["failures"], 0)
        self.assertEqual(report["changes"].get("num_retries", 0), 0)

    def test_a_deployment_that_never_succeeds_is_not_counted_as_flaky(self):
        entries = [entry() for _ in range(40)]
        entries += [entry(ok=False, model_id="dead") for _ in range(25)]
        with mock.patch.object(tuning, "fetch_logs", return_value=(entries, None)):
            report = tuning.tune(self.Client({"num_retries": 1}), apply=False)
        self.assertEqual(report["excluded_dead"], 1)
        self.assertEqual(report["evidence"]["failures"], 0)

    def test_an_unreadable_blocked_lookup_stops_the_write(self):
        outer = self

        class Unreadable(outer.Client):
            def get(self, path, timeout=None):
                if path == "/model/info":
                    return {"error_status": 503}
                return super().get(path, timeout)

        entries = [entry() for _ in range(40)]
        with mock.patch.object(tuning, "fetch_logs", return_value=(entries, None)):
            report = tuning.tune(Unreadable({"num_retries": 2}), apply=True)
        self.assertEqual(report["error"], "model_info_unavailable")
        self.assertEqual(report["status"], "503")

    def test_log_read_error_is_returned(self):
        with mock.patch.object(tuning, "fetch_logs", return_value=([], "http_500")):
            report = tuning.tune(self.Client({}), apply=True)
        self.assertEqual(report, {"error": "http_500"})


class DeploymentPatchTest(unittest.TestCase):
    def _make_client(self, failing_deployment=None):
        class Client:
            def __init__(self):
                self.values = {"num_retries": 0}
                self.posts = []
                self.patches = []

            def get(self, path, timeout=None):
                if path.startswith("/spend/logs/v2"):
                    raise AssertionError("logs are injected")
                if path == "/model/info":
                    return {"data": [
                        {"model_info": {"id": "d1", "num_retries": 2}},
                        {"model_info": {"id": "d2", "num_retries": 2}},
                    ]}
                if path == "/router/settings":
                    return {"current_values": dict(self.values)}
                return {}

            def post(self, path, body, timeout=None):
                self.posts.append((path, body))
                self.values.update(body["router_settings"])
                return {"ok": True}

            def patch(self, path, body, timeout=None):
                self.patches.append((path, body))
                if failing_deployment and failing_deployment in path:
                    return {"error_status": 500}
                return {"ok": True}

        return Client()

    def test_failed_deployment_patch_is_not_reported_applied(self):
        entries = [entry(model_id="d1") for _ in range(40)]
        entries += [failed(429, "quota will reset at 17:00", model_id="d1")
                    for _ in range(40)]
        client = self._make_client(failing_deployment="/model/d1/update")
        with mock.patch.object(tuning, "fetch_logs", return_value=(entries, None)):
            report = tuning.tune(client, apply=True)
        self.assertFalse(report["applied"])
        self.assertEqual(report["error"], "update_failed")
        self.assertEqual(report["status"], 500)
        self.assertEqual(report["failed_deployment"], "d1")

    def test_failed_readback_get_is_reported_not_applied(self):
        class Client:
            def __init__(self):
                self.values = {"num_retries": 5}
                self.settings_calls = 0
                self.patches = []

            def get(self, path, timeout=None):
                if path.startswith("/spend/logs/v2"):
                    raise AssertionError("logs are injected")
                if path == "/model/info":
                    # Matches deployment change exactly so the deployment
                    # readback passes; settings readback is reached next.
                    return {"data": [{"model_info": {"id": "d1",
                                               "num_retries": 0,
                                               "allowed_fails": 1}}]}
                if path == "/router/settings":
                    # The first call (proposal read) succeeds; the second call
                    # (post-write readback) fails, which must be reported as
                    # readback_failed instead of being compared as settings.
                    self.settings_calls += 1
                    if self.settings_calls == 1:
                        return {"current_values": dict(self.values)}
                    return {"error_status": 503}
                return {}

            def post(self, path, body, timeout=None):
                self.values.update(body["router_settings"])
                return {"ok": True}

            def patch(self, path, body, timeout=None):
                self.patches.append((path, body))
                return {"ok": True}

        entries = [entry(model_id="d1") for _ in range(40)]
        entries += [failed(429, "quota will reset at 17:00", model_id="d1")
                    for _ in range(40)]
        client = Client()
        with mock.patch.object(tuning, "fetch_logs", return_value=(entries, None)):
            report = tuning.tune(client, apply=True)
        self.assertFalse(report["applied"])
        self.assertEqual(report["error"], "readback_failed")
        self.assertEqual(report["status"], 503)




def failed(code=None, message="", model_id="d1"):
    row = entry(ok=False, model_id=model_id)
    if code is not None or message:
        row["metadata"] = {"error_information": {
            "error_code": code, "error_message": message,
        }}
    return row


class FailureClassTest(unittest.TestCase):
    def test_a_provider_quota_is_not_flakiness(self):
        # ``You have reached your 5-hour usage limit`` is a hard usage cap:
        # every attempt inside the window fails identically, so the row is
        # never counted as a retryable failure.
        rows = [entry() for _ in range(90)]
        rows += [failed(429, "You have reached your 5-hour usage limit on this model")]
        summary = tuning.summarise(rows)
        self.assertEqual(summary["retryable_failures"], 0)
        self.assertEqual(summary["permanent_failures"], 1)
        self.assertEqual(summary["deployments"]["d1"]["quota_exhausted"], 1)
        self.assertEqual(summary["groups"]["auto"]["quota_exhausted"], 1)

    def test_a_per_minute_quota_message_is_still_retryable(self):
        # A bare "quota exceeded" is a short rate window, not a 5-hour cap: it
        # must keep buying retries and must not mark a provider as spent.
        row = failed(429, "per-minute quota exceeded; retry in 1 second")
        self.assertTrue(tuning.retryable(row))
        self.assertFalse(tuning.quota_exhausted(row))

    def test_report_keeps_quota_counts_of_excluded_deployments(self):
        # A fully spent deployment never succeeds, so it is excluded as dead
        # before ``summarise``; the report must still show the evidence that
        # drives its per-deployment change.
        entries = [entry(model_id="d2") for _ in range(40)]
        entries += [failed(429, "quota will reset at 17:00", model_id="d1")
                    for _ in range(40)]

        class Client:
            def get(self, path, timeout=None):
                if path == "/model/info":
                    return {"data": [
                        {"model_info": {"id": "d1", "num_retries": 2}},
                        {"model_info": {"id": "d2", "num_retries": 2}},
                    ]}
                if path == "/router/settings":
                    return {"current_values": {}}
                return {}

        with mock.patch.object(tuning, "fetch_logs", return_value=(entries, None)):
            report = tuning.tune(Client())
        self.assertEqual(report["evidence"]["quota_exhausted"], {"d1": 40})
        self.assertIn("d1", report["per_deployment"])

    def test_a_quota_failure_behind_a_full_success_sample_is_still_counted(self):
        # The retry-rate sample is bounded and newest-first, so enough newer
        # successes push an older quota failure out of it. Quota evidence is a
        # separate failure-only read and must not depend on that sample.
        quota = failed(429, "quota will reset at 17:00", model_id="d1")
        reads = []

        def fake_fetch(client, **kwargs):
            reads.append(kwargs.get("status"))
            if kwargs.get("status") == "failure":
                return [quota], None
            return [entry(model_id="d2") for _ in range(40)], None

        class Client:
            def get(self, path, timeout=None):
                if path == "/model/info":
                    return {"data": [{"model_info": {"id": "d1"}},
                                     {"model_info": {"id": "d2"}}]}
                return {"current_values": {}}

        with mock.patch.object(tuning, "fetch_logs", side_effect=fake_fetch):
            report = tuning.tune(Client())
        self.assertIn("failure", reads)
        self.assertEqual(report["evidence"]["quota_exhausted"], {"d1": 1})
        self.assertIn("d1", report["per_deployment"])

    def test_a_truncated_quota_read_is_reported_not_hidden(self):
        def fake_fetch(client, **kwargs):
            if kwargs.get("status") == "failure":
                return [], "spend_logs_truncated"
            return [entry(model_id="d2") for _ in range(40)], None

        class Client:
            def get(self, path, timeout=None):
                if path == "/model/info":
                    return {"data": [{"model_info": {"id": "d2"}}]}
                return {"current_values": {}}

        with mock.patch.object(tuning, "fetch_logs", side_effect=fake_fetch):
            report = tuning.tune(Client())
        self.assertEqual(report["quota_evidence_error"], "spend_logs_truncated")

    def test_a_quota_reset_wording_is_detected(self):
        self.assertTrue(tuning.quota_exhausted(
            failed(429, "quota will reset at 17:00")
        ))
        self.assertTrue(tuning.quota_exhausted(
            failed(429, "5-hour usage limit")
        ))
        self.assertFalse(tuning.quota_exhausted(
            failed(429, "rate limit exceeded, retry later")
        ))

    def test_quota_evidence_is_reported_per_deployment(self):
        rows = [entry(model_id="healthy") for _ in range(40)]
        rows += [entry(model_id="kimi-1", group="kimi")] * 20
        rows += [
            failed(429, "quota will reset in 2h", model_id="kimi-1")
            for _ in range(20)
        ]
        summary = tuning.summarise(rows)
        result = tuning.propose(summary, {})
        self.assertEqual(result["evidence"]["quota_exhausted"], {"kimi-1": 20})
        self.assertNotIn("healthy", result["evidence"]["quota_exhausted"])

    def test_a_spent_budget_does_not_buy_retries(self):
        entries = [entry() for _ in range(95)]
        entries += [failed(402, "Budget has been exceeded!") for _ in range(5)]
        summary = tuning.summarise(entries)
        self.assertEqual(summary["retryable_failures"], 0)
        self.assertEqual(summary["permanent_failures"], 5)
        result = tuning.propose(summary, {})
        self.assertEqual(result["settings"]["num_retries"], 0)
        self.assertEqual(result["evidence"]["permanent_failures"], 5)

    def test_rate_limits_and_timeouts_do_buy_retries(self):
        entries = [entry() for _ in range(60)]
        entries += [failed(429, "rate limit exceeded") for _ in range(20)]
        entries += [failed(message="ReadTimeout: upstream timed out") for _ in range(20)]
        summary = tuning.summarise(entries)
        self.assertEqual(summary["retryable_failures"], 40)
        self.assertGreaterEqual(tuning.propose(summary, {})["settings"]["num_retries"], 1)

    def test_auth_unavailable_wrapped_in_5xx_does_not_buy_retries(self):
        row = failed(503, "HTTP 503: auth_unavailable (no auth available)")
        self.assertFalse(tuning.retryable(row))
        self.assertEqual(row["metadata"]["error_information"]["error_code"], 503)
        self.assertEqual(
            row["metadata"]["error_information"]["error_message"],
            "HTTP 503: auth_unavailable (no auth available)",
        )

    def test_ordinary_transient_5xx_still_buys_retries(self):
        self.assertTrue(tuning.retryable(failed(503, "upstream temporarily unavailable")))


class LatencyEvidenceTest(unittest.TestCase):
    def test_a_missing_duration_is_not_a_zero_millisecond_call(self):
        rows = [entry(ms=0) for _ in range(40)] + [entry(ms=2000) for _ in range(10)]
        self.assertEqual(tuning.summarise(rows)["p50_ms"], 2000)

    def test_cache_hits_do_not_set_the_latency_floor(self):
        rows = [entry(ms=2) for _ in range(40)] + [entry(ms=2000) for _ in range(10)]
        for row in rows[:40]:
            row["cache_hit"] = "True"
        summary = tuning.summarise(rows)
        self.assertEqual(summary["p50_ms"], 2000)
        self.assertEqual(summary["total"], 50)



if __name__ == "__main__":
    unittest.main()
