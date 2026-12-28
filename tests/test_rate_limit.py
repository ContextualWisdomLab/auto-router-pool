"""CLIProxyAPI rate-limit episodes (ADR 0021): detection, backoff, clearing, persistence."""

import http.client
import io
import json
import random
import tempfile
import threading
import time
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from auto_router_pool import quarantine, rate_limit
from auto_router_pool.rate_limit import RateLimitPolicy

CRED = quarantine.CLIPROXY_CREDENTIAL
POLICY = RateLimitPolicy(grace_seconds=10, unannounced_bound_seconds=1000,
                         backoff_base_seconds=50, backoff_max_seconds=400, history=3)
IDENTITY = {"deployment": "d1", "model": "g", "upstream": "u", "credential": CRED,
            "scope": "blocked"}


def cooling(reset=None, status=429):
    return {"state": "cooldown", "status": status, "reset_seconds": reset,
            "reset_source": "reset_seconds" if reset is not None else None}


def cp_row(name, dep, upstream, *, blocked=True, credential=CRED, provider=None, **markers):
    params = {"model": "openai/" + upstream, "litellm_credential_name": credential}
    if provider:
        params["custom_llm_provider"] = provider
    return {"model_name": name, "litellm_params": params,
            "model_info": {"id": dep, "mode": "chat", "blocked": blocked, **markers}}


class PolicyTest(unittest.TestCase):
    def test_defaults_reuse_existing_policy_values(self):
        policy = RateLimitPolicy()
        self.assertEqual(policy.grace_seconds, 60.0)
        self.assertEqual(policy.unannounced_bound_seconds, quarantine.CLIPROXY_UNAVAILABLE_RETRY_SECONDS)
        self.assertEqual(policy.backoff_base_seconds, quarantine.CLIPROXY_COOLDOWN_RESET_MIN_INTERVAL)
        self.assertEqual(policy.report()["history"], 20)

    def test_environment_overrides_and_rejects_garbage(self):
        env = {name: "" for name in RateLimitPolicy.ENV.values()}
        self.assertEqual(RateLimitPolicy.from_env(env), RateLimitPolicy())
        env.update({"AUTO_POOL_RATE_LIMIT_GRACE_SECONDS": "5",
                    "AUTO_POOL_RATE_LIMIT_PROBE_HISTORY": "4"})
        policy = RateLimitPolicy.from_env(env)
        self.assertEqual((policy.grace_seconds, policy.history), (5.0, 4))
        with self.assertRaisesRegex(ValueError, "AUTO_POOL_RATE_LIMIT_GRACE_SECONDS"):
            RateLimitPolicy.from_env({"AUTO_POOL_RATE_LIMIT_GRACE_SECONDS": "soon"})
        with mock.patch.dict("os.environ", {"AUTO_POOL_RATE_LIMIT_BACKOFF_BASE_SECONDS": "7"}):
            self.assertEqual(RateLimitPolicy.from_env().backoff_base_seconds, 7.0)

    def test_invalid_bounds_are_refused(self):
        for bad in ({"grace_seconds": -1}, {"unannounced_bound_seconds": 0},
                    {"backoff_base_seconds": 0}, {"backoff_max_seconds": 1},
                    {"history": 0}):
            with self.assertRaises(ValueError):
                RateLimitPolicy(**bad)

    def test_non_finite_bounds_are_refused(self):
        """NaN compares False to everything, so a NaN bound would never fire."""
        for name in ("grace_seconds", "unannounced_bound_seconds",
                     "backoff_base_seconds", "backoff_max_seconds"):
            for raw in ("nan", "inf"):
                with self.subTest(name=name, raw=raw), \
                        self.assertRaisesRegex(ValueError, f"{name} must be finite"):
                    RateLimitPolicy.from_env({RateLimitPolicy.ENV[name]: raw})

    def test_backoff_doubles_to_the_cap_and_never_overflows(self):
        delays = [POLICY.backoff(n) for n in range(1, 8)]
        self.assertEqual(delays, [50, 100, 200, 400, 400, 400, 400])
        self.assertEqual(POLICY.backoff(10 ** 6), 400)
        self.assertEqual(POLICY.backoff(0), 50)


class ParseTest(unittest.TestCase):
    def test_duration_forms(self):
        self.assertEqual(rate_limit.duration_seconds(5), 5.0)
        self.assertEqual(rate_limit.duration_seconds(-3), 0.0)
        self.assertEqual(rate_limit.duration_seconds("183853"), 183853.0)
        self.assertEqual(rate_limit.duration_seconds("51h4m13s"), 51 * 3600 + 4 * 60 + 13.0)
        self.assertIsNone(rate_limit.duration_seconds(""))
        self.assertIsNone(rate_limit.duration_seconds("Wed, 21 Oct 2026"))
        self.assertIsNone(rate_limit.duration_seconds(True))
        self.assertIsNone(rate_limit.duration_seconds(float("nan")))

    def test_integer_too_large_for_a_float_is_not_a_number(self):
        """An oversized integer is unusable, like infinity: the next source is read."""
        huge = 10 ** 400
        self.assertIsNone(rate_limit._num(huge))
        self.assertIsNone(rate_limit._num(-huge))
        self.assertIsNone(rate_limit.duration_seconds(huge))
        self.assertIsNone(rate_limit.duration_seconds(float("inf")))
        # The same digits as text, or as h/m/s text, parse to infinity: no duration either.
        self.assertIsNone(rate_limit.duration_seconds("9" * 400))
        self.assertIsNone(rate_limit.duration_seconds("9" * 400 + "h"))
        body = '{"error":{"code":"model_cooldown","reset_seconds":%d}}' % huge
        reading = rate_limit.classify_response(429, body, {"Retry-After": "120"})
        self.assertEqual((reading["state"], reading["reset_seconds"], reading["reset_source"]),
                         ("cooldown", 120.0, "retry-after"))
        reading = rate_limit.classify_response(429, body)
        self.assertEqual((reading["state"], reading["reset_seconds"], reading["reset_source"]),
                         ("cooldown", None, None))

    def test_redact_hides_accounts_and_tokens(self):
        text = rate_limit.redact("acct someone@example.com key " + "a" * 40)
        self.assertNotIn("example.com", text)
        self.assertNotIn("a" * 40, text)
        self.assertEqual(rate_limit.redact(None), "")

    def test_redact_is_linear_on_a_long_word_and_still_redacts_after_it(self):
        started = time.process_time()
        text = rate_limit.redact("a" * 100_000 + " bob@example.com")
        # The quadratic scan needs tens of seconds for this input.
        self.assertLess(time.process_time() - started, 2.0)
        self.assertEqual(text, "<redacted> <account>")
        self.assertEqual(rate_limit.redact("x@y a.b+c@d-e.co.kr, plain"), "x@y <account>, plain")

    def test_live_cliproxy_cooldown_shape(self):
        # Verbatim shape of the 2026-12-20 live answer for gpt-6-astra.
        body = json.dumps({"error": {
            "code": "model_cooldown",
            "last_upstream_error": "usage_limit_reached: The usage limit has been reached",
            "message": "All credentials for model gpt-6-astra are cooling down",
            "model": "gpt-6-astra", "reset_seconds": 171414, "reset_time": "47h36m54s"}}).encode()
        reading = rate_limit.classify_response(429, body, {"Retry-After": "171414"})
        self.assertEqual(reading["state"], "cooldown")
        self.assertEqual(reading["reset_seconds"], 171414.0)
        self.assertEqual(reading["reset_source"], "reset_seconds")
        self.assertIn("usage_limit_reached", reading["last_upstream_error"])

    def test_reset_falls_back_to_retry_after_then_reset_time(self):
        reading = rate_limit.classify_response(429, b'{"error":{"message":"x"}}', {"Retry-After": "90"})
        self.assertEqual((reading["reset_seconds"], reading["reset_source"]), (90.0, "retry-after"))
        reading = rate_limit.classify_response(
            429, b'{"error":{"message":"cooling down","reset_time":"1m"}}', {})
        self.assertEqual((reading["reset_seconds"], reading["reset_source"]), (60.0, "reset_time"))
        reading = rate_limit.classify_response(429, b"not json", None)
        self.assertEqual((reading["reset_seconds"], reading["reset_source"]), (None, None))
        self.assertIsNone(reading["last_upstream_error"])

    def test_states_are_kept_apart(self):
        classify = rate_limit.classify_response
        self.assertEqual(classify(200, b'{"id":"x"}')["state"], "ok")
        self.assertEqual(classify(402, b'{"error":{"message":"pay"}}')["state"], "budget")
        self.assertEqual(classify(400, b'{"error":{"message":"Insufficient credits"}}')["state"], "budget")
        self.assertEqual(classify(400, b'{"error":{"message":"Budget has been exceeded! usage limit reached"}}')["state"], "budget")
        self.assertEqual(classify(503, b'{"error":{"message":"auth_unavailable: no auth available"}}')["state"], "server_error")
        # A 5xx is never a rate limit from its wording alone ...
        self.assertEqual(classify(500, b'{"error":{"message":"Hosted_vllmException - Too Many Requests"}}')["state"], "server_error")
        # ... but the proxy's own cooldown code is.
        self.assertEqual(classify(503, b'{"error":{"code":"model_cooldown","message":"x"}}')["state"], "cooldown")
        self.assertEqual(classify(400, b'{"error":{"message":"Too Many Requests"}}')["state"], "cooldown")
        self.assertEqual(classify(400, b'{"error":{"message":"bad"}}')["state"], "error")
        self.assertEqual(classify(400, b'{"error":"flat"}')["state"], "error")
        self.assertEqual(classify(400, "[]")["state"], "error")


class FakeResponse:
    def __init__(self, status, body, headers=None):
        self.status, self._body, self.headers = status, body, headers or {}

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class ProbeTest(unittest.TestCase):
    def test_success_and_loopback_rewrite(self):
        seen = []

        def opener(request, timeout):
            seen.append(request.full_url)
            return FakeResponse(200, b'{"id":"ok"}')
        reading = rate_limit.probe_cliproxy("http://host.docker.internal:8317/v1", "k", "m", opener=opener)
        self.assertEqual(reading["state"], "ok")
        self.assertEqual(seen, ["http://127.0.0.1:8317/v1/chat/completions"])
        rate_limit.probe_cliproxy("http://proxy", "k", "m", opener=opener)
        self.assertEqual(seen[-1], "http://proxy/v1/chat/completions")

    def test_http_errors_and_transport_failures(self):
        def raises(error):
            def opener(request, timeout):
                raise error
            return opener
        error = urllib.error.HTTPError("u", 429, "x", {"Retry-After": "30"},
                                       io.BytesIO(b'{"error":{"code":"model_cooldown"}}'))
        reading = rate_limit.probe_cliproxy("http://p", "k", "m", opener=raises(error))
        self.assertEqual((reading["state"], reading["reset_seconds"]), ("cooldown", 30.0))

        broken = urllib.error.HTTPError("u", 502, "x", None, None)
        broken.read = mock.Mock(side_effect=OSError("gone"))
        self.assertEqual(rate_limit.probe_cliproxy("http://p", "k", "m", opener=raises(broken))["state"],
                         "server_error")
        self.assertEqual(
            rate_limit.probe_cliproxy("http://p", "k", "m", opener=raises(urllib.error.URLError("down")))["state"],
            "unreachable")
        self.assertEqual(rate_limit.probe_cliproxy(" ", "k", "m")["state"], "unavailable")


    def test_a_redirect_is_never_followed_with_the_key(self):
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(302)
                self.send_header("Location", f"http://localhost:{self.server.server_port}/elsewhere")
                self.end_headers()

            def do_GET(self):
                seen.append(self.headers.get("Authorization"))
                self.send_response(200)
                self.end_headers()

            def log_message(self, format, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            reading = rate_limit.probe_cliproxy(
                f"http://127.0.0.1:{server.server_port}", "test-key", "m")
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
        self.assertEqual(seen, [])
        self.assertEqual((reading["state"], reading["status"]), ("error", 302))

    def test_truncated_or_malformed_responses_are_classified_not_raised(self):
        """http.client's own errors are not OSError; none may abort the watcher."""
        def raises(error):
            def opener(request, timeout):
                raise error
            return opener
        # An error status whose body is cut short keeps its status and headers.
        truncated = urllib.error.HTTPError("u", 429, "x", {"Retry-After": "30"}, None)
        truncated.read = mock.Mock(side_effect=http.client.IncompleteRead(b'{"err', 400))
        reading = rate_limit.probe_cliproxy("http://p", "k", "m", opener=raises(truncated))
        self.assertEqual((reading["state"], reading["reset_seconds"], reading["reset_source"]),
                         ("cooldown", 30.0, "retry-after"))
        # A 200 whose body is cut short proves nothing: unmeasured, never ``ok``.
        class Cut(FakeResponse):
            def read(self):
                raise http.client.IncompleteRead(b"{", 400)
        reading = rate_limit.probe_cliproxy("http://p", "k", "m", opener=lambda r, timeout: Cut(200, b""))
        self.assertEqual(reading["state"], "unreachable")
        # A reply that is not HTTP at all is raised by urlopen itself.
        reading = rate_limit.probe_cliproxy(
            "http://p", "k", "m", opener=raises(http.client.BadStatusLine("NOT-HTTP")))
        self.assertEqual(reading["state"], "unreachable")


class EpisodePropertyTest(unittest.TestCase):
    """Fake-clock properties over many random schedules."""

    def schedule(self, rng, start, end, count):
        return sorted(rng.uniform(start, end) for _ in range(count))

    def test_no_false_positive_before_announced_reset_plus_grace(self):
        rng = random.Random(1)
        for _ in range(300):
            start = rng.uniform(0, 1e6)
            reset = rng.uniform(0, 5e5)
            deadline = start + reset + POLICY.grace_seconds
            record = rate_limit.observe(None, cooling(reset), start, POLICY, IDENTITY)
            for now in self.schedule(rng, start, deadline, rng.randint(0, 8)):
                # The countdown keeps announcing the same moment.
                record = rate_limit.observe(record, cooling(max(0.0, start + reset - now)), now, POLICY, IDENTITY)
                self.assertNotEqual(record["state"], "not_recovering")
            # A probe at exactly the deadline the record holds is still not a
            # positive (re-announcements can move it earlier by float rounding).
            held = rate_limit.detection_deadline(record, POLICY)
            self.assertLessEqual(held, deadline + 1e-6)
            record = rate_limit.observe(record, cooling(None), held, POLICY, IDENTITY)
            self.assertEqual(record["state"], "cooling")

    def test_detected_after_announced_reset_plus_grace(self):
        rng = random.Random(2)
        for _ in range(300):
            start = rng.uniform(0, 1e6)
            reset = rng.uniform(0, 5e5)
            late = start + reset + POLICY.grace_seconds + rng.uniform(0.001, 1e5)
            record = rate_limit.observe(None, cooling(reset), start, POLICY, IDENTITY)
            # A new, later announcement does not move the deadline that passed.
            record = rate_limit.observe(record, cooling(rng.uniform(0, 1e5)), late, POLICY, IDENTITY)
            self.assertEqual(record["state"], "not_recovering")
            self.assertEqual(record["reason"], "announced_reset_passed_still_limited")
            self.assertGreater(record["overdue_seconds"], 0)
            self.assertEqual(rate_limit.entry(record, late, probed=True)["recommended_action"],
                             "inspect_cliproxy_credentials")

    def test_unannounced_limit_uses_the_configured_bound(self):
        rng = random.Random(3)
        for _ in range(200):
            start = rng.uniform(0, 1e6)
            record = rate_limit.observe(None, cooling(None), start, POLICY, IDENTITY)
            early = start + rng.uniform(0, POLICY.unannounced_bound_seconds)
            record = rate_limit.observe(record, cooling(None), early, POLICY, IDENTITY)
            self.assertEqual(record["reason"], "no_reset_announced")
            late = start + POLICY.unannounced_bound_seconds + rng.uniform(0.001, 1e4)
            record = rate_limit.observe(record, cooling(None), late, POLICY, IDENTITY)
            self.assertEqual(record["reason"], "no_reset_announced_bound_exceeded")

    def test_one_success_clears_any_episode(self):
        rng = random.Random(4)
        for _ in range(200):
            record = None
            now = 0.0
            for _ in range(rng.randint(1, 10)):
                now += rng.uniform(0, 1e5)
                kind = rng.choice([cooling(rng.choice([None, rng.uniform(0, 1e4)])),
                                   {"state": "budget"}, {"state": "server_error"}, {"state": "error"}])
                record = rate_limit.observe(record, kind, now, POLICY, IDENTITY) or record
            self.assertIsNone(rate_limit.observe(record, {"state": "ok"}, now + 1, POLICY, IDENTITY))

    def test_backoff_is_monotone_bounded_and_never_delays_detection(self):
        rng = random.Random(5)
        for _ in range(200):
            now = rng.uniform(0, 1e6)
            reset = rng.choice([None, rng.uniform(0, 5e3)])
            record = rate_limit.observe(None, cooling(reset), now, POLICY, IDENTITY)
            previous = record["backoff_seconds"]
            for _ in range(rng.randint(1, 12)):
                self.assertLessEqual(record["next_probe_at"] - now, record["backoff_seconds"])
                deadline = rate_limit.detection_deadline(record, POLICY)
                if record["state"] == "cooling" and deadline > now:
                    self.assertLessEqual(record["next_probe_at"], deadline)
                now = record["next_probe_at"] + rng.uniform(0, 100)
                self.assertTrue(rate_limit.due(record, now))
                record = rate_limit.observe(
                    record, rng.choice([cooling(None), {"state": "server_error"}]), now, POLICY, IDENTITY)
                self.assertGreaterEqual(record["backoff_seconds"], previous)
                self.assertLessEqual(record["backoff_seconds"], POLICY.backoff_max_seconds)
                previous = record["backoff_seconds"]
            self.assertLessEqual(len(record["probes"]), POLICY.history)
            self.assertEqual(record["probe_count"], record["failed_probes"])

    def test_other_answers_are_their_own_states_and_keep_availability_held(self):
        record = rate_limit.observe(None, cooling(100), 0, POLICY, IDENTITY)
        self.assertIsNone(rate_limit.observe(None, {"state": "budget"}, 0, POLICY, IDENTITY))
        for reading, state, action in (
            ({"state": "budget"}, "budget_exhausted", "handled_by_budget_sweep"),
            ({"state": "server_error"}, "upstream_error", "investigate_upstream_error"),
            ({}, "unmeasured", "retry_probe"),
        ):
            later = rate_limit.observe(record, reading, 5000, POLICY, IDENTITY)
            self.assertEqual(later["state"], state)
            self.assertTrue(later["availability_held"])
            view = rate_limit.entry(later, 5000, probed=True)
            self.assertTrue(view["availability_held"])
            self.assertEqual(view["recommended_action"], action)
        unavailable_record = rate_limit.observe(record, {"state": "server_error"}, 5001,
                                                POLICY, IDENTITY)
        assert unavailable_record is not None
        self.assertEqual(rate_limit.unavailable_ids({
            "other": [rate_limit.entry(unavailable_record, 5001, probed=True)]
        }), {"d1"})

    def test_an_intervening_error_does_not_postpone_the_deadline_probe(self):
        for reading, state in (({"state": "server_error"}, "upstream_error"),
                               ({"state": "budget"}, "budget_exhausted"),
                               ({}, "unmeasured")):
            record = rate_limit.observe(None, cooling(100), 0, POLICY, IDENTITY)
            record = rate_limit.observe(record, reading, 50, POLICY, IDENTITY)
            self.assertEqual((record["state"], record["next_probe_at"]), (state, 110))

    def test_earlier_announcement_moves_the_deadline_forward(self):
        record = rate_limit.observe(None, cooling(1000), 0, POLICY, IDENTITY)
        record = rate_limit.observe(record, {**cooling(100), "last_upstream_error": "x"}, 10, POLICY, IDENTITY)
        self.assertEqual(record["announced_reset_at"], 110)
        self.assertEqual(record["last_upstream_error"], "x")
        self.assertEqual(rate_limit.detection_deadline({"announced_reset_at": None}, POLICY), None)
        self.assertTrue(rate_limit.due({}, 0))
        self.assertTrue(rate_limit.due(None, 0))


class StateTest(unittest.TestCase):
    def test_save_preserves_or_omits_last_reset_throttle(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / rate_limit.STATE_FILE
            legacy = Path(tmp) / rate_limit.LEGACY_STATE_FILE
            self.assertTrue(rate_limit.save_state(path, {}, 10.0))
            legacy.write_text(json.dumps({"last_reset_at": True, "old": True}))
            self.assertTrue(rate_limit.save_state(path, {}, 20.0))
            saved = json.loads(path.read_text())
            self.assertNotIn("last_reset_at", saved)
            legacy.write_text(json.dumps({"last_reset_at": 15.0, "old": True}))
            self.assertTrue(rate_limit.save_state(path, {}, 30.0))
            saved = json.loads(path.read_text())
            self.assertEqual(saved["last_reset_at"], 15.0)
            self.assertNotIn("old", saved)
            # The v1 document belongs to the old writer and is never rewritten.
            self.assertEqual(json.loads(legacy.read_text())["last_reset_at"], 15.0)

    def test_legacy_and_v2_state_file_ownership_stays_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            legacy = home / rate_limit.LEGACY_STATE_FILE
            v2 = home / rate_limit.STATE_FILE
            legacy.write_text(json.dumps({"models": {}, "last_reset_at": 7.0}))
            self.assertTrue(rate_limit.save_state(v2, {}, 10.0))
            self.assertEqual(json.loads(legacy.read_text())["last_reset_at"], 7.0)
            # A rollback writer can replace v1 without touching v2 history.
            legacy.write_text(json.dumps({"models": {}}))
            self.assertEqual(json.loads(v2.read_text())["last_reset_at"], 7.0)
            self.assertEqual(rate_limit.load_state(v2), {})
            v2.write_text(json.dumps({"version": rate_limit.STATE_VERSION}))
            with self.assertRaisesRegex(ValueError, "state_read_failed"):
                rate_limit.load_state(v2)

    def test_index_write_failure_does_not_fail_v2_save(self):
        """The authoritative v2 episode document decides save success; the ID
        index is advisory only."""
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / rate_limit.STATE_FILE
            real_write = rate_limit.jsonstore.write_atomic

            def selective_write(target, data):
                if Path(target).name == "cliproxy-rate-limit-episode-index.json":
                    return False
                return real_write(target, data)

            with patch.object(rate_limit.jsonstore, "write_atomic", side_effect=selective_write):
                self.assertTrue(rate_limit.save_state(path, {}, 0.0))
                self.assertTrue((path).exists())

    def test_v2_directory_sync_failure_is_not_reported_as_saved(self):
        import errno
        import os

        if os.name != "posix":
            self.skipTest("directory sync is only attempted on POSIX")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / rate_limit.STATE_FILE
            real_sync = os.fsync
            directory_calls = []

            def sync(fd):
                if os.path.samestat(os.fstat(fd), path.parent.stat()):
                    directory_calls.append(fd)
                    raise OSError(errno.EIO, "directory sync failed")
                real_sync(fd)

            with mock.patch.object(rate_limit.jsonstore.os, "fsync", side_effect=sync):
                self.assertFalse(rate_limit.save_state(path, {}, 10.0))
            self.assertGreaterEqual(len(directory_calls), 1)
            self.assertEqual(json.loads(path.read_text())["version"], rate_limit.STATE_VERSION)
            self.assertTrue((path.parent / "cliproxy-rate-limit-episode-index.json").exists())

    def test_v2_write_failure_is_never_reported_as_saved(self):
        """The authoritative v2 file, not the ID index, decides save success."""
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / rate_limit.STATE_FILE
            real_write = rate_limit.jsonstore.write_atomic

            def selective_write(target, data):
                if Path(target) == path:
                    return False
                return real_write(target, data)

            with patch.object(rate_limit.jsonstore, "write_atomic", side_effect=selective_write):
                self.assertFalse(rate_limit.save_state(path, {}, 0.0))
                self.assertTrue((Path(tmp) / "cliproxy-rate-limit-episode-index.json").exists())

    def test_load_rejects_bad_files_and_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / rate_limit.STATE_FILE
            self.assertEqual(rate_limit.load_state(None), {})
            self.assertEqual(rate_limit.load_state(path), {})
            self.assertEqual(rate_limit.load_state(Path(tmp) / "different.json"), {})
            path.write_text("[]")
            with self.assertRaisesRegex(ValueError, "state_read_failed"):
                rate_limit.load_state(path)
            report = rate_limit.snapshot(Path(tmp), now=0, policy=POLICY)
            self.assertFalse(report["state_readable"])
            self.assertEqual(report["state_error"], "state_read_failed")
            path.write_text(json.dumps({"deployments": {
                "ok": {"deployment": "ok", "started_at": 1},
                "mismatch": {"deployment": "other", "started_at": 1},
                "nostart": {"deployment": "nostart"},
            }}))
            self.assertEqual(list(rate_limit.load_state(path)), ["ok"])

    def test_unreadable_legacy_file_is_an_error_not_an_empty_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / rate_limit.STATE_FILE
            self.assertEqual(rate_limit.load_state(path), {})
            path.with_name(rate_limit.LEGACY_STATE_FILE).write_text('{"models": {')
            with self.assertRaisesRegex(ValueError, "state_read_failed"):
                rate_limit.load_state(path)
            report = rate_limit.cliproxy_rate_limit_watch(
                [cp_row("g", "d1", "u")], lambda _d: ("ok", ""), lambda _u: cooling(1),
                home=Path(tmp), apply=True, now=0, workers=1, policy=POLICY)
            self.assertEqual(report["state_error"], "state_read_failed")
            self.assertFalse(path.exists())

    def test_version_one_file_is_migrated_with_its_start_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / rate_limit.STATE_FILE
            path.with_name(rate_limit.LEGACY_STATE_FILE).write_text(json.dumps({"models": {
                "gpt-6-astra": {"deployments": ["a", 7], "first_seen": 100.0, "last_seen": 200.0,
                                "reset_seconds": 50.0, "expected_release": 250.0},
                "nostart": {"deployments": ["b"]},
                "broken": "x",
            }}))
            episodes = rate_limit.load_state(path)
            self.assertEqual(list(episodes), ["a"])
            self.assertFalse(path.exists())
            self.assertEqual(episodes["a"]["started_at"], 100.0)
            self.assertEqual(episodes["a"]["announced_reset_at"], 250.0)
            self.assertTrue(rate_limit.due(episodes["a"], 200.0))


class WatchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self.health_calls = []
        self.probe_calls = []
        self.verdict = ("rate_limited", "all credentials are cooling down")
        self.answer = cooling(100)

    def tearDown(self):
        self.tmp.cleanup()

    def health(self, deployment):
        self.health_calls.append(deployment)
        return self.verdict

    def probe(self, upstream):
        self.probe_calls.append(upstream)
        return self.answer

    def watch(self, rows, now, apply=True, **kwargs):
        return rate_limit.cliproxy_rate_limit_watch(
            rows, self.health, self.probe, home=self.home, apply=apply, now=now,
            workers=1, policy=POLICY, **kwargs)

    def test_maintenance_success_persists_recovery_until_next_watch_plan(self):
        rows = [cp_row("g", "d1", "u", blocked=False)]
        self.answer = cooling(1)
        limited = self.watch(rows, 0, cooled={"d1"})
        self.assertIn("d1", rate_limit.unavailable_ids(limited))
        self.answer = {"state": "ok", "status": 200}
        maintenance = self.watch(rows, 5000, cooled=set())
        self.assertEqual(maintenance["cleared"][0]["reason"], "probe_answered")
        self.assertTrue(rate_limit.recovery_pending(self.home))
        # Simulate a later `--watch`: episode is gone but pending forces a plan.
        next_tick = rate_limit.snapshot(self.home, now=5001, policy=POLICY)
        self.assertEqual(rate_limit.unavailable_ids(next_tick), set())
        self.assertEqual(next_tick["recovery_pending_ids"], ["d1"])
        self.assertTrue(rate_limit.recovery_pending(self.home))
        rate_limit.clear_recovery_pending(self.home)
        self.assertFalse(rate_limit.recovery_pending(self.home))

    def test_reset_throttle_takes_newest_across_v1_and_v2(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            v2 = home / rate_limit.STATE_FILE
            v1 = home / rate_limit.LEGACY_STATE_FILE
            v2.write_text(json.dumps({"last_reset_at": 900.0}))
            v1.write_text(json.dumps({"last_reset_at": 1700.0}))
            self.assertTrue(rate_limit.save_state(v2, {}, 2000.0))
            saved = json.loads(v2.read_text())
            self.assertEqual(saved["last_reset_at"], 1700.0)
            v2.write_text(json.dumps({"last_reset_at": 2500.0}))
            v1.write_text(json.dumps({"last_reset_at": 1700.0}))
            self.assertTrue(rate_limit.save_state(v2, {}, 3000.0))
            self.assertEqual(json.loads(v2.read_text())["last_reset_at"], 2500.0)

    def test_screened_upstream_error_never_holds_availability(self):
        rows = [cp_row("h", "d2", "v")]
        report = rate_limit.cliproxy_rate_limit_watch(
            rows, lambda _d: ("model_cooldown", ""),
            lambda _u: {"state": "server_error", "status": 502},
            home=self.home, apply=False, now=0, workers=1, policy=POLICY)
        item = report["other"][0]
        self.assertFalse(item["availability_held"])
        self.assertEqual(rate_limit.unavailable_ids(report), set())

    def test_preview_never_writes_recovery_marker(self):
        rows = [cp_row("g", "d1", "u", blocked=False)]
        record = rate_limit.observe(None, cooling(1), 0, POLICY,
                                    {**IDENTITY, "scope": "cooldown"})
        assert record is not None
        rate_limit.save_state(self.home / rate_limit.STATE_FILE, {"d1": record}, 0)
        self.answer = {"state": "ok", "status": 200}
        self.watch(rows, 5000, apply=False, cooled=set())
        self.assertFalse(rate_limit.recovery_pending(self.home))

    def test_flags_after_reset_defers_while_backing_off_and_survives_restart(self):
        rows = [cp_row("g", "d1", "u"), cp_row("g", "d2", "u", auto_pool_quarantined=True)]
        first = self.watch(rows, 0)
        self.assertEqual((first["cooling_count"], first["probed_upstreams"]), (2, 1))
        self.assertEqual(first["cooling"][1]["blocked_by"], ["auto_pool_quarantined"])
        # Not yet due: no health, no probe, still reported.
        self.health_calls.clear()
        deferred = self.watch(rows, 20)
        self.assertEqual((deferred["deferred"], self.health_calls, len(self.probe_calls)), (2, [], 1))
        self.assertFalse(deferred["cooling"][0]["probed_this_run"])
        # The state file is the only memory: a new process reads it back.
        late = self.watch(rows, 200)
        self.assertEqual(late["not_recovering_count"], 2)
        item = late["not_recovering"][0]
        self.assertEqual(item["started_at"], rate_limit._iso(0))
        self.assertEqual(item["age_seconds"], 200)
        self.assertEqual(item["last_probe"]["kind"], "cooldown")
        self.assertEqual(rate_limit.unavailable_ids(late), {"d1", "d2"})
        self.assertEqual(rate_limit.summary(late)["not_recovering"][0]["deployment"], "d1")
        snap = rate_limit.snapshot(self.home, now=200, policy=POLICY)
        self.assertEqual(snap["not_recovering_count"], 2)
        # One answering probe ends it, and the plan gets the group back.
        self.answer = {"state": "ok", "status": 200}
        restored = self.watch(rows, 10_000)
        self.assertEqual([c["reason"] for c in restored["cleared"]], ["probe_answered"] * 2)
        self.assertEqual(rate_limit.plan_drift(restored, rows, ["g"]), ["g"])
        self.assertEqual(rate_limit.load_state(self.home / rate_limit.STATE_FILE), {})

    def test_preview_writes_nothing(self):
        self.watch([cp_row("g", "d1", "u")], 0, apply=False)
        self.assertFalse((self.home / rate_limit.STATE_FILE).exists())
        report = rate_limit.cliproxy_rate_limit_watch(
            [cp_row("g", "d1", "u")], self.health, self.probe, now=0, workers=1, policy=POLICY)
        self.assertIsNone(report["state_file"])

    def test_cooled_unblocked_deployment_stays_unavailable_until_it_answers(self):
        rows = [cp_row("g", "d1", "u", blocked=False)]
        self.answer = cooling(None)
        self.watch(rows, 0, cooled={"d1"})
        self.assertEqual(self.health_calls, [])  # the Redis cooldown is the screen
        # LiteLLM's own cooldown expired, but the episode is kept and judged.
        late = self.watch(rows, 2000)
        self.assertEqual(late["not_recovering"][0]["scope"], "cooldown")
        self.assertEqual(rate_limit.plan_drift(late, rows, ["g", "other"]), ["g"])
        self.assertEqual(rate_limit.plan_drift(late, rows + [cp_row("g", "d9", "v", blocked=False)], ["g"]), [])

    def test_empty_registry_read_preserves_saved_episodes(self):
        """An unreadable /model/info (empty rows) is an outage, not a withdrawal."""
        rows = [cp_row("g", "d1", "u"), cp_row("h", "d2", "v")]
        self.watch(rows, 0)
        before = json.loads((self.home / rate_limit.STATE_FILE).read_text())
        empty = self.watch([], 100)
        self.assertTrue(empty["registry_read_empty"])
        self.assertEqual({item["deployment"] for item in empty["cooling"]}, {"d1", "d2"})
        self.assertEqual(sorted(rate_limit.load_state(self.home / rate_limit.STATE_FILE)), ["d1", "d2"])
        after = json.loads((self.home / rate_limit.STATE_FILE).read_text())
        self.assertEqual(after["deployments"], before["deployments"])
        self.assertIsNone(empty["state_saved"])
        # The empty state (no episodes at all) is an ordinary empty report.
        clean_home = Path(self.tmp.name) / "clean"
        clean_home.mkdir()
        clean = rate_limit.cliproxy_rate_limit_watch(
            [], self.health, self.probe, home=clean_home, apply=True, now=101,
            workers=1, policy=POLICY)
        self.assertNotIn("registry_read_empty", clean)
        self.assertEqual(clean["cooling"], [])

    def test_sweep_verified_recovery_is_reconciled_into_the_report(self):
        report = {
            "cooling": [],
            "not_recovering": [
                {"deployment": "d1", "model": "g", "upstream": "u", "state": "not_recovering",
                 "availability_held": True},
                {"deployment": "d2", "model": "h", "upstream": "v", "state": "cooling",
                 "availability_held": True},
            ],
            "other": [{"deployment": "d3", "model": "k", "upstream": "w", "state": "budget_exhausted",
                       "availability_held": False}],
            "cleared": [],
        }
        rate_limit.reconcile_recovered(report, {"d1", "d2"})
        self.assertEqual([item["deployment"] for item in report["not_recovering"]], [])
        self.assertEqual([item["deployment"] for item in report["other"]], ["d3"])
        self.assertEqual((report["not_recovering_count"], report["stuck_count"]), (0, 0))
        self.assertEqual({c["deployment"]: c["reason"] for c in report["cleared"]},
                         {"d1": "recovery_sweep_unblocked", "d2": "recovery_sweep_unblocked"})
        self.assertEqual([c["previous_state"] for c in report["cleared"]],
                         ["not_recovering", "cooling"])
        # A held recovery offers the group back to the plan, like probe_answered.
        self.assertEqual(rate_limit.plan_drift(report, [], ["g", "h"]), ["g", "h"])
        # A recovered entry that never held availability is dropped silently.
        quiet = {"cooling": [], "not_recovering": [], "cleared": [],
                 "other": [{"deployment": "d4", "state": "unmeasured",
                            "availability_held": False}]}
        rate_limit.reconcile_recovered(quiet, {"d4"})
        self.assertEqual(quiet["other"], [])
        self.assertEqual(quiet["cleared"], [])
        # Nothing to reconcile: no cleared entries, no churn.
        untouched = {"cooling": [{"deployment": "d9"}], "not_recovering": [], "other": [], "cleared": []}
        rate_limit.reconcile_recovered(untouched, set())
        self.assertEqual(untouched["cleared"], [])
        self.assertEqual(untouched["cooling"], [{"deployment": "d9"}])

    def test_overlay_stored_falls_back_only_after_a_failed_save(self):
        measured = {"state_saved": None, "cooling": [], "not_recovering": [{"deployment": "d1"}],
                    "other": [], "cleared": []}
        stored = {"cooling": [], "not_recovering": [], "other": []}
        rate_limit.overlay_stored(measured, stored)
        self.assertEqual([item["deployment"] for item in measured["not_recovering"]], ["d1"])
        self.assertNotIn("not_recovering_count", measured)
        failed = {**measured, "state_saved": False}
        rate_limit.overlay_stored(failed, stored)
        self.assertEqual(failed["not_recovering"], [])
        self.assertEqual(failed["not_recovering_count"], 0)

    def test_answered_block_lift_preview_reports_cleared_without_writing_marker(self):
        record = rate_limit.observe(None, cooling(1), 0, POLICY, IDENTITY)
        assert record is not None
        rate_limit.save_state(self.home / rate_limit.STATE_FILE, {"d1": record}, 0)
        self.answer = {"state": "ok", "status": 200}
        preview = self.watch([cp_row("g", "d1", "u", blocked=False)], 100, apply=False)
        self.assertEqual(preview["cleared"][0]["reason"], "probe_answered")
        self.assertFalse(rate_limit.recovery_pending(self.home))
        applied = self.watch([cp_row("g", "d1", "u", blocked=False)], 101, apply=True)
        # The episode survived the preview; the applied run now ends it.
        self.assertEqual(applied["cleared"][0]["reason"], "probe_answered")
        self.assertTrue(rate_limit.recovery_pending(self.home))

    def test_migrated_episode_keeps_a_neutral_scope_until_probed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / rate_limit.STATE_FILE
            path.with_name(rate_limit.LEGACY_STATE_FILE).write_text(json.dumps({"models": {
                "up": {"deployments": ["d1"], "first_seen": 100.0, "last_seen": 200.0,
                       "reset_seconds": 50.0, "expected_release": 250.0},
            }}))
            migrated = rate_limit.load_state(path)
            self.assertEqual(migrated["d1"]["scope"], "cooldown")
            # An unblocked, uncooled row must not end the migrated episode
            # without a probe; the watcher asks the upstream directly.
            rows = [cp_row("g", "d1", "up", blocked=False)]
            report = rate_limit.cliproxy_rate_limit_watch(
                rows, lambda _d: ("ok", ""), lambda _u: cooling(10),
                home=Path(tmp), apply=False, now=240, workers=1, policy=POLICY)
            self.assertEqual(report["cooling"][0]["deployment"], "d1")
            self.assertEqual(report["cleared"], [])

    def test_probe_at_the_deadline_caps_the_next_probe(self):
        record = rate_limit.observe(None, cooling(100), 0, POLICY, IDENTITY)
        assert record is not None
        # POLICY grace is 10s: the deadline is t=110 and the probe lands on it.
        assert rate_limit.detection_deadline(record, POLICY) == 110.0
        record = rate_limit.observe(record, cooling(None), 110.0, POLICY, IDENTITY)
        self.assertEqual(record["state"], "cooling")
        self.assertLessEqual(record["next_probe_at"], 110.0)
        self.assertTrue(rate_limit.due(record, 110.0))

    def test_a_lifted_block_is_probed_at_once_and_only_an_answer_ends_the_episode(self):
        self.watch([cp_row("g", "d1", "u", auto_pool_live_failure_blocked=True)], 0)
        lifted = [cp_row("g", "d1", "u", blocked=False)]
        # t=10 is inside the backoff (next probe t=50): the lift makes it due.
        still = self.watch(lifted, 10)
        self.assertEqual((still["cleared"], len(self.probe_calls)), ([], 2))
        self.assertEqual(still["cooling"][0]["started_at"], rate_limit._iso(0))
        self.assertEqual(rate_limit.unavailable_ids(still), {"d1"})
        # The lift is consumed once; later ticks follow the backoff again.
        self.assertEqual(self.watch(lifted, 11)["deferred"], 1)
        self.answer = {"state": "ok", "status": 200}
        self.assertEqual(self.watch(lifted, 5000)["cleared"][0]["reason"], "probe_answered")

    def test_episode_ends_when_gone_moved_or_upstream_changes(self):
        rows = [cp_row("g", "d1", "u"), cp_row("h", "d2", "v"),
                cp_row("k", "d3", "w"), cp_row("j", "d4", "z")]
        self.watch(rows, 0)
        moved = [cp_row("g", "d1", "u", blocked=False),
                 cp_row("k", "d3", "w", credential="other"),
                 cp_row("j", "d4", "new-upstream")]
        cleared = self.watch(moved, 10)["cleared"]
        self.assertEqual({c["deployment"]: c["reason"] for c in cleared},
                         {"d2": "deployment_gone",
                          "d3": "left_cliproxy", "d4": "upstream_changed"})

    def test_recovery_sweep_is_not_held_by_a_flagged_episode(self):
        rows = [cp_row("g", "d1", "u"), cp_row("g", "d2", "u", blocked=False)]
        self.answer = cooling(None)
        self.watch(rows, 0)
        self.assertEqual(self.watch(rows, 5000)["not_recovering_count"], 1)

        class Client:
            def __init__(self):
                self.calls = []

            def post(self, path, body):
                self.calls.append((path, body))
                return {}

            def patch(self, path, body):
                return {}
        actions = quarantine.blocked_recovery_sweep(Client(), rows, lambda _d: "ok", apply=True, workers=1)
        self.assertEqual(actions[0]["action"], "unblocked")
        self.answer = {"state": "ok", "status": 200}
        self.assertEqual(self.watch(rows, 5001)["cleared"][0]["reason"], "probe_answered")

    def test_success_with_no_held_availability_does_not_write_pending(self):
        record = rate_limit.observe(None, cooling(100), 0, POLICY,
                                    {**IDENTITY, "scope": "cooldown"})
        assert record is not None
        record["availability_held"] = False
        rate_limit.save_state(self.home / rate_limit.STATE_FILE, {"d1": record}, 0)
        self.answer = {"state": "ok", "status": 200}
        result = self.watch([cp_row("g", "d1", "u", blocked=False)], 10000)
        self.assertEqual(result["cleared"][0]["reason"], "probe_answered")
        self.assertFalse(rate_limit.recovery_pending(self.home))

    def test_shared_upstream_success_clears_early_and_uses_receipt_time(self):
        rows = [cp_row("g", "d1", "u", blocked=False),
                cp_row("h", "d2", "u", blocked=False)]
        # Both episodes have independent schedules; one due probe is enough for
        # the shared upstream and must clear both episodes.
        record = rate_limit.observe(None, cooling(None), 0, POLICY,
                                    {**IDENTITY, "deployment": "d1", "scope": "cooldown"})
        assert record is not None
        record["next_probe_at"] = 100.0
        record2 = {**record, "deployment": "d2", "next_probe_at": 10000.0}
        rate_limit.save_state(self.home / rate_limit.STATE_FILE,
                              {"d1": record, "d2": record2}, 0.0)
        self.answer = {"state": "ok", "status": 200}
        result = self.watch(rows, 200, cooled=set())
        self.assertEqual({item["deployment"] for item in result["cleared"]}, {"d1", "d2"})

        ticks = iter([200.0, 203.0, 211.0])
        self.answer = cooling(60)
        result = rate_limit.cliproxy_rate_limit_watch(
            [cp_row("g", "d1", "u", blocked=False)], self.health, self.probe,
            home=self.home, apply=True, now=None, clock=lambda: next(ticks),
            workers=1, policy=POLICY, cooled={"d1"},
        )
        item = result["cooling"][0]
        self.assertEqual(item["last_probe"]["at"], rate_limit._iso(203.0))
        self.assertEqual(item["announced_reset_at"], rate_limit._iso(263.0))

    def test_quota_early_reset_is_scoped_to_native_openai(self):
        rows = [cp_row("g", "d1", "gpt-6", blocked=False),
                cp_row("devin", "d2", "devin/gpt-6", blocked=False)]
        owners = {"gpt-6": "openai", "devin/gpt-6": "openai"}
        quota = {"accounts": [{"plan_type": "pro", "allowed": True,
                               "limit_reached": False, "model_usage": {}}]}
        result = rate_limit.cliproxy_rate_limit_watch(
            rows, self.health, lambda _u: cooling(10000), home=self.home, apply=True,
            now=0, workers=1, policy=POLICY, cooled={"d1", "d2"},
            model_owners=owners, quota_probe=quota,
        )
        states = {item["deployment"]: item["reason"] for item in result["not_recovering"]}
        self.assertEqual(states, {"d1": "upstream_quota_already_reset"})
        self.assertEqual(result["stuck_count"], 1)

    def test_quota_provider_skips_empty_owners_and_unavailable_evidence(self):
        rows = [cp_row("g", "d1", "gpt-6", blocked=False)]
        calls = []
        report = rate_limit.cliproxy_rate_limit_watch(
            rows, self.health, lambda _u: cooling(10000), home=self.home, apply=False,
            now=0, workers=1, policy=POLICY, cooled={"d1"},
            model_owners=lambda: None, quota_probe=lambda: calls.append(1),
        )
        self.assertEqual(calls, [])
        self.assertEqual(report["cooling_count"], 1)
        owners = {"gpt-6": "openai"}
        report = rate_limit.cliproxy_rate_limit_watch(
            rows, self.health, lambda _u: cooling(10000), home=self.home, apply=False,
            now=0, workers=1, policy=POLICY, cooled={"d1"},
            model_owners=owners, quota_probe={"accounts": []},
        )
        self.assertEqual(report["cooling_count"], 1)

    def test_out_of_scope_rows_are_never_tracked(self):
        rows = [
            # hosted_vllm throttling on its own credential is an ordinary limit (PR #113).
            cp_row("v", "d1", "vllm-model", credential="nim", provider="hosted_vllm"),
            cp_row("", "d2", "u"),
            {"model_name": "x", "litellm_params": {}, "model_info": {}},
            cp_row("free", "d3", "u", blocked=False),
        ]
        report = self.watch(rows, 0, cooled={"d1"})
        self.assertEqual((self.health_calls, self.probe_calls, report["cooling"]), ([], [], []))

    def test_screened_group_that_is_not_rate_limited_is_reported_once(self):
        rows = [cp_row("g", "d1", "u"), cp_row("h", "d2", "v"), cp_row("k", "d3", "w")]
        answers = {"u": {"state": "budget", "status": 402, "detail": "pay"},
                   "v": "garbage", "w": {"state": "ok"}}
        report = rate_limit.cliproxy_rate_limit_watch(
            rows, lambda _d: ("model_cooldown", ""), lambda up: answers[up],
            home=self.home, apply=True, now=0, workers=1, policy=POLICY)
        states = {item["deployment"]: item["state"] for item in report["other"]}
        self.assertEqual(states, {"d1": "budget_exhausted", "d2": "unmeasured"})
        self.assertEqual(report["other"][0]["detail"], "pay")
        self.assertEqual(rate_limit.load_state(self.home / rate_limit.STATE_FILE), {})

    def test_healthy_or_unrelated_verdict_is_not_probed(self):
        self.verdict = "ok"
        report = self.watch([cp_row("g", "d1", "u")], 0)
        self.assertEqual((report["checked_groups"], self.probe_calls), (1, []))

    def test_state_read_failure_is_not_an_empty_snapshot(self):
        path = self.home / rate_limit.STATE_FILE
        path.write_text("not-json")
        report = rate_limit.snapshot(self.home, now=10, policy=POLICY)
        self.assertFalse(report["state_readable"])
        self.assertEqual(report["state_error"], "state_read_failed")
        self.assertFalse(report["state_saved"])
        self.assertEqual(report["not_recovering"], [])
        watch = self.watch([cp_row("g", "d1", "u")], 10)
        self.assertFalse(watch["state_readable"])
        self.assertEqual(watch["state_error"], "state_read_failed")
        self.assertFalse(watch["state_saved"])
        self.assertEqual(rate_limit._registry_episodes(self.home), [])
        index = self.home / "cliproxy-rate-limit-episode-index.json"
        index.write_text(json.dumps({"deployments": ["d1", "bad" ]}))
        fail_closed = rate_limit.snapshot(self.home, now=11, policy=POLICY)
        self.assertIn("d1", rate_limit.unavailable_ids(fail_closed))

    def test_block_lift_pending_write_failure_is_reported(self):
        record = rate_limit.observe(None, cooling(1), 0, POLICY, IDENTITY)
        assert record is not None
        rate_limit.save_state(self.home / rate_limit.STATE_FILE, {"d1": record}, 0)
        # A broken pending document is replaced, but a write failure still
        # prevents the caller from reporting durable recovery.
        pending_path = self.home / "auto-pool-rate-limit-recovery-pending.json"
        pending_path.write_text("[]")
        real_write = rate_limit.jsonstore.write_atomic

        def selective_write(path, data):
            if Path(path) == pending_path:
                return False
            return real_write(path, data)

        with mock.patch.object(rate_limit.jsonstore, "write_atomic", side_effect=selective_write):
            report = self.watch([cp_row("g", "d1", "new", blocked=False)], 100)
        self.assertFalse(report["recovery_pending_saved"])
        self.assertEqual(report["recovery_pending_error"], "recovery_marker_write_failed")

    def test_an_earlier_marker_write_failure_is_not_hidden_by_a_later_success(self):
        """Two re-pointed deployments in one run: the first marker write fails."""
        episodes = {}
        for dep in ("d1", "d2"):
            record = rate_limit.observe(None, cooling(1), 0, POLICY,
                                        {**IDENTITY, "deployment": dep})
            assert record is not None
            episodes[dep] = record
        rate_limit.save_state(self.home / rate_limit.STATE_FILE, episodes, 0)
        pending_path = self.home / "auto-pool-rate-limit-recovery-pending.json"
        real_write = rate_limit.jsonstore.write_atomic
        marker_writes = []

        def first_marker_write_fails(path, data):
            if Path(path) == pending_path:
                marker_writes.append(data)
                if len(marker_writes) == 1:
                    return False
            return real_write(path, data)

        rows = [cp_row("g", "d1", "new", blocked=False), cp_row("g", "d2", "new", blocked=False)]
        with mock.patch.object(rate_limit.jsonstore, "write_atomic",
                               side_effect=first_marker_write_fails):
            report = self.watch(rows, 100)
        self.assertEqual(len(marker_writes), 2)
        self.assertFalse(report["recovery_pending_saved"])
        self.assertEqual(report["recovery_pending_error"], "recovery_marker_write_failed")
        self.assertFalse(report["state_saved"])

    def test_recovery_pending_write_failure_is_reported(self):
        rows = [cp_row("g", "d1", "u", blocked=False)]
        limited = rate_limit.observe(None, cooling(1), 0, POLICY,
                                     {**IDENTITY, "scope": "cooldown"})
        assert limited is not None
        rate_limit.save_state(self.home / rate_limit.STATE_FILE, {"d1": limited}, 0)
        (self.home / "auto-pool-rate-limit-recovery-pending.json").write_text("[]")
        with mock.patch.object(rate_limit.jsonstore, "write_atomic", return_value=False):
            self.answer = {"state": "ok", "status": 200}
            report = self.watch(rows, 5000, cooled=set())
        self.assertFalse(report["state_saved"])
        self.assertEqual(report["state_error"], "recovery_marker_write_failed")

    def test_v2_save_success_is_decided_by_the_episode_file(self):
        """A failed ID index write cannot mask a successful v2 episode save."""
        from unittest.mock import patch
        path = self.home / rate_limit.STATE_FILE
        real_write = rate_limit.jsonstore.write_atomic
        with patch.object(rate_limit.jsonstore, "write_atomic", side_effect=lambda p, data:
                         False if Path(p).name == "cliproxy-rate-limit-episode-index.json"
                         else real_write(p, data)):
            self.assertTrue(rate_limit.save_state(path, {}, 0))
            self.assertTrue(path.exists())

    def test_save_failure_is_reported(self):
        from unittest.mock import patch
        rows = [cp_row("g", "d1", "u")]
        with patch.object(rate_limit, "save_state", return_value=False):
            report = self.watch(rows, 0)
        self.assertIs(report["state_saved"], False)
        self.assertEqual(report["state_error"], "state_write_failed")
        self.assertIs(rate_limit.summary(report)["state_saved"], False)

    def test_entry_without_probes_and_unknown_state(self):
        record = {"deployment": "d", "started_at": 0, "state": "mystery"}
        item = rate_limit.entry(record, 5, probed=False)
        self.assertEqual((item["last_probe"], item["recommended_action"]), (None, "retry_probe"))
        report = rate_limit._empty_report(POLICY, None)
        rate_limit._file(report, item)
        self.assertEqual(report["other"], [item])
        self.assertEqual(rate_limit.unavailable_ids({"not_recovering": [{"deployment": 3}, "x"]}), set())
        self.assertEqual(rate_limit.summary({}), {"cooling": 0, "not_recovering": [],
                                                  "state_saved": None, "state_error": None})


class CliWiringTest(unittest.TestCase):
    def test_report_passes_redis_cooldowns_and_live_probe(self):
        from auto_router_pool import cli
        settings = cli.Settings(cliproxy_base="http://p", cpkey="k", home=Path("/nonexistent"))
        rows = [{"model_name": "g", "litellm_params": {"model": "openai/u",
                 "litellm_credential_name": cli.CLIPROXY_CREDENTIAL}, "model_info": {"id": "d1"}}]
        with mock.patch.object(cli, "cooldown_lookup", return_value=({"d1"}, True)), \
                mock.patch.object(rate_limit, "cliproxy_rate_limit_watch", return_value={}) as watch, \
                mock.patch.object(rate_limit, "probe_cliproxy", return_value={"state": "ok"}) as probe, \
                mock.patch.object(cli, "deployment_health_detail", return_value=("ok", "")) as health:
            cli.cliproxy_rate_limit_report(object(), rows, settings, apply=False)
            args, kwargs = watch.call_args
            self.assertEqual(kwargs["cooled"], {"d1"})
            args[1]("d1")
            args[2]("u")
            health.assert_called_once()
            probe.assert_called_once_with("http://p", "k", "u")

    def test_report_skips_redis_when_no_cliproxy_rows(self):
        from auto_router_pool import cli
        settings = cli.Settings(cliproxy_base="http://p", cpkey="k", home=Path("/nonexistent"))
        with mock.patch.object(cli, "cooldown_lookup") as lookup, \
                mock.patch.object(rate_limit, "cliproxy_rate_limit_watch", return_value={}) as watch:
            cli.cliproxy_rate_limit_report(object(), [], settings, apply=False)
            lookup.assert_not_called()
            self.assertEqual(watch.call_args.kwargs["cooled"], frozenset())



class RateLimitReviewFixesTest(unittest.TestCase):
    def test_iso_returns_none_for_out_of_range_timestamps(self):
        self.assertIsNone(rate_limit._iso(1e12))
        self.assertIsNone(rate_limit._iso(1e18))
        self.assertIsNone(rate_limit._iso(1e300))
        self.assertIsNone(rate_limit._iso(float("inf")))

    def test_cleared_event_preserves_availability_held_for_plan_drift(self):
        import tempfile
        from pathlib import Path

        row = {
            "model_name": "claude-opus-5-5",
            "litellm_params": {
                "model": "openai/claude-opus-5-5",
                "litellm_credential_name": rate_limit.CLIPROXY_CREDENTIAL,
            },
            "model_info": {"id": "dep-1", "blocked": False},
        }
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            rate_limit.save_state(
                home / rate_limit.STATE_FILE,
                {
                    "dep-1": {
                        "deployment": "dep-1",
                        "model": "claude-opus-5-5",
                        "upstream": "claude-opus-5-5",
                        "credential": rate_limit.CLIPROXY_CREDENTIAL,
                        "scope": "cooled",
                        "state": "cooling",
                        "availability_held": True,
                        "started_at": 1700000000.0,
                        "last_seen_at": 1700000100.0,
                        "probe_count": 2,
                    }
                },
                1700000100.0,
            )
            report = rate_limit.cliproxy_rate_limit_watch(
                [row],
                lambda _mid: ("rate_limited", "cooling"),
                lambda _u: {"state": "ok"},
                home=home,
                apply=False,
                now=1700000200.0,
                workers=1,
            )
        self.assertEqual(len(report["cleared"]), 1)
        self.assertTrue(report["cleared"][0]["availability_held"])
        self.assertTrue(rate_limit.plan_drift(report, [row], set()))




class MaintenanceCliExitTest(unittest.TestCase):
    def test_maintenance_only_exits_nonzero_when_rate_limit_state_is_unreadable(self):
        import io
        from contextlib import redirect_stdout
        from unittest import mock
        from auto_router_pool import cli

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / rate_limit.STATE_FILE).write_text("broken{json")
            settings = cli.Settings(
                litellm_base="http://litellm.test", key="k", home=home,
                cliproxy_base="http://cliproxy.test",
            )
            fake_client = mock.Mock()
            fake_client.get.return_value = {"data": []}
            fake_client.post.return_value = {}
            buf = io.StringIO()
            with mock.patch.object(cli, "Client", return_value=fake_client),                     mock.patch.object(cli, "models", return_value=[]),                     mock.patch.object(cli, "prompt_cache_drop_pass", return_value=[]),                     mock.patch.object(cli, "provider_prefix_pass", return_value=[]),                     mock.patch.object(cli, "routing_suffix_pass", return_value=[]),                     mock.patch.object(cli, "case_normalize_pass", return_value=[]),                     mock.patch.object(cli, "router_metadata_pass", return_value=[]),                     mock.patch.object(cli, "rename_numeric_suffix_groups", return_value=[]),                     mock.patch.object(cli, "context_sync_pass", return_value=[]),                     mock.patch.object(cli, "effort_suffix_pass", return_value=[]),                     mock.patch.object(cli, "chat_only_transport_pass", return_value=[]),                     mock.patch.object(cli, "price_sync_pass", return_value=[]),                     redirect_stdout(buf):
                code = cli._run_locked(cli.parse_args(["--maintenance"]), settings)
            self.assertEqual(code, 1)
            payload = json.loads(buf.getvalue())
            self.assertIs(payload["cliproxy_rate_limit"]["state_readable"], False)


    def _run_maintenance(self, home, argv, report):
        from contextlib import ExitStack, redirect_stdout
        from auto_router_pool import cli

        settings = cli.Settings(
            litellm_base="http://litellm.test", key="k", home=home,
            cliproxy_base="http://cliproxy.test",
        )
        fake_client = mock.Mock()
        fake_client.get.return_value = {"data": []}
        fake_client.post.return_value = {}
        buf = io.StringIO()
        passes = ("prompt_cache_drop_pass", "provider_prefix_pass", "routing_suffix_pass",
                  "case_normalize_pass", "router_metadata_pass", "rename_numeric_suffix_groups",
                  "context_sync_pass", "effort_suffix_pass", "chat_only_transport_pass",
                  "price_sync_pass")
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(cli, "Client", return_value=fake_client))
            stack.enter_context(mock.patch.object(cli, "models", return_value=[]))
            for name in passes:
                stack.enter_context(mock.patch.object(cli, name, return_value=[]))
            stack.enter_context(mock.patch.object(cli, "cliproxy_rate_limit_report", return_value=report))
            stack.enter_context(redirect_stdout(buf))
            code = cli._run_locked(cli.parse_args(argv), settings)
        return code, json.loads(buf.getvalue())

    def test_maintenance_fails_closed_when_the_episode_state_cannot_be_saved(self):
        """A failed episode write must not look like a clean tick (quarantine is off here)."""
        report = {"state_readable": True, "state_saved": False, "state_error": "state_write_failed"}
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            code, payload = self._run_maintenance(home, ["--maintenance", "--apply"], report)
            self.assertEqual(code, 1)
            self.assertEqual(payload["cliproxy_rate_limit"]["state_error"], "state_write_failed")
            self.assertTrue((home / "auto-pool-replan-pending").exists())

    def test_maintenance_preview_with_failed_save_exits_nonzero_without_a_marker(self):
        report = {"state_readable": True, "state_saved": False, "state_error": "state_write_failed"}
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            code, _ = self._run_maintenance(home, ["--maintenance"], report)
            self.assertEqual(code, 1)
            self.assertFalse((home / "auto-pool-replan-pending").exists())

    def test_maintenance_with_a_saved_or_unwritten_state_still_exits_zero(self):
        for saved in (True, None):
            report = {"state_readable": True, "state_saved": saved}
            with tempfile.TemporaryDirectory() as tmp:
                home = Path(tmp)
                code, _ = self._run_maintenance(home, ["--maintenance", "--apply"], report)
                self.assertEqual(code, 0)
                self.assertFalse((home / "auto-pool-replan-pending").exists())


if __name__ == "__main__":
    unittest.main()
