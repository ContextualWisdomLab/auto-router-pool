"""A provider that recovers must bring its quarantined deployment back.

The fake gateway models the LiteLLM behaviour the live registry showed on
2026-12-20:

* ``/health?model_id=`` calls the upstream even when the deployment is blocked;
* a chat request pinned to a blocked deployment is refused with
  "... is currently paused and cannot accept requests" (HTTP 503) and the
  upstream is never called;
* ``/model/info`` repeats a deployment under every ``model_group_alias`` source,
  so a retired redirect name carries the live deployment's id;
* replicas reload an unblock on a timer, so the first pinned request after an
  unblock can still be refused as paused.

The upstream recovers at a fixed time on a fake clock.
"""
import copy
from http.client import IncompleteRead
from json import JSONDecodeError
import unittest
from unittest.mock import patch

from auto_router_pool import pool, quarantine
from auto_router_pool.client import deployment_health_detail, verify_deployment


class Clock:
    def __init__(self):
        self.now = 0.0

    def sleep(self, seconds):
        self.now += seconds


class FakeGateway:
    """Deployments, alias projections and LiteLLM's block semantics."""

    def __init__(self, clock, *, recovers_at, reload_lag=0.0, chat_ok=True):
        self.clock = clock
        self.recovers_at = recovers_at
        self.reload_lag = reload_lag
        self.chat_ok = chat_ok
        self.deployments = {}
        self.aliases = {}
        self.unblocked_at = {}
        self.upstream_calls = []
        self.writes = []
        self.base = None

    def add(self, group, deployment, upstream, **info):
        self.deployments[deployment] = {
            "model_name": group,
            "litellm_params": {
                "model": upstream,
                "litellm_credential_name": quarantine.CLIPROXY_CREDENTIAL,
            },
            "model_info": {"id": deployment, "mode": "chat",
                           "max_input_tokens": 400000, **info},
        }

    def rows(self):
        out = [copy.deepcopy(row) for row in self.deployments.values()]
        for source, target in self.aliases.items():
            for row in self.deployments.values():
                if row["model_name"] == target:
                    alias = copy.deepcopy(row)
                    alias["model_name"] = source
                    out.append(alias)
        return out

    def _upstream_up(self):
        return self.clock.now >= self.recovers_at

    def _paused(self, deployment):
        info = self.deployments[deployment]["model_info"]
        if info.get("blocked"):
            return True
        since = self.unblocked_at.get(deployment)
        return since is not None and self.clock.now < since + self.reload_lag

    def get(self, path, timeout=None):
        if path == "/model/info":
            return {"data": self.rows()}
        if path.startswith("/health?model_id="):
            deployment = path.split("=", 1)[1]
            self.upstream_calls.append(("health", deployment))
            model = self.deployments[deployment]["litellm_params"]["model"]
            if self._upstream_up():
                return {"healthy_endpoints": [{"model": model}],
                        "unhealthy_endpoints": []}
            return {"error_status": 503, "error_body": {
                "healthy_endpoints": [],
                "unhealthy_endpoints": [{"model": model, "error": (
                    "litellm.RateLimitError: All credentials for model are "
                    "cooling down (last error: usage_limit_reached)")}],
            }}
        raise AssertionError(path)

    def post_with_headers(self, path, body, timeout=None):
        assert path == "/v1/chat/completions", path
        deployment = body["model"]
        if self._paused(deployment):
            model = self.deployments[deployment]["litellm_params"]["model"]
            return {"error_status": 503, "error_body": {"error": {"message": (
                f"litellm.ServiceUnavailableError: Model '{model}' is currently "
                "paused and cannot accept requests.")}}}, {}
        self.upstream_calls.append(("chat", deployment))
        if not (self._upstream_up() and self.chat_ok):
            return {"error_status": 500, "error_body": {"error": {
                "message": "upstream error"}}}, {}
        return ({"choices": [{"message": {"content": "OK"}}]},
                {"x-litellm-model-id": deployment})

    def post(self, path, body, timeout=None):
        self.writes.append((path, body.get("model_id")))
        info = self.deployments[body["model_id"]]["model_info"]
        if path == "/model/unblock":
            info["blocked"] = False
            self.unblocked_at[body["model_id"]] = self.clock.now
            return {}
        if path == "/model/block":
            info["blocked"] = True
            self.unblocked_at.pop(body["model_id"], None)
            return {}
        raise AssertionError(path)

    def patch(self, path, body):
        deployment = path.split("/")[2]
        self.writes.append(("PATCH", deployment))
        self.deployments[deployment]["model_info"].update(body.get("model_info") or {})
        return {}


def run_sweep(gateway, clock, *, apply=True, retired=frozenset({"claude-fable-5"})):
    return quarantine.cliproxy_recovery_sweep(
        gateway, gateway.rows(),
        lambda deployment: deployment_health_detail(gateway, deployment),
        retired=set(retired),
        direct_verify=lambda deployment: verify_deployment(gateway, deployment),
        pause_delays=(0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0),
        sleep=clock.sleep,
        apply=apply,
        workers=1,
    )


class RecoveredProviderReturnsTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.gateway = FakeGateway(self.clock, recovers_at=100.0, reload_lag=1.2)
        # The group's only deployment was quarantined during the outage, and the
        # retired name redirects to it, as claude-fable-5 -> claude-fable-5-2 did.
        self.gateway.add("claude-fable-5-2", "cp-fable", "openai/claude-fable-5-2",
                         blocked=True, **{quarantine.MARKER: True})
        self.gateway.aliases["claude-fable-5"] = "claude-fable-5-2"

    def test_a_recovered_quarantined_deployment_returns_to_the_candidate_pool(self):
        # During the outage nothing is written and the group stays excluded.
        actions = run_sweep(self.gateway, self.clock)
        self.assertEqual([a["reason"] for a in actions], ["health_rate_limited"])
        self.assertEqual(self.gateway.writes, [])
        self.assertEqual(
            pool.group_state(self.gateway.rows(), "claude-fable-5-2"),
            (False, "all_blocked"),
        )

        # The provider recovers; the next run must prove it and lift the block.
        self.clock.now = 200.0
        actions = run_sweep(self.gateway, self.clock)
        self.assertEqual(
            [(a["deployment"], a["action"]) for a in actions],
            [("cp-fable", "unblocked")],
        )
        info = self.gateway.deployments["cp-fable"]["model_info"]
        self.assertFalse(info["blocked"])
        self.assertFalse(info[quarantine.MARKER])
        # The identity proof reached the upstream through the deployment itself.
        self.assertIn(("chat", "cp-fable"), self.gateway.upstream_calls)
        self.assertEqual(
            pool.group_state(self.gateway.rows(), "claude-fable-5-2"),
            (True, "registered"),
        )

    def test_a_failed_pinned_proof_restores_the_block_and_marker(self):
        self.gateway.chat_ok = False
        self.clock.now = 200.0
        actions = run_sweep(self.gateway, self.clock)
        self.assertEqual(
            [(a["action"], a["reason"]) for a in actions],
            [("kept", "direct_request_failed")],
        )
        info = self.gateway.deployments["cp-fable"]["model_info"]
        self.assertTrue(info["blocked"])
        self.assertTrue(info[quarantine.MARKER])
        self.assertEqual(
            [path for path, _ in self.gateway.writes],
            ["/model/unblock", "/model/block"],
        )

    def test_a_pause_that_outlives_every_reload_retry_is_reblocked(self):
        self.gateway.reload_lag = 10_000.0
        self.clock.now = 200.0
        actions = run_sweep(self.gateway, self.clock)
        self.assertEqual(actions[0]["reason"], "deployment_paused")
        self.assertTrue(self.gateway.deployments["cp-fable"]["model_info"]["blocked"])

    def test_preview_writes_nothing_and_names_the_pending_proof(self):
        self.clock.now = 200.0
        actions = run_sweep(self.gateway, self.clock, apply=False)
        self.assertEqual(actions[0]["action"], "would_probe")
        self.assertEqual(self.gateway.writes, [])

    def test_a_retired_name_with_no_live_group_is_never_released(self):
        # Retirement is permanent: a deployment carried only by a retired name
        # is not probed or unblocked, even when its upstream answers.
        gateway = FakeGateway(self.clock, recovers_at=0.0)
        gateway.add("claude-opus-4-6", "cp-old", "openai/claude-opus-4-6",
                    blocked=True, **{quarantine.MARKER: True})
        actions = run_sweep(gateway, self.clock, retired=frozenset({"claude-opus-4-6"}))
        self.assertEqual(actions, [])
        self.assertEqual(gateway.writes, [])
        self.assertEqual(gateway.upstream_calls, [])

    def test_a_credential_budget_block_is_left_to_the_budget_sweep(self):
        # 402/credits is credential-wide and owned by budget_sweep: a foreign
        # *_blocked marker vetoes this sweep even when health answers.
        self.gateway.deployments["cp-fable"]["model_info"][
            "experientiallabs_credit_blocked"] = True
        self.clock.now = 200.0
        self.assertEqual(run_sweep(self.gateway, self.clock), [])
        self.assertEqual(self.gateway.writes, [])

    def test_a_verify_transport_exception_restores_the_block_and_continues(self):
        for error, reload_lag in (
            (JSONDecodeError("Expecting value", "<html>", 0), 0.0),
            (IncompleteRead(b"{", 1), 1.2),
        ):
            with self.subTest(error=type(error).__name__, reload_lag=reload_lag):
                gateway = FakeGateway(self.clock, recovers_at=0.0, reload_lag=reload_lag)
                for deployment in ("failing", "healthy"):
                    gateway.add(deployment, deployment, f"openai/{deployment}",
                                blocked=True, **{quarantine.MARKER: True})
                send = gateway.post_with_headers

                def broken_response(path, body, timeout=None):
                    payload, headers = send(path, body, timeout)
                    if body["model"] == "failing" and payload.get("choices"):
                        raise error
                    return payload, headers

                with patch.object(gateway, "post_with_headers", side_effect=broken_response):
                    actions = run_sweep(gateway, self.clock)

                self.assertEqual(
                    [(a["deployment"], a["action"], a["reason"]) for a in actions],
                    [("failing", "kept", f"direct_verify_error:{type(error).__name__}"),
                     ("healthy", "unblocked", "exact_deployment_verified")],
                )
                self.assertEqual(gateway.writes, [
                    ("/model/unblock", "failing"), ("/model/block", "failing"),
                    ("/model/unblock", "healthy"), ("PATCH", "healthy"),
                ])
                failing = gateway.deployments["failing"]["model_info"]
                self.assertTrue(failing["blocked"])
                self.assertTrue(failing[quarantine.MARKER])
                healthy = gateway.deployments["healthy"]["model_info"]
                self.assertFalse(healthy["blocked"])
                self.assertFalse(healthy[quarantine.MARKER])

    def test_a_readback_exception_restores_the_block(self):
        # /model/info also decodes JSON: an exception during the marker or
        # readback phase re-blocks instead of escaping the sweep.
        self.clock.now = 200.0
        gateway = self.gateway

        def broken_get(path, timeout=None):
            if path == "/model/info":
                raise ValueError("Expecting value: line 1 column 1")
            return FakeGateway.get(gateway, path, timeout)

        original_get = gateway.get
        gateway.get = broken_get  # type: ignore[method-assign]
        try:
            actions = run_sweep(gateway, self.clock)
        finally:
            gateway.get = original_get  # type: ignore[method-assign]
        self.assertEqual(actions[0]["action"], "failed")
        self.assertIn("readback_error", actions[0]["detail"])
        info = gateway.deployments["cp-fable"]["model_info"]
        self.assertTrue(info["blocked"])
        # The marker patch landed before the readback raised; the rollback must
        # restore it, or the next sweep (which requires a marker) skips the
        # re-blocked deployment forever.
        self.assertTrue(info[quarantine.MARKER])
        self.assertEqual(
            run_sweep(gateway, self.clock)[0]["action"], "unblocked",
        )

    def test_a_readback_mismatch_restores_the_marker(self):
        self.clock.now = 200.0
        gateway = self.gateway

        def stale_get(path, timeout=None):
            answer = FakeGateway.get(gateway, path, timeout)
            if path == "/model/info":
                answer = {"data": [
                    {**item, "model_info": {**item["model_info"], "blocked": True}}
                    for item in answer["data"]
                ]}
            return answer

        original_get = gateway.get
        gateway.get = stale_get  # type: ignore[method-assign]
        try:
            actions = run_sweep(gateway, self.clock)
        finally:
            gateway.get = original_get  # type: ignore[method-assign]
        self.assertEqual(actions[0]["action"], "failed")
        self.assertIn("deployment_readback_mismatch", actions[0]["detail"])
        info = gateway.deployments["cp-fable"]["model_info"]
        self.assertTrue(info["blocked"])
        self.assertTrue(info[quarantine.MARKER])


if __name__ == "__main__":
    unittest.main()
