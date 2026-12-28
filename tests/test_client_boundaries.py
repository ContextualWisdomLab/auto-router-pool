"""Malformed registry and health replies cannot become deployment evidence."""
import unittest
from unittest import TestCase, mock

from auto_router_pool.client import (
    Client,
    _request_shape_rejection,
    deployment_health_detail,
    models,
    verify_deployment,
)


class ClientBoundaryTest(TestCase):
    """Reject malformed evidence before it reaches a planner or recovery pass."""

    def test_direct_recovery_requires_serving_identity_and_output(self):
        """A successful sibling or absent ID header cannot authorize recovery."""
        gateway = Client("http://example.invalid", "fixture")
        answer = {"choices": [{"message": {"content": "OK"}}]}
        cases = [
            ({"error_status": 429}, {}, "direct_request_failed"),
            (answer, {}, "deployment_identity_unproven"),
            (answer, {"x-litellm-model-id": "sibling"}, "deployment_identity_unproven"),
            ({"choices": []}, {"x-litellm-model-id": "deployment"}, "direct_response_empty"),
            ({"choices": [{"message": {}}]}, {"x-litellm-model-id": "deployment"}, "direct_response_empty"),
        ]
        for payload, headers, reason in cases:
            with self.subTest(reason=reason), mock.patch.object(
                gateway, "post_with_headers", return_value=(payload, headers)
            ):
                self.assertEqual(verify_deployment(gateway, "deployment"), {"ok": False, "reason": reason})
        with mock.patch.object(gateway, "post_with_headers", return_value=(
            answer, {"X-LiteLLM-Model-ID": "deployment"}
        )) as request:
            result = verify_deployment(gateway, "deployment")
        self.assertTrue(result["ok"])
        self.assertEqual(result["deployment_id"], "deployment")
        self.assertEqual(request.call_args.args[1]["model"], "deployment")
        self.assertEqual(request.call_args.args[1]["cache"], {"no-cache": True, "no-store": True})
        self.assertEqual(request.call_args.args[1]["num_retries"], 0)

    def test_registry_rejects_an_invalid_response(self):
        """An unreadable registry is not returned as iterable model records."""
        gateway = Client("http://example.invalid", "fixture")
        for payload in (
            {}, {"error_status": 503}, {"data": "not rows"},
            {"data": ["not a row"]}, {"data": [{"model_name": "m"}, None]},
        ):
            with self.subTest(payload=payload), mock.patch.object(
                gateway, "get", return_value=payload
            ):
                self.assertEqual(models(gateway), [])

    def test_registry_keeps_valid_rows(self):
        """Valid registry rows reach the planner unchanged."""
        gateway = Client("http://example.invalid", "fixture")
        rows = [{"model_name": "m", "model_info": {"id": "deployment"}}]
        with mock.patch.object(gateway, "get", return_value={"data": rows}):
            self.assertEqual(models(gateway), rows)

    def test_malformed_health_endpoints_are_not_proof_of_recovery(self):
        """Neither a string nor a partly invalid list proves deployment health."""
        gateway = Client("http://example.invalid", "fixture")
        for endpoints in ("not rows", ["not a row"], [{}, None]):
            with self.subTest(endpoints=endpoints), mock.patch.object(
                gateway, "get", return_value={"healthy_endpoints": endpoints}
            ):
                self.assertEqual(deployment_health_detail(gateway, "deployment"), ("unknown", ""))

    def test_kimi_tool_choice_thinking_error_is_request_shape_not_denial(self):
        """Kimi's specified tool_choice rejection does not disprove tool support."""
        body = {"error": {"message": "tool_choice 'specified' is incompatible with thinking enabled"}}
        self.assertTrue(_request_shape_rejection(body))
        self.assertFalse(_request_shape_rejection({"error": {"message": "model does not support tools"}}))

    def test_patch_retries_transport_failure_and_returns_validation_error(self):
        """A stalled worker is retried; a 400 validation answer is not."""
        gateway = Client("http://example.invalid", "fixture")
        with mock.patch.object(
            gateway, "request", side_effect=[{"error_status": "unreachable"}, {"ok": True}]
        ) as request:
            self.assertEqual(gateway.patch("/model/id/update", {"x": 1}), {"ok": True})
            self.assertEqual(request.call_count, 2)
        with mock.patch.object(gateway, "request", return_value={"error_status": 400}) as request:
            self.assertEqual(gateway.patch("/model/id/update", {}), {"error_status": 400})
            self.assertEqual(request.call_count, 1)


if __name__ == "__main__":
    unittest.main()
