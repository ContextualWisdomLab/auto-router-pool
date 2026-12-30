import io
import socket
import unittest
import urllib.error
from unittest.mock import patch

from auto_router_pool.client import (
    GROUP_PROBE_TIMEOUT,
    Client,
    probe_with_usage,
    transport_error_kind,
    unavailable_reason,
)


class Response:
    def __init__(self, payload, headers):
        self.payload = payload
        self.headers = headers

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.payload


class ClientResponseTest(unittest.TestCase):
    def test_successful_invalid_json_keeps_serving_headers(self):
        response = Response(b"not-json", {"X-LiteLLM-Model-ID": "dep-a"})
        with patch("urllib.request.urlopen", return_value=response):
            payload, headers = Client("https://example.test", "key").post_with_headers(
                "/v1/chat/completions", {}
            )
        self.assertEqual(payload, {
            "error_status": "malformed_response",
            "error_body": "invalid_json",
        })
        self.assertEqual(headers["x-litellm-model-id"], "dep-a")


class TransportErrorKindTest(unittest.TestCase):
    def test_read_timeout_is_named_timeout_not_unreachable(self):
        # The gateway accepted the request and no answer arrived inside the
        # budget: that is a slow upstream, not a network failure.
        self.assertEqual(transport_error_kind(TimeoutError("timed out")), "timeout")
        self.assertEqual(
            transport_error_kind(urllib.error.URLError(socket.timeout("timed out"))),
            "timeout",
        )
        self.assertEqual(
            unavailable_reason(
                {"error_status": "unreachable", "error_kind": "timeout"}
            ),
            "unavailable_timeout",
        )

    def test_connect_failures_keep_their_own_names(self):
        self.assertEqual(
            transport_error_kind(
                urllib.error.URLError(ConnectionRefusedError(111, "refused"))
            ),
            "connect_refused",
        )
        self.assertEqual(
            transport_error_kind(
                urllib.error.URLError(socket.gaierror(-2, "no such host"))
            ),
            "dns_failure",
        )
        # A refused connection must not be relabelled as a timeout.
        self.assertEqual(
            unavailable_reason(
                {"error_status": "unreachable", "error_kind": "connect_refused"}
            ),
            "unavailable_unreachable",
        )

    def test_client_records_error_kind_and_keeps_error_status(self):
        with patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError(socket.timeout("timed out")),
        ):
            payload = Client("http://127.0.0.1:4000", "key").post(
                "/v1/chat/completions", {}
            )
        self.assertEqual(payload["error_status"], "unreachable")
        self.assertEqual(payload["error_kind"], "timeout")


class GroupProbeTimeoutTest(unittest.TestCase):
    def test_group_probe_waits_past_the_gateway_retry_horizon(self):
        seen = {}

        class RecordingClient:
            def post(self, path, body, timeout=None):
                seen["timeout"] = timeout
                return {"error_status": "unreachable", "error_kind": "timeout"}

        ok, reason, observation = probe_with_usage(RecordingClient(), "model-a")
        self.assertFalse(ok)
        self.assertEqual(reason, "unavailable_timeout")
        self.assertIsNone(observation)
        # LiteLLM fallback and 429 verdicts measured 50-67 s; 30 s cut them
        # off and recorded them as transport failures.
        self.assertEqual(seen["timeout"], GROUP_PROBE_TIMEOUT)
        self.assertGreaterEqual(GROUP_PROBE_TIMEOUT, 75)


if __name__ == "__main__":
    unittest.main()
