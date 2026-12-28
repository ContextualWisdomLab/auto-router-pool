import io
import unittest
from unittest.mock import patch

from auto_router_pool.client import Client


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


if __name__ == "__main__":
    unittest.main()
