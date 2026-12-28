import json
import unittest

from auto_router_pool.client import TOOL_PROBE_NAME, TOOL_PROBE_NONCE, probe_tool_roundtrip


class Replies:
    def __init__(self, *responses):
        self.responses = iter(responses)

    def post_with_headers(self, path, body, timeout):
        return next(self.responses)


def reply(served, *, first):
    headers = {} if served is None else {"x-litellm-model-id": served}
    if first:
        message = {"tool_calls": [{"id": "call_1", "function": {
            "name": TOOL_PROBE_NAME,
            "arguments": json.dumps({"nonce": TOOL_PROBE_NONCE}),
        }}]}
    else:
        message = {"content": "OK"}
    return {"choices": [{"message": message}]}, headers


class DeploymentBindingTest(unittest.TestCase):
    def test_first_response_404_without_identity_fails_closed(self):
        result = probe_tool_roundtrip(
            Replies(({"error_status": 404}, {})),
            "dep-a", methods=("forced",), expected_deployment="dep-a",
        )
        self.assertEqual(result["reason"], "deployment_id_missing")
        self.assertFalse(result["verified"])


    def test_malformed_first_body_preserves_matching_identity(self):
        result = probe_tool_roundtrip(
            Replies(([], {"x-litellm-model-id": "dep-a"})),
            "dep-a", methods=("forced",), expected_deployment="dep-a",
        )
        self.assertEqual(result["reason"], "malformed_response")
        self.assertFalse(result["verified"])

    def test_malformed_first_body_without_identity_fails_closed(self):
        result = probe_tool_roundtrip(
            Replies(([], {})),
            "dep-a", methods=("forced",), expected_deployment="dep-a",
        )
        self.assertEqual(result["reason"], "deployment_id_missing")
        self.assertFalse(result["verified"])

    def test_malformed_first_body_rejects_mismatching_identity(self):
        result = probe_tool_roundtrip(
            Replies(([], {"x-litellm-model-id": "dep-b"})),
            "dep-a", methods=("forced",), expected_deployment="dep-a",
        )
        self.assertEqual(result["reason"], "deployment_mismatch")
        self.assertFalse(result["verified"])

    def test_malformed_followup_body_rejects_mismatching_identity(self):
        result = probe_tool_roundtrip(
            Replies(
                reply("dep-a", first=True),
                ([], {"x-litellm-model-id": "dep-b"}),
            ),
            "dep-a", methods=("forced",), expected_deployment="dep-a",
        )
        self.assertEqual(result["reason"], "deployment_mismatch")
        self.assertFalse(result["verified"])

    def test_malformed_followup_body_without_identity_marks_missing_id(self):
        result = probe_tool_roundtrip(
            Replies(
                reply("dep-a", first=True),
                ([], {}),
            ),
            "dep-a", methods=("forced",), expected_deployment="dep-a",
        )
        self.assertEqual(result["followup"], "malformed_final")
        self.assertTrue(result["serving_id_missing"])
        self.assertFalse(result["roundtrip"])

    def test_malformed_followup_body_keeps_matching_identity_diagnostic(self):
        result = probe_tool_roundtrip(
            Replies(
                reply("dep-a", first=True),
                ([], {"x-litellm-model-id": "dep-a"}),
            ),
            "dep-a", methods=("forced",), expected_deployment="dep-a",
        )
        self.assertEqual(result["followup"], "malformed_final")
        self.assertFalse(result["roundtrip"])
        self.assertNotIn("serving_id_missing", result)

    def test_first_response_400_without_identity_fails_closed(self):
        result = probe_tool_roundtrip(
            Replies(({"error_status": 400}, {})),
            "dep-a", methods=("forced",), expected_deployment="dep-a",
        )
        self.assertEqual(result["reason"], "deployment_id_missing")
        self.assertFalse(result["verified"])

    def test_followup_errors_without_identity_keep_first_turn(self):
        for status in (400, 404):
            with self.subTest(status=status):
                result = probe_tool_roundtrip(
                    Replies(
                        reply("dep-a", first=True),
                        ({"error_status": status}, {}),
                    ),
                    "dep-a", methods=("forced",), expected_deployment="dep-a",
                )
                self.assertEqual(
                    (result["status"], result["verified"], result["roundtrip"]),
                    ("supported", True, False),
                )
                self.assertEqual(result["followup"], f"http_{status}")
                self.assertTrue(result["serving_id_missing"])
                self.assertEqual(result["served"], "dep-a")
                self.assertEqual(result["method"], "tool_roundtrip")
                self.assertEqual(result["probe_method"], "forced")
                self.assertEqual(result["attempts"], ["forced"])

    def test_successful_followup_without_identity_keeps_the_roundtrip(self):
        result = probe_tool_roundtrip(
            Replies(reply("dep-a", first=True), reply(None, first=False)),
            "dep-a", methods=("forced",), expected_deployment="dep-a",
        )
        self.assertEqual(
            (result["status"], result["verified"], result["roundtrip"]),
            ("supported", True, True),
        )
        self.assertTrue(result["serving_id_missing"])
        self.assertNotIn("followup", result)

    def test_empty_followup_without_identity_keeps_both_facts(self):
        result = probe_tool_roundtrip(
            Replies(
                reply("dep-a", first=True),
                ({"choices": [{"message": {"content": ""}}]}, {}),
            ),
            "dep-a", methods=("forced",), expected_deployment="dep-a",
        )
        self.assertEqual(
            (result["status"], result["verified"], result["roundtrip"]),
            ("supported", True, False),
        )
        self.assertEqual(result["followup"], "empty_final_answer")
        self.assertTrue(result["serving_id_missing"])

    def test_followup_mismatched_identity_still_fails_closed(self):
        result = probe_tool_roundtrip(
            Replies(reply("dep-a", first=True), reply("dep-b", first=False)),
            "dep-a", methods=("forced",), expected_deployment="dep-a",
        )
        self.assertEqual(result["reason"], "deployment_mismatch")
        self.assertFalse(result["verified"])

    def test_matching_identity_on_both_turns_is_supported(self):
        result = probe_tool_roundtrip(
            Replies(reply("dep-a", first=True), reply("dep-a", first=False)),
            "dep-a", methods=("forced",), expected_deployment="dep-a",
        )
        self.assertEqual((result["status"], result["verified"], result["roundtrip"]),
                         ("supported", True, True))
        self.assertNotIn("serving_id_missing", result)

if __name__ == "__main__":
    unittest.main()
