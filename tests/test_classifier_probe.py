import unittest
from unittest.mock import patch

from auto_router_pool.cli import probed_classifier
from auto_router_pool.client import probe_classifier_rubric


class ScriptedClient:
    def __init__(self, replies):
        self.replies = replies
        self.bodies = []

    def post(self, path, body, timeout=None):
        self.bodies.append(body)
        return self.replies[body["model"]]


def answer(model, content):
    return {"model": model, "choices": [{"message": {"content": content}}]}


class RubricProbeTest(unittest.TestCase):
    def test_a_tier_name_proves_classification(self):
        client = ScriptedClient({"cheap": answer("cheap", "SIMPLE")})
        ok, reason, effort = probe_classifier_rubric(client, "cheap", "minimal")
        self.assertTrue(ok)
        self.assertEqual(client.bodies[0]["reasoning_effort"], "minimal")
        # The probe mirrors the published classifier call: a json_schema
        # response_format and the published output ceiling. A plain rubric
        # passed gemma-4-31b-it while live schema calls ended empty.
        self.assertEqual(
            client.bodies[0]["response_format"]["type"], "json_schema")
        self.assertEqual(client.bodies[0]["max_tokens"], 1024)
        # Comparable context to the live classifier's 32,000-character
        # window: a one-line probe proves a rung production cannot use.
        self.assertGreater(len(client.bodies[0]["messages"][1]["content"]), 4000)
        self.assertEqual(effort, "minimal")

    def test_blocked_group_fails(self):
        client = ScriptedClient({"cheap": {"error_status": 403}})
        ok, reason, effort = probe_classifier_rubric(client, "cheap")
        self.assertFalse(ok)
        self.assertIn("403", reason)

    def test_empty_reply_names_no_tier(self):
        client = ScriptedClient({"cheap": answer("cheap", "")})
        ok, reason, effort = probe_classifier_rubric(client, "cheap")
        self.assertFalse(ok)
        self.assertEqual(reason, "no_tier_named")

    def test_fallback_answer_proves_only_the_fallback(self):
        client = ScriptedClient({"cheap": answer("other", "SIMPLE")})
        ok, reason, effort = probe_classifier_rubric(client, "cheap")
        self.assertFalse(ok)
        self.assertIn("fallback", reason)


class ProbedSelectionTest(unittest.TestCase):
    def test_failed_group_is_banned_and_reselected(self):
        picks = iter(["blocked-cheap", "working"])
        banned_seen = []

        def fake_select(rows, candidates, floor, unavailable=(), **kwargs):
            banned_seen.append(set(unavailable))
            return next(picks), {"capacity_status": "unbounded"}

        client = ScriptedClient({
            "blocked-cheap": {"error_status": 403},
            "working": answer("working", "SIMPLE"),
        })
        status = {}
        with patch("auto_router_pool.cli.select_classifier", fake_select), patch(
            "auto_router_pool.cli.classifier_reasoning_effort", return_value="minimal"
        ):
            model, note = probed_classifier(
                client, [], {}, None, unavailable=(), status=status
            )
        self.assertEqual(model, "working")
        self.assertIn("blocked-cheap", banned_seen[1])
        self.assertEqual(status["blocked-cheap"], "classifier_unavailable_403")
        self.assertEqual(len(note["probe_attempts"]), 2)



class EffortLadderTest(unittest.TestCase):
    def test_none_answers_when_minimal_thinks_empty(self):
        class LadderClient:
            def post(self, path, body, timeout=None):
                if body.get("reasoning_effort") == "none":
                    return answer(body["model"], "SIMPLE")
                return answer(body["model"], "")

        ok, reason, effort = probe_classifier_rubric(LadderClient(), "cheap", "minimal")
        self.assertTrue(ok)
        self.assertEqual(effort, "none")


class ConfirmProbeTest(unittest.TestCase):
    def test_one_success_then_timeout_is_not_proof(self):
        class FlakyClient:
            def __init__(self):
                self.calls = 0
            def post(self, path, body, timeout=None):
                self.calls += 1
                if self.calls == 1:
                    return answer(body["model"], "SIMPLE")
                return {"error_status": "unreachable"}
        ok, reason, effort = probe_classifier_rubric(FlakyClient(), "cheap", "minimal")
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
