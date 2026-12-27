import unittest

from auto_router_pool.client import probe_decision_choice


class RecordingClient:
    """Returns a scripted status per path and records the order of attempts."""

    def __init__(self, statuses):
        self.statuses = statuses
        self.tried = []

    def post(self, path, body, timeout=None):
        self.tried.append(path)
        status = self.statuses.get(path)
        if status is None:
            return {"ok": True}
        return {"error_status": status}


class DecisionProbeTest(unittest.TestCase):
    def test_a_rate_limit_on_one_route_does_not_skip_the_other(self):
        # The live gateway answered 429 on /v1/decisions for every decision
        # model while /v1/systemone was never asked. A classifier that works on
        # one route must not be discarded because the other route is busy.
        client = RecordingClient({"/v1/decisions": 429})
        ok, reason = probe_decision_choice(client, "jev-latest")
        self.assertTrue(ok)
        self.assertIn("/v1/systemone", client.tried)
        self.assertTrue(reason.endswith("systemone"))

    def test_both_routes_refusing_is_still_a_failure(self):
        client = RecordingClient({"/v1/decisions": 429, "/v1/systemone": 402})
        ok, reason = probe_decision_choice(client, "jev")
        self.assertFalse(ok)
        self.assertEqual(client.tried, ["/v1/decisions", "/v1/systemone"])
        self.assertIn("402", reason)

    def test_a_shape_error_still_moves_on_to_the_other_route(self):
        client = RecordingClient({"/v1/decisions": 400})
        ok, reason = probe_decision_choice(client, "clef")
        self.assertTrue(ok)
        self.assertEqual(client.tried[-1], "/v1/systemone")

    def test_unreachable_route_does_not_crash_or_skip_the_other_route(self):
        client = RecordingClient({"/v1/decisions": "unreachable"})
        ok, reason = probe_decision_choice(client, "clef")
        self.assertTrue(ok)
        self.assertEqual(client.tried, ["/v1/decisions", "/v1/systemone"])


if __name__ == "__main__":
    unittest.main()
