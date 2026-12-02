import unittest

from auto_router_pool import limits


def row(name, identifier="id-1", tpm=None, rpm=None):
    return {"model_name": name,
            "model_info": {"id": identifier, "tpm": tpm, "rpm": rpm}}


def entry(minute, ok=True, tokens=100, group="g", second=0):
    return {
        "model_group": group,
        "status": "success" if ok else "failure",
        "startTime": f"2026-12-02T05:{minute:02d}:{second:02d}+00:00",
        "total_tokens": tokens,
    }


class ObservedLimitsTest(unittest.TestCase):
    def test_the_busiest_minute_is_the_rate_the_provider_allowed(self):
        found = limits.observed_limits([
            entry(1), entry(1, tokens=300), entry(1),
            entry(2), entry(3),
        ])
        self.assertEqual(found["g"]["rpm"], 3)
        self.assertEqual(found["g"]["tpm"], 500)
        self.assertEqual(found["g"]["minutes"], 3)

    def test_failed_calls_do_not_count_towards_the_rate(self):
        found = limits.observed_limits([
            entry(1), entry(2), entry(3),
            entry(1, ok=False), entry(1, ok=False),
        ])
        self.assertEqual(found["g"]["rpm"], 1)

    def test_two_minutes_of_traffic_are_not_enough(self):
        self.assertEqual(
            limits.observed_limits([entry(1), entry(2)]),
            {},
        )

    def test_an_unreadable_timestamp_is_skipped(self):
        found = limits.observed_limits([
            {"model_group": "g", "status": "success", "startTime": "not a date"},
            entry(1), entry(2), entry(3),
        ])
        self.assertEqual(found["g"]["minutes"], 3)


class UnknownTest(unittest.TestCase):
    def test_a_group_that_states_its_limits_is_left_alone(self):
        self.assertEqual(limits.unknown([row("a", tpm=10, rpm=2)]), {})

    def test_a_group_with_either_limit_missing_is_unknown(self):
        found = limits.unknown([row("a", tpm=10), row("b")])
        self.assertEqual(sorted(found), ["a", "b"])


class RouterRowTest(unittest.TestCase):
    def router(self, name="auto"):
        return {
            "model_name": name,
            "litellm_params": {"complexity_router_config": {"tiers": {}}},
            "model_info": {"id": "router-id"},
        }

    def test_a_router_is_not_given_a_provider_limit(self):
        # Its log is the sum of its members; a cap derived from that would
        # throttle routing for a reason no provider stated.
        self.assertEqual(limits.unknown([self.router()]), {})

    def test_a_known_router_name_is_skipped_even_without_config(self):
        row = {"model_name": "auto", "litellm_params": {},
               "model_info": {"id": "router-id"}}
        self.assertEqual(limits.unknown([row]), {})


class ApplyTest(unittest.TestCase):
    class Client:
        def __init__(self):
            self.patches = []

        def patch(self, path, body):
            self.patches.append((path, body))
            return {"ok": True}

    def test_a_preview_writes_nothing(self):
        client = self.Client()
        report = limits.apply_limits(
            client, [row("a")], {"a": {"rpm": 5, "tpm": 500}}, apply=False
        )
        self.assertEqual(client.patches, [])
        self.assertEqual(report["would_write"][0]["rpm"], 5)

    def test_an_applied_run_writes_every_deployment_of_the_group(self):
        client = self.Client()
        report = limits.apply_limits(
            client,
            [row("a", "id-1"), row("a", "id-2", tpm=1, rpm=1)],
            {"a": {"rpm": 5, "tpm": 500}},
            apply=True,
        )
        self.assertEqual(len(report["written"]), 1)
        self.assertEqual(client.patches[0][1]["model_info"]["tpm"], 500)

    def test_a_group_without_measurement_is_not_written(self):
        client = self.Client()
        report = limits.apply_limits(client, [row("a")], {}, apply=True)
        self.assertEqual(client.patches, [])
        self.assertEqual(report["would_write"], [])


if __name__ == "__main__":
    unittest.main()
