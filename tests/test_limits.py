import unittest
from unittest import mock

from auto_router_pool import limits


def row(name, identifier="id-1", tpm=None, rpm=None):
    return {"model_name": name,
            "model_info": {"id": identifier, "tpm": tpm, "rpm": rpm}}


def entry(minute, ok=True, tokens=100, group="g", second=0, model_id=None,
          session=None, ttft=None, prompt=None, completion=None):
    row = {
        "model_group": group,
        "model_id": model_id,
        "status": "success" if ok else "failure",
        "startTime": f"2026-12-02T05:{minute:02d}:{second:02d}+00:00",
        "total_tokens": tokens,
    }
    if prompt is not None:
        row["prompt_tokens"] = prompt
    if completion is not None:
        row["completion_tokens"] = completion
    if session:
        row["session_id"] = session
    if ttft is not None:
        row["completionStartTime"] = f"2026-12-02T05:{minute:02d}:{ttft:02d}+00:00"
    return row


class ObservedLimitsTest(unittest.TestCase):
    def test_the_largest_answered_turn_is_measured_in_both_directions(self):
        # The biggest prompt and the biggest answer are separate facts: a model
        # can take long input and answer short. Both are recorded as the maximum
        # the endpoint was proved to serve.
        found = limits.observed_limits([
            entry(1, prompt=9000, completion=10),
            entry(2, prompt=200, completion=4000),
            entry(3, prompt=100, completion=50),
        ])["g"]
        self.assertEqual(found["in_tokens"], 9000)
        self.assertEqual(found["out_tokens"], 4000)

    def test_the_measured_token_mix_is_the_mean_of_both_sides(self):
        found = limits.observed_limits([
            entry(1, prompt=1000, completion=100),
            entry(2, prompt=3000, completion=300),
            entry(3, prompt=500, completion=20),
        ])["g"]
        self.assertAlmostEqual(found["in_per_turn"], 1500.0)
        self.assertAlmostEqual(found["out_per_turn"], 140.0)

    def test_the_log_mix_skips_rows_that_billed_no_tokens(self):
        # A row with no token counts says nothing about the mix; counting it as
        # a zero-token turn would halve the measured mix.
        mix = limits.log_mix([
            entry(1, prompt=2000, completion=200),
            entry(2, prompt=8000, completion=600),
            entry(3),
        ])
        assert mix is not None
        self.assertAlmostEqual(mix["in"], 5.0)
        self.assertAlmostEqual(mix["out"], 0.4)
        self.assertIsNone(limits.log_mix([entry(3)]))

    def test_the_busiest_minute_is_the_rate_the_provider_allowed(self):
        found = limits.observed_limits([
            entry(1), entry(1, tokens=300), entry(1),
            entry(2), entry(3),
        ])
        self.assertEqual(found["g"]["rpm"], 3)
        self.assertEqual(found["g"]["tpm"], 500)
        self.assertEqual(found["g"]["minutes"], 3)

    def test_no_solver_rounds_fractional_rates_up(self):
        # Capacity is an integer count; flooring a fractional window rate would
        # publish a limit below traffic the endpoint already served.
        with mock.patch.object(limits, "_capacity", return_value=None):
            found = limits.observed_limits([
                entry(0, second=0), entry(0, second=59),
                entry(1, second=59), entry(2),
            ])
        self.assertEqual(found["g"]["rpm"], 2)
        self.assertEqual(found["g"]["tpm"], 200)

    def test_no_solver_rounding_never_understates_fractional_capacity(self):
        # Exercise fractional window rates directly: the fallback must preserve
        # the integer ceiling required by the capacity program.
        with (mock.patch.object(limits, "_capacity", return_value=None),
              mock.patch.object(limits, "_window_totals",
                                side_effect=[[1.5]] * 3 + [[150.5]] * 3)):
            found = limits.observed_limits([
                entry(0), entry(1), entry(2),
            ])
        self.assertEqual(found["g"]["rpm"], 2)
        self.assertEqual(found["g"]["tpm"], 151)

    def test_a_burst_across_a_bucket_boundary_is_one_burst(self):
        # Three requests either side of the minute boundary, 40 seconds apart in
        # total: fixed buckets read two calm minutes, the sliding window reads
        # the six requests per minute the endpoint actually served.
        found = limits.observed_limits([
            entry(0, second=40), entry(0, second=50), entry(1, second=0),
            entry(1, second=10), entry(1, second=15), entry(1, second=20),
            entry(5), entry(6), entry(7),
        ])
        self.assertEqual(found["g"]["rpm"], 6)
        self.assertEqual(found["g"]["tpm"], 600)

    def test_the_turns_behind_a_rate_are_reported(self):
        # Two sessions of two turns each, 1200 tokens overall and one second to
        # first token: the rate is those turns, and the factors explain it.
        found = limits.observed_limits([
            entry(1, tokens=300, session="a", ttft=1),
            entry(2, tokens=300, session="a", ttft=1),
            entry(3, tokens=300, session="b", ttft=1),
            entry(4, tokens=300, session="b", ttft=1),
        ])["g"]
        self.assertEqual(found["turns"], 4)
        self.assertEqual(found["sessions"], 2)
        self.assertEqual(found["turns_per_session"], 2.0)
        self.assertEqual(found["tokens_per_turn"], 300.0)
        self.assertEqual(found["ttft_ms"], 1000.0)

    def test_a_row_without_a_session_is_its_own_session(self):
        found = limits.observed_limits([
            entry(1), entry(2), entry(3),
        ])["g"]
        self.assertEqual(found["sessions"], 3)
        self.assertEqual(found["turns_per_session"], 1.0)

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


class ObservedDeploymentLimitsTest(unittest.TestCase):
    def test_a_deployment_is_measured_on_its_own_traffic(self):
        # Two deployments of one group, each answering one request a minute:
        # the group total would say two, but neither deployment carried two.
        found = limits.observed_deployment_limits([
            entry(1, model_id="id-1"), entry(2, model_id="id-1"),
            entry(3, model_id="id-1"),
            entry(1, model_id="id-2"), entry(2, model_id="id-2"),
            entry(3, model_id="id-2"),
        ])
        self.assertEqual(found["id-1"]["rpm"], 1)
        self.assertEqual(found["id-2"]["rpm"], 1)

    def test_rows_without_a_deployment_id_are_not_attributed(self):
        self.assertEqual(limits.observed_deployment_limits([entry(1), entry(2)]), {})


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
            client, [row("a")], {"a": {"rpm": 5, "tpm": 500, "turns": 100}}, apply=False
        )
        self.assertEqual(client.patches, [])
        self.assertEqual(
            report["would_write"][0]["deployments"][0]["fields"],
            {"rpm": 5, "tpm": 500},
        )

    def test_a_measurement_fills_only_the_unstated_field(self):
        # The operator already claimed tpm=10 and the log never beat it, so that
        # ceiling stands; the unstated rpm is the one that gets a value.
        client = self.Client()
        limits.apply_limits(
            client, [row("a", "id-1", tpm=10)],
            {"a": {"rpm": 5, "tpm": 4, "turns": 100}}, apply=True,
        )
        self.assertEqual(client.patches[0][1]["model_info"], {"id": "id-1", "rpm": 5})

    def test_a_measured_rate_above_the_stated_one_raises_it(self):
        # Served traffic is proof the allowance is larger than the claim, so the
        # claim is the stale number, not the measurement.
        client = self.Client()
        report = limits.apply_limits(
            client, [row("a", "id-1", tpm=10)],
            {"a": {"rpm": 5, "tpm": 500, "turns": 100}}, apply=True,
            measured_wins=True,
        )
        self.assertEqual(client.patches[0][1]["model_info"],
                         {"id": "id-1", "rpm": 5, "tpm": 500})
        self.assertEqual(report["would_write"][0]["deployments"][0]["previous"],
                         {"tpm": 10})

    def test_a_thin_sample_is_not_written(self):
        # Three turns say the endpoint was called, not how fast it can go.
        client = self.Client()
        report = limits.apply_limits(
            client, [row("a")],
            {"a": {"rpm": 1, "tpm": 12, "turns": 3}}, apply=True,
        )
        self.assertEqual(client.patches, [])
        self.assertEqual(report["would_write"], [])

    def test_a_group_total_is_split_across_its_deployments(self):
        # The group figure is the sum over members, so a member's share is the
        # total spread evenly: the pair still adds up to what was measured, and
        # neither endpoint is left saying "no ceiling".
        client = self.Client()
        report = limits.apply_limits(
            client, [row("a", "id-1"), row("a", "id-2")],
            {"a": {"rpm": 100, "tpm": 9000, "turns": 100}}, apply=True,
        )
        written = {item["id"]: item["fields"] for item in report["written"]}
        self.assertEqual(written, {"id-1": {"rpm": 50, "tpm": 4500},
                                   "id-2": {"rpm": 50, "tpm": 4500}})
        self.assertEqual(report["would_write"][0]["deployments"][0]["basis"],
                         "group_share")

    def test_a_partly_rated_group_is_not_treated_as_a_lone_deployment(self):
        # ``unknown`` lists only the unrated member, so the group would look
        # single-deployment and the group total would be written as its rate.
        client = self.Client()
        report = limits.apply_limits(
            client, [row("a", "id-1", rpm=1, tpm=10), row("a", "id-2")],
            {"a": {"rpm": 100, "tpm": 9000, "turns": 100}}, apply=True,
        )
        written = {item["id"]: item["fields"] for item in report["written"]}
        self.assertEqual(written, {"id-2": {"rpm": 50, "tpm": 4500}})

    def test_a_per_deployment_measurement_wins_over_the_group_total(self):
        client = self.Client()
        report = limits.apply_limits(
            client, [row("a", "id-1"), row("a", "id-2")],
            {"a": {"rpm": 100, "tpm": 9000, "turns": 100}}, apply=True,
            deployments={"id-2": {"rpm": 50, "tpm": 4000, "turns": 80}},
        )
        written = {item["id"]: item["fields"] for item in report["written"]}
        # id-2 has its own reading, so it is not given the group share.
        self.assertEqual(written["id-2"], {"rpm": 50, "tpm": 4000})
        self.assertEqual(written["id-1"], {"rpm": 50, "tpm": 4500})

    def test_an_applied_run_writes_every_unknown_deployment_of_a_single_group(self):
        client = self.Client()
        report = limits.apply_limits(
            client, [row("a", "id-1")],
            {"a": {"rpm": 5, "tpm": 500, "turns": 100}}, apply=True,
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
