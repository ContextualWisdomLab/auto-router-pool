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

    def test_a_name_without_router_config_is_not_a_router(self):
        row = {"model_name": "auto", "litellm_params": {},
               "model_info": {"id": "router-id"}}
        self.assertEqual(limits.unknown([row]), {"auto": [row]})

    def test_a_malformed_parameter_field_is_read_without_raising(self):
        # A truthy non-dict litellm_params has no router configuration; only
        # the name can still identify a router.
        plain = {"model_name": "m", "litellm_params": "openai/m"}
        label = {"model_name": "auto", "litellm_params": ["auto_router/x"]}
        self.assertFalse(limits.is_router(plain))
        self.assertTrue(limits.is_router(label))
        self.assertFalse(limits.is_router("auto"))


class ApplyTest(unittest.TestCase):
    class Client:
        def __init__(self):
            self.patches = []

        def patch(self, path, body):
            self.patches.append((path, body))
            return {"ok": True}

    def test_only_structural_routers_skip_stated_limit_raises(self):
        configured = row("custom", "config-id", rpm=2)
        configured["litellm_params"] = {"complexity_router_config": {"tiers": {}}}
        routed = row("other", "route-id", rpm=2)
        routed["litellm_params"] = {"model": "auto_router/other"}
        leaf = row("auto", "leaf-id", rpm=2)
        leaf["litellm_params"] = {"model": "openai/leaf"}
        client = self.Client()
        limits.apply_limits(
            client, [configured, routed, leaf],
            {name: {"rpm": 30, "turns": 100} for name in ("custom", "other", "auto")},
            apply=True, measured_wins=True,
        )
        self.assertEqual([path for path, _ in client.patches], ["/model/leaf-id/update"])

    def test_a_preview_writes_nothing(self):
        client = self.Client()
        report = limits.apply_limits(
            client, [row("a", "id-1", rpm=2, tpm=100)],
            {"a": {"rpm": 5, "tpm": 500, "turns": 100}}, apply=False,
            measured_wins=True,
        )
        self.assertEqual(client.patches, [])
        self.assertEqual(
            report["would_write"][0]["deployments"][0]["fields"],
            {"rpm": 5, "tpm": 500},
        )

    def test_uncapped_deployments_are_never_given_measured_ceilings(self):
        # Observed demand is a lower bound; writing it onto an uncapped field
        # turns quiet-hour traffic into a hard LiteLLM ratchet ceiling.
        client = self.Client()
        report = limits.apply_limits(
            client, [row("a", "id-1")],
            {"a": {"rpm": 19, "tpm": 644605, "turns": 100}}, apply=True,
            measured_wins=True,
        )
        self.assertEqual(client.patches, [])
        self.assertEqual(report["would_write"], [])
        self.assertEqual(report["written"], [])

    def test_a_stated_ceiling_is_never_lowered_and_unstated_sibling_stays_uncapped(self):
        client = self.Client()
        report = limits.apply_limits(
            client, [row("a", "id-1", tpm=1000)],
            {"a": {"rpm": 5, "tpm": 400, "turns": 100}}, apply=True,
            measured_wins=True,
        )
        self.assertEqual(client.patches, [])
        self.assertEqual(report["would_write"], [])

    def test_a_measured_rate_above_the_stated_one_raises_only_the_stated_field(self):
        # Served traffic is proof the stated allowance is stale, so tpm rises
        # from 10 to 500 while the uncapped rpm field stays unset.
        client = self.Client()
        report = limits.apply_limits(
            client, [row("a", "id-1", tpm=10)],
            {"a": {"rpm": 5, "tpm": 500, "turns": 100}}, apply=True,
            measured_wins=True,
        )
        self.assertEqual(client.patches[0][1]["model_info"],
                         {"id": "id-1", "tpm": 500})
        self.assertEqual(report["would_write"][0]["deployments"][0]["previous"],
                         {"tpm": 10})

    def test_stated_ceiling_is_not_overwritten_when_measured_wins_is_false(self):
        client = self.Client()
        report = limits.apply_limits(
            client, [row("a", "id-1", tpm=10)],
            {"a": {"rpm": 5, "tpm": 500, "turns": 100}}, apply=True,
            measured_wins=False,
        )
        self.assertEqual(client.patches, [])
        self.assertEqual(report["would_write"], [])

    def test_uncounted_sample_is_not_proven_or_written(self):
        client = self.Client()
        rows = [row('a', 'id-1', rpm=1, tpm=5)]
        fact = {'rpm': 10, 'tpm': 1200}
        self.assertFalse(limits.capacity_measured(fact))
        figure = limits.usable_capacity(rows, ['a'], measured={'a': fact})
        self.assertEqual((figure['rpm'], figure['tpm']), (1, 5))
        report = limits.apply_limits(client, rows, {'a': fact}, measured_wins=True)
        self.assertEqual(report['would_write'], [])
        self.assertEqual(client.patches, [])

    def test_capacity_sample_gate_covers_bounds_and_invalid_counts(self):
        threshold = limits.MIN_TURNS
        for count, admitted in (
            (None, False), (False, False), (float('nan'), False),
            (float('inf'), False), (threshold - 1, False),
            (threshold, True), (threshold + 1, True),
        ):
            with self.subTest(count=count):
                fact = {'rpm': 10, 'turns': count}
                self.assertEqual(limits.capacity_measured(fact), admitted)
                report = limits.apply_limits(
                    self.Client(), [row('a', 'id-1', rpm=1)], {'a': fact},
                    measured_wins=True,
                )
                self.assertEqual(bool(report['would_write']), admitted)
                figure = limits.usable_capacity(
                    [row('a', 'id-1', rpm=1)], ['a'], measured={'a': fact},
                )
                self.assertEqual(figure['rpm'], 10 if admitted else 1)

    def test_a_thin_sample_is_not_written(self):
        # Three turns say the endpoint was called, not how fast it can go.
        client = self.Client()
        report = limits.apply_limits(
            client, [row("a", "id-1", rpm=1, tpm=5)],
            {"a": {"rpm": 10, "tpm": 1200, "turns": 3}}, apply=True,
            measured_wins=True,
        )
        self.assertEqual(client.patches, [])
        self.assertEqual(report["would_write"], [])

    def test_a_multi_deployment_group_total_does_not_raise_unmeasured_stated_ceilings(self):
        # A group total across multiple deployments does not prove which member
        # served the traffic, so stated ceilings stay untouched without own readings.
        client = self.Client()
        report = limits.apply_limits(
            client,
            [row("a", "id-1", rpm=1, tpm=10), row("a", "id-2", rpm=10, tpm=1000)],
            {"a": {"rpm": 100, "tpm": 9000, "turns": 100}}, apply=True,
            measured_wins=True,
        )
        self.assertEqual(client.patches, [])
        self.assertEqual(report["would_write"], [])
        self.assertEqual(report["written"], [])

    def test_a_partly_rated_group_does_not_cap_its_uncapped_member(self):
        client = self.Client()
        report = limits.apply_limits(
            client, [row("a", "id-1", rpm=1, tpm=10), row("a", "id-2")],
            {"a": {"rpm": 100, "tpm": 9000, "turns": 100}}, apply=True,
            deployments={"id-1": {"rpm": 50, "tpm": 4500, "turns": 80}},
            measured_wins=True,
        )
        written = {item["id"]: item["fields"] for item in report["written"]}
        self.assertEqual(written, {"id-1": {"rpm": 50, "tpm": 4500}})
        self.assertEqual(report["would_write"][0]["deployments"][0]["basis"],
                         "measured")

    def test_traffic_concentrated_on_one_deployment_does_not_patch_sibling(self):
        # All 100 RPM hit id-2; id-1 has no per-deployment measurement and must
        # not have its stated ceiling raised from the group total.
        client = self.Client()
        report = limits.apply_limits(
            client,
            [row("a", "id-1", rpm=1, tpm=10), row("a", "id-2", rpm=10, tpm=1000)],
            {"a": {"rpm": 100, "tpm": 9000, "turns": 100}}, apply=True,
            deployments={"id-2": {"rpm": 100, "tpm": 9000, "turns": 100}},
            measured_wins=True,
        )
        written = {item["id"]: item["fields"] for item in report["written"]}
        self.assertEqual(written, {"id-2": {"rpm": 100, "tpm": 9000}})
        self.assertEqual(len(client.patches), 1)
        self.assertEqual(client.patches[0][0], "/model/id-2/update")

    def test_a_group_without_measurement_is_not_written(self):
        client = self.Client()
        report = limits.apply_limits(
            client, [row("a", "id-1", rpm=10, tpm=1000)], {}, apply=True,
            measured_wins=True,
        )
        self.assertEqual(client.patches, [])
        self.assertEqual(report["would_write"], [])


if __name__ == "__main__":
    unittest.main()
