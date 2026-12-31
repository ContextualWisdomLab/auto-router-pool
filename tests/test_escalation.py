"""Failure-driven escalation: classification, runtime ladder, solve inputs."""
from __future__ import annotations

import tempfile
import unittest

from auto_router_pool import escalation as esc
from auto_router_pool import apply, tiers


class ClassifyFailureTest(unittest.TestCase):
    def test_precedence(self):
        # An observed quality miss outranks a bare status code.
        self.assertEqual(
            esc.classify_failure(200, quality_miss=True), esc.FailureType.QUALITY_MISS
        )
        self.assertEqual(
            esc.classify_failure(200, empty=True), esc.FailureType.EMPTY_RESPONSE
        )
        self.assertEqual(
            esc.classify_failure(None, timed_out=True), esc.FailureType.TIMEOUT
        )

    def test_status_codes(self):
        self.assertEqual(esc.classify_failure(429), esc.FailureType.HTTP_429)
        self.assertEqual(esc.classify_failure(502), esc.FailureType.HTTP_5XX)
        self.assertEqual(esc.classify_failure(400), esc.FailureType.HTTP_4XX)
        self.assertEqual(esc.classify_failure(200), "")
        self.assertEqual(esc.classify_failure(None), "")

    def test_escalating_split(self):
        for kind in (esc.FailureType.HTTP_5XX, esc.FailureType.TIMEOUT,
                     esc.FailureType.EMPTY_RESPONSE, esc.FailureType.QUALITY_MISS):
            self.assertTrue(esc.escalates(kind))
        for kind in (esc.FailureType.HTTP_4XX, esc.FailureType.HTTP_429):
            self.assertFalse(esc.escalates(kind))


class RuntimeLadderTest(unittest.TestCase):
    def test_chain_preserves_published_order(self):
        entries = [("cheap", "high"), ("costly", "low")]
        tier_map = {tiers.T_SIMPLE: entries, tiers.T_CHAT: [("c", "medium")]}
        ladder = esc.runtime_escalation_ladder(tier_map)
        published, _ = tiers.build(tier_map)
        self.assertEqual(ladder[tiers.T_SIMPLE]["chain"], entries)
        self.assertEqual([name for name, _ in ladder[tiers.T_SIMPLE]["chain"]],
                         published[tiers.T_SIMPLE])
        # Reordering the report must not lower the rung used for comparison.
        self.assertEqual(ladder[tiers.T_SIMPLE]["blocked"], "no_higher_rung")

    def test_taxonomy_proposal_does_not_claim_a_cross_tier_handoff(self):
        tier_map = {
            tiers.T_SIMPLE: [("a", "low")],
            tiers.T_CHAT: [("b", "medium")],
        }
        self.assertEqual(apply.tier_fallback_targets(
            [], tiers_override={"auto": tier_map}), [])
        ladder = esc.runtime_escalation_ladder(tier_map)
        self.assertNotIn("next_tier", ladder[tiers.T_SIMPLE])
        self.assertEqual(ladder[tiers.T_SIMPLE]["proposed_next_tier"],
                         tiers.T_CHAT)
        self.assertEqual(ladder[tiers.T_CHAT]["blocked"], "terminal")
        self.assertIsNone(ladder[tiers.T_CHAT]["proposed_next_tier"])

    def test_media_tiers_never_appear(self):
        tier_map = {tiers.T_IMAGE: [("gen", None)], tiers.T_VIDEO: [("gen", None)]}
        ladder = esc.runtime_escalation_ladder(tier_map)
        self.assertEqual(ladder, {})

    def test_no_higher_rung_when_next_tier_is_weaker(self):
        # The next published tier's best rung is no stronger than this tier's
        # strongest one: the climb cannot express a real upgrade.
        tier_map = {
            tiers.T_SIMPLE: [("weak", "xhigh")],
            tiers.T_CHAT: [("stronger_model", "minimal")],
        }
        ladder = esc.runtime_escalation_ladder(tier_map)
        self.assertEqual(ladder[tiers.T_SIMPLE]["blocked"], "no_higher_rung")
        # A next tier that does climb keeps the normal handoff.
        self.assertEqual(ladder[tiers.T_CHAT]["blocked"], "terminal")


class ShouldEscalateTest(unittest.TestCase):
    def test_requires_escalation_worthy_failure(self):
        self.assertFalse(esc.should_escalate(
            esc.FailureType.HTTP_4XX, retry_count=9))
        self.assertFalse(esc.should_escalate(
            esc.FailureType.HTTP_429, retry_count=9))

    def test_requires_exhausted_retries(self):
        self.assertFalse(esc.should_escalate(
            esc.FailureType.HTTP_5XX, retry_count=1))
        self.assertTrue(esc.should_escalate(
            esc.FailureType.HTTP_5XX, retry_count=2))

    def test_requires_upper_tier(self):
        self.assertFalse(esc.should_escalate(
            esc.FailureType.TIMEOUT, retry_count=5, upper_tier_available=False))
        self.assertTrue(esc.should_escalate(
            esc.FailureType.TIMEOUT, retry_count=5, upper_tier_available=True))
        # Cooldown with an available upper tier still escalates: the cooldown
        # is deployment state, not a quality verdict.
        self.assertTrue(esc.should_escalate(
            esc.FailureType.HTTP_5XX, retry_count=3, cooldown_active=True))


class HistoryTest(unittest.TestCase):
    def test_record_and_roundtrip(self):
        history = {}
        esc.record(history, esc.Failure("m1", "high", esc.FailureType.HTTP_5XX,
                                        tier=tiers.T_CHAT))
        esc.record(history, esc.Failure("m1", "high", esc.FailureType.QUALITY_MISS,
                                        tier=tiers.T_CHAT))
        with tempfile.TemporaryDirectory() as home:
            self.assertTrue(esc.save_history(home, history))
            loaded = esc.load_history(home)
        self.assertEqual(loaded["m1@high"]["failures"], 2)
        self.assertEqual(loaded["m1@high"]["types"][esc.FailureType.QUALITY_MISS], 1)

    def test_missing_history_is_empty(self):
        with tempfile.TemporaryDirectory() as home:
            self.assertEqual(esc.load_history(home), {})

    def test_solve_inputs_raise_floors_by_measured_step(self):
        history = {
            "m1@high": {
                "failures": 3,
                "types": {esc.FailureType.QUALITY_MISS: 2,
                          esc.FailureType.HTTP_429: 1},
                "tier": tiers.T_CHAT,
                "successes": 0,
            },
        }
        inputs = esc.solve_inputs(history, resolution_step=1.5)
        # Two quality misses raise the tier's floor by two measured steps.
        self.assertEqual(inputs["floor_bumps"][tiers.T_CHAT], 2)
        # Cost multiplier is applied only when there is success evidence.
        self.assertIn("m1@high", inputs["cost_multipliers"])
        # A 429-only history is never excluded and never reported unmeasured.
        only_429 = esc.solve_inputs({
            "m2@low": {"failures": 4, "types": {esc.FailureType.HTTP_429: 4}},
        })
        self.assertNotIn("m2@low", only_429["excluded"])
        self.assertNotIn("m2@low", only_429["unmeasured"])

    def test_no_resolution_step_no_floor(self):
        # Without a measured resolution step a miss never invents a band.
        inputs = esc.solve_inputs({
            "m1@high": {"failures": 2,
                        "types": {esc.FailureType.QUALITY_MISS: 2},
                        "tier": tiers.T_CHAT},
        })
        self.assertEqual(inputs["floor_bumps"], {})

    def test_solve_inputs_are_per_combination_and_order_free(self):
        # ADR 0039 excludes the (group, effort) combination that recorded the
        # failures: one effort's evidence never bars or prices a sibling
        # effort, whichever order the JSON lists the entries in.
        history = {
            "m1@low": {"failures": 1, "types": {esc.FailureType.TIMEOUT: 1},
                       "successes": 1},
            "m1@high": {"failures": 2, "types": {esc.FailureType.HTTP_5XX: 2},
                        "successes": 3},
        }
        inputs = esc.solve_inputs(history)
        self.assertEqual(inputs["excluded"], ["m1@high"])
        # Failure share, not raw count: 1/(1+1) and 2/(2+3).
        self.assertEqual(inputs["cost_multipliers"],
                         {"m1@low": 1.5, "m1@high": 1.4})
        capped = esc.solve_inputs(history, cost_multiplier_cap=1.2)
        self.assertEqual(capped["cost_multipliers"],
                         {"m1@low": 1.2, "m1@high": 1.2})
        self.assertEqual(inputs["unmeasured"], [])

    def test_unmeasured_is_reported_not_excluded(self):
        # A combination with no success evidence stays the caller's
        # measured-rate decision: unmeasured only, never excluded.
        inputs = esc.solve_inputs({
            "m2@mid": {"failures": 3, "types": {esc.FailureType.HTTP_5XX: 3}},
        })
        self.assertEqual(inputs["excluded"], [])
        self.assertIn("m2@mid", inputs["unmeasured"])

    def test_floor_bumps_stay_per_tier(self):
        # The same combination missing quality on two tiers raises each
        # tier's own floor by its own misses.
        history = {}
        esc.record(history, esc.Failure("m1", "high",
                                        esc.FailureType.QUALITY_MISS,
                                        tier=tiers.T_CHAT))
        esc.record(history, esc.Failure("m1", "high",
                                        esc.FailureType.QUALITY_MISS,
                                        tier=tiers.T_CODE))
        inputs = esc.solve_inputs(history, resolution_step=1.0)
        self.assertEqual(inputs["floor_bumps"],
                         {tiers.T_CHAT: 1, tiers.T_CODE: 1})

    def test_negative_counts_are_dropped(self):
        # A negative quality-miss count must never lower a tier floor.
        inputs = esc.solve_inputs({
            "m1@high": {"failures": 1,
                        "types": {esc.FailureType.QUALITY_MISS: -2},
                        "tier": tiers.T_CHAT},
            "m2@low": {"failures": -1, "types": {}},
        }, resolution_step=1.0)
        self.assertEqual(inputs["floor_bumps"], {})
        self.assertEqual(inputs["cost_multipliers"], {})

    def test_mixed_failure_types_are_not_unmeasured(self):
        # Unmeasured requires every recorded failure to be escalation-worthy.
        inputs = esc.solve_inputs({
            "m1@high": {"failures": 3,
                        "types": {esc.FailureType.HTTP_5XX: 2,
                                  esc.FailureType.HTTP_429: 1}},
        })
        self.assertNotIn("m1@high", inputs["unmeasured"])

    def test_damaged_history_entries_are_dropped(self):
        # A malformed entry proves nothing; its valid sibling survives.
        with tempfile.TemporaryDirectory() as home:
            (esc.history_path(home)).write_text(
                '{"m1@high": {"failures": "bad", "types": {}},'
                ' "m2@low": {"failures": 1, "types": ["http_5xx"]},'
                ' "bad@low": {"failures": 1, "types": {"http_5xx": "bad"}},'
                ' "tier@low": {"failures": 1, "types": {"quality_miss": 1}, "tier": []},'
                ' "m3@mid": {"failures": 2, "types": {"http_5xx": 2}}}',
                encoding="utf-8")
            loaded = esc.load_history(home)
        self.assertEqual(list(loaded), ["m3@mid"])

    def test_record_replaces_corrupt_entry_and_counts_new_miss(self):
        for entry in (
            {"failures": 2, "types": ["http_5xx"]},
            {"failures": 2, "types": {"quality_miss": "bad"}},
            {"failures": 2, "types": {"quality_miss": 2}, "misses_by_tier": []},
        ):
            with self.subTest(entry=entry):
                history = {"m@high": entry}
                esc.record(history, esc.Failure("m", "high",
                                                esc.FailureType.QUALITY_MISS,
                                                tier=tiers.T_CHAT))
                self.assertEqual(history["m@high"]["failures"], 1)
                inputs = esc.solve_inputs(history, resolution_step=1.0)
                self.assertEqual(inputs["floor_bumps"], {tiers.T_CHAT: 1})

    def test_record_keeps_valid_counts_with_null_tier_breakdown(self):
        history = {"m@high": {"failures": 2, "types": {"http_5xx": 2},
                              "misses_by_tier": None}}
        esc.record(history, esc.Failure("m", "high", esc.FailureType.QUALITY_MISS,
                                        tier=tiers.T_CHAT))
        self.assertEqual(history["m@high"]["failures"], 3)
        self.assertEqual(history["m@high"]["misses_by_tier"], {tiers.T_CHAT: 1})


if __name__ == "__main__":
    unittest.main()
