"""Failure-driven escalation: classification, runtime ladder, solve inputs."""
from __future__ import annotations

import tempfile
import unittest

from auto_router_pool import escalation as esc
from auto_router_pool import tiers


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
    def test_chain_follows_the_taxonomy(self):
        tier_map = {
            tiers.T_SIMPLE: [("a", "low"), ("b", "medium")],
            tiers.T_CHAT: [("c", "medium")],
            tiers.FRONTIER: [("d", "xhigh")],
        }
        ladder = esc.runtime_escalation_ladder(tier_map)
        self.assertEqual(ladder[tiers.T_SIMPLE]["next_tier"], tiers.T_CHAT)
        self.assertEqual(
            ladder[tiers.T_SIMPLE]["chain"],
            [("a", "low"), ("b", "medium")],
        )
        # The hardest tier is terminal: there is no stronger published tier.
        self.assertEqual(ladder[tiers.FRONTIER]["blocked"], "terminal")
        self.assertIsNone(ladder[tiers.FRONTIER]["next_tier"])

    def test_media_tiers_never_appear(self):
        tier_map = {tiers.T_IMAGE: [("gen", None)], tiers.T_VIDEO: [("gen", None)]}
        ladder = esc.runtime_escalation_ladder(tier_map)
        self.assertEqual(ladder, {})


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
            },
        }
        inputs = esc.solve_inputs(history, resolution_step=1.5)
        # Two quality misses raise the tier's floor by two measured steps.
        self.assertEqual(inputs["floor_bumps"][tiers.T_CHAT], 2)
        self.assertIn("m1", inputs["cost_multipliers"])
        # A 429-only history is never excluded and never reported unmeasured.
        only_429 = esc.solve_inputs({
            "m2@low": {"failures": 4, "types": {esc.FailureType.HTTP_429: 4}},
        })
        self.assertNotIn("m2", only_429["excluded"])
        self.assertNotIn("m2", only_429["unmeasured"])

    def test_no_resolution_step_no_floor(self):
        # Without a measured resolution step a miss never invents a band.
        inputs = esc.solve_inputs({
            "m1@high": {"failures": 2,
                        "types": {esc.FailureType.QUALITY_MISS: 2},
                        "tier": tiers.T_CHAT},
        })
        self.assertEqual(inputs["floor_bumps"], {})


if __name__ == "__main__":
    unittest.main()
