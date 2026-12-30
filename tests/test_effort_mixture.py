"""Unit tests for effort mixture consumer, boundaries, and publication recording."""

import random
import unittest

from auto_router_pool import assign
from auto_router_pool.effort_consumer import (
    EffortConsumer,
    supported_efforts,
)


class EffortMixtureConsumerTest(unittest.TestCase):
    def test_consumer_samples_proportions_correctly(self):
        mixtures = {
            "COMPLEX": {
                "claude-opus-5": [("low", 0.2), ("high", 0.8)],
            }
        }
        # Seeded random generator for reproducible proportions
        rng = random.Random(42)
        consumer = EffortConsumer(
            mixtures=mixtures,
            supported={"claude-opus-5": {"low", "high"}},
            rng=rng,
        )

        samples = [consumer.select_effort("COMPLEX", "claude-opus-5") for _ in range(1000)]
        low_count = samples.count("low")
        high_count = samples.count("high")
        # Expect ~200 low and ~800 high (within 5% tolerance)
        self.assertAlmostEqual(low_count / 1000, 0.2, delta=0.05)
        self.assertAlmostEqual(high_count / 1000, 0.8, delta=0.05)

    def test_consumer_respects_deployment_support(self):
        mixtures = {
            "COMPLEX": {
                "model-a": [("low", 0.5), ("high", 0.5)],
            }
        }
        # Losing a positive-weight rung invalidates the entire certificate.
        supported = {"model-a": {"low"}}
        consumer = EffortConsumer(mixtures=mixtures, supported=supported)

        for _ in range(50):
            self.assertIsNone(consumer.select_effort("COMPLEX", "model-a"))

    def test_consumer_uses_measured_mixture_efforts_only(self):
        mixtures = {
            "COMPLEX": {
                "model-a": [("low", 0.5), ("high", 0.5)],
                "model-missing": [("low", 0.5), ("high", 0.5)],
            }
        }
        consumer = EffortConsumer(
            mixtures=mixtures,
            supported={"model-a": {"low", "high"}},
        )
        self.assertIn(consumer.select_effort("COMPLEX", "model-a"), {"low", "high"})
        self.assertIsNone(consumer.select_effort("COMPLEX", "model-missing"))

    def test_consumer_preserves_supported_caller_override(self):
        consumer = EffortConsumer(
            mixtures={"COMPLEX": {"model-a": [("low", 1.0)]}},
            supported={"model-a": {"low", "high"}},
        )
        params, effort = consumer.apply_effort(
            {"reasoning_effort": "high"}, "COMPLEX", "model-a"
        )
        self.assertEqual(effort, "high")
        self.assertEqual(params["reasoning_effort"], "high")

    def test_consumer_no_mixture_keeps_existing_provider_params(self):
        consumer = EffortConsumer(mixtures={}, supported={})
        params, effort = consumer.apply_effort(
            {"temperature": 0.2}, "COMPLEX", "model-a"
        )
        self.assertEqual(effort, None)
        self.assertEqual(params, {"temperature": 0.2})

    def test_consumer_falls_back_to_default_when_no_mixture(self):
        consumer = EffortConsumer(
            mixtures={},
            supported={"model-b": {"medium"}},
            default_effort="medium",
        )
        self.assertEqual(consumer.effort_for("MEDIUM", "model-b"), "medium")
        params, applied = consumer.apply_effort({}, "MEDIUM", "model-b")
        self.assertEqual(applied, "medium")
        self.assertEqual(params.get("reasoning_effort"), "medium")

    def test_consumer_unsupported_default_is_omitted(self):
        consumer = EffortConsumer(
            mixtures={},
            supported={"model-c": {"low"}},
            default_effort="high",  # unsupported by model-c
        )
        self.assertIsNone(consumer.effort_for("MEDIUM", "model-c"))
        params, applied = consumer.apply_effort({}, "MEDIUM", "model-c")
        self.assertIsNone(applied)
        self.assertNotIn("reasoning_effort", params)

    def test_unmeasured_or_zero_weight_mixture_returns_none(self):
        mixtures = {
            "COMPLEX": {
                "model-d": [("low", 0.0), ("high", 0.0)],
            }
        }
        consumer = EffortConsumer(mixtures=mixtures)
        self.assertIsNone(consumer.select_effort("COMPLEX", "model-d"))

    def test_supported_efforts_filtering(self):
        stated = ["low", "invalid_rung", "high", "xhigh"]
        allowed = supported_efforts("some-model", stated)
        self.assertEqual(allowed, {"low", "high", "xhigh"})

    def test_members_records_effort_mixture_in_report(self):
        ladders = {
            "model-e": {
                "low": {"index": 30.0, "in": 1.0, "out": 1.0},
                "high": {"index": 70.0, "in": 1.0, "out": 5.0},
            }
        }
        report = []
        mixtures = {}
        # Floor 50 falls between low (30) and high (70)
        assign.members(
            ladders,
            floor=50.0,
            mix={"in": 1.0, "out": 1.0},
            report=report,
            mixtures=mixtures,
        )
        self.assertTrue(any(item["admitted"] for item in report))
        self.assertIn("model-e", mixtures)
        # The below-floor low rung mixes with high: expected index 50 at
        # half weight each, cheaper than high alone.
        self.assertEqual(mixtures["model-e"], [("low", 0.5), ("high", 0.5)])


if __name__ == "__main__":
    unittest.main()
