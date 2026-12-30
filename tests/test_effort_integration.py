"""Repo-owned request-local native integration contract."""
import unittest

from auto_router_pool.effort_integration import dispatch_params
from auto_router_pool.effort_consumer import EffortConsumer, UnsupportedEffort


class DispatchTest(unittest.TestCase):
    def consumer(self):
        return EffortConsumer(
            {"SIMPLE": {"a": [("low", 0.5), ("high", 0.5)]}},
            {"a": {"low", "high"}},
        )

    def consumer_high_only_mixture(self):
        # Mixture carries only a certified rung, while the supported set is
        # wider: only the caller's own override can violate the hard floor.
        return EffortConsumer(
            {"SIMPLE": {"a": [("high", 1.0)]}},
            {"a": {"low", "high"}},
        )

    def test_override_below_hard_floor_is_rejected(self):
        with self.assertRaises(UnsupportedEffort):
            dispatch_params(self.consumer_high_only_mixture(), "SIMPLE", "a",
                            {"reasoning_effort": "low"},
                            override=True, hard_allowed={"high"})

    def test_override_valid_even_when_another_mixture_rung_fails(self):
        # Graphify: a caller requesting an allowed effort must not be rejected
        # because an *unused* rung in the tier's mixture is outside
        # hard_allowed. The override dispatches only the caller's effort.
        with_hard_low_mixture = EffortConsumer(
            {"SIMPLE": {"a": [("low", 0.5), ("high", 0.5)]}},
            {"a": {"low", "high"}},
        )
        result = dispatch_params(
            with_hard_low_mixture, "SIMPLE", "a",
            {"reasoning_effort": "high"},
            override=True, hard_allowed={"high"},
        )
        self.assertEqual(result["reasoning_effort"], "high")

    def test_none_effort_falls_back_to_mixture(self):
        # Graphify: reasoning_effort=None is treated as absent, not as an
        # explicit override, so the certified mixture is used instead.
        result = dispatch_params(
            self.consumer(), "SIMPLE", "a",
            {"reasoning_effort": None},
            override=False, hard_allowed={"low", "high"},
        )
        self.assertIn(result["reasoning_effort"], {"low", "high"})

    def test_valid_override_without_published_mixture_dispatches(self):
        # Graphify: the override never dispatches the mixture, so a
        # tier/model with no published mixture must not reject an effort
        # that is supported and inside the hard-floor proof.
        empty = EffortConsumer({}, {"a": {"low", "high"}})
        result = dispatch_params(empty, "SIMPLE", "a",
                                 {"reasoning_effort": "high"},
                                 override=True, hard_allowed={"high"})
        self.assertEqual(result["reasoning_effort"], "high")

    def test_invalid_override_without_published_mixture_is_rejected(self):
        empty = EffortConsumer({}, {"a": {"low", "high"}})
        with self.assertRaises(UnsupportedEffort):
            dispatch_params(empty, "SIMPLE", "a",
                            {"reasoning_effort": "low"},
                            override=True, hard_allowed={"high"})

    def test_missing_mixture_fails_closed(self):
        empty = EffortConsumer({}, {"a": {"low", "high"}})
        with self.assertRaises(UnsupportedEffort):
            dispatch_params(empty, "SIMPLE", "a", {}, hard_allowed={"low"})

    def test_lost_positive_rung_fails_closed(self):
        c = self.consumer()
        c.supported["a"] = {"low"}
        with self.assertRaises(UnsupportedEffort):
            dispatch_params(c, "SIMPLE", "a", {}, hard_allowed={"low", "high"})


if __name__ == "__main__":
    unittest.main()
