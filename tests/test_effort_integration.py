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

    def test_override_below_hard_floor_is_rejected(self):
        with self.assertRaises(UnsupportedEffort):
            dispatch_params(self.consumer(), "SIMPLE", "a", {"reasoning_effort": "low"},
                            override=True, hard_allowed={"high"})

    def test_lost_positive_rung_fails_closed(self):
        c = self.consumer()
        c.supported["a"] = {"low"}
        with self.assertRaises(UnsupportedEffort):
            dispatch_params(c, "SIMPLE", "a", {}, hard_allowed={"low", "high"})


if __name__ == "__main__":
    unittest.main()
