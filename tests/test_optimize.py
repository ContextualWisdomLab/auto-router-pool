import unittest

from auto_router_pool import assign, optimize


def goal(**overrides):
    base = dict(
        names=["a"], in_usd=[1.0], out_usd=[1.0], intel=[50.0],
        success=[1.0], tpm=[0.0], rpm=[0.0],
    )
    base.update(overrides)
    return optimize.Goal(**base)


class ChooseTest(unittest.TestCase):
    def test_input_price_is_the_first_goal(self):
        chosen = optimize.choose_model(goal(
            names=["dear", "cheap"],
            in_usd=[2.0, 1.0], out_usd=[1.0, 9.0],
            intel=[57.0, 57.0], success=[1.0, 1.0],
        ))
        self.assertEqual(chosen, "cheap")

    def test_output_price_breaks_an_input_tie(self):
        chosen = optimize.choose_model(goal(
            names=["dear", "cheap"],
            in_usd=[1.0, 1.0], out_usd=[9.0, 1.0],
            intel=[57.0, 57.0], success=[1.0, 1.0],
        ))
        self.assertEqual(chosen, "cheap")

    def test_intelligence_breaks_a_cost_tie(self):
        chosen = optimize.choose_model(goal(
            names=["weak", "strong"],
            in_usd=[1.0, 1.0], out_usd=[1.0, 1.0],
            intel=[57.0, 60.0], success=[1.0, 1.0],
        ))
        self.assertEqual(chosen, "strong")

    def test_success_rate_breaks_an_intelligence_tie(self):
        chosen = optimize.choose_model(goal(
            names=["flaky", "solid"],
            in_usd=[1.0, 1.0], out_usd=[1.0, 1.0],
            intel=[57.0, 57.0], success=[0.92, 0.99],
        ))
        self.assertEqual(chosen, "solid")

    def test_capacity_breaks_a_reliability_tie_tpm_first(self):
        chosen = optimize.choose_model(goal(
            names=["narrow", "wide"],
            in_usd=[1.0, 1.0], out_usd=[1.0, 1.0],
            intel=[57.0, 57.0], success=[0.99, 0.99],
            tpm=[1000.0, 5000.0], rpm=[99.0, 1.0],
        ))
        self.assertEqual(chosen, "wide")

    def test_rpm_breaks_a_tpm_tie(self):
        chosen = optimize.choose_model(goal(
            names=["slow", "fast"],
            in_usd=[1.0, 1.0], out_usd=[1.0, 1.0],
            intel=[57.0, 57.0], success=[0.99, 0.99],
            tpm=[5000.0, 5000.0], rpm=[1.0, 90.0],
        ))
        self.assertEqual(chosen, "fast")

    def test_the_quality_floor_is_a_constraint_not_a_goal(self):
        # The cheap model is below the floor, so no price buys it the role.
        chosen = optimize.choose_model(goal(
            names=["cheap-weak", "dear-strong"],
            in_usd=[0.1, 9.0], out_usd=[0.1, 9.0],
            intel=[40.0, 60.0], success=[1.0, 1.0], floor_intel=57.0,
        ))
        self.assertEqual(chosen, "dear-strong")

    def test_an_infeasible_floor_returns_nothing(self):
        self.assertIsNone(optimize.choose_model(goal(
            names=["only"], in_usd=[1.0], out_usd=[1.0], intel=[40.0],
            success=[1.0], floor_intel=57.0,
        )))

    def test_an_empty_goal_returns_nothing(self):
        self.assertIsNone(optimize.choose_model(goal(names=[], in_usd=[], out_usd=[],
                                                     intel=[], success=[])))


class SplitCostTest(unittest.TestCase):
    def test_input_and_output_are_priced_separately(self):
        rung = {"in": 1.0, "out": 40.0, "effort": "medium", "index": 50.0}
        input_usd, output_usd = assign.split_cost(rung, "code")
        self.assertGreater(input_usd, 0)
        self.assertGreater(output_usd, input_usd)


if __name__ == "__main__":
    unittest.main()
