import unittest

from auto_router_pool import assign, optimize


def goal(**overrides):
    base = dict(
        names=["a"], in_usd=[1.0], out_usd=[1.0], intel=[50.0],
        success=[1.0], tpm=[0.0], rpm=[0.0],
        in_tokens=[0.0], out_tokens=[0.0],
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

    def test_the_largest_measured_input_breaks_a_capacity_tie(self):
        # Same price, score, reliability and rate: the endpoint proved it can
        # take the longer prompt, so it wins.
        chosen = optimize.choose_model(goal(
            names=["short", "long"],
            in_usd=[1.0, 1.0], out_usd=[1.0, 1.0],
            intel=[57.0, 57.0], success=[0.99, 0.99],
            tpm=[5000.0, 5000.0], rpm=[50.0, 50.0],
            in_tokens=[9000.0, 240000.0], out_tokens=[4000.0, 4000.0],
        ))
        self.assertEqual(chosen, "long")

    def test_the_largest_measured_output_breaks_an_input_tie(self):
        chosen = optimize.choose_model(goal(
            names=["terse", "full"],
            in_usd=[1.0, 1.0], out_usd=[1.0, 1.0],
            intel=[57.0, 57.0], success=[0.99, 0.99],
            tpm=[5000.0, 5000.0], rpm=[50.0, 50.0],
            in_tokens=[240000.0, 240000.0], out_tokens=[2000.0, 64000.0],
        ))
        self.assertEqual(chosen, "full")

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


class PoolTest(unittest.TestCase):
    """The whole pool, priced by total spend instead of one role at a time."""

    def test_the_cheap_model_goes_to_the_role_that_serves_more_calls(self):
        # Both roles would take the cheap model on their own; distinctness means
        # one of them cannot. Total spend is minimised by giving the cheap model
        # to the busy role, which the per-role cheapest-first order cannot see.
        shared = dict(
            names=["cheap", "dear"],
            in_usd=[1.0, 5.0], out_usd=[2.0, 9.0],
            intel=[56.0, 58.0], success=[1.0, 1.0],
        )
        picked = optimize.choose_pool(
            {"primary": goal(**shared), "runner_up": goal(**shared)},
            {"primary": 10.0, "runner_up": 1000.0},
        )
        self.assertEqual(picked, {"primary": "dear", "runner_up": "cheap"})

    def test_total_spend_cannot_buy_below_a_role_floor(self):
        picked = optimize.choose_pool({
            "primary": goal(
                names=["cheap", "dear"], in_usd=[1.0, 9.0], out_usd=[1.0, 9.0],
                intel=[40.0, 60.0], success=[1.0, 1.0], floor_intel=57.0,
            ),
        })
        self.assertEqual(picked, {"primary": "dear"})

    def test_one_model_cannot_hold_two_roles(self):
        single = goal(
            names=["only", "other"], in_usd=[1.0, 1.0], out_usd=[1.0, 1.0],
            intel=[58.0, 58.0], success=[1.0, 1.0],
        )
        picked = optimize.choose_pool({"primary": single, "runner_up": single})
        self.assertEqual(sorted(picked.values()), ["only", "other"])

    def test_a_tied_pool_is_broken_on_the_candidate_order(self):
        same = goal(
            names=["first", "second"], in_usd=[1.0, 1.0], out_usd=[1.0, 1.0],
            intel=[58.0, 58.0], success=[1.0, 1.0],
        )
        self.assertEqual(
            optimize.choose_pool({"primary": same}), {"primary": "first"}
        )

    def test_the_exploration_slot_takes_an_unmeasured_candidate(self):
        # The measured model is cheaper and better scored, so it would win every
        # stage; the reserve constraint is what sends the runner-up to the model
        # nobody has measured yet, and the next run has evidence because of it.
        measured = goal(
            names=["proven", "unproven"],
            in_usd=[1.0, 4.0], out_usd=[1.0, 4.0],
            intel=[58.0, 58.0], success=[1.0, 1.0],
        )
        picked = optimize.choose_pool(
            {"premium": measured, "runner_up": measured},
            reserve=("runner_up", {"unproven"}),
        )
        self.assertEqual(picked, {"premium": "proven", "runner_up": "unproven"})

    def test_an_empty_reserve_changes_nothing(self):
        same = goal(
            names=["a", "b"], in_usd=[1.0, 1.0], out_usd=[1.0, 1.0],
            intel=[58.0, 58.0], success=[1.0, 1.0],
        )
        self.assertEqual(
            optimize.choose_pool({"runner_up": same}, reserve=("runner_up", set())),
            optimize.choose_pool({"runner_up": same}),
        )

    def test_an_empty_pool_returns_nothing(self):
        self.assertIsNone(optimize.choose_pool({}))


class SplitCostTest(unittest.TestCase):
    def test_input_output_and_reasoning_are_priced_separately(self):
        rung = {"in": 1.0, "out": 40.0, "effort": "max", "index": 50.0}
        input_usd, output_usd, reason_usd = assign.split_cost(rung, "code")
        self.assertGreater(input_usd, 0)
        self.assertGreater(output_usd, 0)
        # ``max`` emits four times the completion of ``medium``, so three
        # quarters of the completion bill is thinking, on its own line.
        self.assertAlmostEqual(reason_usd / output_usd, 3.0, places=6)

    def test_a_medium_rung_has_no_reasoning_line(self):
        rung = {"in": 1.0, "out": 40.0, "effort": "medium", "index": 50.0}
        _, output_usd, reason_usd = assign.split_cost(rung, "code")
        self.assertEqual(reason_usd, 0.0)
        self.assertGreater(output_usd, 0)


if __name__ == "__main__":
    unittest.main()
