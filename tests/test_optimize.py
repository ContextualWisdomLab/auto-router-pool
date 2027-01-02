import math
import typing
import unittest
from unittest import mock

try:
    from hypothesis import given, settings, strategies as st
    _HAS_HYPOTHESIS = True
except ImportError:  # pragma: no cover - the property suite is optional
    _HAS_HYPOTHESIS = False

    def _identity_decorator(*args, **kwargs):
        """Inert stand-ins so the class body evaluates; skipUnless skips it."""
        return lambda f: f

    class _NullStrategies:
        """Any ``st.<constructor>(...)`` call answers with a dummy value."""

        def __getattr__(self, name):
            def _any_strategy(*args, **kwargs):
                return None
            return _any_strategy

    settings = _identity_decorator
    given = _identity_decorator
    st = _NullStrategies()

from auto_router_pool import assign, optimize


def setUpModule():
    """Install the measured token mix every price in these tests is weighted by.

    The pool refuses to price a run without a measurement, so the fixture is a
    mix a log would have produced: no module writes a default of its own.
    """
    assign.set_token_mix({"in": 24.0, "out": 6.0})


def goal(**overrides):
    base: dict = dict(
        names=["a"],
        in_usd=[1.0],
        reason_usd=[0.0],
        out_usd=[1.0],
        success=[1.0],
        dims={"intel": [50.0]},
        floors={},
    )
    base.update(overrides)
    return optimize.Goal(**base)


class QualityConflictTest(unittest.TestCase):
    """Explain refused quality intersections without authorizing a relaxed assignment."""

    def test_individually_feasible_dimensions_can_have_an_infeasible_intersection(self):
        target = goal(names=["coder", "reasoner"], in_usd=[1, 2], out_usd=[1, 2],
                      dims={"code": [10, 1], "reasoning": [1, 10], "other": [5, 5]},
                      floors={"code": 9, "reasoning": 9, "other": 4})
        report = optimize.quality_conflict(target)
        self.assertEqual(report["status"], "infeasible")
        self.assertEqual(report["constraints"], ["quality:code", "quality:reasoning"])
        self.assertEqual(target.floors, {"code": 9, "reasoning": 9, "other": 4})

    def test_feasible_quality_is_distinguished_from_fixed_admission_failure(self):
        self.assertEqual(optimize.quality_conflict(goal())["status"], "feasible")
        report = optimize.quality_conflict(goal(banned=[True]))
        self.assertEqual(report["constraints"], ["admission_or_capability"])
        self.assertEqual(report["status"], "infeasible")

    def test_numerical_failure_is_not_labelled_as_a_quality_conflict(self):
        from unittest.mock import Mock, patch
        from scipy.optimize import Bounds, LinearConstraint

        failed = Mock(return_value=Mock(status=4, success=False))
        with patch.object(optimize, "_solver", return_value=(failed, Bounds, LinearConstraint)):
            self.assertEqual(optimize.quality_conflict(goal()),
                             {"status": "unresolved", "constraints": []})
        with patch.object(optimize, "_solver", return_value=None):
            self.assertEqual(optimize.quality_conflict(goal())["status"], "unresolved")
        failed.side_effect = [Mock(status=2), Mock(status=4)]
        with patch.object(optimize, "_solver", return_value=(failed, Bounds, LinearConstraint)):
            self.assertEqual(optimize.quality_conflict(goal(floors={"intel": 60}))["status"], "unresolved")
        self.assertEqual(optimize.quality_conflict(goal(names=[]))["status"], "infeasible")


class ChooseTest(unittest.TestCase):
    def test_explicit_objective_keeps_primary_cost_optimum(self):
        target = goal(names=["cheap", "dear"], in_usd=[1.0, 2.0], out_usd=[1.0, 2.0],
                      dims={"intel": [58.0, 58.0]})
        self.assertEqual(optimize.choose(target, objectives=[[0.0, -1.0]]), 0)

    def test_explicit_objective_breaks_an_equal_cost_tie(self):
        target = goal(names=["first", "second"], in_usd=[1.0, 1.0], out_usd=[1.0, 1.0],
                      dims={"intel": [58.0, 58.0]})
        self.assertEqual(optimize.choose(target, objectives=[[0.0, -1.0]]), 1)

    def test_objective_shape_and_finiteness_are_validated(self):
        target = goal(names=["one"], dims={"intel": [58.0]})
        with self.assertRaises(ValueError):
            optimize.choose(target, objectives=[[float("nan")]])
        with self.assertRaises(ValueError):
            optimize.choose(target, objectives=[[1.0, 2.0]])

    """One program, one objective: expected USD per answered request."""

    def test_the_cheapest_expected_run_wins(self):
        chosen = optimize.choose_model(goal(
            names=["dear", "cheap"], in_usd=[3.0, 1.0], out_usd=[1.0, 2.0],
            dims={"intel": [57.0, 57.0]},
        ))
        self.assertEqual(chosen, "cheap")

    def test_the_three_bills_are_one_amount_of_money(self):
        # A cheap prompt with a dear completion is not cheaper than the reverse
        # once both sides are billed; the objective is their sum, because a
        # dollar is a dollar. No side is ranked ahead of another.
        chosen = optimize.choose_model(goal(
            names=["prompt-cheap", "answer-cheap"],
            in_usd=[0.1, 4.0], out_usd=[4.0, 0.1],
            dims={"intel": [57.0, 57.0]},
        ))
        self.assertEqual(chosen, "prompt-cheap")

    def test_a_failing_model_pays_for_its_retries(self):
        # Equal price, but the flaky model answers nine calls in ten, so one
        # *answered* request costs it more. The rate divides the objective
        # instead of breaking a tie after the fact.
        chosen = optimize.choose_model(goal(
            names=["flaky", "solid"], in_usd=[1.0, 1.0], out_usd=[1.0, 1.0],
            success=[0.9, 1.0], dims={"intel": [57.0, 57.0]},
        ))
        self.assertEqual(chosen, "solid")

    def test_the_quality_floor_is_a_constraint_not_an_objective(self):
        # The cheap model is below the floor, so no price buys it the role.
        chosen = optimize.choose_model(goal(
            names=["cheap-weak", "dear-strong"],
            in_usd=[0.1, 9.0], out_usd=[0.1, 9.0],
            dims={"intel": [40.0, 60.0]}, floors={"intel": 57.0},
        ))
        self.assertEqual(chosen, "dear-strong")

    def test_every_construct_is_its_own_row(self):
        # ``coder`` is far ahead on the mean and on code; it still misses the
        # reasoning row. Nothing here sums or averages the two coordinates.
        chosen = optimize.choose_model(goal(
            names=["coder", "balanced", "cheap"],
            in_usd=[5.0, 3.0, 1.0], out_usd=[5.0, 3.0, 1.0],
            dims={"code": [99.0, 70.0, 20.0], "reasoning": [10.0, 70.0, 20.0]},
            floors={"code": 50.0, "reasoning": 50.0},
        ))
        self.assertEqual(chosen, "balanced")

    def test_a_missing_construct_makes_the_candidate_ineligible(self):
        # The short column means "not measured", and it may not be read as a
        # zero that the floor then decides about.
        chosen = optimize.choose_model(goal(
            names=["complete", "partial"],
            in_usd=[5.0, 0.1], out_usd=[5.0, 0.1],
            dims={"code": [60.0], "reasoning": [80.0, 99.0]},
            floors={"code": 50.0, "reasoning": 50.0},
        ))
        self.assertEqual(chosen, "complete")

    def test_an_infeasible_floor_returns_nothing(self):
        self.assertIsNone(optimize.choose_model(goal(
            names=["only"], dims={"intel": [40.0]}, floors={"intel": 57.0},
        )))

    def test_an_empty_goal_returns_nothing(self):
        self.assertIsNone(optimize.choose_model(goal(
            names=[], in_usd=[], out_usd=[], success=[], dims={}
        )))

    def test_tool_required_goal_rejects_unmeasured_and_unsupported(self):
        chosen = optimize.choose_model(goal(
            names=["unmeasured", "unsupported", "supported"],
            in_usd=[0.1, 0.2, 2.0], out_usd=[0.1, 0.2, 2.0],
            tools=[None, 0.0, 1.0], require_tools=True,
            dims={"intel": [60.0, 60.0, 60.0]},
        ))
        self.assertEqual(chosen, "supported")

    def test_reasoning_requirement_is_a_separate_binary_row(self):
        chosen = optimize.choose_model(goal(
            names=["cheap-unsupported", "unknown", "qualified"],
            in_usd=[0.1, 0.2, 5.0], out_usd=[0.1, 0.2, 5.0],
            reasoning=[0.0, None, 1.0], require_reasoning=True,
            dims={"reasoning": [99.0, 99.0, 60.0]},
        ))
        self.assertEqual(chosen, "qualified")

    def test_reasoning_requirement_is_not_applied_to_quality_only_roles(self):
        chosen = optimize.choose_model(goal(
            names=["cheap-no-reasoning", "dear-reasoning"],
            in_usd=[0.1, 5.0], out_usd=[0.1, 5.0],
            reasoning=[0.0, 1.0],
            dims={"intel": [60.0, 60.0]},
        ))
        self.assertEqual(chosen, "cheap-no-reasoning")


class PoolTest(unittest.TestCase):
    """The whole pool, priced by total expected spend instead of one role."""

    def test_equal_cost_rungs_resolve_to_the_least_effort(self):
        # While the effort multiplier is unmeasured every rung of a model
        # prices the same; the pool must still not publish ``max`` for a
        # floor ``low`` already clears.
        candidates = goal(
            names=["m", "m", "m"],
            in_usd=[1.0, 1.0, 1.0], out_usd=[1.0, 1.0, 1.0],
            dims={"intel": [40.0, 50.0, 60.0]},
            floors={"intel": 39.0},
            efforts=[5.0, 3.0, 1.0],
        )
        self.assertEqual(
            optimize.choose_pool({"budget": candidates}, detail=True),
            {"budget": 2},
        )

    def test_effort_never_buys_below_the_floor_or_above_the_optimum(self):
        # A cheaper low rung below the floor stays out, and a dearer low
        # rung does not beat a cheaper high one: money first, effort second.
        candidates = goal(
            names=["a", "b", "c"],
            in_usd=[0.1, 1.0, 5.0], out_usd=[0.1, 1.0, 5.0],
            dims={"intel": [10.0, 50.0, 50.0]},
            floors={"intel": 39.0},
            efforts=[1.0, 5.0, 1.0],
        )
        self.assertEqual(
            optimize.choose_pool({"budget": candidates}, detail=True),
            {"budget": 1},
        )

    def test_pool_reasoning_row_selects_cheapest_qualified_model(self):
        candidates = goal(
            names=["unsupported", "qualified"],
            in_usd=[0.1, 3.0], out_usd=[0.1, 3.0],
            reasoning=[0.0, 1.0], require_reasoning=True,
            dims={"intel": [60.0, 60.0]},
        )
        self.assertEqual(
            optimize.choose_pool({"premium": candidates}),
            {"premium": "qualified"},
        )

    def test_the_cheap_model_goes_to_the_role_that_serves_more_calls(self):
        # Both roles would take the cheap model on their own; distinctness means
        # one of them cannot. Total spend is minimised by giving the cheap model
        # to the busy role, which a per-role cheapest-first order cannot see.
        shared = dict(
            names=["cheap", "dear"],
            in_usd=[1.0, 5.0], out_usd=[2.0, 9.0],
            dims={"intel": [56.0, 58.0]},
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
                dims={"intel": [40.0, 60.0]}, floors={"intel": 57.0},
            ),
        })
        self.assertEqual(picked, {"primary": "dear"})

    def test_one_model_cannot_hold_two_roles(self):
        single = goal(
            names=["only", "other"], in_usd=[1.0, 1.0], out_usd=[1.0, 1.0],
            dims={"intel": [58.0, 58.0]},
        )
        picked = optimize.choose_pool({"primary": single, "runner_up": single})
        self.assertIsNotNone(picked)
        assert picked is not None
        self.assertEqual(sorted(picked.values()), ["only", "other"])

    def test_a_roster_too_thin_for_four_roles_reports_the_relaxation(self):
        # Distinctness is dropped only after the program has proved it cannot
        # be met, and the drop is reported rather than hidden.
        single = goal(names=["only"], dims={"intel": [58.0]})
        relaxed = []
        picked = optimize.choose_pool(
            {"primary": single, "runner_up": single}, relaxed=relaxed
        )
        self.assertEqual(picked, {"primary": "only", "runner_up": "only"})
        self.assertTrue(any(note.startswith("distinctness") for note in relaxed))

    def test_the_least_supported_capacity_floor_is_given_up_first(self):
        # Both roles prove a rate no candidate can meet. The floor backed by
        # fewer measured turns is the less certain reading, so it is the one
        # dropped, and the report names the role and the axis.
        # The primary's floor is already met by its candidate, so it must stay a
        # constraint; only the runner-up's floor has to go. Its evidence is the
        # thinner of the two, so it is also the one the order picks first.
        met = goal(
            names=["fast"], dims={"intel": [58.0]},
            need={"tpm": 500.0}, tpm=[900.0],
            evidence={"tpm": 4000.0},
        )
        unmet = goal(
            names=["slow"], dims={"intel": [58.0]},
            need={"rpm": 50.0}, rpm=[5.0],
            evidence={"rpm": 3.0},
        )
        relaxed = []
        picked = optimize.choose_pool(
            {"primary": met, "runner_up": unmet}, relaxed=relaxed
        )
        self.assertIsNotNone(picked)
        # Exactly one floor, the thinner one: a wrong order would drop the
        # primary's floor first and then still need the runner-up's, leaving two.
        self.assertEqual(relaxed, ["capacity:runner_up:rpm"])

    def test_a_met_capacity_floor_is_not_reported_relaxed(self):
        # The primary's floor is met but backed by thinner evidence than
        # the runner-up's unmet floor, so the drop order reaches it first.
        # Dropping it does not make the program feasible; only the unmet
        # floor has to go, and only it may be reported relaxed.
        met = goal(
            names=["fast"], dims={"intel": [58.0]},
            need={"tpm": 500.0}, tpm=[900.0],
            evidence={"tpm": 3.0},
        )
        unmet = goal(
            names=["slow"], dims={"intel": [58.0]},
            need={"rpm": 50.0}, rpm=[5.0],
            evidence={"rpm": 4000.0},
        )
        relaxed = []
        picked = optimize.choose_pool(
            {"primary": met, "runner_up": unmet}, relaxed=relaxed
        )
        self.assertEqual(picked, {"primary": "fast", "runner_up": "slow"})
        self.assertEqual(relaxed, ["capacity:runner_up:rpm"])

    def test_an_incumbent_keeps_its_role_at_the_same_cost(self):
        # Incumbency is honoured inside the optimal set: the incumbent is not
        # measurably worse, so a tie must not churn traffic onto a newer model.
        tied = goal(
            names=["old", "new"], in_usd=[1.0, 1.0], out_usd=[1.0, 1.0],
            dims={"intel": [58.0, 58.0]},
        )
        # Both candidates are pinned in turn, so the result has to follow the
        # pin rather than a default solution that happens to name one of them.
        for pinned in ("old", "new"):
            picked = optimize.choose_pool(
                {"primary": tied}, pins={"primary": pinned}
            )
            self.assertEqual(picked, {"primary": pinned})

    def test_a_cheaper_pool_beats_the_incumbent_pin(self):
        # The pin may only select within the minimum-cost set. Here keeping the
        # incumbent costs four times as much, so it loses its role.
        cheaper = goal(
            names=["old", "new"], in_usd=[4.0, 1.0], out_usd=[1.0, 1.0],
            dims={"intel": [58.0, 58.0]},
        )
        picked = optimize.choose_pool(
            {"primary": cheaper}, pins={"primary": "old"}
        )
        self.assertEqual(picked, {"primary": "new"})

    def test_a_pin_on_a_banned_candidate_changes_nothing(self):
        banned = goal(
            names=["dead", "live"], in_usd=[1.0, 1.0], out_usd=[1.0, 1.0],
            dims={"intel": [58.0, 58.0]}, banned=[True, False],
        )
        picked = optimize.choose_pool(
            {"primary": banned}, pins={"primary": "dead"}
        )
        self.assertEqual(picked, {"primary": "live"})

    def test_provider_risk_breaks_a_cost_tie_toward_the_strong_provider(self):
        # Two models cost the same and score the same. The weak provider (risk
        # 0, e.g. a 5-hour usage cap) is chosen only when nothing strong clears
        # the floor at the same price: the tie-break buys the strong one.
        tied = goal(
            names=["kimi", "sol"], in_usd=[1.0, 1.0], out_usd=[1.0, 1.0],
            dims={"intel": [58.0, 58.0]},
            risk=[0.0, 1.0],
        )
        picked = optimize.choose_pool({"primary": tied})
        self.assertEqual(picked, {"primary": "sol"})

    def test_provider_risk_never_beats_a_cheaper_model(self):
        # Risk is a tie-break, never a gate: the weak provider stays the answer
        # when it is the cheapest way to clear the role.
        priced = goal(
            names=["kimi", "sol"], in_usd=[1.0, 4.0], out_usd=[1.0, 4.0],
            dims={"intel": [58.0, 58.0]},
            risk=[0.0, 1.0],
        )
        picked = optimize.choose_pool({"primary": priced})
        self.assertEqual(picked, {"primary": "kimi"})

    def test_provider_risk_tie_break_survives_distinctness_relaxation(self):
        premium = goal(
            names=["weak", "strong"], in_usd=[1.0, 1.0], out_usd=[1.0, 1.0],
            dims={"intel": [58.0, 58.0]}, risk=[0.0, 1.0],
        )
        shared = goal(names=["shared"], dims={"intel": [58.0]})
        relaxed = []
        picked = optimize.choose_pool(
            {"premium": premium, "primary": shared, "runner_up": shared},
            relaxed=relaxed,
        )
        self.assertEqual(relaxed, ["distinctness:runner_up"])
        self.assertEqual(picked, {
            "premium": "strong", "primary": "shared", "runner_up": "shared",
        })

    def test_capacity_relaxation_preserves_cost_before_risk(self):
        for weak_cost, expected in ((1.0, "strong"), (0.5, "weak")):
            with self.subTest(weak_cost=weak_cost):
                premium = goal(
                    names=["weak", "strong"],
                    in_usd=[weak_cost, 1.0], out_usd=[weak_cost, 1.0],
                    dims={"intel": [58.0, 58.0]}, risk=[0.0, 1.0],
                    need={"rpm": 50.0}, rpm=[5.0, 5.0],
                    evidence={"rpm": 3.0},
                )
                relaxed = []
                picked = optimize.choose_pool({"premium": premium}, relaxed=relaxed)
                self.assertEqual(relaxed, ["capacity:premium:rpm"])
                self.assertEqual(picked, {"premium": expected})

    def test_pin_and_ban_are_preserved_after_relaxation(self):
        premium = goal(
            names=["weak", "strong"], in_usd=[1.0, 1.0], out_usd=[1.0, 1.0],
            dims={"intel": [58.0, 58.0]}, risk=[0.0, 1.0],
            need={"rpm": 50.0}, rpm=[5.0, 5.0],
        )
        relaxed = []
        pinned = optimize.choose_pool(
            {"premium": premium}, pins={"premium": "weak"}, relaxed=relaxed,
        )
        self.assertEqual(relaxed, ["capacity:premium:rpm"])
        self.assertEqual(pinned, {"premium": "weak"})
        premium.banned[0] = True
        relaxed = []
        admitted = optimize.choose_pool(
            {"premium": premium}, pins={"premium": "weak"}, relaxed=relaxed,
        )
        self.assertEqual(relaxed, ["capacity:premium:rpm"])
        self.assertEqual(admitted, {"premium": "strong"})

    def test_a_missing_risk_reading_scores_strong(self):
        # The weak third candidate forces the risk solve. Verify its objective
        # assigns the missing and measured-strong candidates the same penalty,
        # irrespective of the solver's choice between them or list order.
        for names in (["new", "sol", "weak"], ["weak", "sol", "new"]):
            target = goal(
                names=names, in_usd=[1.0] * 3, out_usd=[1.0] * 3,
                dims={"intel": [58.0] * 3},
                risk=[{"new": None, "sol": 1.0, "weak": 0.0}[name]
                      for name in names],
            )
            objectives = []
            solver = optimize._solver()
            self.assertIsNotNone(solver)
            assert solver is not None
            milp, bounds, constraint = solver

            def capture(*args, **kwargs):
                objectives.append(list(kwargs["c"]))
                return milp(*args, **kwargs)

            with mock.patch.object(optimize, "_solver", return_value=(capture, bounds, constraint)):
                picked = optimize.choose_pool({"primary": target})
            winner = picked["primary"] if picked else None
            self.assertIsNotNone(winner)
            self.assertIn(winner, {"new", "sol"})
            # Cost, risk, then the ADR 0034 performance stage.
            self.assertEqual(len(objectives), 3)
            self.assertEqual(
                dict(zip(names, objectives[1])),
                {"new": 0.0, "sol": 0.0, "weak": 1.0},
            )

    def test_unmeasured_risk_reading_beats_measured_weak_without_a_pin(self):
        # ``None`` (unmeasured, scores strong) must win a cost tie against a
        # measured weak provider (risk 0.0) with no pin forcing either answer.
        unmeasured_vs_weak = goal(
            names=["new", "kimi"], in_usd=[1.0, 1.0], out_usd=[1.0, 1.0],
            dims={"intel": [58.0, 58.0]},
            risk=[None, 0.0],
        )
        picked = optimize.choose_pool({"primary": unmeasured_vs_weak})
        self.assertEqual(picked, {"primary": "new"})

    def test_the_exploration_slot_takes_an_unmeasured_candidate(self):
        # The measured model is cheaper and better scored, so it would win the
        # objective; the reserve constraint is what sends the runner-up to the
        # model nobody has measured yet, and the next run has evidence because
        # of it.
        measured = goal(
            names=["proven", "unproven"],
            in_usd=[1.0, 4.0], out_usd=[1.0, 4.0],
            dims={"intel": [58.0, 58.0]},
        )
        picked = optimize.choose_pool(
            {"premium": measured, "runner_up": measured},
            reserve=("runner_up", {"unproven"}),
        )
        self.assertEqual(picked, {"premium": "proven", "runner_up": "unproven"})

    def test_an_empty_reserve_changes_nothing(self):
        same = goal(
            names=["a", "b"], in_usd=[1.0, 1.0], out_usd=[1.0, 1.0],
            dims={"intel": [58.0, 58.0]},
        )
        self.assertEqual(
            optimize.choose_pool({"runner_up": same}, reserve=("runner_up", set())),
            optimize.choose_pool({"runner_up": same}),
        )

    def test_reliability_is_a_bound_of_the_program(self):
        # A candidate the log measured as failing is not offered to the solver
        # at all; the bound is part of the program, not a filter applied after.
        flagged = goal(
            names=["failing", "solid"], in_usd=[1.0, 1.0], out_usd=[1.0, 1.0],
            dims={"intel": [58.0, 58.0]}, banned=[True, False],
        )
        self.assertEqual(
            optimize.choose_pool({"primary": flagged}), {"primary": "solid"}
        )

    def test_an_empty_pool_returns_nothing(self):
        self.assertIsNone(optimize.choose_pool({}))


class ToolConstraintTest(unittest.TestCase):
    """Tool calling is a row of the same program, not a list filtered first."""

    def test_a_cheap_model_without_tools_loses_a_tool_role(self):
        chosen = optimize.choose_model(goal(
            names=["cheap-no-tools", "dear-tools"],
            in_usd=[1.0, 5.0],
            out_usd=[1.0, 5.0],
            dims={"intel": [60.0, 60.0]},
            tools=[0.0, 1.0],
            require_tools=True,
        ))
        self.assertEqual(chosen, "dear-tools")

    def test_an_unmeasured_tool_column_cannot_fill_a_tool_role(self):
        chosen = optimize.choose_model(goal(
            names=["unknown", "verified"],
            in_usd=[1.0, 5.0],
            out_usd=[1.0, 5.0],
            dims={"intel": [60.0, 60.0]},
            tools=[None, 1.0],
            require_tools=True,
        ))
        self.assertEqual(chosen, "verified")

    def test_tools_are_not_required_unless_the_role_asks(self):
        chosen = optimize.choose_model(goal(
            names=["cheap-no-tools", "dear-tools"],
            in_usd=[1.0, 5.0],
            out_usd=[1.0, 5.0],
            dims={"intel": [60.0, 60.0]},
            tools=[0.0, 1.0],
        ))
        self.assertEqual(chosen, "cheap-no-tools")


class SplitCostTest(unittest.TestCase):
    def tearDown(self):
        assign.set_reasoning_multipliers({})

    def test_input_output_and_reasoning_are_priced_separately(self):
        # The multiplier is what the spend log measured, never a written-down
        # effort curve; with no measurement every rung is priced at 1.0.
        assign.set_reasoning_multipliers(
            {"low": 0.5, "high": 2.0, "xhigh": 3.0, "max": 4.0}
        )
        rung = {"in": 1.0, "out": 40.0, "effort": "max", "index": 50.0}
        input_usd, output_usd, reason_usd = assign.split_cost(rung, {"in": 24.0, "out": 6.0})
        self.assertGreater(input_usd, 0)
        self.assertGreater(output_usd, 0)
        # ``max`` emits four times the completion of ``medium``, so three
        # quarters of the completion bill is thinking, on its own line.
        self.assertAlmostEqual(reason_usd / (reason_usd + output_usd), 0.75, places=6)

    def test_an_unmeasured_rung_is_not_charged_a_guessed_premium(self):
        rung = {"in": 1.0, "out": 40.0, "effort": "max", "index": 50.0}
        _, output_usd, reason_usd = assign.split_cost(rung, {"in": 24.0, "out": 6.0})
        self.assertEqual(reason_usd, 0.0)
        self.assertGreater(output_usd, 0)


class ExpectedWithEscalationTest(unittest.TestCase):
    """A failed request is billed at the band the decision layer promotes it to."""

    def test_without_escalation_column_the_legacy_form_is_kept(self):
        target = goal(success=[0.5])
        self.assertEqual(target.expected(), [4.0])

    def test_failure_is_billed_at_the_escalation_target_not_the_failed_rung(self):
        target = goal(
            names=["cheap", "strong"],
            in_usd=[1.0, 4.0],
            out_usd=[1.0, 4.0],
            success=[0.5, 1.0],
            dims={"intel": [40.0, 60.0]},
            escalation_usd=[8.0, 8.0],
        )
        # cheap: 2.0 own bill + 0.5 failure share * 8.0 target bill = 6.0.
        # The legacy form would read 4.0 -- it prices the retry as a re-run
        # on the failed rung, which underprices the dearer promotion.
        self.assertEqual(target.expected(), [6.0, 8.0])

    def test_a_rung_without_a_stronger_sibling_is_its_own_target(self):
        target = goal(
            names=["top"],
            in_usd=[1.0],
            out_usd=[1.0],
            success=[0.5],
            dims={"intel": [90.0]},
            escalation_usd=[5.0],
        )
        self.assertEqual(target.expected(), [2.0 + 0.5 * 5.0])

    def test_a_missing_target_cell_falls_back_to_the_rungs_own_bill(self):
        target = goal(
            names=["a", "b"],
            in_usd=[1.0, 2.0],
            out_usd=[1.0, 2.0],
            success=[0.5, 0.5],
            dims={"intel": [40.0, 60.0]},
            escalation_usd=[10.0],
        )
        # b's cell was padded, so its target is its own bill (4.0).
        self.assertEqual(target.expected(), [2.0 + 0.5 * 10.0, 4.0 + 0.5 * 4.0])

    def test_a_measured_free_target_is_not_read_as_a_missing_cell(self):
        # A promoted band measured at zero cost (a free model) is a
        # measurement, not missing data: only the padded cell falls back
        # to the rung's own bill.
        target = goal(
            names=["cheap", "free-strong"],
            in_usd=[1.0, 0.0],
            out_usd=[1.0, 0.0],
            success=[0.5, 1.0],
            dims={"intel": [40.0, 60.0]},
            escalation_usd=[0.0, 0.0],
        )
        # cheap: 2.0 own bill + 0.5 failure share * 0.0 target = 2.0. A
        # conflated padding would have charged 2.0 + 0.5 * 2.0 = 3.0.
        self.assertEqual(target.expected(), [2.0, 0.0])

    def test_short_escalation_column_with_explicit_zero(self):
        # A short escalation_usd column [0.0] with two candidates: the
        # first cell is an explicit 0.0 target on a model with nonzero own
        # bill (distinguishing explicit zero from missing-data fallback),
        # the second cell is padded with the rung's own bill.
        target = goal(
            names=["free", "paid"],
            in_usd=[1.0, 2.0],
            out_usd=[1.0, 2.0],
            success=[0.5, 0.5],
            dims={"intel": [40.0, 60.0]},
            escalation_usd=[0.0],
        )
        # free: 2.0 own bill + 0.5 failure share * 0.0 explicit target = 2.0.
        # A missing-data interpretation would charge 2.0 + 0.5 * 2.0 = 3.0.
        # paid: 4.0 own bill + 0.5 failure share * 4.0 padded target = 6.0.
        self.assertEqual(target.expected(), [2.0, 6.0])


class EscalationTargetSelectionTest(unittest.TestCase):
    """``assign.escalation_targets`` reads the measured ladder, not an order."""

    MIX: typing.ClassVar[dict] = {"in": 1.0, "out": 1.0}

    def test_the_cheapest_rung_strictly_above_is_the_target(self):
        candidates = [
            ("low", {"dims": {"intel": 40.0}, "in": 1.0, "out": 1.0}),
            ("high", {"dims": {"intel": 60.0}, "in": 5.0, "out": 5.0}),
            ("strong", {"dims": {"intel": 80.0}, "in": 3.0, "out": 3.0}),
        ]
        targets = assign.escalation_targets(candidates, ("intel",), {"intel": 1.0}, mix=self.MIX)
        # low escalates to strong (cheaper than high at the same strength),
        # high escalates to strong, strong has nothing above it and holds
        # the None self-retry marker. A dearer promotion band is the
        # penalty, never collapsed onto the cheap failed rung's own bill.
        self.assertEqual(targets, [0.006, 0.006, None])

    def test_a_dominated_or_equal_rung_is_not_a_target(self):
        candidates = [
            ("mid", {"dims": {"intel": 50.0}, "in": 1.0, "out": 1.0}),
            ("same", {"dims": {"intel": 50.0}, "in": 0.5, "out": 0.5}),
        ]
        targets = assign.escalation_targets(candidates, ("intel",), {"intel": 1.0}, mix=self.MIX)
        # Neither rung has anything measuring above it (the equal rung is
        # not a promotion): both cells are the self-retry marker.
        self.assertEqual(targets, [None, None])

    def test_one_resolution_step_is_required_on_at_least_one_construct(self):
        candidates = [
            ("a", {"dims": {"code": 50.0, "reason": 50.0}, "in": 1.0, "out": 1.0}),
            ("b", {"dims": {"code": 50.4, "reason": 50.0}, "in": 2.0, "out": 2.0}),
        ]
        # 0.4 is inside the measured resolution, so b does not measure above a.
        targets = assign.escalation_targets(candidates, ("code", "reason"), {"code": 0.5, "reason": 0.5}, mix=self.MIX)
        # Neither rung has anything measuring above it: self-retry markers.
        self.assertEqual(targets, [None, None])

    def test_a_dearer_promotion_band_is_never_collapsed_to_the_own_bill(self):
        # The failed rung's own price must not absorb the penalty: when the
        # only band above it is dearer, the retry is billed there.
        candidates = [
            ("low", {"dims": {"intel": 40.0}, "in": 1.0, "out": 1.0}),
            ("top", {"dims": {"intel": 60.0}, "in": 5.0, "out": 5.0}),
        ]
        targets = assign.escalation_targets(candidates, ("intel",), {"intel": 1.0}, mix=self.MIX)
        # low's target is top's bill 0.010, not low's own 0.002; top has
        # nothing above it and holds the None self-retry marker.
        self.assertEqual(targets, [0.010, None])

    def test_excluding_one_effort_does_not_remove_other_efforts(self):
        # Excluding one (name, effort) pair from escalation targets keeps
        # the model's other efforts available as targets, whether the
        # excluded one is unpriced or unsupported.
        for name in ("model-a", "model-b"):
            candidates = [
                (name, {"dims": {"intel": 40.0}, "in": 1.0, "out": 1.0, "effort": "low"}),
                (name, {"dims": {"intel": 60.0}, "in": 5.0, "out": 5.0, "effort": "high"}),
            ]
            targets = assign.escalation_targets(
                candidates,
                ("intel",),
                {"intel": 1.0},
                mix=self.MIX,
                unavailable={(candidates[0][0], candidates[0][1].get("effort"))},
            )
            # The low effort escalates to the high effort of the same model,
            # which measures above it and serves as target; the high effort
            # has nothing above it and holds the self-retry marker.
            self.assertEqual(targets, [0.010, None])

    def test_a_rung_equal_on_one_axis_and_rising_on_another_is_a_target(self):
        # (40, 40) / (40, 41) / (60, 60): b is equal on code and strictly
        # rising on reason, so with resolution 0 b measures above a; a rung
        # equal on every coordinate still never qualifies (covered above).
        candidates = [
            ("a", {"dims": {"code": 40.0, "reason": 40.0}, "in": 1.0, "out": 1.0}),
            ("b", {"dims": {"code": 40.0, "reason": 41.0}, "in": 3.0, "out": 3.0}),
            ("c", {"dims": {"code": 60.0, "reason": 60.0}, "in": 5.0, "out": 5.0}),
        ]
        targets = assign.escalation_targets(
            candidates, ("code", "reason"), {"code": 0.0, "reason": 0.0}, mix=self.MIX
        )
        # a escalates to b (cheapest strictly-above rung, 0.006 < 0.010);
        # b escalates to c (a's reason 40 is below b's 41, so a is not above);
        # c has nothing above it and holds the None self-retry marker.
        self.assertEqual(targets, [0.006, 0.010, None])

    def test_target_bill_is_priced_through_the_quota_weight(self):
        # A quota-governed target band is charged at its governed price:
        # the multiplier rides the target rung's bill, not the failed rung's.
        candidates = [
            ("low", {"dims": {"intel": 40.0}, "in": 1.0, "out": 1.0}),
            ("top", {"dims": {"intel": 60.0}, "in": 5.0, "out": 5.0}),
        ]
        targets = assign.escalation_targets(
            candidates, ("intel",), {"intel": 1.0}, mix=self.MIX,
            weights={"low": 1.0, "top": 3.0},
        )
        # low's target is top's 0.010 bill priced through top's 3x quota
        # multiplier; top has nothing above it and holds the None
        # self-retry marker (no price to carry).
        self.assertEqual(targets, [0.030, None])

    def test_a_none_quota_weight_is_never_an_escalation_target(self):
        # A quota-exhausted rung (weight None) is never chosen as a
        # promotion band by other rungs, but it can still promote to
        # something above itself. Its weight must not raise.
        candidates = [
            ("low", {"dims": {"intel": 40.0}, "in": 1.0, "out": 1.0}),
            ("exhausted", {"dims": {"intel": 60.0}, "in": 5.0, "out": 5.0}),
            ("top", {"dims": {"intel": 80.0}, "in": 2.0, "out": 2.0}),
        ]
        targets = assign.escalation_targets(
            candidates, ("intel",), {"intel": 1.0}, mix=self.MIX,
            weights={"low": 1.0, "exhausted": None, "top": 1.0},
        )
        # low skips exhausted and promotes to top's bill 0.004; exhausted
        # also promotes to top; top has nothing above it and holds the
        # None self-retry marker.
        self.assertEqual(targets, [0.004, 0.004, None])

    def test_an_infinite_quota_weight_is_never_an_escalation_target(self):
        candidates = [
            ("low", {"dims": {"intel": 40.0}, "in": 1.0, "out": 1.0}),
            ("barred", {"dims": {"intel": 60.0}, "in": 5.0, "out": 5.0}),
            ("top", {"dims": {"intel": 80.0}, "in": 2.0, "out": 2.0}),
        ]
        targets = assign.escalation_targets(
            candidates, ("intel",), {"intel": 1.0}, mix=self.MIX,
            weights={"low": 1.0, "barred": float("inf"), "top": 1.0},
        )
        self.assertEqual(targets, [0.004, 0.004, None])

    def test_a_zero_resolution_coordinate_never_satisfies_the_predicate_alone(self):
        # cwl-hermes-agent/coderabbit P2: with resolution x=0, y=5, b(40,41)
        # rises on y by only 1 (< 5) and only "clears" x because x's
        # resolution is 0. The strict rise and the measured step must come
        # from the SAME coordinate, so a's target is c, not b.
        candidates = [
            ("a", {"dims": {"x": 40.0, "y": 40.0}, "in": 1.0, "out": 1.0}),
            ("b", {"dims": {"x": 40.0, "y": 41.0}, "in": 2.0, "out": 2.0}),
            ("c", {"dims": {"x": 60.0, "y": 60.0}, "in": 9.0, "out": 9.0}),
        ]
        targets = assign.escalation_targets(
            candidates, ("x", "y"), {"x": 0.0, "y": 5.0}, mix=self.MIX)
        self.assertEqual(targets, [0.018, 0.018, None])

    def test_a_zero_resolution_coordinate_still_promotes_on_a_real_rise(self):
        # A zero-resolution coordinate must not satisfy the predicate with an
        # equal score, but a genuine strict rise on it is still a promotion:
        # with no adjacent rung measured, any rise is a measured step.
        candidates = [
            ("a", {"dims": {"x": 40.0, "y": 40.0}, "in": 1.0, "out": 1.0}),
            ("b", {"dims": {"x": 40.0, "y": 41.0}, "in": 2.0, "out": 2.0}),
        ]
        targets = assign.escalation_targets(
            candidates, ("x", "y"), {"x": 0.0, "y": 0.0}, mix=self.MIX)
        self.assertEqual(targets, [0.004, None])

    def test_a_barred_rungs_own_fallback_is_the_self_retry_marker(self):
        # A None or infinite weight is a target-*eligibility* exclusion, never
        # a retry bill: when nothing admissible measures above the rung, the
        # retry stays on the rung itself and the cell is the ``None`` marker
        # the objective bills at the rung's own quota-governed run cost. An
        # infinite marker leaking into the column would make the objective
        # read ``(1 - success) * inf`` -- ``nan`` exactly when the rung never
        # failed -- and the selection-bar relaxation re-admits a barred rung
        # at the ungoverned multiplier (live 2027-01-02: every pool candidate
        # carried an unmeasured quota and the solver crashed on nan
        # coefficients); the marker contract keeps that class impossible.
        candidates = [
            ("low", {"dims": {"intel": 40.0}, "in": 1.0, "out": 1.0}),
            ("top", {"dims": {"intel": 60.0}, "in": 5.0, "out": 5.0}),
        ]
        for weight in (None, float("inf")):
            targets = assign.escalation_targets(
                candidates, ("intel",), {"intel": 1.0}, mix=self.MIX,
                weights={"low": weight, "top": weight},
            )
            self.assertEqual(targets, [None, None])
            goal = optimize.Goal(
                names=["low", "top"], in_usd=[1.0, 5.0], out_usd=[1.0, 5.0],
                escalation_usd=targets, quota=[1.0, 1.0],
            )
            for value in goal.objective():
                self.assertFalse(math.isnan(value) or math.isinf(value))


class ObjectiveQuotaTest(unittest.TestCase):
    """The run bill is charged at the candidate's quota, the retry at the target's."""

    def test_the_retry_bill_is_not_multiplied_by_the_candidate_quota(self):
        target = goal(
            names=["cheap", "strong"],
            in_usd=[1.0, 4.0],
            out_usd=[1.0, 4.0],
            success=[0.5, 1.0],
            escalation_usd=[8.0, 8.0],
            quota=[3.0, 1.0],
        )
        # cheap: run 2.0 * 3.0 + 0.5 failure share * 8.0 target bill
        # (already carrying the target's governed cost) = 10.0. Multiplying
        # the retry by the candidate's quota again would read 14.0.
        # strong: run 8.0 * 1.0 + 0 = 8.0.
        self.assertEqual(target.objective(), [10.0, 8.0])

    def test_the_legacy_form_keeps_quota_on_the_full_expected_cost(self):
        target = goal(
            names=["only"],
            in_usd=[1.0],
            out_usd=[1.0],
            success=[0.5],
            quota=[3.0],
        )
        # Without an escalation column the retry is a re-run on this rung,
        # so the candidate's quota governs the whole expected cost.
        self.assertEqual(target.objective(), [2.0 / 0.5 * 3.0])

    def test_a_self_retry_is_billed_at_the_rungs_own_governed_run_cost(self):
        # A None cell marks a rung retried on itself: the retry is
        # re-served on the same rung, so the same quota scarcity governs it.
        # Without the multiplier the self-retry reads as if the draining
        # quota did not apply to the retry at all -- cheaper than any
        # governed price of the same re-run (Graphify 2027-01-01).
        target = goal(
            names=["top"],
            in_usd=[1.0],
            out_usd=[1.0],
            success=[0.5],
            escalation_usd=[None],
            quota=[3.0],
        )
        # run 2.0 * 3.0 + failure share 0.5 * (run 2.0 * 3.0) = 9.0; the
        # ungoverned multiplier would have read 7.0.
        self.assertEqual(target.objective(), [9.0])
        # The ungoverned report prices the retry at the rung's list price.
        self.assertEqual(target.expected(), [2.0 + 0.5 * 2.0])

    def test_a_float_cell_equal_to_the_run_bill_is_not_a_self_retry(self):
        # Price equality must not infer the self-retry: a real promotion
        # band's governed bill can coincide with the failed rung's run
        # bill, and the retry is paid to the target model, never re-priced
        # through the failed rung's quota.
        target = goal(
            names=["low", "high"],
            in_usd=[2.0, 2.0],
            out_usd=[0.0, 0.0],
            success=[0.5, 1.0],
            escalation_usd=[2.0, None],
            quota=[3.0, 1.0],
        )
        # low: run 2.0 * 3.0 + 0.5 * target bill 2.0 (NOT x3) = 7.0.
        # high: run 2.0 * 1.0 + 0.0 = 2.0.
        self.assertEqual(target.objective(), [7.0, 2.0])


class RunUsdNoneGuardTest(unittest.TestCase):
    """A None price fails at construction, never inside expected()."""

    def test_a_none_price_raises_at_construction_not_in_expected(self):
        with self.assertRaises(TypeError):
            goal(in_usd=[None])
        with self.assertRaises(TypeError):
            goal(out_usd=[None])


class ZeroSuccessLegacyCostTest(unittest.TestCase):
    """A measured zero success rate prices the rung out instead of crashing.

    Commit 10da5a3 preserves an explicit measured ``success=0.0`` instead of
    rewriting it to 1.0. The legacy cost form divides the run bill by that
    rate, so a rung that never answers used to raise ZeroDivisionError instead
    of yielding a defined cost or a solver result. ADR 0048 prices a never
    answering rung at infinity -- ineligible, never free.
    """

    def test_legacy_expected_is_infinite_for_a_never_answering_rung(self):
        target = goal(success=[0.0])
        # run = 2.0 and no request is ever answered: infinite USD per answered
        # request, a defined cost, not a ZeroDivisionError.
        self.assertEqual(target.expected(), [math.inf])

    def test_legacy_objective_is_infinite_for_a_never_answering_rung(self):
        target = goal(success=[0.0], quota=[2.0])
        self.assertEqual(target.objective(), [math.inf])

    def test_legacy_expected_unchanged_for_a_positive_success_rate(self):
        target = goal(success=[0.01])
        # 2.0 / 0.01 = 200.0: a measured rate still divides the bill.
        self.assertEqual(target.expected(), [200.0])

    def test_a_zero_success_rung_cannot_win_the_legacy_solve(self):
        target = goal(
            names=["never", "solid"],
            in_usd=[0.0, 4.0], reason_usd=[0.0, 0.0], out_usd=[0.0, 4.0],
            success=[0.0, 1.0], dims={"intel": [50.0, 50.0]},
        )
        # The zero-success rung is cheaper per attempt but never answers; the
        # solve must return the answerable rung instead of raising.
        self.assertEqual(optimize.choose(target), 1)


@unittest.skipUnless(_HAS_HYPOTHESIS, "hypothesis is not installed")
class SelfRetryPricingPropertyTest(unittest.TestCase):
    """The None marker, never price equality, decides self-retry pricing."""

    @settings(deadline=None, max_examples=100)
    @given(
        run=st.floats(min_value=0.01, max_value=100.0),
        success=st.floats(min_value=0.05, max_value=1.0),
        multiplier=st.one_of(
            st.none(),
            st.just(float("inf")),
            st.floats(min_value=1.0, max_value=50.0),
        ),
        target_bill=st.floats(min_value=0.0, max_value=1000.0),
    )
    def test_self_retry_pricing_invariants(
            self, run, success, multiplier, target_bill):
        def objective_for(cell_value):
            target = optimize.Goal(
                names=["rung"], in_usd=[run], out_usd=[0.0],
                success=[success], quota=[multiplier],
                escalation_usd=[cell_value],
            )
            return target.objective()[0]

        if multiplier is None or multiplier == float("inf"):
            # A barred rung's coefficient is 0.0 whatever the cell holds:
            # no marker value can leak a nan or an infinity into the solver.
            self.assertEqual(objective_for(None), 0.0)
            self.assertEqual(objective_for(target_bill), 0.0)
            return
        # The marker bills the self-retry at the rung's own governed run
        # cost -- the same quota scarcity governs a re-run of the rung.
        self.assertAlmostEqual(
            objective_for(None), run * multiplier * (2.0 - success),
            places=6)
        # A float cell is the target band's governed bill: the failed
        # rung's multiplier never touches it -- not even when the bill
        # happens to equal the run bill (price equality is not identity).
        self.assertAlmostEqual(
            objective_for(target_bill),
            run * multiplier + (1.0 - success) * target_bill,
            places=6)
        # The single-retry self pricing never exceeds the legacy
        # retry-until-success pricing of the same rung: (2 - s) <= 1/s.
        self.assertLessEqual(
            objective_for(None), run * multiplier / success + 1e-9)


class ZeroSuccessPoolSelectionTest(unittest.TestCase):
    """A never-successful legacy rung prices out of the pool, never crashes it.

    ``choose_pool`` builds the pool objective from ``Goal.objective()``, whose
    legacy form (no escalation column) divides the run bill by the measured
    success rate. A role whose every rung measured success 0.0 used to hand
    the solver an infinite coefficient and raise ValueError instead of
    reporting an answer. The same guard ``choose`` applies to one role's
    program bounds an infinite cell to zero here too: the rung never answers,
    so it cannot be selected, and a role with no answerable rung is
    infeasible (None), never a crash.
    """

    def test_pool_returns_none_when_every_rung_never_answers(self):
        target = goal(
            names=["never1", "never2"],
            in_usd=[1.0, 2.0], out_usd=[1.0, 2.0],
            success=[0.0, 0.0], dims={"intel": [50.0, 60.0]},
        )
        # Every rung's expected cost is infinite: the one-candidate row
        # cannot be met, so the pool reports infeasible instead of raising.
        self.assertIsNone(optimize.choose_pool({"primary": target}, {"primary": 1.0}))

    def test_pool_skips_a_never_answering_rung_and_picks_the_answerable_one(self):
        target = goal(
            names=["never", "solid"],
            in_usd=[0.0, 4.0], out_usd=[0.0, 4.0],
            success=[0.0, 1.0], dims={"intel": [50.0, 50.0]},
        )
        # The zero-success rung is cheaper per attempt but never answers; the
        # pool must give the role the answerable rung instead of raising.
        self.assertEqual(
            optimize.choose_pool({"primary": target}, {"primary": 1.0}),
            {"primary": "solid"},
        )

    def test_pool_is_none_when_one_role_never_answers(self):
        dead = goal(
            names=["never"], in_usd=[1.0], out_usd=[1.0],
            success=[0.0], dims={"intel": [50.0]},
        )
        alive = goal(
            names=["ok"], in_usd=[1.0], out_usd=[1.0],
            success=[1.0], dims={"intel": [50.0]},
        )
        self.assertIsNone(optimize.choose_pool(
            {"primary": dead, "budget": alive},
            {"primary": 1.0, "budget": 1.0},
        ))

    def test_a_nan_coefficient_is_a_data_error_not_a_silent_zero(self):
        target = goal(
            names=["nan"],
            in_usd=[1.0], out_usd=[1.0],
            success=[float("nan")], dims={"intel": [50.0]},
            escalation_usd=[2.0],
        )
        # On the legacy path a nan success reads as a never-answering rung
        # (priced out). With an escalation column the nan propagates into the
        # objective, and a NaN coefficient is a genuine data error: it must
        # surface, never be read as a free (zero-cost) rung by the
        # neutralisation.
        self.assertTrue(math.isnan(target.objective()[0]))
        with self.assertRaises(ValueError):
            optimize.choose_pool({"primary": target}, {"primary": 1.0})


@unittest.skipUnless(_HAS_HYPOTHESIS, "hypothesis is not installed")
class ZeroSuccessPricingPropertyTest(unittest.TestCase):
    """A zero measured success rate prices out; it never crashes or goes free."""

    @settings(deadline=None, max_examples=100)
    @given(
        runs=st.lists(
            st.floats(min_value=0.0, max_value=100.0, allow_nan=False,
                      allow_infinity=False),
            min_size=1, max_size=3),
        successes=st.lists(
            st.floats(min_value=0.0, max_value=1.0, allow_nan=False,
                      allow_infinity=False),
            min_size=1, max_size=3),
        volume=st.floats(min_value=0.0, max_value=10.0, allow_nan=False,
                         allow_infinity=False),
    )
    def test_zero_success_pricing_and_selection(self, runs, successes, volume):
        size = min(len(runs), len(successes))
        runs, successes = runs[:size], successes[:size]
        target = optimize.Goal(
            names=[f"rung{index}" for index in range(size)],
            in_usd=runs, out_usd=[0.0] * size, success=successes,
            dims={"intel": [50.0] * size},
        )
        expected = target.expected()
        for index, rate in enumerate(successes):
            if rate == 0.0:
                # Never answers: infinite cost per answered request -- a
                # defined pricing, never a ZeroDivisionError, never free.
                self.assertEqual(expected[index], math.inf)
            else:
                self.assertEqual(expected[index], runs[index] / rate)
        # Neither the single-role program nor the pool program may raise on
        # an infinite cell, and no solve may hand the role a rung that
        # never answers.
        selected = optimize.choose(target)
        if selected is not None:
            self.assertNotEqual(successes[selected], 0.0)
        choice = optimize.choose_pool(
            {"primary": target}, {"primary": volume}, detail=True)
        if choice is not None:
            index = choice["primary"]
            self.assertNotEqual(successes[index], 0.0)
            self.assertTrue(math.isfinite(target.objective()[index]))


if __name__ == "__main__":
    unittest.main()
