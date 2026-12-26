import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from auto_router_pool import assign, cli


def setUpModule():
    """Install the measured token mix every price in these tests is weighted by.

    The pool refuses to price a run without a measurement, so the fixture is a
    mix a log would have produced: no module writes a default of its own.
    """
    assign.set_token_mix({"in": 24.0, "out": 6.0})


def ladder(**rungs):
    return {name: {"index": index, "in": 1, "out": 1} for name, index in rungs.items()}


class RoleLibraryTest(unittest.TestCase):
    def test_solver_unavailable_refuses_unverified_role_assignment(self):
        # There is no rule-based substitute: a hand-written ranking must never
        # be published under the optimizer's name.
        roster = {
            "premium": ladder(max=100.0),
            "primary": ladder(max=80.0),
            "reliable": {"max": {"index": 50.0, "in": 1.03, "out": 1.03}},
        }
        with mock.patch("auto_router_pool.optimize._solver", return_value=None):
            with self.assertRaisesRegex(
                RuntimeError, "role_assignment_solver_unavailable"
            ):
                assign.roles(roster)

    def test_an_infeasible_program_is_reported_not_replaced_by_a_rule(self):
        roster = {
            "premium": ladder(max=100.0),
            "primary": ladder(max=80.0),
            "reliable": {"max": {"index": 50.0, "in": 1.03, "out": 1.03}},
        }
        gaps = []
        with mock.patch("auto_router_pool.assign.optimize.choose_pool",
                        return_value=None):
            with self.assertRaisesRegex(
                RuntimeError, "role_assignment_no_solution"
            ):
                assign.roles(roster, gaps=gaps)
        diagnostics = gaps[-1]["quality_diagnostics"]
        self.assertEqual(set(diagnostics), {"premium", "primary", "runner_up", "budget"})
        self.assertTrue(all(receipt["status"] == "feasible" for receipt in diagnostics.values()))


class SolverAvailabilityTest(unittest.TestCase):
    def test_apply_stops_before_gateway_access_without_assignment_solver(self):
        with TemporaryDirectory() as home:
            settings = cli.Settings(home=Path(home), key="test")
            client = mock.Mock()
            client.get.side_effect = AssertionError("assignment touched the gateway")
            with mock.patch.object(cli.Settings, "from_env", return_value=settings), \
                    mock.patch.object(cli, "Client", return_value=client), \
                    mock.patch("auto_router_pool.optimize._solver", return_value=None), \
                    redirect_stdout(io.StringIO()) as out:
                self.assertEqual(cli.run(cli.parse_args(["--apply"])), 1)
            self.assertEqual(json.loads(out.getvalue())["error"],
                             "role_assignment_solver_unavailable")
            self.assertEqual(client.mock_calls, [])
            self.assertFalse((Path(home) / "auto-pool-state.json").exists())


if __name__ == "__main__":
    unittest.main()
