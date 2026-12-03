import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from auto_router_pool import assign, cli, optimize


def ladder(**rungs):
    return {name: {"index": index, "in": 1, "out": 1} for name, index in rungs.items()}


class RoleLibraryTest(unittest.TestCase):
    def test_solver_unavailable_refuses_unverified_role_assignment(self):
        # The legacy rule chose "reliable" (50) for primary below its floor (78).
        roster = {
            "premium": ladder(max=100.0),
            "primary": ladder(max=80.0),
            "reliable": {"max": {"index": 50.0, "in": 1.03, "out": 1.03}},
        }
        rates = {
            "premium": {"rate": 0.999, "samples": 40},
            "primary": {"rate": 0.92, "samples": 40},
            "reliable": {"rate": 0.99, "samples": 40},
        }
        with mock.patch("auto_router_pool.optimize._solver", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "role_assignment_solver_unavailable"):
                assign.roles(roster, rates=rates)


    def test_unsuccessful_primary_solver_does_not_activate_legacy_choice(self):
        roster = {
            "premium": ladder(max=100.0),
            "primary": ladder(max=80.0),
            "reliable": {"max": {"index": 50.0, "in": 1.03, "out": 1.03}},
        }
        rates = {
            "premium": {"rate": 0.999, "samples": 40},
            "primary": {"rate": 0.92, "samples": 40},
            "reliable": {"rate": 0.99, "samples": 40},
        }
        real_solver = optimize._solver()
        milp, bounds, constraint = real_solver

        def fail_primary(*args, **kwargs):
            if 78.0 in kwargs["constraints"].lb:
                return mock.Mock(success=False)
            return milp(*args, **kwargs)

        with mock.patch.object(optimize, "_solver", return_value=(fail_primary, bounds, constraint)):
            with self.assertRaisesRegex(RuntimeError, "role_assignment_no_solution:primary"):
                assign.roles(roster, rates=rates)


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
