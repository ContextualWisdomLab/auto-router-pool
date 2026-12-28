"""Policy loading, validation, and the guard that keeps thresholds out of code."""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from auto_router_pool import policy
from auto_router_pool.policy import Policy, PolicyError

SRC = Path(__file__).resolve().parents[1] / "src" / "auto_router_pool"
PLANNERS = ("assign", "tiers", "optimize", "limits")


class PolicyValidationTest(unittest.TestCase):
    def test_defaults_are_valid_and_reported(self):
        values = Policy().as_dict()
        self.assertEqual(values["capacity_windows_seconds"], [60, 120, 300])
        self.assertEqual(values["tier_min_units"], 2)
        self.assertEqual(values["tier_min_members"], 2)
        self.assertEqual(values["capacity_headroom"], 1.0)

    def test_every_invalid_field_is_named(self):
        cases = {
            "capacity_windows_seconds": [(), (0,), (60, "x"), (True,)],
            "capacity_bucket_seconds": [0, -1, 1.5, True],
            "tier_min_units": [0],
            "tier_min_members": [0],
            "min_tiers": [0, 1],
            "min_tier_definitions": [0, 1],
            "max_tiers": [9],
            "capacity_min_minutes": [-1, 2.0],
            "capacity_min_turns": [-1],
            "exploration_report_candidates": [-1, False],
            "capacity_headroom": [0, 0.0, 1.5, -0.1, "1", True],
        }
        for name, values in cases.items():
            for value in values:
                with self.subTest(name=name, value=value):
                    with self.assertRaises(PolicyError) as caught:
                        Policy(**{name: value})
                    self.assertIn(name, str(caught.exception))

    def test_windows_must_strictly_increase(self):
        for windows in ((120, 60), (60, 60)):
            with self.subTest(windows=windows):
                with self.assertRaisesRegex(PolicyError, "strictly increasing"):
                    Policy(capacity_windows_seconds=windows)

    def test_tier_count_range_must_be_ordered(self):
        with self.assertRaisesRegex(PolicyError, "max_tiers"):
            Policy(min_tiers=5, max_tiers=4)

    def test_engine_bounds_may_be_tightened_not_loosened(self):
        tight = Policy(min_tiers=3, max_tiers=6, min_tier_definitions=3)
        self.assertEqual((tight.min_tiers, tight.max_tiers), (3, 6))
        with self.assertRaisesRegex(PolicyError, "min_tier_definitions must be >= 2"):
            Policy(min_tier_definitions=1)
        with self.assertRaisesRegex(PolicyError, "max_tiers must be <= 8"):
            Policy(max_tiers=9)

    def test_headroom_is_stored_as_a_float(self):
        self.assertIsInstance(Policy(capacity_headroom=1).capacity_headroom, float)

    def test_zero_gates_are_allowed(self):
        found = Policy(capacity_min_minutes=0, capacity_min_turns=0,
                       exploration_report_candidates=0)
        self.assertEqual(found.capacity_min_turns, 0)


class PolicyMappingTest(unittest.TestCase):
    def test_unknown_keys_are_refused_by_name(self):
        with self.assertRaisesRegex(PolicyError, "unknown policy keys: band,tolerance"):
            policy.from_mapping({"tolerance": 1, "band": 2})

    def test_windows_list_becomes_a_tuple(self):
        found = policy.from_mapping({"capacity_windows_seconds": [30, 90]})
        self.assertEqual(found.capacity_windows_seconds, (30, 90))

    def test_windows_must_be_a_list(self):
        with self.assertRaisesRegex(PolicyError, "must be a list"):
            policy.from_mapping({"capacity_windows_seconds": 60})

    def test_empty_mapping_is_the_default(self):
        self.assertEqual(policy.from_mapping(None), Policy())


class PolicyLoadTest(unittest.TestCase):
    def write(self, folder: str, payload) -> str:
        path = Path(folder) / "policy.json"
        path.write_text(
            payload if isinstance(payload, str) else json.dumps(payload),
            encoding="utf-8",
        )
        return str(path)

    def test_no_source_is_the_default(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(policy.ENV, None)
            self.assertEqual(policy.load(), Policy())

    def test_explicit_path_overrides(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.write(folder, {"tier_min_members": 3})
            self.assertEqual(policy.load(path).tier_min_members, 3)

    def test_environment_names_the_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.write(folder, {"capacity_headroom": 0.8})
            with mock.patch.dict(os.environ, {policy.ENV: path}):
                self.assertEqual(policy.load().capacity_headroom, 0.8)

    def test_unreadable_or_malformed_file_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(PolicyError, "unreadable"):
                policy.load(str(Path(folder) / "missing.json"))
            with self.assertRaisesRegex(PolicyError, "unreadable"):
                policy.load(self.write(folder, "{not json"))
            with self.assertRaisesRegex(PolicyError, "JSON object"):
                policy.load(self.write(folder, [1, 2]))

    def test_invalid_value_in_file_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(PolicyError, "tier_min_units"):
                policy.load(self.write(folder, {"tier_min_units": 0}))

    def test_deeply_nested_policy_fails_cleanly_at_loader_and_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            # Python 3.14's iterative decoder can parse 3,000 levels; 100,000
            # reliably exercises its recursion/stack-limit error as well as 3.13.
            path = self.write(folder, '[' * 100000 + '0' + ']' * 100000)
            with self.assertRaisesRegex(PolicyError, 'policy file unreadable'):
                policy.load(path)
            result = subprocess.run(
                [sys.executable, '-m', 'auto_router_pool.cli', '--env-file', os.devnull],
                env={'PYTHONPATH': str(SRC.parent), policy.ENV: path},
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(json.loads(result.stdout)['error'], 'policy_unloaded')
            self.assertNotIn('Traceback', result.stderr)

    def test_huge_numeric_headroom_fails_cleanly_at_loader_and_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            # 10**400 is permitted by JSON's digit guard but overflows float().
            with self.assertRaisesRegex(PolicyError, 'capacity_headroom'):
                Policy(capacity_headroom=10**400)
            path = self.write(folder, {'capacity_headroom': 10**400})
            with self.assertRaisesRegex(PolicyError, 'capacity_headroom'):
                policy.load(path)
            result = subprocess.run(
                [sys.executable, '-m', 'auto_router_pool.cli', '--env-file', os.devnull],
                env={'PYTHONPATH': str(SRC.parent), policy.ENV: path},
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(json.loads(result.stdout)['error'], 'policy_unloaded')
            self.assertNotIn('Traceback', result.stderr)

    def test_bad_process_policy_is_a_cli_error_not_an_import_traceback(self):
        with tempfile.TemporaryDirectory() as folder:
            for source in (str(Path(folder) / "missing.json"),
                           self.write(folder, {"tier_min_members": 0})):
                with self.subTest(source=source):
                    result = subprocess.run(
                        [sys.executable, "-m", "auto_router_pool.cli", "--env-file", os.devnull],
                        env={"PYTHONPATH": str(SRC.parent), policy.ENV: source},
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertEqual(json.loads(result.stdout)["error"], "policy_unloaded")
                    self.assertNotIn("Traceback", result.stderr)


# Literals a planner may compare against: binary-variable rounding and the
# scipy MILP status code for "infeasible". Neither is a quality threshold.
ALLOWED_COMPARISONS = {
    ("assign", "schedule", "result.x[position] > 0.5"),
    ("optimize", "choose_pool", "result.x[position] > 0.5"),
    ("optimize", "relax_membership", "solution[index] > 0.5"),
    ("optimize", "quality_conflict", "initial != 2"),
    ("optimize", "quality_conflict", "outcome == 2"),
}
# A unit, not a threshold: the effort multiplier of the reference rung.
ALLOWED_MODULE_CONSTANTS = {("assign", "REASONING_BASELINE")}
THRESHOLD_ARGS = {"band", "tolerance", "slack", "limit", "want", "spread"}


def _literal(node) -> float | None:
    """The numeric value of a literal node (signed or not), else ``None``."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = _literal(node.operand)
        if inner is None:
            return None
        return -inner if isinstance(node.op, ast.USub) else inner
    if (isinstance(node, ast.Constant) and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)):
        return float(node.value)
    return None


def _module_assignments(tree):
    """Descend through module control flow, not function or class bodies."""
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            yield node
        else:
            yield from _module_assignments(node)


class NoWrittenDownBandTest(unittest.TestCase):
    """Bands and thresholds are measured or loaded from policy, never literals."""

    def trees(self):
        for module in PLANNERS:
            path = SRC / f"{module}.py"
            yield module, ast.parse(path.read_text(encoding="utf-8"))

    def test_no_module_level_numeric_threshold(self):
        found = []
        for module, tree in self.trees():
            for node in _module_assignments(tree):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if all(isinstance(t, ast.Name) and (module, t.id) in ALLOWED_MODULE_CONSTANTS
                       for t in targets):
                    continue
                # A dict keyed by ordinals (``optimize.ROLES``) is a lookup
                # table, not a threshold; only its values are inspected.
                value = node.value
                inspected = value.values if isinstance(value, ast.Dict) else [value]
                if any(_literal(item) is not None
                       for part in inspected for item in ast.walk(part)):
                    found.append(f"{module}:{node.lineno}:{ast.unparse(node)[:80]}")
        self.assertEqual(found, [])

    def test_no_numeric_literal_passed_as_a_band(self):
        found = []
        for module, tree in self.trees():
            for node in ast.walk(tree):
                if isinstance(node, ast.keyword) and node.arg in THRESHOLD_ARGS:
                    value = _literal(node.value)
                    if value not in (None, 0.0):
                        found.append(f"{module}:{node.lineno}:{node.arg}={value}")
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    args = node.args.posonlyargs + node.args.args
                    positional = args[len(args) - len(node.args.defaults):]
                    pairs = list(zip(positional, node.args.defaults)) + [
                        (arg, default) for arg, default in
                        zip(node.args.kwonlyargs, node.args.kw_defaults) if default is not None
                    ]
                    for arg, default in pairs:
                        value = _literal(default)
                        if arg.arg in THRESHOLD_ARGS and value not in (None, 0.0, 1.0):
                            found.append(f"{module}:{node.name}:{arg.arg}={value}")
        self.assertEqual(found, [])

    def test_guard_rejects_positional_only_band_and_nested_module_threshold(self):
        self.assertIn("limits", PLANNERS)
        for source, check in (
            ("def f(band=-0.5, /, other=1): pass", self.test_no_numeric_literal_passed_as_a_band),
            ("if enabled: fallback_limit = 3", self.test_no_module_level_numeric_threshold),
            ("band: float = 0.3", self.test_no_module_level_numeric_threshold),
        ):
            with self.subTest(source=source), mock.patch.object(
                self, "trees", return_value=[("limits", ast.parse(source))],
            ), self.assertRaisesRegex(AssertionError, "limits:"):
                check()

    def test_status_threshold_allowlist_is_module_and_function_scoped(self):
        source = "def unrelated(outcome):\n    return outcome == 2"
        for module in ("limits", "optimize"):
            with self.subTest(module=module), mock.patch.object(
                self, "trees", return_value=[(module, ast.parse(source))],
            ), self.assertRaisesRegex(AssertionError, f"{module}:"):
                self.test_no_comparison_against_a_written_down_threshold()

    def test_signed_literals_are_literals(self):
        self.assertEqual(_literal(ast.parse("-3", mode="eval").body), -3.0)
        self.assertEqual(_literal(ast.parse("+2.5", mode="eval").body), 2.5)
        self.assertIsNone(_literal(ast.parse("-x", mode="eval").body))
        self.assertIsNone(_literal(ast.parse("not 3", mode="eval").body))

    def test_no_comparison_against_a_written_down_threshold(self):
        found = []
        for module, tree in self.trees():
            parents = {child: parent for parent in ast.walk(tree)
                       for child in ast.iter_child_nodes(parent)}
            for node in ast.walk(tree):
                if not isinstance(node, ast.Compare):
                    continue
                sides = [node.left, *node.comparators]
                if all(_literal(side) in (None, 0.0, 1.0) for side in sides):
                    continue
                parent = parents.get(node)
                while parent is not None and not isinstance(
                    parent, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                ):
                    parent = parents.get(parent)
                scope = parent.name if parent is not None else None
                text = ast.unparse(node)
                if (module, scope, text) not in ALLOWED_COMPARISONS:
                    found.append(f"{module}:{node.lineno}:{text}")
        self.assertEqual(found, [])

    def test_planner_thresholds_come_from_the_policy(self):
        from auto_router_pool import limits, tiers

        current = policy.CURRENT
        self.assertEqual(tiers.MIN_TIERS, current.min_tiers)
        self.assertEqual(tiers.MAX_TIERS, current.max_tiers)
        self.assertEqual(tiers.MIN_TIER_DEFINITIONS, current.min_tier_definitions)
        self.assertEqual(
            tiers.MAX_EXPLORATION_REPORT_CANDIDATES,
            current.exploration_report_candidates,
        )
        self.assertEqual(limits.MIN_TURNS, current.capacity_min_turns)
        self.assertEqual(limits.MIN_MINUTES, current.capacity_min_minutes)
        self.assertEqual(limits.WINDOW_SECONDS, current.capacity_bucket_seconds)
        self.assertEqual(limits._windows(), current.capacity_windows_seconds)


if __name__ == "__main__":
    unittest.main()
