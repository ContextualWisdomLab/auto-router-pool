import ast
import tempfile
import unittest
from pathlib import Path

from auto_router_pool import policy


ROOT = Path(__file__).resolve().parents[1]
PLANNER_MODULES = (
    ROOT / "src/auto_router_pool/assign.py",
    ROOT / "src/auto_router_pool/tiers.py",
    ROOT / "src/auto_router_pool/limits.py",
)


class PolicyTest(unittest.TestCase):
    def test_defaults_and_overrides_are_reportable(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "policy.json"
            source.write_text('{"tier_min_members": 3, "capacity_headroom": 0.8}')
            loaded = policy.load(source)
        self.assertEqual(loaded.tier_min_members, 3)
        self.assertEqual(loaded.capacity_headroom, 0.8)
        self.assertEqual(loaded.as_dict()["capacity_windows_seconds"], [60, 120, 300])

    def test_invalid_policy_names_the_field(self):
        with self.assertRaisesRegex(policy.PolicyError, "capacity_headroom"):
            policy.from_mapping({"capacity_headroom": 1.1})
        with self.assertRaisesRegex(policy.PolicyError, "unknown policy keys"):
            policy.from_mapping({"score_band": 3.0})

    def test_planner_has_no_numeric_band_or_tier_cutpoint_constants(self):
        """Score bands/cuts must come from measured rosters, never literals."""
        forbidden_names = {
            "BAND", "SCORE_BAND", "BAND_WIDTH", "TIER_BOUNDARY",
            "TIER_CUTPOINT", "QUALITY_THRESHOLD", "SCORE_THRESHOLD",
        }
        found = []
        for path in PLANNER_MODULES:
            tree = ast.parse(path.read_text(), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                    continue
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                value = node.value
                for target in targets:
                    if (
                        isinstance(target, ast.Name)
                        and target.id in forbidden_names
                        and isinstance(value, ast.Constant)
                        and isinstance(value.value, (int, float))
                    ):
                        found.append(f"{path.name}:{target.id}={value.value}")
        self.assertEqual(found, [])
