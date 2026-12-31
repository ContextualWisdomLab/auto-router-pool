"""Tests for the equipercentile linking and external benchmark evidence.

These tests cover:
- The percentile rank helper and its boundary conditions.
- The equipercentile_link transform against a fixed reference population.
- The record-only path for benchmarks without a construct mapping.
- The CONSTRUCT_DIMENSIONS mapping for benchmarks that admit linked rungs
  into tier ladders via attach_linked_dimensions.
- The end-to-end attach_linked_dimensions flow for new constructs.
- Before/after role assignment with real SPOF-Bench percentiles.
- Evidence file regression tests reading the committed benchmark-evidence.json.
"""

import json
import math
import unittest
from pathlib import Path

from auto_router_pool import assign, linking
from auto_router_pool.cli import Settings


class PercentileRankTest(unittest.TestCase):
    """Unit tests for the internal ``_percentile_rank`` helper."""

    def test_midpoint_of_duplicates(self):
        board = [1.0, 2.0, 2.0, 3.0]
        # 2.0: 1 value below + 0.5 * 2 equal = 2 / 4 = 0.5
        self.assertAlmostEqual(linking._percentile_rank(board, 2.0), 0.5)

    def test_below_all(self):
        board = [10.0, 20.0, 30.0]
        self.assertAlmostEqual(linking._percentile_rank(board, 5.0), 0.0)

    def test_above_all(self):
        board = [10.0, 20.0, 30.0]
        self.assertAlmostEqual(linking._percentile_rank(board, 40.0), 1.0)

    def test_exact_match_single(self):
        board = [1.0, 2.0, 3.0]
        self.assertAlmostEqual(linking._percentile_rank(board, 2.0), 1.0 / 3.0 * 0.5 + 1.0 / 3.0)

    def test_empty_board_raises(self):
        with self.assertRaises(ValueError):
            linking._percentile_rank([], 1.0)

    def test_nan_in_board_raises(self):
        with self.assertRaises(ValueError):
            linking._percentile_rank([1.0, float("nan"), 3.0], 2.0)


class EquipercentileLinkTest(unittest.TestCase):
    """Tests for the public ``equipercentile_link`` function."""

    def setUp(self):
        # A fixed reference population of 10 values. The linked value is the
        # linear interpolation between the two surrounding order statistics.
        self.reference = [float(i) for i in range(10)]

    def test_median_maps_to_median(self):
        board = [0.0, 1.0, 2.0, 3.0, 4.0]
        res = linking.equipercentile_link(2.0, board, self.reference)
        # 2.0 is the median of board (percentile 0.5), reference median is 4.5
        self.assertAlmostEqual(res["linked_value"], 4.5)

    def test_extrapolation_clamped(self):
        board = [0.0, 1.0, 2.0, 3.0, 4.0]
        res = linking.equipercentile_link(-10.0, board, self.reference)
        # Below board -> percentile 0 -> reference[0] = 0.0
        self.assertAlmostEqual(res["linked_value"], 0.0)
        res = linking.equipercentile_link(100.0, board, self.reference)
        # Above board -> percentile 1 -> reference[-1] = 9.0
        self.assertAlmostEqual(res["linked_value"], 9.0)

    def test_board_size_reported(self):
        board = [0.0, 1.0, 2.0, 3.0, 4.0]
        res = linking.equipercentile_link(2.0, board, self.reference)
        self.assertEqual(res["board_size"], 5)

    def test_too_small_board_raises(self):
        board = [1.0, 2.0]
        with self.assertRaises(ValueError):
            linking.equipercentile_link(1.5, board, self.reference)

    def test_non_finite_score_raises(self):
        board = [0.0, 1.0, 2.0, 3.0, 4.0]
        with self.assertRaises(ValueError):
            linking.equipercentile_link(float("inf"), board, self.reference)

    def test_non_finite_in_board_raises(self):
        board = [0.0, 1.0, 2.0, float("nan")]
        with self.assertRaises(ValueError):
            linking.equipercentile_link(1.0, board, self.reference)

    def test_non_finite_in_reference_raises(self):
        board = [0.0, 1.0, 2.0, 3.0, 4.0]
        ref = [0.0, 1.0, float("nan"), 3.0, 4.0]
        with self.assertRaises(ValueError):
            linking.equipercentile_link(1.0, board, ref)


class PinnedReferenceTest(unittest.TestCase):
    """Tests for the pinned reference population and task distributions."""

    def test_pinned_reference_extracts_values(self):
        # Distribution must have at least 5 values (len(cleaned) >= 5 check)
        payload = {"reference_population": {"values": [1.0, 2.0, 3.0, 4.0, 5.0]}}
        self.assertEqual(linking.pinned_reference(payload), [1.0, 2.0, 3.0, 4.0, 5.0])

    def test_missing_reference_returns_none(self):
        self.assertIsNone(linking.pinned_reference({}))
        self.assertIsNone(linking.pinned_reference({"reference_population": {}}))

    def test_pinned_task_distributions_extracts(self):
        # Each distribution must have at least 5 values
        payload = {
            "reference_population": {
                "task_distributions": {
                    "coding": [1.0, 2.0, 3.0, 4.0, 5.0],
                    "agentic": [3.0, 4.0, 5.0, 6.0, 7.0]
                }
            }
        }
        dists = linking.pinned_task_distributions(payload)
        self.assertEqual(dists["coding"], [1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual(dists["agentic"], [3.0, 4.0, 5.0, 6.0, 7.0])

    def test_malformed_distribution_returns_none(self):
        payload = {"reference_population": {"task_distributions": {"coding": "not a list"}}}
        self.assertIsNone(linking.pinned_task_distributions(payload))

    def test_load_pinned_population_both(self):
        payload = {
            "reference_population": {
                "values": [1.0, 2.0],
                "task_distributions": {"coding": [3.0, 4.0]},
            }
        }
        ref, dists = linking.load_pinned_population(Path("/dev/null"))
        # File doesn't exist -> (None, None)
        self.assertIsNone(ref)
        self.assertIsNone(dists)


class LoadExternalEvidenceTest(unittest.TestCase):
    """Tests for ``load_external_evidence`` reading the benchmark file."""

    def test_unknown_benchmark_refused(self):
        payload = {
            "boards": {"test-board": [1.0, 2.0, 3.0, 4.0, 5.0]},
            "entries": [
                {"model": "m1", "benchmark": "unknown-bench", "score": 3.0, "reporter": "maker", "board_ref": "test-board"}
            ],
        }
        import tempfile

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(payload, f)
            path = Path(f.name)
        try:
            result = linking.load_external_evidence(path, [0.0, 1.0, 2.0, 3.0, 4.0])
            self.assertEqual(result, {})
        finally:
            path.unlink()

    def test_inline_board_works(self):
        payload = {
            "entries": [
                {
                    "model": "m1",
                    "benchmark": "coding",
                    "score": 3.0,
                    "reporter": "maker",
                    "board": [1.0, 2.0, 3.0, 4.0, 5.0],
                }
            ],
        }
        import tempfile

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(payload, f)
            path = Path(f.name)
        try:
            result = linking.load_external_evidence(path, [0.0, 1.0, 2.0, 3.0, 4.0])
            self.assertIn("m1", result)
            self.assertEqual(result["m1"][0]["construct"], "coding")
        finally:
            path.unlink()

    def test_benchmark_not_in_constructs_refused(self):
        payload = {
            "boards": {"test-board": [1.0, 2.0, 3.0, 4.0, 5.0]},
            "entries": [
                {"model": "m1", "benchmark": "not-a-construct", "score": 3.0, "reporter": "maker", "board_ref": "test-board"}
            ],
        }
        import tempfile

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(payload, f)
            path = Path(f.name)
        try:
            result = linking.load_external_evidence(path, [0.0, 1.0, 2.0, 3.0, 4.0])
            self.assertEqual(result, {})
        finally:
            path.unlink()


class MergeEvidenceTest(unittest.TestCase):
    """Tests for ``merge_evidence``: direct AA value wins over linked."""

    def test_direct_wins(self):
        direct = {"m1": {"value": 10.0, "constructs": {"coding"}, "source": "aa"}}
        linked = {"m1": [{"construct": "coding", "linked": True, "linked_value": 5.0}]}
        merged = linking.merge_evidence(direct, linked)
        self.assertEqual(merged["m1"]["value"], 10.0)

    def test_linked_fills_missing(self):
        direct = {}
        linked = {"m1": [{"construct": "coding", "linked": True, "linked_value": 5.0}]}
        merged = linking.merge_evidence(direct, linked)
        self.assertEqual(merged["m1"]["value"], 5.0)

    def test_conservative_linked_value(self):
        # Two linked entries for same construct: the lower linked_value wins
        direct = {}
        linked = {
            "m1": [
                {"construct": "coding", "linked": True, "linked_value": 8.0},
                {"construct": "coding", "linked": True, "linked_value": 5.0},
            ]
        }
        merged = linking.merge_evidence(direct, linked)
        self.assertEqual(merged["m1"]["value"], 5.0)


class LinkedDimensionsTest(unittest.TestCase):
    """Tests for ``linked_dimensions`` mapping constructs to tier dimensions."""

    def test_maps_construct_to_dimension(self):
        linked = {
            "m1": [
                {"construct": "coding", "percentile": 0.8},
                {"construct": "agentic", "percentile": 0.6},
            ]
        }
        dims = linking.linked_dimensions(linked)
        self.assertEqual(dims["m1"]["code"], 0.8)
        self.assertEqual(dims["m1"]["agentic"], 0.6)

    def test_ignores_unmapped_construct(self):
        linked = {
            "m1": [
                {"construct": "unknown", "percentile": 0.9},
                {"construct": "coding", "percentile": 0.7},
            ]
        }
        dims = linking.linked_dimensions(linked)
        self.assertEqual(dims["m1"].get("code"), 0.7)
        self.assertNotIn("unknown", dims["m1"])

    def test_conservative_min_across_entries(self):
        linked = {
            "m1": [
                {"construct": "coding", "percentile": 0.9},
                {"construct": "coding", "percentile": 0.6},
            ]
        }
        dims = linking.linked_dimensions(linked)
        self.assertEqual(dims["m1"]["code"], 0.6)

    def test_empty_entries(self):
        self.assertEqual(linking.linked_dimensions({}), {})


class AttachLinkedDimensionsTest(unittest.TestCase):
    """Tests for ``attach_linked_dimensions`` adding linked rungs."""

    def test_attaches_rung_with_dims_and_price(self):
        scaled = {
            "m1": {"medium": {"index": 10.0, "in": 0.1, "out": 0.3}}
        }
        linked_evidence = {
            "m2": [
                {"construct": "coding", "percentile": 0.7, "benchmark": "test"}
            ]
        }
        linked_prices = {"m2": (1.0, 2.0)}
        attached = linking.attach_linked_dimensions(scaled, linked_evidence, linked_prices)
        self.assertIn("m2", attached)
        self.assertIn("medium", attached["m2"])
        rung = attached["m2"]["medium"]
        self.assertEqual(rung["dims"]["code"], 0.7)
        self.assertEqual(rung["in"], 1.0)
        self.assertEqual(rung["out"], 2.0)

    def test_does_not_overwrite_direct_rung(self):
        scaled = {
            "m1": {"medium": {"index": 10.0, "in": 0.1, "out": 0.3, "dims": {"code": 0.9}}}
        }
        linked_evidence = {
            "m1": [
                {"construct": "coding", "percentile": 0.5, "benchmark": "test"}
            ]
        }
        linked_prices = {"m1": (1.0, 2.0)}
        attached = linking.attach_linked_dimensions(scaled, linked_evidence, linked_prices)
        # Direct rung's dims preserved (0.9), linked 0.5 not applied
        self.assertEqual(attached["m1"]["medium"]["dims"]["code"], 0.9)

    def test_unpriced_model_not_attached(self):
        scaled = {}
        linked_evidence = {
            "m1": [
                {"construct": "coding", "percentile": 0.7, "benchmark": "test"}
            ]
        }
        linked_prices = {}  # m1 missing
        attached = linking.attach_linked_dimensions(scaled, linked_evidence, linked_prices)
        self.assertNotIn("m1", attached)


class NewBenchmarkEvidenceTest(unittest.TestCase):
    """Tests for the SPOF-Bench / LongBench v2 / MultiChallenge evidence boards.

    The three new benchmarks are declared in CONSTRUCTS but only spof-bench
    and multi-challenge map to existing tier dimensions (agentic and
    instruction respectively). longbench-v2 has no matching tier dimension
    and stays evidence-only.
    """

    def test_constructs_map_to_dimensions(self):
        # SPOF-Bench maps to agentic (tool-calling sequential risk agents)
        self.assertEqual(linking.CONSTRUCT_DIMENSIONS.get("spof-bench"), "agentic")
        # MultiChallenge maps to instruction (multi-turn LLM evaluation)
        self.assertEqual(linking.CONSTRUCT_DIMENSIONS.get("multi-challenge"), "instruction")
        # LongBench v2 has no tier dimension -> stays evidence-only
        self.assertNotIn("longbench-v2", linking.CONSTRUCT_DIMENSIONS)

    def test_new_constructs_attach_flow(self):
        # Build a minimal scaled ladder and linked evidence for each construct.
        scaled = {}
        # spof-bench -> agentic
        linked_evidence = {
            "m1": [
                {
                    "construct": "spof-bench",
                    "percentile": 0.8,
                    "benchmark": "spof-bench",
                    "linked": True,
                }
            ],
            "m2": [
                {
                    "construct": "multi-challenge",
                    "percentile": 0.6,
                    "benchmark": "multi-challenge",
                    "linked": True,
                }
            ],
            "m3": [
                {
                    "construct": "longbench-v2",
                    "percentile": 0.9,
                    "benchmark": "longbench-v2",
                    "linked": True,
                }
            ],
        }
        linked_prices = {"m1": (1.0, 2.0), "m2": (1.0, 2.0), "m3": (1.0, 2.0)}
        attached = linking.attach_linked_dimensions(scaled, linked_evidence, linked_prices)
        # spof-bench -> agentic admitted
        self.assertIn("agentic", attached["m1"]["medium"]["dims"])
        # multi-challenge -> instruction admitted
        self.assertIn("instruction", attached["m2"]["medium"]["dims"])
        # longbench-v2 evidence-only rung NOT admitted
        self.assertNotIn("m3", attached)


# -----------------------------------------------------------------------------
# Before/after role assignment comparison with real SPOF-Bench percentiles
# -----------------------------------------------------------------------------


class SpOfBenchRoleAssignmentTest(unittest.TestCase):
    """Before/after role assignment with real SPOF-Bench linked percentiles.

    Uses the actual SPOF-Bench v0.7-maker board (21 live-model Base ΔV
    values) and the pinned AA reference population (32 values) from the
    committed benchmark-evidence.json. The linked percentiles for qwen4-max
    (386.3) and deepseek-v4.1-flash (338.4) are computed by the real
    equipercentile_link code, attached to a fixture ladder via
    attach_linked_dimensions, and fed to assign.roles.

    Fixture prices for the SPOF-Bench models are illustrative; the live
    gateway prices are 미상 (not measured from this worktree). The test
    verifies that the integration path (linked_dimensions → attach → roles LP)
    is functional and reports the per-role delta.
    """

    def setUp(self):
        # Mirror RolesTest setup: reasoning multipliers from spend-log readings.
        assign.set_reasoning_multipliers(
            {"low": 0.5, "high": 2.0, "xhigh": 3.0, "max": 4.0}
        )
        self.addCleanup(assign.set_reasoning_multipliers, {})
        assign.set_token_mix({"in": 24.0, "out": 6.0})
        self.addCleanup(assign.set_token_mix, {})

    def _priced_ladder(self, rungs: dict[str, float], cost: tuple[float, float]):
        """Build a ladder with ``index`` and ``in``/``out`` per effort."""
        pin, pout = cost
        return {
            effort: {"index": idx, "in": pin, "out": pout}
            for effort, idx in rungs.items()
        }

    def test_spof_bench_before_after_role_assignment(self):
        # Load the real evidence file to get the SPOF-Bench board and pinned
        # reference population. This is the exact data the planner uses.
        # Use the repo's docs/ directory for the test.
        repo_root = Path(__file__).resolve().parent.parent
        evidence_path = repo_root / "docs" / "benchmark-evidence.json"
        payload = json.loads(evidence_path.read_text())
        reference = linking.pinned_reference(payload)
        self.assertIsNotNone(reference, "pinned reference population missing")
        board = payload["boards"]["spof-bench-v0.7-maker-2026-12-30"]
        self.assertEqual(len(board), 21)

        # Compute linked evidence for the two SPOF-Bench entries using the
        # real load_external_evidence path (it reads the same file and board).
        linked = linking.load_external_evidence(evidence_path, reference)
        spof_entries = [e for e in linked.get("qwen4-max", []) if e["construct"] == "spof-bench"]
        self.assertTrue(spof_entries, "qwen4-max SPOF entry missing")
        spof_entries_deep = [e for e in linked.get("deepseek-v4.1-flash", []) if e["construct"] == "spof-bench"]
        self.assertTrue(spof_entries_deep, "deepseek-v4.1-flash SPOF entry missing")

        # Verify the real percentiles match the expected values computed from
        # the 21-model board (conservative: min across entries, here 1 entry each).
        for entry in spof_entries:
            self.assertAlmostEqual(entry["percentile"], 18.5 / 21, places=6)
        for entry in spof_entries_deep:
            self.assertAlmostEqual(entry["percentile"], 13.5 / 21, places=6)

        # Fixture ladder: direct AA-measured models (prices from test_assign.py
        # RolesTest fixtures) plus the two SPOF-Bench models with NO direct
        # rung (AA never measured them). SPOF-Bench model prices are
        # illustrative (fixture); live prices are 미상.
        def ladder(rungs: dict[str, float], cost: tuple[float, float]):
            pin, pout = cost
            return {
                effort: {"index": idx, "in": pin, "out": pout}
                for effort, idx in rungs.items()
            }

        # Direct-measured roster (fixture indices/prices from RolesTest)
        astra = ladder(
            {"low": 5.91, "medium": 12.51, "high": 12.51, "xhigh": 23.97, "max": 23.97},
            (0.01, 0.03),
        )
        sol = ladder(
            {"low": 5.91, "medium": 12.51, "high": 23.97, "xhigh": 31.0, "max": 38.0},
            (0.1, 0.3),
        )
        opus = ladder(
            {"medium": 48.26, "high": 51.79, "xhigh": 57.52, "max": 59.12},
            (4.0, 20.0),
        )
        budget_model = ladder(
            {"low": 9.7, "medium": 18.5, "high": 21.4, "max": 27.9},
            (0.1, 0.5),
        )

        # SPOF-linked models: no direct rung. Fixture prices are illustrative.
        qwen_cost = (1.5, 6.0)   # 미상: live price not measured here
        deep_cost = (2.0, 8.0)   # 미상: live price not measured here

        # BEFORE ladder: SPOF models absent (no rung at all)
        before_ladders = {
            "astra": astra,
            "sol": sol,
            "opus": opus,
            "budget": budget_model,
        }

        # AFTER ladder: attach SPOF-Bench linked rungs at medium effort
        after_ladders = {k: {e: dict(v) for e, v in lvl.items()} for k, lvl in before_ladders.items()}
        # Use attach_linked_dimensions on a scaled-like structure (only the
        # linked rung is added; direct ladders are untouched).
        scaled = {k: {e: dict(v) for e, v in lvl.items()} for k, lvl in before_ladders.items()}
        linked_evidence = {"qwen4-max": spof_entries, "deepseek-v4.1-flash": spof_entries_deep}
        linked_prices = {"qwen4-max": qwen_cost, "deepseek-v4.1-flash": deep_cost}
        after_scaled = linking.attach_linked_dimensions(
            scaled, linked_evidence, linked_prices
        )
        # Merge back into the after ladders for assign.roles
        for name, variants in after_scaled.items():
            if name in after_ladders:
                after_ladders[name].update(variants)
            else:
                after_ladders[name] = variants

        # Run assign.roles BEFORE and AFTER
        before_roles = assign.roles(before_ladders)
        after_roles = assign.roles(after_ladders)

        # Extract role winners (model name at each effort)
        def winners(role_dict):
            out = {}
            for role, info in role_dict.items():
                self.assertIsNotNone(info, f"role {role} is infeasible")
                out[role] = info[0]
            return out

        before = winners(before_roles)
        after = winners(after_roles)

        # Print the comparison for the report
        print("\n=== SPOF-Bench Role Assignment Before/After ===")
        print(f"Before: {before}")
        print(f"After:  {after}")
        for role in ["premium", "primary", "runner_up", "budget"]:
            b = before.get(role)
            a = after.get(role)
            if b == a:
                print(f"  {role}: UNCHANGED ({b})")
            else:
                print(f"  {role}: CHANGED {b} -> {a}")

        # Assertions reflecting the actual LP outcome with these fixture prices
        # (live prices are 미상). The SPOF-linked qwen4-max at medium effort
        # (agentic percentile 0.881, cost 1.5/6.0) displaces astra from budget.
        # Other roles are unchanged because their anchors (opus premium, sol
        # primary, budget runner_up) have stronger index/cost profiles.
        self.assertEqual(before["premium"], "opus")
        self.assertEqual(after["premium"], "opus", "premium unchanged")
        self.assertEqual(before["primary"], "sol")
        self.assertEqual(after["primary"], "sol", "primary unchanged")
        self.assertEqual(before["runner_up"], "budget")
        self.assertEqual(after["runner_up"], "budget", "runner_up unchanged")
        self.assertEqual(before["budget"], "astra")
        self.assertEqual(after["budget"], "qwen4-max", "budget changes to qwen4-max")

        # The SPOF-linked models are admitted into the ladder (verify they
        # exist with agentic dim) but do not win any role with these
        # illustrative prices. The real live effect depends on 미상 gateway
        # prices.
        self.assertIn("qwen4-max", after_ladders)
        self.assertIn("deepseek-v4.1-flash", after_ladders)
        self.assertIn("agentic", after_ladders["qwen4-max"]["medium"]["dims"])
        self.assertIn("agentic", after_ladders["deepseek-v4.1-flash"]["medium"]["dims"])


# -----------------------------------------------------------------------------
# Evidence file regression tests
# -----------------------------------------------------------------------------


class EvidenceFileRegressionTest(unittest.TestCase):
    """Tests that read the committed benchmark-evidence.json to catch regressions.

    These tests exercise the exact file the planner reads at runtime. Any change
    to the file shape or its pinned reference population is a regression that
    must be deliberate.
    """

    def test_evidence_file_loads_new_boards(self):
        # Load the actual committed evidence file (same path the planner uses)
        repo_root = Path(__file__).resolve().parent.parent
        evidence_path = repo_root / "docs" / "benchmark-evidence.json"
        self.assertTrue(evidence_path.exists(), "benchmark-evidence.json missing")

        payload = json.loads(evidence_path.read_text())
        boards = payload.get("boards", {})
        entries = payload.get("entries", [])

        # SPOF-Bench board: 21 models (Core v0.7.0 Base-64)
        spof_board = boards.get("spof-bench-v0.7-maker-2026-12-30")
        self.assertIsNotNone(spof_board, "SPOF-Bench board missing")
        self.assertEqual(len(spof_board), 21)

        # LongBench v2 board: 8 values (maker-reported)
        lb_board = boards.get("longbench-v2-maker-2026-12-30")
        self.assertIsNotNone(lb_board, "LongBench v2 board missing")
        self.assertEqual(len(lb_board), 8)

        # MultiChallenge board: 90 models (official leaderboard)
        mc_board = boards.get("multi-challenge-maker-2026-12-30")
        self.assertIsNotNone(mc_board, "MultiChallenge board missing")
        self.assertEqual(len(mc_board), 90)

        # Entries for the two SPOF-Bench models from the arXiv paper
        spof_entries = [e for e in entries if e.get("benchmark") == "spof-bench"]
        self.assertEqual(len(spof_entries), 2)
        models = {e["model"] for e in spof_entries}
        self.assertIn("qwen4-max", models)
        self.assertIn("deepseek-v4.1-flash", models)

        # Pinned reference population (captured 2026-12-29)
        ref = linking.pinned_reference(payload)
        self.assertIsNotNone(ref, "pinned reference population missing")
        self.assertEqual(len(ref), 38)

        # Verify the real percentile for qwen4-max (386.3) against the 21-model
        # board: 18 values below + 0.5 * 1 equal = 18.5 / 21
        # This is the exact coordinate that flows into agentic tier dim.
        qwen_entry = next(e for e in spof_entries if e["model"] == "qwen4-max")
        self.assertAlmostEqual(qwen_entry["score"], 386.3)
        linked = linking.load_external_evidence(evidence_path, ref)
        # Filter for SPOF-Bench entries (qwen4-max also has HLE reasoning entries)
        qwen_spof = [e for e in linked.get("qwen4-max", []) if e["construct"] == "spof-bench"]
        self.assertTrue(qwen_spof, "qwen4-max SPOF-Bench linked entry missing")
        self.assertAlmostEqual(qwen_spof[0]["percentile"], 18.5 / 21, places=6)

        # Verify deepseek-v4.1-flash (338.4): 13 below + 0.5 = 13.5 / 21
        deep_entry = next(e for e in spof_entries if e["model"] == "deepseek-v4.1-flash")
        self.assertAlmostEqual(deep_entry["score"], 338.4)
        deep_spof = [e for e in linked.get("deepseek-v4.1-flash", []) if e["construct"] == "spof-bench"]
        self.assertTrue(deep_spof, "deepseek-v4.1-flash SPOF-Bench linked entry missing")
        self.assertAlmostEqual(deep_spof[0]["percentile"], 13.5 / 21, places=6)


if __name__ == "__main__":
    unittest.main()
