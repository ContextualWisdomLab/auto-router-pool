import json
import tempfile
import unittest
from pathlib import Path

from auto_router_pool import assign, linking


class EquipercentileTest(unittest.TestCase):
    def test_percentile_maps_onto_reference(self):
        board = [float(i) for i in range(0, 101, 10)]
        reference = [float(i) for i in range(0, 61, 6)]
        result = linking.equipercentile_link(50.0, board, reference)
        self.assertAlmostEqual(result["percentile"], 0.5)
        self.assertAlmostEqual(result["linked_value"], 30.0)
        self.assertEqual(result["board_size"], 11)

    def test_small_board_is_refused(self):
        with self.assertRaises(ValueError):
            linking.equipercentile_link(1.0, [1.0, 2.0], [1.0] * 10)

    def test_undeclared_construct_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evidence.json"
            path.write_text(json.dumps({"entries": [{
                "model": "x", "benchmark": "made-up-bench", "score": 1,
                "board": [1, 2, 3, 4, 5, 6],
            }]}))
            self.assertEqual(
                linking.load_external_evidence(path, [1.0] * 10), {})

    def test_conservative_link_wins_and_reporters_stay_distinct(self):
        board = [float(i) for i in range(0, 101, 10)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evidence.json"
            path.write_text(json.dumps({"entries": [
                {"model": "laguna-xs-2.1", "benchmark": "terminal-bench-2.0",
                 "score": 40, "reporter": "maker", "source": "maker",
                 "board": board},
                {"model": "laguna-xs-2.1", "benchmark": "terminal-bench-2.0",
                 "score": 20, "reporter": "third_party", "source": "kilo",
                 "board": board},
            ]}))
            linked = linking.load_external_evidence(
                path, [float(i) for i in range(0, 61, 6)])
        merged = linking.merge_evidence({}, linked)
        record = merged["laguna-xs-2.1"]
        self.assertEqual(record["constructs"], {"agentic"})
        self.assertEqual(
            {e["reporter"] for e in record["linked_entries"]},
            {"maker", "third_party"})
        self.assertLess(record["value"], 30.0)


class TerminalEvidenceTest(unittest.TestCase):
    def test_coding_agentic_only_model_is_not_terminal_eligible(self):
        evidence = {
            "laguna-xs-2.1": {"value": 27.56,
                              "constructs": {"coding", "agentic"}},
            "general": {"value": 40.0,
                        "constructs": {"instruction", "reasoning", "coding"}},
            "instruction-only": {"value": 40.0,
                                 "constructs": {"instruction"}},
        }
        self.assertEqual(linking.terminal_evidence(evidence),
                         {"general": 40.0})


class BoardReferenceTest(unittest.TestCase):
    def test_board_ref_resolves_and_unknown_ref_is_refused(self):
        board = [float(i) for i in range(0, 101, 10)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evidence.json"
            path.write_text(json.dumps({
                "boards": {"swe-vals": board},
                "entries": [
                    {"model": "x", "benchmark": "swe-bench-verified",
                     "score": 80, "reporter": "third_party",
                     "board_ref": "swe-vals"},
                    {"model": "y", "benchmark": "swe-bench-verified",
                     "score": 80, "reporter": "third_party",
                     "board_ref": "missing"},
                ]}))
            linked = linking.load_external_evidence(
                path, [float(i) for i in range(0, 61, 6)])
        self.assertEqual(sorted(linked), ["x"])
        self.assertAlmostEqual(linked["x"][0]["percentile"], 8.5 / 11)


class LinkedDimensionsTest(unittest.TestCase):
    def _linked(self):
        board = [float(i) for i in range(0, 101, 10)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evidence.json"
            path.write_text(json.dumps({"entries": [
                # Maker coding claim above the third-party measurement:
                # the conservative percentile is the operational one.
                {"model": "linked-coder", "benchmark": "swe-bench-verified",
                 "score": 90, "reporter": "maker", "board": board},
                {"model": "linked-coder", "benchmark": "swe-bench-verified",
                 "score": 70, "reporter": "third_party", "board": board},
                {"model": "linked-coder", "benchmark": "terminal-bench-2.0",
                 "score": 80, "reporter": "third_party", "board": board},
                {"model": "unpriced", "benchmark": "swe-bench-verified",
                 "score": 90, "reporter": "third_party", "board": board},
                {"model": "free-coder", "benchmark": "swe-bench-verified",
                 "score": 60, "reporter": "third_party", "board": board},
            ]}))
            return linking.load_external_evidence(
                path, [float(i) for i in range(0, 61, 6)])

    def test_conservative_percentile_per_dimension(self):
        dims = linking.linked_dimensions(self._linked())
        self.assertAlmostEqual(dims["linked-coder"]["code"], 7.5 / 11)
        self.assertAlmostEqual(dims["linked-coder"]["agentic"], 8.5 / 11)

    def test_linked_model_competes_in_coding_tier(self):
        # The coding tier floor is a (code, agentic) vector; the linked
        # model clears it on linked percentiles and is admitted by the same
        # membership program that admits direct AA rungs.
        scaled = {"direct": {"medium": {
            "index": 40.0, "in": 1.0, "out": 2.0,
            "dims": {"code": 0.6, "agentic": 0.6}}}}
        attached = linking.attach_linked_dimensions(
            scaled, self._linked(),
            {"linked-coder": (0.1, 0.2), "free-coder": (0.0, 0.0)})
        self.assertIn("linked-coder", attached)
        # A known (0, 0) price is free, not unknown: the rung competes.
        self.assertIn("free-coder", attached)
        self.assertEqual(attached["free-coder"]["medium"]["in"], 0.0)
        # No price entry at all is unknown: an unpriced rung stays banned.
        self.assertNotIn("unpriced", attached)
        chosen = assign.members(
            attached, {"code": 0.65, "agentic": 0.65},
            mix={"in": 24.0, "out": 6.0}, effort_cap="medium")
        self.assertEqual([name for name, _ in chosen], ["linked-coder"])

    def test_unknown_price_stays_out_but_known_free_competes(self):
        linked = {
            "free": [{"construct": "coding", "percentile": 0.9}],
            "absent": [{"construct": "coding", "percentile": 0.9}],
            "none": [{"construct": "coding", "percentile": 0.9}],
            "negative": [{"construct": "coding", "percentile": 0.9}],
        }
        attached = linking.attach_linked_dimensions(
            {}, linked,
            {"free": (0.0, 0.0), "none": None, "negative": (-1.0, 0.0)})
        self.assertEqual(sorted(attached), ["free"])

    def test_gdpval_is_knowledge_not_agentic(self):
        # tiers.TASK_DIMENSIONS maps the knowledge dimension to gdpval, so
        # gdpval evidence must enter as knowledge, never as agentic.
        board = [float(i) for i in range(0, 101, 10)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evidence.json"
            path.write_text(json.dumps({"entries": [
                {"model": "x", "benchmark": "gdpval", "score": 80,
                 "reporter": "third_party", "board": board}]}))
            linked = linking.load_external_evidence(
                path, [float(i) for i in range(0, 61, 6)])
        self.assertEqual(linked["x"][0]["construct"], "knowledge")
        dims = linking.linked_dimensions(linked)
        self.assertAlmostEqual(dims["x"]["knowledge"], 8.5 / 11)
        self.assertNotIn("agentic", dims["x"])

    def test_direct_measurement_wins(self):
        scaled = {"linked-coder": {"medium": {
            "index": 40.0, "in": 1.0, "out": 2.0,
            "dims": {"code": 0.6, "agentic": 0.6}}}}
        attached = linking.attach_linked_dimensions(
            scaled, self._linked(), {"linked-coder": (0.1, 0.2)})
        self.assertEqual(attached["linked-coder"], scaled["linked-coder"])


class FixedReferencePopulationTest(unittest.TestCase):
    @staticmethod
    def _aa_cache():
        """A fresh AA cache: six indexed models and one task-only target.

        Each caller gets its own copy, so a test that grows the cache
        cannot leak the new model into the next test's population.
        """
        cache = {
            f"m{i}": {"variants": {"v": {"index": float(i * 10),
                                         "tasks": {"gpqa": float(i * 10)}}}}
            for i in range(1, 7)
        }
        cache["target"] = {"variants": {"v": {"tasks": {"gpqa": 35.0}}}}
        return cache

    def test_pinned_reference_wins_over_live_cache(self):
        board = [float(i) for i in range(0, 101, 10)]
        pinned = [float(i) for i in range(0, 61, 6)]
        live = [100.0 + float(i) for i in range(0, 61, 6)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evidence.json"
            path.write_text(json.dumps({
                "reference_population": {"values": pinned},
                "entries": [{"model": "x", "benchmark": "gpqa",
                             "score": 50, "reporter": "third_party",
                             "board": board}]}))
            linked = linking.load_external_evidence(path, live)
        self.assertAlmostEqual(linked["x"][0]["linked_value"], 30.0)
        self.assertEqual(linked["x"][0]["reference_size"], len(pinned))

    def test_malformed_pin_falls_back_to_live_reference(self):
        self.assertIsNone(linking.pinned_reference(
            {"reference_population": {"values": [1.0, "x", 2.0, 3.0, 4.0, 5.0]}}))
        self.assertIsNone(linking.pinned_reference({}))
        # A JSON integer too large to convert to float is a malformed pin,
        # not a crash.
        self.assertIsNone(linking.pinned_reference(
            {"reference_population":
             {"values": [10 ** 400, 1.0, 2.0, 3.0, 4.0, 5.0]}}))
        # The fallback itself: load_external_evidence links against the
        # live reference when the pin is malformed, huge integer included.
        board = [float(i) for i in range(0, 101, 10)]
        live = [100.0 + float(i) for i in range(0, 61, 6)]
        for values in ([1.0, "x", 2.0, 3.0, 4.0, 5.0],
                       [10 ** 400, 1.0, 2.0, 3.0, 4.0, 5.0]):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "evidence.json"
                path.write_text(json.dumps({
                    "reference_population": {"values": values},
                    "entries": [{"model": "x", "benchmark": "gpqa",
                                 "score": 50, "reporter": "third_party",
                                 "board": board}]}))
                linked = linking.load_external_evidence(path, live)
            self.assertAlmostEqual(linked["x"][0]["linked_value"], 130.0)
            self.assertEqual(linked["x"][0]["reference_size"], len(live))

    def test_composite_less_aa_value_uses_fixed_population(self):
        # The linked value of a task-only AA model is derived from the
        # pinned fixed population: adding a model to the live cache must
        # not move it.
        fixed_reference = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
        fixed_distributions = {"gpqa": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]}
        cache = self._aa_cache()
        rows = [{"model_name": "target"}]
        before = linking.aa_evidence(
            rows, cache, fixed_reference=fixed_reference,
            fixed_distributions=fixed_distributions)["target"]
        self.assertAlmostEqual(before["value"], 35.0)
        self.assertTrue(before["linked"])
        cache["new"] = {"variants": {"v": {"index": 100.0,
                                           "tasks": {"gpqa": 100.0}}}}
        after = linking.aa_evidence(
            rows, cache, fixed_reference=fixed_reference,
            fixed_distributions=fixed_distributions)["target"]
        self.assertAlmostEqual(after["value"], before["value"])

    def test_fixed_reference_without_task_pin_does_not_use_live_distributions(self):
        # The reference is pinned but the task-distribution pin is absent
        # or malformed (fixed_distributions=None): rebuilding the per-task
        # distributions from the live cache would let cache growth move a
        # composite-less model's linked value, so no linked value is made.
        fixed_reference = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
        cache = self._aa_cache()
        rows = [{"model_name": "target"}]
        pinned = linking.aa_evidence(
            rows, cache, fixed_reference=fixed_reference,
            fixed_distributions=None)["target"]
        self.assertIsNone(pinned["value"])
        self.assertFalse(pinned["linked"])
        # Without any pin the live-cache fallback still links the value.
        unpinned = linking.aa_evidence(rows, cache)["target"]
        self.assertAlmostEqual(unpinned["value"], 35.0)
        self.assertTrue(unpinned["linked"])

    def test_task_pin_without_reference_pin_does_not_use_live_reference(self):
        # Symmetric case: task distributions are pinned but the reference
        # pin is absent or malformed. Linking against the live reference
        # would move the value as the cache grows, so no value is made.
        cache = self._aa_cache()
        rows = [{"model_name": "target"}]
        pinned = linking.aa_evidence(
            rows, cache, fixed_reference=None,
            fixed_distributions={"gpqa": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]},
        )["target"]
        self.assertIsNone(pinned["value"])
        self.assertFalse(pinned["linked"])

    def test_pinned_task_distributions_parse_and_reject_malformed(self):
        payload = {"reference_population": {
            "values": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "task_distributions": {"gpqa": [60.0, 10.0, 20.0, 30.0, 40.0, 50.0]},
        }}
        self.assertEqual(
            linking.pinned_task_distributions(payload),
            {"gpqa": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]})
        payload["reference_population"]["task_distributions"] = {
            "gpqa": [10 ** 400, 1.0, 2.0, 3.0, 4.0, 5.0]}
        self.assertIsNone(linking.pinned_task_distributions(payload))
        self.assertIsNone(linking.pinned_task_distributions({}))


class NewBenchmarkEvidenceTest(unittest.TestCase):
    def test_boards_not_merged_across_entries(self):
        # Entries referencing different boards link against their own
        # board distribution only; no score is carried across boards and
        # no combined distribution is formed.
        board_a = [float(i) for i in range(0, 101, 10)]
        board_b = [float(i) * 2.0 for i in range(0, 101, 10)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evidence.json"
            path.write_text(json.dumps({
                "boards": {"board-a": board_a, "board-b": board_b},
                "entries": [
                    {"model": "m1", "benchmark": "spof-bench", "score": 50,
                     "reporter": "third_party", "source": "x",
                     "board_ref": "board-a"},
                    {"model": "m1", "benchmark": "longbench-v2", "score": 50,
                     "reporter": "third_party", "source": "x",
                     "board_ref": "board-b"},
                ]}))
            linked = linking.load_external_evidence(
                path, [float(i) for i in range(0, 61, 6)])
        entries = linked["m1"]
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0]["board_size"], len(board_a))
        self.assertEqual(entries[1]["board_size"], len(board_b))
        self.assertNotEqual(entries[0]["percentile"], entries[1]["percentile"])

    def test_constructs_map_to_dimensions(self):
        # spof-bench and multi-challenge map to agentic/instruction and
        # linked_dimensions yields their percentile in those dimensions;
        # longbench-v2 is evidence-only and yields no dimension.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evidence.json"
            path.write_text(json.dumps({
                "boards": {
                    "agentic-test": [10.0, 30.0, 50.0, 70.0, 90.0],
                    "instruction-test": [20.0, 40.0, 60.0, 80.0, 100.0],
                },
                "entries": [
                    {"model": "m1", "benchmark": "spof-bench", "score": 50,
                     "reporter": "maker", "source": "x", "board_ref": "agentic-test"},
                    {"model": "m2", "benchmark": "multi-challenge", "score": 50,
                     "reporter": "maker", "source": "x", "board_ref": "instruction-test"},
                    {"model": "m3", "benchmark": "longbench-v2", "score": 50,
                     "reporter": "maker", "source": "x", "board_ref": "agentic-test"},
                ]}))
            linked = linking.load_external_evidence(
                path, [float(i) for i in range(0, 61, 6)])
        # spof-bench→agentic has a percentile in the agentic dimension
        self.assertIn("m1", linked)
        dims = linking.linked_dimensions(linked)
        self.assertIn("agentic", dims.get("m1", {}))
        # linked_dimensions returns a single float percentile per dimension
        self.assertIsInstance(dims["m1"]["agentic"], float)
        self.assertIn("m2", linked)
        self.assertIn("instruction", dims.get("m2", {}))
        self.assertIsInstance(dims["m2"]["instruction"], float)
        # longbench-v2→evidence-only: no dimension key
        self.assertIn("m3", linked)
        self.assertNotIn("agentic", dims.get("m3", {}))
        self.assertNotIn("instruction", dims.get("m3", {}))

    def test_new_constructs_attach_flow(self):
        # spof-bench, multi-challenge, and longbench-v2 all admit a rung via
        # attach_linked_dimensions (Advisor decision 2026-12-31 KST: option A).
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evidence.json"
            path.write_text(json.dumps({
                "boards": {
                    "agentic-test": [10.0, 30.0, 50.0, 70.0, 90.0],
                    "instruction-test": [20.0, 40.0, 60.0, 80.0, 100.0],
                },
                "entries": [
                    {"model": "m1", "benchmark": "spof-bench", "score": 50,
                     "reporter": "maker", "source": "x", "board_ref": "agentic-test"},
                    {"model": "m2", "benchmark": "multi-challenge", "score": 50,
                     "reporter": "maker", "source": "x", "board_ref": "instruction-test"},
                    {"model": "m3", "benchmark": "longbench-v2", "score": 50,
                     "reporter": "maker", "source": "x", "board_ref": "agentic-test"},
                ]}))
            linked = linking.load_external_evidence(
                path, [float(i) for i in range(0, 61, 6)])
            linking.linked_dimensions(linked)
            # attach expects {model: {dimension: percentile}}
            attached = linking.attach_linked_dimensions({}, linked,
                {"m1": (1.0, 2.0), "m2": (3.0, 4.0), "m3": (5.0, 6.0)})
            # spof-bench→agentic rung admitted
            self.assertIn("m1", attached)
            # multi-challenge→instruction rung admitted
            self.assertIn("m2", attached)
            # longbench-v2→long_context rung admitted (Advisor decision 2026-12-31 KST)
            self.assertIn("m3", attached)

    def test_evidence_file_loads_new_boards(self):
        path = (Path(__file__).resolve().parents[1]
                / "docs" / "benchmark-evidence.json")
        linked = linking.load_external_evidence(path, [1.0] * 10)
        spof = [e for e in linked.get("qwen4-max", [])
                if e["benchmark"] == "spof-bench"]
        self.assertEqual(len(spof), 1)
        self.assertEqual(spof[0]["score"], 386.3)
        self.assertEqual(spof[0]["board_size"], 21)
        longbench = [e for e in linked.get("qwen3.8-max-0902", [])
                     if e["benchmark"] == "longbench-v2"]
        self.assertEqual(len(longbench), 1)
        self.assertEqual(longbench[0]["board_size"], 8)
        multi = [e for e in linked.get("muse-spark-1.1", [])
                 if e["benchmark"] == "multi-challenge"]
        self.assertEqual(len(multi), 1)
        self.assertEqual(multi[0]["board_size"], 90)
        # Verify spof-bench→agentic dimension is linked
        dims = linking.linked_dimensions(linked)
        self.assertIn("agentic", dims.get("qwen4-max", {}))
