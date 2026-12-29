import json
import tempfile
import unittest
from pathlib import Path

from auto_router_pool import linking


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
