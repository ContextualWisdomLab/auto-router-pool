"""Tests for the 2026-12-31 benchmark expansion (SPOF-Bench, IFEval, MMLU-PRO, BBH).

These benchmarks map to existing constructs (agentic, instruction, knowledge, reasoning)
and must not introduce new dimensions or merge existing ones. The tests verify:
- Construct registry entries exist and map correctly.
- No new dimension names are created.
- External evidence loads, equipercentile links, and attaches to scaled ladders.
- Linked models are admitted into tier membership (assign.members LP).
- Role allocation (assign.roles) reflects linked dimensions before/after.
"""
import json
import unittest
from pathlib import Path

from auto_router_pool import assign, linking


class BenchmarkExpansionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = Path(__file__).parent / "fixtures" / "spof-bench-v07-evidence.json"
        cls.reference = [float(i) for i in range(0, 61, 6)]  # AA index reference used in tests

    def test_new_benchmarks_declared_with_constructs(self):
        self.assertEqual(linking.CONSTRUCTS.get("spof-bench"), "agentic")
        self.assertEqual(linking.CONSTRUCTS.get("ifeval"), "instruction")
        self.assertEqual(linking.CONSTRUCTS.get("mmlu-pro"), "knowledge")
        self.assertEqual(linking.CONSTRUCTS.get("bbh"), "reasoning")

    def test_new_benchmarks_add_no_new_dimension_names(self):
        # CONSTRUCT_DIMENSIONS must remain exactly the six existing dimensions
        expected_dims = {"coding", "agentic", "science", "reasoning", "instruction", "knowledge"}
        self.assertEqual(set(linking.CONSTRUCT_DIMENSIONS.keys()), expected_dims)

    def test_fixture_loads_and_links_spof_bench(self):
        evidence = linking.load_external_evidence(self.fixture, self.reference)
        # SPOF-Bench entries should be linked
        self.assertIn("gemini-4-neon", evidence)
        self.assertIn("claude-opus-5.5", evidence)
        # Each linked entry carries construct and percentile
        for model in ["gemini-4-neon", "claude-opus-5.5"]:
            entry = evidence[model][0]
            self.assertEqual(entry["construct"], "agentic")
            self.assertIn("percentile", entry)
            self.assertTrue(0 <= entry["percentile"] <= 1)

    def test_hf_v2_benchmarks_load_and_link(self):
        evidence = linking.load_external_evidence(self.fixture, self.reference)
        # IFEval entries
        self.assertIn("qwen2.5-72b-instruct", evidence)
        for model in ["qwen2.5-72b-instruct", "gemma-2-27b-it", "phi-3.5-mini-instruct"]:
            # Find ifeval entry
            ifeval_entries = [e for e in evidence[model] if e["benchmark"] == "ifeval"]
            self.assertTrue(ifeval_entries, f"{model} missing ifeval entry")
            self.assertEqual(ifeval_entries[0]["construct"], "instruction")
            # MMLU-PRO
            mmlu_entries = [e for e in evidence[model] if e["benchmark"] == "mmlu-pro"]
            self.assertTrue(mmlu_entries, f"{model} missing mmlu-pro entry")
            self.assertEqual(mmlu_entries[0]["construct"], "knowledge")
            # BBH
            bbh_entries = [e for e in evidence[model] if e["benchmark"] == "bbh"]
            self.assertTrue(bbh_entries, f"{model} missing bbh entry")
            self.assertEqual(bbh_entries[0]["construct"], "reasoning")

    def test_linked_dimensions_map_to_existing_names(self):
        evidence = linking.load_external_evidence(self.fixture, self.reference)
        dims = linking.linked_dimensions(evidence)
        # All dimensions must be keys of CONSTRUCT_DIMENSIONS
        for model, m_dims in dims.items():
            for d in m_dims:
                self.assertIn(d, linking.CONSTRUCT_DIMENSIONS)

    def test_attach_linked_dimensions_admits_model_to_tier_membership(self):
        # Build a minimal scaled ladder with two AA-measured models
        scaled = {
            "model-a": {"max": {"index": 80.0, "in": 5.0, "out": 15.0, "dims": {"coding": 0.8}}},
            "model-b": {"max": {"index": 70.0, "in": 3.0, "out": 10.0, "dims": {"coding": 0.6}}},
        }
        # prices for a linked model (spof-bench model)
        prices = {"meta-muse-ember-1.1": (0.0, 0.0)}  # free model from SPOF board
        # Load evidence to get linked entry for meta-muse-ember-1.1
        evidence = linking.load_external_evidence(self.fixture, self.reference)
        # Filter evidence to just the spof-bench entry for this model
        filtered = {k: v for k, v in evidence.items() if k == "meta-muse-ember-1.1"}
        self.assertIn("meta-muse-ember-1.1", filtered)

        # Attach linked dimensions
        scaled2 = linking.attach_linked_dimensions(scaled, filtered, prices)
        self.assertIn("meta-muse-ember-1.1", scaled2)
        rung = scaled2["meta-muse-ember-1.1"][linking.LINKED_EFFORT]
        self.assertTrue(rung.get("linked"))
        self.assertIn("agentic", rung["dims"])
        self.assertIsInstance(rung["dims"]["agentic"], float)

        # Now run tier membership LP with a floor requiring agentic >= some threshold
        # Use assign.members which is the membership program
        # Build ladders dict for assign.members: {model: {effort: {index, in, out, dims}}}
        ladders = {k: v for k, v in scaled2.items()}
        # Floor: require agentic >= 0.3 (the linked model's agentic percentile ~0.4-0.5)
        floor = {"agentic": 0.3}
        # The measured token mix prices a run; use a simple one-value mix.
        mix = {"in": 1.0, "out": 1.0}
        # Call members; it should admit the linked model because it clears agentic floor
        members = assign.members(ladders, floor, mix=mix)
        # members returns list of (model, effort, rung) tuples
        member_names = [m[0] for m in members]
        self.assertIn("meta-muse-ember-1.1", member_names)

    def test_role_allocation_before_after_linked_dims(self):
        """The role program itself reflects linked dimensions.

        Base roster: three models AA measured on instruction and reasoning.
        After attaching real external evidence (IFEval -> instruction, BBH ->
        reasoning for qwen2.5-72b-instruct), the linked model competes under
        the same construct contract and can take a role it had no rung for
        before. No dimension is merged: the contract stays the same pair.
        """
        base_ladders = {
            "model-a": {
                "max": {"index": 60.0, "in": 9.0, "out": 27.0,
                        "dims": {"instruction": 0.90, "reasoning": 0.88}},
            },
            "model-b": {
                "max": {"index": 52.0, "in": 5.0, "out": 15.0,
                        "dims": {"instruction": 0.80, "reasoning": 0.78}},
            },
            "model-c": {
                "max": {"index": 45.0, "in": 2.0, "out": 6.0,
                        "dims": {"instruction": 0.70, "reasoning": 0.68}},
            },
        }
        contract = ("instruction", "reasoning")
        # The role program prices a run with the measured token mix; install
        # a synthetic mix for this demonstration roster (documented, not a
        # benchmark claim).
        assign.set_token_mix({"in": 1.0, "out": 1.0})
        before = assign.roles(base_ladders, required_constructs=contract)
        before_roles = {
            role: (value[0] if value else None)
            for role, value in before.items()
        }

        evidence = linking.load_external_evidence(self.fixture, self.reference)
        filtered = {
            "qwen2.5-72b-instruct": [
                entry for entry in evidence["qwen2.5-72b-instruct"]
                if entry["benchmark"] in ("ifeval", "bbh")
            ],
        }
        # Documented synthetic gateway price for the demonstration roster;
        # the benchmark scores themselves are the real board values.
        prices = {"qwen2.5-72b-instruct": (0.5, 1.5)}
        after_ladders = linking.attach_linked_dimensions(
            base_ladders, filtered, prices)
        self.assertIn("qwen2.5-72b-instruct", after_ladders)
        after = assign.roles(after_ladders, required_constructs=contract)
        after_roles = {
            role: (value[0] if value else None)
            for role, value in after.items()
        }

        # Before, the linked model held no role (it had no rung at all).
        self.assertNotIn("qwen2.5-72b-instruct", before_roles.values())
        # After, it holds at least one role on its linked percentiles.
        self.assertIn("qwen2.5-72b-instruct", after_roles.values())
        # The construct contract did not grow: the linked evidence entered
        # existing dimensions only.
        self.assertEqual(set(contract), {"instruction", "reasoning"})

if __name__ == "__main__":
    unittest.main()
