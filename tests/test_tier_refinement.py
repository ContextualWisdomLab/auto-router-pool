"""The finer tier axis and the decision-model instructions (ADR 0039)."""
from __future__ import annotations

import unittest

from auto_router_pool import tiers


def ladder(model, effort, value, dims=None):
    entry = {"index": value} if dims is None else {"index": None, "dims": dims}
    return {model: {effort: entry}}


class SubdivideTiersTest(unittest.TestCase):
    def test_split_follows_measured_rungs_only(self):
        # Two distinct measured rungs are two sub-cells; each sub-cell's floor
        # is the next measured anchor below it, never an invented band.
        ladders = {**ladder("a", "low", 10.0), **ladder("b", "medium", 12.0)}
        sub = tiers.subdivide_tiers({tiers.T_CHAT: [("a", "low"), ("b", "medium")]},
                                    ladders)
        cells = sub[tiers.T_CHAT]
        self.assertEqual(len(cells), 2)
        self.assertEqual(cells[0]["members"], [("a", "low")])
        self.assertEqual(cells[1]["members"], [("b", "medium")])
        self.assertAlmostEqual(cells[0]["floor"], 10.0)  # no weaker anchor
        self.assertAlmostEqual(cells[1]["floor"], 10.0)  # next anchor below

    def test_equal_measured_rungs_stay_one_cell(self):
        ladders = {**ladder("a", "low", 10.0), **ladder("b", "medium", 10.0)}
        sub = tiers.subdivide_tiers({tiers.T_CHAT: [("a", "low"), ("b", "medium")]},
                                    ladders)
        self.assertEqual(len(sub[tiers.T_CHAT]), 1)
        self.assertEqual(sub[tiers.T_CHAT][0]["members"],
                         [("a", "low"), ("b", "medium")])

    def test_no_fabricated_floor_without_measurement(self):
        # An entry with no measured rung yields no cell and no invented floor.
        ladders = {**ladder("a", "low", 10.0), **ladder("b", "medium", None)}
        sub = tiers.subdivide_tiers(
            {tiers.T_CHAT: [("a", "low"), ("b", "medium")]}, ladders)
        self.assertEqual(len(sub[tiers.T_CHAT]), 1)

    def test_aggregate_index_single_dimension(self):
        # A single measured dimension uses that dimension's own resolution.
        ladders = {
            **ladder("a", "low", None, dims={"code": 10.0, "intel": 10.0}),
            **ladder("b", "low", None, dims={"code": 20.0, "intel": 12.0}),
        }
        sub = tiers.subdivide_tiers({tiers.T_CHAT: [("a", "low"), ("b", "low")]},
                                    ladders)
        # Cells split on the weakest dimension per member (10.0 vs 12.0).
        self.assertEqual(len(sub[tiers.T_CHAT]), 2)


class ClassifierInstructionsTest(unittest.TestCase):
    def test_names_only_published_tiers(self):
        text = tiers.classifier_instructions(
            [tiers.T_SIMPLE, tiers.T_CHAT], fallback=tiers.T_CHAT,
            definitions=tiers.AUTO_DEFINITIONS)
        self.assertIn(tiers.T_SIMPLE, text)
        self.assertIn(tiers.T_CHAT, text)
        self.assertNotIn(tiers.FRONTIER, text)
        # Input signals, output format and the catch-all are all present.
        self.assertIn("출력은 반드시 게시된 tier 이름 하나만", text)
        self.assertIn("어느 tier에도 확신이 없으면", text)
        self.assertIn("입력 신호는", text)

    def test_definitions_come_from_the_taxonomy(self):
        text = tiers.classifier_instructions([tiers.T_CHAT],
                                             definitions=tiers.AUTO_DEFINITIONS)
        self.assertIn(tiers.AUTO_DEFINITIONS[tiers.T_CHAT], text)

    def test_undefined_tier_is_named_without_paraphrase(self):
        text = tiers.classifier_instructions([tiers.T_CHAT], definitions={})
        self.assertIn(tiers.T_CHAT, text)

    def test_contract_uses_the_instructions(self):
        config = tiers.contract({tiers.T_CHAT: []}, tiers.AUTO_DEFINITIONS,
                                tiers.AUTO_EXAMPLES, tiers.T_CHAT)
        prompt = config["classification_prompt"]
        self.assertIn(tiers.T_CHAT, prompt)
        self.assertIn("출력은 반드시 게시된 tier 이름 하나만", prompt)


if __name__ == "__main__":
    unittest.main()
