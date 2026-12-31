"""The finer tier axis and the decision-model instructions (ADR 0039)."""
from __future__ import annotations

import unittest

from auto_router_pool import tiers

OUTPUT_ONLY_TIER = "출력은 반드시 게시된 tier 이름 하나만"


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

    def test_weakest_dimension_rung_splits_cells(self):
        # A dims-only ladder (no aggregate index) measures its rung on the
        # weakest coordinate: 10.0 vs 12.0 are two distinct rungs, two cells.
        ladders = {
            **ladder("a", "low", None, dims={"code": 10.0, "intel": 10.0}),
            **ladder("b", "low", None, dims={"code": 20.0, "intel": 12.0}),
        }
        sub = tiers.subdivide_tiers({tiers.T_CHAT: [("a", "low"), ("b", "low")]},
                                    ladders, dimensions=["code", "intel"])
        self.assertEqual(len(sub[tiers.T_CHAT]), 2)
        # Without named dimensions, coordinates of different scales are
        # never minimised together and no dims-only cell is fabricated.
        unnamed = tiers.subdivide_tiers(
            {tiers.T_CHAT: [("a", "low"), ("b", "low")]}, ladders)
        self.assertEqual(unnamed[tiers.T_CHAT], [])

    def test_dimensions_select_the_measured_axis(self):
        # The caller's coordinates own the cells: an unrelated coordinate that
        # differs only when it is counted must not merge or split cells, and
        # the floors move onto the selected axis alone.
        ladders = {
            **ladder("a", "low", None, dims={"code": 10.0, "other": 1.0}),
            **ladder("b", "low", None, dims={"code": 20.0, "other": 2.0}),
        }
        tier = {tiers.T_CHAT: [("a", "low"), ("b", "low")]}
        with_axis = tiers.subdivide_tiers(tier, ladders, dimensions=["code"])
        self.assertEqual(len(with_axis[tiers.T_CHAT]), 2)
        self.assertAlmostEqual(with_axis[tiers.T_CHAT][0]["floor"], 10.0)
        self.assertAlmostEqual(with_axis[tiers.T_CHAT][1]["floor"], 10.0)

    def test_missing_selected_coordinate_falls_back_to_the_index(self):
        # A coordinate the entry does not measure is skipped; an entry that
        # measures none of the selected ones falls back to its aggregate
        # index, so unrelated dims cannot split cells on their own scale.
        ladders = {
            "a": {"low": {"index": 10.0, "dims": {"other": 5.0}}},
            "b": {"medium": {"index": 10.0, "dims": {"other": 7.0}}},
        }
        sub = tiers.subdivide_tiers(
            {tiers.T_CHAT: [("a", "low"), ("b", "medium")]}, ladders,
            dimensions=["code"])
        self.assertEqual(len(sub[tiers.T_CHAT]), 1)


class ClassifierInstructionsTest(unittest.TestCase):
    def test_names_only_published_tiers(self):
        text = tiers.classifier_instructions(
            [tiers.T_SIMPLE, tiers.T_CHAT], fallback=tiers.T_CHAT,
            definitions=tiers.AUTO_DEFINITIONS)
        self.assertIn(tiers.T_SIMPLE, text)
        self.assertIn(tiers.T_CHAT, text)
        self.assertNotIn(tiers.FRONTIER, text)
        # Input signals, output format and the catch-all are all present.
        self.assertIn(OUTPUT_ONLY_TIER, text)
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
        self.assertIn(OUTPUT_ONLY_TIER, prompt)

    def test_selection_rules_stay_in_the_published_prompt(self):
        # ADR 0039 keeps the pre-0039 selection rules: lowest qualifying tier,
        # no cost-only downgrade, confirmed-result extraction stays light.
        text = tiers.classifier_instructions(
            [tiers.T_SIMPLE, tiers.T_CHAT, tiers.T_CODE, tiers.T_OPS,
             tiers.FRONTIER])
        self.assertIn("가장 낮은 tier", text)
        self.assertIn("비용 때문에 낮추지 않습니다", text)
        self.assertIn("경량 tier를 고릅니다", text)

    def test_boundary_cases_name_only_published_tiers(self):
        text = tiers.classifier_instructions(
            [tiers.T_CODE, tiers.T_OPS, tiers.FRONTIER])
        self.assertIn("CODE가 아닙니다", text)
        self.assertIn("OPS로 올립니다", text)
        self.assertIn("FRONTIER입니다", text)
        # A boundary sentence naming an unpublished tier is withheld with it.
        without_code = tiers.classifier_instructions([tiers.T_OPS])
        self.assertNotIn("CODE가 아닙니다", without_code)
        self.assertIn("OPS로 올립니다", without_code)


if __name__ == "__main__":
    unittest.main()
