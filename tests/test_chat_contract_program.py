"""Regression tests for the 2026-12-07 00:05-00:10 KST incident, stated as rows of
the existing program (docs/adr/0001 decision 1, docs/adr/0002 "Decision",
docs/capability-contracts.md "How the coefficient is applied").

Observed: ``auto`` was applied with image/video tiers only; its catch-all
``fallback_tier`` was a media tier (``published[0]``); its retained
``default_model`` had every deployment blocked. Chat reached /v1/videos, an image
model with ``reasoning.effort``, and a group with "No deployments available".
Each test below pins one constraint of the program, not a patch.
"""
import unittest

from auto_router_pool import apply, tiers
from test_apply import model, router

UNCONTRACTED = "오디오 생성"  # a tier the contract table does not list
TEXT_PLAN = {tiers.T_CODE: [("coder", "low")], tiers.T_VIDEO: [("video", None)]}


def contract_for(tier_map):
    return tiers.contract(tier_map, tiers.AUTO_DEFINITIONS, tiers.AUTO_EXAMPLES,
                          tiers.AUTO_PROMPT, tiers.T_CHAT)


class CatchAllSlotTest(unittest.TestCase):
    """``sum_t y[t] = 1`` over explicit text-contract tiers that have members."""

    def test_contract_table_decides_what_a_tier_outputs(self):
        self.assertFalse(tiers.serves_text("auto", tiers.T_VIDEO))
        self.assertFalse(tiers.serves_text("auto", tiers.T_IMAGE))
        for tier in (tiers.T_SIMPLE, tiers.T_CHAT, tiers.T_CODE, tiers.T_VISION):
            self.assertTrue(tiers.serves_text("auto", tier), tier)

    def test_a_tier_without_a_contract_is_not_text(self):
        self.assertFalse(tiers.serves_text("auto", UNCONTRACTED))
        self.assertFalse(tiers.is_media("auto", UNCONTRACTED))
        self.assertEqual(tiers.fallback_slot("auto", {UNCONTRACTED: [("a", None)]},
                                             UNCONTRACTED), None)
        self.assertFalse(tiers.publishable("auto", {UNCONTRACTED: [("a", None)]}))

    def test_symptom_video_and_image_only_map_is_infeasible(self):
        media = {tiers.T_VIDEO: [("v", None)], tiers.T_IMAGE: [("i", None)]}
        self.assertIsNone(contract_for(media)["fallback_tier"])
        self.assertFalse(tiers.publishable("auto", media))

    def test_empty_text_tier_holds_no_slot(self):
        plan = {tiers.T_CHAT: [], tiers.T_IMAGE: [("i", None)]}
        self.assertFalse(tiers.publishable("auto", plan))
        self.assertEqual(tiers.text_tiers(plan), {})
        self.assertIsNone(contract_for(plan)["fallback_tier"])
        # an empty declared tier is skipped for a populated one
        both = {tiers.T_CHAT: [], tiers.T_CODE: [("c", "low")]}
        self.assertEqual(contract_for(both)["fallback_tier"], tiers.T_CODE)

    def test_catch_all_is_a_text_tier_even_when_the_declared_one_is_withheld(self):
        mixed = {tiers.T_VIDEO: [("v", None)], tiers.T_CODE: [("c", "low")]}
        self.assertEqual(contract_for(mixed)["fallback_tier"], tiers.T_CODE)

    def test_declared_text_tier_is_kept(self):
        plan = {tiers.T_CODE: [("c", "low")], tiers.T_CHAT: [("s", "low")]}
        self.assertEqual(contract_for(plan)["fallback_tier"], tiers.T_CHAT)

    def test_symptom_reasoning_effort_never_reaches_a_media_member(self):
        # UnsupportedParamsError: gpt-image-... doesn't support reasoning.effort.
        _, configs = apply.build(
            {tiers.T_IMAGE: [("image", None)], tiers.T_VIDEO: [("video", None)]})
        for entries in configs.values():
            for entry in entries:
                self.assertNotIn("reasoning_effort", entry["litellm_params"])

    def test_redundant_keeps_media_tiers_by_contract(self):
        kept = tiers.redundant(
            {tiers.T_VIDEO: [("v", None)], tiers.T_CHAT: [("a", "low"), ("b", "low")]},
            {"v": 1, "a": 1, "b": 1})
        self.assertIn(tiers.T_VIDEO, kept)


class DefaultSlotTest(unittest.TestCase):
    """The default slot retains an incumbent only if it satisfies the hard rows."""

    def rows(self, default, **default_kwargs):
        return [
            router("auto", 500000, {tiers.T_CODE: [("coder", "low")]}, default),
            model("coder", 500000),
            model("minimax-m3.1-flash", 500000, blocked=True),
            model("video", 500000, mode="video_generation"),
            model("speech", 500000, mode="audio_speech"),
            model("image-as-chat", 500000, mode="chat", output_modalities=["image"]),
        ]

    def refuse(self, default):
        refused = []
        changes = apply.plan(self.rows(default), {"auto": TEXT_PLAN}, None, refused=refused)
        return changes, refused

    def test_symptom_blocked_default_is_not_an_incumbent(self):
        changes, refused = self.refuse("minimax-m3.1-flash")
        self.assertEqual(changes, [])
        self.assertEqual(refused[0]["reason"], "default_violates_hard_rows")
        self.assertIn("no_deployment_evidence", refused[0]["violations"])

    def test_default_of_another_output_family_is_not_an_incumbent(self):
        for default in ("video", "speech", "image-as-chat"):
            changes, refused = self.refuse(default)
            self.assertEqual(changes, [], default)
            self.assertEqual(refused[0]["reason"], "default_violates_hard_rows", default)
            self.assertTrue(
                any(v.startswith("output_mismatch") for v in refused[0]["violations"]),
                default)

    def test_live_incumbent_is_retained(self):
        refused = []
        plan = {tiers.T_CHAT: [("coder", "low")], tiers.T_VIDEO: [("video", None)]}
        changes = apply.plan(self.rows("coder"), {"auto": plan}, None, refused=refused)
        self.assertEqual(refused, [])
        for change in changes:
            self.assertEqual(change["config"]["default_model"], "coder")

    def test_solved_default_replaces_any_incumbent(self):
        refused = []
        changes = apply.plan(
            self.rows("minimax-m3.1-flash"), {"auto": TEXT_PLAN}, "coder",
            extras=tiers.policies({"auto": TEXT_PLAN}), refused=refused)
        self.assertEqual(refused, [])
        self.assertEqual(changes[0]["config"]["default_model"], "coder")
        self.assertEqual(changes[0]["config"]["fallback_tier"], tiers.T_CODE)

    def test_a_dead_default_does_not_self_heal_a_recovered_map(self):
        # ADR 0002: no admissible default and a violated incumbent -> no new
        # assignment, so a live media-only state is not repaired by this writer.
        media_only_live = router(
            "auto", 500000, {tiers.T_VIDEO: [("video", None)]}, "minimax-m3.1-flash")
        rows = [media_only_live, model("coder", 500000),
                model("minimax-m3.1-flash", 500000, blocked=True),
                model("video", 500000, mode="video_generation")]
        refused = []
        self.assertEqual(
            apply.plan(rows, {"auto": {tiers.T_CODE: [("coder", "low")]}}, None,
                       refused=refused), [])
        self.assertEqual(refused[0]["reason"], "default_violates_hard_rows")


class AppliedConfigIntegrityTest(unittest.TestCase):
    def report(self, fallback):
        row = router("auto", 500000, {tiers.T_CODE: [("coder", "low")]}, "coder")
        row["litellm_params"]["complexity_router_config"]["fallback_tier"] = fallback
        return apply.tier_integrity([row, model("coder", 500000)], ("auto",))

    def test_media_fallback_tier_is_reported_on_readback(self):
        report = self.report(tiers.T_IMAGE)
        self.assertFalse(report["ok"])
        self.assertTrue(any("fallback tier" in issue for issue in report["issues"]))

    def test_text_fallback_tier_is_not_a_violation(self):
        report = self.report(tiers.T_CODE)
        self.assertFalse(any("fallback tier" in issue for issue in report["issues"]))


if __name__ == "__main__":
    unittest.main()
