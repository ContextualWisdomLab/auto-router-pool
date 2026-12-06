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


def deployment(name, blocked=False, mode="chat"):
    return {
        "model_name": name,
        "model_info": {"id": name + "-id", "mode": mode, "blocked": blocked,
                       "max_input_tokens": 500000},
        "litellm_params": {"model": "openai/" + name},
    }


def router_row(default, tier_map=None):
    built, configs = apply.build(tier_map or {tiers.T_CODE: [("coder", "low")]})
    return {
        "model_name": "auto",
        "model_info": {"id": "auto-id"},
        "litellm_params": {"complexity_router_config": {
            "tiers": built, "tier_model_configs": configs, "default_model": default,
        }},
    }


TEXT_PLAN = {tiers.T_CODE: [("coder", "low")], tiers.T_VIDEO: [("video", None)]}


class CatchAllSlotTest(unittest.TestCase):
    """``sum_t y[t] = 1`` over tiers whose contract output is text."""

    def build(self, tier_map):
        return tiers.contract(tier_map, tiers.AUTO_DEFINITIONS, tiers.AUTO_EXAMPLES,
                              tiers.AUTO_PROMPT, tiers.T_CHAT)

    def test_contract_table_decides_what_a_tier_outputs(self):
        self.assertFalse(tiers.serves_text("auto", tiers.T_VIDEO))
        self.assertFalse(tiers.serves_text("auto", tiers.T_IMAGE))
        for tier in (tiers.T_SIMPLE, tiers.T_CHAT, tiers.T_CODE, tiers.T_VISION):
            self.assertTrue(tiers.serves_text("auto", tier), tier)

    def test_symptom_video_and_image_only_map_is_infeasible(self):
        # No tier may hold the catch-all slot: the slot has no solution.
        media = {tiers.T_VIDEO: [("v", None)], tiers.T_IMAGE: [("i", None)]}
        self.assertIsNone(self.build(media)["fallback_tier"])
        self.assertFalse(tiers.publishable("auto", media))

    def test_catch_all_is_a_text_tier_even_when_the_declared_one_is_withheld(self):
        mixed = {tiers.T_VIDEO: [("v", None)], tiers.T_CODE: [("c", "low")]}
        self.assertEqual(self.build(mixed)["fallback_tier"], tiers.T_CODE)

    def test_declared_text_tier_is_kept(self):
        plan = {tiers.T_CODE: [("c", "low")], tiers.T_CHAT: [("s", "low")]}
        self.assertEqual(self.build(plan)["fallback_tier"], tiers.T_CHAT)

    def test_symptom_reasoning_effort_never_reaches_a_media_member(self):
        # UnsupportedParamsError: gpt-image-... doesn't support reasoning.effort.
        _, configs = apply.build(
            {tiers.T_IMAGE: [("image", None)], tiers.T_VIDEO: [("video", None)]})
        for entries in configs.values():
            for entry in entries:
                self.assertNotIn("reasoning_effort", entry["litellm_params"])


class DefaultSlotTest(unittest.TestCase):
    """The default slot retains an incumbent only if it satisfies the hard rows."""

    def rows(self, default, blocked):
        return [
            router_row(default), deployment("coder"),
            deployment("minimax-m3.1-flash", blocked=blocked),
            deployment("video", mode="video_generation"),
        ]

    def test_symptom_blocked_default_is_not_an_incumbent(self):
        refused = []
        changes = apply.plan(
            self.rows("minimax-m3.1-flash", True), {"auto": TEXT_PLAN}, None,
            refused=refused)
        self.assertEqual(changes, [])
        self.assertEqual(refused[0]["reason"], "default_violates_hard_rows")
        self.assertIn("no_deployment_evidence", refused[0]["violations"])

    def test_default_of_another_output_family_is_not_an_incumbent(self):
        refused = []
        apply.plan(self.rows("video", False), {"auto": TEXT_PLAN}, None, refused=refused)
        self.assertEqual(refused[0]["reason"], "default_violates_hard_rows")

    def test_live_incumbent_is_retained(self):
        refused = []
        changes = apply.plan(
            self.rows("coder", False),
            {"auto": {tiers.T_CHAT: [("coder", "low")], tiers.T_VIDEO: [("video", None)]}},
            None, refused=refused)
        self.assertEqual(refused, [])
        for change in changes:
            self.assertEqual(change["config"]["default_model"], "coder")

    def test_solved_default_replaces_any_incumbent(self):
        refused = []
        changes = apply.plan(
            self.rows("minimax-m3.1-flash", True), {"auto": TEXT_PLAN}, "coder",
            extras=tiers.policies({"auto": TEXT_PLAN}), refused=refused)
        self.assertEqual(refused, [])
        self.assertEqual(changes[0]["config"]["default_model"], "coder")
        self.assertEqual(changes[0]["config"]["fallback_tier"], tiers.T_CODE)


class AppliedConfigIntegrityTest(unittest.TestCase):
    def test_media_fallback_tier_is_reported_on_readback(self):
        row = router_row("coder")
        row["litellm_params"]["complexity_router_config"]["fallback_tier"] = tiers.T_IMAGE
        report = apply.tier_integrity([row, deployment("coder")], ("auto",))
        self.assertFalse(report["ok"])
        self.assertTrue(any("fallback tier" in issue for issue in report["issues"]))

    def test_text_fallback_tier_is_not_a_violation(self):
        row = router_row("coder")
        row["litellm_params"]["complexity_router_config"]["fallback_tier"] = tiers.T_CODE
        report = apply.tier_integrity([row, deployment("coder")], ("auto",))
        self.assertFalse(any("fallback tier" in issue for issue in report["issues"]))


if __name__ == "__main__":
    unittest.main()
