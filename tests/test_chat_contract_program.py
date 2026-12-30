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

from auto_router_pool import apply, assign, tiers
from test_apply import model, router


def setUpModule():
    """Install the measured token mix pick_default prices against.

    The pool refuses to price a run without a measurement, so the fixture is a
    mix a log would have produced: no module writes a default of its own.
    """
    assign.set_token_mix({"in": 24.0, "out": 6.0})

UNCONTRACTED = "오디오 생성"  # a tier the contract table does not list
TEXT_PLAN = {tiers.T_CODE: [("coder", "low")], tiers.T_VIDEO: [("video", None)]}


def contract_for(tier_map):
    return tiers.contract(tier_map, tiers.AUTO_DEFINITIONS, tiers.AUTO_EXAMPLES,
                          tiers.T_CHAT)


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

    def test_fallback_tools_are_verified_before_selecting_a_replacement(self):
        # T_CHAT inherits tools=True via enforced_contract, so a fallback slot
        # that needs tools must be a tier whose contract carries the tool row.
        # T_SIMPLE has no tool requirement and must not be picked for it.
        plan = {tiers.T_SIMPLE: [("simple", "low")], tiers.T_CHAT: [("chat", "low")]}
        self.assertEqual(
            tiers.fallback_slot("auto", plan, tiers.T_CHAT),
            tiers.T_CHAT,
        )
        # Declared tool tier unavailable: T_SIMPLE carries no tool row, so it is
        # not selected as the replacement and the slot is infeasible.
        self.assertIsNone(
            tiers.fallback_slot("auto", plan, tiers.T_CHAT, unavailable={"chat"})
        )
        # Only T_SIMPLE is eligible and it carries no tool row: no tool-qualified
        # target exists at all.
        only_simple = {tiers.T_SIMPLE: [("simple", "low")]}
        self.assertIsNone(
            tiers.fallback_slot("auto", only_simple, tiers.T_CHAT)
        )

    def test_fallback_tools_only_a_text_contract_target_qualifies(self):
        # A media tier and a text tier both exist; the declared fallback needs
        # tools. The media tier is not a text contract target and is skipped.
        mixed = {tiers.T_VIDEO: [("v", None)], tiers.T_CHAT: [("chat", "low")]}
        self.assertEqual(
            tiers.fallback_slot("auto", mixed, tiers.T_CHAT),
            tiers.T_CHAT,
        )
        # Declared media tier is not a text contract target, so it is skipped in
        # favour of the first eligible text tier that carries the tool row.
        plan = {tiers.T_VIDEO: [("v", None)], tiers.T_CHAT: [("c", "low")]}
        self.assertEqual(
            tiers.fallback_slot("auto", plan, tiers.T_VIDEO),
            tiers.T_CHAT,
        )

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

    def test_catalog_video_registered_as_chat_is_not_a_retained_default(self):
        rows = self.rows("catalog-video")
        catalog_video = model("catalog-video", 500000, mode="chat")
        catalog_video["litellm_params"]["model"] = "provider/video-upstream"
        rows.append(catalog_video)
        refused = []
        changes = apply.plan(
            rows, {"auto": TEXT_PLAN}, None, refused=refused,
            catalog={"video-upstream": {"mode": "video_generation"}},
        )
        self.assertEqual(changes, [])
        self.assertEqual(refused[0]["reason"], "default_violates_hard_rows")
        self.assertTrue(
            any(v.startswith("output_mismatch") and ":video" in v
                for v in refused[0]["violations"]),
            refused[0]["violations"],
        )

    def test_another_provider_same_tail_video_row_is_not_incumbent_evidence(self):
        # ``other/video-upstream`` being video_generation says nothing about
        # the default's own ``provider/video-upstream``; the plan keeps the
        # text incumbent instead of refusing it on another provider's row.
        rows = self.rows("text-default")
        rows[-1]["model_name"] = "unrelated-image"  # image-as-chat row renamed away
        text_default = model("text-default", 500000)
        text_default["litellm_params"]["model"] = "provider/video-upstream"
        rows.append(text_default)
        refused = []
        changes = apply.plan(
            rows, {"auto": TEXT_PLAN}, None, refused=refused,
            catalog={"other/video-upstream": {"mode": "video_generation"}},
        )
        self.assertEqual(refused, [])
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0]["config"]["default_model"], "text-default")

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

class UnavailableCapacityTest(unittest.TestCase):
    """A cooldown or "No deployments available" group has availability 0."""

    def test_unavailable_group_is_not_the_default(self):
        from auto_router_pool import pool
        strong = {"low": {"index": 20, "input": 1, "output": 1}}
        weak = {"low": {"index": 12, "input": 0.1, "output": 0.1}}
        picked, note = pool.pick_default(
            [], {"gpt-6-luna": weak, "gemini-3.5-flash-lite": strong},
            ["gpt-6-luna", "gemini-3.5-flash-lite"],
            unavailable={"gpt-6-luna"},
        )
        self.assertEqual(picked, "gemini-3.5-flash-lite")
        self.assertNotEqual(note.get("basis"), "unavailable")

    def test_all_unavailable_makes_the_default_slot_infeasible(self):
        from auto_router_pool import pool
        variants = {"low": {"index": 20, "input": 1, "output": 1}}
        picked, note = pool.pick_default(
            [], {"gpt-6-luna": variants, "other": variants},
            ["gpt-6-luna"],
            unavailable={"gpt-6-luna", "other"},
        )
        self.assertEqual(picked, "")
        self.assertEqual(note["basis"], "infeasible")

    def test_cooled_deployments_make_the_group_unavailable(self):
        from auto_router_pool import pool
        rows = [
            model("gpt-6-luna", 100000, blocked=False),
        ]
        rows[0]["model_info"]["id"] = "luna-1"
        rows.append(model("gpt-6-luna", 100000, blocked=False))
        rows[1]["model_info"]["id"] = "luna-2"
        self.assertEqual(pool.unavailable_groups(rows, {"luna-1", "luna-2"}), {"gpt-6-luna"})
        self.assertEqual(pool.live_units(rows, {"luna-1", "luna-2"})["gpt-6-luna"], 0)
        self.assertEqual(pool.unavailable_groups(rows, {"luna-1"}), set())

    def test_catch_all_skips_a_text_tier_whose_only_member_is_unavailable(self):
        plan = {
            tiers.T_CHAT: [("gpt-6-luna", "low")],
            tiers.T_CODE: [("grok-4.7", "low")],
            tiers.T_IMAGE: [("image", None)],
        }
        self.assertEqual(
            tiers.fallback_slot("auto", plan, tiers.T_CHAT, unavailable={"gpt-6-luna"}),
            tiers.T_CODE,
        )
        self.assertTrue(tiers.publishable("auto", plan, {"gpt-6-luna"}))
        self.assertNotIn(tiers.T_CHAT, tiers.text_tiers(plan, "auto", {"gpt-6-luna"}))

    def test_media_only_plus_unavailable_text_is_not_publishable(self):
        plan = {tiers.T_CHAT: [("gpt-6-luna", "low")], tiers.T_IMAGE: [("image", None)]}
        self.assertFalse(tiers.publishable("auto", plan, {"gpt-6-luna"}))
        self.assertIsNone(
            tiers.fallback_slot("auto", plan, tiers.T_CHAT, {"gpt-6-luna"})
        )

    def test_plan_refuses_an_unavailable_incumbent_when_no_default_is_solved(self):
        from test_apply import model, router
        rows = [
            router("auto", 500000, {tiers.T_CHAT: [("coder", "low")]}, "gpt-6-luna"),
            model("coder", 500000),
            model("gpt-6-luna", 500000),
        ]
        refused = []
        changes = apply.plan(
            rows, {"auto": {tiers.T_CHAT: [("coder", "low")], tiers.T_CODE: [("coder", "low")]}},
            None, refused=refused, unavailable={"gpt-6-luna"},
        )
        self.assertEqual(changes, [])
        self.assertEqual(refused[0]["reason"], "default_violates_hard_rows")
        self.assertIn("no_deployment_evidence", refused[0]["violations"])

    def test_solved_default_replaces_an_unavailable_incumbent(self):
        from test_apply import model, router
        plan = {tiers.T_CODE: [("coder", "low")], tiers.T_CHAT: [("gpt-6-luna", "low")]}
        rows = [
            router("auto", 500000, plan, "gpt-6-luna"),
            model("coder", 500000),
            model("gpt-6-luna", 500000),
        ]
        refused = []
        changes = apply.plan(
            rows, {"auto": plan}, "coder",
            extras=tiers.policies({"auto": plan}, unavailable={"gpt-6-luna"}),
            refused=refused, unavailable={"gpt-6-luna"},
        )
        self.assertEqual(refused, [])
        self.assertEqual(changes[0]["config"]["default_model"], "coder")
        self.assertEqual(changes[0]["config"]["fallback_tier"], tiers.T_CODE)

    def test_a_focus_router_with_every_text_tier_cooled_is_not_written(self):
        from test_apply import model, router
        plan = {"MEDIUM": [("gpt-6-luna", "low")], "REASONING": [("gpt-6-luna", "high")]}
        rows = [
            router("auto-classify", 500000, plan, "gpt-6-luna"),
            model("gpt-6-luna", 500000),
            model("coder", 500000),
        ]
        refused = []
        changes = apply.plan(
            rows, {"auto-classify": plan}, "coder",
            extras=tiers.policies({"auto-classify": plan}, unavailable={"gpt-6-luna"}),
            refused=refused, unavailable={"gpt-6-luna"},
        )
        self.assertEqual(changes, [])
        self.assertEqual(refused[0]["router"], "auto-classify")
        self.assertEqual(refused[0]["reason"], "no_text_tier")
        self.assertFalse(tiers.publishable("auto-classify", plan, {"gpt-6-luna"}))
        self.assertEqual(tiers.redundant(plan, units={"gpt-6-luna": 0}), {})


class ClassifierPromptPropertyTest(unittest.TestCase):
    """The prompt may name only tiers the router publishes (2026-12-20 audit).

    LiteLLM constrains the classifier's structured output to the published
    labels, so a prompt that names a withheld tier sends the request to the
    fallback instead of the tier it asked for. Every subset is checked, not a
    sample: the taxonomy has eight tiers, so there are 255 non-empty maps.
    """

    def test_every_subset_of_published_tiers_names_only_published_tiers(self):
        import itertools

        names = list(tiers.AUTO_DEFINITIONS)
        for size in range(1, len(names) + 1):
            for subset in itertools.combinations(names, size):
                tier_map = {tier: [("m", "medium")] for tier in subset}
                prompt = contract_for(tier_map)["classification_prompt"]
                for tier in names:
                    if tier in prompt:
                        self.assertIn(tier, subset, (subset, tier))

    def test_complex_code_degrades_to_the_code_tier_when_ops_is_withheld(self):
        prompt = contract_for({tiers.T_CODE: [("c", "medium")],
                               tiers.T_CHAT: [("t", "medium")]})["classification_prompt"]
        self.assertIn(tiers.T_CODE, prompt)
        self.assertNotIn(tiers.T_OPS, prompt)
        self.assertNotIn(tiers.FRONTIER, prompt)

    def test_hardest_text_degrades_to_the_strongest_published_text_tier(self):
        prompt = contract_for({tiers.T_CHAT: [("t", "medium")],
                               tiers.T_OPS: [("o", "high")]})["classification_prompt"]
        self.assertIn(tiers.T_OPS, prompt)
        self.assertNotIn(tiers.FRONTIER, prompt)


if __name__ == "__main__":
    unittest.main()
