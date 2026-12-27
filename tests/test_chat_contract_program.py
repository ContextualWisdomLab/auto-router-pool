"""Regression tests for the 2026-12-07 00:05-00:10 KST incident, stated as rows of
the existing program (docs/adr/0001 decision 1, docs/adr/0002 "Decision",
docs/capability-contracts.md "How the coefficient is applied").

Observed: ``auto`` was applied with image/video tiers only; its catch-all
``fallback_tier`` was a media tier (``published[0]``); its retained
``default_model`` had every deployment blocked. Chat reached /v1/videos, an image
model with ``reasoning.effort``, and a group with "No deployments available".
Each test below pins one constraint of the program, not a patch.
"""
import json
import unittest

from auto_router_pool import apply, assign, contracts, tiers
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

    def test_a_live_sibling_fills_a_text_tier_when_floor_members_are_unavailable(self):
        # 2026-12-07 10:50 KST: the text tier held only gpt-6-luna and
        # minimax-m3.1-flash, both in cooldown with no available deployments.
        # The membership program had already excluded them from the default
        # slot, but not from the tier, so publishable() refused the empty map
        # and the dead config stayed live (429). A live sibling below the
        # floor must be admitted when the floor-qualified set has x = 0.
        mix = {"in": 24.0, "out": 6.0}
        ladders = {
            "gpt-6-luna": {"low": {"index": 20.0, "in": 1.0, "out": 1.0}},
            "minimax-m3.1-flash": {"low": {"index": 19.0, "in": 0.5, "out": 0.5}},
            "nemotron-3.5-lightning": {"low": {"index": 14.0, "in": 0.1, "out": 0.1}},
        }
        dead = {"gpt-6-luna", "minimax-m3.1-flash"}
        gaps, constraints = [], []
        built = tiers.derived_tiers(
            "auto", {tiers.T_CHAT: []}, ladders, {"budget": 18.0},
            mix, lambda tier, model: True,
            gaps=gaps, constraints=constraints, unavailable=dead,
        )
        names = [model for model, _ in built[tiers.T_CHAT]]
        self.assertEqual(names, ["nemotron-3.5-lightning"])
        self.assertTrue(constraints[0]["feasible"])
        self.assertEqual(constraints[0]["relaxed"], "availability_floor")
        self.assertEqual(constraints[0]["relaxed_floor"], 14.0)
        self.assertNotIn("gpt-6-luna", names)
        self.assertNotIn("minimax-m3.1-flash", names)
        json.dumps(constraints[0])
        json.dumps(gaps)
        # After redundant() the published text tier still has a live unit.
        kept = tiers.redundant(
            built,
            {"gpt-6-luna": 0, "minimax-m3.1-flash": 0, "nemotron-3.5-lightning": 3},
        )
        self.assertIn(tiers.T_CHAT, kept)
        self.assertTrue(tiers.publishable("auto", kept, dead))

    def test_a_live_floor_member_is_not_replaced_by_a_below_floor_sibling(self):
        # Floor relaxation is only for availability 0, not a way to promote a
        # cheaper model when a qualifying live member already exists.
        mix = {"in": 24.0, "out": 6.0}
        ladders = {
            "gpt-6-luna": {"low": {"index": 20.0, "in": 1.0, "out": 1.0}},
            "nemotron-3.5-lightning": {"low": {"index": 14.0, "in": 0.1, "out": 0.1}},
        }
        constraints = []
        built = tiers.derived_tiers(
            "auto", {tiers.T_CHAT: []}, ladders, {"budget": 18.0},
            mix, lambda tier, model: True, constraints=constraints,
        )
        names = [model for model, _ in built[tiers.T_CHAT]]
        self.assertEqual(names, ["gpt-6-luna"])
        self.assertNotIn("relaxed", constraints[0])

    def test_an_all_unavailable_roster_still_withholds_the_text_tier(self):
        mix = {"in": 24.0, "out": 6.0}
        ladders = {
            "gpt-6-luna": {"low": {"index": 20.0, "in": 1.0, "out": 1.0}},
            "nemotron-3.5-lightning": {"low": {"index": 14.0, "in": 0.1, "out": 0.1}},
        }
        dead = {"gpt-6-luna", "nemotron-3.5-lightning"}
        built = tiers.derived_tiers(
            "auto", {tiers.T_CHAT: []}, ladders, {"budget": 18.0},
            mix, lambda tier, model: True, unavailable=dead,
        )
        self.assertNotIn(tiers.T_CHAT, built)
        self.assertFalse(tiers.publishable("auto", built, dead))

    def test_a_dead_below_floor_model_does_not_relax_the_floor(self):
        # floor 18, a live model at 14, a dead model at 15: nobody reached
        # the floor. The dead model's availability 0 must not open the
        # tier to the live 14 sibling (the previous trigger fired on any
        # no_deployment_evidence receipt).
        mix = {"in": 24.0, "out": 6.0}
        ladders = {
            "dead-below": {"low": {"index": 15.0, "in": 0.5, "out": 0.5}},
            "live-weaker": {"low": {"index": 14.0, "in": 0.1, "out": 0.1}},
        }
        constraints = []
        built = tiers.derived_tiers(
            "auto", {tiers.T_CHAT: []}, ladders, {"budget": 18.0},
            mix, lambda tier, model: True,
            constraints=constraints, unavailable={"dead-below"},
        )
        self.assertNotIn(tiers.T_CHAT, built)
        self.assertFalse(constraints[0]["feasible"])
        self.assertNotIn("relaxed", constraints[0])
        self.assertFalse(tiers.publishable("auto", built, {"dead-below"}))

    def test_relaxed_floor_is_the_best_live_score_not_the_cheapest(self):
        # After relaxation the bar is the strongest live candidate, so a
        # cheaper weaker model does not lead a hard tier.
        mix = {"in": 24.0, "out": 6.0}
        ladders = {
            "gpt-6-luna": {"low": {"index": 20.0, "in": 1.0, "out": 1.0}},
            "live-strong": {"low": {"index": 16.0, "in": 0.8, "out": 0.8}},
            "live-cheap": {"low": {"index": 10.0, "in": 0.01, "out": 0.01}},
        }
        constraints = []
        built = tiers.derived_tiers(
            "auto", {tiers.T_CHAT: []}, ladders, {"budget": 18.0},
            mix, lambda tier, model: True,
            constraints=constraints, unavailable={"gpt-6-luna"},
        )
        names = [model for model, _ in built[tiers.T_CHAT]]
        self.assertEqual(names, ["live-strong"])
        self.assertEqual(constraints[0]["relaxed"], "availability_floor")
        self.assertEqual(constraints[0]["relaxed_floor"], 16.0)
        json.dumps(constraints[0])

    def test_template_path_refills_a_dead_text_tier_with_a_live_sibling(self):
        # auto_tiers / a focus template can name only unavailable members
        # without going through derived_tiers (no floors). The final
        # availability pass must still add a live sibling.
        mix = {"in": 24.0, "out": 6.0}
        ladders = {
            "gpt-6-luna": {"low": {"index": 20.0, "in": 1.0, "out": 1.0}},
            "nemotron-3.5-lightning": {"low": {"index": 14.0, "in": 0.1, "out": 0.1}},
        }
        plan = {tiers.T_CHAT: [("gpt-6-luna", "low")]}
        filled = tiers._enforce_availability(
            "auto", plan, {"gpt-6-luna"},
            ladders=ladders, mix=mix, allow=lambda tier, model: True,
        )
        self.assertEqual(
            [model for model, _ in filled[tiers.T_CHAT]],
            ["nemotron-3.5-lightning"],
        )

    def test_a_price_capped_model_does_not_set_the_relaxed_floor(self):
        # The strongest live model is over the budget ceiling, so it cannot set
        # the relaxed floor. The cap-qualified sibling fills the tier instead.
        mix = {"in": 24.0, "out": 6.0}
        ladders = {
            "dead": {"low": {"index": 20.0, "in": 1.0, "out": 1.0}},
            "live-strong": {"low": {"index": 16.0, "in": 10.0, "out": 10.0}},
            "live-cheap": {"low": {"index": 10.0, "in": 0.01, "out": 0.01}},
        }
        constraints = []
        built = tiers.derived_tiers(
            "auto", {tiers.T_CHAT: []}, ladders, {"budget": 18.0},
            mix, lambda tier, model: True,
            caps={"budget": (0.1, 0.1)}, constraints=constraints,
            unavailable={"dead"},
        )
        names = [model for model, _ in built[tiers.T_CHAT]]
        self.assertEqual(names, ["live-cheap"])
        self.assertEqual(constraints[0]["relaxed_floor"], 10.0)

    def test_a_task_measured_tier_refills_with_a_live_sibling(self):
        # A dead member of a task-measured tier is refilled with the live model
        # that reports the same constructs, instead of leaving the tier empty.
        mix = {"in": 24.0, "out": 6.0}
        ladders = {
            "dead": {"low": {"index": 20.0, "in": 1.0, "out": 1.0,
                             "dims": {"coding": 60.0, "reasoning": 60.0}}},
            "live": {"low": {"index": 14.0, "in": 0.1, "out": 0.1,
                             "dims": {"coding": 40.0, "reasoning": 40.0}}},
        }
        filled = tiers._enforce_availability(
            "auto", {tiers.T_CHAT: [("dead", "low")]}, {"dead"},
            ladders=ladders, mix=mix, allow=lambda tier, model: True,
        )
        self.assertEqual([model for model, _ in filled[tiers.T_CHAT]], ["live"])

    def test_a_task_refill_never_takes_an_unmeasured_model(self):
        # The top-index rung has no task vector. It must not become the bar and
        # displace the live model that measures the same constructs.
        mix = {"in": 24.0, "out": 6.0}
        ladders = {
            "intel-only": {"low": {"index": 22.0, "in": 0.1, "out": 0.1}},
            "dead": {"low": {"index": 20.0, "in": 1.0, "out": 1.0,
                             "dims": {"coding": 60.0, "reasoning": 60.0}}},
            "live": {"low": {"index": 14.0, "in": 0.1, "out": 0.1,
                             "dims": {"coding": 40.0, "reasoning": 40.0}}},
        }
        filled = tiers._enforce_availability(
            "auto", {tiers.T_CHAT: [("dead", "low")]}, {"dead"},
            ladders=ladders, mix=mix, allow=lambda tier, model: True,
        )
        self.assertEqual([model for model, _ in filled[tiers.T_CHAT]], ["live"])

    def test_a_task_refill_without_asked_dimensions_uses_one_rungs_vector(self):
        # The two live rungs measure different sets of constructs. Compare
        # them on the shared one without turning their union into a requirement.
        ladders = {
            "dead": {"low": {"index": 20.0, "in": 1.0, "out": 1.0,
                             "dims": {"broad": 60.0, "reasoning": 60.0}}},
            "live": {"low": {"index": 14.0, "in": 0.1, "out": 0.1,
                             "dims": {"broad": 40.0, "reasoning": 40.0}}},
            "other": {"low": {"index": 22.0, "in": 0.1, "out": 0.1,
                              "dims": {"broad": 35.0, "science": 75.0}}},
        }
        gaps = []
        filled = tiers._enforce_availability(
            "auto", {tiers.T_CHAT: [("dead", "low")]}, {"dead"},
            ladders=ladders, gaps=gaps,
        )
        self.assertEqual(filled, {tiers.T_CHAT: [("live", "low")]})
        self.assertEqual(gaps[0]["relaxed_floor"], {"broad": 40.0, "reasoning": 40.0})

    def test_a_task_only_refill_without_an_aggregate_index_fills_the_tier(self):
        # Task-only rows carry no aggregate index. Their construct vector is
        # still a measurement, so a live one refills the emptied text tier.
        mix = {"in": 24.0, "out": 6.0}
        ladders = {
            "dead": {"low": {"index": None, "in": 1.0, "out": 1.0,
                             "dims": {"broad": 60.0}}},
            "live": {"low": {"index": None, "in": 0.1, "out": 0.1,
                             "dims": {"broad": 40.0}}},
        }
        gaps = []
        filled = tiers._enforce_availability(
            "auto", {tiers.T_CHAT: [("dead", "low")]}, {"dead"},
            ladders=ladders, mix=mix, gaps=gaps,
        )
        self.assertEqual(filled, {tiers.T_CHAT: [("live", "low")]})
        self.assertEqual(gaps[0]["relaxed_floor"], {"broad": 40.0})

    def test_a_refill_keeps_the_tiers_declared_coordinates(self):
        # Without the tier's coordinates the stronger aggregate wins and its
        # off-tier construct becomes the bar. The declared coordinate keeps
        # the relaxed floor on the axis the tier is defined by.
        mix = {"in": 24.0, "out": 6.0}
        ladders = {
            "dead": {"low": {"index": 30.0, "in": 1.0, "out": 1.0,
                             "dims": {"broad": 60.0}}},
            "off-axis": {"low": {"index": 25.0, "in": 0.1, "out": 0.1,
                                 "dims": {"science": 70.0}}},
            "on-axis": {"low": {"index": 14.0, "in": 0.1, "out": 0.1,
                                "dims": {"broad": 40.0}}},
        }
        plan = {tiers.T_CHAT: [("dead", "low")]}
        undeclared = tiers._enforce_availability(
            "auto", plan, {"dead"}, ladders=ladders, mix=mix,
        )
        self.assertEqual(undeclared, {tiers.T_CHAT: [("off-axis", "low")]})
        gaps = []
        declared = tiers._enforce_availability(
            "auto", plan, {"dead"}, ladders=ladders, mix=mix, gaps=gaps,
            tier_dimensions={tiers.T_CHAT: ("broad",)},
        )
        self.assertEqual(declared, {tiers.T_CHAT: [("on-axis", "low")]})
        self.assertEqual(gaps[0]["relaxed_floor"], {"broad": 40.0})

    def test_a_refill_does_not_widen_past_the_best_live_cell(self):
        # The relaxed bar is the best live score with no slack, so a much
        # weaker live model cannot join as a fallback of a different class.
        mix = {"in": 24.0, "out": 6.0}
        ladders = {
            "dead": {"low": {"index": 20.0, "in": 1.0, "out": 1.0}},
            "live-14": {"low": {"index": 14.0, "in": 0.5, "out": 0.5}},
            "live-2": {"low": {"index": 2.0, "in": 0.1, "out": 0.1}},
        }
        filled = tiers._enforce_availability(
            "auto", {tiers.T_CHAT: [("dead", "low")]}, {"dead"},
            ladders=ladders, mix=mix,
        )
        self.assertEqual(filled, {tiers.T_CHAT: [("live-14", "low")]})

    def test_availability_refill_precedes_contract_filtering(self):
        # A dead template member may fail its output contract. Refill first so
        # its live text sibling is not lost when the contract pass runs.
        mix = {"in": 24.0, "out": 6.0}
        ladders = {
            "dead-image": {"low": {"index": 20.0, "in": 1.0, "out": 1.0}},
            "live-chat": {"low": {"index": 14.0, "in": 0.1, "out": 0.1}},
        }
        evidence = contracts.inventory([
            {"model_name": "dead-image", "model_info": {"id": "dead-image", "mode": "image"}},
            {"model_name": "live-chat", "model_info": {
                "id": "live-chat", "mode": "chat",
                "tool_calling": {"status": contracts.SUPPORTED, "verified": True},
            }},
        ])
        plan = {tiers.T_CHAT: [("dead-image", "low")]}
        filled = tiers._enforce_availability(
            "auto", plan, {"dead-image"}, ladders=ladders, mix=mix,
            allow=lambda tier, model: True, evidence=evidence,
        )
        filtered = tiers._enforce_contracts("auto", filled, evidence)
        self.assertEqual([model for model, _ in filtered[tiers.T_CHAT]], ["live-chat"])

    def test_empty_score_cell_is_not_a_single_member_tier(self):
        ladders = {"below": {
            "low": {"index": 17, "in": 1, "out": 1},
            "high": {"index": 18, "in": 2, "out": 2},
        }}
        built = tiers.derived_tiers(
            "auto", {tiers.T_CHAT: []}, ladders, {"budget": 20},
            {"in": 24, "out": 6}, lambda tier, model: True,
        )
        self.assertNotIn(tiers.T_CHAT, built)

    def test_widening_does_not_borrow_aggregate_resolution_for_code(self):
        ladders = {
            "anchor": {
                "low": {"index": 40, "dims": {"code": 80}, "in": 1, "out": 1},
                "high": {"index": 50, "dims": {"code": 80}, "in": 2, "out": 2},
            },
            "below": {"low": {"index": 20, "dims": {"code": 75}, "in": 1, "out": 1}},
        }
        built = tiers.derived_tiers(
            "auto-strix", {"SIMPLE": []}, ladders, {"budget": {"code": 80}},
            {"in": 24, "out": 6}, lambda tier, model: True,
        )
        self.assertEqual(built["SIMPLE"], [("anchor", "low")])

    def test_singleton_retry_preserves_construct_map_for_the_next_tier(self):
        ladders = {"anchor": {"low": {
            "index": 40, "dims": {"code": 80}, "in": 1, "out": 1,
        }}}
        built = tiers.derived_tiers(
            "auto-strix", {"SIMPLE": [], "MEDIUM": []}, ladders,
            {"budget": {"code": 80}, "primary": {"code": 80}},
            {"in": 24, "out": 6}, lambda tier, model: True, merged={"agentic": "code"},
        )
        self.assertEqual(built["MEDIUM"], [("anchor", "low")])

    def test_widened_slack_receipt_admits_the_kept_member(self):
        # Floor 20, resolution 1, A at 20 and 21, B at 18. One measured step
        # of slack does not reach B; the single-member widening retry does.
        # B stays in the published tier and its receipt says admitted, while
        # the first solve's floor qualification is kept.
        mix = {"in": 24.0, "out": 6.0}
        ladders = {
            "A": {
                "low": {"index": 20.0, "in": 1.0, "out": 1.0},
                "high": {"index": 21.0, "in": 2.0, "out": 2.0},
            },
            "B": {"low": {"index": 18.0, "in": 0.5, "out": 0.5}},
        }
        constraints = []
        built = tiers.derived_tiers(
            "auto", {tiers.T_CHAT: []}, ladders, {"budget": 20.0},
            mix, lambda tier, model: True, constraints=constraints,
        )
        names = [model for model, _ in built[tiers.T_CHAT]]
        self.assertIn("A", names)
        self.assertIn("B", names)
        by_model = {item["model"]: item for item in constraints[0]["members"]}
        self.assertTrue(by_model["B"]["admitted"])
        self.assertFalse(by_model["B"]["floor_qualified"])
        self.assertTrue(by_model["A"]["floor_qualified"])
        self.assertEqual(constraints[0]["kept"], names)

    def test_widened_retry_reports_the_floor_it_admitted_at(self):
        # Same roster as the widened-slack receipt. The widened solve admits B
        # at floor - (slack + step) = 18. Nothing was unavailable, so the report
        # must not call this an availability relaxation, and the floor it states
        # must be the one B cleared, not the best live score (21).
        mix = {"in": 24.0, "out": 6.0}
        ladders = {
            "A": {
                "low": {"index": 20.0, "in": 1.0, "out": 1.0},
                "high": {"index": 21.0, "in": 2.0, "out": 2.0},
            },
            "B": {"low": {"index": 18.0, "in": 0.5, "out": 0.5}},
        }
        gaps, constraints = [], []
        built = tiers.derived_tiers(
            "auto", {tiers.T_CHAT: []}, ladders, {"budget": 20.0},
            mix, lambda tier, model: True, constraints=constraints, gaps=gaps,
        )
        self.assertEqual([model for model, _ in built[tiers.T_CHAT]], ["A", "B"])
        self.assertEqual(constraints[0]["kept"], ["A", "B"])
        self.assertEqual(constraints[0]["relaxed"], tiers.RESOLUTION_WIDENED)
        self.assertEqual(constraints[0]["relaxed_floor"], 18.0)
        widened = [gap for gap in gaps if gap.get("relaxed")]
        self.assertEqual(len(widened), 1)
        self.assertEqual(widened[0]["relaxed"], tiers.RESOLUTION_WIDENED)
        self.assertEqual(widened[0]["relaxed_floor"], 18.0)
        json.dumps(constraints[0])

    def test_routers_refills_a_template_tier_before_the_contract_filters_it(self):
        # The template's only member is unavailable and an image model, so the
        # output contract would remove it. Availability runs first: the live
        # chat sibling refills the tier, and the contract pass then checks the
        # refilled member instead of deleting the whole tier. The catch-all
        # tier inherits tools=True, so the sibling carries a verified round-trip.
        ladders = {
            "budget": {"high": {"index": 20.0, "in": 1.0, "out": 1.0}},
            "sibling": {"low": {"index": 14.0, "in": 0.1, "out": 0.1}},
        }
        verified = {"status": contracts.SUPPORTED, "verified": True}
        evidence = contracts.inventory([
            {"model_name": "budget", "model_info": {"id": "budget", "mode": "image"}},
            {"model_name": "sibling", "model_info": {
                "id": "sibling", "mode": "chat", "tool_calling": verified,
            }},
        ])
        built = tiers.routers(
            "budget", "budget", "budget", "budget", (),
            ladders=ladders, unavailable={"budget"}, evidence=evidence,
        )
        chat = built["auto"][tiers.T_CHAT]
        self.assertEqual([model for model, _ in chat], ["sibling"])

    def test_routers_refills_an_unavailable_template_without_evidence(self):
        # No floors and no evidence: grow must keep the unavailable seed so
        # the availability pass sees an emptied tier, not one that was empty.
        ladders = {
            "dead": {"high": {"index": 20.0, "in": 1.0, "out": 1.0}},
            "sibling": {"low": {"index": 14.0, "in": 0.1, "out": 0.1}},
        }
        built = tiers.routers(
            "dead", "dead", "dead", "dead", (),
            ladders=ladders, unavailable={"dead"},
        )
        self.assertEqual(built["auto"].get(tiers.T_CHAT), [("sibling", "low")])

    def test_missing_deployment_evidence_does_not_mask_an_unavailable_seed(self):
        ladders = {
            "dead": {"high": {"index": 20.0, "in": 1.0, "out": 1.0}},
            "unregistered": {"medium": {"index": 20.0, "in": 1.0, "out": 1.0}},
            "sibling": {"low": {"index": 14.0, "in": 0.1, "out": 0.1}},
        }
        verified = {"status": contracts.SUPPORTED, "verified": True}
        evidence = contracts.inventory([
            {"model_name": name, "model_info": {
                "id": name, "mode": "chat", "tool_calling": verified,
            }} for name in ("dead", "sibling")
        ])
        gaps = []
        built = tiers.routers(
            "unregistered", "dead", "dead", "dead",
            ladders=ladders, unavailable={"dead"}, evidence=evidence, gaps=gaps,
        )
        self.assertEqual(built["auto"].get(tiers.T_CHAT), [("sibling", "low")])
        chat_gaps = [gap for gap in gaps if gap["router"] == "auto" and gap["tier"] == tiers.T_CHAT]
        self.assertEqual([gap["relaxed"] for gap in chat_gaps], [tiers.AVAILABILITY_RELAXED])

    def test_contract_only_failure_does_not_relax_a_template_floor(self):
        ladders = {"live": {"low": {"index": 14.0, "in": 0.1, "out": 0.1}}}
        evidence = contracts.inventory([{
            "model_name": "live", "model_info": {
                "id": "live", "mode": "chat",
                "tool_calling": {"status": contracts.SUPPORTED, "verified": True},
            },
        }])
        gaps = []
        built = tiers.routers(
            "unregistered", "unregistered", "unregistered", "unregistered",
            ladders=ladders, unavailable={"unrelated"}, evidence=evidence, gaps=gaps,
        )
        self.assertNotIn(tiers.T_CHAT, built["auto"])
        self.assertFalse(any(gap.get("relaxed") and gap["tier"] == tiers.T_CHAT for gap in gaps))

    def test_growth_can_fill_the_original_cell_without_relaxation(self):
        ladders = {
            "dead": {"high": {"index": 20.0, "in": 1.0, "out": 1.0}},
            "peer": {"low": {"index": 20.0, "in": 0.1, "out": 0.1}},
            "stronger": {"low": {"index": 30.0, "in": 0.2, "out": 0.2}},
        }
        for limit in (None, 1):
            with self.subTest(limit=limit):
                gaps = []
                built = tiers.routers(
                    "dead", "dead", "dead", "dead", ladders=ladders,
                    unavailable={"dead"}, per_tier=limit, gaps=gaps,
                )
                self.assertEqual(built["auto"][tiers.T_CHAT], [("peer", "low")])
                self.assertFalse(any(gap.get("relaxed") and gap["tier"] == tiers.T_CHAT
                                     for gap in gaps))

    def test_bounded_growth_counts_only_live_members(self):
        ladders = {
            "dead": {"high": {"index": 10.0, "in": 1.0, "out": 1.0}},
            "incumbent": {"medium": {"index": 20.0, "in": 0.4, "out": 0.4}},
            "peer": {"low": {"index": 20.0, "in": 0.2, "out": 0.2}},
            "below": {"low": {"index": 10.0, "in": 0.1, "out": 0.1}},
        }
        built = tiers.routers(
            "incumbent", "dead", "dead", "dead", ladders=ladders,
            unavailable={"dead"}, per_tier=2,
        )
        self.assertCountEqual(built["auto"][tiers.T_CHAT], [
            ("incumbent", "medium"), ("peer", "low"),
        ])

    def test_grown_tier_receipt_keeps_only_published_available_members(self):
        ladders = {
            "dead": {"high": {"index": 20.0, "in": 1.0, "out": 1.0}},
            "peer": {"low": {"index": 20.0, "in": 0.1, "out": 0.1}},
        }
        receipts = []
        built = tiers.routers(
            "dead", "dead", "dead", "dead", ladders=ladders,
            floors={"budget": 20.0}, unavailable={"dead"}, constraints=receipts, per_tier=1,
        )
        self.assertEqual(built["auto"][tiers.T_CHAT], [("peer", "low")])
        receipt = next(item for item in receipts
                       if item.get("router") == "auto" and item.get("tier") == tiers.T_CHAT)
        self.assertEqual(receipt["kept"], ["peer"])
        by_model = {item["model"]: item for item in receipt["members"]}
        self.assertFalse(by_model["dead"]["admitted"])
        self.assertTrue(by_model["dead"]["floor_qualified"])
        self.assertFalse(by_model["dead"]["available"])
        self.assertTrue(by_model["peer"]["admitted"])
        self.assertTrue(receipt["feasible"])

    def test_refilled_tier_receipt_includes_relaxed_admission_and_floor(self):
        ladders = {
            "dead": {"high": {"index": 20.0, "in": 1.0, "out": 1.0}},
            "peer": {"low": {"index": 14.0, "in": 0.1, "out": 0.1}},
        }
        receipts = []
        built = tiers.routers(
            "dead", "dead", "dead", "dead", ladders=ladders,
            unavailable={"dead"}, constraints=receipts,
        )
        self.assertEqual(built["auto"][tiers.T_CHAT], [("peer", "low")])
        receipt = next(item for item in receipts
                       if item.get("router") == "auto" and item.get("tier") == tiers.T_CHAT)
        self.assertEqual(receipt["kept"], ["peer"])
        self.assertEqual(receipt["relaxed"], tiers.AVAILABILITY_RELAXED)
        self.assertEqual(receipt["relaxed_floor"], 14.0)
        by_model = {item["model"]: item for item in receipt["members"]}
        self.assertFalse(by_model["dead"]["admitted"])
        self.assertTrue(by_model["peer"]["admitted"])

    def test_duplicate_router_receipts_each_match_the_final_tier(self):
        unavailable = {"dead"}
        tier_map = {"auto": {tiers.T_CHAT: [("live", "low")]}}
        receipts = [
            {"router": "auto", "tier": tiers.T_CHAT, "kept": ["dead"],
             "feasible": True, "members": [{"model": "dead", "admitted": True}]},
            {"router": "auto", "tier": tiers.T_CHAT, "kept": ["old"],
             "feasible": True, "members": [{"model": "old", "admitted": True}]},
            {"router": "auto", "tier": None, "feasible": False, "members": []},
        ]
        tiers._reconcile_tier_receipts(receipts, tier_map, unavailable)
        for receipt in receipts[:2]:
            self.assertEqual(receipt["kept"], ["live"])
            self.assertTrue(receipt["feasible"])
            self.assertFalse(receipt["members"][0]["admitted"])
        self.assertFalse(receipts[0]["members"][0]["available"])
        self.assertEqual(receipts[2], {
            "router": "auto", "tier": None, "feasible": False, "members": [],
        })

    def test_two_router_solves_preserve_each_solve_receipts(self):
        import copy

        ladders = {
            "task": {"medium": {"index": 30.0, "in": 0.1, "out": 0.1}},
            "aggregate": {"medium": {"index": 15.0, "in": 0.2, "out": 0.2}},
        }
        floors = {role: 20.0 for role in ("budget", "primary", "premium", "runner_up")}
        receipts = []
        first = tiers.routers(
            "task", "task", "task", "task", ladders={"task": ladders["task"]},
            floors=floors, unavailable={"unavailable"}, constraints=receipts,
        )
        self.assertEqual(first["auto"][tiers.T_CHAT], [("task", "medium")])
        first_receipts = copy.deepcopy(receipts)
        second = tiers.routers(
            "aggregate", "aggregate", "aggregate", "aggregate",
            ladders={"aggregate": ladders["aggregate"], "dead": {
                "high": {"index": 20.0, "in": 1.0, "out": 1.0},
            }},
            floors=floors, unavailable={"dead", "unavailable"}, constraints=receipts,
        )
        self.assertEqual(second["auto"][tiers.T_CHAT], [("aggregate", "medium")])
        self.assertEqual(receipts[:len(first_receipts)], first_receipts)
        second_chat = next(
            item for item in receipts[len(first_receipts):]
            if item.get("router") == "auto" and item.get("tier") == tiers.T_CHAT
        )
        self.assertEqual(second_chat["kept"], ["aggregate"])
        self.assertEqual(second_chat["relaxed_floor"], 15.0)
        self.assertEqual(second_chat["relaxed"], tiers.AVAILABILITY_RELAXED)

    def test_withheld_tier_receipt_preserves_the_unavailable_evidence(self):
        ladders = {"dead": {"high": {"index": 20.0, "in": 1.0, "out": 1.0}}}
        receipts = []
        built = tiers.routers(
            "dead", "dead", "dead", "dead", ladders=ladders,
            floors={"budget": 20.0}, unavailable={"dead"}, constraints=receipts,
        )
        self.assertNotIn(tiers.T_CHAT, built["auto"])
        receipt = next(item for item in receipts
                       if item.get("router") == "auto" and item.get("tier") == tiers.T_CHAT)
        self.assertEqual(receipt["kept"], [])
        self.assertFalse(receipt["feasible"])
        self.assertFalse(receipt["members"][0]["admitted"])
        self.assertTrue(receipt["members"][0]["floor_qualified"])
        self.assertFalse(receipt["members"][0]["available"])

    def test_free_and_unpriced_paid_rungs_set_only_eligible_refill_floors(self):
        ladders = {
            "dead": {"high": {"index": 20.0, "in": 1.0, "out": 1.0}},
            "unpriced": {"medium": {"index": 19.0, "in": None, "out": None}},
            "live": {"low": {"index": 14.0, "in": 0.1, "out": 0.1}},
        }
        for free, caps, expected, floor in (
            ((), None, [("live", "low")], 14.0),
            ((), (0.1, 0.1), [("live", "low")], 14.0),
            (("unpriced",), None, [("unpriced", "medium")], 19.0),
            (("unpriced",), (0.1, 0.1), [("unpriced", "medium")], 19.0),
        ):
            with self.subTest(free=free, caps=caps):
                picked, _, actual_floor = tiers._fill_live_siblings(
                    ladders, None, {"in": 24, "out": 6}, None,
                    tiers._admits("auto", tiers.T_CHAT, None, None, {"dead"}), {"dead"},
                    free_models=free, caps=caps,
                )
                self.assertEqual(actual_floor, floor)
                self.assertEqual(picked, expected)

        self.assertIsNone(tiers._best_live_floor({"unpriced": ladders["unpriced"]}, None))
        task_only = {"free": {"medium": {
            "index": None, "in": None, "out": None, "dims": {"code": 19.0},
        }}}
        picked, _, actual_floor = tiers._fill_live_siblings(
            task_only, None, {"in": 24, "out": 6}, None, None, (),
            free_models=("free",), dimensions=("code",),
        )
        self.assertEqual(actual_floor, {"code": 19.0})
        self.assertEqual(picked, [("free", "medium")])
        self.assertIsNone(tiers._best_live_floor(
            task_only, {"code": None}, free_models=("free",), caps=(0.1, 0.1),
        ))

        for free, expected, floor in (
            ((), [("live", "low")], {"code": 14.0}),
            (("unpriced",), [("unpriced", "medium")], {"code": 19.0}),
        ):
            with self.subTest(free=free, dimensions=("code",)):
                task_ladders = {
                    name: {effort: {**rung, "dims": {"code": rung["index"]}}
                           for effort, rung in variants.items()}
                    for name, variants in ladders.items()
                }
                picked, _, actual_floor = tiers._fill_live_siblings(
                    task_ladders, None, {"in": 24, "out": 6}, None,
                    tiers._admits("auto", tiers.T_CHAT, None, None, {"dead"}), {"dead"},
                    free_models=free, dimensions=("code",),
                )
                self.assertEqual(actual_floor, floor)
                self.assertEqual(picked, expected)

        gaps = []
        built = tiers.routers(
            "dead", "dead", "dead", "dead", ladders=ladders,
            unavailable={"dead"}, gaps=gaps,
        )
        self.assertEqual(built["auto"][tiers.T_CHAT], [("live", "low")])
        gap = next(item for item in gaps if item["router"] == "auto" and item["tier"] == tiers.T_CHAT)
        self.assertEqual(gap["relaxed_floor"], 14.0)

    def test_bounded_refill_reports_only_the_new_members_it_can_fit(self):
        ladders = {
            "dead": {"high": {"index": 20.0, "in": 1.0, "out": 1.0}},
            "cheap": {"low": {"index": 14.0, "in": 0.1, "out": 0.1}},
            "costly": {"low": {"index": 14.0, "in": 0.2, "out": 0.2}},
        }
        gaps = []
        built = tiers.routers(
            "dead", "dead", "dead", "dead", ladders=ladders,
            unavailable={"dead"}, per_tier=1, gaps=gaps,
        )
        self.assertEqual(built["auto"][tiers.T_CHAT], [("cheap", "low")])
        chat_gap = next(gap for gap in gaps if gap["router"] == "auto" and gap["tier"] == tiers.T_CHAT)
        self.assertEqual(chat_gap["kept"], ["cheap"])
        self.assertEqual(chat_gap["relaxed_floor"], 14.0)

    def test_template_refill_uses_a_supported_rung_for_the_relaxed_floor(self):
        ladders = {
            "dead": {"high": {"index": 20.0, "in": 1.0, "out": 1.0}},
            "sibling": {
                "medium": {"index": 16.0, "in": 0.2, "out": 0.2},
                "low": {"index": 14.0, "in": 0.1, "out": 0.1},
            },
        }
        gaps = []
        built = tiers.routers(
            "sibling", "dead", "dead", "dead",
            ladders=ladders, unavailable={"dead"}, effort_support={"sibling": {"low"}}, gaps=gaps,
        )
        self.assertEqual(built["auto"][tiers.T_CHAT], [("sibling", "low")])
        chat_gaps = [gap for gap in gaps if gap["router"] == "auto" and gap["tier"] == tiers.T_CHAT]
        self.assertEqual([gap["relaxed_floor"] for gap in chat_gaps], [14.0])

    def test_routers_refills_a_tier_grow_would_empty(self):
        # floors is None and evidence is None, so derived_tiers never runs.
        # The template names only an unavailable member. grow must not delete
        # it before the availability refill, or the text tier disappears even
        # though a live ladder sibling exists. No auto fallback is added.
        ladders = {
            "budget": {"high": {"index": 20.0, "in": 1.0, "out": 1.0}},
            "sibling": {"low": {"index": 14.0, "in": 0.1, "out": 0.1}},
        }
        built = tiers.routers(
            "budget", "budget", "budget", "budget", (),
            ladders=ladders, unavailable={"budget"},
        )
        chat = built["auto"][tiers.T_CHAT]
        self.assertIn("sibling", [model for model, _ in chat])
        self.assertNotIn("budget", [model for model, _ in chat])
        self.assertNotIn("fallbacks", built)

    def test_template_refill_keeps_the_tier_price_cap(self):
        ladders = {
            "dead": {"high": {"index": 20.0, "in": 1.0, "out": 1.0}},
            "over-cap": {"low": {"index": 16.0, "in": 0.1, "out": 10.0}},
            "live": {"low": {"index": 10.0, "in": 0.01, "out": 0.01}},
        }
        gaps = []
        built = tiers.routers(
            "dead", "dead", "dead", "dead", ladders=ladders,
            caps={"budget": (0.1, 0.1)}, unavailable={"dead"}, gaps=gaps,
        )
        self.assertEqual(built["auto"][tiers.T_CHAT], [("live", "low")])
        note = next(g for g in gaps if g["router"] == "auto" and g["tier"] == tiers.T_CHAT)
        self.assertEqual(note["relaxed_floor"], 10.0)


if __name__ == "__main__":
    unittest.main()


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
