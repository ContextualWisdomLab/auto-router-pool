"""Regression tests for the 2026-12-07 00:05-00:10 KST incident.

Every symptom shares one cause: ``auto`` was published with only media tiers
(image/video), its catch-all ``fallback_tier`` was an image tier, its
``default_model`` had every deployment blocked, and no fallback chain existed
for the router group. Chat then reached a video model, an image model, or a
group with "No deployments available".
"""
import unittest

from auto_router_pool import apply, live, tiers


def chat(name, blocked=False, mode="chat"):
    return {
        "model_name": name,
        "model_info": {"id": name + "-id", "mode": mode, "blocked": blocked,
                       "max_input_tokens": 500000},
        "litellm_params": {"model": "openai/" + name},
    }


def router(tier_map, default):
    built, configs = apply.build(tier_map)
    return {
        "model_name": "auto",
        "model_info": {"id": "auto-id"},
        "litellm_params": {"complexity_router_config": {
            "tiers": built, "tier_model_configs": configs, "default_model": default,
        }},
    }


MEDIA_ONLY = {
    tiers.T_VIDEO: [("grok-imagine-video", None)],
    tiers.T_IMAGE: [("gpt-image-2.5-sunburst", None)],
}


class FallbackTierTest(unittest.TestCase):
    def definitions(self, tier_map):
        return tiers.contract(tier_map, tiers.AUTO_DEFINITIONS, tiers.AUTO_EXAMPLES,
                              tiers.AUTO_PROMPT, tiers.T_CHAT)

    def test_video_and_image_only_map_has_no_catch_all(self):
        # Symptom 1 and 3: chat landed on /v1/videos and on an image model.
        self.assertIsNone(self.definitions(MEDIA_ONLY)["fallback_tier"])

    def test_catch_all_is_always_a_text_tier(self):
        mixed = {**MEDIA_ONLY, tiers.T_CODE: [("coder", "medium")]}
        self.assertEqual(self.definitions(mixed)["fallback_tier"], tiers.T_CODE)


class PlanRefusesMediaOnlyTest(unittest.TestCase):
    rows = [
        router({tiers.T_CODE: [("coder", "low")]}, "minimax-m3.1-flash"),
        chat("coder"), chat("grok-imagine-video", mode="video_generation"),
        chat("gpt-image-2.5-sunburst", mode="image_generation"),
        chat("minimax-m3.1-flash", blocked=True),
    ]

    def test_router_without_a_text_tier_is_not_published(self):
        refused = []
        changes = apply.plan(self.rows, {"auto": MEDIA_ONLY}, None, refused=refused)
        self.assertEqual(changes, [])
        self.assertEqual(refused, [{"router": "auto", "reason": "no_text_tier"}])

    def test_media_tiers_never_carry_reasoning_effort(self):
        # Symptom 3: UnsupportedParamsError reasoning.effort on an image model.
        _, configs = apply.build({**MEDIA_ONLY})
        for entries in configs.values():
            for entry in entries:
                self.assertNotIn("reasoning_effort", entry["litellm_params"])

    def test_blocked_default_is_replaced_by_a_live_text_member(self):
        # Symptom 2: default minimax-m3.1-flash had no unblocked deployment.
        changes = apply.plan(
            self.rows,
            {"auto": {tiers.T_CODE: [("coder", "low")], **MEDIA_ONLY}},
            None,
        )
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0]["config"]["default_model"], "coder")

    def test_live_default_is_kept(self):
        rows = [router({tiers.T_CODE: [("coder", "low")]}, "coder"), chat("coder")]
        for change in apply.plan(rows, {"auto": {tiers.T_CODE: [("coder", "low")]}}, None):
            self.assertNotIn("config", change)


class RouterFallbackTest(unittest.TestCase):
    rows = [
        router({tiers.T_CODE: [("coder", "low")]}, "minimax-m3.1-flash"),
        chat("coder"), chat("spare-a"), chat("spare-b"),
        chat("minimax-m3.1-flash", blocked=True),
        chat("gpt-image-2.5-sunburst", mode="image_generation"),
    ]

    def chains(self):
        terminals = {"chat": "spare-b"}
        return live.required(terminals, self.rows, {}, frozenset())

    def test_router_group_falls_back_to_a_chat_model(self):
        # Reported: "model group 'gpt-image-2.5-sunburst -> auto' had no fallback".
        chain = self.chains().get("auto")
        self.assertTrue(chain)
        self.assertEqual(chain[-1], "spare-b")

    def test_blocked_default_has_a_chat_chain(self):
        self.assertIn("minimax-m3.1-flash", self.chains())

    def test_no_chat_chain_reaches_a_media_group(self):
        kinds = live.group_kinds(self.rows)
        for source, targets in self.chains().items():
            for target in targets:
                self.assertEqual(kinds.get(target, "chat"), "chat", (source, target))


if __name__ == "__main__":
    unittest.main()
