"""A tier is eligible only when the router's callers can use its operation.

Live symptom (2026-12-07 03:12 and 03:20 KST): the ``auto`` classifier placed
plain chat and ``/v1/responses`` requests, with tools and reasoning, in the image
and video tiers. The gateway then sent a chat call to an image or video
deployment and returned 400. The engine classifies ``messages`` / ``input`` and
nothing else, so no tier whose contract operation is not chat can serve a
request that reached a chat router (ADR 0002: contracts compile to ``x <= 0``).
"""
import unittest

from auto_router_pool import apply, assign, contracts, tiers


def setUpModule():
    assign.set_token_mix({"in": 24.0, "out": 6.0})


def build(**kwargs):
    kwargs.setdefault("specialized", {"image": ["painter"], "video": ["filmer"]})
    return tiers.routers("primary", "premium", "budget", "runner-up", (), **kwargs)


def row(name, identifier, mode="chat", **info):
    return {"model_name": name, "model_info": {"id": identifier, "mode": mode, **info}}


class ReachableTest(unittest.TestCase):
    def test_every_managed_router_is_called_with_chat(self):
        self.assertEqual(set(tiers.ROUTER_OPERATION), set(tiers.ROUTERS))
        for operation in tiers.ROUTER_OPERATION.values():
            self.assertEqual(operation, contracts.CHAT)

    def test_media_tiers_are_not_reachable_from_a_chat_router(self):
        # ``auto`` is the only router that ever carried media tiers.
        for tier in tiers.MEDIA_TIERS:
            self.assertFalse(tiers.reachable("auto", tier), tier)

    def test_text_tiers_are_reachable(self):
        for router, table in tiers.TIER_CONTRACTS.items():
            for tier, contract in table.items():
                if tier in tiers.MEDIA_TIERS:
                    continue
                self.assertEqual(contract["operation"], contracts.CHAT)
                self.assertTrue(tiers.reachable(router, tier), (router, tier))

    def test_a_tier_without_a_contract_states_no_operation(self):
        self.assertTrue(tiers.reachable("auto", "unlisted"))


class CompileTest(unittest.TestCase):
    def test_no_router_publishes_a_media_tier(self):
        for evidence in (None, contracts.inventory([
            row("primary", "p"), row("premium", "q"), row("budget", "b"),
            row("runner-up", "r"),
            row("painter", "i", mode="image_generation"),
            row("filmer", "v", mode="video_generation"),
        ])):
            built = build(evidence=evidence)
            for router, tier_map in built.items():
                self.assertFalse(
                    set(tier_map) & set(tiers.MEDIA_TIERS), (router, evidence is None)
                )
                members = {m for entries in tier_map.values() for m, _ in entries}
                self.assertFalse(members & {"painter", "filmer"}, router)

    def test_the_withheld_members_are_reported(self):
        excluded = []
        build(excluded=excluded)
        withheld = {
            (item["router"], item["tier"], item["model"]) for item in excluded
        }
        self.assertEqual(withheld, {
            ("auto", tiers.T_IMAGE, "painter"),
            ("auto", tiers.T_VIDEO, "filmer"),
        })
        for item in excluded:
            self.assertEqual(item["contract"], contracts.CONTRACT_VERSION)
            self.assertIn("operation", item["reasons"][0])

    def test_the_family_is_still_solved_for_the_report(self):
        solved = tiers.auto_tiers(
            "primary", "premium", "budget", "runner-up", (), None, None,
            {"image": ["painter"], "video": ["filmer"]},
        )
        self.assertEqual(solved[tiers.T_IMAGE], [("painter", None)])
        self.assertEqual(solved[tiers.T_VIDEO], [("filmer", None)])

    def test_the_classifier_label_set_has_no_media_tier(self):
        built = build()
        auto = tiers.policies(built)["auto"]
        names = [item["name"] for item in auto["tier_definitions"]]
        self.assertGreaterEqual(len(names), tiers.MIN_TIER_DEFINITIONS)
        self.assertEqual(set(names), set(built["auto"]))
        self.assertFalse(set(names) & set(tiers.MEDIA_TIERS))
        for example in auto["classification_examples"]:
            for tier in tiers.MEDIA_TIERS:
                self.assertFalse(example.endswith(tier), example)

    def test_the_prompt_never_tells_the_classifier_to_pick_a_media_tier(self):
        for tier in tiers.MEDIA_TIERS:
            self.assertNotIn(tier, tiers.AUTO_PROMPT)
            self.assertNotIn(tier, tiers.policies(build())["auto"]["classification_prompt"])
        # Every tier the prompt does name is one the router can publish.
        for tier in tiers.AUTO_DEFINITIONS:
            if tier in tiers.AUTO_PROMPT:
                self.assertTrue(tiers.reachable("auto", tier), tier)

    def test_the_fallback_slot_is_a_text_tier(self):
        policy = tiers.policies(build())["auto"]
        self.assertTrue(tiers.serves_text("auto", policy["fallback_tier"]))


class IntegrityTest(unittest.TestCase):
    def rows(self, live_tiers):
        return [
            row("chat-a", "a"),
            row("painter", "i", mode="image_generation"),
            {
                "model_name": "auto",
                "litellm_params": {"complexity_router_config": {"tiers": live_tiers}},
                "model_info": {"mode": "chat"},
            },
        ]

    def test_a_live_media_tier_on_a_chat_router_is_reported(self):
        report = apply.tier_integrity(
            self.rows({tiers.T_CHAT: ["chat-a"], tiers.T_IMAGE: ["painter"]}), ("auto",)
        )
        self.assertFalse(report["ok"])
        self.assertEqual(
            report["routers"]["auto"]["unreachable_tiers"],
            [{"tier": tiers.T_IMAGE, "operation": contracts.IMAGES,
              "router_operation": contracts.CHAT}],
        )
        self.assertTrue(any(tiers.T_IMAGE in issue for issue in report["issues"]))

    def test_a_text_only_map_has_nothing_unreachable(self):
        report = apply.tier_integrity(self.rows({tiers.T_CHAT: ["chat-a"]}), ("auto",))
        self.assertEqual(report["routers"]["auto"]["unreachable_tiers"], [])


if __name__ == "__main__":
    unittest.main()
