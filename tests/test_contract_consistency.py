"""The classifier contract and the tier map come from one published list.

Live ``auto`` on 2026-12-20 published four tiers and four definitions, while its
``classification_prompt`` still told the classifier to choose
"복잡한 코딩·시스템 설계·기업 지식 업무" and "최고난도 추론·심층 연구·복잡한 장기 작업",
neither of which the router carried. The prompt was a fixed constant; only the
definitions were filtered to the published tiers.
"""
import copy
import unittest

from auto_router_pool import apply, tiers
from test_apply import FakeClient, model

LIVE_TIERS = (tiers.T_CODE, tiers.T_VISION, tiers.T_CHAT, tiers.T_SIMPLE)
ALL_TEXT = (tiers.T_SIMPLE, tiers.T_CHAT, tiers.T_CODE, tiers.T_OPS,
            tiers.FRONTIER, tiers.T_VISION)


def tier_map(names):
    return {name: [(f"m{index}", "low")] for index, name in enumerate(names)}


class PromptFollowsPublishedTiersTest(unittest.TestCase):
    def test_the_live_four_tier_router_names_only_its_own_tiers(self):
        policy = tiers.policies({"label": tier_map(LIVE_TIERS)})["label"]
        prompt = policy["classification_prompt"]
        self.assertNotIn(tiers.T_OPS, prompt)
        self.assertNotIn(tiers.FRONTIER, prompt)
        for tier in LIVE_TIERS:
            self.assertIn(tier, prompt)
        config = {"tiers": dict.fromkeys(LIVE_TIERS, ["m"]), **policy}
        self.assertEqual(tiers.contract_errors(config), [])

    def test_the_fixed_prompt_on_a_four_tier_map_is_reported(self):
        # The exact live shape: four tiers, four definitions, six-tier prompt.
        policy = tiers.policies({"label": tier_map(LIVE_TIERS)})["label"]
        config = {"tiers": dict.fromkeys(LIVE_TIERS, ["m"]), **policy,
                  "classification_prompt": tiers.AUTO_PROMPT}
        self.assertEqual(
            tiers.contract_errors(config),
            [f"classification_prompt_names_unpublished:{tiers.T_OPS}|{tiers.FRONTIER}"],
        )

    def test_every_published_subset_yields_a_consistent_contract(self):
        from itertools import combinations

        for size in range(2, len(ALL_TEXT) + 1):
            for names in combinations(ALL_TEXT, size):
                with self.subTest(names=names):
                    policy = tiers.policies({"r": tier_map(names)})["r"]
                    config = {"tiers": dict.fromkeys(names, ["m"]), **policy}
                    self.assertEqual(tiers.contract_errors(config), [])
                    self.assertIn(policy["fallback_tier"], names)

    def test_the_fallback_sentence_names_the_chosen_slot(self):
        names = (tiers.T_SIMPLE, tiers.T_CODE)
        policy = tiers.policies({"r": tier_map(names)})["r"]
        self.assertEqual(policy["fallback_tier"], tiers.T_SIMPLE)
        self.assertIn(f"확신이 없으면 {tiers.T_SIMPLE}로 분류합니다",
                      policy["classification_prompt"])


class ContractErrorsTest(unittest.TestCase):
    def base(self):
        names = (tiers.T_SIMPLE, tiers.T_CHAT)
        policy = tiers.policies({"r": tier_map(names)})["r"]
        built, configs = apply.build(tier_map(names))
        return {"tiers": built, "tier_model_configs": configs, **policy}

    def test_each_divergence_is_named(self):
        config = self.base()
        self.assertEqual(tiers.contract_errors(config), [])
        broken: dict = copy.deepcopy(config)
        broken["tier_definitions"].append({"name": tiers.T_CODE, "description": "x"})
        broken["tier_model_configs"][tiers.T_OPS] = []
        broken["fallback_tier"] = tiers.FRONTIER
        broken["tier_model_configs"][tiers.T_SIMPLE] = [{"model_name": "other"}]
        self.assertEqual(tiers.contract_errors(broken), [
            f"definitions_without_tier:{tiers.T_CODE}",
            f"model_configs_without_tier:{tiers.T_OPS}",
            f"model_configs_disagree:{tiers.T_SIMPLE}",
            f"fallback_tier_unpublished:{tiers.FRONTIER}",
        ])


class FailClosedTest(unittest.TestCase):
    def test_apply_refuses_an_inconsistent_contract_before_any_patch(self):
        client = FakeClient([model("r", 400000, tiers={tiers.T_SIMPLE: ["a"]})])
        change = {
            "model_name": "r", "id": "r-id", "previous": {},
            "config": {"tiers": {tiers.T_SIMPLE: ["a"]},
                       "classification_prompt": tiers.AUTO_PROMPT},
            "litellm_params": {},
        }
        with self.assertRaisesRegex(RuntimeError, "contract inconsistent"):
            apply.apply(client, [change])
        self.assertEqual(client.patches, [])

    def test_plan_rederives_the_contract_from_the_serialized_tiers(self):
        # A stale contract (all six tiers) handed to plan with a four-tier map
        # is rebuilt from the tiers being written, never published as given.
        live = tier_map(LIVE_TIERS)
        stale = tiers.policies({"r": tier_map(ALL_TEXT)})["r"]
        rows = [model("r", 400000)] + [
            model(name, 400000, mode="chat") for entries in live.values()
            for name, _ in entries
        ]
        refused = []
        changes = apply.plan(rows, {"r": live}, "m0", extras={"r": stale},
                             refused=refused)
        self.assertEqual(refused, [])
        config = changes[0]["config"]
        self.assertEqual(tiers.contract_errors(config), [])
        self.assertEqual(
            [item["name"] for item in config["tier_definitions"]], list(LIVE_TIERS)
        )


if __name__ == "__main__":
    unittest.main()


class PrevalidationTest(unittest.TestCase):
    def test_apply_rejects_the_whole_list_before_the_first_patch(self):
        # An invalid change later in the list must never leave an earlier
        # valid one applied without readback or rollback.
        client = FakeClient([model("r", 400000, tiers={tiers.T_SIMPLE: ["a"]})])
        def change(name, identifier, prompt):
            return {
                "model_name": name, "id": identifier, "previous": {},
                "config": {"tiers": {tiers.T_SIMPLE: ["a"]},
                           "classification_prompt": prompt},
                "litellm_params": {},
            }
        good = change("r", "r-id", tiers.policies(
            {"r": {tiers.T_SIMPLE: [("a", "low")]}})["r"]["classification_prompt"])
        bad = change("s", "s-id", tiers.AUTO_PROMPT)
        with self.assertRaisesRegex(RuntimeError, "contract inconsistent for s"):
            apply.apply(client, [good, bad])
        self.assertEqual(client.patches, [])
