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



class ScrapingAndPlaywrightPromptTest(unittest.TestCase):
    """Scraping/Playwright difficulty is judged in the classifier contract.

    Operator directive 2026-12-31 (#286): scraping and Playwright browser
    control are classified by remaining judgment, not page or click count.
    Software concerns (robots.txt, terms, rate limits, provenance) stay out
    of the prompt; they belong to the scraping software.
    """

    def test_definitions_and_examples_carry_scraping_and_playwright(self):
        self.assertIn("주어진 HTML", tiers.AUTO_DEFINITIONS[tiers.T_SIMPLE])
        self.assertIn("스크래핑이 아니며", tiers.AUTO_DEFINITIONS[tiers.T_CHAT])
        low = tiers.AUTO_DEFINITIONS[tiers.T_CODE_LOW]
        self.assertIn("페이지네이션 규칙이 이미 정해진 수집", low)
        self.assertIn("locator와 대기 조건이 이미 정해진", low)
        code = tiers.AUTO_DEFINITIONS[tiers.T_CODE]
        for phrase in ("새 사이트 구조", "Playwright", "agentic", "iframe",
                       "무한 스크롤", "접근성 트리"):
            self.assertIn(phrase, code)
        ops = tiers.AUTO_DEFINITIONS[tiers.T_OPS]
        for phrase in ("수집 파이프라인", "데이터 품질", "재로그인", "병렬 브라우저"):
            self.assertIn(phrase, ops)
        self.assertIn("시각 배치", tiers.AUTO_DEFINITIONS[tiers.T_VISION])
        self.assertIn("Playwright", tiers.AUTO_EXAMPLES[tiers.T_CODE_LOW])
        self.assertIn("Playwright", tiers.AUTO_EXAMPLES[tiers.T_CODE])
        self.assertIn("크롤러", code)
        self.assertIn("데이터 API 엔드포인트와 파라미터가 이미 알려져",
                      tiers.AUTO_DEFINITIONS[tiers.T_CODE_LOW])
        for phrase in ("JavaScript 렌더링", "네트워크 요청을 추적", "자리표시자",
                       "단순 추출이 아닙니다"):
            self.assertIn(phrase, code)
        self.assertIn("검색 조건 조합", ops)
        self.assertIn("JavaScript 실행 뒤 채워지는",
                      tiers.AUTO_EXAMPLES[tiers.T_CODE])
        self.assertIn("데이터 경로를 찾는 판단", tiers.AUTO_PROMPT)
        self.assertIn("AST 질의", tiers.AUTO_DEFINITIONS[tiers.T_CODE_LOW])
        for phrase in ("minified 번들의 AST", "소스맵", "역추적"):
            self.assertIn(phrase, code)
        for phrase in ("난독화", "동적 코드 생성", "WebAssembly", "실행 추적"):
            self.assertIn(phrase, ops)
        self.assertIn("AST를", tiers.AUTO_EXAMPLES[tiers.T_CODE])
        self.assertIn("정적 분석과 실행 추적", tiers.AUTO_EXAMPLES[tiers.T_OPS])
        self.assertIn("요청 기록 도구를 실행", tiers.AUTO_DEFINITIONS[tiers.T_CODE_LOW])
        self.assertIn("단일 엔드포인트의 API 클라이언트", code)
        for phrase in ("공개 API가 없는 웹사이트", "타입 있는 API 클라이언트",
                       "요청 서명", "장기 agentic"):
            self.assertIn(phrase, ops)
        self.assertIn("API 클라이언트를 작성하고 검증", tiers.AUTO_EXAMPLES[tiers.T_OPS])
        self.assertIn("AST 분석도 위 기준을 따로 충족할",
                      tiers.AUTO_DEFINITIONS[tiers.FRONTIER])

    def test_prompt_names_scraping_only_with_a_code_tier(self):
        with_code = tiers.classifier_prompt(
            [tiers.T_SIMPLE, tiers.T_CHAT, tiers.T_CODE_LOW, tiers.T_CODE],
            tiers.T_CHAT)
        self.assertIn("스크래핑·크롤링과 Playwright", with_code)
        self.assertIn("접근성 트리로 판단할 수 있는 Playwright 제어는 화면 해석이 아니며",
                      with_code)
        without_code = tiers.classifier_prompt(
            [tiers.T_SIMPLE, tiers.T_CHAT], tiers.T_CHAT)
        self.assertNotIn("스크래핑", without_code)
        self.assertNotIn("Playwright", without_code)

    def test_scraping_prompt_names_only_published_tiers(self):
        from itertools import combinations

        names_all = (tiers.T_SIMPLE, tiers.T_CHAT, tiers.T_CODE_LOW,
                     tiers.T_CODE, tiers.T_OPS, tiers.T_VISION)
        for size in range(1, len(names_all) + 1):
            for names in combinations(names_all, size):
                prompt = tiers.classifier_prompt(names, tiers.T_CHAT)
                for tier in tiers.TASK_TIERS:
                    if tier not in names:
                        self.assertNotIn(tier, prompt, (names, tier))

    def test_definitions_fit_the_gateway_description_limit(self):
        # The gateway rejects a tier_definitions description over 500
        # characters at write time (live rejection 2026-12-31, #286), so a
        # definition that outgrows it silently stops every publication.
        for tier, description in tiers.AUTO_DEFINITIONS.items():
            self.assertLessEqual(len(description), 500, tier)

    def test_software_concerns_stay_out_of_the_prompt(self):
        contract_text = tiers.AUTO_PROMPT + "".join(
            tiers.AUTO_DEFINITIONS.values()) + "".join(
            tiers.AUTO_EXAMPLES.values())
        for phrase in ("robots.txt", "이용약관", "rate limit", "출처 기록"):
            self.assertNotIn(phrase, contract_text)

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


if __name__ == "__main__":
    unittest.main()
