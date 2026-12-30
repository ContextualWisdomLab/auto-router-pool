import unittest

from auto_router_pool import assign, tiers


def setUpModule():
    assign.set_token_mix({"in": 24.0, "out": 6.0})
    assign.set_reasoning_multipliers(
        {"low": 0.4, "medium": 1.0, "high": 2.5, "max": 5.0})


def rung(index, price, dims=None):
    entry = {"index": index, "in": price, "out": price}
    if dims:
        entry["dims"] = dims
    return entry


class EffortBandTest(unittest.TestCase):
    """auto exists to adapt effort; a solution that answers an easy
    request with an advanced model at high effort violates the principle
    even when the model itself is the right one."""

    def test_advanced_model_enters_low_band_at_low(self):
        ladders = {
            "astra": {
                "low": rung(50.0, 8.0),
                "high": rung(60.0, 8.0),
                "max": rung(62.0, 8.0),
            },
            "weak": {"max": rung(51.0, 0.5)},
        }
        picked = assign.members(ladders, 48.0, effort_cap="low")
        self.assertIn(("astra", "low"), picked)
        self.assertNotIn(("astra", "high"), picked)
        self.assertNotIn(("astra", "max"), picked)

    def test_easy_tier_never_publishes_high_effort(self):
        ladders = {
            "astra": {"low": rung(50.0, 8.0), "high": rung(60.0, 8.0)},
            "cheap": {"low": rung(30.0, 0.1), "high": rung(55.0, 0.1)},
        }
        picked = assign.members(ladders, 28.0, effort_cap="low")
        self.assertTrue(all(effort == "low" for _, effort in picked))

    def test_relaxation_does_not_readmit_over_band_rung(self):
        ladders = {
            "astra": {"low": rung(50.0, 8.0), "max": rung(62.0, 8.0)},
        }
        report = assign.relax_members(
            ladders, 55.0, want=1, effort_cap="low")
        # The floor may relax to the low rung, reported; the max rung
        # above the band never re-enters.
        self.assertNotIn(("astra", "max"), report["members"])

    def test_anchor_floor_is_measured_at_the_band(self):
        ladders = {
            "astra": {
                "low": rung(50.0, 8.0, {"code": 40.0, "agentic": 45.0}),
                "max": rung(62.0, 8.0, {"code": 90.0, "agentic": 92.0}),
            },
        }
        low = assign.anchor_scores(ladders, "astra", effort_cap="low")
        self.assertEqual(low, {"code": 40.0, "agentic": 45.0})

    def test_partial_fill_answers_at_the_band_not_the_peak(self):
        assigned = {
            "budget": ("tiny", None, None, {"effort": "max"}),
            "runner_up": ("sol", None, None, {"effort": "max"}),
            "primary": ("sol", None, None, {"effort": "max"}),
            "premium": ("astra", None, None, {"effort": "max"}),
        }
        filled = tiers.fill_missing_tiers({"auto": {}}, assigned)
        self.assertEqual(
            dict(filled["auto"][tiers.T_CODE_LOW]),
            {"sol": "low", "astra": "low"})
        self.assertEqual(
            dict(filled["auto"][tiers.FRONTIER_LOW]),
            {"astra": "low", "sol": "low"})
        classify = tiers.fill_missing_tiers({"auto-classify": {}}, assigned)
        self.assertTrue(all(
            effort in ("low", "medium", "high")
            for effort in dict(classify["auto-classify"]["COMPLEX"]).values()))

    def test_every_auto_tier_has_an_effort_band(self):
        for tier in tiers.TIER_FLOORS["auto"]:
            self.assertIsNotNone(tiers.effort_cap("auto", tier), tier)
        self.assertEqual(tiers.effort_cap("auto", tiers.FRONTIER_LOW), "low")
        self.assertEqual(tiers.effort_cap("auto", tiers.T_CODE_LOW), "low")
        self.assertEqual(tiers.effort_cap("auto", tiers.T_SIMPLE), "low")


class ClassifierBoundaryTest(unittest.TestCase):
    def test_boundary_cases_are_defined(self):
        definitions = tiers.AUTO_DEFINITIONS
        self.assertIn("SQL 디버깅", definitions[tiers.T_CODE_LOW])
        self.assertIn("GitHub PR", definitions[tiers.T_CODE])
        self.assertIn("침해 사고", definitions[tiers.FRONTIER_LOW])
        self.assertIn("침해 사고", definitions[tiers.FRONTIER])
        # Frontier is decidable: criteria plus explicit non-examples.
        self.assertIn("둘 이상", definitions[tiers.FRONTIER])
        self.assertIn("최고난도가 아닙니다", definitions[tiers.FRONTIER])

    def test_prompt_names_the_low_bands(self):
        prompt = tiers.classifier_prompt(
            [tiers.T_SIMPLE, tiers.T_CHAT, tiers.T_CODE_LOW, tiers.T_CODE,
             tiers.T_OPS, tiers.FRONTIER_LOW, tiers.FRONTIER],
            tiers.T_CHAT)
        self.assertIn(tiers.T_CODE_LOW, prompt)
        self.assertIn(tiers.FRONTIER_LOW, prompt)


if __name__ == "__main__":
    unittest.main()


class BlockedClassifierTest(unittest.TestCase):
    def test_all_blocked_group_is_never_classifier_or_default(self):
        from auto_router_pool import pool
        rows = [
            {"model_name": "blocked-cheap",
             "model_info": {"blocked": True, "mode": "chat"},
             "litellm_params": {}},
            {"model_name": "live",
             "model_info": {"blocked": False, "mode": "chat"},
             "litellm_params": {}},
        ]
        candidates = {
            "blocked-cheap": {"low": rung(50.0, 0.01, {"instruction": 50.0})},
            "live": {"low": rung(50.0, 1.0, {"instruction": 50.0})},
        }
        model, _ = pool.select_classifier(
            rows, candidates, instruction_floor=10.0)
        self.assertEqual(model, "live")
        name, _ = pool.pick_default(
            rows, candidates, [], instruction_floor=10.0)
        self.assertEqual(name, "live")

    def test_sole_high_rung_publishes_at_the_band(self):
        ladders = {
            "only-high": {"high": rung(60.0, 1.0, {"code": 50.0, "agentic": 50.0})},
            "peer": {"high": rung(60.0, 2.0, {"code": 50.0, "agentic": 50.0})},
        }
        result = tiers.derived_tiers(
            "auto", {tiers.T_CODE_LOW: [("only-high", "high")]}, ladders,
            {"primary": {"code": 40.0, "agentic": 40.0}}, None,
            lambda *_: True)
        self.assertTrue(all(
            effort == "low" for _, effort in result[tiers.T_CODE_LOW]))
