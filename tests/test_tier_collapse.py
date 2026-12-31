"""Regression tests for the 2026-12-28 single-model tier collapse.

That night every tier, the default model and the classifier became one weak
free model. Four causes combined: construct-measured models without an
aggregate index were discarded as unrated, anchor floors clamped to the
weakest available model, unmeasured free quota kept scarcity multiplier 1,
and an infeasible tick kept the previous live map. Each test here pins one
of those causes shut. See ADR 0026.
"""

import unittest

from auto_router_pool import assign, cli, contracts, pool, quota, tiers


def setUpModule():
    assign.set_token_mix({"in": 24.0, "out": 6.0})


def construct(value, price=1.0):
    """One rung measured on constructs, with no aggregate index."""
    return {
        "high": {
            "index": None,
            "in": price,
            "out": price,
            "dims": {"instruction": value, "reasoning": value - 5.0},
        }
    }


def indexed(value, price=1.0):
    return {"high": {"index": value, "in": price, "out": price}}


def roster():
    return {
        "strong": construct(90.0, price=4.0),
        "mid": construct(75.0, price=2.0),
        "light": construct(60.0, price=1.0),
        "tiny": construct(45.0, price=0.5),
        "free-weak": indexed(12.5, price=0.0),
    }


class ConstructMeasuredRolesTest(unittest.TestCase):
    def test_construct_measured_models_fill_distinct_roles(self):
        plans = assign.roles(roster())
        models = {role: value[0] for role, value in plans.items() if value}
        self.assertEqual(len(models), 4)
        self.assertEqual(len(set(models.values())), 4)
        # The weak free model may hold the budget role, which is defined as
        # the weakest measured model. It must not hold the higher roles,
        # whose floors are construct vectors it never measured.
        self.assertEqual(models["budget"], "free-weak")
        for role in ("premium", "primary", "runner_up"):
            self.assertNotEqual(models[role], "free-weak")

    def test_quota_exhaustion_keeps_tier_distinction(self):
        # The two strongest subscription models are exhausted. The remaining
        # construct-measured models must still differentiate the roles
        # instead of collapsing onto the free model.
        plans = assign.roles(
            roster(),
            quota={"strong": float("inf"), "mid": float("inf"),
                   "free-weak": 3.3},
            unavailable={"strong", "mid"},
        )
        models = {role: value[0] for role, value in plans.items() if value}
        self.assertGreaterEqual(len(set(models.values())), 2)
        self.assertNotEqual(set(models.values()), {"free-weak"})

    def test_thin_roster_keeps_full_population_anchor_rank(self):
        # Only the weak free model can answer, but the full measured
        # population is stronger. Its floors must not clamp to the weak
        # model: unreachable roles stay unfilled and the gap names the
        # full-population anchor instead of publishing one model everywhere.
        gaps = []
        plans = assign.roles(
            {"free-weak": indexed(12.5, price=0.0)},
            anchor_ladders=roster(),
            gaps=gaps,
        )
        filled = {role: value[0] for role, value in plans.items() if value}
        self.assertNotEqual(len(filled), 4)
        self.assertTrue(
            any("anchor_from_full_population" in str(item.get("relaxed"))
                or "partial_roles" in str(item.get("relaxed"))
                for item in gaps),
            gaps,
        )

    def test_unpriced_model_holds_no_role(self):
        # At zero cost an unpriced construct model would win every role
        # its vector reaches. No measured price is banned, not free.
        plans = assign.roles({
            **roster(),
            "unpriced": {"high": {"index": None, "in": None, "out": None,
                                  "dims": {"instruction": 95.0,
                                           "reasoning": 90.0}}},
        })
        models = {value[0] for value in plans.values() if value}
        self.assertNotIn("unpriced", models)

    def test_members_reports_missing_aggregate_not_unrated(self):
        report = []
        picked = assign.members(
            {"light": construct(60.0)}, 50.0, report=report,
        )
        self.assertEqual(picked, [])
        self.assertEqual(report[0]["reason"], "missing_measure")
        self.assertIn("intel", report[0]["missing"])

    def test_members_admits_construct_model_on_construct_floor(self):
        picked = assign.members(
            {"light": construct(60.0)}, {"instruction": 50.0},
        )
        self.assertEqual(picked, [("light", "high")])


class FreeQuotaScarcityTest(unittest.TestCase):
    def test_unmeasured_free_quota_inherits_maximum_measured_scarcity(self):
        scarcity = quota.compile_scarcity(
            {"paid": 2.5}, governed={"paid"}, free={"free-weak"},
        )
        self.assertEqual(scarcity["free-weak"], 2.5)

    def test_free_scarcity_uses_demand_to_capacity_ratio(self):
        scarcity = quota.compile_scarcity(
            {"paid": 1.5}, governed={"paid"}, free={"free-weak"},
            demand_ratios={"free-weak": 132.0 / 40.0},
        )
        self.assertAlmostEqual(scarcity["free-weak"], 3.3)

    def test_unmeasured_free_quota_without_measurement_is_ineligible(self):
        scarcity = quota.compile_scarcity(
            {}, governed=set(), free={"free-weak"},
        )
        self.assertIsNone(scarcity["free-weak"])

    def test_free_group_without_rpm_ceiling_paces_at_one(self):
        # #276: subscription quota exhausted, so no measured scarcity
        # existed to inherit, and the free groups that still answered
        # declared no RPM ceiling. Their scarcity stayed unmeasured, the
        # classifier and default programs banned them, and every router
        # was refused. Unbounded capacity cannot be exceeded by measured
        # demand, so the multiplier is the sustainable pace.
        rows = [{
            "model_name": "free-weak",
            "model_info": {"id": "free-1"},
            "litellm_params": {},
        }]
        scarcity = cli.quota_scarcity(
            rows, {}, {}, free={"free-weak"}, demand_rpm=60.0,
        )
        self.assertEqual(scarcity["free-weak"], 1.0)


class ClassifierInstructionFloorTest(unittest.TestCase):
    def rows(self, *names):
        return [
            {"model_name": name,
             "model_info": {"id": name + "-1", "rpm": 100}}
            for name in names
        ]

    def test_instruction_measurement_beats_aggregate_index_alone(self):
        candidates = {
            "indexed-only": indexed(80.0, price=0.1),
            "instructed": construct(70.0, price=1.0),
        }
        model, _note = pool.select_classifier(
            self.rows("indexed-only", "instructed"), candidates, None,
            instruction_floor=50.0, min_rpm=10.0,
        )
        self.assertEqual(model, "instructed")

    def test_instruction_floor_replaces_the_aggregate_floor(self):
        # Live on 2026-12-29 the classifier reported a relaxed quality
        # floor because the budget aggregate index was passed beside the
        # instruction floor and the construct-measured winner has no
        # index to prove. The instruction coordinate is the floor.
        candidates = {"instructed": construct(70.0, price=1.0)}
        model, note = pool.select_classifier(
            self.rows("instructed"), candidates, 16.28,
            instruction_floor=50.0, min_rpm=10.0,
        )
        self.assertEqual(model, "instructed")
        self.assertFalse(note["capacity_relaxed"])

    def test_unpriced_model_is_not_the_cheapest_classifier(self):
        # Live on 2026-12-29 k-exaone had an instruction measurement and
        # no price anywhere, so it priced at zero and beat every priced
        # model that proved the floor. No price is infeasible, not free.
        candidates = {
            "unpriced": {"high": {"index": None, "in": None, "out": None,
                                  "dims": {"instruction": 70.0}}},
            "priced": construct(60.0, price=0.5),
        }
        model, _note = pool.select_classifier(
            self.rows("unpriced", "priced"), candidates, None,
            instruction_floor=50.0, min_rpm=10.0,
        )
        self.assertEqual(model, "priced")
        default, _note = pool.pick_default(
            self.rows("unpriced", "priced"), candidates, [],
            instruction_floor=50.0,
        )
        self.assertEqual(default, "priced")

    def test_measured_free_model_may_classify_unpriced(self):
        candidates = {
            "free": {"high": {"index": None, "in": None, "out": None,
                              "dims": {"instruction": 70.0}}},
            "priced": construct(60.0, price=0.5),
        }
        model, _note = pool.select_classifier(
            self.rows("free", "priced"), candidates, None,
            instruction_floor=50.0, min_rpm=10.0,
            free_models={"free"},
        )
        self.assertEqual(model, "free")

    def test_capacity_relaxation_is_reported(self):
        candidates = {"instructed": construct(70.0, price=1.0)}
        rows = [{"model_name": "instructed",
                 "model_info": {"id": "i1", "rpm": 40}}]
        model, note = pool.select_classifier(
            rows, candidates, None,
            instruction_floor=50.0, min_rpm=132.0,
        )
        self.assertEqual(model, "instructed")
        self.assertTrue(note["capacity_relaxed"])


class PartialTierFillTest(unittest.TestCase):
    def assigned(self):
        return {
            "premium": ("strong", "high", None, {"effort": "high"}),
            "primary": ("mid", "high", None, {"effort": "high"}),
            "runner_up": ("light", "high", None, {"effort": "high"}),
            "budget": ("tiny", "high", None, {"effort": "high"}),
        }

    def test_missing_tiers_fill_from_solved_roles_and_are_reported(self):
        gaps = []
        filled = tiers.fill_missing_tiers(
            {"auto": {}}, self.assigned(), gaps=gaps,
        )
        text_tiers = [
            tier for tier in filled["auto"]
            if tier not in tiers.MEDIA_TIERS
        ]
        self.assertTrue(text_tiers)
        models = {
            entries[0][0] for entries in filled["auto"].values() if entries
        }
        self.assertGreater(len(models), 1)
        self.assertTrue(
            all(item["relaxed"] == "partial_tier_fill" for item in gaps)
        )
        for media in tiers.MEDIA_TIERS:
            self.assertNotIn(media, filled["auto"])

    def test_missing_tier_fills_beside_publishable_tiers(self):
        # Live on 2026-12-29 auto published four tiers with the code and
        # complex-coding tiers absent and auto-classify published three
        # with COMPLEX absent: the caller only filled routers below the
        # minimum tier count. A missing defined tier fills beside the
        # measured tiers, which stay as measured.
        gaps = []
        measured = {
            "auto-classify": {
                "SIMPLE": [("tiny", "low")],
                "MEDIUM": [("tiny", "medium")],
                "REASONING": [("strong", "high")],
            },
        }
        filled = tiers.fill_missing_tiers(
            measured, self.assigned(), gaps=gaps,
        )
        self.assertEqual(
            filled["auto-classify"]["SIMPLE"], [("tiny", "low")])
        self.assertIn("COMPLEX", filled["auto-classify"])
        self.assertEqual(
            [model for model, _effort in filled["auto-classify"]["COMPLEX"]],
            ["mid", "strong"],
        )
        self.assertTrue(any(
            item["tier"] == "COMPLEX"
            and item["relaxed"] == "partial_tier_fill"
            for item in gaps
        ))

    def test_redundancy_withheld_tier_stays_withheld(self):
        # A scale filled COMPLEX and the redundancy rule withheld it as a
        # single point of failure. The partial fill must not resurrect it
        # with a weaker role fallback; it fills only tiers neither scale
        # could fill.
        filled = tiers.fill_missing_tiers(
            {"auto-classify": {"SIMPLE": [("tiny", "low")]}},
            self.assigned(),
            withheld={("auto-classify", "COMPLEX")},
        )
        self.assertNotIn("COMPLEX", filled["auto-classify"])
        self.assertIn("REASONING", filled["auto-classify"])

    def live_candidates(self):
        # Live-shaped roster at scarcity 100000: run cost times scarcity,
        # aggregate index per effort (2026-12-30).
        return {
            "astra": {"low": (120020.0, 38.63), "medium": (120020.0, 53.68),
                      "high": (120020.0, 57.64)},
            "sol": {"low": (30010.0, 35.91), "medium": (30010.0, 47.89),
                    "high": (30010.0, 51.06)},
            "terra": {"low": (15000.0, 25.02), "medium": (15000.0, 33.70),
                      "high": (15000.0, 37.93)},
            "luna": {"low": (1500.0, 8.92), "medium": (1500.0, 16.28),
                     "high": (1500.0, 18.77)},
        }

    def live_assigned(self):
        # Budget went to a free model with no measured ladder; the role
        # pair fill published astra on six of seven auto tiers.
        return {
            "premium": ("astra", "high", None, {"effort": "high"}),
            "primary": ("astra", "high", None, {"effort": "high"}),
            "runner_up": ("sol", "high", None, {"effort": "high"}),
            "budget": ("gemma", "low", None, {"effort": "low"}),
        }

    def test_partial_fill_takes_cheapest_pair_above_half_anchor(self):
        gaps = []
        filled = tiers.fill_missing_tiers(
            {"auto": {}}, self.live_assigned(),
            candidates=self.live_candidates(), gaps=gaps,
        )
        auto = filled["auto"]
        # Code tiers: terra plus sol, not astra pairs. Luna is below half
        # the astra anchor index and stays out despite being cheapest.
        self.assertEqual(
            [model for model, _ in auto[tiers.T_CODE]],
            ["terra", "sol"],
        )
        self.assertEqual(
            [model for model, _ in auto[tiers.T_CODE_LOW]],
            ["terra", "sol"],
        )
        # Conversation tier: reference is the weakest measured role model
        # (sol) because the budget anchor is unmeasured.
        self.assertEqual(
            [model for model, _ in auto[tiers.T_CHAT]],
            ["terra", "sol"],
        )
        astra_tiers = [
            tier for tier, entries in auto.items()
            if any(model == "astra" for model, _ in entries)
        ]
        # Only the frontier keeps astra; frontier-low fills cheapest too.
        self.assertEqual(astra_tiers, [tiers.FRONTIER])
        self.assertTrue(all(
            item["relaxed"] == "partial_tier_fill" for item in gaps
        ))

    def test_partial_fill_falls_back_to_role_pair_without_candidates(self):
        filled = tiers.fill_missing_tiers(
            {"auto": {}}, self.live_assigned(), candidates={},
        )
        self.assertEqual(
            [model for model, _ in filled["auto"][tiers.T_CODE]],
            ["astra", "sol"],
        )

    def test_vision_tier_fills_from_declared_vision_evidence(self):
        # #276: the measured vision groups timed out on the chat probe,
        # so the vision tier was missing and image requests had nowhere
        # to fall back to. Declared image-input evidence with a live
        # deployment fills the tier with two distinct groups.
        def eye(name):
            return {
                "model_name": name,
                "model_info": {
                    "id": name + "-1", "mode": "chat",
                    "supports_vision": True,
                },
            }

        smart_pool = eye("smart-pool")
        smart_pool["litellm_params"] = {"model": "auto_router/complexity_router"}
        alias_eye = eye("alias-eye")
        inventory = contracts.inventory([
            eye("__advisor_eye"), eye("auto"), eye("auto-advisor"), smart_pool,
            alias_eye, eye("eye-a"), eye("eye-b"), eye("eye-c"), {
                "model_name": "plain",
                "model_info": {"id": "plain-1", "mode": "chat"},
            },
        ])
        gaps = []
        filled = tiers.fill_missing_tiers(
            {"auto": {}}, self.assigned(),
            unavailable={"eye-a", "eye-b"},
            evidence=inventory, gaps=gaps,
            quota={"eye-b": float("inf")}, aliases={"alias-eye"},
        )
        self.assertEqual(
            [model for model, _ in filled["auto"][tiers.T_VISION]],
            ["eye-a", "eye-c"],
        )
        self.assertTrue(any(
            item["tier"] == tiers.T_VISION
            and item["relaxed"] == "vision_fallback_fill"
            for item in gaps
        ))

    def test_unavailable_role_model_is_not_used(self):
        filled = tiers.fill_missing_tiers(
            {"auto": {}}, self.assigned(), unavailable={"strong", "mid"},
        )
        models = {
            model
            for entries in filled["auto"].values()
            for model, _effort in entries
        }
        self.assertNotIn("strong", models)
        self.assertNotIn("mid", models)


class EffortBandSupportTest(unittest.TestCase):
    def test_seed_band_uses_highest_accepted_rung_below_it(self):
        # glm-5.3-flash accepts low/high/max; seeding it at medium/xhigh
        # made the writer refuse every router on 2026-12-29.
        support = {"glm": {"low", "high", "max"}}
        seeded = tiers.security_tiers(
            "glm", "glm", "glm", "glm", effort_support=support)
        efforts = {effort for entries in seeded.values() for _m, effort in entries}
        self.assertLessEqual(efforts, {"low", "high", "max"})
        self.assertIn(("glm", "low"), seeded["SIMPLE"])
        self.assertIn(("glm", "high"), seeded["REASONING"])


if __name__ == "__main__":
    unittest.main()
