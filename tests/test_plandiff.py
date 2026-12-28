import unittest

from auto_router_pool import plandiff


class TierDiffTest(unittest.TestCase):
    def test_an_unchanged_plan_has_no_diff(self):
        plan = {"auto": {"code": [("a", "max"), ("b", "high")]}}
        self.assertEqual(
            plandiff.tier_diff(plan, plan),
            {"changed": False, "routers": {}},
        )

    def test_membership_rung_and_order_changes_are_reported_exactly(self):
        before = {
            "auto": {
                "code": [
                    ("old", "max"), ("keep", "high"), ("later", "low")
                ],
                "chat": [("same", "low")],
            },
            "auto-security": {"SIMPLE": [("gone", "low")]},
        }
        after = {
            "auto": {
                "code": [
                    ("later", "low"), ("keep", "max"), ("new", "low")
                ],
            }
        }
        diff = plandiff.tier_diff(before, after)
        self.assertTrue(diff["changed"])
        code = diff["routers"]["auto"]["code"]
        self.assertEqual(code["added"], ["new"])
        self.assertEqual(code["removed"], ["old"])
        self.assertEqual(
            code["changed"], [{"model": "keep", "from": "high", "to": "max"}]
        )
        self.assertTrue(code["reordered"])
        self.assertEqual(
            diff["routers"]["auto"]["chat"],
            {"added": [], "removed": ["same"], "changed": [], "reordered": False},
        )
        self.assertEqual(
            diff["routers"]["auto-security"]["SIMPLE"]["removed"], ["gone"]
        )
        # Deterministic: the same inputs serialise identically.
        self.assertEqual(diff, plandiff.tier_diff(before, after))

    def test_a_plan_stored_as_lists_diffs_the_same_as_tuples(self):
        before = {"auto": {"code": [["a", "max"]]}}
        after = {"auto": {"code": [("a", "max")]}}
        self.assertFalse(plandiff.tier_diff(before, after)["changed"])


class PriceSourceTest(unittest.TestCase):
    def test_authority_order_matches_the_price_ordering(self):
        ladders = {"ladder": {"max": {"index": 50, "in": 1, "out": 1}}}
        self.assertEqual(
            plandiff.price_source("ladder", "max", ladders, {}, {}, ()),
            "ladder",
        )
        self.assertEqual(
            plandiff.price_source(
                "ladder", "max", ladders, {"ladder": (1e-6, 2e-6)}, {}, ()
            ),
            "pinned",
        )
        self.assertEqual(
            plandiff.price_source(
                "ladder", "max", ladders, {}, {"ladder": 1e-9}, ()
            ),
            "measured",
        )
        self.assertEqual(
            plandiff.price_source("borrowed", "max", ladders, {}, {}, ("borrowed",)),
            "unpriced",
        )
        self.assertEqual(plandiff.price_source("absent"), "unpriced")


class RoleFeasibilityTest(unittest.TestCase):
    def rung(self, index, **dims):
        return {"effort": "max", "index": index, "dims": dims}

    def test_slack_missing_evidence_and_price_source_are_explicit(self):
        assigned = {
            "primary": (
                "good", None, 76.0, self.rung(76.0, code=76.0, agentic=72.0)
            ),
            "budget": ("blind", None, 50.0, self.rung(50.0, code=80.0)),
        }
        report = plandiff.role_feasibility(
            assigned,
            {
                "primary": {"code": 75.0, "agentic": 70.0},
                "budget": {"code": 75.0, "agentic": 70.0},
            },
            capacities={"good": {"tpm": 1000, "turns": 12}},
            rates={"good": {"rate": 0.95}},
            prices={"good": (1e-6, 2e-6)},
        )
        self.assertTrue(report["primary"]["feasible"])
        self.assertEqual(
            report["primary"]["slack"], {"agentic": 2.0, "code": 1.0}
        )
        self.assertEqual(
            report["primary"]["capacity"], {"tpm": 1000, "turns": 12}
        )
        self.assertEqual(report["primary"]["success"], 0.95)
        self.assertEqual(report["primary"]["price_source"], "pinned")
        self.assertFalse(report["budget"]["feasible"])
        self.assertEqual(report["budget"]["missing_evidence"], ["agentic"])

    def test_a_role_without_a_candidate_is_reported_not_filled(self):
        report = plandiff.role_feasibility({"runner_up": None}, {})
        self.assertEqual(
            report["runner_up"],
            {"feasible": False, "reason": "no admissible candidate"},
        )

    def test_a_role_with_no_floor_is_not_reported_feasible(self):
        # runner_up has no anchor floor, and an empty coordinate list is not a
        # pass: the receipt says why it could not verify the role.
        assigned = {
            "runner_up": ("m", None, 50.0, {"effort": "max", "dims": {}})
        }
        report = plandiff.role_feasibility(assigned, {})
        self.assertFalse(report["runner_up"]["feasible"])
        self.assertEqual(report["runner_up"]["reason"], "no floor for role")

    def test_feasibility_uses_the_unrounded_shortfall(self):
        # -0.0004 displays as -0.0 but is still below the floor; only a value at
        # or above the floor is feasible.
        assigned = {
            "primary": (
                "m", None, 50.0,
                {"effort": "max", "dims": {"code": 74.9996}},
            )
        }
        report = plandiff.role_feasibility(
            assigned, {"primary": {"code": 75.0}}
        )
        self.assertFalse(report["primary"]["feasible"])
        self.assertEqual(report["primary"]["slack"], {"code": -0.0})

    def test_the_linked_rung_supplies_the_measurement(self):
        # The assignment keeps the pre-link rung (no dims); the receipt reads
        # the linked rung for the same model and effort instead of calling every
        # coordinate missing.
        assigned = {
            "primary": ("m", None, 50.0, {"effort": "max", "index": 50.0})
        }
        report = plandiff.role_feasibility(
            assigned,
            {"primary": {"code": 75.0}},
            linked={"m": {"max": {"effort": "max", "dims": {"code": 76.0}}}},
        )
        self.assertTrue(report["primary"]["feasible"])
        self.assertEqual(report["primary"]["slack"], {"code": 1.0})


if __name__ == "__main__":
    unittest.main()
