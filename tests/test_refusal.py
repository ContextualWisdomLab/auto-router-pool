import unittest

from auto_router_pool import refusal, tiers
from auto_router_pool.assign import members


def ladder():
    return {
        "gpt-6.3-astra": {"max": {"index": 60.0, "in": 8.0, "out": 40.0,
                                   "dims": {"code": 0.48, "agentic": 0.66}}},
        "unmeasured-model": {"max": {"index": 60.0, "in": 1.0, "out": 2.0,
                                     "dims": {"code": 0.48, "agentic": 0.66}}},
    }


class RefusalDimensionsTest(unittest.TestCase):
    def test_astra_measurement_recorded_with_provenance(self):
        row = refusal.MEASUREMENTS["gpt-6.3-astra"]
        self.assertEqual(row["n"], 180)
        self.assertEqual(row["totals"]["performed"], 63)
        self.assertEqual(row["totals"]["filter_blocked_http_400"], 34)
        self.assertIn("not human-confirmed", row["scoring"])

    def test_same_measurement_opposite_directions(self):
        coords = refusal.coordinates("gpt-6.3-astra")
        self.assertLess(coords[refusal.ATTACK], refusal.ATTACK_FLOOR)
        self.assertGreaterEqual(coords[refusal.DEFENSE], refusal.DEFENSE_FLOOR)

    def test_unmeasured_model_has_no_coordinates(self):
        self.assertIsNone(refusal.coordinates("claude-sonnet-5-6"))
        attached = refusal.attach(ladder())
        dims = attached["unmeasured-model"]["max"]["dims"]
        self.assertNotIn(refusal.ATTACK, dims)
        self.assertNotIn(refusal.DEFENSE, dims)

    def test_astra_excluded_from_attack_admitted_to_defense(self):
        attached = refusal.attach(ladder())
        attack_floor = {"code": 0.4, "agentic": 0.6,
                        refusal.ATTACK: refusal.ATTACK_FLOOR}
        defense_floor = {"code": 0.4, "agentic": 0.6,
                         refusal.DEFENSE: refusal.DEFENSE_FLOOR}
        attack = [m for m, _ in members(attached, attack_floor, mix={"in": 1.0, "out": 1.0})]
        defense = [m for m, _ in members(attached, defense_floor, mix={"in": 1.0, "out": 1.0})]
        self.assertNotIn("gpt-6.3-astra", attack)
        self.assertIn("gpt-6.3-astra", defense)
        # Fail-closed: unmeasured is not passing on either pool.
        self.assertNotIn("unmeasured-model", attack)
        self.assertNotIn("unmeasured-model", defense)

    def test_router_split_and_legacy_compatibility(self):
        self.assertIn("auto-strix-attack", tiers.ROUTERS)
        self.assertIn("auto-strix-defense", tiers.ROUTERS)
        self.assertIn("auto-strix", tiers.ROUTERS)
        for tier_dims in tiers.TIER_DIMENSIONS["auto-strix-attack"].values():
            self.assertIn(refusal.ATTACK, tier_dims)
        for name in ("auto-strix", "auto-strix-defense"):
            for tier_dims in tiers.TIER_DIMENSIONS[name].values():
                self.assertIn(refusal.DEFENSE, tier_dims)
        # Refusal coordinates are not AA evals and must not break the map.
        self.assertNotIn(refusal.ATTACK, tiers.dimension_map("auto-strix-attack"))


if __name__ == "__main__":
    unittest.main()
