import unittest

from auto_router_pool import assign, optimize, pool
from auto_router_pool.quota import QuotaReading, scarcity, scarcity_map

WEEK = 7 * 86400
NOW = 1_000_000_000


def setUpModule():
    assign.set_token_mix({"in": 24.0, "out": 6.0})


def ladder(index, price=1.0):
    return {"medium": {"index": index, "in": price, "out": price}}


class ScarcityTest(unittest.TestCase):
    def test_sustainable_pace_charges_list_price(self):
        # Half the window left, half the time left: on pace.
        reading = QuotaReading(remaining=0.5, reset_at=NOW + WEEK / 2, window=WEEK)
        self.assertEqual(scarcity(reading, now=NOW), 1.0)

    def test_burning_faster_than_the_period_conserves_now(self):
        # 4% left with 6.6 of 7 days to reset: 96% was spent in 0.37 days,
        # a measured burn more than 400x the rate the remaining share
        # allows, so the model is charged at that overshoot, not at the
        # calendar pace of ~23.7x.
        reading = QuotaReading(remaining=0.04, reset_at=NOW + 6.63 * 86400, window=WEEK)
        self.assertGreater(scarcity(reading, now=NOW), 400.0)

    def test_fresh_window_drain_prices_the_measured_burn(self):
        # 2026-12-29: 68% used 87 minutes into a seven-day window. Pace
        # alone is ~3.1x; the measured burn is >200x the allowed rate.
        reading = QuotaReading(
            remaining=0.32, reset_at=NOW + WEEK - 87 * 60, window=WEEK)
        self.assertGreater(scarcity(reading, now=NOW), 200.0)

    def test_even_burn_is_not_penalised(self):
        # Half used at the halfway point: measured burn equals allowed.
        reading = QuotaReading(remaining=0.5, reset_at=NOW + WEEK / 2, window=WEEK)
        self.assertEqual(scarcity(reading, now=NOW), 1.0)

    def test_same_remaining_near_reset_is_cheap(self):
        # The same 4% one hour before reset is surplus, not scarcity.
        reading = QuotaReading(remaining=0.04, reset_at=NOW + 3600, window=WEEK)
        self.assertEqual(scarcity(reading, now=NOW), 1.0)

    def test_zero_remaining_is_infinite_and_stale_is_unmeasured(self):
        self.assertEqual(
            scarcity(QuotaReading(remaining=0.0, reset_at=NOW + WEEK, window=WEEK), now=NOW),
            float("inf"),
        )
        self.assertIsNone(
            scarcity(QuotaReading(remaining=0.04, reset_at=NOW - 1, window=WEEK), now=NOW)
        )
        self.assertIsNone(scarcity(None, now=NOW))

    def test_unmeasured_governed_inherits_pool_maximum_never_unlimited(self):
        readings = {
            "draining": QuotaReading(remaining=0.04, reset_at=NOW + 6.63 * 86400, window=WEEK),
            "blind": None,
        }
        compiled = scarcity_map(readings, now=NOW)
        self.assertEqual(compiled["blind"], compiled["draining"])
        self.assertGreater(compiled["blind"], 1.0)

    def test_nothing_measured_is_ineligible_not_unlimited(self):
        self.assertEqual(scarcity_map({"blind": None}, now=NOW), {"blind": None})


class AllocationTest(unittest.TestCase):
    def goal(self, quota):
        return optimize.Goal(
            names=["scarce", "plenty"],
            in_usd=[1.0, 2.0], out_usd=[0.0, 0.0], reason_usd=[0.0, 0.0],
            dims={"intel": [60.0, 60.0]}, floors={"intel": 55.0},
            quota=quota,
        )

    def test_low_remaining_model_loses_the_allocation(self):
        self.assertEqual(optimize.choose_model(self.goal([1.0, 1.0])), "scarce")
        self.assertEqual(optimize.choose_model(self.goal([23.7, 1.0])), "plenty")

    def test_unmeasured_and_exhausted_are_banned_columns(self):
        self.assertEqual(optimize.choose_model(self.goal([None, 1.0])), "plenty")
        self.assertEqual(
            optimize.choose_model(self.goal([float("inf"), 1.0])), "plenty")

    def test_roles_displace_the_draining_model(self):
        # Two roles, one draining model: scarcity gives the high-volume
        # role to the plentiful model and reserves the scarce one.
        def goal():
            return optimize.Goal(
                names=["astra", "sol"],
                in_usd=[1.0, 2.0], out_usd=[0.0, 0.0], reason_usd=[0.0, 0.0],
                dims={"intel": [60.0, 60.0]}, floors={"intel": 55.0},
                quota=[23.7, 1.0],
            )
        chosen = optimize.choose_pool(
            {"premium": goal(), "budget": goal()},
            volumes={"premium": 1.0, "budget": 100.0},
        )
        self.assertEqual(chosen["budget"], "sol")

    def test_roles_bar_an_unmeasured_governed_model(self):
        ladders = {
            "astra": ladder(62.0), "sol": ladder(57.0),
            "old": ladder(54.0), "cheap": ladder(40.0),
        }
        drained = assign.roles(ladders, quota={"astra": None})
        self.assertNotIn("astra", [value[0] for value in drained.values() if value])

    def test_tier_order_charges_scarcity_and_bans_unmeasured(self):
        ladders = {"astra": ladder(60.0), "sol": ladder(60.0, price=2.0)}
        picked = assign.members(ladders, 55.0, quota={"astra": 23.7})
        self.assertEqual([name for name, _ in picked], ["sol", "astra"])
        picked = assign.members(ladders, 55.0, quota={"astra": None})
        self.assertEqual([name for name, _ in picked], ["sol"])

    def test_classifier_and_default_skip_the_draining_model(self):
        candidates = {"astra": ladder(60.0), "sol": ladder(60.0, price=2.0)}
        rows = []
        name, _ = pool.pick_default(rows, candidates, [], floor=55.0,
                                    quota={"astra": 23.7})
        self.assertEqual(name, "sol")
        name, _ = pool.select_classifier(rows, candidates, floor=55.0,
                                         quota={"astra": 23.7})
        self.assertEqual(name, "sol")


    def test_relax_members_survives_exhausted_quota(self):
        ladders = {"astra": ladder(60.0), "sol": ladder(59.0, price=2.0)}
        report = assign.relax_members(
            ladders, 55.0, want=2, quota={"astra": float("inf")})
        self.assertNotIn("astra", [name for name, _ in report["members"]])


if __name__ == "__main__":
    unittest.main()
