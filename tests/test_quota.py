import unittest

from auto_router_pool import assign, optimize, pool
from auto_router_pool.quota import (
    DEMAND_PROFILE_KST, QuotaReading, allowance_curve, demand_cdf,
    scarcity, scarcity_map,
)

WEEK = 7 * 86400
NOW = 1_000_000_000


def setUpModule():
    assign.set_token_mix({"in": 24.0, "out": 6.0})


def ladder(index, price=1.0):
    return {"medium": {"index": index, "in": price, "out": price}}


class ScarcityTest(unittest.TestCase):
    def test_sustainable_pace_charges_the_daily_budget(self):
        # Half the window left, half the time left: on pace for the week,
        # but one run still spends against today's 1/7 share, so the
        # multiplier is the seven daily budgets in the window, not 1.
        reading = QuotaReading(remaining=0.5, reset_at=NOW + WEEK / 2, window=WEEK)
        self.assertEqual(scarcity(reading, now=NOW), 7.0)

    def test_fresh_window_charges_the_daily_budget_not_list_price(self):
        # 2026-12-29: at the reset the old formula returned 1 (used = 0,
        # pace = 1), so astra competed at list price in every tier and
        # the week was spent in a day. A full window is seven daily
        # budgets; the first run already spends against the first one.
        reading = QuotaReading(remaining=1.0, reset_at=NOW + WEEK, window=WEEK)
        self.assertEqual(scarcity(reading, now=NOW), 7.0)

    def test_daily_allowance_overshoot_is_priced_softly_not_blocked(self):
        # Elastic control: past the allowance curve the price rises
        # exponentially with daily budgets overspent instead of a hard
        # block until tomorrow. 15% one hour in is priced orders of
        # magnitude above the on-pace 7x, so allocation shrinks to
        # tiers nothing else fills, but it is finite: the remainder
        # spreads over the remaining period.
        over = QuotaReading(
            remaining=0.85, reset_at=NOW + WEEK - 3600, window=WEEK)
        self.assertGreater(scarcity(over, now=NOW), 100.0)
        self.assertLess(scarcity(over, now=NOW), float("inf"))
        under = QuotaReading(
            remaining=0.86, reset_at=NOW + WEEK - 3600, window=WEEK)
        self.assertGreater(scarcity(under, now=NOW), 100.0)
        self.assertLess(scarcity(under, now=NOW),
                        scarcity(over, now=NOW))
        inside = QuotaReading(
            remaining=0.95, reset_at=NOW + WEEK - 3600, window=WEEK)
        self.assertLess(scarcity(inside, now=NOW),
                        scarcity(under, now=NOW))

    def test_daily_allowance_renews_on_the_next_day(self):
        # 19% used 1.1 days in is inside the two-day allowance (2/7)
        # and inside the intraday curve bound for day two;
        # 30% is past it and waits for day three.
        inside = QuotaReading(
            remaining=0.81, reset_at=NOW + WEEK - 1.1 * 86400, window=WEEK)
        self.assertLess(scarcity(inside, now=NOW), float("inf"))
        past = QuotaReading(
            remaining=0.70, reset_at=NOW + WEEK - 1.1 * 86400, window=WEEK)
        self.assertGreater(scarcity(past, now=NOW), 100.0)
        self.assertLess(scarcity(past, now=NOW), float("inf"))

    def test_burning_faster_than_the_period_conserves_now(self):
        # 4% left with 6.6 of 7 days to reset: 96% was spent in 0.37 days,
        # far past the first day's 1/7 allowance, so the group is out
        # until the allowance catches up. A finite multiplier, however
        # large, still loses to a floor nothing else clears.
        reading = QuotaReading(remaining=0.04, reset_at=NOW + 6.63 * 86400, window=WEEK)
        self.assertGreater(scarcity(reading, now=NOW), 1000.0)
        self.assertLess(scarcity(reading, now=NOW), float("inf"))

    def test_fresh_window_drain_prices_the_measured_burn(self):
        # 2026-12-29: 68% used 87 minutes into a seven-day window. Pace
        # alone is ~3.1x and the measured burn >200x the allowed rate,
        # but 68% is 4.8 daily budgets: the cap, not the price, applies.
        reading = QuotaReading(
            remaining=0.32, reset_at=NOW + WEEK - 87 * 60, window=WEEK)
        self.assertGreater(scarcity(reading, now=NOW), 10000.0)
        self.assertLess(scarcity(reading, now=NOW), float("inf"))

    def test_burn_inside_the_daily_allowance_prices_the_overshoot(self):
        # 5% used one hour in is inside the intraday curve bound, so
        # the group stays eligible, charged at the measured burn and
        # the ahead-of-forecast factor: well above the on-pace 7x.
        reading = QuotaReading(
            remaining=0.95, reset_at=NOW + WEEK - 3600, window=WEEK)
        self.assertGreater(scarcity(reading, now=NOW), 10.0)
        self.assertLess(scarcity(reading, now=NOW), float("inf"))

    def test_even_burn_is_not_penalised_past_the_daily_budget(self):
        # Half used at the halfway point: measured burn equals allowed,
        # so the charge is exactly the daily-budget multiplier.
        reading = QuotaReading(remaining=0.5, reset_at=NOW + WEEK / 2, window=WEEK)
        self.assertEqual(scarcity(reading, now=NOW), 7.0)

    def test_same_remaining_near_reset_is_cheap(self):
        # The same 4% one hour before reset is surplus, not scarcity:
        # pace 0.149 charged in daily budgets is about 1.04, near list.
        reading = QuotaReading(remaining=0.04, reset_at=NOW + 3600, window=WEEK)
        self.assertAlmostEqual(scarcity(reading, now=NOW), 1.0417, places=3)

    def test_zero_remaining_is_infinite_and_stale_is_unmeasured(self):
        self.assertEqual(
            scarcity(QuotaReading(remaining=0.0, reset_at=NOW + WEEK, window=WEEK), now=NOW),
            float("inf"),
        )
        self.assertIsNone(
            scarcity(QuotaReading(remaining=0.04, reset_at=NOW - 1, window=WEEK), now=NOW)
        )
        self.assertIsNone(scarcity(None, now=NOW))

    def test_sub_day_window_past_allowance_bound_is_out(self):
        # 2027-01-01: Claude five_hour window 67% used two hours into
        # five (bound: elapsed share 40% plus 0.35h headroom = 47%).
        # Price alone cannot stop the drain in a tier only governed
        # models clear, so past the bound the model is out (x = 0)
        # until the elapsed share catches up.
        reading = QuotaReading(
            remaining=0.33, reset_at=NOW + 3 * 3600, window=5 * 3600)
        self.assertEqual(scarcity(reading, now=NOW), float("inf"))
        curve = allowance_curve(reading, now=NOW)
        self.assertAlmostEqual(curve["bound"], 0.47, places=9)

    def test_sub_day_window_inside_bound_prices_pace_and_burn(self):
        # 40% used two hours into five is on trajectory: pace and
        # burn both read 1, so the window charges list price. A
        # sub-day window holds no daily budgets to spread.
        reading = QuotaReading(
            remaining=0.60, reset_at=NOW + 3 * 3600, window=5 * 3600)
        self.assertAlmostEqual(scarcity(reading, now=NOW), 1.0, places=9)

    def test_sub_day_bound_releases_as_elapsed_share_catches_up(self):
        # The same 67% used three hours into five is exactly on the
        # bound (60% elapsed plus headroom): finite again, priced by
        # the measured burn, with no reset needed to release it.
        reading = QuotaReading(
            remaining=0.33, reset_at=NOW + 2 * 3600, window=5 * 3600)
        value = scarcity(reading, now=NOW)
        self.assertLess(value, float("inf"))
        self.assertGreater(value, 1.0)

    def test_sub_day_surplus_near_reset_is_not_confiscated(self):
        # 90% used with half an hour left is inside the bound
        # (90% elapsed plus headroom): the remainder stays usable
        # instead of being withheld until reset.
        reading = QuotaReading(
            remaining=0.10, reset_at=NOW + 1800, window=5 * 3600)
        self.assertLess(scarcity(reading, now=NOW), float("inf"))

    def test_unmeasured_governed_inherits_pool_maximum_never_unlimited(self):
        readings = {
            "draining": QuotaReading(remaining=0.04, reset_at=NOW + 6.63 * 86400, window=WEEK),
            "blind": None,
        }
        compiled = scarcity_map(readings, now=NOW)
        # The draining group is priced hugely but finitely (soft
        # overshoot); an unmeasured group inherits that price, never
        # unlimited.
        self.assertGreater(compiled["draining"], 1000.0)
        self.assertEqual(compiled["blind"], compiled["draining"])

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


    def test_fresh_astra_does_not_take_every_tier(self):
        # Reset morning, remaining 100%: scarcity is the daily-budget
        # multiplier (7), and a tier two sustainable models already
        # fill does not also admit the quota-governed model. Usage-based
        # routing shares traffic among a tier's deployments, so mere
        # membership is allocation; ordering last does not conserve.
        fresh = scarcity(
            QuotaReading(remaining=1.0, reset_at=NOW + WEEK, window=WEEK),
            now=NOW)
        ladders = {
            "astra": ladder(62.0),
            "plenty-a": ladder(60.0, price=2.0),
            "plenty-b": ladder(59.0, price=3.0),
        }
        for floor in (40.0, 50.0, 55.0):
            picked = assign.members(ladders, floor, quota={"astra": fresh})
            self.assertNotIn("astra", [name for name, _ in picked])
            self.assertEqual(
                sorted(name for name, _ in picked), ["plenty-a", "plenty-b"])
        # The tier only astra and one other model clear keeps astra:
        # reservation yields to redundancy, it does not empty a tier.
        picked = assign.members(ladders, 59.5, quota={"astra": fresh})
        self.assertIn("astra", [name for name, _ in picked])

    def test_grow_does_not_readmit_the_reserved_model(self):
        # Growth re-solves membership over the rest of the roster; a
        # reserved model seeded in the tier leaves once growth finds
        # two sustainable members for the same cell.
        ladders = {
            "astra": ladder(60.0),
            "plenty-a": ladder(60.0, price=2.0),
            "plenty-b": ladder(60.0, price=3.0),
        }
        grown = assign.grow(
            {"MEDIUM": [("astra", "medium")]}, ladders,
            quota={"astra": 7.0})
        self.assertNotIn("astra", [name for name, _ in grown["MEDIUM"]])
        self.assertEqual(
            sorted(name for name, _ in grown["MEDIUM"]),
            ["plenty-a", "plenty-b"])

    def test_burn_over_the_daily_rate_cuts_the_allocation(self):
        # 10% in the first hour is a burn about 11x the allowed rate:
        # the group loses the role, the classifier, the default and
        # tier membership where sustainable models fill the tier.
        hot = scarcity(
            QuotaReading(
                remaining=0.90, reset_at=NOW + WEEK - 3600, window=WEEK),
            now=NOW)
        self.assertGreater(hot, 10.0)
        ladders = {
            "astra": ladder(60.0),
            "plenty-a": ladder(60.0, price=2.0),
            "plenty-b": ladder(60.0, price=3.0),
        }
        picked = assign.members(ladders, 55.0, quota={"astra": hot})
        self.assertNotIn("astra", [name for name, _ in picked])
        name, _ = pool.pick_default(
            [], ladders, [], floor=55.0, quota={"astra": hot})
        self.assertNotEqual(name, "astra")
        name, _ = pool.select_classifier(
            [], ladders, floor=55.0, quota={"astra": hot})
        self.assertNotEqual(name, "astra")

    def test_relax_members_survives_exhausted_quota(self):
        ladders = {"astra": ladder(60.0), "sol": ladder(59.0, price=2.0)}
        report = assign.relax_members(
            ladders, 55.0, want=2, quota={"astra": float("inf")})
        self.assertNotIn("astra", [name for name, _ in report["members"]])




class IntradayDemandCurveTest(unittest.TestCase):
    """The daily allowance opens along the forecast demand curve.

    Day one starts 2026-12-30 10:38 KST (the Codex Pro reset). The
    measured profile peaks at 22:00 and troughs at 06:00, so the same
    cumulative use is over the bound in the morning and inside it at
    the evening peak: the 1/7 daily budget is distributed by forecast
    demand, not evenly and not all at the day boundary.
    """

    def setUp(self):
        from datetime import datetime, timedelta, timezone
        kst = timezone(timedelta(hours=9))
        self.start = datetime(2026, 12, 30, 10, 38, tzinfo=kst).timestamp()

    def reading(self, used):
        return QuotaReading(remaining=1.0 - used,
                            reset_at=self.start + WEEK, window=WEEK)

    def test_profile_is_a_distribution_with_a_peak_and_a_trough(self):
        self.assertAlmostEqual(sum(DEMAND_PROFILE_KST), 1.0, places=3)
        self.assertGreater(DEMAND_PROFILE_KST[22], DEMAND_PROFILE_KST[6] * 4)
        self.assertEqual(demand_cdf(0), 0.0)
        self.assertAlmostEqual(demand_cdf(86400 - 1), 1.0, places=3)

    def test_bound_opens_with_forecast_not_evenly(self):
        morning = allowance_curve(self.reading(0.0), now=self.start + 3 * 3600)
        evening = allowance_curve(self.reading(0.0), now=self.start + 12 * 3600)
        self.assertLess(morning["forecast_share"], 0.15)
        self.assertGreater(evening["forecast_share"], 0.5)
        self.assertLess(morning["bound"], evening["bound"])
        self.assertLess(evening["bound"], evening["daily_cap"])
        self.assertAlmostEqual(evening["daily_cap"], 1 / 7, places=6)

    def test_same_use_binds_in_morning_and_opens_at_peak(self):
        # 8% of the window is 56% of the daily budget: past the
        # morning curve bound it is priced steeply, inside it by the
        # 22:00 peak the price relaxes.
        reading = self.reading(0.08)
        morning = scarcity(reading, now=self.start + 3 * 3600)
        peak = scarcity(reading, now=self.start + 12 * 3600)
        self.assertGreater(morning, peak * 3)
        self.assertLess(peak, float("inf"))

    def test_ahead_of_forecast_is_priced_and_relaxes(self):
        reading = self.reading(0.03)
        morning = scarcity(reading, now=self.start + 3600)
        peak = scarcity(reading, now=self.start + 12 * 3600)
        self.assertGreater(morning, 20.0)
        self.assertLess(peak, 8.0)
        self.assertGreater(morning, peak * 3)

    def test_curve_never_exceeds_the_daily_cap(self):
        # Even at the last minute of the day, and however wrong the
        # forecast was, cumulative use past 1/7 is out: the curve
        # bound is capped by the daily allowance it distributes.
        reading = self.reading(0.15)
        self.assertGreater(scarcity(reading, now=self.start + 23 * 3600),
                           7.0)
        curve = allowance_curve(reading, now=self.start + 23 * 3600)
        self.assertLessEqual(curve["bound"], curve["daily_cap"] + 1e-12)

    def test_bound_is_monotone_over_the_day(self):
        bounds = [allowance_curve(self.reading(0.0),
                                  now=self.start + h * 3600)["bound"]
                  for h in range(24)]
        self.assertEqual(bounds, sorted(bounds))


if __name__ == "__main__":
    unittest.main()
