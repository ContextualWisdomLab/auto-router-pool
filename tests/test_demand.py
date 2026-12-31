import math
import unittest
from datetime import datetime, timedelta, timezone

from auto_router_pool import claude_resets, codex_resets
from auto_router_pool.demand import fit_demand
from auto_router_pool.quota import (
    QuotaReading, allowance_curve, effective_horizon, scarcity)

KST = timezone(timedelta(hours=9))
WEEK = 7 * 86400


def synthetic(days=35):
    """Hourly tokens: evening peak, quiet weekends, hot last morning."""
    start = datetime(2026, 11, 25, tzinfo=KST)
    points = []
    for hour in range(days * 24):
        moment = start + timedelta(hours=hour)
        rate = 1000 * (0.4 + math.exp(-((moment.hour - 22) ** 2) / 18)
                       + 0.5 * math.exp(-((moment.hour - 10) ** 2) / 8))
        if moment.weekday() >= 5:
            rate *= 0.45
        if moment.strftime("%Y-%m-%d") == "2026-12-25":
            rate *= 0.3
        points.append((moment.timestamp(), rate))
    return points


class DemandModelTest(unittest.TestCase):
    def test_fit_and_forecast_share_with_interval(self):
        model = fit_demand(synthetic())
        self.assertIsNotNone(model)
        self.assertGreater(model.points, 600)
        day = datetime(2026, 12, 30, 10, 38, tzinfo=KST)
        morning = model.forecast_share(
            day.timestamp(), (day + timedelta(hours=3)).timestamp())
        evening = model.forecast_share(
            day.timestamp(), (day + timedelta(hours=12)).timestamp())
        self.assertLess(morning["share"], evening["share"])
        self.assertLess(morning["lower"], morning["share"])
        self.assertGreater(morning["upper"], morning["share"])
        self.assertGreater(model.sigma, 0)

    def test_weekend_and_holiday_shape_differ_from_weekday(self):
        model = fit_demand(synthetic())
        # Same clock window on a Saturday opens a different share of
        # the day than on a Wednesday: the profile is not fixed.
        wed = datetime(2026, 12, 30, tzinfo=KST)
        sat = datetime(2027, 1, 2, tzinfo=KST)
        wed_share = model.forecast_share(
            wed.timestamp(), (wed + timedelta(hours=12)).timestamp())["share"]
        sat_share = model.forecast_share(
            sat.timestamp(), (sat + timedelta(hours=12)).timestamp())["share"]
        self.assertNotAlmostEqual(wed_share, sat_share, places=3)

    def test_recent_hot_hours_raise_the_level(self):
        points = synthetic()
        hot = points[:-6] + [(epoch, value * 4)
                             for epoch, value in points[-6:]]
        self.assertGreater(fit_demand(hot).level,
                           fit_demand(points).level)

    def test_too_little_history_is_unmeasured_not_invented(self):
        self.assertIsNone(fit_demand(synthetic(days=3)))
        self.assertIsNone(fit_demand([]))
        self.assertIsNone(fit_demand(None))


class ResetOutlookTest(unittest.TestCase):
    NOW = 1_000_000_000

    def test_scheduled_reset_shortens_the_distribution_period(self):
        # Not a relaxation rule: the remaining quota is distributed
        # over one day instead of seven, so pace falls through the
        # same arithmetic.
        plain = QuotaReading(remaining=0.84, reset_at=self.NOW + WEEK,
                             window=WEEK)
        scheduled = QuotaReading(
            remaining=0.84, reset_at=self.NOW + WEEK, window=WEEK,
            scheduled_reset_at=self.NOW + 86400)
        self.assertEqual(
            effective_horizon(scheduled, self.NOW), 86400.0)
        self.assertLess(scarcity(scheduled, now=self.NOW),
                        scarcity(plain, now=self.NOW))

    def test_probable_reset_buys_no_allocation(self):
        # ADR 0035: E[min(T, 7d)] at p24=0.11, p48=0.209 is 5.74d,
        # but the reset does not arrive within 48h with probability
        # 79.1% on those numbers. The distribution period stays the
        # account horizon; expectation must not expand allocation.
        reading = QuotaReading(
            remaining=0.84, reset_at=self.NOW + WEEK, window=WEEK,
            reset_probability_24h=0.11, reset_probability_48h=0.209)
        self.assertEqual(effective_horizon(reading, self.NOW), WEEK)
        plain = QuotaReading(remaining=0.84, reset_at=self.NOW + WEEK,
                             window=WEEK)
        self.assertEqual(scarcity(reading, now=self.NOW),
                         scarcity(plain, now=self.NOW))

    def test_past_scheduled_reset_does_not_imply_completion(self):
        reading = QuotaReading(
            remaining=0.84, reset_at=self.NOW + WEEK, window=WEEK,
            scheduled_reset_at=self.NOW - 3600)
        self.assertEqual(effective_horizon(reading, self.NOW), WEEK)

    def test_composite_averages_both_apis(self):
        status = {"scheduled_for": None, "watch_probability": 0.6,
                  "watch_expires_at": self.NOW + 12 * 3600}
        forecast = {"probability_24h": 0.11, "probability_48h": 0.21}
        outlook = codex_resets.composite_outlook(status, forecast, self.NOW)
        # Watch scaled to 24h is 0.84; averaged with 0.11, not
        # multiplied as independent evidence.
        self.assertAlmostEqual(outlook["probability_24h"], 0.475, places=3)
        self.assertIn("codex-resets.com", outlook["attribution"])
        self.assertIn("codex-reset.com", outlook["attribution"])

    def test_one_api_alone_still_estimates_and_both_down_is_none(self):
        forecast = {"probability_24h": 0.11, "probability_48h": 0.21}
        outlook = codex_resets.composite_outlook(None, forecast, self.NOW)
        self.assertEqual(outlook["probability_24h"], 0.11)
        self.assertIsNone(codex_resets.composite_outlook(None, None, self.NOW))

    def test_status_history_only_speaks_during_an_incident(self):
        quiet = {"incidents": [{"status": "resolved",
                                "codex_related": True,
                                "resolved_at": "2026-12-18T20:47:26Z"}],
                 "stats": {"explicit_compensation_count": 0,
                           "incident_count": 21}}
        self.assertIsNone(
            codex_resets.parse_status_history(quiet, self.NOW))
        active = {"incidents": [{"status": "investigating",
                                 "codex_related": True}],
                  "stats": {"explicit_compensation_count": 0,
                            "incident_count": 21}}
        estimate = codex_resets.parse_status_history(active, self.NOW)
        self.assertAlmostEqual(estimate["probability_24h"], 1 / 23)
        outlook = codex_resets.composite_outlook(
            None, {"probability_24h": 0.11, "probability_48h": 0.21},
            self.NOW, history=estimate)
        self.assertAlmostEqual(
            outlook["probability_24h"], (0.11 + 1 / 23) / 2)

    def test_parse_status_ignores_banked_and_parse_forecast(self):
        payload = {"data": {
            "scheduled_reset": {"reset_type": "banked",
                                "scheduled_for": "2027-01-01T00:00:00Z"},
            "active_watch": None}}
        self.assertIsNone(codex_resets.parse_status(payload)["scheduled_for"])
        forecast = codex_resets.parse_forecast(
            {"probabilities": {"raw_24h": 0.11, "raw_48h": 0.21},
             "confidence": "medium"})
        self.assertEqual(forecast["probability_48h"], 0.21)


class ClaudeResetOutlookTest(unittest.TestCase):
    NOW = 1_000_000_000

    def feed(self, ages_days):
        items = []
        for age in ages_days:
            stamp = datetime.fromtimestamp(
                self.NOW - age * 86400, tz=timezone.utc)
            items.append({
                "tags": ["usage_reset", "confirmed", "broad"],
                "date_published": stamp.strftime("%Y-%m-%dT%H:%M:%SZ")})
        return {"items": items}

    def test_cadence_conditional_probability(self):
        # Resets 30, 20, 13, 6, 1 days ago: intervals 10, 7, 7, 5.
        # Age 1 day, all intervals survive, none ends within 2 days.
        outlook = claude_resets.cadence_probabilities(
            self.feed([30, 20, 13, 6, 1]), self.NOW)
        self.assertEqual(outlook["probability_24h"], 0.0)
        # Age 6.5 days: surviving intervals 10, 7, 7; two end within
        # a day of the age.
        outlook = claude_resets.cadence_probabilities(
            self.feed([36.5, 26.5, 19.5, 12.5, 6.5]), self.NOW)
        self.assertAlmostEqual(outlook["probability_24h"], 2 / 3)

    def test_age_beyond_observed_intervals_is_unmeasured(self):
        # Last reset 116 days ago, longest interval 47 days: no
        # extrapolated estimate.
        self.assertIsNone(claude_resets.cadence_probabilities(
            self.feed([200, 160, 140, 130, 116]), self.NOW))

    def test_announced_reset_and_credit_offers(self):
        future = datetime.fromtimestamp(
            self.NOW + 86400, tz=timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ")
        payload = {"data": {
            "announced_reset": {"effective_at": future},
            "reset_offers": [{"reset_offer": {"expires_at": future}}]}}
        outlook = claude_resets.parse_status(payload, self.NOW)
        self.assertEqual(outlook["scheduled_for"], self.NOW + 86400)
        # A redeemable credit alone never shortens the horizon.
        payload["data"]["announced_reset"] = None
        outlook = claude_resets.parse_status(payload, self.NOW)
        self.assertIsNone(outlook["scheduled_for"])


class FallbackReserveTest(unittest.TestCase):
    def test_fallback_capacity_is_reserved_in_the_curve(self):
        # A group whose consumption arrives 50% via fallback paths
        # gets a tighter allowance bound: capacity for the expected
        # fallback draw over the rest of the day is set aside before
        # tier allocation spends, because reserving the group out of
        # tiers does not stop fallback drain.
        plain = QuotaReading(remaining=0.95, reset_at=1_000_000_000 + WEEK,
                             window=WEEK)
        fallback = QuotaReading(
            remaining=0.95, reset_at=1_000_000_000 + WEEK, window=WEEK,
            fallback_share=0.5)
        now = 1_000_000_000 + 3600
        plain_curve = allowance_curve(plain, now=now)
        fallback_curve = allowance_curve(fallback, now=now)
        self.assertLess(fallback_curve["bound"], plain_curve["bound"])
        self.assertGreater(fallback_curve["fallback_reserve"], 0)
        self.assertGreater(scarcity(fallback, now=now),
                           scarcity(plain, now=now))


    def test_parse_status_ignores_announced_at_fallback(self):
        """Verify announced_at is not used as fallback; only effective_at counts."""
        from auto_router_pool.claude_resets import parse_status as parse_cr
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc).timestamp()

        # Payload with only announced_at (should NOT use it as fallback)
        payload = {'data': {'announced_reset': {'announced_at': '2026-12-31T23:00:00Z'}}}
        result = parse_cr(payload, now)
        self.assertIsNone(result.get('scheduled_for'), 'announced_at must not be used as fallback')

        # Payload with effective_at only (should use it)
        payload2 = {'data': {'announced_reset': {'effective_at': '2027-01-01T00:00:00Z'}}}
        result2 = parse_cr(payload2, now)
        self.assertEqual(result2['scheduled_for'], codex_resets._epoch(payload2['data']['announced_reset']['effective_at']))


if __name__ == "__main__":
    unittest.main()

