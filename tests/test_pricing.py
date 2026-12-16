import unittest
from datetime import datetime, timezone

from auto_router_pool import pricing


CARD = {
    "prompt": "0.00000015",
    "completion": "0.0000006",
    "input_cache_read": "0.000000003",
    "overrides": [
        {
            "utc_days": ["saturday", "sunday"],
            "prompt": "0.00000015",
            "completion": "0.0000006",
            "input_cache_read": "0.000000003",
        },
        {
            "utc_days": ["monday", "tuesday", "wednesday", "thursday", "friday"],
            "utc_start": 0,
            "utc_end": 100,
            "prompt": "0.00000015",
            "completion": "0.0000006",
        },
        {
            "utc_days": ["monday", "tuesday", "wednesday", "thursday", "friday"],
            "utc_start": 100,
            "utc_end": 400,
            "prompt": "0.0000003",
            "completion": "0.0000012",
            "input_cache_read": "0.000000006",
        },
        {
            "utc_days": ["monday", "tuesday", "wednesday", "thursday", "friday"],
            "utc_start": 400,
            "utc_end": 600,
            "prompt": "0.00000015",
            "completion": "0.0000006",
        },
        {
            "utc_days": ["monday", "tuesday", "wednesday", "thursday", "friday"],
            "utc_start": 600,
            "utc_end": 1000,
            "prompt": "0.0000003",
            "completion": "0.0000012",
        },
        {
            "utc_days": ["monday", "tuesday", "wednesday", "thursday", "friday"],
            "utc_start": 1000,
            "utc_end": 0,
            "prompt": "0.00000015",
            "completion": "0.0000006",
        },
    ],
}


class PricingTest(unittest.TestCase):
    def test_utc_weekday_window_overrides_the_base_rate(self):
        monday_peak = datetime(2026, 12, 14, 2, 30, tzinfo=timezone.utc)
        self.assertEqual(pricing.effective_pricing(CARD, monday_peak)["prompt"], 0.0000003)
        self.assertEqual(pricing.effective_pricing(CARD, monday_peak)["input_cache_read"], 0.000000006)
        monday_offpeak = datetime(2026, 12, 14, 5, 0, tzinfo=timezone.utc)
        self.assertEqual(pricing.effective_pricing(CARD, monday_offpeak)["prompt"], 0.00000015)

    def test_weekend_uses_the_day_wide_override(self):
        saturday_peak = datetime(2026, 12, 19, 2, 30, tzinfo=timezone.utc)
        self.assertEqual(pricing.effective_pricing(CARD, saturday_peak)["prompt"], 0.00000015)

    def test_window_wraps_midnight_and_end_zero_is_end_of_day(self):
        wrapping = {"prompt": "1", "overrides": [
            {"utc_start": 1630, "utc_end": 30, "prompt": "2"},
        ]}
        self.assertEqual(pricing.effective_pricing(wrapping, "2026-12-16T17:00:00Z")["prompt"], 2)
        self.assertEqual(pricing.effective_pricing(wrapping, "2026-12-16T00:15:00Z")["prompt"], 2)
        self.assertEqual(pricing.effective_pricing(wrapping, "2026-12-16T00:30:00Z")["prompt"], 1)
        end_of_day = {"prompt": "1", "overrides": [
            {"utc_start": 1000, "utc_end": 0, "prompt": "2"},
        ]}
        self.assertEqual(pricing.effective_pricing(end_of_day, "2026-12-16T23:59:00Z")["prompt"], 2)
        self.assertEqual(pricing.effective_pricing(end_of_day, "2026-12-16T09:59:00Z")["prompt"], 1)

    def test_later_overrides_win_and_partial_keys_inherit(self):
        card = {"prompt": "1", "completion": "2", "overrides": [
            {"utc_start": 0, "utc_end": 0, "prompt": "3"},
        ]}
        # start == end is invalid and must not apply.
        self.assertEqual(pricing.effective_pricing(card, "2026-12-16T12:00:00Z")["prompt"], 1)
        card = {"prompt": "1", "completion": "2", "overrides": [
            {"utc_days": ["wednesday"], "prompt": "3"},
            {"utc_days": ["wednesday"], "prompt": "4"},
        ]}
        active = pricing.effective_pricing(card, "2026-12-16T12:00:00Z")
        self.assertEqual(active["prompt"], 4)
        self.assertEqual(active["completion"], 2)

    def test_cost_fields_map_cache_read_and_metadata_keeps_schedule(self):
        moment = "2026-12-14T02:00:00Z"
        fields = pricing.cost_fields(CARD, moment)
        self.assertEqual(fields["input_cost_per_token"], 0.0000003)
        self.assertEqual(fields["output_cost_per_token"], 0.0000012)
        self.assertEqual(fields["cache_read_input_token_cost"], 0.000000006)
        metadata = pricing.override_metadata(CARD)
        self.assertEqual(metadata["base"]["prompt"], "0.00000015")
        self.assertEqual(len(metadata["overrides"]), 6)
        self.assertIsNone(pricing.override_metadata({"prompt": "1"}))

    def test_long_context_override_is_not_applied_to_the_static_rate(self):
        card = {"prompt": "1", "overrides": [
            {"min_prompt_tokens": 200000, "prompt": "5"},
        ]}
        self.assertEqual(pricing.effective_pricing(card, "2026-12-16T12:00:00Z")["prompt"], 1)


if __name__ == "__main__":
    unittest.main()
