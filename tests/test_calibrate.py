import json
import unittest

from auto_router_pool import assign, calibrate


def entry(model, effort, tokens, samples=1):
    rows = []
    for _ in range(samples):
        rows.append({
            "model": model,
            "completion_tokens": tokens,
            "metadata": {
                "routing_decision": {"tier_litellm_params": {"reasoning_effort": effort}}
            },
        })
    return rows


class MultiplierTest(unittest.TestCase):
    def test_ratios_are_measured_per_model_against_medium(self):
        rows = (
            entry("a", "medium", 100, 30) + entry("a", "high", 135, 30)
            + entry("b", "medium", 200, 30) + entry("b", "max", 520, 30)
            + entry("c", "medium", 100, 30) + entry("c", "high", 135, 30)
            + entry("d", "medium", 100, 30) + entry("d", "max", 260, 30)
        )
        result = calibrate.multipliers(rows, min_samples=30)
        self.assertEqual(result["multipliers"]["medium"], 1.0)
        self.assertEqual(result["multipliers"]["high"], 1.35)
        self.assertEqual(result["multipliers"]["max"], 2.6)
        self.assertEqual(result["samples"]["high"], 2)

    def test_a_noisy_dip_is_made_monotonic(self):
        rows = (
            entry("a", "medium", 100, 30) + entry("a", "high", 140, 30)
            + entry("a", "xhigh", 120, 30) + entry("a", "max", 300, 30)
            + entry("b", "medium", 100, 30) + entry("b", "high", 140, 30)
            + entry("b", "xhigh", 120, 30) + entry("b", "max", 300, 30)
        )
        result = calibrate.multipliers(rows, min_samples=30)
        self.assertGreaterEqual(
            result["multipliers"]["xhigh"], result["multipliers"]["high"]
        )

    def test_sparse_rungs_keep_the_policy_default(self):
        rows = entry("a", "medium", 100, 30) + entry("a", "max", 300, 3)
        result = calibrate.multipliers(rows, min_samples=30)
        self.assertEqual(result["multipliers"]["max"],
                         calibrate.DEFAULT_MULTIPLIERS["max"])

    def test_metadata_can_be_a_json_string(self):
        row = {
            "model": "a",
            "completion_tokens": 10,
            "metadata": json.dumps({
                "routing_decision": {"tier_litellm_params": {"reasoning_effort": "high"}}
            }),
        }
        self.assertEqual(calibrate.effort_of(row), "high")


class FetchTest(unittest.TestCase):
    def test_pages_stop_at_a_short_page(self):
        calls = []

        class Fake:
            def get(self, path, timeout=None):
                calls.append(path)
                page = int(path.split("page=")[1].split("&")[0])
                return {"data": [{"model": "a"}] * (500 if page == 1 else 2)}

        entries, error = calibrate.fetch_logs(Fake(), days=1)
        self.assertEqual(len(entries), 502)
        self.assertIsNone(error)
        self.assertEqual(len(calls), 2)

    def test_explicit_models_scope_every_query(self):
        calls = []

        class Fake:
            def get(self, path, timeout=None):
                calls.append(path)
                return {"data": [{"model": "a"}]}

        calibrate.fetch_logs(Fake(), days=1, models=["a", "b"], spread=False)
        self.assertEqual(len(calls), 2)
        self.assertIn("model=a", calls[0])
        self.assertIn("model=b", calls[1])

    def test_api_error_is_reported_not_raised(self):
        class Fake:
            def get(self, path, timeout=None):
                return {"error_status": 500}

        entries, error = calibrate.fetch_logs(Fake(), days=1)
        self.assertEqual(entries, [])
        self.assertEqual(error, "500")


class ApplyTest(unittest.TestCase):
    def tearDown(self):
        assign.set_reasoning_multipliers(calibrate.DEFAULT_MULTIPLIERS)

    def test_calibrated_multipliers_change_the_run_price(self):
        rung = {"index": 50.0, "in": 0, "out": 10, "effort": "max"}
        before = assign.cost(rung, "chat")
        assign.set_reasoning_multipliers({"max": 2.0})
        after = assign.cost(rung, "chat")
        self.assertAlmostEqual(after, before / 2)


if __name__ == "__main__":
    unittest.main()
