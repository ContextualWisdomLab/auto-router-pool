import unittest

from auto_router_pool import apply, maintenance, quarantine
from auto_router_pool.client_catalog import metadata_models


class FakeClient:
    def __init__(self):
        self.calls = []

    def patch(self, path, body):
        self.calls.append((path, body))
        return {}


def deployment(name, identifier, max_input, max_output, **info):
    return {
        "model_name": name,
        "litellm_params": {"model": "openai/" + name},
        "model_info": {
            "id": identifier,
            "mode": "chat",
            "max_input_tokens": max_input,
            "max_output_tokens": max_output,
            "max_tokens": max_output,
            **info,
        },
    }


class ImpossibleOutputMetadataTest(unittest.TestCase):
    def test_output_cap_pass_corrects_output_equal_to_whole_context(self):
        rows = [
            deployment("deepseek-v3.2", "d1", 163840, 163840),
            deployment("deepseek-v3.2-speciale", "d2", 128000, 128000),
            deployment("sane", "s1", 400000, 64000),
        ]
        client = FakeClient()
        changes = maintenance.output_cap_pass(client, rows, apply=True)
        self.assertEqual(
            [(c["model"], c["max_output_tokens"]) for c in changes],
            [("deepseek-v3.2", 32768), ("deepseek-v3.2-speciale", 32000)],
        )
        self.assertEqual(client.calls[0][1]["model_info"], {
            "max_output_tokens": 32768, "max_tokens": 32768,
        })
        # A second pass over corrected rows is a no-op (idempotent).
        for row, cap in zip(rows, (32768, 32000, 64000)):
            row["model_info"]["max_output_tokens"] = cap
            row["model_info"]["max_tokens"] = cap
        self.assertEqual(maintenance.output_cap_pass(FakeClient(), rows), [])

    def test_joint_router_caps_fit_weakest_member_total_context(self):
        rows = [
            deployment("deepseek-v3.2", "d1", 163840, 163840),
            deployment("large", "l1", 400000, 64000),
        ]
        tiers = {"T": ["deepseek-v3.2", "large"]}
        self.assertEqual(apply.context_output_cap(rows, tiers), 32768)
        # Advertised input plus advertised output must fit the weakest
        # member total context, not each maximum separately.
        self.assertEqual(apply.context_cap(rows, tiers), 163840 - 32768)

    def test_client_catalog_never_advertises_output_equal_to_context(self):
        models = metadata_models(
            {"data": [{"id": "deepseek-v3.2", "max_input_tokens": 163840,
                       "max_output_tokens": 163840}]},
            {},
        )
        self.assertEqual(models["deepseek-v3.2"]["output"], 32768)


class ExceptionIncidenceTest(unittest.TestCase):
    def report(self):
        return {"available": True, "rows": [{
            "model_id": "d1", "model": "openai/DeepSeek-V3.2",
            "call_type": "acompletion", "requests": 20, "ok": 2,
            "permanent": 0, "unsupported_effort": 0, "rate_limited": 6,
            "context_limited": 12, "upstream_error": 0, "timeout": 0,
            "unknown": 0,
        }]}

    def test_context_and_rate_limit_failures_count_as_bad(self):
        stats = quarantine.failure_stats_from_report(self.report())
        self.assertEqual(stats[0]["bad"], 18)
        self.assertEqual(stats[0]["ok"], 2)

    def test_llm_classifier_group_with_context_failures_is_unhealthy(self):
        rows = [deployment("deepseek-v3.2", "d1", 163840, 163840)]
        rows[0]["litellm_params"]["model"] = "openai/DeepSeek-V3.2"
        self.assertEqual(
            quarantine.unhealthy_classifier_groups(rows, self.report()),
            {"deepseek-v3.2"},
        )


if __name__ == "__main__":
    unittest.main()
