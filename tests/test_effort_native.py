"""Optional acceptance on the compatible LiteLLM runtime, with no network.

Run in the isolated gateway image with this checkout mounted read-only.
The base project deliberately does not depend on LiteLLM.
"""
import asyncio
import json
import unittest
from unittest.mock import patch

from auto_router_pool.tiers import build

try:
    from litellm import Router
    from litellm.router_strategy.complexity_router.config import ComplexityRouterConfig
except ImportError:
    Router = None


@unittest.skipIf(Router is None, "requires compatible optional LiteLLM runtime")
class NativeEffortTest(unittest.TestCase):
    def test_native_reader_roundtrip_and_duplicate_rejection(self):
        tiers, configs = build({"SIMPLE": [("leaf-a", "low"), ("leaf-b", "high")]})
        value = {"tiers": tiers, "tier_model_configs": configs}
        for _ in range(3):
            cfg = ComplexityRouterConfig.model_validate(value)
            value = json.loads(cfg.model_dump_json())
        self.assertEqual(value["tiers"]["SIMPLE"], ["leaf-a", "leaf-b"])
        self.assertEqual(value["tier_model_configs"]["SIMPLE"][0]["litellm_params"]["reasoning_effort"], "low")
        with self.assertRaises(ValueError):
            ComplexityRouterConfig.model_validate({"tiers": {"SIMPLE": ["leaf-a", "leaf-a"]}})

    def test_registered_router_reaches_synthetic_provider_with_fixed_effort(self):
        tiers, configs = build({"SIMPLE": [("leaf-a", "low")]})
        router = Router(model_list=[
            {"model_name": "test-router", "litellm_params": {
                "model": "auto_router/complexity_router",
                "complexity_router_config": {
                    "tiers": tiers, "tier_model_configs": configs,
                    "default_model": "leaf-a", "classifier_type": "heuristic",
                    "keyword_tier_rules": [{"tier": "SIMPLE", "keywords": ["fixture"]}],
                },
            }},
            {"model_name": "leaf-a", "litellm_params": {
                "model": "openai/gpt-4o-mini", "api_key": "synthetic-not-a-key",
            }},
        ])
        self.addCleanup(router.retire)
        import litellm
        seen = []
        async def boundary(**kwargs):
            seen.append(kwargs.get("reasoning_effort"))
            return litellm.ModelResponse(choices=[{"message": {"role": "assistant", "content": "fixture"}, "finish_reason": "stop"}])
        with patch.object(litellm, "acompletion", side_effect=boundary):
            result = asyncio.run(router.acompletion(model="test-router", messages=[{"role": "user", "content": "fixture"}]))
        self.assertEqual(seen, ["low"])
        self.assertEqual(result.choices[0].finish_reason, "stop")


if __name__ == "__main__":
    unittest.main()
