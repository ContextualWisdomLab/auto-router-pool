import unittest

from auto_router_pool import capabilities


class EndpointTest(unittest.TestCase):
    def test_a_stated_endpoint_is_kept_when_the_router_uses_it(self):
        found = capabilities.from_catalogues({
            "model": {"supported_endpoints": ["/v1/chat/completions", "/v1/batches"]}
        })
        self.assertEqual(found["supported_endpoints"], ["/v1/chat/completions"])

    def test_a_mode_names_the_endpoint_when_none_is_stated(self):
        found = capabilities.from_catalogues({"model": {"mode": "embedding"}})
        self.assertEqual(found["supported_endpoints"], ["/v1/embeddings"])

    def test_output_modality_names_the_generator_endpoint(self):
        found = capabilities.from_catalogues({
            "model": {"supported_output_modalities": ["image"]}
        })
        self.assertEqual(found["supported_endpoints"], ["/v1/images/generations"])

    def test_the_price_map_can_supply_what_the_experiment_omits(self):
        found = capabilities.from_catalogues(
            {"model": {"mode": "chat"}},
            {"supported_endpoints": ["/v1/chat/completions"], "mode": "chat"},
        )
        self.assertEqual(found["supported_endpoints"], ["/v1/chat/completions"])

    def test_nothing_stated_returns_no_key(self):
        self.assertEqual(capabilities.from_catalogues({"model": {}}), {})

    def test_provider_keyed_models_dev_reasoning_flag_is_explicit(self):
        found = capabilities.from_catalogues({
            "model": {"reasoning": True, "reasoning_options": [{"type": "effort", "values": ["low", "high"]}]}
        })
        self.assertIs(found["supports_reasoning"], True)
        self.assertNotIn("supported_openai_params", found)

    def test_explicit_negative_reasoning_flag_is_preserved(self):
        found = capabilities.from_catalogues({"model": {"reasoning": False}})
        self.assertIs(found["supports_reasoning"], False)


class EffortTest(unittest.TestCase):
    def test_a_stated_ladder_is_normalised_to_the_router_order(self):
        found = capabilities.from_catalogues({
            "model": {"reasoning_effort_levels": ["max", "low", "high"]}
        })
        self.assertEqual(
            found["reasoning_effort_levels"], ["low", "high", "max"]
        )

    def test_capability_flags_build_the_ladder_when_only_they_are_known(self):
        found = capabilities.from_catalogues({}, {
            "supports_reasoning": True,
            "supports_xhigh_reasoning_effort": True,
            "supports_max_reasoning_effort": True,
        })
        self.assertEqual(
            found["reasoning_effort_levels"], ["medium", "high", "xhigh", "max"]
        )

    def test_none_is_kept_only_when_stated_or_flagged(self):
        stated = capabilities.from_catalogues({
            "model": {"reasoning_effort_levels": ["high", "none"]}
        })
        self.assertEqual(stated["reasoning_effort_levels"], ["none", "high"])
        flagged = capabilities.from_catalogues({}, {
            "supports_reasoning": True,
            "supports_none_reasoning_effort": True,
        })
        self.assertEqual(
            flagged["reasoning_effort_levels"], ["none", "medium", "high"])
        # A minimal rung alone never implies none.
        minimal = capabilities.from_catalogues({}, {
            "supports_reasoning": True,
            "supports_minimal_reasoning_effort": True,
        })
        self.assertNotIn("none", minimal["reasoning_effort_levels"])

    def test_a_model_without_reasoning_gets_no_ladder(self):
        found = capabilities.from_catalogues({}, {"mode": "chat"})
        self.assertNotIn("reasoning_effort_levels", found)

    def test_a_stated_default_is_only_kept_when_it_is_a_supported_rung(self):
        found = capabilities.from_catalogues({
            "model": {
                "reasoning_effort_levels": ["low", "high"],
                "default_reasoning_effort": "max",
            }
        })
        self.assertNotIn("default_reasoning_effort", found)


class MissingTest(unittest.TestCase):
    def test_every_key_is_reported_when_absent(self):
        # tool_calling is a measured key like the other two: a probe that was
        # rate-limited stores nothing, and skipping it as "already handled"
        # would leave the deployment out of every tool tier forever.
        self.assertEqual(
            capabilities.missing({}),
            ["reasoning_effort_levels", "supported_endpoints", "tool_calling"],
        )

    def test_an_answered_key_is_not_reported(self):
        self.assertEqual(
            capabilities.missing({
                "reasoning_effort_levels": ["low"],
                "supported_endpoints": ["/v1/chat/completions"],
                "tool_calling": {"status": "supported", "verified": True},
            }),
            [],
        )

    def test_an_unverified_tool_record_is_reported(self):
        # A stored "unknown" is evidence of an unanswered question, so the next
        # run asks again instead of treating the key as done.
        self.assertEqual(
            capabilities.missing({
                "reasoning_effort_levels": ["low"],
                "supported_endpoints": ["/v1/chat/completions"],
                "tool_calling": {"status": "unknown", "verified": False},
            }),
            ["tool_calling"],
        )


if __name__ == "__main__":
    unittest.main()
