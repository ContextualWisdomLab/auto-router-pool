import unittest

from auto_router_pool.catalog import upstream_model


class UpstreamModelTest(unittest.TestCase):
    def test_a_native_model_keeps_its_bare_id(self):
        self.assertEqual(upstream_model("gemini", "gemini-3.8-flash"), "gemini/gemini-3.8-flash")

    def test_a_supplier_route_is_not_sent_to_a_native_api(self):
        # Gemini answers ``GetModelRequest.name: unexpected model name format``
        # for ``devin/gemini-3-8-flash``; only the model id is its to serve.
        self.assertEqual(upstream_model("gemini", "devin/gemini-3-8-flash"), "gemini/gemini-3-8-flash")

    def test_a_doubled_transport_prefix_is_collapsed(self):
        self.assertEqual(upstream_model("gemini", "gemini/gemini-3.8-flash"), "gemini/gemini-3.8-flash")
        self.assertEqual(upstream_model("anthropic", "anthropic/claude-x"), "anthropic/claude-x")

    def test_an_openai_compatible_surface_keeps_the_route_it_was_given(self):
        self.assertEqual(upstream_model("openai", "google/gemini-4-neon"), "openai/google/gemini-4-neon")

    def test_a_deeper_path_keeps_only_the_model_id(self):
        self.assertEqual(upstream_model("anthropic", "a/b/claude-x"), "anthropic/claude-x")


if __name__ == "__main__":
    unittest.main()
