import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from auto_router_pool import cli, tool_sources


MODELS_DEV = {
    "openai": {"models": {
        "gpt-5.1": {
            "id": "gpt-5.1", "canonical_model_id": "openai/gpt-5.1",
            "tool_call": True,
        },
        "gpt-5": {
            "id": "gpt-5", "canonical_model_id": "openai/gpt-5",
            "tool_call": False,
        },
    }},
    "anthropic": {"models": {
        "claude-sonnet-4": {
            "id": "claude-sonnet-4",
            "canonical_model_id": "anthropic/claude-sonnet-4",
            "tool_call": True,
        },
    }},
    "conflict": {"models": {
        "model-a": {
            "id": "model-a", "canonical_model_id": "conflict/model-a",
            "tool_call": True,
        },
    }},
    "other": {"models": {
        "model-b": {
            "id": "model-b", "canonical_model_id": "other/model-b",
            "tool_call": True,
        },
    }},
}

OPENROUTER = {"data": [
    {
        "id": "anthropic/claude-sonnet-4",
        "canonical_slug": "anthropic/claude-sonnet-4",
        "supported_parameters": ["tools", "tool_choice", "temperature"],
    },
    {
        "id": "openai/gpt-5.1",
        "canonical_slug": "openai/gpt-5.1",
        "supported_parameters": ["tools"],
    },
    {
        "id": "conflict/model-a",
        "canonical_slug": "conflict/model-a",
        "supported_parameters": ["temperature"],
    },
    {
        "id": "other/model-b",
        "canonical_slug": "other/model-b",
        "supported_parameters": ["tools"],
    },
]}


def row(name, route, identifier=None, **info):
    payload = {"id": identifier or ("dep-" + name), "mode": "chat"}
    payload.update(info)
    return {
        "model_name": name,
        "litellm_params": {"model": route},
        "model_info": payload,
    }


MISTRAL = {"data": [
    {
        "id": "mistral-large-3",
        "capabilities": {"function_calling": True},
        "aliases": ["mistral-large-latest"],
    },
    {"id": "mistral-embed", "capabilities": {"function_calling": False}},
    {"id": "no-capabilities"},
]}

COHERE = {"models": [
    {"name": "command-r-08-2024", "features": ["json_mode", "tools"]},
    {"name": "command-r7b-12-2024", "features": ["json_mode"]},
]}

PAYLOADS = {"models_dev": MODELS_DEV, "openrouter": OPENROUTER}


class PlanTest(unittest.TestCase):
    def test_an_openrouter_route_is_filled_from_the_provider_catalogue(self):
        planned = tool_sources.plan(
            [row("claude", "openrouter/anthropic/claude-sonnet-4")],
            PAYLOADS, "2026-12-06T00:00:00+00:00",
        )
        self.assertEqual(len(planned["actions"]), 1)
        action = planned["actions"][0]
        self.assertEqual(action["source"], "openrouter")
        self.assertEqual(action["source_model"], "anthropic/claude-sonnet-4")

    def test_a_direct_route_is_filled_from_models_dev(self):
        planned = tool_sources.plan(
            [row("gpt", "openai/gpt-5.1", base_model="gpt-5.1")],
            PAYLOADS, "2026-12-06T00:00:00+00:00",
        )
        self.assertEqual(planned["actions"][0]["source"], "models.dev")

    def test_an_existing_boolean_is_never_overwritten(self):
        rows = [
            row("yes", "openai/gpt-5.1", supports_function_calling=True),
            row("no", "openai/gpt-5.1", supports_function_calling=False),
        ]
        planned = tool_sources.plan(rows, PAYLOADS, "2026-12-06T00:00:00+00:00")
        self.assertEqual(planned["actions"], [])
        self.assertEqual(planned["already_set"], 2)

    def test_a_verified_roundtrip_is_not_contradicted(self):
        planned = tool_sources.plan(
            [row("measured", "openai/gpt-5.1", tool_calling={
                "status": "unsupported", "verified": True,
            })], PAYLOADS, "2026-12-06T00:00:00+00:00",
        )
        self.assertEqual(planned["actions"], [])

    def test_conflicting_sources_are_left_unknown(self):
        planned = tool_sources.plan(
            [row("conflict", "conflict/model-a")],
            PAYLOADS, "2026-12-06T00:00:00+00:00",
        )
        self.assertEqual(planned["actions"], [])

    def test_a_negative_claim_is_not_written_as_support(self):
        planned = tool_sources.plan(
            [row("old", "openai/gpt-5")], PAYLOADS,
            "2026-12-06T00:00:00+00:00",
        )
        self.assertEqual(planned["actions"], [])

    def test_a_near_name_is_not_a_fuzzy_match(self):
        planned = tool_sources.plan(
            [row("gpt", "openai/gpt-5.10")], PAYLOADS,
            "2026-12-06T00:00:00+00:00",
        )
        self.assertEqual(planned["actions"], [])

    def test_a_benchmark_alias_does_not_lend_tools_to_another_route(self):
        planned = tool_sources.plan(
            [row("brand", "openai/brand-model", aa_base_model="gpt-5.1")],
            PAYLOADS, "2026-12-06T00:00:00+00:00",
        )
        self.assertEqual(planned["actions"], [])

    def test_a_tool_specialist_is_identified_by_its_contract(self):
        planned = tool_sources.plan(
            [row("toolcall", "openrouter/scaledown/toolcall")],
            {}, "2026-12-06T00:00:00+00:00",
        )
        self.assertEqual(len(planned["actions"]), 1)
        action = planned["actions"][0]
        self.assertEqual(action["source"], "tool_specialist")
        self.assertEqual(action["method"], "tool_specialist")
        self.assertEqual(
            action["doc"],
            "https://docs.scaledown.ai/api-reference/toolcall-overview",
        )

    def test_a_display_group_name_is_not_a_specialist_identity(self):
        # The group name "toolcall" says nothing about the route it serves.
        planned = tool_sources.plan(
            [row("toolcall", "openai/gpt-5")],
            {}, "2026-12-06T00:00:00+00:00",
        )
        self.assertEqual(planned["actions"], [])

    def test_a_name_that_only_looks_like_a_specialist_is_not_one(self):
        planned = tool_sources.plan(
            [row("not-specialist", "openrouter/scaledown/toolcall-preview")],
            {}, "2026-12-06T00:00:00+00:00",
        )
        self.assertEqual(planned["actions"], [])

    def test_a_mistral_catalogue_fills_a_blank_route(self):
        planned = tool_sources.plan(
            [row("large", "mistral/mistral-large-3")],
            {"mistral": MISTRAL}, "2026-12-06T00:00:00+00:00",
        )
        self.assertEqual(len(planned["actions"]), 1)
        self.assertEqual(planned["actions"][0]["source"], "mistral")
        self.assertEqual(planned["actions"][0]["source_model"], "mistral-large-3")

    def test_a_cohere_catalogue_uses_the_tools_feature(self):
        planned = tool_sources.plan(
            [row("command", "cohere/command-r-08-2024")],
            {"cohere": COHERE}, "2026-12-06T00:00:00+00:00",
        )
        self.assertEqual(planned["actions"][0]["source"], "cohere")

    def test_a_provider_catalogue_that_lacks_the_feature_writes_nothing(self):
        planned = tool_sources.plan(
            [row("lite", "cohere/command-r7b-12-2024")],
            {"cohere": COHERE}, "2026-12-06T00:00:00+00:00",
        )
        self.assertEqual(planned["actions"], [])

    def test_a_provider_claim_that_disagrees_with_an_aggregator_is_skipped(self):
        models_dev = {"mistral": {"models": {"mistral-large-3": {
            "id": "mistral-large-3", "tool_call": False,
        }}}}
        planned = tool_sources.plan(
            [row("large", "mistral/mistral-large-3")],
            {"models_dev": models_dev, "mistral": MISTRAL},
            "2026-12-06T00:00:00+00:00",
        )
        self.assertEqual(planned["actions"], [])

    def test_the_provider_source_is_preferred_for_its_own_route(self):
        models_dev = {"mistral": {"models": {"mistral-large-3": {
            "id": "mistral-large-3", "tool_call": True,
        }}}}
        planned = tool_sources.plan(
            [row("large", "mistral/mistral-large-3")],
            {"models_dev": models_dev, "mistral": MISTRAL},
            "2026-12-06T00:00:00+00:00",
        )
        self.assertEqual(planned["actions"][0]["source"], "mistral")

    def test_non_chat_and_blocked_rows_are_skipped(self):
        rows = [
            row("embed", "openai/gpt-5.1", mode="embedding"),
            row("blocked", "openai/gpt-5.1", blocked=True),
        ]
        planned = tool_sources.plan(rows, PAYLOADS, "2026-12-06T00:00:00+00:00")
        self.assertEqual(planned["actions"], [])
        self.assertEqual(planned["skipped_mode"], 2)


class SourceCacheTest(unittest.TestCase):
    def test_the_second_run_reads_the_cache_and_refresh_refetches(self):
        calls = []

        def fetch(url):
            calls.append(url)
            return MODELS_DEV if "models.dev" in url else OPENROUTER

        with TemporaryDirectory() as home:
            first, status = tool_sources.load_sources(
                Path(home), fetch=fetch, now=1000, keys={}
            )
            self.assertEqual(status["models_dev"]["state"], "fetched")
            self.assertEqual(len(calls), 2)
            second, status = tool_sources.load_sources(
                Path(home), fetch=fetch, now=1001, keys={}
            )
            self.assertEqual(status["models_dev"]["state"], "cached")
            self.assertEqual(len(calls), 2)
            tool_sources.load_sources(
                Path(home), refresh=True, fetch=fetch, now=1002, keys={}
            )
            self.assertEqual(len(calls), 4)
            self.assertIn("models_dev", second)

    def test_a_failed_fetch_uses_a_stale_cache(self):
        with TemporaryDirectory() as home:
            tool_sources.load_sources(
                Path(home),
                fetch=lambda url: MODELS_DEV if "models.dev" in url else OPENROUTER,
                now=1000, keys={},
            )

            def broken(url):
                raise OSError("offline")

            payloads, status = tool_sources.load_sources(
                Path(home), refresh=True, fetch=broken, now=1000 + 10**6,
                keys={},
            )
            self.assertEqual(status["models_dev"]["state"], "stale")
            self.assertIn("models_dev", payloads)

    def test_a_source_without_cache_is_reported_not_raised(self):
        with TemporaryDirectory() as home:
            payloads, status = tool_sources.load_sources(
                Path(home), fetch=lambda url: (_ for _ in ()).throw(OSError("x")),
                now=1000, keys={},
            )
            self.assertEqual(payloads, {})
            self.assertEqual(status["openrouter"]["state"], "error")

    def test_a_provider_without_a_key_is_skipped_not_an_error(self):
        with TemporaryDirectory() as home:
            _, status = tool_sources.load_sources(
                Path(home), fetch=lambda url: {}, now=1000, keys={},
            )
            self.assertEqual(status["mistral"]["state"], "skipped")
            self.assertEqual(status["mistral"]["reason"], "no_key")

    def test_cohere_pages_are_merged_into_one_catalogue(self):
        first = "https://api.cohere.com/v1/models?page_size=1000"
        pages = {
            first: {"models": [{"name": "a"}], "next_page_token": "t1"},
            first + "&page_token=t1": {"models": [{"name": "b"}]},
        }

        def fetch(url, headers=None):
            return pages[url] if "cohere" in url else {}

        with TemporaryDirectory() as home:
            payloads, status = tool_sources.load_sources(
                Path(home), fetch=fetch, now=1000,
                keys={"COHERE_API_KEY": "secret"},
            )
            self.assertEqual(status["cohere"]["models"], 2)
            self.assertEqual(len(payloads["cohere"]["models"]), 2)

    def test_a_provider_catalogue_is_fetched_with_its_key(self):
        seen = {}

        def fetch(url, headers=None):
            seen[url] = headers or {}
            return MISTRAL if "mistral" in url else COHERE

        with TemporaryDirectory() as home:
            payloads, status = tool_sources.load_sources(
                Path(home), fetch=fetch, now=1000,
                keys={"MISTRAL_API_KEY": "secret"},
            )
            self.assertEqual(status["mistral"]["state"], "fetched")
            self.assertEqual(status["cohere"]["state"], "skipped")
            self.assertEqual(seen["https://api.mistral.ai/v1/models"][
                "Authorization"], "Bearer secret")
            self.assertIn("mistral", payloads)


class ApplyTest(unittest.TestCase):
    def fake_client(self, after_rows):
        client = mock.Mock()
        client.patch.return_value = {}
        client.get.return_value = {"data": after_rows, "error_status": None}
        return client

    def test_apply_patches_and_verifies_the_readback(self):
        rows = [row("claude", "openrouter/anthropic/claude-sonnet-4")]
        after = [{
            "model_name": "claude",
            "litellm_params": {"model": "openrouter/anthropic/claude-sonnet-4"},
            "model_info": {
                "id": "dep-claude", "supports_function_calling": True,
                "supports_function_calling_source": {"source": "openrouter"},
            },
        }]
        with TemporaryDirectory() as home:
            client = self.fake_client(after)
            report = tool_sources.enrich(
                client, rows, Path(home), apply=True,
                fetch=lambda url: MODELS_DEV if "models.dev" in url else OPENROUTER,
                now=1000, keys={},
            )
            self.assertEqual(report["enriched"], 1)
            self.assertEqual(report["actions"][0]["action"], "enriched")
            path = client.patch.call_args.args[0]
            self.assertEqual(path, "/model/dep-claude/update")
            stored = json.loads(
                (Path(home) / "tool-calling-report.json").read_text()
            )
            self.assertEqual(stored["enriched"], 1)

    def test_a_patch_error_is_reported_and_not_counted(self):
        rows = [row("claude", "openrouter/anthropic/claude-sonnet-4")]
        with TemporaryDirectory() as home:
            client = self.fake_client([])
            client.patch.return_value = {"error_status": 500}
            report = tool_sources.enrich(
                client, rows, Path(home), apply=True,
                fetch=lambda url: MODELS_DEV if "models.dev" in url else OPENROUTER,
                now=1000, keys={},
            )
            self.assertEqual(report["enriched"], 0)
            self.assertEqual(report["actions"][0]["action"], "failed")
            self.assertEqual(report["errors"][0]["error"], "patch_500")

    def test_a_preview_writes_no_patch(self):
        rows = [row("claude", "openrouter/anthropic/claude-sonnet-4")]
        with TemporaryDirectory() as home:
            client = self.fake_client([])
            report = tool_sources.enrich(
                client, rows, Path(home), apply=False,
                fetch=lambda url: MODELS_DEV if "models.dev" in url else OPENROUTER,
                now=1000, keys={},
            )
            self.assertEqual(report["would_enrich"], 1)
            client.patch.assert_not_called()


class CliTest(unittest.TestCase):
    def test_the_mode_is_available(self):
        self.assertTrue(cli.parse_args(["--tool-calling"]).tool_calling)
        self.assertTrue(
            cli.parse_args(["--tool-calling", "--refresh-tool-sources"])
            .refresh_tool_sources
        )


if __name__ == "__main__":
    unittest.main()
