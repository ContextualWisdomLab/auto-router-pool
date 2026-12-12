import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from auto_router_pool import maintenance


class FakeClient:
    def __init__(self, info=None, health=None):
        self.calls = []
        self.info = info or []
        self.health = health or {}

    def get(self, path, timeout=None):
        self.calls.append(("GET", path))
        if path == "/model/info":
            return {"data": self.info}
        if path.startswith("/health?"):
            return self.health.get(path.split("model_id=", 1)[1], {})
        raise AssertionError(path)

    def post(self, path, body, timeout=None):
        self.calls.append(("POST", path, body))
        return {"choices": [{"message": {"content": "607"}}]}

    def patch(self, path, body):
        self.calls.append(("PATCH", path, body))
        return {}


def row(name, identifier, **params):
    return {
        "model_name": name,
        "litellm_params": params,
        "model_info": {"id": identifier},
    }


class PromptCacheDropTest(unittest.TestCase):
    def test_only_providers_that_refuse_the_parameter_are_patched(self):
        rows = [
            row("gemini-4-neon", "a", model="openai/gemini-4-neon"),
            row("gpt-6-luna", "b", model="openai/gpt-6-luna"),
            row("done", "c", model="anthropic/claude-x",
                additional_drop_params=[maintenance.catalog.DROP_PARAM]),
        ]
        client = FakeClient()
        changes = maintenance.prompt_cache_drop_pass(client, rows, apply=True)
        self.assertEqual(changes, [{"model": "gemini-4-neon", "deployment": "a",
                                    "action": "updated"}])
        self.assertEqual(client.calls, [(
            "PATCH", "/model/a/update",
            {"litellm_params": {"additional_drop_params": ["prompt_cache_key"]}},
        )])

    def test_a_preview_writes_nothing(self):
        rows = [row("gemini-4-neon", "a", model="openai/gemini-4-neon")]
        client = FakeClient()
        changes = maintenance.prompt_cache_drop_pass(client, rows)
        self.assertEqual(changes[0]["action"], "would_update")
        self.assertEqual(client.calls, [])


class RoutingSuffixPassTest(unittest.TestCase):
    def test_suffixed_group_is_renamed_to_canonical_name(self):
        rows = [row("lfm-3-1.7b-openrouter", "a",
                    model="openrouter/lfm-3-1.7b-openrouter")]
        client = FakeClient()
        changes = maintenance.routing_suffix_pass(client, rows, apply=True)
        self.assertEqual(changes, [{
            "model": "lfm-3-1.7b-openrouter", "deployment": "a",
            "action": "updated", "from": "lfm-3-1.7b-openrouter",
            "to": "lfm-3-1.7b",
        }])
        self.assertEqual(client.calls, [
            ("PATCH", "/model/a/update", {"model_name": "lfm-3-1.7b"}),
        ])

    def test_a_preview_writes_nothing(self):
        rows = [row("lfm-3-1.7b-openrouter", "a",
                    model="openrouter/lfm-3-1.7b-openrouter")]
        client = FakeClient()
        changes = maintenance.routing_suffix_pass(client, rows)
        self.assertEqual(changes[0]["action"], "would_update")
        self.assertEqual(client.calls, [])

    def test_collision_with_existing_bare_group_is_reported_not_merged(self):
        rows = [
            row("lfm-3-1.7b", "a", model="openai/lfm-3-1.7b"),
            row("lfm-3-1.7b-openrouter", "b",
                model="openrouter/lfm-3-1.7b-openrouter"),
        ]
        client = FakeClient()
        changes = maintenance.routing_suffix_pass(client, rows, apply=True)
        self.assertEqual(changes, [{
            "model": "lfm-3-1.7b-openrouter", "deployment": "b",
            "action": "skipped_collision", "to": "lfm-3-1.7b",
        }])
        self.assertEqual(client.calls, [])


class PooledTest(unittest.TestCase):
    def test_only_the_shared_bridge_credentials_are_owned(self):
        self.assertTrue(maintenance.pooled({
            "api_base": "http://192.168.68.3:8319/v1",
            "litellm_credential_name": "cursor-chat-bridge",
        }))
        self.assertTrue(maintenance.pooled({
            "api_base": "http://127.0.0.1:8317/v1", "model": "openai/gpt-5.5",
            "litellm_credential_name": "cliproxyapi-shared",
        }))
        self.assertFalse(maintenance.pooled({
            "api_base": "http://127.0.0.1:8317/v1", "model": "gemini/x",
            "litellm_credential_name": "cliproxyapi-shared",
        }))
        self.assertFalse(maintenance.pooled({
            "api_base": "https://api.openai.com/v1",
            "litellm_credential_name": "cursor-chat-bridge",
        }))


class CooldownTest(unittest.TestCase):
    def rows(self):
        return [
            row("gpt-6-luna", "d1", api_base="http://127.0.0.1:8319/v1",
                litellm_credential_name="cursor-chat-bridge", order=1),
            row("gpt-6-luna", "d2", api_base="http://127.0.0.1:8319/v1",
                litellm_credential_name="cursor-chat-bridge", order=2),
        ]

    def test_a_preview_caps_nothing(self):
        client = FakeClient()
        with tempfile.TemporaryDirectory() as home:
            result = maintenance.repair_cooldowns(client, self.rows(), Path(home))
        self.assertEqual(result["changed_this_run"], 2)
        self.assertEqual(client.calls, [])

    def test_apply_caps_and_reports_missing_redis(self):
        rows = self.rows()
        for item in rows:
            item["model_info"]["cooldown_time"] = 5
        info = json.loads(json.dumps(rows))
        for item in info:
            item["model_info"]["cooldown_time"] = 30
        client = FakeClient(info=info)
        with tempfile.TemporaryDirectory() as home, \
                mock.patch.object(maintenance, "REDIS_CONF", Path(home) / "missing.conf"):
            result = maintenance.repair_cooldowns(client, rows, Path(home), apply=True)
            backups = list(Path(home).glob("pooled-cooldown-before-*.json"))
        self.assertEqual(result["changed_this_run"], 2)
        self.assertEqual(result["error"], "redis_config_unavailable")
        self.assertEqual(
            [call[1] for call in client.calls if call[0] == "PATCH"],
            ["/model/d1/update", "/model/d2/update"],
        )
        self.assertTrue(backups)


class CooldownIdsTest(unittest.TestCase):
    """cooldown_ids never raises into cli.run, even with an incomplete Redis conf."""

    def rows(self):
        return [row("gpt-6-luna", "d1"), row("other", "d2"), row("dup", "d1")]

    def test_incomplete_conf_fails_open_without_raising(self):
        self.assertEqual(maintenance.cooldown_ids(self.rows(), config={}), set())
        self.assertEqual(
            maintenance.cooldown_ids(self.rows(), config={"requirepass": []}),
            set(),
        )
        found, ok = maintenance.cooldown_lookup(self.rows(), config={})
        self.assertEqual(found, set())
        self.assertFalse(ok)

    def test_reads_every_id_in_one_mget(self):
        calls = []

        def fake(*args, config=None, **kwargs):
            calls.append(args)
            return [None, {"cooldown_time": 30}]

        with mock.patch.object(maintenance, "redis_command", side_effect=fake):
            found, ok = maintenance.cooldown_lookup(
                self.rows(), config={"requirepass": ["x"]},
            )
        self.assertTrue(ok)
        self.assertEqual(found, {"d2"})
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], "MGET")
        self.assertEqual(
            calls[0][1:],
            (maintenance.cooldown_key("d1"), maintenance.cooldown_key("d2")),
        )
        with mock.patch.object(maintenance, "redis_command", side_effect=fake):
            self.assertEqual(
                maintenance.cooldown_ids(self.rows(), config={"requirepass": ["x"]}),
                {"d2"},
            )
        self.assertEqual(len(calls), 2)

    def test_a_failed_mget_is_no_evidence(self):
        with mock.patch.object(
            maintenance, "redis_command", side_effect=RuntimeError("redis down"),
        ):
            found, ok = maintenance.cooldown_lookup(
                self.rows(), config={"requirepass": ["x"]},
            )
        self.assertEqual(found, set())
        self.assertFalse(ok)

    def test_an_mget_reply_of_the_wrong_length_is_no_evidence(self):
        # Pairing a short or long reply with the id list would attribute a
        # cooldown to the wrong deployment, so a length mismatch is rejected.
        for reply in ([None], [None, {"cooldown_time": 30}, None]):
            with mock.patch.object(maintenance, "redis_command", return_value=reply):
                found, ok = maintenance.cooldown_lookup(
                    self.rows(), config={"requirepass": ["x"]},
                )
            self.assertEqual(found, set(), reply)
            self.assertFalse(ok, reply)
            with mock.patch.object(maintenance, "redis_command", return_value=reply):
                self.assertEqual(
                    maintenance.cooldown_ids(self.rows(), config={"requirepass": ["x"]}),
                    set(),
                )

    def test_an_mget_reply_that_is_not_a_list_is_no_evidence(self):
        for reply in ("OK", {"d1": 1}, None, 3):
            with mock.patch.object(maintenance, "redis_command", return_value=reply):
                found, ok = maintenance.cooldown_lookup(
                    self.rows(), config={"requirepass": ["x"]},
                )
            self.assertEqual(found, set(), reply)
            self.assertFalse(ok, reply)

    def test_a_roster_without_ids_needs_no_redis_call(self):
        with mock.patch.object(maintenance, "redis_command") as command:
            found, ok = maintenance.cooldown_lookup(
                [{"model_name": "x", "model_info": {}}], config={"requirepass": ["x"]},
            )
        command.assert_not_called()
        self.assertEqual(found, set())
        self.assertTrue(ok)


class HealthTest(unittest.TestCase):
    def test_summary_separates_restrictions_and_skips_media(self):
        rows = [
            row("gpt-a", "a", model="openai/a"),
            row("gpt-b", "b", model="openai/b"),
            row("image", "c", model="openai/c"),
        ]
        rows[0]["model_info"]["mode"] = "chat"
        rows[1]["model_info"]["mode"] = "chat"
        rows[2]["model_info"]["mode"] = "image_generation"
        client = FakeClient(health={
            "a": {"healthy_endpoints": [{"model_id": "a"}]},
            "b": {"unhealthy_endpoints": [{
                "model_id": "b", "exception_status": 429,
                "error": "rate limit exceeded",
            }]},
        })
        with tempfile.TemporaryDirectory() as home:
            summary = maintenance.health_report(client, rows, Path(home), workers=1)
            report = json.loads((Path(home) / "deployment-health-results.json").read_text())
        self.assertEqual(summary["healthy"], 1)
        self.assertEqual(summary["unhealthy"], 1)
        self.assertEqual(summary["not_tested"], 1)
        self.assertEqual(summary["account_restrictions"], 1)
        self.assertEqual(report["summary"], summary)


class ChatOnlyTransportTest(unittest.TestCase):
    def test_rewrites_nvidia_openai_deployments_to_hosted_vllm(self):
        nvidia_row = row(
            "minimax-m3.1-flash", "n1",
            model="openai/minimaxai/minimax-m3.1-flash",
            api_base="https://integrate.api.nvidia.com/v1",
        )
        glm_row = row(
            "glm-5.3-flash", "n2",
            model="openai/z-ai/glm-5.3-flash",
            custom_llm_provider="openai",
            api_base="https://integrate.api.nvidia.com/v1",
        )
        glm_row["model_info"]["litellm_provider"] = "openai"
        already_fixed = row(
            "mistral-large-4", "n3",
            model="hosted_vllm/mistralai/mistral-large-4-1t-a52b",
            custom_llm_provider="hosted_vllm",
            api_base="https://integrate.api.nvidia.com/v1",
        )
        openai_row = row(
            "gpt-5.5", "o1",
            model="openai/gpt-5.5",
            custom_llm_provider="openai",
            api_base="https://api.openai.com/v1",
        )
        client = FakeClient()
        changes = maintenance.chat_only_transport_pass(
            client, [nvidia_row, glm_row, already_fixed, openai_row], apply=True
        )
        self.assertEqual(changes, [
            {
                "model": "minimax-m3.1-flash", "deployment": "n1",
                "action": "updated",
                "from": "openai/minimaxai/minimax-m3.1-flash",
                "to": "hosted_vllm/minimaxai/minimax-m3.1-flash",
            },
            {
                "model": "glm-5.3-flash", "deployment": "n2",
                "action": "updated",
                "from": "openai/z-ai/glm-5.3-flash",
                "to": "hosted_vllm/z-ai/glm-5.3-flash",
            },
        ])
        self.assertEqual(client.calls, [
            (
                "PATCH", "/model/n1/update",
                {"litellm_params": {
                    "model": "hosted_vllm/minimaxai/minimax-m3.1-flash",
                    "custom_llm_provider": "hosted_vllm",
                }},
            ),
            (
                "PATCH", "/model/n2/update",
                {
                    "litellm_params": {
                        "model": "hosted_vllm/z-ai/glm-5.3-flash",
                        "custom_llm_provider": "hosted_vllm",
                    },
                    "model_info": {"litellm_provider": "hosted_vllm"},
                },
            ),
        ])

    def test_preview_writes_nothing(self):
        rows = [row(
            "minimax-m3.1-flash", "n1",
            model="openai/minimaxai/minimax-m3.1-flash",
            api_base="https://integrate.api.nvidia.com/v1",
        )]
        client = FakeClient()
        changes = maintenance.chat_only_transport_pass(client, rows)
        self.assertEqual(changes[0]["action"], "would_update")
        self.assertEqual(changes[0]["to"], "hosted_vllm/minimaxai/minimax-m3.1-flash")
        self.assertEqual(client.calls, [])



class PriceSyncPassTest(unittest.TestCase):
    PRICES = {
        "openrouter/bytedance-seed/seed-1.6": {
            "litellm_provider": "openrouter",
            "mode": "chat",
            "input_cost_per_token": 2.5e-07,
            "output_cost_per_token": 2e-06,
        },
        "xai/grok-imagine-image-2.0": {
            "litellm_provider": "xai",
            "mode": "image_generation",
            "input_cost_per_image": 0.02,
            "output_cost_per_image": 0.02,
        },
    }

    def test_fills_local_free_and_catalog_prices_without_overwriting_existing(self):
        local_row = row("gemma-4-e4b", "l1", model="lm_studio/google/gemma-4-e4b", custom_llm_provider="lm_studio")
        free_row = row("nemotron-openrouter", "f1", model="openrouter/nvidia/nemotron:free", custom_llm_provider="openrouter")
        catalog_row = row("seed-1.6", "c1", model="openai/seed-1.6", custom_llm_provider="openai")
        image_row = {
            "model_name": "grok-imagine-image-2.0",
            "litellm_params": {"model": "xai/grok-imagine-image-2.0", "custom_llm_provider": "xai"},
            "model_info": {"id": "i1", "mode": "image_generation"},
        }
        already_priced = {
            "model_name": "seed-1.6",
            "litellm_params": {"model": "openai/seed-1.6"},
            "model_info": {"id": "p1", "input_cost_per_token": 1e-06, "output_cost_per_token": 2e-06},
        }
        router_row = row("auto-advisor", "r1", model="auto_router/complexity_router")

        client = FakeClient()
        changes = maintenance.price_sync_pass(
            client,
            [local_row, free_row, catalog_row, image_row, already_priced, router_row],
            self.PRICES,
            apply=True,
        )
        self.assertEqual([c["deployment"] for c in changes], ["l1", "f1", "c1", "i1"])
        self.assertEqual(changes[0]["costs"], {"input_cost_per_token": 0.0, "output_cost_per_token": 0.0})
        self.assertEqual(changes[1]["costs"], {"input_cost_per_token": 0.0, "output_cost_per_token": 0.0})
        self.assertEqual(changes[2]["costs"], {"input_cost_per_token": 2.5e-07, "output_cost_per_token": 2e-06})
        self.assertEqual(changes[2]["price_key"], "openrouter/bytedance-seed/seed-1.6")
        self.assertEqual(changes[3]["costs"], {"input_cost_per_image": 0.02, "output_cost_per_image": 0.02})
        self.assertEqual(len(client.calls), 4)
        self.assertEqual(
            client.calls[0][2]["litellm_params"],
            {"input_cost_per_token": 0.0, "output_cost_per_token": 0.0},
        )
        self.assertEqual(
            client.calls[2][2]["litellm_params"],
            {"input_cost_per_token": 2.5e-07, "output_cost_per_token": 2e-06},
        )

    def test_price_backfill_preserves_explicit_benchmark_aliases(self):
        for alias in ("aa_base_model", "benchmark_base"):
            with self.subTest(alias=alias):
                deployment = row("seed-1.6", "c1", model="openai/seed-1.6")
                deployment["model_info"][alias] = "operator-alias"
                client = FakeClient()
                changes = maintenance.price_sync_pass(client, [deployment], self.PRICES, apply=True)
                self.assertEqual(changes[0]["action"], "updated")
                self.assertNotIn("model_info", client.calls[0][2])

    def test_preview_writes_nothing(self):
        rows = [row("seed-1.6", "c1", model="openai/seed-1.6")]
        client = FakeClient()
        changes = maintenance.price_sync_pass(client, rows, self.PRICES, apply=False)
        self.assertEqual(changes[0]["action"], "would_update")
        self.assertEqual(client.calls, [])


class RouterCooldownTest(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp())

    def test_a_router_is_pinned_open_while_members_keep_theirs(self):
        router = row("auto", "r1")
        member = row("cheap", "m1")
        # ``info`` mirrors what the gateway would answer after the patch, so the
        # verification step reads a real state instead of the input rows.
        client = FakeClient(info=[row("auto", "r1"), row("cheap", "m1")])

        def patch(path, body):
            client.calls.append(("PATCH", path, body))
            for stored in client.info:
                if "/model/" + stored["model_info"]["id"] + "/update" == path:
                    stored["model_info"].update(body["model_info"])
            return {"ok": True}

        client.patch = patch
        result = maintenance.exempt_router_cooldowns(
            client, [router, member], self.home, apply=True
        )
        self.assertEqual(result["changed"], ["r1"])
        patched = [call for call in client.calls if call[0] == "PATCH"]
        self.assertEqual(patched[0][1], "/model/r1/update")
        self.assertEqual(patched[0][2]["model_info"], maintenance.ROUTER_COOLDOWN_EXEMPT)
        self.assertNotIn("/model/m1/update", [call[1] for call in patched])

    def test_an_exempt_router_is_not_patched_again(self):
        router = row("auto", "r1")
        router["model_info"].update(maintenance.ROUTER_COOLDOWN_EXEMPT)
        client = FakeClient(info=[router])
        result = maintenance.exempt_router_cooldowns(
            client, [router], self.home, apply=True
        )
        self.assertEqual(result["changed"], [])
        self.assertEqual([call for call in client.calls if call[0] == "PATCH"], [])

    def test_a_gateway_that_drops_the_override_is_reported(self):
        router = row("auto", "r1")
        client = FakeClient(info=[row("auto", "r1")])
        result = maintenance.exempt_router_cooldowns(
            client, [router], self.home, apply=True
        )
        self.assertEqual(result["changed"], ["r1"])
        self.assertFalse(result["verified"])
        self.assertEqual(result["missing"], ["r1"])

    def test_a_preview_writes_nothing(self):
        router = row("auto", "r1")
        client = FakeClient(info=[router])
        result = maintenance.exempt_router_cooldowns(
            client, [router], self.home, apply=False
        )
        self.assertEqual(result["would_change"], ["r1"])
        self.assertEqual([call for call in client.calls if call[0] == "PATCH"], [])


if __name__ == "__main__":
    unittest.main()


class CooldownCapTest(unittest.TestCase):
    """Capping must not overwrite a cooldown the gateway wrote meanwhile."""

    ROW = {
        "model_name": "pool-a",
        "litellm_params": {
            "api_base": "http://127.0.0.1:8319", "model": "bridge/a", "order": 1,
        },
        "model_info": {"id": "dep-a", "cooldown_time": maintenance.COOLDOWN_CAP},
    }

    def run_cap(self, current_value):
        seen = []

        def fake_redis(*args, config=None, **kwargs):
            seen.append(args)
            if args[0] == "TTL":
                return 86400
            if args[0] == "GET":
                return '{"cooldown_time": 86400}'
            if args[0] == "EVAL":
                return 1 if current_value == args[4] else 0
            raise AssertionError(args[0])

        with mock.patch.object(maintenance, "redis_config", return_value={}), \
                mock.patch.object(maintenance, "redis_command", side_effect=fake_redis), \
                mock.patch.object(maintenance, "_probe_fixture",
                                  return_value={"passed": True}):
            report = maintenance.repair_cooldowns(
                FakeClient(), [self.ROW], Path(tempfile.mkdtemp()), apply=True
            )
        return report, seen

    def test_the_cap_is_one_compare_and_set(self):
        report, seen = self.run_cap(current_value='{"cooldown_time": 86400}')
        evals = [args for args in seen if args[0] == "EVAL" and "SET" in args[1]]
        self.assertEqual(len(evals), 1)
        # The observed payload is the compare value: a plain SET here would
        # overwrite a cooldown the gateway wrote between the GET and the write.
        self.assertEqual(evals[0][4], '{"cooldown_time": 86400}')
        self.assertEqual(report["capped"][0]["capped_to"], maintenance.COOLDOWN_CAP)

    def test_a_changed_cooldown_is_reported_not_overwritten(self):
        report, _ = self.run_cap(current_value='{"cooldown_time": 120}')
        self.assertEqual(
            report["capped"][0].get("skipped"), "cooldown_changed_during_cap"
        )
        self.assertNotIn("capped_to", report["capped"][0])

class SupportedParametersTest(unittest.TestCase):
    def test_exact_match_precedes_normalized_suffix_and_provider_values(self):
        from auto_router_pool import parameter_sources
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            parameter_sources.refresh(home, fetcher=lambda _: {"models": [
                {"id": "openai/gpt-6", "supported_parameters": ["tools"]},
                {"id": "alias-model", "aliases": ["provider/model-openrouter"], "supported_parameters": ["temperature"]},
            ]}, now=100)
            rows = [row("gpt-6-openrouter", "a", model="openai/gpt-6-openrouter")]
            client = FakeClient()
            result = parameter_sources.enrich(client, rows, home, now=100)
            self.assertEqual(result["updated"], 1)
            self.assertEqual(result["changes"][0]["supported_parameters"], ["tools"])
            rows[0]["model_info"]["supported_parameters"] = ["provider-value"]
            self.assertEqual(parameter_sources.enrich(client, rows, home, now=100)["updated"], 0)

    def test_malformed_source_fails_closed_and_expiry_refetches(self):
        from auto_router_pool import parameter_sources
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            bad = parameter_sources.refresh(home, fetcher=lambda _: {"bad": []}, now=100)
            self.assertIn("error", bad)
            calls = []
            fetch = lambda _: calls.append(1) or {"models": [{"id": "x", "supported_parameters": []}]}
            parameter_sources.refresh(home, fetcher=fetch, now=100)
            parameter_sources.refresh(home, fetcher=fetch, now=100 + parameter_sources.DEFAULT_TTL_SECONDS + 1)
            self.assertEqual(len(calls), 2)

class SupportedParametersReviewTest(unittest.TestCase):
    def test_provider_nested_and_ambiguous_normalized_catalogue(self):
        from auto_router_pool import parameter_sources
        nested = {"models": {"openai": {"models": {
            "gpt-6": {"supported_parameters": ["tools", "tools"]},
        }}, "other": {"gpt-6-openrouter": {"supported_parameters": ["temperature"]}}}}
        parsed = parameter_sources.parse(nested, source="u", fetched_at="t")
        self.assertEqual(parsed["_exact"]["openai/gpt-6"][0]["supported_parameters"], ["tools"])
        self.assertTrue(parsed["gpt-6"].get("_ambiguous"))

    def test_cache_isolated_by_url_and_ttl_boundary(self):
        from auto_router_pool import parameter_sources
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            calls = []
            fetch = lambda url: calls.append(url) or {"models": [{"id": "x", "supported_parameters": []}]}
            parameter_sources.refresh(home, url="a", fetcher=fetch, now=100)
            self.assertTrue(parameter_sources.refresh(home, url="a", fetcher=fetch, now=100 + parameter_sources.DEFAULT_TTL_SECONDS)["cached"])
            self.assertFalse(parameter_sources.refresh(home, url="b", fetcher=fetch, now=100 + parameter_sources.DEFAULT_TTL_SECONDS)["cached"])
            self.assertEqual(calls, ["a", "b"])

    def test_no_deployment_id_and_failed_patch_are_reported(self):
        from auto_router_pool import parameter_sources
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            parameter_sources.refresh(home, fetcher=lambda _: {"models": [{"id": "x", "supported_parameters": ["tools"]}]}, now=100)
            client = FakeClient()
            client.patch = lambda path, body: {"error_status": 500}
            report = parameter_sources.enrich(client, [row("x", None)], home, apply=True, now=100)
            self.assertEqual(report["changes"][0]["action"], "no_deployment_id")
            report = parameter_sources.enrich(client, [row("x", "d")], home, apply=True, now=100)
            self.assertEqual(report["changes"][0]["action"], "failed")


class SupportedParametersCliTest(unittest.TestCase):
    def test_url_apply_and_refresh_flags_are_exposed(self):
        from auto_router_pool.cli import parse_args
        args = parse_args(["--supported-parameters", "--supported-parameters-url", "https://example.invalid/x", "--refresh-source", "--apply"])
        self.assertTrue(args.supported_parameters)
        self.assertTrue(args.refresh_source)
        self.assertTrue(args.apply)
        self.assertEqual(args.supported_parameters_url, "https://example.invalid/x")

class SupportedParametersGapTest(unittest.TestCase):
    def test_provider_card_id_cannot_overwrite_qualified_key(self):
        from auto_router_pool import parameter_sources
        parsed = parameter_sources.parse({"models": {"openai": {"models": {
            "gpt-6": {"id": "wrong", "supported_parameters": ["tools"]},
        }} }}, source="u", fetched_at="t")
        self.assertIn("openai/gpt-6", parsed["_exact"])
        self.assertNotIn("wrong", parsed["_exact"])

    def test_duplicate_exact_id_is_rejected(self):
        from auto_router_pool import parameter_sources
        with self.assertRaisesRegex(ValueError, "duplicate"):
            parameter_sources.parse({"models": [
                {"id": "x", "supported_parameters": []},
                {"id": "x", "supported_parameters": ["tools"]},
            ]}, source="u", fetched_at="t")

    def test_ambiguity_is_reported_not_unmatched_and_confidence_is_match_type(self):
        from auto_router_pool import parameter_sources
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            parameter_sources.refresh(home, fetcher=lambda _: {"models": [
                {"id": "openai/gpt-6", "aliases": ["gpt-6-openrouter"], "supported_parameters": ["tools"]},
                {"id": "other/gpt-6", "supported_parameters": ["temperature"]},
            ]}, now=100)
            report = parameter_sources.enrich(FakeClient(), [row("gpt-6-openrouter", "d")], home, now=100)
            self.assertEqual(report["changes"][0]["action"], "ambiguous")
            self.assertEqual(report["unmatched"], 0)

    def test_normalized_match_sets_normalized_confidence(self):
        from auto_router_pool import parameter_sources
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            parameter_sources.refresh(home, fetcher=lambda _: {"models": [{"id": "openai/gpt-6", "supported_parameters": ["tools"]}]}, now=100)
            report = parameter_sources.enrich(FakeClient(), [row("GPT 6", "d")], home, now=100)
            self.assertEqual(report["changes"][0]["supported_parameters_match_confidence"], "normalized")

    def test_cache_write_failure_is_reported(self):
        from auto_router_pool import parameter_sources
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(parameter_sources.jsonstore, "write_atomic", return_value=False):
            report = parameter_sources.refresh(Path(directory), fetcher=lambda _: {"models": [{"id": "x", "supported_parameters": []}]}, now=100)
            self.assertEqual(report["error"], "cache_write_failed")
