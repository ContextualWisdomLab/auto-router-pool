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
    if name in {"auto", "auto-classify", "auto-strix", "auto-advisor"}:
        params.setdefault("complexity_router_config", {"tiers": {}})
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

    def test_same_mode_suffixed_group_normalizes_into_existing_bare_group(self):
        rows = [
            row("particle-1", "a", model="openai/particle-1"),
            row("particle-1-openrouter", "b",
                model="openrouter/particle-ai/particle-1:free"),
        ]
        client = FakeClient()
        changes = maintenance.routing_suffix_pass(client, rows, apply=True)
        self.assertEqual(changes, [{
            "model": "particle-1-openrouter", "deployment": "b",
            "action": "updated", "from": "particle-1-openrouter",
            "to": "particle-1", "merged": True,
        }])
        self.assertEqual(client.calls, [
            ("PATCH", "/model/b/update", {"model_name": "particle-1"}),
        ])
        self.assertEqual(rows[1]["model_name"], "particle-1")

    def test_mode_conflict_with_existing_bare_group_is_skipped(self):
        chat_row = row("lfm-3-1.7b", "a", model="openai/lfm-3-1.7b")
        chat_row["model_info"]["mode"] = "chat"
        embed_row = row("lfm-3-1.7b-vertex", "b", model="vertex_ai/lfm-3-1.7b")
        embed_row["model_info"]["mode"] = "embedding"
        client = FakeClient()
        changes = maintenance.routing_suffix_pass(
            client, [chat_row, embed_row], apply=True
        )
        self.assertEqual(changes, [{
            "model": "lfm-3-1.7b-vertex", "deployment": "b",
            "action": "skipped_collision", "to": "lfm-3-1.7b",
            "reason": "mode_conflict",
        }])
        self.assertEqual(client.calls, [])

    def test_additional_provider_suffixes_are_normalized(self):
        rows = [row("gemini-4-neon-experiential", "a",
                    model="openai/gemini-4-neon")]
        client = FakeClient()
        changes = maintenance.routing_suffix_pass(client, rows, apply=True)
        self.assertEqual(changes, [{
            "model": "gemini-4-neon-experiential", "deployment": "a",
            "action": "updated", "from": "gemini-4-neon-experiential",
            "to": "gemini-4-neon",
        }])
        self.assertEqual(client.calls, [
            ("PATCH", "/model/a/update", {"model_name": "gemini-4-neon"}),
        ])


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


class DirectCooldownCapTest(unittest.TestCase):
    """A direct deployment benches for the router cooldown, not just a bridge.

    2026-12-29 17:07 KST: a tier whose only member was a direct NVIDIA
    deployment answered 429 for 245 seconds after one upstream rate limit,
    and sixteen client sessions retried in lockstep at that horizon.
    """

    def rows(self):
        direct = row("nemotron-x", "d1", model="hosted_vllm/nvidia/nemotron-x",
                     litellm_credential_name="nvidia")
        blocked = row("nemotron-x", "d2", model="hosted_vllm/nvidia/nemotron-x")
        blocked["model_info"]["blocked"] = True
        router = row("auto", "r1")
        return [direct, blocked, router]

    def test_preview_selects_direct_but_not_blocked_or_router(self):
        client = FakeClient()
        with tempfile.TemporaryDirectory() as home:
            result = maintenance.repair_cooldowns(client, self.rows(), Path(home))
        self.assertEqual(result["capped_deployments"], 1)
        self.assertEqual(result["pooled_deployments"], 0)
        self.assertEqual(result["would_change"], ["d1"])
        self.assertEqual(client.calls, [])

    def test_apply_caps_direct_without_probing_it(self):
        rows = self.rows()
        info = json.loads(json.dumps(rows))
        info[0]["model_info"]["cooldown_time"] = maintenance.COOLDOWN_CAP
        client = FakeClient(info=info)
        with tempfile.TemporaryDirectory() as home, \
                mock.patch.object(maintenance, "redis_config", return_value={}), \
                mock.patch.object(maintenance, "redis_command", return_value=-2), \
                mock.patch.object(maintenance, "_probe_fixture") as probe:
            result = maintenance.repair_cooldowns(
                client, rows, Path(home), apply=True
            )
        self.assertEqual(
            [call[1] for call in client.calls if call[0] == "PATCH"],
            ["/model/d1/update"],
        )
        self.assertTrue(result["verified"])
        probe.assert_not_called()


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


class CooldownCapTest(unittest.TestCase):
    """Capping must not overwrite a cooldown the gateway wrote meanwhile."""

    ROW = {
        "model_name": "pool-a",
        "litellm_params": {
            "api_base": "http://127.0.0.1:8319", "model": "bridge/a", "order": 1,
        },
        "model_info": {"id": "dep-a", "cooldown_time": maintenance.COOLDOWN_CAP},
    }

    def run_cap(self, current_value, cap_only=False):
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
                                  return_value={"passed": True}) as probe:
            self.probe = probe
            report = maintenance.repair_cooldowns(
                FakeClient(), [self.ROW], Path(tempfile.mkdtemp()), apply=True,
                cap_only=cap_only,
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

    def test_cap_only_caps_without_probing(self):
        # The five-minute cadence must not spend quota on recovery probes;
        # it only shortens TTLs an upstream Retry-After rewrote.
        report, _ = self.run_cap(
            current_value='{"cooldown_time": 86400}', cap_only=True)
        self.probe.assert_not_called()
        self.assertEqual(report["capped"][0]["capped_to"], maintenance.COOLDOWN_CAP)

    def test_cap_only_still_needs_redis_for_the_ttl_cap(self):
        # Cap-only skips the probes, not Redis: shortening the TTL is Redis
        # work, so an unreadable Redis config must stay an explicit error
        # instead of a silent success that leaves the TTL at minutes.
        with tempfile.TemporaryDirectory() as home, \
                mock.patch.object(
                    maintenance, "REDIS_CONF", Path(home) / "missing.conf"
                ), \
                mock.patch.object(maintenance, "_probe_fixture") as probe:
            report = maintenance.repair_cooldowns(
                FakeClient(), [dict(self.ROW)], Path(home), apply=True,
                cap_only=True,
            )
        probe.assert_not_called()
        self.assertEqual(report["error"], "redis_config_unavailable")
        self.assertEqual(report["cleared"], 0)


class SupportedParametersTest(unittest.TestCase):
    def test_exact_match_precedes_normalized_suffix_and_provider_values(self):
        from auto_router_pool import parameter_sources
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            parameter_sources.refresh(home, fetcher=lambda _: {"models": [
                {"id": "openai/gpt-6", "supported_parameters": ["tools"]},
                {"id": "alias-model", "aliases": ["provider/model-openrouter"], "supported_parameters": ["temperature"]},
            ]}, now=100)
            rows = [row("gpt-6-openrouter", "a", model="openrouter/openai/gpt-6-openrouter")]
            client = FakeClient()
            result = parameter_sources.enrich(client, rows, home, now=100)
            self.assertEqual(result["updated"], 1)
            self.assertEqual(result["changes"][0]["supported_parameters"], ["tools"])
            rows[0]["model_info"]["supported_parameters"] = ["provider-value"]
            self.assertEqual(parameter_sources.enrich(client, rows, home, now=100)["updated"], 0)

    def test_openrouter_api_payload_and_provider_scope(self):
        from auto_router_pool import parameter_sources
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            payload = {"data": [{"id": "openai/gpt-6", "canonical_slug": "openai/gpt-6-2026",
                                  "supported_parameters": ["tools", "temperature"]}]}
            result = parameter_sources.refresh(
                home, url=parameter_sources.DEFAULT_URL,
                fetcher=lambda _: payload, now=100,
            )
            self.assertEqual(result["models"], 2)
            rows = [
                row("gpt-6", "openrouter-1", model="openrouter/openai/gpt-6"),
                row("gpt-6", "direct-1", model="openai/gpt-6"),
            ]
            report = parameter_sources.enrich(
                FakeClient(), rows, home, now=100,
                url=parameter_sources.DEFAULT_URL,
            )
            self.assertEqual(report["updated"], 1)
            self.assertEqual(report["changes"][0]["supported_parameters"],
                             ["tools", "temperature"])

    def test_models_dev_colliding_provider_claims_remain_provider_scoped(self):
        from auto_router_pool import parameter_sources
        payload = {
            "openai": {"models": {"gpt-6": {"reasoning": True}}},
            "another-provider": {"models": {"gpt-6": {"reasoning": False}}},
        }
        records = parameter_sources.parse_reasoning(
            payload, source=parameter_sources.MODELS_DEV_URL, fetched_at="now"
        )
        self.assertTrue(records["openai::gpt-6"]["reasoning"])
        self.assertFalse(records["another-provider::gpt-6"]["reasoning"])
        self.assertNotIn("gpt-6", records)

    def test_models_dev_provider_map_only_yields_reasoning_evidence(self):
        from auto_router_pool import parameter_sources
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            payload = {"openai": {"models": {
                "gpt-6": {"reasoning": True,
                          "reasoning_options": [{"type": "effort", "values": ["low", "high"]}]}
            }}}
            parameter_sources.refresh(
                home, url=parameter_sources.MODELS_DEV_URL,
                fetcher=lambda _: payload, now=100,
                name=parameter_sources.REASONING_CACHE_NAME,
                parser=parameter_sources.parse_reasoning,
            )
            models = parameter_sources.load(home, parameter_sources.REASONING_CACHE_NAME)["models"]
            self.assertIs(models["gpt-6"]["reasoning"], True)
            self.assertNotIn("supported_parameters", models["gpt-6"])

    def test_provider_scope_prevents_a_cross_provider_reasoning_claim(self):
        from auto_router_pool import parameter_sources
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            payload = {"openai": {"models": {
                "gpt-6": {"reasoning": True},
            }}}
            parameter_sources.refresh(
                home, url=parameter_sources.MODELS_DEV_URL, fetcher=lambda _: payload,
                now=100, name=parameter_sources.REASONING_CACHE_NAME,
                parser=parameter_sources.parse_reasoning,
            )
            rows = [row("gpt-6", "deployment-1", model="anthropic/gpt-6")]
            report = parameter_sources.enrich(
                FakeClient(), rows, home, now=100,
                url=parameter_sources.DEFAULT_URL,
            )
            self.assertEqual(report["coverage"]["reasoning_matched"], 0)
            self.assertEqual(report["reasoning_unmatched"], 1)
            self.assertEqual(report["changes"], [])

    def test_apply_accumulates_field_sets_and_verifies_readback(self):
        from auto_router_pool import parameter_sources

        class UpdatingClient(FakeClient):
            def __init__(self):
                super().__init__()
                self.info = [{"model_info": {"id": "route-id"}}]

            def patch(self, path, body):
                self.calls.append(("PATCH", path, body))
                self.info[0].setdefault("model_info", {}).update(body["model_info"])
                return {}

        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            parameter_sources.refresh(
                home, url=parameter_sources.DEFAULT_URL, now=100,
                fetcher=lambda _: {"data": [{"id": "openai/gpt-6",
                    "supported_parameters": ["tools"]}]},
            )
            parameter_sources.refresh(
                home, url=parameter_sources.MODELS_DEV_URL, now=100,
                name=parameter_sources.REASONING_CACHE_NAME,
                parser=parameter_sources.parse_reasoning,
                fetcher=lambda _: {"openai": {"models": {"gpt-6": {
                    "reasoning": True,
                }}}},
            )
            client = UpdatingClient()
            source_payloads = {
                parameter_sources.DEFAULT_URL: {"data": [{"id": "openai/gpt-6",
                    "supported_parameters": ["tools"]}]},
                parameter_sources.MODELS_DEV_URL: {"openai": {"models": {"gpt-6": {
                    "reasoning": True,
                }}}},
            }
            report = parameter_sources.enrich(
                client, [row("gpt-6", "route-id", model="openrouter/openai/gpt-6")],
                home, apply=True, now=100,
                fetcher=lambda source: source_payloads[source],
            )
            self.assertEqual(report["readback"], {"route-id": True})
            model_info = client.info[0]["model_info"]
            self.assertEqual(model_info["supports_reasoning"], True)
            self.assertEqual(model_info["supported_parameters"], ["tools"])

    def test_a_failed_fetch_serves_only_a_readable_cache_from_the_same_source(self):
        from auto_router_pool import parameter_sources

        def offline(_):
            raise OSError("offline")

        good = {"models": [{"id": "x", "supported_parameters": ["tools"]}]}
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            parameter_sources.refresh(home, url="https://a.test/models",
                                      fetcher=lambda _: good, now=100)
            same = parameter_sources.refresh(home, url="https://a.test/models",
                                             fetcher=offline, now=10**9)
            self.assertTrue(same["stale"])
            self.assertEqual(same["models"], 1)
            other = parameter_sources.refresh(home, url="https://b.test/models",
                                              fetcher=offline, now=100)
            self.assertFalse(other["cached"])
            self.assertEqual(other["models"], 0)
            path = home / parameter_sources.CACHE_NAME
            cache = json.loads(path.read_text())
            path.write_text(json.dumps({**cache, "fetched_at": "invalid"}))
            unreadable = parameter_sources.refresh(home, url="https://a.test/models",
                                                   fetcher=offline, now=100)
            self.assertFalse(unreadable["cached"])

    def test_enrich_applies_only_a_cache_that_refresh_would_accept(self):
        # refresh() and enrich() must agree on cache validity: a cache from
        # another source, or one with an unreadable stamp, is not evidence.
        from auto_router_pool import parameter_sources

        def offline(_):
            raise OSError("offline")

        good = {"models": [{"id": "openai/gpt-6", "supported_parameters": ["tools"]}]}
        reasoning = {"openai": {"models": {"gpt-6": {"reasoning": True}}}}
        rows = [row("gpt-6", "route-id", model="openai/gpt-6")]
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            parameter_sources.refresh(home, url="https://a.test/models",
                                      fetcher=lambda _: good, now=100)
            other = parameter_sources.enrich(FakeClient(), rows, home, apply=True,
                                             url="https://b.test/models",
                                             fetcher=offline, now=100)
            self.assertEqual(other["changes"], [])
            path = home / parameter_sources.CACHE_NAME
            cache = json.loads(path.read_text())
            path.write_text(json.dumps({**cache, "fetched_at": "invalid"}))
            unreadable = parameter_sources.enrich(FakeClient(), rows, home, apply=True,
                                                  url="https://a.test/models",
                                                  fetcher=offline, now=100)
            self.assertEqual(unreadable["changes"], [])

            parameter_sources.refresh(
                home, url=parameter_sources.MODELS_DEV_URL, fetcher=lambda _: reasoning,
                now=100, name=parameter_sources.REASONING_CACHE_NAME,
                parser=parameter_sources.parse_reasoning,
            )
            path = home / parameter_sources.REASONING_CACHE_NAME
            cache = json.loads(path.read_text())
            path.write_text(json.dumps({**cache, "fetched_at": "invalid"}))
            stale_reasoning = parameter_sources.enrich(
                FakeClient(), rows, home, apply=True, url="https://a.test/models",
                fetcher=offline, now=100,
            )
            self.assertEqual(stale_reasoning["changes"], [])

    def test_a_non_object_provider_models_value_is_an_unsupported_shape(self):
        from auto_router_pool import parameter_sources
        payload = {"a": {"models": ["x"]},
                   "b": {"models": {"m": {"tool_call": True}}}}
        with self.assertRaisesRegex(ValueError, "unsupported_source_shape"):
            parameter_sources.parse(payload, source="s", fetched_at="now")

    def test_a_failed_reasoning_patch_still_backfills_parameters(self):
        from auto_router_pool import parameter_sources

        class RefusingReasoning(FakeClient):
            def __init__(self):
                super().__init__(info=[{"model_info": {"id": "route-id"}}])

            def patch(self, path, body):
                self.calls.append(("PATCH", path, body))
                if "supports_reasoning" in body["model_info"]:
                    return {"error_status": 500}
                self.info[0]["model_info"].update(body["model_info"])
                return {}

        payloads = {
            parameter_sources.DEFAULT_URL: {"data": [{"id": "openai/gpt-6",
                "supported_parameters": ["tools"]}]},
            parameter_sources.MODELS_DEV_URL: {"openai": {"models": {"gpt-6": {
                "reasoning": True}}}},
        }
        with tempfile.TemporaryDirectory() as directory:
            client = RefusingReasoning()
            report = parameter_sources.enrich(
                client, [row("gpt-6", "route-id", model="openrouter/openai/gpt-6")],
                Path(directory), apply=True, now=100,
                fetcher=lambda source: payloads[source],
            )
        actions = [change["action"] for change in report["changes"]]
        self.assertEqual(actions, ["failed_reasoning", "updated"])
        self.assertEqual(client.info[0]["model_info"]["supported_parameters"], ["tools"])
        self.assertEqual(report["readback"], {"route-id": True})

    def test_malformed_source_fails_closed_and_expiry_refetches(self):
        from auto_router_pool import parameter_sources
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            bad = parameter_sources.refresh(home, fetcher=lambda _: {"bad": []}, now=100)
            self.assertIn("error", bad)
            calls = []

            def fetch(_):
                calls.append(1)
                return {"models": [{"id": "x", "supported_parameters": []}]}

            parameter_sources.refresh(home, fetcher=fetch, now=100)
            parameter_sources.refresh(home, fetcher=fetch, now=100 + parameter_sources.DEFAULT_TTL_SECONDS + 1)
            self.assertEqual(len(calls), 2)


class NonTokenCostSyncTest(unittest.TestCase):
    """OCR/page and video rates are valid cost measurements, not missing prices."""

    def test_price_sync_backfills_ocr_page_cost(self):
        from auto_router_pool import maintenance
        row = {
            "model_name": "mistral-ocr-2512",
            "litellm_params": {"model": "openai/mistral-ocr-2512"},
            "model_info": {"id": "ocr1", "mode": "ocr"},
        }
        prices = {
            "mistral/mistral-ocr-2512": {
                "litellm_provider": "mistral",
                "mode": "ocr",
                "ocr_cost_per_page": 0.002,
            }
        }
        changes = maintenance.price_sync_pass(object(), [row], prices, apply=False)
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0]["costs"], {"ocr_cost_per_page": 0.002})


class CaseNormalizeAndRouterMetadataTest(unittest.TestCase):
    def test_mixed_case_group_is_lowercased_and_collision_merges(self):
        rows = [
            row("DeepSeek-V4", "upper", model="openai/DeepSeek-V4"),
            row("deepseek-v4", "lower", model="openai/deepseek-v4"),
            row("auto", "router", model="auto_router/complexity_router",
                complexity_router_config={"tiers": {"T": ["deepseek-v4"]}}),
        ]
        client = FakeClient()
        changes = maintenance.case_normalize_pass(
            client, rows, apply=True, aliases=("alias-route",)
        )
        self.assertEqual(changes, [{
            "model": "DeepSeek-V4", "deployment": "upper",
            "action": "updated", "from": "DeepSeek-V4",
            "to": "deepseek-v4", "merged": True,
        }])
        self.assertEqual(client.calls, [
            ("PATCH", "/model/upper/update", {"model_name": "deepseek-v4"}),
        ])

    def test_context_and_price_sync_normalize_model_spelling_and_use_siblings(self):
        prices = {"gpt-6.2-astra": {
            "litellm_provider": "openai", "mode": "chat",
            "max_input_tokens": 400000,
            "input_cost_per_token": 8e-6, "output_cost_per_token": 32e-6,
        }}
        rows = [
            row("gpt-6-2-astra", "dash", model="openai/devin/gpt-6-2-astra"),
            row("gpt-6.3-astra", "sibling", model="openai/gpt-6.3-astra"),
            row("gpt-6-3-astra", "new", model="openai/devin/gpt-6-3-astra"),
        ]
        rows[1]["model_info"].update({
            "max_input_tokens": 922000,
            "input_cost_per_token": 8e-6,
            "output_cost_per_token": 32e-6,
        })
        context = maintenance.context_sync_pass(FakeClient(), rows, prices)
        by_id = {change["deployment"]: change for change in context}
        self.assertEqual(by_id["dash"]["max_input_tokens"], 400000)
        self.assertEqual(by_id["new"]["max_input_tokens"], 922000)
        priced = maintenance.price_sync_pass(FakeClient(), rows, prices)
        self.assertEqual({change["deployment"] for change in priced}, {"dash", "new"})

    def test_owned_numeric_suffix_group_is_moved_to_plain_group(self):
        rows = [
            row("gpt-6-astra", "base", model="openai/gpt-6-astra"),
            row("gpt-6-astra-2", "dup", model="openai/devin/gpt-6-astra"),
            row("grok-4", "older", model="openai/grok-4"),
            row("grok-4-6", "real", model="openai/devin/grok-4-6"),
        ]
        rows[1]["model_info"].update({
            "cliproxy_route_sync": "cliproxy-route-sync-v1",
            "cliproxy_upstream_model": "devin/gpt-6-astra",
            "mode": "chat",
        })
        rows[3]["model_info"].update({
            "cliproxy_route_sync": "cliproxy-route-sync-v1",
            "cliproxy_upstream_model": "devin/grok-4-6",
            "mode": "chat",
        })
        client = FakeClient()
        changes = maintenance.rename_numeric_suffix_groups(client, rows, apply=True)
        self.assertEqual(changes, [{
            "model": "gpt-6-astra-2", "deployment": "dup",
            "action": "updated", "from": "gpt-6-astra-2", "to": "gpt-6-astra",
        }])
        self.assertEqual(client.calls, [
            ("PATCH", "/model/dup/update", {"model_name": "gpt-6-astra"}),
        ])

    def test_router_metadata_neutralizes_claims_and_maximizes_limits(self):
        rows = [
            row("member", "m1", model="openai/member"),
            row("auto", "r1", model="auto_router/complexity_router",
                complexity_router_config={
                    "tiers": {"T": ["member", "missing"]},
                    "default_model": "member",
                }),
        ]
        rows[0]["model_info"].update({"rpm": 90, "tpm": 9000})
        rows[1]["model_info"].update({
            "rpm": 2, "tpm": 20, "max_output_tokens": 64000,
            "max_tokens": 128000, "supports_function_calling": True,
            "tool_calling_advertised": {"status": "supported"},
            "supports_function_calling_source": {"model": "other"},
        })

        class Client(FakeClient):
            def patch(self, path, body):
                self.calls.append(("PATCH", path, body))
                rows[1]["model_info"].update(body["model_info"])
                return {}

        client = Client()
        changes = maintenance.router_metadata_pass(client, rows, apply=True)
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0]["model"], "auto")
        self.assertEqual(
            set(changes[0]["fields"]),
            {"rpm", "tpm", "max_tokens", "supports_function_calling",
             "tool_calling_advertised", "supports_function_calling_source",
             "supported_endpoints"},
        )
        sent = client.calls[0][2]["model_info"]
        self.assertEqual(sent["rpm"], 90)
        self.assertEqual(sent["tpm"], 9000)
        self.assertEqual(sent["max_tokens"], 64000)
        self.assertFalse(sent["supports_function_calling"])
        self.assertEqual(
            sent["supported_endpoints"],
            ["/v1/chat/completions", "/v1/responses", "/v1/messages"],
        )
        self.assertEqual(sent["tool_calling_advertised"]["status"], "unknown")
        self.assertEqual(maintenance.router_metadata_pass(client, rows), [])

    def test_router_metadata_never_caps_uncapped_router_or_lowers_legacy_ceiling(self):
        uncapped_router = row(
            "auto", "r1", model="auto_router/complexity_router",
            complexity_router_config={"tiers": {"T": ["capped", "uncapped"]}, "default_model": "uncapped"},
        )
        capped_member = row("capped", "m1", model="openai/capped")
        capped_member["model_info"].update({"rpm": 90, "tpm": 9000})
        uncapped_member = row("uncapped", "m2", model="openai/uncapped")
        uncapped_router["model_info"]["supported_endpoints"] = list(
            maintenance.ROUTER_SUPPORTED_ENDPOINTS
        )

        client = FakeClient()
        self.assertEqual(
            maintenance.router_metadata_pass(client, [capped_member, uncapped_member, uncapped_router], apply=True),
            [],
        )
        self.assertEqual(client.calls, [])

        # A legacy-capped router is raised by measured throughput of uncapped members
        # and is never lowered when a member carries a smaller stated ceiling.
        legacy_router = row(
            "auto", "r2", model="auto_router/complexity_router",
            complexity_router_config={"tiers": {"T": ["capped", "uncapped"]}, "default_model": "uncapped"},
        )
        legacy_router["model_info"].update({
            "rpm": 200, "tpm": 20000,
            "supported_endpoints": list(maintenance.ROUTER_SUPPORTED_ENDPOINTS),
        })

        class PatchClient(FakeClient):
            def patch(self, path, body):
                self.calls.append(("PATCH", path, body))
                legacy_router["model_info"].update(body["model_info"])
                return {}

        pclient = PatchClient()
        # Member cap (90/9000) is lower than legacy router (200/20000): must not lower.
        self.assertEqual(
            maintenance.router_metadata_pass(pclient, [capped_member, uncapped_member, legacy_router], apply=True),
            [],
        )
        # A thin sample (turns < MIN_TURNS) must not raise the legacy router ceiling.
        self.assertEqual(
            maintenance.router_metadata_pass(
                pclient,
                [capped_member, uncapped_member, legacy_router],
                apply=True,
                limits={"uncapped": {"rpm": 500, "tpm": 80000, "turns": 3}},
            ),
            [],
        )
        # Observed throughput with >= MIN_TURNS on uncapped member (500/80000) raises legacy router monotonically.
        changes = maintenance.router_metadata_pass(
            pclient,
            [capped_member, uncapped_member, legacy_router],
            apply=True,
            limits={"uncapped": {"rpm": 500, "tpm": 80000, "turns": 100}},
        )
        self.assertEqual(len(changes), 1)
        self.assertEqual(legacy_router["model_info"]["rpm"], 500)
        self.assertEqual(legacy_router["model_info"]["tpm"], 80000)

    def test_router_metadata_publishes_full_router_endpoint_range(self):
        # Every published auto router answers chat, Responses and Messages,
        # so a chat-only (or missing, or foreign) supported_endpoints list
        # under-reports the router and clients filtering by endpoint hide
        # it from the other two surfaces. Members keep their own list.
        names = [
            "auto", "auto-classify", "auto-strix", "auto-advisor",
            "auto-strix-attack", "auto-strix-defense",
        ]
        rows = [row("member", "m1", model="openai/member")]
        rows[0]["model_info"]["supported_endpoints"] = ["/v1/chat/completions"]
        for index, name in enumerate(names):
            router = row(
                name, f"r{index}", model="auto_router/complexity_router",
                complexity_router_config={
                    "tiers": {"T": ["member"]}, "default_model": "member",
                },
            )
            if name == "auto-advisor":
                pass  # missing entirely: still published, not left unknown
            elif name == "auto-strix-defense":
                router["model_info"]["supported_endpoints"] = ["/v1/embeddings"]
            else:
                router["model_info"]["supported_endpoints"] = [
                    "/v1/chat/completions"
                ]
            rows.append(router)

        class Client(FakeClient):
            def patch(self, path, body):
                self.calls.append(("PATCH", path, body))
                identifier = path.split("/")[2]
                for item in rows:
                    if item["model_info"]["id"] == identifier:
                        item["model_info"].update(body["model_info"])
                return {}

        client = Client()
        changes = maintenance.router_metadata_pass(client, rows, apply=True)
        self.assertEqual([change["model"] for change in changes], names)
        for change in changes:
            self.assertEqual(change["fields"], ["supported_endpoints"])
        self.assertEqual(len(client.calls), len(names))
        for _, _, body in client.calls:
            self.assertEqual(
                body["model_info"]["supported_endpoints"],
                ["/v1/chat/completions", "/v1/responses", "/v1/messages"],
            )
        self.assertEqual(
            rows[0]["model_info"]["supported_endpoints"],
            ["/v1/chat/completions"],
        )
        # Idempotent: a router already publishing the full range is left
        # alone, so the tick does not patch it every run.
        self.assertEqual(maintenance.router_metadata_pass(client, rows), [])


if __name__ == "__main__":
    unittest.main()
