import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from auto_router_pool import catalog, client

GUEST = {"model": {"slug": "m", "status": "active", "output_modalities": ["text"],
                   "maker": "Google", "description": "chat model"},
         "providers": [{"provider": "gemini", "provider_model_id": "m", "routable": True}]}


def entry(slug, *, maker: str | None = "Google", description="Chat model", status="active",
          outputs=("text",), routes=(("gemini", True),), **model):
    return {
        "model": {
            "slug": slug, "status": status, "output_modalities": list(outputs),
            "description": description, "maker": maker, **model,
        },
        "providers": [
            {"provider": provider, "provider_model_id": slug, "routable": routable}
            for provider, routable in routes
        ],
    }


def by_name(planned, name):
    for action, body in planned:
        if body["model_name"] == name:
            return action, body
    raise AssertionError(f"{name} was not planned")


class FetchTest(unittest.TestCase):
    def test_pages_are_joined_and_authenticated_models_are_separate(self):
        pages = {
            0: {"models": [{"model": {"slug": "a"}}], "total": 2},
            1: {"models": [{"model": {"slug": "b"}}], "total": 2},
        }

        def fake(url, key=None, timeout=60):
            if url.endswith("/v1/models"):
                return {"data": [{"id": "a"}, {"id": "b"}]}
            offset = int(url.rsplit("offset=", 1)[1])
            return pages[offset]

        with mock.patch.object(catalog, "_get_json", side_effect=fake):
            ids, public = catalog.fetch()
        self.assertEqual(ids, {"a", "b"})
        self.assertEqual(sorted(public), ["a", "b"])


class FetchParallelTest(unittest.TestCase):
    def test_every_public_page_is_read_in_one_pass(self):
        pages = {
            0: {"models": [{"model": {"slug": "a"}}], "total": 3},
            1: {"models": [{"model": {"slug": "b"}}], "total": 3},
            2: {"models": [{"model": {"slug": "c"}}], "total": 3},
        }
        seen = []

        def fake(url, key=None, timeout=60):
            if url.endswith("/v1/models"):
                return {"data": [{"id": "a"}, {"id": "b"}, {"id": "c"}]}
            offset = int(url.rsplit("offset=", 1)[1])
            seen.append(offset)
            return pages[offset]

        with mock.patch.object(catalog, "_get_json", side_effect=fake):
            ids, public = catalog.fetch()
        self.assertEqual(ids, {"a", "b", "c"})
        self.assertEqual(sorted(public), ["a", "b", "c"])
        self.assertEqual(sorted(seen), [0, 1, 2])


class PlanTest(unittest.TestCase):
    def test_a_model_on_another_provider_is_still_registered(self):
        # gemini-4-neon is routed by gemini/vertex, not experiential_cloud; the
        # retired sync required that provider, so new models never appeared.
        planned = catalog.plan(
            {"gemini-4-neon"}, {"gemini-4-neon": entry("gemini-4-neon")}, []
        )
        action, body = by_name(planned, "gemini-4-neon")
        self.assertEqual(action, "create")
        self.assertEqual(body["litellm_params"]["model"], "openai/gemini-4-neon")
        self.assertEqual(body["litellm_params"]["litellm_credential_name"], catalog.CREDENTIAL)
        self.assertEqual(body["model_info"]["mode"], "chat")

    def test_provider_qualified_auth_id_uses_canonical_public_slug(self):
        # The endpoint may list ``openai/gpt-6-neon`` while the catalogue keys
        # the same model as ``gpt-6-neon``. The raw id matched nothing, so the
        # model was served but never registered.
        planned = catalog.plan(
            {"openai/gpt-6-neon"}, {"gpt-6-neon": entry("gpt-6-neon", maker="OpenAI")}, []
        )
        action, body = by_name(planned, "gpt-6-neon")
        self.assertEqual(action, "create")
        self.assertEqual(body["model_info"]["catalog_slug"], "gpt-6-neon")

    def test_provider_qualified_id_cannot_resurrect_a_retired_group(self):
        # The ledger stores group names, so the canonical name has to be the
        # thing checked; the raw id would pass and re-create the group.
        planned = catalog.plan(
            {"openai/gpt-6-neon"},
            {"gpt-6-neon": entry("gpt-6-neon", maker="OpenAI")},
            [],
            retired={"gpt-6-neon"},
        )
        self.assertEqual(planned, [])

    def test_an_anthropic_model_uses_the_anthropic_transport(self):
        planned = catalog.plan(
            {"claude-sonnet-5"}, {"claude-sonnet-5": entry("claude-sonnet-5", maker="Anthropic")}, []
        )
        _, body = by_name(planned, "claude-sonnet-5")
        self.assertEqual(body["litellm_params"]["model"], "anthropic/claude-sonnet-5")
        self.assertEqual(body["litellm_params"]["api_base"], catalog.API)

    def test_an_openai_decisions_model_keeps_the_openai_transport(self):
        luna = entry(
            "gpt-6-luna-decisions", maker="OpenAI",
            description=(
                "GPT-6 Luna on the OpenAI Decisions API; served through POST "
                "/v1/decisions in OpenAI's request shape; not a chat or streaming model."
            ),
        )
        _, body = by_name(catalog.plan({"gpt-6-luna-decisions"}, {"gpt-6-luna-decisions": luna}, []), "gpt-6-luna-decisions")
        self.assertEqual(body["litellm_params"]["model"], "openai/gpt-6-luna-decisions")
        self.assertEqual(body["litellm_params"]["custom_llm_provider"], "openai")
        self.assertEqual(body["model_info"]["mode"], "decisions")
        self.assertEqual(body["model_info"]["supported_endpoints"], ["/v1/decisions"])

    def test_a_chat_model_that_also_serves_decisions_stays_chat(self):
        luna = entry("gpt-6-luna", maker="OpenAI", description="general chat model",
                     supported_endpoints=["/v1/chat/completions", "/v1/decisions"])
        _, body = by_name(catalog.plan({"gpt-6-luna"}, {"gpt-6-luna": luna}, []), "gpt-6-luna")
        self.assertEqual(body["model_info"]["mode"], "chat")
        # The catalogue names both endpoints; only the routed chat one is kept,
        # which is still an answer and no longer an absent key.
        self.assertEqual(body["model_info"]["supported_endpoints"], ["/v1/chat/completions"])

    def test_a_media_model_with_a_route_price_is_priced(self):
        image = entry("gpt-image-1.5", maker="OpenAI", outputs=("image",),
                      routes=(("openai", True),))
        image["providers"][0].update({
            "input_nano_usd_per_million": 5_000_000_000,
            "output_nano_usd_per_million": 10_000_000_000,
        })
        _, body = by_name(catalog.plan({"gpt-image-1.5"}, {"gpt-image-1.5": image}, []),
                          "gpt-image-1.5")
        self.assertEqual(body["litellm_params"]["input_cost_per_token"], 5e-6)
        self.assertEqual(body["litellm_params"]["output_cost_per_token"], 1e-5)

    def test_a_described_decision_only_model_uses_the_openai_route(self):
        gemini = entry(
            "gemini-decision-1", maker="Google",
            description=(
                "A decision-only multimodal model; called on POST /v1/decisions; "
                "zero output tokens."
            ),
        )
        _, body = by_name(catalog.plan({"gemini-decision-1"}, {"gemini-decision-1": gemini}, []), "gemini-decision-1")
        self.assertEqual(body["litellm_params"]["model"], "openai/gemini-decision-1")
        self.assertEqual(body["model_info"]["mode"], "decisions")
        self.assertEqual(body["model_info"]["supported_endpoints"], ["/v1/decisions"])

    def test_publisher_comes_from_the_provider_model_prefix(self):
        sonar = entry("sonar-pro", maker=None, description="chat model")
        sonar["providers"][0].update(
            provider="openrouter", provider_model_id="perplexity/sonar-pro"
        )
        _, body = by_name(
            catalog.plan({"sonar-pro"}, {"sonar-pro": sonar}, []), "sonar-pro"
        )
        self.assertEqual(body["model_info"]["original_maker"], "Perplexity")
        self.assertIn("Publisher: Perplexity", body["model_info"]["description"])

    def test_publisher_falls_back_to_the_model_family(self):
        glm = entry("glm-5.3", maker=None, routes=(("azure_openai", True),))
        _, body = by_name(catalog.plan({"glm-5.3"}, {"glm-5.3": glm}, []), "glm-5.3")
        self.assertEqual(body["model_info"]["original_maker"], "Z.ai")

    def test_a_search_only_model_is_registered_as_search(self):
        search = entry("sonar-pro-search", maker=None, description="web search model")
        _, body = by_name(
            catalog.plan({"sonar-pro-search"}, {"sonar-pro-search": search}, []),
            "sonar-pro-search",
        )
        self.assertEqual(body["model_info"]["mode"], "search")
        self.assertEqual(body["model_info"]["supported_endpoints"], ["/v1/search"])

    def test_a_routing_suffix_is_not_part_of_the_public_name(self):
        routed = entry("gpt-4o-openrouter", maker="OpenAI")
        _, body = by_name(
            catalog.plan({"gpt-4o-openrouter"}, {"gpt-4o-openrouter": routed}, []),
            "gpt-4o",
        )
        self.assertEqual(body["model_name"], "gpt-4o")
        self.assertEqual(
            body["litellm_params"]["model"], "openai/gpt-4o-openrouter"
        )

    def test_a_decision_model_uses_the_native_systemone_transport(self):
        clef = entry(
            "clef", maker="Cloudflare", routes=(("experiential_cloud", True),),
            description="Cloudflare's 27B decision model; served through /v1/systemone",
        )
        planned = catalog.plan({"clef"}, {"clef": clef}, [])
        _, body = by_name(planned, "clef")
        self.assertEqual(body["litellm_params"]["model"], "hosted_vllm/clef")
        self.assertEqual(body["litellm_params"]["custom_llm_provider"], "hosted_vllm")
        self.assertEqual(body["model_info"]["mode"], "decisions")
        self.assertEqual(body["model_info"]["supported_endpoints"], ["/v1/systemone"])

    def test_unreachable_inactive_or_non_generation_models_are_not_registered(self):
        public = {
            "unreachable": entry("unreachable"),
            "inactive": entry("inactive", status="inactive"),
            "speech": entry("speech", outputs=("audio",)),
            "no-route": {"model": {"slug": "no-route", "status": "active",
                                   "output_modalities": ["text"]},
                         "providers": [{"provider": "x", "routable": False}]},
        }
        self.assertEqual(catalog.plan({"inactive", "speech", "no-route"}, public, []), [])

    def test_an_image_generator_is_registered_as_an_image_model(self):
        # Image models were filtered out as non-text, so a model the account
        # can call never reached the image tier that publishes them.
        image = entry("gpt-image-1.5", maker="OpenAI", outputs=("image",),
                      routes=(("openai", True),))
        _, body = by_name(catalog.plan({"gpt-image-1.5"}, {"gpt-image-1.5": image}, []),
                          "gpt-image-1.5")
        self.assertEqual(body["model_info"]["mode"], "image_generation")
        self.assertEqual(body["model_info"]["output_modalities"], ["image"])
        self.assertEqual(body["litellm_params"]["model"], "openai/gpt-image-1.5")

    def test_a_video_generator_is_registered_as_a_video_model(self):
        video = entry("veo-3.1-generate-preview", maker="Google", outputs=("video",))
        _, body = by_name(
            catalog.plan({"veo-3.1-generate-preview"},
                         {"veo-3.1-generate-preview": video}, []),
            "veo-3.1-generate-preview",
        )
        self.assertEqual(body["model_info"]["mode"], "video_generation")
        self.assertEqual(body["litellm_params"]["model"], "openai/veo-3.1-generate-preview")

    def test_an_image_model_that_also_returns_text_stays_a_generator(self):
        gemini = entry("gemini-3-pro-image", outputs=("text", "image"))
        _, body = by_name(
            catalog.plan({"gemini-3-pro-image"}, {"gemini-3-pro-image": gemini}, []),
            "gemini-3-pro-image",
        )
        self.assertEqual(body["model_info"]["mode"], "image_generation")
        self.assertEqual(body["model_info"]["output_modalities"], ["image", "text"])

    def test_an_existing_media_group_is_not_given_a_second_route(self):
        # Media deployments are outside the probe, so a duplicate route could
        # take traffic and never be caught as dead.
        rows = [{
            "model_name": "gpt-image-2",
            "litellm_params": {"model": "openai/gpt-image-2",
                               "custom_llm_provider": "openai",
                               "litellm_credential_name": "other-shared"},
            "model_info": {"id": "i2", "mode": "image_generation"},
        }]
        image = entry("gpt-image-2", maker="OpenAI", outputs=("image",),
                      routes=(("openai", True),))
        self.assertEqual(catalog.plan({"gpt-image-2"}, {"gpt-image-2": image}, rows), [])

    def test_a_media_row_this_stage_owns_is_still_corrected_in_place(self):
        rows = [{
            "model_name": "gpt-image-2",
            "litellm_params": {"model": "openai/gpt-image-2",
                               "custom_llm_provider": "openai",
                               "litellm_credential_name": catalog.CREDENTIAL, "order": 1},
            "model_info": {"id": "i9", "mode": "chat", catalog.OWNER: catalog.OWNER},
        }]
        image = entry("gpt-image-2", maker="OpenAI", outputs=("image",),
                      routes=(("openai", True),))
        action, body = by_name(
            catalog.plan({"gpt-image-2"}, {"gpt-image-2": image}, rows), "gpt-image-2"
        )
        self.assertEqual(action, "update")
        self.assertEqual(body["model_info"]["id"], "i9")
        self.assertEqual(body["model_info"]["mode"], "image_generation")

    def test_a_free_variant_is_registered_from_its_base_entry(self):
        luna = entry(
            "gpt-6-luna-decisions", maker="OpenAI",
            description="served through POST /v1/decisions; not a chat or streaming model",
        )
        luna["providers"][0].update({
            "input_nano_usd_per_million": 100_000_000,
            "output_nano_usd_per_million": 0,
        })
        planned = catalog.plan(
            {"gpt-6-luna-decisions:free"}, {"gpt-6-luna-decisions": luna}, []
        )
        action, body = by_name(planned, "gpt-6-luna-decisions:free")
        self.assertEqual(action, "create")
        self.assertEqual(body["litellm_params"]["model"], "openai/gpt-6-luna-decisions:free")
        self.assertEqual(body["model_info"]["mode"], "decisions")
        self.assertTrue(body["model_info"]["is_free"])
        self.assertEqual(body["litellm_params"]["input_cost_per_token"], 0.0)
        self.assertEqual(
            body["model_info"]["original_input_cost_per_token"], 1e-07
        )
        self.assertEqual(
            body["model_info"]["original_output_cost_per_token"], 0.0
        )

    def test_an_authenticated_model_without_public_metadata_is_still_skipped(self):
        self.assertEqual(catalog.plan({"ghost"}, {}, []), [])

    def test_a_retired_name_is_not_registered(self):
        self.assertEqual(
            catalog.plan({"m"}, {"m": entry("m")}, [], retired=["m"]), []
        )

    def test_an_adopted_legacy_deployment_keeps_its_id_and_order(self):
        rows = [{
            "model_name": "clef",
            "litellm_params": {"model": "openai/clef", "custom_llm_provider": "openai",
                               "api_base": catalog.API + "/v1",
                               "litellm_credential_name": catalog.CREDENTIAL, "order": 1},
            "model_info": {"id": "834d2f18", "blocked": False,
                           "experientiallabs_sync": catalog.LEGACY_OWNER, "mode": "chat"},
        }]
        clef = entry("clef", maker="Cloudflare", description="a decision model on /v1/systemone")
        action, body = by_name(catalog.plan({"clef"}, {"clef": clef}, rows), "clef")
        self.assertEqual(action, "update")
        self.assertEqual(body["model_info"]["id"], "834d2f18")
        self.assertEqual(body["litellm_params"]["model"], "hosted_vllm/clef")
        self.assertEqual(body["litellm_params"]["order"], 1)
        self.assertNotIn("blocked", body)

    def test_a_new_deployment_follows_its_siblings(self):
        rows = [{"model_name": "m", "litellm_params": {"order": 4}, "model_info": {}}]
        _, body = by_name(catalog.plan({"m"}, {"m": entry("m")}, rows), "m")
        self.assertEqual(body["litellm_params"]["order"], 5)

    def test_an_unchanged_deployment_is_not_rewritten(self):
        first = catalog.plan({"m"}, {"m": entry("m")}, [])
        _, body = by_name(first, "m")
        rows = [{
            "model_name": "m",
            "litellm_params": body["litellm_params"],
            "model_info": {**body["model_info"], "id": "d1"},
        }]
        action, _ = by_name(catalog.plan({"m"}, {"m": entry("m")}, rows), "m")
        self.assertEqual(action, "unchanged")

    def test_two_owned_routes_are_an_error(self):
        rows = [{"model_name": "m", "litellm_params": {},
                 "model_info": {catalog.OWNER: catalog.OWNER}}] * 2
        with self.assertRaises(ValueError):
            catalog.plan({"m"}, {"m": entry("m")}, rows)

    def test_non_strict_plan_skips_ambiguous_route_and_keeps_the_rest(self):
        rows = [{"model_name": "m", "litellm_params": {},
                 "model_info": {catalog.OWNER: catalog.OWNER}}] * 2
        ambiguous = []
        planned = catalog.plan(
            {"m", "other"}, {"m": entry("m"), "other": entry("other")}, rows,
            strict=False, ambiguous=ambiguous,
        )
        self.assertEqual([body["model_name"] for _, body in planned], ["other"])
        self.assertEqual(ambiguous, ["m"])

    def test_registry_ceiling_is_reported_separately_from_an_outage(self):
        planned = [
            ("create", {"model_name": "m", "litellm_params": {}, "model_info": {}}),
        ]
        with tempfile.TemporaryDirectory() as home, \
                mock.patch.object(catalog, "fetch", return_value=({"a"}, {"a": {}})), \
                mock.patch.object(catalog, "plan", return_value=planned), \
                mock.patch.object(catalog, "MAX_DEPLOYMENTS", 0):
            # Ceiling is checked in plan normally; sync must not hide a plan
            # failure as catalogue_unavailable.
            with mock.patch.object(catalog, "plan", side_effect=ValueError("registry ceiling would be exceeded")):
                result = catalog.sync(None, [], Path(home), key="k")
        self.assertEqual(result["error"], "registry_ceiling")


class BatchTest(unittest.TestCase):
    def test_a_batch_named_model_is_registered_as_batch(self):
        batch = entry(
            "gpt-5.4-batch", maker="OpenAI",
            routes=(("openai", True),),
        )
        batch["providers"][0]["provider_model_id"] = "gpt-5.4:batch"
        _, body = by_name(
            catalog.plan({"gpt-5.4-batch"}, {"gpt-5.4-batch": batch}, []),
            "gpt-5.4-batch",
        )
        self.assertEqual(body["litellm_params"]["model"], "openai/gpt-5.4")
        self.assertEqual(body["model_info"]["mode"], "batch")
        self.assertEqual(body["model_info"]["supported_endpoints"], ["/v1/batches"])

    def test_a_chat_model_with_a_batch_endpoint_stays_chat(self):
        chat = entry("m", supported_endpoints=["/v1/chat/completions", "/v1/batch"])
        _, body = by_name(catalog.plan({"m"}, {"m": chat}, []), "m")
        self.assertEqual(body["model_info"]["mode"], "chat")
        self.assertEqual(body["model_info"]["supported_endpoints"], ["/v1/chat/completions"])

    def test_a_provider_prefixed_batch_route_is_not_doubled(self):
        batch = entry("claude-opus-5-batch", maker="Anthropic",
                      routes=(("anthropic", None),))
        batch["providers"][0]["provider_model_id"] = "anthropic/claude-opus-5"
        _, body = by_name(
            catalog.plan({"claude-opus-5-batch"}, {"claude-opus-5-batch": batch}, []),
            "claude-opus-5-batch",
        )
        self.assertEqual(body["litellm_params"]["model"], "anthropic/claude-opus-5")

    def test_a_public_batch_model_is_registered_without_chat_authentication(self):
        batch = entry("gpt-5.4-batch", routes=(("openai", None),))
        planned = catalog.plan({"gpt-5.4-batch"}, {"gpt-5.4-batch": batch}, [])
        action, body = by_name(planned, "gpt-5.4-batch")
        self.assertEqual(action, "create")
        self.assertEqual(body["model_info"]["mode"], "batch")

    def test_a_stale_chat_batch_registration_is_corrected_in_place(self):
        batch = entry("gpt-5.4-batch", routes=(("openai", None),))
        rows = [{
            "model_name": "gpt-5.4-batch",
            "litellm_params": {"model": "openai/gpt-5.4-batch", "order": 1},
            "model_info": {"id": "old-id", "mode": "chat"},
        }]
        action, body = by_name(
            catalog.plan({"gpt-5.4-batch"}, {"gpt-5.4-batch": batch}, rows),
            "gpt-5.4-batch",
        )
        self.assertEqual(action, "update")
        self.assertEqual(body["model_info"]["id"], "old-id")
        self.assertEqual(body["model_info"]["mode"], "batch")

    def test_sync_batch_plans_public_entries_without_auth(self):
        batch = entry("gpt-5.4-batch", routes=(("openai", None),))
        with tempfile.TemporaryDirectory() as home, \
                mock.patch.object(catalog, "fetch", return_value=(set(), {"gpt-5.4-batch": batch})):
            result = catalog.sync_batch(None, [], Path(home), key="k")
        self.assertEqual(result["batch"], 1)
        self.assertEqual(result["create"], 1)
        self.assertEqual(result["actions"], [{"model": "gpt-5.4-batch", "action": "create"}])

    def test_batch_catalog_separates_authenticated_from_advertised(self):
        public = {
            "reachable-batch": entry("reachable-batch"),
            "advertised-batch": entry("advertised-batch"),
            "chat": entry("chat"),
        }
        summary = catalog.batch_catalog(
            {"reachable-batch"}, public,
            {"openrouter/x:batch": {"mode": "chat"}, "openrouter/x": {}},
        )
        self.assertEqual(summary["found"], 2)
        self.assertEqual(summary["authenticated"], 1)
        self.assertEqual(summary["registrable"], 2)
        self.assertEqual(summary["models"], ["reachable-batch"])
        self.assertEqual(summary["price_map"], 1)


class DropTest(unittest.TestCase):
    def test_gemini_gets_the_drop_param(self):
        params = catalog.prompt_cache_drop({"model": "openai/gemini-4-neon"})
        self.assertEqual(params["additional_drop_params"], [catalog.DROP_PARAM])

    def test_openai_is_untouched(self):
        params = {"model": "openai/gpt-6-luna"}
        self.assertIs(catalog.prompt_cache_drop(params), params)

    def test_an_existing_drop_is_not_duplicated(self):
        params = {"model": "anthropic/claude-sonnet-5",
                  "additional_drop_params": [catalog.DROP_PARAM]}
        self.assertIs(catalog.prompt_cache_drop(params), params)

    def test_anthropic_strips_reasoning_effort_from_allowed_openai_params(self):
        params = {
            "model": "anthropic/claude-sonnet-5-5",
            "custom_llm_provider": "anthropic",
            "allowed_openai_params": ["reasoning_effort", "stream"],
        }
        updated = catalog.reasoning_effort_allowed(
            params, {"supports_reasoning": True},
        )
        self.assertEqual(updated["allowed_openai_params"], ["stream"])
        clean = {
            "model": "anthropic/claude-sonnet-5-5",
            "custom_llm_provider": "anthropic",
        }
        self.assertIs(
            catalog.reasoning_effort_allowed(clean, {"supports_reasoning": True}),
            clean,
        )


class FakeClient:
    def __init__(self):
        self.calls = []

    def post(self, path, body, timeout=None) -> dict:
        self.calls.append(("POST", path, body))
        return {"model_id": "new-id"}

    def patch(self, path, body):
        self.calls.append(("PATCH", path, body))
        return {}

    def get(self, path, timeout=None):
        self.calls.append(("GET", path, None))
        # No rows means the created model is not readable yet, so the capability
        # probe has nothing to measure and writes nothing.
        return {"data": []}


class BlockedModelProbeTest(unittest.TestCase):
    def _probe(self, message):
        class C(FakeClient):
            def post(self, path, body=None, timeout=None):
                self.calls.append(("POST", path, body))
                if path == "/v1/chat/completions":
                    return {"error_status": 400, "error_body": {"error": {"message": message}}}
                return {"model_id": "new-id"}
        return C()

    def test_blocked_message_is_not_removed(self):
        from auto_router_pool import catalog
        client = self._probe("Model is blocked")
        result = catalog._measure_capabilities(client, "m", "id-m")
        self.assertFalse(result.get("remove"))
        self.assertEqual(result.get("reason"), "unavailable_400_blocked")

    def test_bad_requests_do_not_remove_a_deployment(self):
        for message in ("bad request", "Budget has been exceeded", "max_tokens must be positive"):
            with self.subTest(message=message):
                client = self._probe(message)
                result = catalog._measure_capabilities(client, "m", "id-m")
                self.assertEqual(result, {"remove": False, "reason": "unavailable_400"})
                self.assertEqual(len(client.calls), 1)


class ApplyTest(unittest.TestCase):
    def test_create_and_update_hit_the_right_routes(self):
        client = FakeClient()
        planned = [
            ("create", {"model_name": "a", "litellm_params": {}, "model_info": {}}),
            ("update", {"model_name": "b", "litellm_params": {},
                        "model_info": {"id": "id-b"}}),
            ("unchanged", {"model_name": "c", "litellm_params": {}, "model_info": {}}),
        ]
        self.assertEqual(
            catalog.apply_plan(client, planned),
            [{"model": "a", "action": "created"}, {"model": "b", "action": "updated"}],
        )
        self.assertEqual([call[1] for call in client.calls],
                         ["/model/new", "/model/id-b/update", "/model/info"])

    def test_a_new_deployment_is_asked_what_it_supports(self):
        class Caps(FakeClient):
            def get(self, path, timeout=None):
                if path != "/model/info":
                    return {"data": []}
                return {"data": [{
                    "model_name": "new",
                    "model_info": {"id": "id-new", "mode": "chat"},
                }]}

            def post(self, path, body, timeout=None):
                self.calls.append(("POST", path, body))
                if path == "/v1/embeddings":
                    return {"error_status": 400}
                if body.get("reasoning_effort") == "xhigh":
                    return {"error_status": 400}
                return {"model": "new"}

        client = Caps()
        records = catalog.probe_new_deployments(client, ["new"])
        self.assertEqual(records, [{
            "model": "new", "action": "capabilities",
            "effort_levels": ["minimal", "low", "medium", "high", "max"],
            "endpoints": ["/v1/chat/completions"],
        }])
        patches = [call for call in client.calls if call[0] == "PATCH"]
        self.assertEqual(
            patches[0][2]["model_info"]["reasoning_effort_levels"],
            ["minimal", "low", "medium", "high", "max"],
        )

    def test_an_existing_deployment_is_not_probed_again(self):
        class Caps(FakeClient):
            def get(self, path, timeout=None):
                return {"data": [{
                    "model_name": "old",
                    "model_info": {"id": "id-old", "mode": "chat"},
                }]}

        client = Caps()
        self.assertEqual(catalog.probe_new_deployments(client, []), [])
        self.assertEqual([call for call in client.calls if call[0] == "POST"], [])

    def test_a_failed_write_is_reported_not_raised(self):
        class Failing(FakeClient):
            def post(self, path, body, timeout=None):
                return {"error_status": 400}

        self.assertEqual(
            catalog.apply_plan(Failing(), [("create", {"model_name": "a",
                                                       "litellm_params": {}, "model_info": {}})]),
            [{"model": "a", "action": "failed", "detail": "error_400"}],
        )


class RemovalTest(unittest.TestCase):
    def test_a_failed_sibling_delete_keeps_the_name_out_of_the_ledger(self):
        actions = [
            {"model": "twin", "action": "removed", "reason": "discovery_404"},
            {"model": "twin", "action": "remove_failed", "reason": "discovery_404",
             "detail": "error_500"},
            {"model": "gone", "action": "removed", "reason": "discovery_404"},
        ]
        self.assertEqual(catalog.ledger_removals(actions), {"gone": "discovery_404"})

    def test_an_update_404_is_recorded_in_the_ledger(self):
        class Missing(FakeClient):
            def patch(self, path, body, timeout=None):
                return {"error_status": 404}

        body = {"model_name": "stale", "litellm_params": {},
                "model_info": {"id": "id-stale"}}
        actions = catalog.apply_plan(Missing(), [("update", body)])
        self.assertEqual(actions[0]["action"], "failed")
        self.assertEqual(catalog.ledger_removals(actions), {"stale": "update_404"})

    def test_an_update_400_is_not_a_removal(self):
        class Rejected(FakeClient):
            def patch(self, path, body, timeout=None):
                return {"error_status": 400}

        body = {"model_name": "kept", "litellm_params": {},
                "model_info": {"id": "id-kept"}}
        actions = catalog.apply_plan(Rejected(), [("update", body)])
        self.assertEqual(catalog.ledger_removals(actions), {})

    def test_a_404_from_the_deployment_deletes_it(self):
        class Gone(FakeClient):
            def get(self, path, timeout=None):
                return {"data": [{
                    "model_name": "gone",
                    "model_info": {"id": "id-gone", "mode": "chat"},
                }]}

            def post(self, path, body, timeout=None):
                self.calls.append(("POST", path, body))
                if path == "/v1/chat/completions":
                    return {"error_status": 404}
                return {}

        client = Gone()
        self.assertEqual(
            catalog.probe_new_deployments(client, ["gone"]),
            [{"model": "gone", "action": "removed", "reason": "discovery_404"}],
        )
        probes = [body["model"] for _, path, body in client.calls
                  if path == "/v1/chat/completions"]
        self.assertEqual(probes, ["gone", "id-gone", "id-gone"])
        self.assertEqual(client.calls[-1], ("POST", "/model/delete", {"id": "id-gone"}))

    def test_a_group_404_does_not_delete_a_deployment_that_can_answer(self):
        class Recovered(FakeClient):
            def get(self, path, timeout=None):
                return {"data": [
                    {"model_name": "m", "model_info": {"id": "id-m", "mode": "chat"}},
                ]}

            def post(self, path, body, timeout=None):
                self.calls.append(("POST", path, body))
                if path == "/v1/chat/completions":
                    if len(self.calls) < 3:
                        return {"error_status": 404}
                    return {"model": "id-m"}
                return {}

        client = Recovered()
        result = catalog.probe_new_deployments(client, ["m"])
        self.assertEqual(result, [
            {"model": "m", "action": "capabilities", "detail": "deferred_unconfirmed_404"},
        ])
        self.assertEqual([body["model"] for _, _, body in client.calls], ["m", "id-m", "id-m"])

    def test_a_group_named_like_its_deployment_id_is_never_deleted_on_group_404s(self):
        class Ambiguous(FakeClient):
            def get(self, path, timeout=None):
                return {"data": [
                    {"model_name": "same", "model_info": {"id": "same", "mode": "chat"}},
                    {"model_name": "same", "model_info": {"id": "sibling", "mode": "chat"}},
                ]}

            def post(self, path, body, timeout=None):
                self.calls.append(("POST", path, body))
                if path == "/v1/chat/completions":
                    return {"error_status": 404}
                return {}

        client = Ambiguous()
        records = catalog.probe_new_deployments(client, ["same"])
        self.assertFalse(any(call[1] == "/model/delete" for call in client.calls))
        self.assertEqual(records[0]["action"], "capabilities")
        self.assertEqual(records[0]["detail"], "deferred_unconfirmed_404")
        self.assertEqual(
            [body["model"] for _, path, body in client.calls if path == "/v1/chat/completions"],
            ["same"],
        )

    def test_another_group_cannot_shadow_a_deployment_id_during_confirmation(self):
        class Shadowed(FakeClient):
            def get(self, path, timeout=None):
                return {"data": [
                    {"model_name": "group", "model_info": {"id": "id-new", "mode": "chat"}},
                    {"model_name": "id-new", "model_info": {"id": "other", "mode": "chat"}},
                ]}

            def post(self, path, body, timeout=None):
                self.calls.append(("POST", path, body))
                return {"error_status": 404} if path == "/v1/chat/completions" else {}

        gateway = Shadowed()
        records = catalog.probe_new_deployments(gateway, ["group"])
        self.assertEqual(records, [{
            "model": "group", "action": "capabilities", "detail": "deferred_unconfirmed_404",
        }])
        self.assertFalse(any(path == "/model/delete" for _, path, _ in gateway.calls))
        self.assertEqual(
            [body["model"] for _, path, body in gateway.calls if path == "/v1/chat/completions"],
            ["group"],
        )

    def test_invalid_registry_identifiers_never_become_probe_targets(self):
        for identifier in (None, "", 0, False, ["id"]):
            with self.subTest(identifier=identifier):
                row = {"model_info": {"id": identifier, "mode": "chat"}}
                self.assertIsNone(catalog._chat_identifier(row))
        self.assertEqual(catalog._chat_identifier({
            "model_info": {"id": "id-new", "mode": "chat"},
        }), "id-new")

    def test_a_distinct_deployment_id_still_confirms_and_deletes_only_the_pinned_row(self):
        class Pinned(FakeClient):
            def get(self, path, timeout=None):
                return {"data": [
                    {"model_name": "group", "model_info": {"id": "retired", "mode": "chat"}},
                    {"model_name": "group", "model_info": {"id": "healthy", "mode": "chat"}},
                ]}

            def post(self, path, body, timeout=None):
                self.calls.append(("POST", path, body))
                return {"error_status": 404} if path == "/v1/chat/completions" else {}

        client = Pinned()
        records = catalog.probe_new_deployments(client, ["group"])
        self.assertEqual(records, [{
            "model": "group", "action": "removed", "reason": "discovery_404",
        }])
        self.assertEqual(
            [body["model"] for _, path, body in client.calls if path == "/v1/chat/completions"],
            ["group", "retired", "retired"],
        )
        self.assertEqual(client.calls[-1], ("POST", "/model/delete", {"id": "retired"}))

    def test_a_rate_limit_defers_the_probe_instead_of_removing(self):
        class Busy(FakeClient):
            def get(self, path, timeout=None):
                return {"data": [{
                    "model_name": "busy",
                    "model_info": {"id": "id-busy", "mode": "chat"},
                }]}

            def post(self, path, body, timeout=None):
                self.calls.append(("POST", path, body))
                return {"error_status": 429}

        client = Busy()
        records = catalog.probe_new_deployments(client, ["busy"])
        self.assertEqual(records[0]["detail"], "deferred_unavailable_429")
        self.assertEqual([call for call in client.calls if call[1] == "/model/delete"], [])

    def test_an_update_that_404s_is_flagged_for_the_ledger(self):
        class Gone(FakeClient):
            def patch(self, path, body):
                return {"error_status": 404}

        records = catalog.apply_plan(Gone(), [
            ("update", {"model_name": "a", "litellm_params": {},
                        "model_info": {"id": "id-a"}}),
        ])
        self.assertEqual(records[0]["removed"], "a")

    def test_the_ledger_keeps_a_model_out_of_discovery_and_expires(self):
        import tempfile
        from datetime import datetime, timedelta, timezone
        from pathlib import Path

        with tempfile.TemporaryDirectory() as home:
            catalog.record_removed(Path(home), ["gone"], "discovery_404")
            ledger = catalog.load_removed(Path(home))
            self.assertIn("gone", ledger)
            self.assertEqual(
                catalog.active_removed(ledger, datetime.now(timezone.utc)), {"gone"}
            )
            later = datetime.now(timezone.utc) + timedelta(
                hours=catalog.REMOVED_TTL_HOURS + 1
            )
            self.assertEqual(catalog.active_removed(ledger, later), set())

    def test_a_removed_model_is_not_planned_again(self):
        luna = entry("gpt-6-luna", maker="OpenAI")
        planned = catalog.plan(
            {"gpt-6-luna"}, {"gpt-6-luna": luna}, [], removed={"gpt-6-luna"}
        )
        self.assertEqual(planned, [])


class SyncTest(unittest.TestCase):
    def test_a_missing_stored_credential_is_reported(self):
        with tempfile.TemporaryDirectory() as home:
            self.assertEqual(catalog.sync(None, [], Path(home)),
                             {"source": "experientiallabs", "skipped": "no_credential"})

    def test_sync_uses_the_named_stored_credential_for_auth_ids(self):
        class Credentials:
            def get(self, path, timeout=None):
                self.path = path
                return {"credentials": [{"credential_name": catalog.CREDENTIAL}]}

        entry_data = entry("gpt-6.2-sol")
        with tempfile.TemporaryDirectory() as home, \
                mock.patch.object(catalog.stored_credentials, "discover_model_ids",
                                  return_value=["gpt-6.2-sol"]) as discover, \
                mock.patch.object(catalog, "fetch_public",
                                  return_value={"gpt-6.2-sol": entry_data}):
            result = catalog.sync(Credentials(), [], Path(home))
        self.assertEqual(result["models"], 1)
        discover.assert_called_once_with(catalog.CREDENTIAL, catalog.API)

    def test_ambiguous_stored_credentials_fail_closed(self):
        class Credentials:
            def get(self, path, timeout=None):
                return {"credentials": [
                    {"credential_name": catalog.CREDENTIAL},
                    {"credential_name": catalog.CREDENTIAL},
                ]}

        with tempfile.TemporaryDirectory() as home, \
                mock.patch.object(catalog, "fetch_public") as fetch_public:
            result = catalog.sync(Credentials(), [], Path(home))
        self.assertEqual(result, {"source": "experientiallabs", "skipped": "no_credential"})
        fetch_public.assert_not_called()

    def test_host_credential_is_rejected_when_a_gateway_client_exists(self):
        class Client:
            def get(self, path, timeout=None):
                return {"credentials": [{"credential_name": catalog.CREDENTIAL}]}

        with tempfile.TemporaryDirectory() as home, \
                mock.patch.object(catalog, "fetch") as fetch:
            result = catalog.sync(Client(), [], Path(home), key="host-secret")
        self.assertEqual(result, {"source": "experientiallabs", "skipped": "host_credential_rejected"})
        fetch.assert_not_called()

    def test_preview_plans_without_writing(self):
        planned = [("create", {"model_name": "a", "litellm_params": {}, "model_info": {}})]
        with tempfile.TemporaryDirectory() as home, \
                mock.patch.object(catalog, "fetch", return_value=({"a"}, {"a": {}})), \
                mock.patch.object(catalog, "plan", return_value=planned):
            result = catalog.sync(None, [], Path(home), key="k")
        self.assertEqual(result["create"], 1)
        self.assertEqual(result["actions"], [{"model": "a", "action": "create"}])
        self.assertNotIn("error", result)


class ToolAttributionTest(unittest.TestCase):
    """A group name is a routing alias, so a probe must name its server."""

    def test_evidence_from_another_deployment_is_not_attributed(self):
        self.assertFalse(catalog._attributed(
            {"served": "other-id", "fallbacks": "0"}, "new-id"
        ))
        self.assertFalse(catalog._attributed(
            {"served": "new-id", "fallbacks": "1"}, "new-id"
        ))
        self.assertFalse(catalog._attributed(
            {"served": "new-id", "final_served": "other-id"}, "new-id"
        ))

    def test_an_unattributable_answer_is_not_evidence(self):
        # No served header means the client cannot prove who answered.
        self.assertFalse(catalog._attributed({}, "new-id"))

    def test_both_requests_served_by_the_target_are_attributed(self):
        self.assertTrue(catalog._attributed(
            {"served": "new-id", "final_served": "new-id", "fallbacks": "0"},
            "new-id",
        ))

    def test_a_failed_follow_up_keeps_the_first_turn_attributed(self):
        self.assertTrue(catalog._attributed(
            {"served": "new-id", "fallbacks": "0", "roundtrip": False, "final_served": None},
            "new-id",
        ))

    def test_a_completed_round_trip_must_name_the_target(self):
        self.assertFalse(catalog._attributed(
            {"served": "new-id", "fallbacks": "0", "roundtrip": True, "final_served": None},
            "new-id",
        ))

    def test_a_failed_follow_up_answered_elsewhere_is_not_attributed(self):
        self.assertFalse(catalog._attributed(
            {"served": "new-id", "fallbacks": "0", "roundtrip": False, "final_served": "other-id"},
            "new-id",
        ))

    def test_an_empty_follow_up_header_is_absent_not_a_different_deployment(self):
        record = {"served": "new-id", "roundtrip": False, "final_served": ""}
        self.assertTrue(catalog._attributed(record, "new-id"))
        record["roundtrip"] = True
        self.assertFalse(catalog._attributed(record, "new-id"))
        for malformed in (0, False):
            with self.subTest(final_served=malformed):
                self.assertFalse(catalog._attributed(
                    {"served": "new-id", "roundtrip": False, "final_served": malformed},
                    "new-id",
                ))

    def test_a_fallback_answer_is_not_stored_as_tool_evidence(self):
        class Fallback:
            def get(self, path, timeout=None):
                if path != "/model/info":
                    return {"data": []}
                return {"data": [{
                    "model_name": "new",
                    "model_info": {"id": "id-new", "mode": "chat"},
                }]}

            def post(self, path, body, timeout=None):
                return {"model": "new"}

            def post_with_headers(self, path, body, timeout=None):
                answer = {"choices": [{"message": {
                    "tool_calls": [{
                        "id": "call-1",
                        "function": {
                            "name": client.TOOL_PROBE_NAME,
                            "arguments": json.dumps(
                                {"nonce": client.TOOL_PROBE_NONCE}
                            ),
                        },
                    }],
                }}]}
                # A sibling deployment answered the group name.
                return answer, {"x-litellm-model-id": "id-other"}

            def patch(self, path, body):
                self.patched = body
                return {}

        gateway = Fallback()
        catalog.probe_new_deployments(gateway, ["new"])
        self.assertNotIn("tool_calling", getattr(gateway, "patched", {}).get("model_info", {}))

    def test_an_empty_failed_follow_up_header_preserves_first_turn_tool_proof(self):
        class EmptyHeader(FakeClient):
            def get(self, path, timeout=None):
                return {"data": [{
                    "model_name": "new",
                    "model_info": {"id": "id-new", "mode": "chat"},
                }]}

            def post(self, path, body, timeout=None):
                return {"model": "new"}

            def post_with_headers(self, path, body, timeout=None):
                self.calls.append(("PROBE", path, body))
                if sum(call[0] == "PROBE" for call in self.calls) == 1:
                    return {"choices": [{"message": {"tool_calls": [{
                        "id": "call-1", "function": {
                            "name": client.TOOL_PROBE_NAME,
                            "arguments": json.dumps({"nonce": client.TOOL_PROBE_NONCE}),
                        },
                    }]}}]}, {"x-litellm-model-id": "id-new"}
                return {"error_status": 429}, {"x-litellm-model-id": ""}

        gateway = EmptyHeader()
        catalog.probe_new_deployments(gateway, ["new"])
        patch = next(body for verb, _, body in gateway.calls if verb == "PATCH")
        self.assertEqual(patch["model_info"]["tool_calling"]["status"], "supported")
        self.assertFalse(patch["model_info"]["tool_calling"]["roundtrip"])

    def optional_probe_patch(self, final, *, first_id="id-new", final_id="id-new"):
        """Measure through the real probe sequence: strict refusal, then optional call."""
        target = {"x-litellm-model-id": "id-new"}
        first = {"choices": [{"message": {"role": "assistant", "tool_calls": [{
            "id": "call-1",
            "function": {
                "name": client.TOOL_PROBE_NAME,
                "arguments": json.dumps({"nonce": client.TOOL_PROBE_NONCE}),
            },
        }]}}]}
        refusals = [({"error_status": 400}, target)] * len(client.TOOL_PROBE_METHODS)
        tool_responses = refusals + [
            (first, {"x-litellm-model-id": first_id} if first_id else {}),
            (final, {"x-litellm-model-id": final_id} if final_id else {}),
        ]
        gateway = mock.Mock()
        gateway.get.return_value = {"data": [{
            "model_name": "new",
            "model_info": {"id": "id-new", "mode": "chat"},
        }]}
        gateway.post.return_value = {"model": "new"}
        gateway.post_with_headers.side_effect = tool_responses
        catalog.probe_new_deployments(gateway, ["new"])
        self.assertEqual(gateway.post_with_headers.call_count, len(tool_responses))
        path, body = gateway.patch.call_args.args
        self.assertEqual(path, "/model/id-new/update")
        return body["model_info"]

    def test_valid_optional_call_survives_a_failed_followup(self):
        for final, final_id, reason in (
            ({"error_status": 429}, None, "http_429"),
            ({"choices": [{"message": {"content": " "}}]}, "id-new", "empty_final_answer"),
        ):
            with self.subTest(reason=reason):
                info = self.optional_probe_patch(final, final_id=final_id)
                self.assertEqual(info["tool_calling"], {
                    "status": "supported", "verified": True, "method": "tool_optional",
                    "reason": "ok", "roundtrip": False, "followup": reason,
                })

    def test_two_matching_responses_verify_a_healthy_optional_round_trip(self):
        info = self.optional_probe_patch({"choices": [{"message": {"content": "done"}}]})
        self.assertEqual(info["tool_calling"], {
            "status": "supported", "verified": True, "method": "tool_optional",
            "reason": "ok", "roundtrip": True,
        })

    def test_unattributed_optional_round_trip_leaves_tool_support_unknown(self):
        final = {"choices": [{"message": {"content": "done"}}]}
        for first_id, final_id in (
            ("id-new", None), ("id-new", "id-other"), (None, "id-new"), ("id-other", "id-new"),
        ):
            with self.subTest(first_id=first_id, final_id=final_id):
                info = self.optional_probe_patch(final, first_id=first_id, final_id=final_id)
                self.assertNotIn("tool_calling", info)

    def test_a_failed_follow_up_answered_elsewhere_is_not_stored(self):
        info = self.optional_probe_patch(
            {"error_status": 429}, first_id="id-new", final_id="id-other",
        )
        self.assertNotIn("tool_calling", info)


class ProbeWindowTest(unittest.TestCase):
    def rows(self, count):
        return [
            {"model_name": "m%02d" % index,
             "model_info": {"mode": "chat", "id": "id%02d" % index}}
            for index in range(count)
        ]

    def asked(self, limit=None):
        seen = []
        original = catalog.probe_new_deployments
        catalog.probe_new_deployments = (
            lambda client, names, limit=None, **_: seen.extend(
                names if limit is None else names[:limit]
            ) or []
        )
        try:
            catalog.probe_missing_capabilities(None, self.rows(25), limit=limit)
        finally:
            catalog.probe_new_deployments = original
        return seen

    def test_every_pending_model_is_probed_by_default(self):
        seen = self.asked()
        self.assertEqual(
            seen, ["m%02d" % index for index in range(25)]
        )

    def test_an_explicit_limit_still_caps_the_pass(self):
        seen = self.asked(limit=10)
        self.assertEqual(seen, ["m%02d" % index for index in range(10)])


class VirtualClock:
    """Time that moves only when a fake request takes some."""

    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        """The current virtual time, in place of ``time.monotonic``."""
        return self.now


def chat_row(name):
    return {"model_name": name, "model_info": {"id": "id-" + name, "mode": "chat"}}


class TimedRegistry:
    """A gateway whose requests take virtual time, so a pass's budget is observable.

    Every request takes one second. An effort probe on a ``hanging`` model takes
    longer than the probe's own timeout, so it answers unreachable at that
    timeout, as a stalled deployment does. Writes are recorded by model name.
    """

    def __init__(self, clock, names, hanging=()):
        self.clock = clock
        self.rows = [chat_row(name) for name in names]
        self.hanging = set(hanging)
        self.patched = []

    def get(self, path, timeout=None):
        """The registry listing."""
        return {"data": list(self.rows)}

    def post(self, path, body, timeout=None):
        """A chat, embedding or registration request, timed on the virtual clock."""
        if path == "/model/new":
            self.rows.append(chat_row(body["model_name"]))
            return {}
        hangs = "reasoning_effort" in body and body.get("model") in self.hanging
        cost = 45 if hangs else 1
        limit = 120 if timeout is None else timeout
        if cost > limit:
            self.clock.now += limit
            return {"error_status": "unreachable"}
        self.clock.now += cost
        if path == "/v1/embeddings":
            return {"data": [{"embedding": [0.0]}]}
        if "tools" in body:
            return {"model": body["model"],
                    "choices": [{"message": {"content": "no call"}}]}
        return {"model": body["model"], "choices": [{"message": {"content": "ok"}}]}

    def patch(self, path, body):
        """Record the model whose capabilities were written."""
        self.patched.append(path.split("/")[2][len("id-"):])
        return {}


class RefreshBudgetTest(unittest.TestCase):
    """One refresh's capability work fits one budget and resumes where the last stopped."""

    def refresh(self, registry, home, plan=()):
        # A live client reads the catalogue through the stored credential
        # boundary, so the snapshot is the seam, not a host key.
        with mock.patch.object(catalog, "_catalog_snapshot", return_value=(set(), {})), \
                mock.patch.object(catalog, "plan", return_value=list(plan)), \
                mock.patch.object(catalog.time, "monotonic", side_effect=registry.clock.monotonic):
            return catalog.sync(
                registry, list(registry.rows), Path(home), apply=True,
            )

    def test_a_refresh_spends_no_more_than_its_budget(self):
        clock = VirtualClock()
        names = ["m%02d" % index for index in range(25)]
        registry = TimedRegistry(clock, names, hanging=names)
        started = clock.now
        with tempfile.TemporaryDirectory() as home:
            self.refresh(registry, home)
        self.assertLessEqual(clock.now - started, catalog.PROBE_BUDGET_SECONDS)

    def test_refreshes_reach_every_model_by_resuming_where_the_last_stopped(self):
        clock = VirtualClock()
        names = ["m%02d" % index for index in range(24)]
        healthy = names[4:]
        registry = TimedRegistry(clock, names, hanging=names[:4])
        with tempfile.TemporaryDirectory() as home:
            for _ in range(12):
                started = clock.now
                self.refresh(registry, home)
                self.assertLessEqual(clock.now - started, catalog.PROBE_BUDGET_SECONDS)
                if set(healthy) <= set(registry.patched):
                    break
        self.assertEqual(sorted(set(healthy) - set(registry.patched)), [])

    def test_a_measurement_cut_by_the_budget_is_not_written(self):
        clock = VirtualClock()
        registry = TimedRegistry(clock, ["m00"])
        with mock.patch.object(catalog.time, "monotonic", side_effect=clock.monotonic):
            results = catalog.probe_new_deployments(
                registry, ["m00"], deadline=clock.now + 2,
            )
        self.assertEqual(results, [
            {"model": "m00", "action": "capabilities", "detail": "deferred_budget"},
        ])
        self.assertEqual(registry.patched, [])

    def test_new_models_and_the_pending_pass_share_one_budget(self):
        clock = VirtualClock()
        registry = TimedRegistry(clock, ["m00", "m01"], hanging=["a-new", "m00"])
        created = [("create", {
            "model_name": "a-new", "litellm_params": {}, "model_info": {"mode": "chat"},
        })]
        started = clock.now
        with tempfile.TemporaryDirectory() as home:
            self.refresh(registry, home, plan=created)
        self.assertLessEqual(clock.now - started, catalog.PROBE_BUDGET_SECONDS)


class StripSuffixPropertyTest(unittest.TestCase):
    def test_strip_is_idempotent(self):
        from auto_router_pool import catalog
        for name in ("gpt-4o-openrouter", "llama-nim", "gpt-4o", "foo-openrouter-nim", ""):
            once = catalog.strip_routing_suffix(name)
            twice = catalog.strip_routing_suffix(once)
            self.assertEqual(once, twice)

    def test_strip_never_grows(self):
        from auto_router_pool import catalog
        for name in ("gpt-4o-openrouter", "llama-nim", "gpt-4o"):
            self.assertLessEqual(len(catalog.strip_routing_suffix(name)), len(name))





class Probe400BlockAndCursorSafeguardsTest(unittest.TestCase):
    def test_unrelated_400_with_word_block_is_not_classified_as_blocked(self):
        from auto_router_pool import client as client_mod

        class Fake:
            def post(self, _path, _body, timeout=None):
                return {"error_status": 400, "error_body": {"error": {"message": "invalid block size parameter"}}}
        ok, reason, _ = client_mod.probe_with_usage(Fake(), "m")
        self.assertFalse(ok)
        self.assertEqual(reason, "unavailable_400")

    def test_optional_probe_400_stays_unknown_not_verified_unsupported(self):
        from auto_router_pool import client as client_mod

        class Fake:
            def post_with_headers(self, _path, _body, timeout=None):
                return {"error_status": 400, "error_body": "bad shape"}, {}
        res = client_mod.probe_tool_optional(Fake(), "m")
        self.assertEqual(res["status"], "unknown")
        self.assertFalse(res["verified"])


if __name__ == "__main__":
    unittest.main()
