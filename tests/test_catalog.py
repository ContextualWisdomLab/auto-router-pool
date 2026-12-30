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
                # ``none`` is probed too and, like a sonnet deployment,
                # this one rejects it while accepting ``minimal``.
                if body.get("reasoning_effort") in ("none", "xhigh"):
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
    def test_group_404_is_confirmed_against_the_deployment_id(self):
        class Gone(FakeClient):
            def __init__(self):
                super().__init__()
                self.statuses = [404, 200]

            def get(self, path, timeout=None):
                return {"data": [{
                    "model_name": "gone-group",
                    "model_info": {"id": "id-gone", "mode": "chat"},
                }]}

            def post(self, path, body, timeout=None):
                self.calls.append(("POST", path, body))
                if path == "/v1/chat/completions":
                    status = self.statuses.pop(0)
                    return {"error_status": status} if status == 404 else {"choices": [{"message": {"content": "ok"}}]}
                return {}

        client = Gone()
        with tempfile.TemporaryDirectory() as home:
            results = catalog.probe_new_deployments(client, ["gone-group"], home=Path(home))
        self.assertEqual(results[0]["action"], "capabilities")
        self.assertEqual(results[0]["detail"], "deferred_unconfirmed_404")
        chat_calls = [call for call in client.calls if call[1] == "/v1/chat/completions"]
        self.assertEqual(len(chat_calls), 2)
        self.assertEqual([call[2]["model"] for call in chat_calls], ["gone-group", "id-gone"])
        self.assertNotIn(("POST", "/model/delete", {"id": "id-gone"}), client.calls)

    def test_a_404_from_the_deployment_deletes_it(self):
        class Gone(FakeClient):
            def __init__(self):
                super().__init__()
                self.live = True

            def get(self, path, timeout=None):
                rows = [{"model_name": "anchor", "model_info": {"id": "id-anchor"}}]
                if self.live:
                    rows.append({"model_name": "gone",
                                 "model_info": {"id": "id-gone", "mode": "chat"}})
                return {"data": rows}

            def post(self, path, body, timeout=None):
                self.calls.append(("POST", path, body))
                if path == "/v1/chat/completions":
                    return {"error_status": 404}
                if path == "/model/delete":
                    self.live = False
                return {}

        client = Gone()
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            result = catalog.probe_new_deployments(client, ["gone"], home=home)
            self.assertEqual(result[0]["action"], "removed")
            self.assertIn("gone", catalog.load_removed(home))
        self.assertIn(("POST", "/model/delete", {"id": "id-gone"}), client.calls)

    def test_a_non_string_deployment_id_does_not_abort_the_probe(self):
        # A truthy list/dict id is a malformed registry row, not a
        # deployment: it is skipped, and the next row is still probed
        # (and, answering 404, removed) instead of the whole probe
        # dying on an unhashable id.
        class Gone(FakeClient):
            def __init__(self):
                super().__init__()
                self.live = True

            def get(self, path, timeout=None):
                rows = [
                    {"model_name": "anchor",
                     "model_info": {"id": "id-anchor", "mode": "chat"}},
                    {"model_name": "broken",
                     "model_info": {"id": ["not", "an", "id"], "mode": "chat"}},
                    {"model_name": "broken-dict",
                     "model_info": {"id": {"id": "x"}, "mode": "chat"}},
                ]
                if self.live:
                    rows.append({"model_name": "gone",
                                 "model_info": {"id": "id-gone", "mode": "chat"}})
                    return {"data": rows}
                # The readback registry is well-formed, so the confirmed
                # removal can settle into the ledger.
                return {"data": rows[:1]}

            def post(self, path, body, timeout=None):
                self.calls.append(("POST", path, body))
                if path == "/v1/chat/completions":
                    return {"error_status": 404}
                if path == "/model/delete":
                    self.live = False
                return {}

        client = Gone()
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            results = catalog.probe_new_deployments(
                client, ["broken", "broken-dict", "gone"], home=home)
            self.assertEqual(
                [(item["model"], item["action"]) for item in results],
                [("gone", "removed")],
            )
            self.assertIn("gone", catalog.load_removed(home))
        self.assertIn(("POST", "/model/delete", {"id": "id-gone"}), client.calls)

    def test_a_404_for_an_id_equal_to_its_own_group_deletes_it(self):
        # The deployment id is its own group name: re-probing that name
        # is the pinned confirmation, not a probe of another group, so
        # the 404 is confirmed and the deployment is removed and
        # ledgered instead of staying unconfirmed forever.
        class Gone(FakeClient):
            def __init__(self):
                super().__init__()
                self.live = True

            def get(self, path, timeout=None):
                rows = [{"model_name": "anchor",
                         "model_info": {"id": "id-anchor", "mode": "chat"}}]
                if self.live:
                    rows.append({"model_name": "gone",
                                 "model_info": {"id": "gone", "mode": "chat"}})
                return {"data": rows}

            def post(self, path, body, timeout=None):
                self.calls.append(("POST", path, body))
                if path == "/v1/chat/completions":
                    return {"error_status": 404}
                if path == "/model/delete":
                    self.live = False
                return {}

        client = Gone()
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            results = catalog.probe_new_deployments(client, ["gone"], home=home)
            self.assertEqual(results[0]["action"], "removed")
            self.assertIn("gone", catalog.load_removed(home))
        chat_calls = [call for call in client.calls
                      if call[1] == "/v1/chat/completions"]
        self.assertEqual([call[2]["model"] for call in chat_calls],
                         ["gone", "gone", "gone"])
        self.assertIn(("POST", "/model/delete", {"id": "gone"}), client.calls)

    def test_a_delete_still_listed_clears_only_its_pending_intent(self):
        class StillPresent(FakeClient):
            def get(self, path, timeout=None):
                return {"data": [
                    {"model_name": "gone",
                     "model_info": {"id": "id-gone", "mode": "chat"}},
                    {"model_name": "gone",
                     "model_info": {"id": "id-sibling", "mode": "chat"}},
                ]}

            def post(self, path, body, timeout=None):
                self.calls.append(("POST", path, body))
                return {"error_status": 404} if path == "/v1/chat/completions" else {}

        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            catalog.prepare_removals(home, [{
                "group": "sibling", "deployment": "id-sibling",
                "reason": "tool_probe_404",
            }])
            results = catalog.probe_new_deployments(
                StillPresent(), ["gone"], home=home,
            )
            self.assertEqual(results, [{
                "model": "gone", "action": "remove_failed",
                "detail": "remove_readback_present",
            }])
            pending = catalog.load_pending_removals(home)
            self.assertNotIn("id-gone", pending)
            self.assertIn("id-sibling", pending)
            self.assertEqual(catalog.load_removed(home), {})

    def test_a_still_listed_delete_with_uncertain_cleanup_is_not_reported_removed(self):
        class StillPresent(FakeClient):
            def get(self, path, timeout=None):
                return {"data": [{"model_name": "gone", "model_info": {
                    "id": "id-gone", "mode": "chat",
                }}]}

            def post(self, path, body, timeout=None):
                self.calls.append(("POST", path, body))
                return {"error_status": 404} if path == "/v1/chat/completions" else {}

        write = catalog.jsonstore.write_atomic

        def fail_intent_clear(path, payload):
            if path.name == catalog.PENDING_REMOVALS_FILE and not payload:
                return False
            return write(path, payload)

        gateway = StillPresent()
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(catalog, "_catalog_snapshot",
                                  return_value=({"gone"}, {"gone": entry("gone")})), \
                mock.patch.object(catalog.jsonstore, "write_atomic", side_effect=fail_intent_clear):
            home = Path(directory)
            report = catalog.sync(gateway, [], home, apply=True)
            self.assertIn(("POST", "/model/delete", {"id": "id-gone"}), gateway.calls)
            self.assertIn("id-gone", catalog.load_pending_removals(home))
            self.assertEqual(catalog.load_removed(home), {})
            self.assertEqual(report["error"], "removal_reconciliation_failed")
            self.assertEqual(report["removed"], [])
            receipt = report["actions"][-1]
            self.assertEqual(receipt["action"], "remove_failed")
            self.assertEqual(receipt["detail"], "removal_intent_unconfirmed")
            self.assertEqual(receipt["affected"], [{"group": "gone", "deployment": "id-gone"}])

    def test_a_400_deferral_keeps_the_deployment_and_names_the_warning(self):
        # A 400 is not the withdrawal a 404 states: the deployment stays and
        # the probe defers, but the record carries warn_on_400 so a provider
        # that phrases a withdrawal as 400 is surfaced rather than silent.
        class Bad(FakeClient):
            def get(self, path, timeout=None):
                return {"data": [{
                    "model_name": "bad",
                    "model_info": {"id": "id-bad", "mode": "chat"},
                }]}

            def post(self, path, body, timeout=None):
                self.calls.append(("POST", path, body))
                if path == "/v1/chat/completions":
                    return {"error_status": 400}
                return {}

        client = Bad()
        records = catalog.probe_new_deployments(client, ["bad"])
        self.assertEqual(records[0]["detail"], "deferred_unavailable_400")
        self.assertTrue(records[0]["warn_on_400"])
        self.assertEqual(
            [call for call in client.calls if call[1] == "/model/delete"], []
        )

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

    def test_an_update_that_404s_reports_the_lost_row(self):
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

    def test_an_unconfirmed_removal_ledger_write_is_reported(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as home, \
                patch.object(catalog.jsonstore, "write_atomic", return_value=False):
            with self.assertRaisesRegex(OSError, "removal ledger.*unconfirmed"):
                catalog.record_removed(Path(home), ["gone"], "discovery_404")

    def test_pending_intents_resolve_against_registry_and_keep_the_404_time(self):
        gone = {"group": "gone", "deployment": "id-gone", "reason": "discovery_404"}
        live = {"group": "still-live", "deployment": "id-live", "reason": "tool_probe_404"}
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            catalog.prepare_removals(home, [gone, live])
            intent_at = catalog.load_pending_removals(home)["id-gone"]["at"]
            client = FakeClient()
            readback = {"data": [
                {"model_name": "still-live", "model_info": {"id": "id-live"}},
            ]}
            client.get = mock.Mock(return_value=readback)
            self.assertEqual(catalog.reconcile_pending_removals(client, home, readback=readback), [])
            self.assertEqual(catalog.active_removed(catalog.load_removed(home)), {"gone"})
            self.assertEqual(catalog.load_removed(home)["gone"]["at"], intent_at)
            pending_after = catalog.load_pending_removals(home)
            self.assertEqual(set(pending_after), {"id-live"})
            self.assertEqual(pending_after["id-live"]["group"], "still-live")
            self.assertNotIn("still-live", catalog.load_removed(home))

    def test_mixed_reconciliation_keeps_live_intent_and_records_missing_id(self):
        pending = [
            {"group": "gone", "deployment": "id-gone", "reason": "discovery_404"},
            {"group": "live", "deployment": "id-live", "reason": "tool_probe_404"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            catalog.prepare_removals(home, pending)
            client = FakeClient()
            client.get = mock.Mock(return_value={"data": [
                {"model_name": "live", "model_info": {"id": "id-live"}},
                {"model_name": "anchor", "model_info": {"id": "id-anchor"}},
            ]})
            self.assertEqual(catalog.reconcile_pending_removals(client, home), [])
            self.assertIn("gone", catalog.active_removed(catalog.load_removed(home)))
            pending_after = catalog.load_pending_removals(home)
            self.assertEqual(set(pending_after), {"id-live"})
            self.assertEqual(pending_after["id-live"]["group"], "live")
            self.assertNotIn("live", catalog.load_removed(home))

    def test_an_unreadable_or_empty_registry_keeps_the_pending_intent(self):
        pending = {"group": "gone", "deployment": "id-gone", "reason": "discovery_404"}
        for reply in ({"error_status": 503}, {"data": []}):
            with self.subTest(reply=reply), tempfile.TemporaryDirectory() as directory:
                home = Path(directory)
                catalog.prepare_removals(home, [pending])
                client = FakeClient()
                client.get = mock.Mock(return_value=reply)
                errors = catalog.reconcile_pending_removals(client, home)
                self.assertEqual(errors[0]["error"], "removal_readback_unavailable")
                self.assertEqual(errors[0]["affected"][0]["deployment"], "id-gone")
                self.assertEqual(catalog.load_removed(home), {})
                self.assertIn("id-gone", catalog.load_pending_removals(home))

    def test_a_failed_ledger_write_keeps_the_intent_for_the_next_process(self):
        pending = {"group": "gone", "deployment": "id-gone", "reason": "discovery_404"}
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            catalog.prepare_removals(home, [pending])
            intent_at = catalog.load_pending_removals(home)["id-gone"]["at"]
            real_write = catalog.jsonstore.write_atomic

            def fail_ledger(path, data):
                if Path(path).name == catalog.REMOVED_FILE:
                    return False
                return real_write(path, data)

            client = FakeClient()
            readback = {"data": [
                {"model_name": "anchor", "model_info": {"id": "id-anchor"}},
            ]}
            client.get = mock.Mock(return_value=readback)
            with mock.patch.object(catalog.jsonstore, "write_atomic", side_effect=fail_ledger):
                errors = catalog.reconcile_pending_removals(client, home, readback=readback)
            self.assertEqual(errors[0]["error"], "removal_ledger_unconfirmed")
            self.assertEqual(errors[0]["affected"][0]["deployment"], "id-gone")
            self.assertEqual(catalog.load_removed(home), {})
            # A new process reads the retained intent and recovers once writes work.
            self.assertEqual(catalog.reconcile_pending_removals(client, home), [])
            self.assertEqual(catalog.load_removed(home)["gone"]["at"], intent_at)

    def test_an_expired_ledger_entry_does_not_hide_a_new_withdrawal(self):
        from datetime import datetime, timedelta, timezone

        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            old = datetime.now(timezone.utc) - timedelta(hours=catalog.REMOVED_TTL_HOURS + 1)
            (home / catalog.REMOVED_FILE).write_text(json.dumps({
                "gone": {"at": old.isoformat(), "reason": "discovery_404"},
            }))
            catalog.prepare_removals(home, [
                {"group": "gone", "deployment": "id-gone", "reason": "discovery_404"},
            ])
            intent_at = catalog.load_pending_removals(home)["id-gone"]["at"]
            self.assertNotEqual(intent_at, old.isoformat())
            client = FakeClient()
            client.get = mock.Mock(return_value={"data": [
                {"model_name": "anchor", "model_info": {"id": "id-anchor"}},
            ]})
            self.assertEqual(catalog.reconcile_pending_removals(client, home), [])
            self.assertEqual(catalog.load_removed(home)["gone"]["at"], intent_at)
            self.assertIn("gone", catalog.active_removed(catalog.load_removed(home)))

    def test_discovery_delete_records_the_intent_before_the_delete_call(self):
        class Gone(FakeClient):
            def __init__(self, home):
                super().__init__()
                self.home = home
                self.live = True
                self.intent_present_at_delete = None

            def get(self, path, timeout=None):
                data = [{"model_name": "anchor", "model_info": {"id": "anchor-id"}}]
                if self.live:
                    data.append({"model_name": "gone",
                                 "model_info": {"id": "id-gone", "mode": "chat"}})
                return {"data": data}

            def post(self, path, body, timeout=None):
                if path == "/v1/chat/completions":
                    return {"error_status": 404}
                if path == "/model/delete":
                    self.intent_present_at_delete = (
                        self.home / catalog.PENDING_REMOVALS_FILE
                    ).exists()
                    self.live = False
                return {}

        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            client = Gone(home)
            actions = catalog.probe_new_deployments(client, ["gone"], home=home)
            self.assertEqual(actions[0]["action"], "removed")
            self.assertTrue(client.intent_present_at_delete)
            self.assertEqual(catalog.active_removed(catalog.load_removed(home)), {"gone"})
            self.assertEqual(catalog.load_pending_removals(home), {})

    def test_discovery_does_not_delete_when_the_intent_cannot_be_saved(self):
        class Gone(FakeClient):
            def get(self, path, timeout=None):
                return {"data": [{"model_name": "gone",
                                  "model_info": {"id": "id-gone", "mode": "chat"}}]}

            def post(self, path, body, timeout=None):
                self.calls.append(("POST", path, body))
                if path == "/v1/chat/completions":
                    return {"error_status": 404}
                return {}

        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(catalog.jsonstore, "write_atomic", return_value=False):
            client = Gone()
            results = catalog.probe_new_deployments(client, ["gone"], home=Path(directory))
            # The probe itself was recorded, so an absent delete is a real absence.
            self.assertIn(("POST", "/v1/chat/completions"),
                          [call[:2] for call in client.calls])
            self.assertEqual(results[0]["detail"], "removal_intent_unconfirmed")
            self.assertEqual(results[0]["affected"],
                             [{"group": "gone", "deployment": "id-gone"}])
            self.assertNotIn(("POST", "/model/delete", {"id": "id-gone"}), client.calls)

    def test_the_next_discovery_run_does_not_recreate_an_unrecorded_deletion(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            catalog.prepare_removals(home, [
                {"group": "gone", "deployment": "id-gone", "reason": "discovery_404"},
            ])
            client = FakeClient()
            client.get = mock.Mock(return_value={"data": [
                {"model_name": "anchor", "model_info": {"id": "id-anchor"}},
            ]})
            client.post = mock.Mock(return_value={})
            with mock.patch.object(catalog, "_catalog_snapshot",
                                   return_value=({"gone"}, {"gone": entry("gone")})):
                report = catalog.sync(client, [], home, apply=True)
            self.assertEqual(report["create"], 0)
            self.assertEqual(report["removed_recently"], ["gone"])
            client.post.assert_not_called()

    def test_a_preview_leaves_the_pending_intent_untouched(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            catalog.prepare_removals(home, [
                {"group": "gone", "deployment": "id-gone", "reason": "tool_probe_404"},
            ])
            path = home / catalog.PENDING_REMOVALS_FILE
            before = path.read_bytes()
            client = FakeClient()
            client.get = mock.Mock(return_value={"data": [
                {"model_name": "anchor", "model_info": {"id": "id-anchor"}},
            ]})
            with mock.patch.object(catalog, "_catalog_snapshot",
                                   return_value=({"gone"}, {"gone": entry("gone")})):
                catalog.sync(client, [], home, apply=False)
            self.assertEqual(path.read_bytes(), before)
            self.assertFalse((home / catalog.REMOVED_FILE).exists())

    def test_record_removed_never_extends_an_active_window(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            first = catalog.record_removed(home, ["gone"], "discovery_404")["gone"]["at"]
            later = catalog.record_removed(home, ["gone"], "tool_probe_404")
            self.assertEqual(later["gone"]["at"], first)
            self.assertEqual(later["gone"]["reason"], "discovery_404")
            self.assertEqual(catalog.load_removed(home)["gone"]["at"], first)

    def test_a_failed_discovery_readback_is_reported_not_raised(self):
        for failure in (OSError("down"), json.JSONDecodeError("bad", "x", 0),
                        {"error_status": 503}, {"data": []}):
            with self.subTest(failure=repr(failure)), \
                    tempfile.TemporaryDirectory() as directory:
                class Gone(FakeClient):
                    reads = 0

                    def get(self, path, timeout=None):
                        Gone.reads += 1
                        if Gone.reads == 1:
                            return {"data": [{"model_name": "gone", "model_info": {
                                "id": "id-gone", "mode": "chat"}}]}
                        if isinstance(failure, Exception):
                            raise failure
                        return failure

                    def post(self, path, body, timeout=None):
                        self.calls.append(("POST", path, body))
                        return {"error_status": 404} if path == "/v1/chat/completions" else {}

                home = Path(directory)
                results = catalog.probe_new_deployments(Gone(), ["gone"], home=home)
                self.assertEqual(results[0]["action"], "removed")
                self.assertEqual(results[0]["detail"], "remove_readback_unavailable")
                self.assertEqual(results[0]["affected"],
                                 [{"group": "gone", "deployment": "id-gone"}])
                self.assertIn("id-gone", catalog.load_pending_removals(home))
                self.assertEqual(catalog.load_removed(home), {})

    def test_sync_does_not_ledger_a_removal_without_readback(self):
        # The delete readback is unavailable (malformed JSON from an
        # exception-propagating client), so the action stays "removed"
        # with remove_readback_unavailable. That unconfirmed deletion
        # must not enter the removal ledger; the pending intent stays
        # for reconciliation instead.
        class Gone(FakeClient):
            reads = 0

            def get(self, path, timeout=None):
                Gone.reads += 1
                if Gone.reads == 1:
                    return {"data": [
                        {"model_name": "gone", "model_info": {
                            "id": "id-gone", "mode": "chat"}},
                        {"model_name": "anchor", "model_info": {
                            "id": "id-anchor", "mode": "chat"}},
                    ]}
                raise json.JSONDecodeError("bad", "x", 0)

            def post(self, path, body, timeout=None):
                self.calls.append(("POST", path, body))
                return {"error_status": 404} if path == "/v1/chat/completions" else {}

        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            with mock.patch.object(catalog, "_catalog_snapshot",
                                   return_value=({"gone"}, {"gone": entry("gone")})):
                report = catalog.sync(Gone(), [], home, apply=True)
            receipt = [item for item in report["actions"]
                       if item.get("model") == "gone"
                       and item.get("action") == "removed"]
            self.assertEqual(len(receipt), 1)
            self.assertEqual(receipt[0]["detail"], "remove_readback_unavailable")
            self.assertEqual(report["removed"], [])
            self.assertEqual(catalog.load_removed(home), {})
            self.assertIn("id-gone", catalog.load_pending_removals(home))

    def test_sync_unconfirmed_route_blocks_ledger_for_the_model(self):
        # One route of the model is confirmed removed and another route's
        # readback was unavailable: the model must not enter the ledger
        # on the confirmed route alone, or discovery excludes the group
        # while the unconfirmed route may still be registered.
        actions = [
            {"model": "gone", "action": "removed",
             "route": "openai/gone-a"},
            {"model": "gone", "action": "removed",
             "detail": "remove_readback_unavailable",
             "route": "openai/gone-b"},
            {"model": "other", "action": "removed",
             "route": "openai/other"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            with mock.patch.object(catalog, "_catalog_snapshot",
                                   return_value=(set(), {})), \
                    mock.patch.object(catalog, "apply_plan",
                                      return_value=actions), \
                    mock.patch.object(catalog, "probe_missing_capabilities",
                                      return_value=[]):
                report = catalog.sync(FakeClient(), [], home, apply=True)
            self.assertEqual(report["removed"], ["other"])
            ledger = catalog.load_removed(home)
            self.assertNotIn("gone", ledger)
            self.assertIn("other", ledger)

    def test_sync_unsettled_removal_forms_block_ledger_for_the_model(self):
        # The per-model exclusion covers every unsettled removal form,
        # not only a removed action with an unavailable readback: a
        # failed delete and an error receipt naming the affected group
        # both leave a route that may still be registered, so a sibling
        # route's confirmed removal must not ledger the model.
        unsettled_forms = [
            {"model": "gone", "action": "remove_failed",
             "detail": "removal_intent_unconfirmed",
             "affected": [{"group": "gone", "deployment": "id-gone-b"}]},
            {"error": "removal_readback_unavailable",
             "affected": [{"group": "gone", "deployment": "id-gone-b"}]},
            {"error": "removal_ledger_unconfirmed",
             "affected": [{"group": "gone", "deployment": "id-gone-b"}]},
        ]
        for unsettled in unsettled_forms:
            with self.subTest(unsettled=unsettled), \
                    tempfile.TemporaryDirectory() as directory:
                home = Path(directory)
                actions = [
                    {"model": "gone", "action": "removed",
                     "route": "openai/gone-a"},
                    unsettled,
                    {"model": "other", "action": "removed",
                     "route": "openai/other"},
                ]
                with mock.patch.object(catalog, "_catalog_snapshot",
                                       return_value=(set(), {})), \
                        mock.patch.object(catalog, "apply_plan",
                                          return_value=actions), \
                        mock.patch.object(
                            catalog, "probe_missing_capabilities",
                            return_value=[]):
                    report = catalog.sync(FakeClient(), [], home, apply=True)
                self.assertEqual(report["removed"], ["other"])
                ledger = catalog.load_removed(home)
                self.assertNotIn("gone", ledger)
                self.assertIn("other", ledger)

    def test_a_corrupt_removal_journal_is_not_reported_as_a_catalogue_outage(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            (home / catalog.PENDING_REMOVALS_FILE).write_text("{not json")
            client = FakeClient()
            client.post = mock.Mock(return_value={})
            with mock.patch.object(catalog, "_catalog_snapshot",
                                   return_value=({"gone"}, {"gone": entry("gone")})):
                report = catalog.sync(client, [], home, apply=True)
            self.assertEqual(report["error"], "removal_journal_unreadable")
            client.post.assert_not_called()

    def test_an_update_404_is_recorded_only_when_the_registry_confirms_it_is_gone(self):
        class Gone(FakeClient):
            def __init__(self, live):
                super().__init__()
                self.live = live

            def patch(self, path, body):
                return {"error_status": 404}

            def get(self, path, timeout=None):
                rows = [{"model_name": "anchor", "model_info": {"id": "id-anchor"}}]
                if self.live:
                    rows.append({"model_name": "a", "model_info": {"id": "id-a"}})
                return {"data": rows}

        update = [("update", {"model_name": "a", "litellm_params": {},
                              "model_info": {"id": "id-a"}})]
        for live, recorded in ((False, True), (True, False)):
            with self.subTest(live=live), tempfile.TemporaryDirectory() as directory:
                home = Path(directory)
                catalog.apply_plan(Gone(live), update, home=home)
                self.assertEqual("a" in catalog.load_removed(home), recorded)
                self.assertEqual(catalog.load_pending_removals(home), {})
    def test_purge_deletes_only_the_withdrawn_route_still_registered(self):
        # SOUL item 3: a ledgered route still in /model/info is removed; a
        # sibling of the same group on another provider is healthy capacity.
        rows = [
            {"model_name": "gone", "litellm_params": {"model": "openrouter/x/gone"},
             "model_info": {"id": "dead"}},
            {"model_name": "gone", "litellm_params": {"model": "openai/gone"},
             "model_info": {"id": "alive"}},
            {"model_name": "other", "litellm_params": {"model": "openai/other"},
             "model_info": {"id": "o"}},
        ]
        client = mock.Mock()
        client.post.return_value = {}
        client.get.return_value = {"data": rows[1:]}
        with tempfile.TemporaryDirectory() as home:
            catalog.record_removed(Path(home), ["gone"], "tool_probe_404",
                                   routes={"gone": ["openrouter/x/gone"]})
            report = catalog.purge_removed(client, rows, Path(home), apply=True)
            ledger = catalog.load_removed(Path(home))
        client.post.assert_called_once_with("/model/delete", {"id": "dead"})
        self.assertEqual([item["deployment"] for item in report["removed"]], ["dead"])
        # The ledger keeps the entry so discovery cannot re-add the route.
        self.assertIn("gone", ledger)

    def test_purge_preview_writes_nothing(self):
        rows = [{"model_name": "gone", "litellm_params": {"model": "openai/gone"},
                 "model_info": {"id": "dead"}}]
        client = mock.Mock()
        with tempfile.TemporaryDirectory() as home:
            catalog.record_removed(Path(home), ["gone"], "tool_probe_404",
                                   routes={"gone": ["openai/gone"]})
            report = catalog.purge_removed(client, rows, Path(home), apply=False)
        client.post.assert_not_called()
        self.assertEqual(report["would_remove"][0]["deployment"], "dead")
        self.assertEqual(report["removed"], [])

    def test_purge_never_deletes_on_a_group_name_alone(self):
        # A legacy entry has no routes: deleting the whole group could remove a
        # healthy sibling, so the row is reported, not deleted.
        rows = [{"model_name": "gone", "litellm_params": {"model": "openai/gone"},
                 "model_info": {"id": "maybe"}}]
        client = mock.Mock()
        with tempfile.TemporaryDirectory() as home:
            catalog.record_removed(Path(home), ["gone"], "discovery_404")
            report = catalog.purge_removed(client, rows, Path(home), apply=True)
        client.post.assert_not_called()
        self.assertEqual(report["unverified"][0]["deployment"], "maybe")

    def test_purge_reports_a_failed_delete_and_skips_routers(self):
        rows = [
            {"model_name": "gone", "litellm_params": {"model": "openai/gone"},
             "model_info": {"id": "dead"}},
            {"model_name": "gone", "litellm_params": {
                "model": "auto_router/gone", "complexity_router_config": {}},
             "model_info": {"id": "router"}},
        ]
        client = mock.Mock()
        client.post.return_value = {"error_status": 500}
        with tempfile.TemporaryDirectory() as home:
            catalog.record_removed(Path(home), ["gone"], "tool_probe_404",
                                   routes={"gone": ["openai/gone", "auto_router/gone"]})
            report = catalog.purge_removed(client, rows, Path(home), apply=True)
        client.post.assert_called_once_with("/model/delete", {"id": "dead"})
        self.assertEqual(report["failed"][0]["detail"], "error_500")
        self.assertEqual(report["removed"], [])

    def test_purge_reports_network_exception_and_non_dict_delete_response(self):
        rows = [
            {"model_name": "gone-a", "litellm_params": {"model": "openai/gone-a"},
             "model_info": {"id": "dead-a"}},
            {"model_name": "gone-b", "litellm_params": {"model": "openai/gone-b"},
             "model_info": {"id": "dead-b"}},
        ]
        client = mock.Mock()
        client.post.side_effect = [OSError("connection reset"), "ok"]
        with tempfile.TemporaryDirectory() as home:
            catalog.record_removed(
                Path(home), ["gone-a", "gone-b"], "tool_probe_404",
                routes={"gone-a": ["openai/gone-a"], "gone-b": ["openai/gone-b"]},
            )
            report = catalog.purge_removed(client, rows, Path(home), apply=True)
        self.assertEqual(report["removed"], [])
        self.assertEqual(
            [(item["deployment"], item["detail"]) for item in report["failed"]],
            [("dead-a", "error_OSError"), ("dead-b", "invalid_response")],
        )

    def purge_with_readbacks(self, readbacks):
        rows = [{"model_name": "gone", "litellm_params": {"model": "openai/gone"},
                 "model_info": {"id": "dead"}}]
        client = mock.Mock()
        client.post.return_value = {}
        client.get.side_effect = [
            {"data": rows} if item == "stale" else item for item in readbacks
        ]
        slept = []
        with tempfile.TemporaryDirectory() as home:
            catalog.record_removed(Path(home), ["gone"], "tool_probe_404",
                                   routes={"gone": ["openai/gone"]})
            report = catalog.purge_removed(
                client, rows, Path(home), apply=True,
                verify_delays=(0.1, 0.2), sleep=slept.append,
            )
        client.post.assert_called_once_with("/model/delete", {"id": "dead"})
        return report, slept

    def test_purge_confirms_a_delete_once_a_later_readback_drops_the_row(self):
        report, slept = self.purge_with_readbacks(["stale", {"data": []}])
        self.assertEqual([item["deployment"] for item in report["removed"]], ["dead"])
        self.assertEqual(report["failed"], [])
        self.assertEqual(slept, [0.1])

    def test_purge_reports_an_unconfirmed_delete_as_failed(self):
        outage = {"error_status": 503}
        for readbacks, detail in (
            (["stale"] * 3, "remove_readback_stale"),
            ([outage, OSError("reset"), outage], "remove_readback_failed"),
        ):
            with self.subTest(detail=detail):
                report, slept = self.purge_with_readbacks(readbacks)
                self.assertEqual(report["removed"], [])
                self.assertEqual(
                    [(item["deployment"], item["detail"]) for item in report["failed"]],
                    [("dead", detail)],
                )
                self.assertEqual(slept, [0.1, 0.2])

    def test_routes_accumulate_across_ledger_writes(self):
        with tempfile.TemporaryDirectory() as home:
            catalog.record_removed(Path(home), ["g"], "tool_probe_404",
                                   routes={"g": ["a/g"]})
            catalog.record_removed(Path(home), ["g"], "discovery_404",
                                   routes={"g": ["b/g"]})
            ledger = catalog.load_removed(Path(home))
        self.assertEqual(ledger["g"]["routes"], ["a/g", "b/g"])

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


    def test_an_update_404_keeps_a_healthy_model_in_discovery(self):
        # An update 404 means the gateway lost the row, not that the upstream
        # withdrew the model. Ledgering it kept a healthy model out of
        # discovery for 24 hours; the next tick must re-create it instead, and
        # the post-create probe is what ledgers a real upstream 404.
        class Gone(FakeClient):
            def patch(self, path, body):
                return {"error_status": 404}

        planned = [("update", {"model_name": "a",
                               "litellm_params": {"model": "openai/a"},
                               "model_info": {"id": "id-a"}})]
        sibling = {"model_name": "a", "litellm_params": {"model": "openai/a"},
                   "model_info": {"id": "id-b"}}
        client = Gone()
        with tempfile.TemporaryDirectory() as home:
            with mock.patch.object(catalog, "_catalog_snapshot",
                                   return_value=({"a"}, {"a": {}})), \
                    mock.patch.object(catalog, "plan", return_value=planned):
                result = catalog.sync(client, [], Path(home), apply=True)
            ledger = catalog.load_removed(Path(home))
            purge = catalog.purge_removed(client, [sibling], Path(home), apply=True)
            replanned = catalog.plan(
                {"a"}, {"a": entry("a")}, [], removed=catalog.active_removed(ledger),
            )
        self.assertEqual(result["removed"], [])
        self.assertEqual(result["actions"][0]["detail"], "error_404")
        self.assertEqual(catalog.active_removed(ledger), set())
        self.assertEqual(by_name(replanned, "a")[0], "create")
        self.assertEqual(purge["unverified"], [])
        self.assertNotIn(("POST", "/model/delete", {"id": "id-b"}), client.calls)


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

    def test_falsy_final_ids_match_after_string_conversion(self):
        for final, identifier in ((0, "0"), (False, "False")):
            with self.subTest(final=final):
                self.assertTrue(catalog._attributed(
                    {"served": identifier, "final_served": final, "roundtrip": True},
                    identifier,
                ))
                self.assertFalse(catalog._attributed(
                    {"served": "other", "final_served": final, "roundtrip": True},
                    "other",
                ))

    def test_both_requests_served_by_the_target_are_attributed(self):
        self.assertTrue(catalog._attributed(
            {"served": "new-id", "final_served": "new-id", "fallbacks": "0"},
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

VALID_TOOL_CALL = {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [{
    "id": "call-1", "type": "function",
    "function": {"name": client.TOOL_PROBE_NAME,
                 "arguments": json.dumps({"nonce": client.TOOL_PROBE_NONCE})},
}]}}]}
ANSWERED = {"choices": [{"message": {"role": "assistant", "content": "done"}}]}
BLANK = {"choices": [{"message": {"role": "assistant", "content": " "}}]}
DEP1 = {"x-litellm-model-id": "dep-1"}
DEP2 = {"x-litellm-model-id": "dep-2"}


class Deployment:
    """A chat deployment whose first turn is ``first``.

    ``follow_up`` answers the request that carries the tool result, so each
    test chooses how the round trip ends.
    """

    def __init__(self, follow_up, first=(VALID_TOOL_CALL, DEP1)):
        self.follow_up = follow_up
        self.first = first

    def post_with_headers(self, path, body, timeout=None):
        if any(message.get("role") == "tool" for message in body["messages"]):
            return self.follow_up
        return self.first


class ToolFollowUpTest(unittest.TestCase):
    """A valid first call proves support; the follow-up only diagnoses (ADR 0003)."""

    def measure_gateway(self, gateway):
        with mock.patch.object(client, "probe_chat_refusal", return_value=(True, "ok", None, "dep-1")), \
                mock.patch.object(client, "effort_probe", return_value={"levels": [], "complete": True}), \
                mock.patch.object(client, "supported_endpoints", return_value=[]):
            return catalog._measure_capabilities(gateway, "m", "dep-1")

    def measure(self, follow_up):
        return self.measure_gateway(Deployment(follow_up))

    def test_a_failed_follow_up_is_stored_with_its_diagnosis(self):
        # The stored record carries the same diagnosis tool_verify writes.
        stored = self.measure(({"error_status": 429, "error_body": {}}, {}))["tool_calling"]
        self.assertEqual(stored["status"], "supported")
        self.assertFalse(stored["roundtrip"])
        self.assertEqual(stored["followup"], client.failure_cause(429, {}))

    def test_an_empty_follow_up_is_stored_with_its_diagnosis(self):
        stored = self.measure((BLANK, DEP1))["tool_calling"]
        self.assertEqual(stored["status"], "supported")
        self.assertFalse(stored["roundtrip"])
        self.assertEqual(stored["followup"], "empty_final_answer")

    def test_an_empty_follow_up_from_another_deployment_is_not_stored(self):
        self.assertNotIn("tool_calling", self.measure((BLANK, DEP2)))

    def test_a_completed_round_trip_without_a_served_header_is_not_stored(self):
        self.assertNotIn("tool_calling", self.measure((ANSWERED, {})))

    def test_a_round_trip_answered_by_another_deployment_is_not_stored(self):
        self.assertNotIn("tool_calling", self.measure((ANSWERED, DEP2)))

    def test_a_refused_tool_call_is_stored_as_a_verified_negative(self):
        refused = Deployment(None, first=({"error_status": 400, "error_body": {}}, DEP1))
        stored = self.measure_gateway(refused)["tool_calling"]
        self.assertEqual(stored["status"], "unsupported")
        self.assertTrue(stored["verified"])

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


class ProbeWindowTest(unittest.TestCase):
    def rows(self, count):
        return [
            {"model_name": "m%02d" % index,
             "model_info": {"mode": "chat", "id": "id%02d" % index}}
            for index in range(count)
        ]

    def asked(self, rotation):
        seen = []
        original = catalog.probe_new_deployments
        catalog.probe_new_deployments = lambda client, names, limit=None: seen.extend(names) or []
        try:
            catalog.probe_missing_capabilities(None, self.rows(25), limit=10, rotation=rotation)
        finally:
            catalog.probe_new_deployments = original
        return seen

    def test_the_window_moves_so_unreachable_models_cannot_hold_it(self):
        first = self.asked(0)
        second = self.asked(1)
        self.assertEqual(first, ["m%02d" % index for index in range(10)])
        self.assertEqual(second, ["m%02d" % index for index in range(10, 20)])
        # It wraps, so every pending model is reached within a full cycle.
        wrapped = self.asked(2) + self.asked(3)
        self.assertEqual(set(first + second + wrapped), {"m%02d" % index for index in range(25)})


class PurgeRemovedPerRouteTTLTest(unittest.TestCase):
    def test_purge_removed_uses_per_route_ttl_so_recovered_sibling_is_kept(self):
        from datetime import datetime, timedelta, timezone
        from unittest import mock

        t0 = datetime(2026, 12, 20, 0, 0, tzinfo=timezone.utc)
        t_after = t0 + timedelta(hours=25)
        rows = [
            {
                "model_name": "shared-group",
                "litellm_params": {"model": "prov-a/shared-group"},
                "model_info": {"id": "dep-a", "mode": "chat"},
            },
            {
                "model_name": "shared-group",
                "litellm_params": {"model": "prov-b/shared-group"},
                "model_info": {"id": "dep-b", "mode": "chat"},
            },
        ]
        deleted = []
        client = mock.Mock()
        client.post.side_effect = lambda _p, body: (deleted.append(body["id"]) or {})
        client.get.return_value = {"data": rows[:1]}
        with tempfile.TemporaryDirectory() as home:
            catalog.record_removed(
                Path(home), ["shared-group"], "tool_probe_404",
                routes={"shared-group": ["prov-a/shared-group"]}, now=t0,
            )
            # 25 hours later prov-a has recovered and prov-b is newly withdrawn.
            catalog.record_removed(
                Path(home), ["shared-group"], "tool_probe_404",
                routes={"shared-group": ["prov-b/shared-group"]}, now=t_after,
            )
            report = catalog.purge_removed(
                client, rows, Path(home), apply=True, now=t_after,
            )
        self.assertEqual(deleted, ["dep-b"])
        self.assertEqual([item["deployment"] for item in report["removed"]], ["dep-b"])




class PurgeRemovedEndpointIdentityTest(unittest.TestCase):
    def test_same_model_different_endpoint_is_not_purged_and_legacy_model_only_is_unverified(self):
        from unittest import mock
        row_a = {
            "model_name": "gpt-4o",
            "litellm_params": {
                "model": "openai/gpt-4o",
                "api_base": "https://a.example/v1",
                "litellm_credential_name": "cred-a",
            },
            "model_info": {"id": "dep-a", "mode": "chat"},
        }
        row_b = {
            "model_name": "gpt-4o",
            "litellm_params": {
                "model": "openai/gpt-4o",
                "api_base": "https://b.example/v1",
                "litellm_credential_name": "cred-b",
            },
            "model_info": {"id": "dep-b", "mode": "chat"},
        }
        deleted = []
        client = mock.Mock()
        client.post.side_effect = lambda _p, body: (deleted.append(body["id"]) or {})
        client.get.return_value = {"data": [row_b]}
        with tempfile.TemporaryDirectory() as home:
            catalog.record_removed(
                Path(home), ["gpt-4o"], "tool_probe_404",
                routes={"gpt-4o": [catalog.route_identity(row_a)]},
            )
            report = catalog.purge_removed(client, [row_a, row_b], Path(home), apply=True)
        self.assertEqual(deleted, ["dep-a"])
        self.assertEqual([item["deployment"] for item in report["removed"]], ["dep-a"])
        self.assertEqual(report["unverified"], [])

        deleted2 = []
        client2 = mock.Mock()
        client2.post.side_effect = lambda _p, body: (deleted2.append(body["id"]) or {})
        with tempfile.TemporaryDirectory() as home:
            catalog.record_removed(
                Path(home), ["gpt-4o"], "tool_probe_404",
                routes={"gpt-4o": ["openai/gpt-4o"]},
            )
            report2 = catalog.purge_removed(client2, [row_a, row_b], Path(home), apply=True)
        self.assertEqual(deleted2, [])
        self.assertEqual(len(report2["unverified"]), 2)

    def test_remove_deployment_records_qualified_route_identity_for_purge(self):
        import tempfile
        from unittest import mock
        row_a = {
            "model_name": "gpt-4o",
            "litellm_params": {"model": "openai/gpt-4o", "api_base": "https://a.example/v1"},
            "model_info": {"id": "dep-a"},
        }
        del_client = mock.Mock()
        del_client.post.return_value = {"error_status": 500}
        action = catalog.remove_deployment(del_client, row_a, "discovery_404")
        self.assertEqual(action["route"], catalog.route_identity(row_a))
        purged = []
        purge_client = mock.Mock()
        purge_client.post.side_effect = lambda _p, body: (purged.append(body["id"]) or {})
        purge_client.get.return_value = {"data": []}
        with tempfile.TemporaryDirectory() as home:
            catalog.record_removed(
                Path(home), ["gpt-4o"], "discovery_404",
                routes={"gpt-4o": [action["route"]]},
            )
            report = catalog.purge_removed(purge_client, [row_a], Path(home), apply=True)
        self.assertEqual(purged, ["dep-a"])
        self.assertEqual(len(report["removed"]), 1)
        self.assertEqual(report["unverified"], [])

    def test_route_identity_never_carries_url_secrets(self):
        import tempfile
        from unittest import mock
        secret_row = {
            "model_name": "gpt-4o",
            "litellm_params": {
                "model": "openai/gpt-4o",
                "api_base": "https://user:s3cr3t@A.example:8443/v1/?token=t0k3n#frag",
            },
            "model_info": {"id": "dep-a"},
        }
        identity = catalog.route_identity(secret_row)
        self.assertRegex(
            identity,
            r"^openai/gpt-4o\|base=https://a\.example:8443/path-sha256-[0-9a-f]{16}\?query-sha256-[0-9a-f]{16}$",
        )
        for secret in ("s3cr3t", "user", "t0k3n", "frag"):
            self.assertNotIn(secret, identity)
        client = mock.Mock()
        client.post.return_value = {}
        action = catalog.remove_deployment(client, secret_row, "discovery_404")
        with tempfile.TemporaryDirectory() as home:
            catalog.record_removed(
                Path(home), ["gpt-4o"], "discovery_404",
                routes={"gpt-4o": [action["route"]]},
            )
            stored = (Path(home) / catalog.REMOVED_FILE).read_text()
        self.assertNotIn("s3cr3t", json.dumps(action))
        self.assertNotIn("s3cr3t", stored)
        self.assertNotIn("t0k3n", stored)

    def test_a_token_in_the_endpoint_path_is_hidden_but_still_distinguishes(self):
        def identity(api_base):
            return catalog.route_identity({"litellm_params": {
                "model": "openai/m", "api_base": api_base,
            }})

        secret = identity("https://gateway.example/v1/token-secret")
        self.assertNotIn("token-secret", secret)
        self.assertEqual(secret, identity("https://gateway.example/v1/token-secret/"))
        # Two paths on one host are two endpoints: merging them would let a
        # withdrawal on one delete a healthy deployment on the other.
        self.assertNotEqual(secret, identity("https://gateway.example/v1"))
        self.assertEqual(identity("https://gateway.example/"),
                         "openai/m|base=https://gateway.example")

    def test_an_unparseable_api_base_is_hashed_not_echoed(self):
        row = {
            "model_name": "m",
            "litellm_params": {"model": "openai/m", "api_base": "not a url secret"},
            "model_info": {"id": "dep"},
        }
        identity = catalog.route_identity(row)
        self.assertTrue(identity.startswith("openai/m|base=unparsed-sha256-"))
        self.assertNotIn("secret", identity)
        # Two spellings of the same unparseable value still collapse to one route.
        self.assertEqual(
            identity,
            catalog.route_identity({
                "model_name": "m",
                "litellm_params": {"model": "openai/m", "api_base": "not a url secret"},
                "model_info": {"id": "dep"},
            }),
        )
class RouterMarkerProbeTest(unittest.TestCase):
    """A strategy-router marker is not a callable model, so it is never probed.

    The gateway answers ``400 strategy router marker, not a callable model`` for
    ``model=auto`` on ``/v1/embeddings``. A router row has ``mode=chat`` and no
    capability keys, so ``capabilities.missing`` reported it every hour and the
    endpoint probe POSTed its name each time.
    """

    ROUTER_ROWS = {
        "label": {"model_name": "auto", "litellm_params": {}},
        # A non-default label is recognised by its configuration, not its name.
        "marker": {"model_name": "smart-pool",
                   "litellm_params": {"model": "auto_router/complexity_router"}},
        "config": {"model_name": "smart-pool",
                   "litellm_params": {"complexity_router_config": {"tiers": {}}}},
    }

    def row(self, name, identifier, **params):
        return {"model_name": name, "litellm_params": params,
                "model_info": {"id": identifier, "mode": "chat"}}

    def gateway(self, rows):
        class Gateway(FakeClient):
            def get(self, path, timeout=None):
                self.calls.append(("GET", path, None))
                return {"data": rows}

            def post(self, path, body, timeout=None):
                self.calls.append(("POST", path, body))
                if path == "/v1/embeddings":
                    return {"error_status": 400}
                return {"model": body["model"]}

        return Gateway()

    def posted_models(self, gateway):
        return [call[2]["model"] for call in gateway.calls if call[0] == "POST"]

    def test_a_router_row_is_never_probed_by_either_entry_point(self):
        for label, router in self.ROUTER_ROWS.items():
            with self.subTest(router=label):
                marker = {**router, "model_info": {"id": "id-router", "mode": "chat"}}
                gateway = self.gateway([marker])
                self.assertEqual(
                    catalog.probe_missing_capabilities(
                        gateway, [marker], rotation=0), [])
                self.assertEqual(
                    catalog.probe_new_deployments(
                        gateway, [marker["model_name"]]), [])
                self.assertEqual(self.posted_models(gateway), [])
                self.assertEqual(
                    [call for call in gateway.calls if call[0] == "PATCH"], [])

    def test_a_real_chat_deployment_beside_a_router_is_still_probed(self):
        real = self.row("real", "id-real", model="openai/real")
        for label, router in self.ROUTER_ROWS.items():
            with self.subTest(router=label):
                marker = {**router, "model_info": {"id": "id-router", "mode": "chat"}}
                rows = [marker, real]
                gateway = self.gateway(rows)
                records = catalog.probe_missing_capabilities(
                    gateway, rows, rotation=0)
                self.assertEqual([record["model"] for record in records], ["real"])
                posted = set(self.posted_models(gateway))
                self.assertEqual(posted, {"real"})
                self.assertNotIn(marker["model_name"], posted)
                self.assertIn("/v1/embeddings", [
                    call[1] for call in gateway.calls
                    if call[0] == "POST" and call[2]["model"] == "real"
                ])


    def test_a_malformed_row_does_not_stop_probing_the_rows_after_it(self):
        # A registry row whose parameter fields are truthy but not objects
        # must be skipped, not raise and abort the probe for every later row.
        real = self.row("real", "id-real", model="openai/real")
        malformed = [
            {"model_name": "bad-params", "litellm_params": "openai/bad",
             "model_info": {"id": "id-bad-params", "mode": "chat"}},
            {"model_name": "bad-info", "litellm_params": {"model": "openai/bad"},
             "model_info": ["mode", "chat"]},
        ]
        router = {**self.ROUTER_ROWS["marker"],
                  "model_info": {"id": "id-router", "mode": "chat"}}
        rows = [*malformed, router, real]
        gateway = self.gateway(rows)
        records = catalog.probe_missing_capabilities(gateway, rows, rotation=0)
        self.assertEqual([record["model"] for record in records], ["real"])
        self.assertEqual(set(self.posted_models(gateway)), {"real"})

        gateway = self.gateway(rows)
        records = catalog.probe_new_deployments(
            gateway, [row["model_name"] for row in rows])
        self.assertEqual([record["model"] for record in records], ["real"])
        self.assertEqual(set(self.posted_models(gateway)), {"real"})

    def test_a_malformed_registry_answer_does_not_crash_the_probe(self):
        # An exception-propagating client surfaces malformed registry JSON
        # as JSONDecodeError, and a registry row need not be an object.
        # Either is no evidence about any deployment: probe nothing (or
        # only the well-formed rows), never abort the run.
        class BadJson(FakeClient):
            def get(self, path, timeout=None):
                raise json.JSONDecodeError("bad", "x", 0)

        self.assertEqual(
            catalog.probe_new_deployments(BadJson(), ["new"]), [])

        real = self.row("real", "id-real", model="openai/real")
        gateway = self.gateway(["oops", 42, None, real])
        records = catalog.probe_new_deployments(gateway, ["real"])
        self.assertEqual([record["model"] for record in records], ["real"])



if __name__ == "__main__":
    unittest.main()
