import contextlib
from email.message import Message
import io
import json
import os
import sys
import types
import urllib.error
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    from hypothesis import given, settings, strategies as st
    _HAS_HYPOTHESIS = True
except ImportError:
    _HAS_HYPOTHESIS = False

from auto_router_pool import extra_catalogs as extra

PRICE = {
    "litellm_provider": "xai", "mode": "chat",
    "input_cost_per_token": 2e-6, "output_cost_per_token": 6e-6,
    "max_input_tokens": 500000, "max_output_tokens": 500000,
}
PRICES = {"xai/grok-4.6": PRICE, "grok-4-6": {**PRICE, "mode": "embedding"}}
CATALOG = {"data": [
    {"id": name, "owned_by": "cursor"} for name in (
        "cursor-grok-4.6", "cursor-grok-4.6-high", "cursor-grok-4.6-fast",
        "cursor-composer-2.5", "grok4.6",
    )
]}


class FakeClient:
    def __init__(self, info=None):
        self.calls = []
        self.info = info or []

    def get(self, path, timeout=None):
        self.calls.append(("GET", path))
        if path == "/model/info":
            return {"data": self.info}
        return {"items": [{"id": "cloud-a"}]}

    def post(self, path, body, timeout=None) -> dict:
        self.calls.append(("POST", path, body))
        return {"model_id": "new-id"}

    def patch(self, path, body):
        self.calls.append(("PATCH", path, body))
        return {}


class CursorStoredCredentialTest(unittest.TestCase):
    """A bridge key file cannot replace LiteLLM's credential authority."""

    def test_missing_credential_refuses_before_authenticated_discovery(self):
        with tempfile.TemporaryDirectory() as home, \
                mock.patch("auto_router_pool.stored_credentials.discover_model_ids") as discover:
            result = extra.sync_cursor_chat(FakeClient(), Path(home), [])
        self.assertEqual(result, {"skipped": "credential_missing_or_ambiguous"})
        discover.assert_not_called()

    def test_stored_credential_discovers_without_reading_a_key_file(self):
        gateway = mock.Mock()
        gateway.get.return_value = {"credentials": [{"credential_name": extra.CURSOR_CREDENTIAL}]}
        with tempfile.TemporaryDirectory() as home, \
                mock.patch("auto_router_pool.stored_credentials.discover_model_ids", return_value=["grok-4.6"]) as discover, \
                mock.patch.object(extra, "litellm_container", return_value="gateway"), \
                mock.patch.object(extra, "request", return_value=PRICES) as public_fetch, \
                mock.patch.dict(os.environ, {"CURSOR_BRIDGE_BASE": "http://host.docker.internal:8319"}):
            result = extra.sync_cursor_chat(gateway, Path(home), [])
        self.assertEqual(result["discovered"], 1)
        discover.assert_called_once_with(extra.CURSOR_CREDENTIAL, "http://host.docker.internal:8319", container="gateway")
        public_fetch.assert_called_once_with(extra.PRICE_URL)
        gateway.post.assert_not_called()
        gateway.patch.assert_not_called()


class CursorMatchTest(unittest.TestCase):
    def test_aliases_and_unpriced_models_are_audited_not_registered(self):
        approved, audit = extra.cursor_matches(CATALOG, PRICES)
        self.assertEqual([match["public"] for match in approved], ["grok-4.6"])
        self.assertEqual(len(audit), 4)
        body = extra.cursor_payload(approved[0], PRICES)
        self.assertEqual(body["model_name"], "grok-4.6")
        self.assertEqual(body["litellm_params"]["model"], "xai/cursor-grok-4.6")
        self.assertEqual(body["litellm_params"]["api_base"], extra.CURSOR_BRIDGE + "/v1")
        self.assertEqual(body["model_info"]["cursor_chat_sync"], extra.CURSOR_OWNER)
        self.assertEqual(body["model_info"]["max_input_tokens"], 500000)

    def test_a_retired_name_is_rejected(self):
        approved, audit = extra.cursor_matches(
            {"data": [{"id": "cursor-grok-4.6"}]}, PRICES, retired={"grok-4.6"}
        )
        self.assertEqual(approved, [])
        self.assertEqual(audit[0]["reason"], "retired non-current commercial model")

    def test_a_zero_price_is_not_a_verified_rate(self):
        approved, _ = extra.cursor_matches(
            {"data": [{"id": "cursor-grok-4.6"}]},
            {"xai/grok-4.6": {**PRICE, "input_cost_per_token": 0}},
        )
        self.assertEqual(approved, [])

    def test_family_strips_only_known_variant_suffixes(self):
        self.assertEqual(
            extra.cursor_family("cursor-grok-4.6-thinking-extra-high-fast"),
            ("grok-4.6", True),
        )
        self.assertEqual(extra.cursor_family("gpt-5.5-high-low")[0], "gpt-5.5-high")


class CursorReconcileTest(unittest.TestCase):
    def setUp(self):
        self.approved, _ = extra.cursor_matches(CATALOG, PRICES)
        self.match = self.approved[0]
        self.ident = extra.cursor_identity(self.match)

    def api(self, calls, registry, state):
        def call(path, body=None, method=None):
            calls.append((path, method))
            if path == "/model/new":
                self.assertTrue(state["deployments"][self.ident].get("pending"))
                row = json.loads(json.dumps(body))
                row["model_info"]["id"] = "server-uuid"
                registry.append(row)
                return row
            registry[0] = json.loads(json.dumps(body))
            return registry[0]
        return call

    def test_create_then_unchanged(self):
        registry, calls, saves = [], [], []
        state = {"owner": extra.CURSOR_OWNER, "deployments": {}}
        api = self.api(calls, registry, state)
        result = extra.cursor_reconcile(
            self.approved, PRICES, registry, state, api, saves.append
        )
        self.assertEqual(result["created"], 1)
        self.assertEqual(state["deployments"][self.ident]["id"], "server-uuid")
        again = extra.cursor_reconcile(
            self.approved, PRICES, registry, state, api, saves.append
        )
        self.assertEqual(again["unchanged"], 1)
        self.assertEqual(len(calls), 1)

    def test_a_drifted_owned_row_is_updated_not_duplicated(self):
        # The wire moved, so matching on it made the owned row look like a
        # stranger and the reconcile registered the same route again each tick.
        body = extra.cursor_payload(self.match, PRICES)
        row = json.loads(json.dumps(body))
        row["model_info"]["id"] = "owned-1"
        row["litellm_params"]["model"] = "openai/renamed-upstream"
        registry = [row]
        state = {"owner": extra.CURSOR_OWNER, "deployments": {self.ident: {"id": "owned-1"}}}

        def api(path, body=None, method=None):
            registry[0] = json.loads(json.dumps(body))
            return registry[0]

        result = extra.cursor_reconcile(
            self.approved, PRICES, registry, state, api, lambda *a: None
        )
        self.assertEqual(result["created"], 0)
        self.assertEqual(result["updated"], 1)
        self.assertEqual(len(registry), 1)

    def test_leftover_duplicates_are_reported_not_fatal(self):
        body = extra.cursor_payload(self.match, PRICES)
        registry = []
        for index in range(3):
            row = json.loads(json.dumps(body))
            row["model_info"]["id"] = f"dup-{index}"
            registry.append(row)

        def api(path, body=None, method=None):
            registry[0] = json.loads(json.dumps(body))
            return registry[0]

        result = extra.cursor_reconcile(
            self.approved, PRICES, registry,
            {"owner": extra.CURSOR_OWNER, "deployments": {}}, api, lambda *a: None,
        )
        self.assertEqual(result["created"], 0)
        self.assertEqual(result["duplicates_kept"], 2)

    def test_the_ceiling_counts_the_bridge_family_not_the_whole_registry(self):
        noise = [
            {"model_name": f"other-{index}",
             "litellm_params": {"litellm_credential_name": "elsewhere"},
             "model_info": {}}
            for index in range(extra.CURSOR_MAX + 5)
        ]

        def api(path, body=None, method=None):
            return {"model_id": "new-id"}

        result = extra.cursor_reconcile(
            self.approved, PRICES, noise,
            {"owner": extra.CURSOR_OWNER, "deployments": {}}, api, lambda *a: None,
        )
        self.assertEqual(result["created"], 1)

    def test_a_manual_route_is_never_adopted(self):
        body = extra.cursor_payload(self.match, PRICES)
        row = json.loads(json.dumps(body))
        row["model_info"]["id"] = "manual"
        row["model_info"].pop("cursor_chat_sync")
        result = extra.cursor_reconcile(
            self.approved, PRICES, [row], {"deployments": {}}, lambda *a: {}, lambda *a: None
        )
        self.assertEqual(result["manual_preserved"], 1)


class AnthropicCeilingTest(unittest.TestCase):
    def test_the_ceiling_ignores_unrelated_models(self):
        models = [{
            "id": "claude-alpha", "lifecycle": "active",
            "max_input_tokens": 200000, "max_tokens": 64000,
        }]
        noise = [
            {"model_name": f"other-{index}",
             "litellm_params": {"litellm_credential_name": "elsewhere"},
             "model_info": {}}
            for index in range(extra.ANTHROPIC_MAX + 5)
        ]
        planned = extra.plan_anthropic(models, noise, {}, set())
        self.assertEqual([action for action, _ in planned], ["create"])


class CLIProxyConfiguredRouteTest(unittest.TestCase):
    def setUp(self):
        # The published name and its upstreams are operator configuration, so the
        # test supplies them the way an operator's environment would.
        patcher = mock.patch.multiple(
            extra,
            CLIPROXY_PUBLIC_MODEL="public-model",
            CLIPROXY_UPSTREAM_MODELS=("vendor/public-model", "vendor/public-model-high"),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_proxy_discovery_requires_the_stored_litellm_key_and_local_transport(self):
        for base in ("https://proxy.example", "http://user:pass@127.0.0.1:8317",
                     "http://127.0.0.1:8317?token=x", "http://192.168.68.3:8317"):
            with self.subTest(base=base), self.assertRaisesRegex(ValueError, "CLIProxyAPI"):
                extra.proxy_models(base)

    def test_versioned_serving_bases_use_the_canonical_discovery_path(self):
        """The embedded authenticated script must not append a second version."""
        from contextlib import redirect_stdout
        from io import BytesIO, StringIO
        from types import ModuleType, SimpleNamespace

        psycopg = ModuleType("psycopg")
        connect = mock.MagicMock()
        connect.return_value.__enter__.return_value.execute.return_value.fetchall.return_value = [
            ({"api_key": "fixture-secret"},),
        ]
        setattr(psycopg, "connect", connect)
        nacl = ModuleType("nacl")
        secret = ModuleType("nacl.secret")
        setattr(secret, "SecretBox", lambda _: SimpleNamespace(
            decrypt=mock.Mock(side_effect=ValueError("plaintext fixture"))))
        setattr(nacl, "secret", secret)
        for suffix in ("", "/v1", "/v1beta"):
            with self.subTest(suffix=suffix):
                opener = mock.Mock()
                opener.open.return_value = BytesIO(json.dumps({"data": [
                    {"id": "model", "mode": "image_generation", "api_key": "fixture-secret"},
                    {"id": "unknown", "mode": "untrusted-secret"},
                ]}).encode())
                out = StringIO()
                with mock.patch.dict("sys.modules", {"psycopg": psycopg, "nacl": nacl, "nacl.secret": secret}), \
                        mock.patch.dict(os.environ, {"TARGET_CREDENTIAL_NAME": "fixture",
                            "DATABASE_URL": "postgresql://localhost/fixture", "LITELLM_SALT_KEY": "fixture-salt",
                            "CLIPROXY_BASE": "http://host.docker.internal:8317" + suffix}), \
                        mock.patch("urllib.request.build_opener", return_value=opener), redirect_stdout(out):
                    exec(compile(extra.CLIPROXY_DISCOVERY, "proxy-discovery", "exec"), {})
                self.assertEqual(opener.open.call_args.args[0].full_url,
                                 "http://host.docker.internal:8317/v1/models")
                self.assertEqual(json.loads(out.getvalue()), [
                    {"id": "model", "mode": "image_generation"}, {"id": "unknown"},
                ])
                self.assertNotIn("fixture-secret", out.getvalue())
                self.assertNotIn("untrusted-secret", out.getvalue())

    def test_card_discovery_keeps_operation_while_legacy_callers_receive_ids(self):
        """Only full catalogue reconciliation opts into sanitized operation cards."""
        cards = [{"id": "model", "mode": "image_generation"}, {"id": "unknown"}]
        response = subprocess.CompletedProcess([], 0, json.dumps(cards), "")
        with mock.patch.object(extra.subprocess, "run", return_value=response):
            self.assertEqual(extra.proxy_models("http://127.0.0.1:8317"), ["model", "unknown"])
            self.assertEqual(extra.proxy_models("http://127.0.0.1:8317", include_cards=True), cards)

    def test_card_discovery_rejects_unapproved_fields_at_the_process_boundary(self):
        """A malformed container response cannot export arbitrary provider metadata."""
        for card in ({"id": "model", "api_key": "fixture-secret"},
                     {"id": "model", "mode": "not-an-operation"}, {"id": 1}, {"mode": "chat"}):
            with self.subTest(card=card), mock.patch.object(extra.subprocess, "run", return_value=
                    subprocess.CompletedProcess([], 0, json.dumps([card]), "")), \
                    self.assertRaisesRegex(ValueError, "malformed"):
                extra.proxy_models("http://127.0.0.1:8317", include_cards=True)

    def test_the_preferred_upstream_is_chosen(self):
        self.assertEqual(
            extra.choose_cliproxy_upstream(["other", "vendor/public-model-high"]),
            "vendor/public-model-high",
        )
        self.assertIsNone(extra.choose_cliproxy_upstream(["other"]))

    def test_a_tail_banned_upstream_yields_to_the_advertised_alternative(self):
        # The planner refuses an upstream banned by its public tail, not
        # only by exact id. The chooser must apply the same matcher, or it
        # hands the planner a banned upstream and the route plans nothing
        # despite an advertised unbanned alternative.
        upstreams = ["vendor/public-model", "vendor/other-model"]
        for banned in ({"vendor/public-model"}, {"public-model"}):
            with self.subTest(banned=banned):
                self.assertEqual(
                    extra.choose_cliproxy_upstream(upstreams, upstreams, banned=banned),
                    "vendor/other-model",
                )
        # A routing suffix is not an identity: banning the stripped form
        # does not ban the suffixed upstream, banning its tail does.
        suffixed = ["vendor/model-openrouter", "vendor/other-model"]
        self.assertEqual(
            extra.choose_cliproxy_upstream(suffixed, suffixed, banned={"model"}),
            "vendor/model-openrouter",
        )
        self.assertEqual(
            extra.choose_cliproxy_upstream(
                suffixed, suffixed, banned={"model-openrouter"}),
            "vendor/other-model",
        )
        # A neighbour whose tail merely extends the banned name is not banned.
        neighbour = ["vendor/public-model-extra", "vendor/other-model"]
        self.assertEqual(
            extra.choose_cliproxy_upstream(
                neighbour, neighbour, banned={"public-model"}),
            "vendor/public-model-extra",
        )
        self.assertIsNone(extra.choose_cliproxy_upstream(
            upstreams, upstreams, banned={"public-model", "other-model"}))

    def test_plan_refuses_unconfigured_provider_and_transport(self):
        credentials = [{"credential_name": extra.CLIPROXY_CREDENTIAL}]
        self.assertEqual(
            extra.plan_cliproxy_route(
                [], "vendor/public-model", credentials=credentials,
                api_base="http://127.0.0.1:8317",
            ),
            (extra.CLIPROXY_CREDENTIAL_UNAVAILABLE, None),
        )
        self.assertEqual(
            extra.plan_cliproxy_route(
                [], "vendor/public-model",
                credentials=[{"credential_name": extra.CLIPROXY_CREDENTIAL,
                              "credential_values": {"provider": "openai"}}],
            ),
            (extra.CLIPROXY_TRANSPORT_UNAVAILABLE, None),
        )

    def test_plan_accepts_host_gateway_transport_from_litellm_container(self):
        action, body = extra.plan_cliproxy_route(
            [], "vendor/public-model", api_base="http://host.docker.internal:8317",
            credentials=[{
                "credential_name": extra.CLIPROXY_CREDENTIAL,
                "credential_values": {"provider": "openai"},
            }],
        )
        self.assertEqual(action, "create")
        self.assertEqual(
            body["litellm_params"]["api_base"],
            "http://host.docker.internal:8317/v1",
        )

    def test_plan_rejects_a_nontrusted_container_transport(self):
        with self.assertRaisesRegex(ValueError, "trusted local transport"):
            extra.plan_cliproxy_route(
                [], "vendor/public-model", api_base="http://192.168.68.3:8317",
                credentials=[{
                    "credential_name": extra.CLIPROXY_CREDENTIAL,
                    "credential_values": {"provider": "openai"},
                }],
            )

    def test_plan_creates_with_sibling_metadata(self):
        rows = [{"model_name": "public-model", "litellm_params": {"order": 2},
                 "model_info": {"supports_reasoning": True, "id": "sibling",
                                "max_input_tokens": 400000,
                                "max_output_tokens": 128000}}]
        action, body = extra.plan_cliproxy_route(
            rows, "vendor/public-model-high", api_base="http://127.0.0.1:8317",
            credentials=[{"credential_name": extra.CLIPROXY_CREDENTIAL,
                          "credential_values": {"provider": "gemini"}}],
        )
        self.assertEqual(action, "create")
        self.assertIsNotNone(body)
        self.assertEqual(body["litellm_params"]["order"], 1)
        self.assertEqual(body["litellm_params"]["model"], "gemini/vendor/public-model-high")
        self.assertTrue(body["model_info"]["supports_reasoning"])
        self.assertEqual(body["model_info"]["max_input_tokens"], 400000)
        self.assertEqual(body["model_info"]["max_output_tokens"], 128000)

    def test_legacy_model_specific_owner_is_adopted_under_generic_marker(self):
        row = {
            "model_name": "public-model",
            "litellm_params": {
                "model": "gemini/vendor/public-model",
                "custom_llm_provider": "gemini",
                "api_base": "http://127.0.0.1:8317/v1beta",
                "litellm_credential_name": "cliproxyapi-shared",
                "order": 1,
            },
            "model_info": {
                "id": "deployment-1",
                "mode": "chat",
                "cliproxy_argon_sync": "cliproxy-argon-sync-v1",
            },
        }
        action, body = extra.plan_cliproxy_route(
            [row], "vendor/public-model-high", api_base="http://127.0.0.1:8317",
            credentials=[{
                "credential_name": extra.CLIPROXY_CREDENTIAL,
                "credential_values": {"provider": "gemini"},
            }],
        )
        self.assertEqual(action, "update")
        self.assertIsNotNone(body)
        self.assertEqual(body["model_info"]["id"], "deployment-1")
        self.assertEqual(body["model_info"]["cliproxy_route_sync"], extra.CLIPROXY_ROUTE_OWNER)

    def test_an_absent_upstream_plans_nothing(self):
        self.assertEqual(
            extra.plan_cliproxy_route(
                [], None, credentials=[{"credential_name": extra.CLIPROXY_CREDENTIAL}],
            ),
            ("absent", None),
        )

    def test_plan_refuses_a_missing_or_ambiguous_saved_model_credential(self):
        for credentials in ([], [{"credential_name": "different-name"}], [
            {"credential_name": extra.CLIPROXY_CREDENTIAL},
            {"credential_name": extra.CLIPROXY_CREDENTIAL},
        ]):
            with self.subTest(credentials=len(credentials)):
                action, body = extra.plan_cliproxy_route(
                    [], "vendor/public-model", credentials=credentials,
                    api_base="http://127.0.0.1:8317",
                )
                self.assertEqual(action, extra.CLIPROXY_CREDENTIAL_UNAVAILABLE)
                self.assertIsNone(body)

    def test_owned_marker_on_another_credential_is_not_modified(self):
        foreign = {
            "model_name": "public-model",
            "litellm_params": {"litellm_credential_name": "operator-key", "order": 1},
            "model_info": {"id": "foreign", "cliproxy_route_sync": extra.CLIPROXY_ROUTE_OWNER},
        }
        with self.assertRaisesRegex(ValueError, "credential"):
            extra.plan_cliproxy_route(
                [foreign], "vendor/public-model", api_base="http://host.docker.internal:8317",
                credentials=[{"credential_name": extra.CLIPROXY_CREDENTIAL,
                              "credential_values": {"provider": "openai"}}],
            )

    def test_private_owned_endpoint_is_not_rewritten_to_docker_host(self):
        row = {"litellm_params": {"api_base": "http://10.20.30.40:8317/v1",
                                  "custom_llm_provider": "openai"}}
        self.assertIsNone(extra._cliproxy_base_from_owned_route(row))

    def test_plan_preserves_existing_blocks_and_operator_metadata(self):
        credentials = [{"credential_name": extra.CLIPROXY_CREDENTIAL,
                        "credential_values": {"provider": "openai"}}]
        _, row = extra.plan_cliproxy_route(
            [], "vendor/public-model", api_base="http://host.docker.internal:8317",
            credentials=credentials,
        )
        assert row is not None
        row["model_info"].update({"id": "owned", "blocked": True,
                                  "operator_note": "do not lift"})
        action, body = extra.plan_cliproxy_route(
            [row], "vendor/public-model", api_base="http://host.docker.internal:8317",
            credentials=credentials,
        )
        self.assertEqual(action, "unchanged")
        assert body is not None
        self.assertTrue(body["model_info"]["blocked"])
        self.assertEqual(body["model_info"]["operator_note"], "do not lift")

    def test_plan_uses_saved_credential_id_and_proxy_openai_compatibility(self):
        action, body = extra.plan_cliproxy_route(
            [], "vendor/public-model", api_base="http://127.0.0.1:8317",
            credentials=[{
                "credential_name": extra.CLIPROXY_CREDENTIAL,
                "credential_values": {"provider": "openai"},
            }],
        )
        self.assertEqual(action, "create")
        self.assertEqual(body["litellm_params"]["litellm_credential_name"],
                         extra.CLIPROXY_CREDENTIAL)
        self.assertEqual(body["litellm_params"]["model"], "openai/vendor/public-model")
        self.assertEqual(body["litellm_params"]["custom_llm_provider"], "openai")
        self.assertEqual(body["litellm_params"]["api_base"],
                         "http://127.0.0.1:8317/v1")
        self.assertEqual(body["model_info"]["litellm_provider"], "openai")

    def test_cli_proxy_credential_is_never_taken_over_by_generic_discovery(self):
        credentials = [{
            "credential_name": extra.CLIPROXY_CREDENTIAL,
            "credential_values": {"custom_llm_provider": "openai"},
        }]
        self.assertEqual(
            extra.unused_credential_names(credentials, []), []
        )

    def test_sync_recovers_transport_from_unique_owned_route(self):
        class CredentialClient:
            def get(self, path):
                if path != "/credentials":
                    raise AssertionError(path)
                return {"credentials": [{
                    "credential_name": extra.CLIPROXY_CREDENTIAL,
                    "credential_values": {"api_key": "[redacted]"},
                }]}

        row = {
            "model_name": "public-model",
            "litellm_params": {
                "litellm_credential_name": extra.CLIPROXY_CREDENTIAL,
                "custom_llm_provider": "gemini",
                "api_base": "http://host.docker.internal:8317/v1beta",
            },
            "model_info": {
                "id": "owned-route",
                "cliproxy_argon_sync": "cliproxy-argon-sync-v1",
            },
        }
        with tempfile.TemporaryDirectory() as home, mock.patch.multiple(
            extra,
            CLIPROXY_PUBLIC_MODEL="public-model",
            CLIPROXY_UPSTREAM_MODELS=("vendor/public-model",),
            CLIPROXY_PROVIDER="",
            CLIPROXY_BASE="",
        ), mock.patch.object(
            extra, "proxy_models", return_value=["vendor/public-model"]
        ) as discovery, mock.patch.object(
            extra, "litellm_container", return_value="litellm-test"
        ):
            report = extra.sync_cliproxy_route(CredentialClient(), Path(home), [row])

        self.assertEqual(report["action"], "update")
        discovery.assert_called_once_with(
            "http://host.docker.internal:8317", container="litellm-test"
        )

    def test_sync_refuses_missing_or_ambiguous_saved_credentials_without_registering(self):
        class CredentialClient:
            def __init__(self, credentials):
                self.credentials = credentials
                self.posts = []

            def get(self, path):
                if path != "/credentials":
                    raise AssertionError(path)
                return {"credentials": self.credentials}

            def post(self, path, body):
                self.posts.append((path, body))
                return {"model_id": "unexpected"}

        credentials = [
            [],
            [
                {"credential_name": extra.CLIPROXY_CREDENTIAL},
                {"credential_name": extra.CLIPROXY_CREDENTIAL},
            ],
        ]
        with tempfile.TemporaryDirectory() as home, mock.patch.multiple(
            extra,
            CLIPROXY_PUBLIC_MODEL="public-model",
            CLIPROXY_UPSTREAM_MODELS=("vendor/public-model",),
            CLIPROXY_PROVIDER="openai",
            CLIPROXY_BASE="http://127.0.0.1:8317",
        ), mock.patch.object(
            extra, "proxy_models", return_value=["vendor/public-model"]
        ) as discovery, mock.patch.object(
            extra, "litellm_container", return_value="litellm-test"
        ):
            for entries in credentials:
                client = CredentialClient(entries)
                report = extra.sync_cliproxy_route(client, Path(home), [], apply=True)
                self.assertEqual(report["skipped"], "credential_missing_or_ambiguous")
                self.assertEqual(client.posts, [])
            discovery.assert_not_called()

    def test_sync_does_not_record_success_without_exact_deployment_readback(self):
        credentials = [{"credential_name": extra.CLIPROXY_CREDENTIAL,
                        "credential_values": {"provider": "openai"}}]
        for response in ({"error_status": 503}, {"data": []}, {"data": [{
            "model_name": "public-model", "litellm_params": {},
            "model_info": {"id": "different-id"},
        }]}):
            with self.subTest(response=response), tempfile.TemporaryDirectory() as home, \
                    mock.patch.multiple(extra, CLIPROXY_PROVIDER="openai",
                                        CLIPROXY_BASE="http://host.docker.internal:8317"), \
                    mock.patch.object(extra, "proxy_models", return_value=["vendor/public-model"]), \
                    mock.patch.object(extra, "litellm_container", return_value="litellm-test"):
                client = mock.Mock()
                client.get.side_effect = [{"credentials": credentials}, response]
                client.post.return_value = {"model_id": "created-id"}
                report = extra.sync_cliproxy_route(client, Path(home), [], apply=True)
                self.assertFalse(report["verified"])
                self.assertEqual(report["error"], "deployment_readback_mismatch")
                self.assertFalse((Path(home) / "cliproxy-route-sync-state.json").exists())
                saved = json.loads((Path(home) / "cliproxy-route-sync-report.json").read_text())
                self.assertEqual(saved["deployment_id"], "created-id")
                self.assertFalse(saved["verified"])
                client.post.assert_called_once()

    def test_runtime_environment_settings_are_used_after_module_import(self):
        class CredentialClient:
            def get(self, path):
                if path != "/credentials":
                    raise AssertionError(path)
                return {"credentials": [{
                    "credential_name": extra.CLIPROXY_CREDENTIAL,
                    "credential_values": {"provider": "openai"},
                }]}

        with tempfile.TemporaryDirectory() as home, mock.patch.dict(
            "os.environ", {
                "CLIPROXY_PUBLIC_MODEL": "runtime-public",
                "CLIPROXY_UPSTREAM_MODELS": "vendor/runtime-model",
                "CLIPROXY_PROVIDER": "openai",
                "CLIPROXY_BASE": "http://host.docker.internal:8317",
            }, clear=False,
        ), mock.patch.object(extra, "CLIPROXY_PUBLIC_MODEL", ""), \
                mock.patch.object(extra, "CLIPROXY_UPSTREAM_MODELS", ()), \
                mock.patch.object(extra, "CLIPROXY_PROVIDER", ""), \
                mock.patch.object(extra, "CLIPROXY_BASE", ""), \
                mock.patch.object(extra, "proxy_models", return_value=["vendor/runtime-model"]) as discovery, \
                mock.patch.object(extra, "litellm_container", return_value="litellm-test"):
            report = extra.sync_cliproxy_route(CredentialClient(), Path(home), [])

        self.assertEqual(report["action"], "create")
        self.assertEqual(report["public_model"], "runtime-public")
        discovery.assert_called_once_with(
            "http://host.docker.internal:8317", container="litellm-test"
        )

    def test_sync_registers_with_saved_litellm_credential(self):
        class CredentialClient:
            def __init__(self):
                self.posts = []

            def get(self, path):
                if path == "/model/info":
                    body = self.posts[-1][1]
                    return {"data": [{**body, "model_info": {
                        **body["model_info"], "id": "deployment-1",
                    }}]}
                if path != "/credentials":
                    raise AssertionError(path)
                return {"credentials": [{
                    "credential_name": extra.CLIPROXY_CREDENTIAL,
                    "credential_values": {"provider": "openai"},
                }]}

            def post(self, path, body):
                self.posts.append((path, body))
                return {"model_id": "deployment-1"}

        client = CredentialClient()
        with tempfile.TemporaryDirectory() as home, mock.patch.multiple(
            extra,
            CLIPROXY_PUBLIC_MODEL="public-model",
            CLIPROXY_UPSTREAM_MODELS=("vendor/public-model",),
            CLIPROXY_PROVIDER="openai",
            CLIPROXY_BASE="http://127.0.0.1:8317",
        ), mock.patch.object(extra, "proxy_models", return_value=["vendor/public-model"]):
            report = extra.sync_cliproxy_route(client, Path(home), [], apply=True)

        self.assertEqual(report["action"], "create")
        self.assertTrue(report["verified"])
        self.assertEqual(client.posts[0][0], "/model/new")
        payload = client.posts[0][1]
        self.assertEqual(payload["litellm_params"]["litellm_credential_name"],
                         extra.CLIPROXY_CREDENTIAL)
        self.assertEqual(payload["litellm_params"]["model"], "openai/vendor/public-model")
        self.assertEqual(payload["litellm_params"]["custom_llm_provider"], "openai")
        self.assertEqual(payload["litellm_params"]["api_base"],
                         "http://127.0.0.1:8317/v1")
        self.assertFalse(any(
            key in payload["litellm_params"] for key in ("api_key", "headers", "extra_headers")
        ))


class AnthropicTest(unittest.TestCase):
    MODELS = [{
        "id": "claude-x", "lifecycle": "active",
        "max_input_tokens": 500000, "max_tokens": 100000,
    }]

    def test_an_active_model_is_created_on_the_official_route(self):
        planned = extra.plan_anthropic(self.MODELS, [], {}, set())
        action, body = planned[0]
        self.assertEqual(action, "create")
        self.assertEqual(body["litellm_params"]["model"], "anthropic/claude-x")
        self.assertEqual(body["litellm_params"]["api_base"], extra.ANTHROPIC_API)
        self.assertEqual(body["model_info"]["max_output_tokens"], 100000)
        self.assertEqual(body["litellm_params"]["additional_drop_params"], ["prompt_cache_key"])

    def test_inactive_or_retired_models_are_skipped(self):
        models = [
            {**self.MODELS[0], "id": "claude-deprecated", "lifecycle": "deprecated"},
            self.MODELS[0],
        ]
        self.assertEqual(extra.plan_anthropic(models, [], {}, {"claude-x"}), [])

    def test_the_official_lifecycle_is_recorded_when_a_model_is_not_added(self):
        models = [
            {**self.MODELS[0]},
            {"id": "claude-old", "lifecycle": "deprecated",
             "deprecated_at": "2026-11-01T00:00:00Z"},
        ]
        with tempfile.TemporaryDirectory() as home, mock.patch.object(
            extra, "anthropic_catalog", return_value=models
        ):
            report = extra.sync_anthropic(FakeClient(), Path(home), [], {})
            self.assertEqual(report["planned"]["create"], 1)
            self.assertEqual(report["retirement_notices"]["recorded"], 1)
            ledger = json.loads(
                (Path(home) / "model-retirements.json").read_text()
            )
        self.assertEqual(ledger["models"]["claude-old"]["stage"], "deprecated")
        self.assertEqual(ledger["models"]["claude-old"]["source"], "anthropic")

    def test_a_manual_route_is_preserved(self):
        rows = [{"model_name": "claude-x",
                 "litellm_params": {"litellm_credential_name": extra.ANTHROPIC_CREDENTIAL},
                 "model_info": {}}]
        self.assertEqual(extra.plan_anthropic(self.MODELS, rows, {}, set()), [])


class CursorCloudTest(unittest.TestCase):
    def test_a_snapshot_is_written_with_added_and_removed(self):
        with tempfile.TemporaryDirectory() as home:
            home = Path(home)
            (home / "cursor-cloud-model-catalog.json").write_text(
                json.dumps({"items": [{"id": "old"}]})
            )
            result = extra.sync_cursor_cloud(FakeClient(), home)
            self.assertEqual(result["models"], 1)
            self.assertEqual(result["added"], ["cloud-a"])
            self.assertEqual(result["removed"], ["old"])
            self.assertTrue((home / "cursor-cloud-model-catalog.json").exists())


class SyncCursorCloudValidationTest(unittest.TestCase):
    """Malformed Cursor cloud catalogues are bounded error records, never raises."""

    def _snapshot(self, client, home=None):
        if home is not None:
            return extra.sync_cursor_cloud(client, home)
        with tempfile.TemporaryDirectory() as tmp:
            return extra.sync_cursor_cloud(client, Path(tmp))

    def test_payload_not_a_dict_never_raises(self):
        class Client:
            def get(self, path, timeout=None):
                return ["items", "here"]
        result = self._snapshot(Client())
        self.assertEqual(result, {"error": "invalid_cursor_cloud_catalog"})

    def test_missing_items_never_raises(self):
        class Client:
            def get(self, path, timeout=None):
                return {"other": 1}
        result = self._snapshot(Client())
        self.assertEqual(result, {"error": "invalid_cursor_cloud_catalog"})

    def test_items_is_none_never_raises(self):
        class Client:
            def get(self, path, timeout=None):
                return {"items": None}
        result = self._snapshot(Client())
        self.assertEqual(result, {"error": "invalid_cursor_cloud_catalog"})

    def test_items_is_a_string_never_raises(self):
        class Client:
            def get(self, path, timeout=None):
                return {"items": "cloud-a"}
        result = self._snapshot(Client())
        self.assertEqual(result, {"error": "invalid_cursor_cloud_catalog"})

    def test_non_dict_member_never_raises(self):
        class Client:
            def get(self, path, timeout=None):
                return {"items": [{"id": "cloud-a"}, "not-a-dict", 7]}
        result = self._snapshot(Client())
        self.assertEqual(result, {"error": "invalid_cursor_cloud_catalog_entries"})

    def test_member_without_id_never_raises(self):
        class Client:
            def get(self, path, timeout=None):
                return {"items": [{"name": "cloud-a"}]}
        result = self._snapshot(Client())
        self.assertEqual(result, {"error": "invalid_cursor_cloud_catalog_entries"})

    def test_duplicate_ids_never_raise(self):
        class Client:
            def get(self, path, timeout=None):
                return {"items": [{"id": "a"}, {"id": "a"}, {"id": "b"}]}
        result = self._snapshot(Client())
        self.assertEqual(result, {"error": "duplicate_cursor_cloud_model_ids"})

    def test_http_error_status_still_reported(self):
        class Client:
            def get(self, path, timeout=None):
                return {"error_status": 404}
        result = self._snapshot(Client())
        self.assertEqual(result, {"error": "http_404"})

    def test_valid_payload_still_snapshot(self):
        class Client:
            def get(self, path, timeout=None):
                return {"items": [{"id": "cloud-a"}, {"id": "cloud-b"}]}
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "cursor-cloud-model-catalog.json").write_text(
                json.dumps({"items": [{"id": "old"}]})
            )
            result = extra.sync_cursor_cloud(Client(), home)
        self.assertEqual(result["models"], 2)
        self.assertEqual(result["added"], ["cloud-a", "cloud-b"])
        self.assertEqual(result["removed"], ["old"])

    def test_corrupt_previous_snapshot_is_an_empty_snapshot(self):
        class Client:
            def get(self, path, timeout=None):
                return {"items": [{"id": "cloud-a"}]}
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "cursor-cloud-model-catalog.json").write_text("{not json")
            result = extra.sync_cursor_cloud(Client(), home)
        self.assertEqual(result["added"], ["cloud-a"])
        self.assertEqual(result["removed"], [])

    def test_a_non_utf8_previous_snapshot_is_an_empty_snapshot(self):
        # Undecodable bytes are corrupt content, like malformed JSON: the
        # function reports instead of raising UnicodeDecodeError.
        class Client:
            def get(self, path, timeout=None):
                return {"items": [{"id": "cloud-a"}]}
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "cursor-cloud-model-catalog.json").write_bytes(b"\xff\xfe\x00garbage")
            result = extra.sync_cursor_cloud(Client(), home)
        self.assertEqual(result["added"], ["cloud-a"])
        self.assertEqual(result["removed"], [])

    def test_a_non_ascii_snapshot_survives_a_non_utf8_default_encoding(self):
        # The snapshot is decoded as UTF-8, so it must also be written as
        # UTF-8 whatever the locale says; otherwise a valid baseline reads as
        # corrupt and every id is reported as added again.
        class Client:
            def get(self, path, timeout=None):
                return {"items": [{"id": "modèle-é"}]}
        real_fdopen = os.fdopen

        def latin1_default(fd, mode="r", *args, encoding=None, **kwargs):
            if "b" not in mode and encoding is None:
                encoding = "latin-1"
            return real_fdopen(fd, mode, *args, encoding=encoding, **kwargs)

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(extra.os, "fdopen", latin1_default):
            home = Path(tmp)
            first = extra.sync_cursor_cloud(Client(), home)
            second = extra.sync_cursor_cloud(Client(), home)
            raw = (home / "cursor-cloud-model-catalog.json").read_bytes()
        self.assertEqual(first["added"], ["modèle-é"])
        self.assertEqual(second["added"], [])
        self.assertEqual(second["removed"], [])
        self.assertIn("modèle-é".encode("utf-8"), raw)

    def test_unreadable_previous_snapshot_fails_closed_and_is_kept(self):
        # A transient read failure is not an empty baseline: reporting every id
        # as added and overwriting the file would erase the change history.
        class Client:
            def get(self, path, timeout=None):
                return {"items": [{"id": "cloud-a"}]}
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            path = home / "cursor-cloud-model-catalog.json"
            baseline = json.dumps({"items": [{"id": "old"}]})
            path.write_text(baseline)
            original = Path.read_bytes

            def unreadable(self, *args, **kwargs):
                if self == path:
                    raise PermissionError(13, "Permission denied")
                return original(self, *args, **kwargs)

            with mock.patch.object(Path, "read_bytes", unreadable):
                result = extra.sync_cursor_cloud(Client(), home)
            self.assertEqual(result, {"error": "cursor_cloud_snapshot_unreadable"})
            self.assertEqual(path.read_text(), baseline)

    def test_previous_items_not_a_list_is_ignored(self):
        class Client:
            def get(self, path, timeout=None):
                return {"items": [{"id": "cloud-a"}]}
        for value in (5, True, "x", {"id": "old"}):
            with self.subTest(items=value), tempfile.TemporaryDirectory() as tmp:
                home = Path(tmp)
                (home / "cursor-cloud-model-catalog.json").write_text(
                    json.dumps({"items": value})
                )
                result = extra.sync_cursor_cloud(Client(), home)
                self.assertEqual(result["added"], ["cloud-a"])
                self.assertEqual(result["removed"], [])

    def test_error_status_is_a_fixed_token_not_upstream_text(self):
        class Client:
            def get(self, path, timeout=None):
                return {"error_status": "Service Unavailable <script>"}
        self.assertEqual(self._snapshot(Client()), {"error": "http_error"})

    def test_previous_catalog_not_a_dict_is_ignored(self):
        class Client:
            def get(self, path, timeout=None):
                return {"items": [{"id": "cloud-a"}]}
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "cursor-cloud-model-catalog.json").write_text(json.dumps(["corrupt"]))
            result = extra.sync_cursor_cloud(Client(), home)
        self.assertEqual(result["added"], ["cloud-a"])
        self.assertEqual(result["removed"], [])


if _HAS_HYPOTHESIS:
    class SyncCursorCloudPropertyTest(unittest.TestCase):
        @settings(deadline=None)
        @given(payload=st.one_of(
            st.none(),
            st.text(),
            st.integers(),
            st.lists(st.integers()),
            st.dictionaries(st.text(), st.integers()),
            st.dictionaries(st.just("items"), st.none()),
            st.dictionaries(st.just("items"), st.text()),
            st.dictionaries(st.just("items"), st.lists(st.one_of(
                st.dictionaries(st.just("id"), st.text(min_size=1)),
                st.text(), st.integers(), st.none(),
            ))),
            st.dictionaries(st.just("items"), st.lists(
                st.dictionaries(st.just("id"), st.text(min_size=1)),
                min_size=1, max_size=4,
            ).filter(lambda items: len({i.get("id") for i in items if isinstance(i, dict)}) == len(items))),
            st.dictionaries(st.just("error_status"), st.integers()),
        ))
        def test_every_payload_shape_returns_a_record_never_raises(self, payload):
            class Client:
                def get(self, path, timeout=None):
                    return payload
            with tempfile.TemporaryDirectory() as tmp:
                result = extra.sync_cursor_cloud(Client(), Path(tmp))
            self.assertIsInstance(result, dict)
            # Either a bounded sanitized error record, or a successful snapshot record.
            self.assertTrue(
                "error" in result or "models" in result,
                f"unexpected sync result: {result!r}",
            )
else:
    @unittest.skip("hypothesis not installed")
    class SyncCursorCloudPropertyTest(unittest.TestCase):
        def test_every_payload_shape_returns_a_record_never_raises(self):
            pass


class LMStudioTest(unittest.TestCase):
    MODELS = [
        {
            "id": "google/gemma-4-e4b",
            "type": "vlm",
            "max_context_length": 131072,
            "capabilities": ["tool_use"],
        },
        {
            "id": "text-embedding-nomic-embed-text-v1.5",
            "type": "embeddings",
            "max_context_length": 2048,
        },
    ]

    def test_multiple_endpoints_are_parsed_from_one_credential_setting(self):
        with mock.patch.dict(os.environ, {"LMSTUDIO_CREDENTIAL": "lmstudio, macbook , lmstudio"}):
            self.assertEqual(extra.lmstudio_credentials(), ("lmstudio", "macbook"))

    def test_context_limit_caps_the_advertised_window(self):
        with mock.patch.dict(os.environ, {"LMSTUDIO_CONTEXT_LIMITS": "macbook=16384"}):
            planned = extra.plan_lmstudio(
                [{"id": "google/gemma-4-e4b", "type": "llm", "max_context_length": 131072}],
                [], "http://10.6.0.3:1234/v1", credential="macbook",
            )
        self.assertEqual(planned[0][1]["model_info"]["max_input_tokens"], 16384)
        self.assertLessEqual(planned[0][1]["model_info"]["max_output_tokens"], 16384)

    @staticmethod
    def owned(upstream, deployment, public=None):
        return {
            "model_name": public or upstream,
            "litellm_params": {
                "model": "lm_studio/" + upstream,
                "litellm_credential_name": extra.LMSTUDIO_CREDENTIAL,
                "order": 1,
            },
            "model_info": {
                "id": deployment, "lmstudio_sync": extra.LMSTUDIO_OWNER,
                "lmstudio_model_id": upstream, "mode": "chat",
            },
        }

    def test_a_model_missing_from_the_catalogue_is_deleted(self):
        planned = extra.plan_lmstudio(
            [{"id": "kept", "type": "llm"}],
            [self.owned("gone", "d1")], "http://example.test/v1",
        )
        deletes = [body for action, body in planned if action == "delete"]
        self.assertEqual(deletes, [{"model_name": "gone", "deployment": "d1",
                                     "reason": "not_listed"}])

    def test_an_invalid_model_is_deleted_and_never_registered(self):
        planned = extra.plan_lmstudio(
            [{"id": "stale", "type": "llm", "probe": "invalid"}],
            [self.owned("stale", "d1")], "http://example.test/v1",
        )
        self.assertEqual([(a, b.get("reason")) for a, b in planned],
                         [("delete", "invalid_model")])

    def test_an_unverified_model_keeps_its_owned_deployment(self):
        # A probe that could not decide leaves the registry as it is; deleting
        # on an unproven "invalid" is how a live embedding route disappeared.
        planned = extra.plan_lmstudio(
            [{"id": "bge-small", "probe": "unknown"}],
            [self.owned("bge-small", "d1")], "http://example.test/v1",
        )
        self.assertFalse(any(action == "delete" for action, _ in planned))

    def test_an_empty_catalogue_deletes_nothing(self):
        planned = extra.plan_lmstudio(
            [], [self.owned("gone", "d1")], "http://example.test/v1",
        )
        self.assertEqual(planned, [])

    def test_an_unowned_route_is_never_deleted(self):
        manual = self.owned("gone", "manual-1")
        manual["model_info"] = {"id": "manual-1", "mode": "chat"}
        planned = extra.plan_lmstudio(
            [{"id": "kept", "type": "llm"}],
            [manual], "http://example.test/v1",
        )
        self.assertFalse(any(action == "delete" for action, _ in planned))

    def test_offline_endpoint_does_not_hide_the_other_catalogue(self):
        with mock.patch.dict(os.environ, {"LMSTUDIO_CREDENTIAL": "local, laptop"}), \
                mock.patch.object(extra, "_sync_lmstudio", side_effect=[
                    {"created": 2}, RuntimeError("timed out"),
                ]):
            report = extra.sync_lmstudio(FakeClient(), Path("."), [])
        self.assertEqual(report["created"], 2)
        self.assertEqual(report["credentials"]["local"], {"created": 2})
        self.assertIn("timed out", report["credentials"]["laptop"]["error"])

    def test_plans_chat_vlm_and_embedding_models_with_zero_cost(self):
        planned = extra.plan_lmstudio(
            self.MODELS, [], "http://172.21.0.1:12340/v1"
        )
        self.assertEqual(len(planned), 2)
        a0, b0 = planned[0]
        self.assertEqual(a0, "create")
        self.assertEqual(b0["model_name"], "gemma-4-e4b")
        self.assertEqual(b0["litellm_params"]["model"], "lm_studio/google/gemma-4-e4b")
        self.assertEqual(b0["litellm_params"]["custom_llm_provider"], "lm_studio")
        self.assertEqual(b0["litellm_params"]["litellm_credential_name"], extra.LMSTUDIO_CREDENTIAL)
        self.assertEqual(b0["litellm_params"]["api_base"], "http://172.21.0.1:12340/v1")
        self.assertEqual(b0["model_info"]["mode"], "chat")
        self.assertEqual(b0["model_info"]["max_input_tokens"], 131072)
        self.assertEqual(b0["litellm_params"]["input_cost_per_token"], 0.0)
        self.assertEqual(b0["litellm_params"]["output_cost_per_token"], 0.0)
        self.assertTrue(b0["model_info"]["supports_vision"])
        self.assertTrue(b0["model_info"]["supports_function_calling"])

        a1, b1 = planned[1]
        self.assertEqual(a1, "create")
        self.assertEqual(b1["model_name"], "text-embedding-nomic-embed-text-v1.5")
        self.assertEqual(b1["model_info"]["mode"], "embedding")
        self.assertEqual(b1["model_info"]["max_input_tokens"], 2048)
        self.assertEqual(b1["litellm_params"]["input_cost_per_token"], 0.0)
        self.assertEqual(b1["litellm_params"]["output_cost_per_token"], 0.0)

    def test_an_embedding_model_listed_as_vlm_is_registered_as_embedding(self):
        # LM Studio reports embeddinggemma as a vlm; registering that as chat
        # made every chat probe a 400 and put an embedding model in the ladder.
        planned = extra.plan_lmstudio(
            [{
                "id": "embeddinggemma-2@4bit", "type": "vlm",
                "arch": "embedding_gemma2", "max_context_length": 262144,
            }],
            [], "http://172.21.0.1:12340/v1",
        )
        action, body = planned[0]
        self.assertEqual(action, "create")
        self.assertEqual(body["model_info"]["mode"], "embedding")
        self.assertNotIn("max_output_tokens", body["model_info"])
        self.assertNotIn("supports_vision", body["model_info"])

    def test_a_decision_engine_is_not_registered(self):
        planned = extra.plan_lmstudio(
            [{"id": "laya", "type": "decision"}], [], "http://example.test/v1"
        )
        self.assertEqual(planned, [])

    def test_the_serving_mode_comes_from_type_arch_and_id(self):
        self.assertEqual(
            extra.lmstudio_mode({"id": "x", "type": "vlm", "arch": "embedding_gemma2"}),
            "embedding",
        )
        self.assertEqual(extra.lmstudio_mode({"id": "x", "type": "llm"}), "chat")
        self.assertEqual(extra.lmstudio_mode({"id": "x", "type": "decision"}), "decisions")
        self.assertEqual(
            extra.lmstudio_mode({"id": "text-embedding-nomic", "type": "embeddings"}),
            "embedding",
        )
        self.assertIsNone(extra.lmstudio_mode({"id": "x"}))

    def test_colliding_tails_are_disambiguated_without_slash(self):
        models = [
            {"id": "org-a/shared-model", "type": "llm"},
            {"id": "org-b/shared-model", "type": "llm"},
        ]
        planned = extra.plan_lmstudio(models, [], "http://172.21.0.1:12340/v1")
        names = [body["model_name"] for _, body in planned]
        self.assertEqual(names, ["org-a-shared-model", "org-b-shared-model"])

    def test_discovery_timeout_preserves_other_provider_results(self):
        with tempfile.TemporaryDirectory() as home, mock.patch.multiple(
            extra, sync_cursor_cloud=mock.DEFAULT, sync_cursor_chat=mock.DEFAULT,
            sync_anthropic=mock.DEFAULT,
            litellm_container=mock.DEFAULT,
        ), mock.patch.object(
            extra.subprocess, "run", side_effect=subprocess.TimeoutExpired("docker", 60)
        ), mock.patch("auto_router_pool.cliproxy_catalog.sync", return_value={"actions": []}) as proxy:
            result = extra.sync_all(FakeClient(), Path(home), [])
        self.assertEqual(result["cliproxy_catalog"], {"actions": []})
        proxy.assert_called_once()
        self.assertNotIn("cliproxy_route", result)
        self.assertEqual(result["lmstudio"], {"error": "RuntimeError: LM Studio catalog discovery timed out"})

    def test_a_programming_error_in_one_syncer_is_not_swallowed(self):
        # A provider outage is reported per syncer; a failed assertion is a bug
        # in this code and must surface instead of becoming an error entry.
        with tempfile.TemporaryDirectory() as home, mock.patch.object(
            extra, "sync_cursor_cloud", side_effect=AssertionError("invariant"),
        ):
            with self.assertRaises(AssertionError):
                extra.sync_all(FakeClient(), Path(home), [])

    def test_transformed_names_avoid_registry_and_plan_collisions(self):
        models = [
            {"id": identifier, "type": "llm"}
            for identifier in ("a/b-c/m", "a-b/c/m", "a-b-c-m")
        ]
        existing = [{"model_name": "a-b-c-m", "litellm_params": {}, "model_info": {}}]
        planned = extra.plan_lmstudio(models, existing, "http://example.test/v1")
        names = {body["model_name"] for _, body in planned}
        self.assertEqual(len(names), 3)
        self.assertNotIn("a-b-c-m", {body["model_name"] for _, body in planned[:2]})
        self.assertTrue(all("/" not in name for name in names))
        self.assertFalse(any(name.endswith(("-2", "-3")) for name in names))

    def test_generated_lmstudio_names_never_gain_a_counter(self):
        # Property over many colliding upstream paths and pre-occupied names.
        # A trailing digit is allowed only when the upstream id itself ends in
        # that digit; the planner never invents -2/_1/#2.
        import re

        for count in range(2, 8):
            models = [
                {"id": "a" * offset + "/" + "b-c" * (count - offset) + "/m", "type": "llm"}
                for offset in range(1, count)
            ]
            occupied = [{"model_name": "m", "litellm_params": {}, "model_info": {}}]
            planned = extra.plan_lmstudio(models, occupied, "http://example.test/v1")
            names = [body["model_name"] for action, body in planned if action == "create"]
            self.assertEqual(len(names), len(set(names)))
            self.assertFalse(any(re.search(r"(?:-|_|#)[0-9]+$", name) for name in names), names)

    def test_owned_name_survives_catalog_changes_and_duplicates_fail_closed(self):
        api_base = "http://example.test/v1"
        models = [{"id": f"{org}/shared", "type": "llm"} for org in ("a", "b")]
        _, first = extra.plan_lmstudio(models[:1], [], api_base)[0]
        first["model_info"]["id"] = "existing"
        planned = extra.plan_lmstudio(models, [first], api_base)
        self.assertEqual([(action, body["model_name"]) for action, body in planned],
                         [("unchanged", "shared"), ("create", "b-shared")])
        duplicate = {**first, "model_name": "a-shared"}
        with self.assertRaisesRegex(ValueError, "ambiguous LM Studio route"):
            extra.plan_lmstudio(models, [first, duplicate], api_base)

    def test_planned_name_collision_reaches_the_report_without_applying(self):
        # Collision on every plausible public name: "x-y", then the escaped
        # upstream id, which is also occupied.
        occupied = [
            {"model_name": "y", "litellm_params": {"model": "lm_studio/other",
                 "litellm_credential_name": "local"}, "model_info": {"id": "d1"}},
            {"model_name": "x-y", "litellm_params": {}, "model_info": {"id": "d2", "lmstudio_sync": "lmstudio-sync-v1"}},
            {"model_name": "lmstudio-x_2f_y", "litellm_params": {}, "model_info": {"id": "d3"}},
        ]
        planned = extra.plan_lmstudio([{"id": "x/y", "type": "llm"}], occupied, "http://example.test/v1", credential="local")
        errors = [body for action, body in planned if action == "error"]
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["model_name"], "y")
        self.assertEqual(errors[0]["detail"], "lmstudio public identity collision for x/y")

        # The preview report must surface the refused model without applying.
        class Refusing(FakeClient):
            def post(self, path, body=None, timeout=None):
                self.calls.append(("POST", path))
                if path == "/model/create":
                    return {"error_status": 500}
                return {"ok": True}

        catalog = [{"id": "x/y", "type": "llm"}]
        with tempfile.TemporaryDirectory() as home, mock.patch.object(
            extra, "lmstudio_catalog", return_value=("http://example.test/v1", catalog)
        ):
            report = extra._sync_lmstudio(
                Refusing(), Path(home), occupied, None, False, "local",
            )
        self.assertEqual(len(report["failed"]), 1)
        self.assertEqual(report["failed"][0]["action"], "create")
        self.assertEqual(report["failed"][0]["model"], "y")
        self.assertEqual(report["failed"][0]["detail"], "lmstudio public identity collision for x/y")
        self.assertEqual([], report["deleted"])

        # Applying records it once, and runtime failures are not duplicated.
        with tempfile.TemporaryDirectory() as home, mock.patch.object(
            extra, "lmstudio_catalog", return_value=("http://example.test/v1", catalog)
        ):
            report = extra._sync_lmstudio(
                Refusing(), Path(home), occupied, None, True, "local",
            )
        self.assertEqual(len(report["failed"]), 1)
        self.assertEqual(report["failed"][0]["action"], "create")
        self.assertEqual(report["failed"][0]["model"], "y")
        self.assertEqual(report["failed"][0]["detail"], "lmstudio public identity collision for x/y")

    def test_model_type_takes_precedence_and_unknown_models_are_skipped(self):
        models = [
            {"id": "embed-chat", "type": "llm"},
            {"id": "embed-vision", "type": "vlm"},
            {"id": "no_name_hint", "type": "embedding"},
            {"id": "embed-fallback"},
            {"id": "bge-small"},
            {"id": "embed-unknown", "type": "other"},
        ]
        planned = extra.plan_lmstudio(models, [], "http://example.test/v1")
        self.assertEqual(
            {body["model_name"]: body["model_info"]["mode"] for _, body in planned},
            {"embed-chat": "chat", "embed-vision": "chat",
             "no_name_hint": "embedding", "embed-fallback": "embedding"},
        )

    def test_manual_route_is_preserved_and_owned_route_is_idempotent(self):
        manual_rows = [{
            "model_name": "gemma-4-e4b",
            "litellm_params": {"litellm_credential_name": extra.LMSTUDIO_CREDENTIAL},
            "model_info": {},
        }]
        planned = extra.plan_lmstudio([self.MODELS[0]], manual_rows, "http://172.21.0.1:12340/v1")
        self.assertEqual(planned, [])

        manual_rows[0]["model_name"] = "operator-alias"
        manual_rows[0]["litellm_params"]["model"] = "lm_studio/" + self.MODELS[0]["id"]
        self.assertEqual(extra.plan_lmstudio([self.MODELS[0]], manual_rows, "http://example.test/v1"), [])
        manual_rows[0]["model_name"] = "gemma-4-e4b"
        manual_rows[0]["litellm_params"]["model"] = "lm_studio/another/gemma-4-e4b"
        planned = extra.plan_lmstudio([self.MODELS[0]], manual_rows, "http://example.test/v1")
        self.assertEqual(planned[0][1]["model_name"], "google-gemma-4-e4b")

        created = extra.plan_lmstudio([self.MODELS[0]], [], "http://172.21.0.1:12340/v1")[0][1]
        existing = [{
            "model_name": created["model_name"],
            "litellm_params": dict(created["litellm_params"]),
            "model_info": {**created["model_info"], "id": "lm-dep-1"},
        }]
        replan = extra.plan_lmstudio([self.MODELS[0]], existing, "http://172.21.0.1:12340/v1")
        self.assertEqual(replan[0][0], "unchanged")

    def test_deletions_stay_with_the_credential_being_synced(self):
        api_base = "http://example.test/v1"
        models = [{"id": "org/keep", "type": "llm"}]
        _, created = extra.plan_lmstudio(
            models, [], api_base, credential="local"
        )[0]
        row = {
            "model_name": created["model_name"],
            "litellm_params": {
                **created["litellm_params"], "litellm_credential_name": "laptop",
            },
            "model_info": {**created["model_info"], "id": "laptop-dep"},
        }
        planned = extra.plan_lmstudio(models, [row], api_base, credential="local")
        self.assertFalse([body for action, body in planned if action == "delete"])
        planned = extra.plan_lmstudio(
            [{"id": "org/other", "type": "llm"}], [row], api_base, credential="laptop"
        )
        self.assertEqual([a for a, _ in planned if a == "delete"], ["delete"])

    def test_a_refused_delete_does_not_block_the_other_models(self):
        class Refusing(FakeClient):
            def post(self, path, body=None, timeout=None):
                self.calls.append(("POST", path))
                if path == "/model/delete":
                    return {"error_status": 500}
                return {"ok": True}

        planned = [
            ("delete", {"model_name": "stale", "deployment": "dep-1"}),
            ("create", {
                "model_name": "fresh",
                "litellm_params": {}, "model_info": {"mode": "chat"},
            }),
        ]
        with tempfile.TemporaryDirectory() as home, mock.patch.object(
            extra, "lmstudio_catalog", return_value=("http://example.test/v1", [])
        ), mock.patch.object(extra, "plan_lmstudio", return_value=planned):
            report = extra._sync_lmstudio(
                Refusing(), Path(home), [], None, True, "local"
            )
        self.assertEqual(report["created"], 1)
        self.assertEqual(report["deleted_count"], 0)
        self.assertEqual(report["failed"][0]["model"], "stale")

    def test_joins_existing_other_provider_group_with_next_order(self):
        existing = [{
            "model_name": "gemma-4-e4b",
            "litellm_params": {"order": 2, "litellm_credential_name": "OpenRouter"},
            "model_info": {"id": "or-1"},
        }]
        action, body = extra.plan_lmstudio([self.MODELS[0]], existing, "http://172.21.0.1:12340/v1")[0]
        self.assertEqual(action, "create")
        self.assertEqual(body["litellm_params"]["order"], 3)



class ContainerDiscoveryTest(unittest.TestCase):
    def test_embedded_discovery_refuses_redirects_and_keeps_direct_responses(self):
        vals = {"api_base": "https://catalog.example.test/v1", "api_key": "fixture-token",
                "custom_llm_provider": "lm_studio"}
        gemini = {"custom_llm_provider": "gemini"}
        scripts = (
            (extra.LMSTUDIO_DISCOVERY, [(vals,)]),
            (extra.CREDENTIAL_DISCOVERY, [("local", vals, {}), ("google", gemini, {})]),
        )

        for script, db_rows in scripts:
            with self.subTest(dedicated=len(db_rows) == 1):
                psycopg = types.SimpleNamespace()
                psycopg.connect = mock.MagicMock()
                psycopg.connect.return_value.__enter__.return_value.execute.return_value.fetchall.return_value = db_rows
                nacl = types.SimpleNamespace()
                nacl.secret = types.SimpleNamespace()
                nacl.secret.SecretBox = mock.Mock()
                nacl.secret.SecretBox.return_value.decrypt.side_effect = ValueError
                response_body = mock.Mock()
                def error(req):
                    return urllib.error.HTTPError(
                        req.full_url, 302, "redirect", Message(), response_body
                    )

                def open_request(req, **kwargs):
                    if req.full_url.endswith("/v1/models"):
                        return io.StringIO(json.dumps({"data": [
                            {"id": "embed-chat", "type": "llm",
                             "shutdown_date": "2026-04-15",
                             "replacement": "embed-chat-2"},
                            {"id": "vec", "type": "embeddings"},
                            {"id": "embed-auto"},
                        ]}))
                    raise error(req)

                def build_opener(handler):
                    self.assertIsNone(handler.redirect_request(
                        None, None, 302, "redirect", {}, "https://other.example.test/",
                    ))
                    return types.SimpleNamespace(open=open_request)

                stdout = io.StringIO()
                with mock.patch.dict(sys.modules, {"psycopg": psycopg, "nacl": nacl, "nacl.secret": nacl.secret}), mock.patch.dict(
                    os.environ, {"DATABASE_URL": "postgresql://example.test/db",
                                 "LITELLM_SALT_KEY": "fixture",
                                 "TARGET_CREDENTIALS_JSON": '["local", "google"]'},
                ), mock.patch.object(extra.urllib.request, "build_opener", side_effect=build_opener), contextlib.redirect_stdout(stdout):
                    exec(script, {})
                response_body.read.assert_not_called()
                result = json.loads(stdout.getvalue())
                if len(db_rows) == 1:
                    self.assertEqual(len(result["models"]), 3)
                else:
                    self.assertEqual([item["mode"] for item in result[0]["models"]],
                                     ["chat", "embedding", "embedding"])
                    # A lifecycle field in the provider's own list is returned
                    # as a notice, whatever the provider is called.
                    self.assertEqual(result[0]["notices"], [{
                        "model": "embed-chat", "retires_at": "2026-04-15",
                        "replacement": "embed-chat-2",
                    }])
                    self.assertEqual(result[1]["error"], "http_302: gemini")


    def test_an_untyped_model_on_the_wrong_route_is_not_judged_dead(self):
        # The listing omits the type, so discovery probed the chat route and got
        # "not an LLM". That is a wrong guess about the route, not proof the id
        # is gone, and deleting on it would remove a live embedding deployment.
        vals = {"api_base": "https://catalog.example.test/v1", "api_key": "t",
                "custom_llm_provider": "lm_studio"}
        psycopg = types.SimpleNamespace()
        psycopg.connect = mock.MagicMock()
        psycopg.connect.return_value.__enter__.return_value.execute.return_value.fetchall.return_value = [(vals,)]
        nacl = types.SimpleNamespace()
        nacl.secret = types.SimpleNamespace()
        nacl.secret.SecretBox = mock.Mock()
        nacl.secret.SecretBox.return_value.decrypt.side_effect = ValueError
        class Body(io.BytesIO):
            # urllib closes the response on an HTTPError; a real body stays
            # readable, so this one ignores close().
            def close(self):
                pass

        body = Body(b'{"error": "Model bge-small is not an LLM"}')

        def open_request(req, **kwargs):
            if req.full_url.endswith("/v1/models"):
                return io.StringIO(json.dumps({"data": [{"id": "bge-small"}]}))
            raise urllib.error.HTTPError(req.full_url, 400, "bad request", Message(), body)

        def build_opener(handler):
            return types.SimpleNamespace(open=open_request)

        stdout = io.StringIO()
        with mock.patch.dict(sys.modules, {"psycopg": psycopg, "nacl": nacl, "nacl.secret": nacl.secret}), \
                mock.patch.dict(os.environ, {"DATABASE_URL": "postgresql://example.test/db",
                                             "LITELLM_SALT_KEY": "fixture"}), \
                mock.patch.object(extra.urllib.request, "build_opener", side_effect=build_opener), \
                contextlib.redirect_stdout(stdout):
            exec(extra.LMSTUDIO_DISCOVERY, {})
        result = json.loads(stdout.getvalue())
        self.assertEqual(result["models"][0]["probe"], "unknown")


class OpenRouterStealthTest(unittest.TestCase):
    PAYLOAD = {"data": [
        {
            "id": "stealth/tinsel-alpha", "name": "Tinsel Alpha",
            "description": "Small model for tool use.",
            "context_length": 131072,
            "top_provider": {"max_completion_tokens": 8192},
            "architecture": {"input_modalities": ["text", "image"]},
            "supported_parameters": ["tools", "temperature"],
            "pricing": {"prompt": "0", "completion": "0"},
            "expiration_date": "2026-12-20",
        },
        {
            "id": "stealth/old-alpha", "name": "Old Alpha",
            "expiration_date": "2026-12-01",
        },
        {
            "id": "openai/gpt-5", "name": "GPT-5",
            "supported_parameters": ["tools"],
        },
    ]}

    def owned(self, mid, identifier, **info):
        return {
            "model_name": mid.rsplit("/", 1)[-1],
            "litellm_params": {"model": "openrouter/" + mid},
            "model_info": {"id": identifier, "openrouter_stealth_id": mid, **info},
        }

    def test_stealth_metadata_update_reports_the_registered_name(self):
        existing = self.owned("stealth/tinsel-alpha", "dep-1")
        existing["model_name"] = "tinsel-alpha-openrouter"
        [(action, body)] = extra.plan_openrouter_stealth(
            self.PAYLOAD, [existing], today="2026-12-08",
        )
        self.assertEqual(action, "update")
        self.assertEqual(body["model_name"], existing["model_name"])
        self.assertEqual(body["model_info"]["id"], "dep-1")

    def test_stealth_collision_uses_upstream_identity_not_a_counter(self):
        import re

        payload = {"data": [
            {"id": f"stealth/test-{index}-alpha", "context_length": 131072}
            for index in range(2, 8)
        ]}
        existing = [
            {"model_name": f"test-{index}-alpha", "litellm_params": {
                "model": "openai/manual"}, "model_info": {"id": f"manual-{index}"}}
            for index in range(2, 8)
        ]
        planned = extra.plan_openrouter_stealth(payload, existing, today="2026-12-08")
        names = [body["model_name"] for action, body in planned if action == "create"]
        self.assertEqual(len(names), 6)
        self.assertEqual(len(names), len(set(names)))
        self.assertFalse(any(re.search(r"(?:-|_|#)[0-9]+$", name) for name in names), names)
        self.assertTrue(all(name.startswith("stealth-") for name in names))

    def test_the_card_adds_refreshes_and_removes(self):
        rows = [
            self.owned("stealth/gone-alpha", "dep-gone"),
            self.owned("stealth/old-alpha", "dep-old"),
        ]
        actions = extra.plan_openrouter_stealth(
            self.PAYLOAD, rows, today="2026-12-08")
        kinds = {action for action, _ in actions}
        self.assertIn("create", kinds)
        self.assertIn("remove", kinds)
        created = [body for action, body in actions if action == "create"][0]
        assert created is not None
        info = created["model_info"]
        self.assertEqual(created["model_name"], "tinsel-alpha")
        self.assertEqual(info["max_input_tokens"], 131072)
        self.assertEqual(info["max_output_tokens"], 8192)
        self.assertTrue(info["supports_vision"])
        self.assertTrue(info["supports_function_calling"])
        self.assertEqual(info["openrouter_expiration_date"], "2026-12-20")
        self.assertEqual(created["litellm_params"]["input_cost_per_token"], 0.0)
        removed = {
            (body.get("model_info") or {}).get("id")
            for action, body in actions if action == "remove" and body is not None
        }
        self.assertEqual(removed, {"dep-gone", "dep-old"})

    def test_a_malformed_catalogue_is_rejected_not_read_as_withdrawal(self):
        # {data: [{}]} is non-empty but proves nothing; treating it as "no
        # stealth models remain" would delete every owned stealth row.
        with self.assertRaises(ValueError):
            extra.plan_openrouter_stealth(
                {"data": [{}]}, [self.owned("stealth/gone-alpha", "dep-gone")],
                today="2026-12-08")

    def test_a_non_stealth_row_is_never_touched(self):
        rows = [{
            "model_name": "gpt-5",
            "litellm_params": {"model": "openrouter/openai/gpt-5"},
            "model_info": {"id": "dep-gpt"},
        }]
        actions = extra.plan_openrouter_stealth(
            self.PAYLOAD, rows, today="2026-12-08")
        self.assertFalse(any(action == "remove" for action, _ in actions))

    def test_plan_collision_reaches_the_preview_report_with_its_cause(self):
        # "model" is an existing operator group, and the escaped identity is
        # occupied too, so the plan refuses the model outright.
        payload = {"data": [{"id": "stealth/model", "context_length": 131072}]}
        rows = [
            {"model_name": "model", "litellm_params": {"model": "openai/manual"},
             "model_info": {"id": "d1"}},
            {"model_name": "stealth-stealth_2f_model",
             "litellm_params": {"model": "openai/other"}, "model_info": {"id": "d2"}},
        ]
        with tempfile.TemporaryDirectory() as home:
            report = extra.sync_openrouter_stealth(
                FakeClient(), Path(home), rows, apply=False,
                fetch=lambda url: payload, now="2026-12-08",
            )
        self.assertEqual(len(report["errors"]), 1)
        self.assertEqual(report["errors"][0]["model"], "model")
        self.assertIn("identity", report["errors"][0]["error"])
        self.assertIn("preview", report)

    def test_apply_records_a_plan_collision_exactly_once(self):
        payload = {"data": [{"id": "stealth/model", "context_length": 131072}]}
        rows = [
            {"model_name": "model", "litellm_params": {"model": "openai/manual"},
             "model_info": {"id": "d1"}},
            {"model_name": "stealth-stealth_2f_model",
             "litellm_params": {"model": "openai/other"}, "model_info": {"id": "d2"}},
        ]
        with tempfile.TemporaryDirectory() as home:
            report = extra.sync_openrouter_stealth(
                FakeClient(), Path(home), rows, apply=True,
                fetch=lambda url: payload, now="2026-12-08",
            )
        self.assertEqual(len(report["errors"]), 1)
        self.assertEqual(report["errors"][0]["model"], "model")

    def test_apply_adds_and_removes_through_the_gateway(self):
        rows = [self.owned("stealth/gone-alpha", "dep-gone")]
        client = FakeClient()
        with tempfile.TemporaryDirectory() as home:
            report = extra.sync_openrouter_stealth(
                client, Path(home), rows, apply=True,
                fetch=lambda url: self.PAYLOAD, now="2026-12-08",
            )
        self.assertEqual(report["created"], 1)
        self.assertEqual(report["removed"], 1)
        posts = [call for call in client.calls if call[0] == "POST"]
        self.assertEqual(posts[0][1], "/model/new")
        self.assertEqual(posts[1], ("POST", "/model/delete", {"id": "dep-gone"}))


class UnusedCredentialsTest(unittest.TestCase):
    def test_collisions_and_catalog_changes_preserve_owned_names(self):
        plan = extra.plan_credential_models
        models = [{"id": uid} for uid in ("a/x", "b/x", "a-x")]
        first = plan("cred", "openai", "", models, [])
        names = {body["model_name"] for _, body in first}
        self.assertEqual(names, {"a-x", "a__x", "b-x"})

        existing = []
        for idx, (_, body) in enumerate(first):
            body["model_info"]["id"] = f"dep-{idx}"
            existing.append(body)
        existing[1]["model_name"] = "operator-public-name"
        result = plan("cred", "openai", "", [models[0]], existing)
        self.assertEqual(result[0][0], "unchanged")
        self.assertEqual(result[0][1]["model_name"], "operator-public-name")

        result = plan("cred", "openai", "", [{"id": "new/a-x"}], existing)
        self.assertEqual(result[0][0], "create")
        self.assertNotIn(result[0][1]["model_name"], names)

    def test_a_tagged_upstream_ban_blocks_the_credential_plan(self):
        # Ban ``model:free`` names the tagged tail of ``org/model:free``;
        # the tag-stripped public name ``model`` is not itself banned, so
        # only the upstream matcher can refuse the registration.
        for banned in ({"model:free"}, {"org/model:free"}, {"model"}):
            planned = extra.plan_credential_models(
                "cred", "openai", "https://example.test/v1",
                [{"id": "org/model:free", "mode": "chat"}], [],
                banned=banned,
            )
            self.assertEqual(planned, [], banned)
        planned = extra.plan_credential_models(
            "cred", "openai", "https://example.test/v1",
            [{"id": "org/model:free", "mode": "chat"}], [],
            banned={"other:free"},
        )
        self.assertEqual([action for action, _ in planned], ["create"])

    def test_credential_plan_is_not_blocked_by_the_whole_registry_size(self):
        unrelated = [
            {"model_name": f"m{i}", "litellm_params": {}, "model_info": {}}
            for i in range(extra.CREDENTIAL_MAX + 5)
        ]
        planned = extra.plan_credential_models(
            "cred", "openai", "", [{"id": "vendor/model"}], unrelated,
        )
        self.assertEqual(planned[0][0], "create")
        self.assertEqual(planned[0][1]["model_name"], "model")

    def test_openrouter_utc_pricing_overrides_choose_the_active_rate(self):
        from datetime import datetime, timezone

        card = {
            "id": "deepseek/deepseek-v4.1-flash-1214",
            "mode": "chat",
            "pricing": {
                "prompt": "0.00000015",
                "completion": "0.0000006",
                "input_cache_read": "0.000000003",
                "overrides": [{
                    "utc_days": ["monday", "tuesday", "wednesday", "thursday", "friday"],
                    "utc_start": 100, "utc_end": 400,
                    "prompt": "0.0000003", "completion": "0.0000012",
                    "input_cache_read": "0.000000006",
                }],
            },
        }
        monday_peak = datetime(2026, 12, 14, 2, 0, tzinfo=timezone.utc)
        with mock.patch.object(
            extra.pricing, "_utc_moment", return_value=monday_peak,
        ):
            planned = extra.plan_credential_models(
                "OpenRouter", "openrouter", "", [card], [],
            )
        _, body = planned[0]
        params = body["litellm_params"]
        self.assertEqual(params["input_cost_per_token"], 0.0000003)
        self.assertEqual(params["output_cost_per_token"], 0.0000012)
        self.assertEqual(params["cache_read_input_token_cost"], 0.000000006)
        schedule = body["model_info"]["pricing_overrides"]
        self.assertEqual(schedule["overrides"][0]["utc_start"], 100)

    def test_routing_suffixes_are_stripped_from_discovered_names(self):
        models = [
            {"id": "openai/gpt-4o-openrouter", "mode": "chat"},
            {"id": "nvidia/llama-nim", "mode": "chat"},
        ]
        planned = extra.plan_credential_models(
            "cred", "openai", "https://example.test/v1", models, []
        )
        self.assertEqual(
            sorted(body["model_name"] for _, body in planned), ["gpt-4o", "llama"]
        )

    def test_a_generic_openai_compatible_credential_is_planned(self):
        planned = extra.plan_credential_models(
            "Mistral", "MistralAI", "https://api.mistral.ai/v1",
            [{"id": "codestral-2508", "mode": "chat"}], [],
        )
        _, body = planned[0]
        self.assertEqual(body["model_name"], "codestral-2508")
        self.assertEqual(body["litellm_params"]["model"], "openai/codestral-2508")
        self.assertEqual(body["litellm_params"]["custom_llm_provider"], "openai")
        self.assertEqual(body["litellm_params"]["api_base"], "https://api.mistral.ai/v1")

    def test_bytez_catalog_base_strips_the_openai_transport_path(self):
        self.assertEqual(
            extra.bytez_models_base("https://api.bytez.com/models/v2/openai/v1"),
            "https://api.bytez.com/models/v2",
        )
        self.assertEqual(
            extra.bytez_models_base(""), "https://api.bytez.com/models/v2"
        )

    def test_bytez_models_use_the_native_provider_without_api_base(self):
        planned = extra.plan_credential_models(
            "bytez", "bytez", "",
            [{"id": "Qwen/Qwen3-4B", "mode": "chat"}], [],
        )
        _, body = planned[0]
        self.assertEqual(body["model_name"], "Qwen3-4B")
        self.assertEqual(body["litellm_params"]["model"], "bytez/Qwen/Qwen3-4B")
        self.assertEqual(body["litellm_params"]["custom_llm_provider"], "bytez")
        self.assertNotIn("api_base", body["litellm_params"])
        self.assertNotIn("input_cost_per_token", body["litellm_params"])

    def test_bytez_closed_source_routes_need_a_provider_key(self):
        self.assertFalse(
            extra.credential_model_eligible(
                "openai/gpt-4o", "chat", set(), set(), provider="bytez"
            )
        )
        self.assertTrue(
            extra.credential_model_eligible(
                "Qwen/Qwen3-4B", "chat", set(), set(), provider="bytez"
            )
        )

    def test_a_search_model_keeps_its_search_mode(self):
        planned = extra.plan_credential_models(
            "cred", "openai", "https://example.test/v1",
            [{"id": "search-1", "mode": "search"}], [],
        )
        _, body = planned[0]
        self.assertEqual(body["model_info"]["mode"], "search")
        self.assertEqual(body["model_info"]["supported_endpoints"], ["/v1/search"])

    def test_openrouter_models_are_not_selected_by_suffix(self):
        # A name suffix is not an identity or a capability. The old ":free"
        # filter dropped every non-free OpenRouter model.
        plan = extra.plan_credential_models
        rows = plan("cred", "openrouter", "", [{"id": "org/model:free"},
                                                 {"id": "org/model:free-preview"},
                                                 {"id": "lgai/exaone-4.0"}], [])
        self.assertEqual([body["litellm_params"]["model"] for _, body in rows],
                         ["openrouter/lgai/exaone-4.0",
                          "openrouter/org/model:free",
                          "openrouter/org/model:free-preview"])

        prices = {
            "openai/org/model": {**PRICE, "litellm_provider": "openrouter"},
            "openrouter/org/model": {**PRICE, "litellm_provider": "openrouter"},
        }
        _, body = plan("cred", "openai", "", [{"id": "org/model"}], [], prices)[0]
        self.assertNotIn("base_model", body["model_info"])
        self.assertNotIn("input_cost_per_token", body["litellm_params"])
        prices["org/model"] = {**PRICE, "litellm_provider": "openai"}
        _, body = plan("cred", "openai", "", [{"id": "org/model"}], [], prices)[0]
        self.assertEqual(body["model_info"]["base_model"], "org/model")
        self.assertEqual(body["litellm_params"]["input_cost_per_token"], 2e-6)

    def test_sync_all_checks_fresh_registry_and_reports_discovery_timeout(self):
        client = FakeClient()
        client.get = mock.Mock(side_effect=lambda path: {
            "/model/info": {"data": client.info},
            "/credentials": {"credentials": [{"credential_name": "new"}]},
        }[path])

        def sync_lmstudio(*args, **kwargs):
            client.info.append({"model_name": "created-local"})
            return {"created": 1}

        with tempfile.TemporaryDirectory() as home, mock.patch.multiple(
            extra, sync_cursor_cloud=mock.DEFAULT, sync_cursor_chat=mock.DEFAULT,
            sync_anthropic=mock.DEFAULT, sync_cliproxy_route=mock.DEFAULT, CREDENTIAL_MAX=1,
            sync_lmstudio=mock.Mock(side_effect=sync_lmstudio), litellm_container=mock.DEFAULT,
        ):
            with mock.patch.object(
                extra.subprocess, "run", side_effect=subprocess.TimeoutExpired("docker", 90),
            ):
                result = extra.sync_all(client, Path(home), [], apply=True)
            self.assertEqual(result["lmstudio"], {"created": 1})
            self.assertEqual(result["unused_credentials"],
                             {"error": "RuntimeError: credential catalog discovery timed out"})

            client.info.clear()
            client.info.append({
                "model_name": "existing-owned",
                "litellm_params": {"litellm_credential_name": "new"},
                "model_info": {
                    "id": "old-id",
                    "credential_auto_sync": extra.CREDENTIAL_OWNER,
                    "credential_auto_sync_model_id": "existing",
                },
            })
            with mock.patch.object(extra, "discover_credentials", return_value=[
                {"credential": "new", "provider": "openai", "models": [{"id": "example"}]},
            ]):
                result = extra.sync_all(client, Path(home), [], apply=True)
            summary = result["unused_credentials"]
            self.assertEqual(summary["credentials"]["new"]["error"],
                             "registry ceiling would be exceeded")
            self.assertEqual(summary["created"], 0)

    def test_unhealthy_registration_is_kept_and_cooled_down(self):
        for health in ("unhealthy", "budget_exceeded"):
            with self.subTest(health=health), tempfile.TemporaryDirectory() as home_str:
                home = Path(home_str)
                client = FakeClient()
                client.get = mock.Mock(return_value={"credentials": [{"credential_name": "new"}]})
                client.post = mock.Mock(return_value={"model_id": "dep"})
                def discover(_):
                    return [{"credential": "new", "provider": "openai",
                             "models": [{"id": "bad"}]}]
                first = extra.sync_unused_credentials(
                    client, home, [], apply=True, discover=discover,
                    probe=lambda *_: health, now=1000,
                )
                self.assertEqual(first["created"], 1)
                self.assertEqual(first["reverted"], 0)
                self.assertEqual(first["pending_cleanup"], {})
                self.assertEqual(
                    first["credentials"]["new"]["unhealthy_models"][0]["reason"], health
                )
                self.assertNotIn("/model/delete", [c[1] for c in client.calls])
                saved = json.loads(
                    (home / "unused-credentials-sync-state.json").read_text()
                )
                if health == "budget_exceeded":
                    self.assertEqual(saved["failed_credentials"]["new"]["reason"], health)
                else:
                    self.assertEqual(saved["failed_models"]["new::bad"]["reason"], health)

                # The next run sees the kept deployment and does not duplicate it.
                existing = [{
                    "model_name": "bad",
                    "litellm_params": {"litellm_credential_name": "new"},
                    "model_info": {"id": "dep"},
                }]
                second = extra.sync_unused_credentials(
                    client, home, existing, apply=True, discover=discover,
                    probe=lambda *_: "ok", now=1002,
                )
                self.assertEqual(second["created"], 0)
                self.assertNotIn("/model/delete", [c[1] for c in client.calls])

        with tempfile.TemporaryDirectory() as home_str:
            home = Path(home_str)
            client = FakeClient()
            client.get = mock.Mock(return_value={"credentials": [{"credential_name": "new"}]})
            client.post = mock.Mock(side_effect=[{"model_id": "bad"}, OSError("later create")])
            with self.assertRaisesRegex(OSError, "later create"):
                extra.sync_unused_credentials(
                    client, home, [], apply=True, probe=lambda *_: "unhealthy",
                    discover=lambda _: [{"credential": "new", "models": [{"id": "a"}, {"id": "b"}]}],
                )
            saved = json.loads((home / "unused-credentials-sync-state.json").read_text())
            self.assertEqual(saved["failed_models"]["new::a"]["reason"], "unhealthy")

    def test_non_utf8_sync_state_is_empty_state_and_recovers(self):
        # A legacy non-UTF-8 state file is corrupt content, like malformed
        # JSON: the sync starts from empty state instead of raising
        # UnicodeDecodeError on every run, and an apply run rewrites a
        # valid UTF-8 state file.
        with tempfile.TemporaryDirectory() as home_str:
            home = Path(home_str)
            state_path = home / "unused-credentials-sync-state.json"
            state_path.write_bytes(b"\xff\xfe\x00garbage")
            client = FakeClient()
            client.get = mock.Mock(return_value={"credentials": []})
            report = extra.sync_unused_credentials(
                client, home, [], apply=True, discover=lambda _: [],
            )
            self.assertEqual(report["created"], 0)
            self.assertEqual(report["pending_cleanup"], {})
            saved = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["failed_models"], {})
            self.assertEqual(saved["failed_credentials"], {})
            self.assertEqual(saved["pending_cleanup"], {})

    def test_legacy_encoded_sync_state_keeps_pending_cleanup(self):
        # A state file written under a non-UTF-8 locale still carries
        # pending_cleanup obligations; decoding must not drop them.
        with tempfile.TemporaryDirectory() as home_str:
            home = Path(home_str)
            state_path = home / "unused-credentials-sync-state.json"
            payload = json.dumps({
                "failed_models": {"cred::model": {"reason": "실패", "ts": 9999999999}},
                "failed_credentials": {},
                "pending_cleanup": {"dep-1": {"credential": "cred"}},
            }, ensure_ascii=False)
            state_path.write_bytes(payload.encode("cp949"))
            client = FakeClient()
            client.get = mock.Mock(return_value={"credentials": []})
            client.post = mock.Mock(return_value={})
            report = extra.sync_unused_credentials(
                client, home, [], apply=True, discover=lambda _: [],
            )
            self.assertEqual(report["pending_cleanup"], {})
            client.post.assert_called_with("/model/delete", {"id": "dep-1"})

    def test_unused_credential_selection_derives_targets_from_the_registry(self):
        creds = [
            {"credential_name": "Nvidia Nim SUB", "credential_values": {"custom_llm_provider": "NVIDIA_NIM"}},
            {"credential_name": "lmstudio", "credential_values": {"custom_llm_provider": "lm_studio"}},
            {"credential_name": "cursor-api", "credential_values": {"custom_llm_provider": "cursor"}},
            {"credential_name": "OpenAI-API-blocked", "credential_values": {"custom_llm_provider": "OpenAI"}},
            {"credential_name": "new-owned", "credential_values": {"custom_llm_provider": "OpenAI"}},
            {"credential_name": "covered-by-a-dedicated-syncer", "credential_values": {"custom_llm_provider": "OpenAI"}},
            {"credential_name": "fresh-without-any-deployment", "credential_values": {"custom_llm_provider": "OpenAI"}},
        ]
        rows = [
            {
                "model_name": "gpt-6",
                "litellm_params": {"litellm_credential_name": "OpenAI-API-blocked"},
                "model_info": {"blocked": True},
            },
            {
                "model_name": "gpt-new",
                "litellm_params": {"litellm_credential_name": "new-owned"},
                "model_info": {"credential_auto_sync": extra.CREDENTIAL_OWNER},
            },
            {
                "model_name": "gpt-dedicated",
                "litellm_params": {"litellm_credential_name": "covered-by-a-dedicated-syncer"},
                "model_info": {"some_dedicated_sync": "some-sync-v1"},
            },
        ]
        # A manually configured route no longer disqualifies its credential:
        # the planner preserves that route and registers the rest.
        self.assertEqual(
            extra.unused_credential_names(creds, rows),
            [
                "Nvidia Nim SUB",
                "OpenAI-API-blocked",
                "fresh-without-any-deployment",
                "new-owned",
            ],
        )

    def test_manual_route_on_the_same_credential_is_never_duplicated(self):
        existing = [{
            "model_name": "my-luna-alias",
            "litellm_params": {
                "model": "openai/gpt-5.6-luna",
                "litellm_credential_name": "dev-gateway",
            },
            "model_info": {"id": "manual-1"},
        }]
        planned = extra.plan_credential_models(
            "dev-gateway", "OpenAI", "https://gateway.example",
            [
                {"id": "gpt-5.6-luna", "mode": "chat"},
                {"id": "gpt-5.6-sol", "mode": "chat"},
            ],
            existing,
        )
        self.assertEqual([body["model_name"] for _, body in planned], ["gpt-5.6-sol"])
        self.assertEqual(planned[0][0], "create")

    def test_nvidia_nim_planning_uses_hosted_vllm_filters_noise_and_handles_null_order(self):
        models = [
            {"id": "nvidia/nemotron-3.5-bolt-e4b", "mode": "chat"},
            {"id": "nvidia/llama-3.1-nemoguard-8b-topic-control", "mode": "chat"},
            {"id": "fastino/gliner2-pii", "mode": "chat"},
            {"id": "nvidia/ai-synthetic-video-detector", "mode": "chat"},
            {"id": "nvidia/nemotron-3.5-embed-1b", "mode": "embedding"},
        ]
        existing = [{
            "model_name": "nemotron-3.5-bolt-e4b",
            "litellm_params": {"litellm_credential_name": "nvidia", "order": None},
            "model_info": {"id": "nim-manual-1"},
        }]
        planned = extra.plan_credential_models(
            "Nvidia Nim SUB", "NVIDIA_NIM", "https://integrate.api.nvidia.com/v1",
            models, existing,
        )
        names = [b["model_name"] for _, b in planned]
        self.assertEqual(names, ["nemotron-3.5-bolt-e4b", "nemotron-3.5-embed-1b"])
        a0, b0 = planned[0]
        self.assertEqual(a0, "create")
        self.assertEqual(b0["litellm_params"]["model"], "hosted_vllm/nvidia/nemotron-3.5-bolt-e4b")
        self.assertEqual(b0["litellm_params"]["custom_llm_provider"], "hosted_vllm")
        self.assertEqual(b0["litellm_params"]["order"], 2)
        self.assertEqual(b0["model_info"]["credential_auto_sync"], extra.CREDENTIAL_OWNER)

        # Idempotent on re-run
        existing_after = existing + [{
            "model_name": b0["model_name"],
            "litellm_params": dict(b0["litellm_params"]),
            "model_info": {**b0["model_info"], "id": "nim-sub-1"},
        }]
        replan = extra.plan_credential_models(
            "Nvidia Nim SUB", "NVIDIA_NIM", "https://integrate.api.nvidia.com/v1",
            [models[0]], existing_after,
        )
        self.assertEqual(replan[0][0], "unchanged")

    def test_second_account_inherits_the_manual_deployments_attributes(self):
        existing = [{
            "model_name": "k-exaone_v2.5",
            "litellm_params": {
                "model": "openai/k-exaone_v2.5",
                "litellm_credential_name": "exaone2",
                "temperature": 1.0,
                "top_p": 0.95,
            },
            "model_info": {
                "id": "manual-1",
                "aa_base_model": "glm-5-3",
                "is_free": True,
                "reasoning_effort_levels": ["low", "high", "max"],
                "max_input_tokens": 524288,
            },
        }]
        planned = extra.plan_credential_models(
            "exaone1", "openai", "https://api.exaone.ai/v1",
            [{"id": "k-exaone_v2.5", "mode": "chat"}], existing,
        )
        action, body = planned[0]
        self.assertEqual(action, "create")
        self.assertEqual(body["model_info"]["aa_base_model"], "glm-5-3")
        self.assertTrue(body["model_info"]["is_free"])
        self.assertEqual(body["model_info"]["max_input_tokens"], 524288)
        self.assertEqual(body["litellm_params"]["top_p"], 0.95)

    def test_dated_snapshots_are_skipped_when_base_alias_exists(self):
        models = [
            {"id": "gpt-5.4", "mode": "chat"},
            {"id": "gpt-5.4-2026-03-05", "mode": "chat"},
            {"id": "gpt-realtime-mini", "mode": "chat"},
        ]
        planned = extra.plan_credential_models("openai-new", "OpenAI", "", models, [])
        self.assertEqual([b["model_name"] for _, b in planned], ["gpt-5.4"])

    def test_sync_keeps_unhealthy_and_budget_cooldown_models(self):
        class CredClient(FakeClient):
            def __init__(self):
                super().__init__()
                self.seq = 0

            def get(self, path, timeout=None):
                self.calls.append(("GET", path))
                if path == "/credentials":
                    return {"credentials": [
                        {"credential_name": "sub-ok", "credential_values": {"custom_llm_provider": "NVIDIA_NIM"}},
                        {"credential_name": "sub-broke", "credential_values": {"custom_llm_provider": "OpenAI"}},
                    ]}
                return super().get(path, timeout=timeout)

            def post(self, path, body, timeout=None):
                self.calls.append(("POST", path, body))
                if path == "/model/new":
                    self.seq += 1
                    return {"model_id": f"dep-{self.seq}"}
                return {"ok": True}

        discovered = [
            {
                "credential": "sub-ok",
                "provider": "NVIDIA_NIM",
                "api_base": "https://integrate.api.nvidia.com/v1",
                "models": [
                    {"id": "nvidia/good-model", "mode": "chat"},
                    {"id": "nvidia/bad-model", "mode": "chat"},
                ],
            },
            {
                "credential": "sub-broke",
                "provider": "OpenAI",
                "api_base": "https://api.openai.com/v1",
                "models": [
                    {"id": "gpt-a", "mode": "chat"},
                    {"id": "gpt-b", "mode": "chat"},
                ],
            },
        ]

        def fake_probe(_client, model_id):
            if model_id == "dep-1":
                return "unhealthy"
            if model_id == "dep-2":
                return "ok"
            return "budget_exceeded"

        with tempfile.TemporaryDirectory() as home_str:
            home = Path(home_str)
            client = CredClient()
            report = extra.sync_unused_credentials(
                client, home, [], apply=True,
                probe=fake_probe,
                discover=lambda targets: [d for d in discovered if d["credential"] in targets],
                now=1000.0,
            )
            self.assertEqual(report["created"], 4)
            self.assertEqual(report["reverted"], 0)
            deletes = [c[2]["id"] for c in client.calls if c[0] == "POST" and c[1] == "/model/delete"]
            self.assertEqual(deletes, [])
            self.assertEqual(report["credentials"]["sub-ok"]["kept_models"],
                             ["bad-model", "good-model"])
            self.assertEqual(
                [item["model"] for item in report["credentials"]["sub-ok"]["unhealthy_models"]],
                ["bad-model"],
            )

            # A cooldown no longer hides a model from the next plan.
            client2 = CredClient()
            report2 = extra.sync_unused_credentials(
                client2, home, [], apply=False,
                probe=fake_probe,
                discover=lambda targets: [d for d in discovered if d["credential"] in targets],
                now=1100.0,
            )
            self.assertEqual(report2["cooldown_credentials"], ["sub-broke"])
            self.assertEqual(report2["credentials"]["sub-ok"]["models"], [
                "bad-model", "good-model",
            ])
            self.assertEqual(report2["credentials"]["sub-broke"]["models"], [
                "gpt-a", "gpt-b",
            ])

    def test_skips_model_already_blocked_on_same_host_without_live_sibling(self):
        models = [
            {"id": "z-ai/glm-5.3-flash", "mode": "chat"},
            {"id": "nvidia/nemotron-3.5-bolt-e4b", "mode": "chat"},
        ]
        existing = [
            {
                "model_name": "glm-5.3-flash",
                "litellm_params": {
                    "model": "hosted_vllm/z-ai/glm-5.3-flash",
                    "api_base": "https://integrate.api.nvidia.com/v1",
                    "litellm_credential_name": "nvidia",
                },
                "model_info": {"id": "nim-glm-blocked", "blocked": True},
            },
            {
                "model_name": "nemotron-3.5-bolt-e4b",
                "litellm_params": {
                    "model": "hosted_vllm/nvidia/nemotron-3.5-bolt-e4b",
                    "api_base": "https://integrate.api.nvidia.com/v1",
                    "litellm_credential_name": "nvidia",
                },
                "model_info": {"id": "nim-bolt-live", "blocked": False},
            },
        ]
        planned = extra.plan_credential_models(
            "Nvidia Nim SUB", "NVIDIA_NIM", "https://integrate.api.nvidia.com/v1",
            models, existing,
        )
        self.assertEqual([b["model_name"] for _, b in planned], ["nemotron-3.5-bolt-e4b"])

class DedicatedBanTest(unittest.TestCase):
    def test_sync_all_excludes_banned_names_in_real_provider_plans(self):
        banned = {"grok-4.6", "claude-blocked", "org-a-shared",
                  "stealth-stealth_2f_tinsel_2d_alpha"}
        rows = [{"model_name": "tinsel-alpha", "model_info": {}, "litellm_params": {}}]
        models = [{"id": f"org-{org}/shared", "type": "llm"} for org in ("a", "b")]

        class CredentialClient(FakeClient):
            def get(self, path, timeout=None):
                if path == "/credentials":
                    return {"credentials": [{"credential_name": extra.CURSOR_CREDENTIAL}]}
                return super().get(path, timeout)

        cursor_ids = [row["id"] for row in CATALOG["data"]]
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch("auto_router_pool.stored_credentials.discover_model_ids",
                           return_value=cursor_ids), \
                mock.patch("auto_router_pool.cliproxy_catalog.sync",
                           return_value={"skipped": "patched"}) as cliproxy, \
                mock.patch.multiple(
                    extra,
                    litellm_container=mock.Mock(return_value="gateway"),
                    lmstudio_credentials=mock.Mock(return_value=(extra.LMSTUDIO_CREDENTIAL,)),
                    lmstudio_catalog=mock.Mock(return_value=("http://local/v1", models)),
                    anthropic_catalog=mock.Mock(return_value=[{
                        "id": "claude-blocked", "lifecycle": "active",
                        "max_tokens": 20, "max_input_tokens": 80,
                    }]),
                    request=mock.Mock(side_effect=[
                        PRICES, {"data": [{"id": "stealth/tinsel-alpha"}]},
                    ]),
                    sync_cursor_cloud=mock.DEFAULT, sync_unused_credentials=mock.DEFAULT,
                ):
            result = extra.sync_all(CredentialClient(), Path(tmp), rows, banned=banned)
        self.assertEqual(result["cursor_chat"]["matches"], [])
        self.assertEqual(result["anthropic"]["planned"]["create"], 0)
        # The CLIProxyAPI catalogue owns its ban read (fail-closed on a bad file).
        cliproxy.assert_called_once()
        self.assertEqual(result["lmstudio"]["models"], ["org-b-shared"])
        self.assertEqual(result["openrouter_stealth"]["planned"]["create"], 0)

    def test_cliproxy_route_plans_nothing_for_a_banned_upstream_or_public_name(self):
        credentials = [{"credential_name": extra.CLIPROXY_CREDENTIAL,
                        "credential_values": {"provider": "openai"}}]
        for banned in ({"vendor/public-model"}, {"public-model"}):
            with self.subTest(banned=banned):
                self.assertEqual(
                    extra.plan_cliproxy_route(
                        [], "vendor/public-model", api_base="http://127.0.0.1:8317",
                        credentials=credentials, public_model="public-model",
                        banned=banned,
                    ),
                    ("banned", None),
                )
        # Exact matching: a prefix neighbour stays routable.
        action, _ = extra.plan_cliproxy_route(
            [], "vendor/public-model", api_base="http://127.0.0.1:8317",
            credentials=credentials, public_model="public-model",
            banned={"public-model-extra"},
        )
        self.assertEqual(action, "create")


class StealthRefreshTest(unittest.TestCase):
    def test_apply_plans_against_the_live_registry(self):
        live = [{
            "model_name": "tinsel-alpha",
            "litellm_params": {"model": "openrouter/local/tinsel-alpha"},
            "model_info": {"id": "dep-local"},
        }]
        client = FakeClient(info=live)
        seen = {}

        def capture(client, home, rows, apply=False, **kwargs):
            seen["rows"] = rows
            return {}

        def noop(*args, **kwargs):
            return {}
        with tempfile.TemporaryDirectory() as home, \
                mock.patch.object(extra, "sync_openrouter_stealth", capture), \
                mock.patch.object(extra, "sync_cursor_cloud", noop), \
                mock.patch.object(extra, "sync_cursor_chat", noop), \
                mock.patch.object(extra, "sync_anthropic", noop), \
                mock.patch.object(extra, "sync_cliproxy_route", noop), \
                mock.patch.object(extra, "sync_lmstudio", noop), \
                mock.patch.object(extra, "sync_unused_credentials", noop):
            extra.sync_all(client, Path(home), [{"model_name": "stale"}], {}, apply=True)
        self.assertEqual(seen["rows"], live)


class IdentityCollisionIsolationTest(unittest.TestCase):
    def test_one_ambiguous_stealth_model_does_not_abort_the_catalogue(self):
        # 'model' and 'stealth-stealth_2f_model' are already occupied, so
        # stealth/model cannot get a public name; the other stealth model and
        # the withdrawal are still planned.
        payload = {"data": [
            {"id": "stealth/model", "context_length": 4096},
            {"id": "stealth/other", "context_length": 4096},
        ]}
        existing = [
            {"model_name": "model", "litellm_params": {}, "model_info": {"id": "m1"}},
            {"model_name": "stealth-stealth_2f_model", "litellm_params": {},
             "model_info": {"id": "m2"}}] + [
            {"model_name": "gone", "litellm_params": {},
             "model_info": {"id": "m3", "openrouter_stealth_id": "stealth/gone"}},
        ]
        actions = extra.plan_openrouter_stealth(payload, existing, today="2026-12-08")
        kinds = [action for action, _ in actions]
        self.assertIn("error", kinds)
        self.assertIn("create", kinds)
        self.assertIn("remove", kinds)
        refused = [body for action, body in actions if action == "error"][0]
        assert refused is not None
        self.assertEqual(refused["model_name"], "model")
        created = [body for action, body in actions if action == "create"][0]
        assert created is not None
        self.assertEqual(created["model_name"], "other")

    def test_the_stealth_sync_reports_the_refusal_and_keeps_applying(self):
        payload = {"data": [
            {"id": "stealth/model", "context_length": 4096},
            {"id": "stealth/other", "context_length": 4096},
        ]}
        existing = [
            {"model_name": "model", "litellm_params": {}, "model_info": {"id": "m1"}},
            {"model_name": "stealth-stealth_2f_model", "litellm_params": {},
             "model_info": {"id": "m2"}},
        ]
        client = extra_catalogs_client()
        with tempfile.TemporaryDirectory() as home:
            report = extra.sync_openrouter_stealth(
                client, Path(home), existing, apply=True,
                fetch=lambda url: payload, now="2026-12-08",
            )
        self.assertEqual(len(report["errors"]), 1)
        self.assertEqual(report["errors"][0]["model"], "model")
        self.assertEqual(report["created"], 1)
        posts = [call for call in client.calls if call[0] == "POST"]
        self.assertEqual(len(posts), 1)
        self.assertEqual(posts[0][2]["model_name"], "other")


def extra_catalogs_client():
    class Client:
        def __init__(self):
            self.calls = []

        def post(self, path, body):
            self.calls.append(("POST", path, body))
            return {"id": "new-dep"}

        def patch(self, path, body):
            self.calls.append(("PATCH", path, body))
            return {}

    return Client()


class LmstudioCollisionIsolationTest(unittest.TestCase):
    def test_one_unnameable_lmstudio_model_does_not_abort_the_endpoint_plan(self):
        # 'lmstudio-a-2f-b' and 'b' are occupied, so a/b cannot be named; 'c'
        # is still planned and the sync reports the refusal instead of raising.
        models = [{"id": "a/b", "type": "llm"}, {"id": "c", "type": "llm"}]
        existing = [
            {"model_name": "b", "litellm_params": {}, "model_info": {
                "lmstudio_sync": extra.LMSTUDIO_OWNER, "lmstudio_model_id": "zzz"}},
            {"model_name": "a-b", "litellm_params": {}, "model_info": {}},
            {"model_name": "lmstudio-a_2f_b", "litellm_params": {},
             "model_info": {}},
        ]
        planned = extra.plan_lmstudio(models, existing, "http://example.test/v1")
        kinds = [action for action, _ in planned]
        self.assertIn("error", kinds)
        self.assertIn("create", kinds)
        created = [body for action, body in planned if action == "create"][0]
        assert created is not None
        self.assertEqual(created["model_name"], "c")


class LmstudioNamingPreservesSuffixSeparatorsTest(unittest.TestCase):
    def test_suffix_shaped_manual_name_gets_double_underscore_not_a_stripped_tail(self):
        # A manual 'nim' group already occupies the bare tail, so the LM Studio
        # id 'nim' must be qualified with '__' (lmstudio__nim), never registered
        # under a name that strip_routing_suffix would collapse later.
        existing = [{
            "model_name": "nim",
            "litellm_params": {"model": "lm_studio/other-thing",
                               "litellm_credential_name": extra.LMSTUDIO_CREDENTIAL},
            "model_info": {"id": "m1", "mode": "chat"},
        }]
        planned = extra.plan_lmstudio(
            [{"id": "nim", "type": "llm"}], existing, "http://example.test/v1",
        )
        names = [body["model_name"] for _, body in planned]
        self.assertEqual(names, ["lmstudio__nim"])

    def test_slash_id_colliding_with_manual_name_uses_hex_escaped_identity(self):
        # A slashed upstream id whose hyphenated form collapses to a suffix
        # gets the '__'-qualified name instead.
        existing = [{
            "model_name": "nim",
            "litellm_params": {"model": "lm_studio/other",
                               "litellm_credential_name": extra.LMSTUDIO_CREDENTIAL},
            "model_info": {"id": "m1", "mode": "chat"},
        }]
        planned = extra.plan_lmstudio(
            [{"id": "foo/nim", "type": "llm"}], existing, "http://example.test/v1",
        )
        names = [body["model_name"] for _, body in planned]
        self.assertEqual(names, ["foo__nim"])

    def test_collision_name_survives_tier_serialization(self):
        from auto_router_pool import tiers

        for upstream in ("org/foo-nim", "foo-nim", "org/foo-BEDROCK-azure"):
            with self.subTest(upstream=upstream):
                existing = [{
                    "model_name": "foo",
                    "litellm_params": {"model": "lm_studio/other",
                                       "litellm_credential_name": extra.LMSTUDIO_CREDENTIAL},
                    "model_info": {"id": "m1", "mode": "chat"},
                }]
                [(action, body)] = extra.plan_lmstudio(
                    [{"id": upstream, "type": "llm"}], existing, "http://example.test/v1",
                )
                self.assertEqual(action, "create")
                public = body["model_name"]
                self.assertNotEqual(public, "foo")
                published, _ = tiers.build({"SIMPLE": [(public, None)]})
                self.assertEqual(published["SIMPLE"], [public])
                self.assertEqual(body["litellm_params"]["model"], "lm_studio/" + upstream)

    def test_an_occupied_provider_qualifier_does_not_fall_back_to_a_routing_suffix(self):
        existing = [
            {"model_name": name, "model_info": {"id": name},
             "litellm_params": {"model": "lm_studio/other",
                                "litellm_credential_name": extra.LMSTUDIO_CREDENTIAL}}
            for name in ("nim", "lmstudio__nim")
        ]
        [(action, body)] = extra.plan_lmstudio(
            [{"id": "nim", "type": "llm"}], existing, "http://example.test/v1",
        )
        self.assertEqual(action, "error")
        self.assertIn("identity collision", body["detail"])

    def test_owned_lmstudio_name_is_preserved_on_replan(self):
        # The name the sweep already owns ('lmstudio__nim') must be kept; a
        # later re-plan of an owned row must not restrip it and drift every
        # sync away from the registered name.
        existing = [{
            "model_name": "nim",
            "litellm_params": {"model": "lm_studio/other-thing",
                               "litellm_credential_name": extra.LMSTUDIO_CREDENTIAL},
            "model_info": {"id": "m1", "mode": "chat"},
        }]
        planned = extra.plan_lmstudio(
            [{"id": "nim", "type": "llm"}], existing, "http://example.test/v1",
        )
        created = [body for action, body in planned if action == "create"][0]
        owned = [{
            "model_name": created["model_name"],
            "litellm_params": dict(created["litellm_params"]),
            "model_info": {**created["model_info"], "id": "lm-dep-9",
                           "max_input_tokens": 999},
        }]
        replan = extra.plan_lmstudio(
            [{"id": "nim", "type": "llm"}], owned, "http://example.test/v1",
        )
        self.assertEqual([(a, body["model_name"]) for a, body in replan],
                         [("unchanged", "lmstudio__nim")])


class BannedProviderRegistrationTest(unittest.TestCase):
    def test_separate_provider_registration_applies_banned_models(self):
        planned = extra.plan_credential_models(
            "cred", "provider", "https://example.test",
            [{"id": "blocked"}, {"id": "allowed"}], [], banned={"blocked"},
        )
        self.assertNotIn("blocked", [body["model_name"] for _, body in planned])

    def test_tail_identity_bans_only_that_upstream(self):
        models = [{"id": "org/blocked:free"}, {"id": "org/blocked-extra:free"}]
        planned = extra.plan_credential_models(
            "cred", "provider", "https://example.test", models, [],
            banned={"blocked"},
        )
        self.assertEqual(
            [body["litellm_params"]["model"] for _, body in planned],
            ["openai/org/blocked-extra:free"],
        )

    def test_a_banned_public_name_does_not_spend_the_credential_slot(self):
        # Two upstreams share a tail, so the first derives the public name the
        # operator banned. The slot must go to the unbanned sibling, not to a
        # model the cap excluded before its public name was derived.
        models = [{"id": "org-a/shared"}, {"id": "org-b/shared"}]
        planned = extra.plan_credential_models(
            "cred", "provider", "https://example.test", models, [],
            banned={"org-a-shared"}, max_per_credential=1,
        )
        self.assertEqual(
            [body["litellm_params"]["model"] for _, body in planned],
            ["openai/org-b/shared"],
        )

    def test_bans_match_the_final_public_name(self):
        models = [{"id": "org-a/shared"}, {"id": "org-b/shared"}]

        collision_plan = extra.plan_credential_models(
            "cred", "provider", "https://example.test", models, [],
            banned={"org-a-shared"},
        )
        self.assertEqual(
            [body["model_name"] for _, body in collision_plan], ["org-b-shared"]
        )

        existing = extra.plan_credential_models(
            "cred", "provider", "https://example.test", models[:1], [],
        )[0][1]
        existing["model_info"]["id"] = "deployment-a"
        existing["model_name"] = "operator-public-name"
        replan = extra.plan_credential_models(
            "cred", "provider", "https://example.test", models[:1], [existing],
            banned={"operator-public-name"},
        )
        self.assertEqual(replan, [])




class OperatorGroupCredentialSyncTest(unittest.TestCase):
    """Discovery must not invent a second name on an operator credential."""

    def _existing(self):
        manual = {
            "model_name": "k-exaone_v2.5",
            "litellm_params": {
                "model": "openai/k-exaone_v2.5",
                "litellm_credential_name": "exaone2",
            },
            "model_info": {"id": "dep-manual", "mode": "chat", "is_free": True},
        }
        sibling = {
            "model_name": "k-exaone_v2.5",
            "litellm_params": {
                "model": "openai/k-exaone_v2.5",
                "litellm_credential_name": "exaone1",
                "order": 2,
            },
            "model_info": {
                "id": "dep-sibling", "mode": "chat", "is_free": True,
                "credential_auto_sync": "credential-auto-sync-v1",
                "credential_auto_sync_source": "exaone1",
                "credential_auto_sync_model_id": "k-exaone_v2.5",
            },
        }
        return [manual, sibling]

    def test_unregistered_name_is_not_created_on_operator_credential(self):
        # The upstream catalogue lists only k-exaone; the operator registered
        # k-exaone_v2.5. Creating the catalogue name is refused on both the
        # manual credential and the auto-synced sibling credential.
        for credential in ("exaone1", "exaone2"):
            planned = extra.plan_credential_models(
                credential, "OpenAI", "https://api.exaone.ai/v1",
                [{"id": "k-exaone", "mode": "chat"}], self._existing(),
            )
            self.assertEqual(planned, [], credential)

    def test_operator_group_sibling_expansion_still_creates(self):
        planned = extra.plan_credential_models(
            "exaone3", "OpenAI", "https://api.exaone.ai/v1",
            [{"id": "k-exaone_v2.5", "mode": "chat"}], self._existing(),
        )
        self.assertEqual([action for action, _ in planned], ["create"])
        body = planned[0][1]
        self.assertEqual(body["model_name"], "k-exaone_v2.5")
        # Declared free is an explicit zero price, not a missing price.
        self.assertEqual(body["litellm_params"]["input_cost_per_token"], 0.0)
        self.assertEqual(body["litellm_params"]["output_cost_per_token"], 0.0)
        self.assertEqual(body["model_info"]["input_cost_per_token"], 0.0)
        self.assertEqual(body["model_info"]["output_cost_per_token"], 0.0)

    def test_unused_credential_discovery_still_creates(self):
        planned = extra.plan_credential_models(
            "fresh", "OpenAI", "https://example.test/v1",
            [{"id": "some-model", "mode": "chat"}], self._existing(),
        )
        self.assertEqual([action for action, _ in planned], ["create"])

    def test_auto_row_sharing_operator_name_plans_shared_name_refuses_rename(self):
        # This credential's auto-synced row is named acme_v2 because its
        # upstream id is vendor/acme_v2; another credential hand-registered
        # acme_v2. The derived public name makes this credential a server
        # of the operator group, so the shared name itself still plans as
        # a sibling expansion while the renamed acme is refused below.
        existing = [
            {
                "model_name": "acme_v2",
                "litellm_params": {
                    "model": "openai/acme_v2",
                    "litellm_credential_name": "other",
                },
                "model_info": {"id": "dep-hand", "mode": "chat", "is_free": True},
            },
            {
                "model_name": "acme_v2",
                "litellm_params": {
                    "model": "openai/vendor/acme_v2",
                    "litellm_credential_name": "mine",
                },
                "model_info": {
                    "id": "dep-auto", "mode": "chat", "is_free": True,
                    "credential_auto_sync": "credential-auto-sync-v1",
                    "credential_auto_sync_source": "mine",
                    "credential_auto_sync_model_id": "vendor/acme_v2",
                },
            },
        ]
        planned = extra.plan_credential_models(
            "mine", "OpenAI", "https://example.test/v1",
            [{"id": "acme_v2", "mode": "chat"}], existing,
        )
        self.assertEqual(
            [(action, body["model_name"]) for action, body in planned],
            [("create", "acme_v2")],
        )
        renamed = extra.plan_credential_models(
            "mine", "OpenAI", "https://example.test/v1",
            [{"id": "acme", "mode": "chat"}], existing,
        )
        self.assertEqual(renamed, [])

    def test_slashed_owned_id_sibling_still_guards_operator_group(self):
        # The sibling row's owned model id is the slashed upstream id
        # org/k-exaone_v2.5:free; its derived public name is the operator
        # group, so renamed-family discovery on that credential is refused.
        existing = self._existing()
        existing[1]["litellm_params"]["model"] = "openai/org/k-exaone_v2.5:free"
        existing[1]["model_info"]["credential_auto_sync_model_id"] = (
            "org/k-exaone_v2.5:free")
        planned = extra.plan_credential_models(
            "exaone1", "OpenAI", "https://api.exaone.ai/v1",
            [{"id": "k-exaone", "mode": "chat"}], existing,
        )
        self.assertEqual(planned, [])

    def test_dotted_generation_suffix_is_not_a_rename(self):
        # llama-3.1 is a numbered successor of a hand-registered llama,
        # not the same model under a version-renamed name. The rename
        # shapes that stay refused: _v2.5 (above), -v2 and _2.5.
        def existing_for(group):
            return [{
                "model_name": group,
                "litellm_params": {
                    "model": f"openai/{group}",
                    "litellm_credential_name": "mine",
                },
                "model_info": {"id": "dep-hand", "mode": "chat",
                               "is_free": True},
            }]

        planned = extra.plan_credential_models(
            "mine", "OpenAI", "https://example.test/v1",
            [{"id": "llama-3.1", "mode": "chat"}], existing_for("llama"),
        )
        self.assertEqual(
            [(action, body["model_name"]) for action, body in planned],
            [("create", "llama-3.1")],
        )
        for group in ("model-v2", "model_2.5"):
            with self.subTest(group=group):
                refused = extra.plan_credential_models(
                    "mine", "OpenAI", "https://example.test/v1",
                    [{"id": "model", "mode": "chat"}], existing_for(group),
                )
                self.assertEqual(refused, [])

    def test_word_suffix_is_a_different_model_not_a_rename(self):
        # A hand-registered qwen must not block qwen-max: only a version
        # suffix (k-exaone against k-exaone_v2.5 above) is a renamed shadow.
        existing = [{
            "model_name": "qwen",
            "litellm_params": {
                "model": "openai/qwen",
                "litellm_credential_name": "mine",
            },
            "model_info": {"id": "dep-hand", "mode": "chat", "is_free": True},
        }]
        planned = extra.plan_credential_models(
            "mine", "OpenAI", "https://example.test/v1",
            [{"id": "qwen-max", "mode": "chat"}], existing,
        )
        self.assertEqual(
            [(action, body["model_name"]) for action, body in planned],
            [("create", "qwen-max")],
        )



class CredentialDiscoveryIsolationTest(unittest.TestCase):
    """One bad route or credential must not stop model auto-discovery."""

    def owned_row(self, name, uid, dep_id, credential="cred", **params):
        return {
            "model_name": name,
            "litellm_params": {
                "model": f"openai/{uid}",
                "litellm_credential_name": credential,
                **params,
            },
            "model_info": {
                "id": dep_id,
                "mode": "chat",
                "credential_auto_sync": extra.CREDENTIAL_OWNER,
                "credential_auto_sync_source": credential,
                "credential_auto_sync_model_id": uid,
            },
        }

    def test_group_alias_rows_are_one_deployment_not_ambiguous(self):
        # LiteLLM repeats one deployment under every model_group_alias name.
        # The alias row is the same deployment id, not a second route, so
        # discovery must plan the owned model once and still add new models.
        existing = [
            self.owned_row("gpt-6.2-astra", "gpt-6.2-astra", "dep-1"),
            self.owned_row("gpt-5.1", "gpt-6.2-astra", "dep-1"),
            self.owned_row("gpt-5.4-nano", "gpt-6.2-astra", "dep-1"),
        ]
        skipped = []
        planned = extra.plan_credential_models(
            "cred", "OpenAI", "https://api.openai.com/v1",
            [{"id": "gpt-6.2-astra", "mode": "chat"},
             {"id": "brand-new-model", "mode": "chat"}],
            existing, skipped=skipped,
        )
        by_name = {body["model_name"]: action for action, body in planned}
        self.assertEqual(by_name["brand-new-model"], "create")
        self.assertIn(by_name["gpt-6.2-astra"], ("update", "unchanged"))
        self.assertEqual(skipped, [])
        # Replanning the same registry is idempotent: no second create.
        again = extra.plan_credential_models(
            "cred", "OpenAI", "https://api.openai.com/v1",
            [{"id": "gpt-6.2-astra", "mode": "chat"}],
            existing, skipped=[],
        )
        self.assertEqual(len(again), 1)
        self.assertNotEqual(again[0][0], "create")

    def test_ambiguous_owned_route_skips_only_that_model(self):
        # Two distinct owned deployments claim one upstream id under
        # different public names: identity is not proven, so neither is
        # deleted, but the rest of the catalogue still registers.
        existing = [
            self.owned_row("dup-model", "dup-model", "dep-a"),
            self.owned_row("dup-model-copy", "dup-model", "dep-b"),
        ]
        skipped = []
        planned = extra.plan_credential_models(
            "cred", "OpenAI", "https://example.test/v1",
            [{"id": "dup-model", "mode": "chat"},
             {"id": "fresh-model", "mode": "chat"}],
            existing, skipped=skipped,
        )
        self.assertEqual(
            [(action, body["model_name"]) for action, body in planned],
            [("create", "fresh-model")],
        )
        self.assertEqual(len(skipped), 1)
        self.assertEqual(skipped[0]["id"], "dup-model")
        self.assertEqual(skipped[0]["reason"], "ambiguous_auto_synced_route")
        self.assertEqual(sorted(skipped[0]["deployments"]), ["dep-a", "dep-b"])

    def test_exact_owned_duplicate_converges_and_manual_route_survives(self):
        # Same name, route, credential and upstream id, both auto-owned:
        # one route written twice. The extra owned row is deleted; a manual
        # row for another model on the same credential is never touched.
        existing = [
            self.owned_row("dup-model", "dup-model", "dep-a", order=1),
            self.owned_row("dup-model", "dup-model", "dep-b", order=1),
            {
                "model_name": "hand-model",
                "litellm_params": {
                    "model": "openai/hand-model",
                    "litellm_credential_name": "cred",
                },
                "model_info": {"id": "dep-hand", "mode": "chat"},
            },
        ]
        skipped = []
        planned = extra.plan_credential_models(
            "cred", "OpenAI", "https://example.test/v1",
            [{"id": "dup-model", "mode": "chat"},
             {"id": "hand-model", "mode": "chat"},
             {"id": "fresh-model", "mode": "chat"}],
            existing, skipped=skipped,
        )
        deletes = [body for action, body in planned if action == "delete"]
        self.assertEqual(len(deletes), 1)
        self.assertIn(deletes[0]["model_info"]["id"], ("dep-a", "dep-b"))
        self.assertNotEqual(deletes[0]["model_info"]["id"], "dep-hand")
        self.assertIn(
            ("create", "fresh-model"),
            [(action, body["model_name"]) for action, body in planned],
        )
        self.assertEqual(skipped, [])

    def test_external_credential_errors_are_isolated_and_classified(self):
        client = FakeClient()
        client.get = mock.Mock(return_value={"credentials": [
            {"credential_name": "bytez-like"},
            {"credential_name": "down-like"},
            {"credential_name": "good"},
        ]})
        created = []

        def post(path, body, timeout=None):
            created.append((path, body["model_name"]))
            return {"model_id": f"dep-{body['model_name']}"}

        client.post = post

        def discover(_targets):
            return [
                {"credential": "bytez-like", "provider": "BYTEZ",
                 "error": "http_500: BYTEZ"},
                {"credential": "down-like", "provider": "OpenAI",
                 "error": "URLError"},
                {"credential": "good", "provider": "OpenAI",
                 "api_base": "https://example.test/v1",
                 "models": [{"id": "fresh-model", "mode": "chat"}]},
            ]

        with tempfile.TemporaryDirectory() as home:
            report = extra.sync_unused_credentials(
                client, Path(home), [], apply=True, discover=discover,
                probe=lambda *_: "ok",
            )
        creds = report["credentials"]
        self.assertEqual(creds["bytez-like"]["error"], "http_500: BYTEZ")
        self.assertEqual(creds["bytez-like"]["error_kind"], "retryable")
        self.assertEqual(creds["down-like"]["error"], "URLError")
        self.assertEqual(creds["down-like"]["error_kind"], "retryable")
        self.assertEqual(creds["good"]["created"], 1)
        self.assertEqual(created, [("/model/new", "fresh-model")])
        self.assertEqual(report["created"], 1)

    def test_permanent_credential_error_is_classified(self):
        client = FakeClient()
        client.get = mock.Mock(return_value={"credentials": [
            {"credential_name": "bad-key"},
        ]})
        with tempfile.TemporaryDirectory() as home:
            report = extra.sync_unused_credentials(
                client, Path(home), [], apply=True,
                discover=lambda _: [
                    {"credential": "bad-key", "provider": "OpenAI",
                     "error": "http_401: OpenAI"},
                ],
            )
        entry = report["credentials"]["bad-key"]
        self.assertEqual(entry["error_kind"], "permanent")


if __name__ == "__main__":
    unittest.main()
