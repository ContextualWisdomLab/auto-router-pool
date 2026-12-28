"""Security boundaries for stored credential model discovery."""
from __future__ import annotations

from contextlib import redirect_stdout
from io import BytesIO, StringIO
import json
import subprocess
import unittest
from types import ModuleType, SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

from auto_router_pool.stored_credentials import DISCOVERY_SCRIPT, discover_model_ids


BASE = "https://provider.example/api/v1"


def completed(payload: object) -> SimpleNamespace:
    return SimpleNamespace(returncode=0, stdout=json.dumps(payload))


class StoredCredentialDiscoveryTest(unittest.TestCase):
    def test_discovery_returns_deduplicated_model_ids_and_only_passes_configured_origin(self):
        runner = Mock(return_value=completed({"models": ["a", "b", "a"]}))

        self.assertEqual(discover_model_ids("credential", BASE, runner=runner), ["a", "b"])

        command = runner.call_args.kwargs
        self.assertEqual(command["input"], DISCOVERY_SCRIPT)
        self.assertIn(
            "STORED_CREDENTIAL_BASE=https://provider.example/api/v1",
            runner.call_args.args[0],
        )

    def test_discovery_rejects_unsafe_configured_origins(self):
        for base in (
            "https://user:password@provider.example/api/v1",
            "https://provider.example/api/v1?redirect=https://attacker.example",
            "https://provider.example/api/v1#fragment",
            "file:///tmp/provider",
            "https://provider.example:bad/api/v1",
        ):
            with self.subTest(base=base):
                runner = Mock()
                with self.assertRaisesRegex(ValueError, "provider_base_unconfigured"):
                    discover_model_ids("credential", base, runner=runner)
                runner.assert_not_called()

    def test_discovery_exposes_only_allowlisted_error_categories_and_statuses(self):
        for payload, expected in (
            ({"error": "provider_unreachable"}, "provider_unreachable"),
            ({"error": "credential_missing_or_ambiguous"}, "credential_missing_or_ambiguous"),
            ({"error_status": 503}, "provider_http_503"),
        ):
            with self.subTest(payload=payload):
                runner = Mock(return_value=completed(payload))
                with self.assertRaisesRegex(RuntimeError, expected):
                    discover_model_ids("credential", BASE, runner=runner)

    def test_discovery_rejects_unallowlisted_error_replies(self):
        for payload in (
            {"error": "attacker-controlled-secret"},
            {"error_status": 418},
            {"error_status": "503"},
            {"error_status": True},
        ):
            with self.subTest(payload=payload):
                runner = Mock(return_value=completed(payload))
                with self.assertRaisesRegex(RuntimeError, "stored_credential_reply_invalid"):
                    discover_model_ids("credential", BASE, runner=runner)

    def test_discovery_script_decrypts_api_base_and_blocks_origin_confusion(self):
        self.assertIn(
            "base_value = decrypt(stored_base) if stored_base else configured_base",
            DISCOVERY_SCRIPT,
        )
        self.assertIn("origin(stored) != origin(configured)", DISCOVERY_SCRIPT)
        self.assertIn(
            'urlunsplit((parsed.scheme, parsed.netloc, request_path, "", ""))',
            DISCOVERY_SCRIPT,
        )
        self.assertNotIn('base + "/v1/models"', DISCOVERY_SCRIPT)
        self.assertIn("HTTPRedirectHandler", DISCOVERY_SCRIPT)
        self.assertIn("return None", DISCOVERY_SCRIPT)

    def test_missing_credential_and_nonstring_base_refuse_before_runner(self):
        """Configuration failures cannot send an authenticated discovery request."""
        runner = Mock()
        with self.assertRaisesRegex(ValueError, "credential_name_unconfigured"):
            discover_model_ids("  ", BASE, runner=runner)
        with self.assertRaisesRegex(ValueError, "provider_base_unconfigured"):
            discover_model_ids("credential", cast(Any, None), runner=runner)
        runner.assert_not_called()

    def test_runner_timeout_and_unavailable_are_stable_without_secret_details(self):
        """Process failures expose categories rather than exception text."""
        for error, category in (
            (subprocess.TimeoutExpired("private command", 1), "stored_credential_discovery_timeout"),
            (OSError("private host detail"), "stored_credential_discovery_unavailable"),
        ):
            with self.subTest(category=category):
                with self.assertRaisesRegex(RuntimeError, "^" + category + "$"):
                    discover_model_ids("credential", BASE, runner=Mock(side_effect=error))

    def test_malformed_reply_shapes_cannot_become_a_model_catalogue(self):
        """Invalid JSON, nonobjects and nonstring identifiers all fail closed."""
        replies = ["not json", "null", "[]", '{"models": null}', '{"models": ["valid", 4]}']
        for reply in replies:
            with self.subTest(reply=reply):
                runner = Mock(return_value=SimpleNamespace(returncode=0, stdout=reply))
                with self.assertRaisesRegex(RuntimeError, "^stored_credential_reply_invalid$"):
                    discover_model_ids("credential", BASE, runner=runner)

    def test_explicit_and_runtime_container_selection_preserve_model_ids(self):
        """Container choice is configuration; discovery does not invent model IDs."""
        for configured, explicit, expected in (
            ("runtime-gateway", None, "runtime-gateway"),
            ("  ", None, "agent-gateway-litellm-1"),
            ("runtime-gateway", "selected-gateway", "selected-gateway"),
        ):
            with self.subTest(expected=expected), patch.dict("os.environ", {"LITELLM_CONTAINER": configured}):
                runner = Mock(return_value=completed({"models": []}))
                self.assertEqual(discover_model_ids("credential", BASE, container=explicit, runner=runner), [])
                self.assertEqual(runner.call_args.args[0][-3:], [expected, "python", "-"])

    def test_in_container_script_enforces_credential_origin_and_read_only_lookup(self):
        """Execute the real discovery script against isolated database/HTTP doubles."""
        import urllib.error
        import urllib.request

        for values, expected in (
            ({"api_key": "fixture-key", "api_base": BASE}, {"models": ["a"]}),
            ({"api_key": "fixture-key", "api_base": "https://foreign.example/v1"},
             {"error": "provider_base_unconfigured"}),
            ({"api_key": None}, {"error": "credential_key_unavailable"}),
        ):
            with self.subTest(expected=expected):
                query = Mock(return_value=SimpleNamespace(fetchall=lambda: [(values,)]))
                connection = Mock()
                connection.__enter__ = Mock(return_value=SimpleNamespace(execute=query))
                connection.__exit__ = Mock(return_value=False)
                connect = Mock(return_value=connection)
                psycopg = ModuleType("psycopg")
                setattr(psycopg, "connect", connect)
                nacl = ModuleType("nacl")
                secret = ModuleType("nacl.secret")
                box = SimpleNamespace(decrypt=Mock(side_effect=ValueError("plaintext fixture")))
                setattr(secret, "SecretBox", lambda _: box)
                setattr(nacl, "secret", secret)
                opener = Mock()
                opener.open.return_value = BytesIO(b'{"data":[{"id":"a"}]}')
                output = StringIO()
                with patch.dict("sys.modules", {"psycopg": psycopg, "nacl": nacl, "nacl.secret": secret}), patch.dict("os.environ", {
                    "STORED_CREDENTIAL_NAME": "fixture", "STORED_CREDENTIAL_BASE": BASE,
                    "DATABASE_URL": "postgresql://localhost/fixture?not-a-secret=value",
                    "LITELLM_SALT_KEY": "fixture-salt",
                }), patch.object(urllib.request, "build_opener", return_value=opener), redirect_stdout(output):
                    try:
                        exec(compile(DISCOVERY_SCRIPT, "stored-credential-discovery", "exec"), {})
                    except SystemExit as error:
                        self.assertEqual(error.code, 0)
                self.assertEqual(json.loads(output.getvalue()), expected)
                self.assertIn("default_transaction_read_only=on", connect.call_args.kwargs["options"])
                self.assertEqual(query.call_args.args[1], ("fixture",))
                if "error" in expected:
                    opener.open.assert_not_called()
                else:
                    request = opener.open.call_args.args[0]
                    self.assertEqual(request.full_url, BASE + "/models")
                    self.assertEqual(request.get_header("Authorization"), "Bearer fixture-key")
                self.assertNotIn("fixture-key", output.getvalue())

    def test_discovery_maps_nonzero_runner_exit_without_leaking_output(self):
        runner = Mock(
            return_value=subprocess.CompletedProcess(
                args=["docker"], returncode=1, stdout="secret upstream response"
            )
        )

        with self.assertRaisesRegex(RuntimeError, "stored_credential_discovery_failed"):
            discover_model_ids("credential", BASE, runner=runner)

        self.assertNotIn("secret upstream response", str(runner.call_args))


if __name__ == "__main__":
    unittest.main()
