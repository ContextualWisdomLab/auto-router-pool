import tempfile
import unittest
from pathlib import Path

from auto_router_pool import contracts, tool_claims


def row(name, identifier="dep-1", **info):
    payload = {"id": identifier, "mode": "chat"}
    payload.update(info)
    return {
        "model_name": name,
        "model_info": payload,
        "litellm_params": {"model": "openai/" + name},
    }


def verified(status="supported"):
    return {"status": status, "verified": True, "method": "tool_roundtrip"}


class FakeClient:
    def __init__(self):
        self.patched = []
        self.patch_error = None

    def patch(self, path, body):
        self.patched.append((path, body))
        return {"error_status": self.patch_error}


class NormalizeTest(unittest.TestCase):
    def test_publisher_prefix_and_punctuation_are_folded(self):
        self.assertEqual(
            tool_claims.normalize("anthropic/claude-opus-4.5"), "claude-opus-4-5"
        )
        self.assertEqual(
            tool_claims.normalize("claude-opus-4-5"), "claude-opus-4-5"
        )

    def test_routing_and_effort_suffixes_are_removed(self):
        for name in (
            "gpt-4o-openrouter",
            "gpt-4o-nim",
            "gpt-4o-thinking",
            "gpt-4o-fast",
        ):
            with self.subTest(name=name):
                self.assertEqual(tool_claims.normalize(name), "gpt-4o")

    def test_a_free_variant_is_the_same_model(self):
        self.assertEqual(
            tool_claims.normalize("deepseek/deepseek-r1:free"), "deepseek-r1"
        )

    def test_a_row_offers_every_name_it_knows(self):
        keys = tool_claims.row_keys({
            "model_name": "public-name",
            "model_info": {"base_model": "openai/gpt-4o"},
            "litellm_params": {"model": "azure/gpt-4o-2024"},
        })
        self.assertEqual(keys, ["public-name", "gpt-4o", "gpt-4o-2024"])


class ParserTest(unittest.TestCase):
    def test_models_dev_reads_the_tool_call_flag(self):
        claims, scanned = tool_claims.models_dev_claims({
            "openai": {"models": {
                "gpt-4o": {"id": "gpt-4o", "tool_call": True},
                "o1": {"id": "o1", "tool_call": False},
            }},
        })
        self.assertEqual(scanned, 2)
        self.assertEqual(claims, {"gpt-4o": "openai/gpt-4o"})

    def test_openrouter_requires_tools_in_supported_parameters(self):
        claims, scanned = tool_claims.openrouter_claims({"data": [
            {"id": "qwen/qwen3", "supported_parameters": ["tools", "tool_choice"]},
            {"id": "qwen/qwen2", "supported_parameters": ["temperature"]},
        ]})
        self.assertEqual(scanned, 2)
        self.assertEqual(claims, {"qwen3": "qwen/qwen3"})

    def test_a_pinned_price_row_is_a_claim(self):
        claims, scanned = tool_claims.price_map_claims({
            "anthropic/claude-sonnet-4-5": {
                "mode": "chat", "supports_function_calling": True,
            },
            "openai/embed": {"mode": "embedding", "supports_function_calling": True},
            "openai/no-tools": {"mode": "chat"},
        })
        self.assertEqual(scanned, 2)
        self.assertEqual(claims, {"claude-sonnet-4-5": "anthropic/claude-sonnet-4-5"})


class RefreshTest(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp())
        self.calls = []

    def fetcher(self, payloads):
        def fetch(name):
            self.calls.append(name)
            value = payloads.get(name)
            if isinstance(value, Exception):
                raise value
            return value
        return fetch

    def test_claims_are_cached_and_reused_within_the_ttl(self):
        payloads = {
            "models.dev": {"openai": {"models": {"gpt-4o": {
                "id": "gpt-4o", "tool_call": True}}}},
            "openrouter": {"data": []},
        }
        first = tool_claims.refresh(
            self.home, fetcher=self.fetcher(payloads), prices={}, now=1000.0,
        )
        self.assertFalse(first["cached"])
        self.assertEqual(first["claims"], 1)
        second = tool_claims.refresh(
            self.home, fetcher=self.fetcher(payloads), prices={}, now=1001.0,
        )
        self.assertTrue(second["cached"])
        self.assertEqual(len(self.calls), 2)

    def test_a_failed_source_keeps_its_previous_claims(self):
        first = {
            "models.dev": {"openai": {"models": {"gpt-4o": {
                "id": "gpt-4o", "tool_call": True}}}},
            "openrouter": {"data": []},
        }
        tool_claims.refresh(
            self.home, fetcher=self.fetcher(first), prices={}, now=1000.0,
        )
        failing = {"models.dev": OSError("down"), "openrouter": {"data": []}}
        report = tool_claims.refresh(
            self.home, fetcher=self.fetcher(failing), prices={},
            now=1000.0 + 25 * 3600, force=True,
        )
        self.assertIn("models.dev", report["errors"])
        self.assertEqual(report["claims"], 1)
        # The partial read keeps the previous complete stamp, so the next tick
        # retries the failed source instead of trusting a half-filled cache.
        retry = tool_claims.refresh(
            self.home, fetcher=self.fetcher(failing), prices={},
            now=1000.0 + 26 * 3600,
        )
        self.assertFalse(retry["cached"])

    def test_the_claim_names_every_source_that_agreed(self):
        payloads = {
            "models.dev": {"openai": {"models": {"gpt-4o": {
                "id": "gpt-4o", "tool_call": True}}}},
            "openrouter": {"data": [
                {"id": "openai/gpt-4o", "supported_parameters": ["tools"]},
            ]},
        }
        tool_claims.refresh(
            self.home, fetcher=self.fetcher(payloads), prices={}, now=1000.0,
        )
        claim = tool_claims.claim_for(row("gpt-4o"), tool_claims.index(
            tool_claims.load(self.home)
        ))
        self.assertIsNotNone(claim)
        assert claim is not None
        self.assertEqual(claim["status"], "supported")
        self.assertFalse(claim["verified"])
        self.assertEqual(claim["sources"], ["models.dev", "openrouter"])


class RecordTest(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp())
        tool_claims.refresh(
            self.home,
            fetcher=lambda name: (
                {"openai": {"models": {"gpt-4o": {
                    "id": "gpt-4o", "tool_call": True}}}}
                if name == "models.dev" else {"data": []}
            ),
            prices={}, now=1000.0,
        )

    def test_an_unverified_deployment_gets_the_claim(self):
        client = FakeClient()
        report = tool_claims.record(client, [row("gpt-4o")], self.home, apply=True)
        self.assertEqual(report["patched"], 1)
        path, body = client.patched[0]
        self.assertIn("/model/dep-1/update", path)
        written = body["model_info"]["tool_calling_advertised"]
        self.assertEqual(written["status"], "supported")
        self.assertFalse(written["verified"])
        self.assertEqual(written["sources"], ["models.dev"])

    def test_a_verified_record_is_never_rewritten(self):
        client = FakeClient()
        report = tool_claims.record(
            client, [row("gpt-4o", tool_calling=verified())], self.home, apply=True,
        )
        self.assertEqual(report["verified"], 1)
        self.assertEqual(client.patched, [])

    def test_an_identical_claim_does_not_churn(self):
        tool_claims.record(FakeClient(), [row("gpt-4o")], self.home, apply=True)
        stored = tool_claims.claim_for(
            row("gpt-4o"), tool_claims.index(tool_claims.load(self.home))
        )
        client = FakeClient()
        report = tool_claims.record(
            client, [row("gpt-4o", tool_calling_advertised=stored)],
            self.home, apply=True,
        )
        self.assertEqual(report["unchanged"], 1)
        self.assertEqual(client.patched, [])

    def test_a_retracted_claim_is_withdrawn(self):
        stored = {"status": "supported", "verified": False, "sources": ["models.dev"]}
        client = FakeClient()
        report = tool_claims.record(
            client,
            [row("unlisted", tool_calling_advertised=stored)],
            self.home, apply=True,
        )
        self.assertEqual(report["withdrawn"], 1)
        written = client.patched[0][1]["model_info"]["tool_calling_advertised"]
        self.assertEqual(written["status"], "unknown")

    def test_the_patch_budget_bounds_one_tick(self):
        client = FakeClient()
        rows = [row("gpt-4o", identifier="dep-%d" % index) for index in range(5)]
        report = tool_claims.record(client, rows, self.home, apply=True, limit=2)
        self.assertEqual(report["patched"], 2)
        self.assertEqual(report["deferred"], 3)


class ContractTest(unittest.TestCase):
    def claim(self, status="supported"):
        return {"status": status, "verified": False, "sources": ["models.dev"],
                "matched": {"models.dev": "openai/gpt-4o"}}

    def test_a_directory_claim_does_not_satisfy_tool_contract(self):
        inventory = contracts.inventory([
            row("gpt-4o", tool_calling_advertised=self.claim())
        ])
        self.assertEqual(
            contracts.verdict(contracts.text(tools=True), inventory["gpt-4o"]),
            ["tools_unknown:dep-1"],
        )
        self.assertEqual(contracts.verdict(contracts.text(), inventory["gpt-4o"]), [])
        evidence = inventory["gpt-4o"]["deployments"][0]
        self.assertEqual(evidence["tools"], contracts.UNKNOWN)
        self.assertEqual(evidence["tool_evidence"], contracts.ADVERTISED)
        self.assertEqual(evidence["tool_claim"]["sources"], ["models.dev"])

    def test_a_verified_unsupported_result_beats_a_claim(self):
        inventory = contracts.inventory([
            row("gpt-4o", tool_calling=verified("unsupported"),
                tool_calling_advertised=self.claim())
        ])
        self.assertEqual(
            contracts.verdict(contracts.text(tools=True), inventory["gpt-4o"]),
            ["tools_unsupported:dep-1"],
        )

    def test_a_withdrawn_claim_admits_nothing(self):
        inventory = contracts.inventory([
            row("gpt-4o", tool_calling_advertised=self.claim("unknown"))
        ])
        self.assertEqual(
            contracts.verdict(contracts.text(tools=True), inventory["gpt-4o"]),
            ["tools_unknown:dep-1"],
        )


if __name__ == "__main__":
    unittest.main()
