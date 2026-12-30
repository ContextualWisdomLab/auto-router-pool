"""Acceptance tests for the deployment capability audit (#55).

Fixtures are synthetic rows and a fake gateway: the receipt must account for
every row and every operation cell, and must never turn an unanswered probe into
a capability.
"""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from auto_router_pool import audit
from auto_router_pool.client import TOOL_PROBE_NAME


def row(name, identifier=None, **info):
    model_info = {"id": identifier or f"dep-{name}", "mode": "chat", **info}
    return {
        "model_name": name,
        "litellm_params": {
            "model": f"openai/{name}", "api_base": "https://example.test",
            **({"complexity_router_config": {"tiers": {}}} if name == "auto" else {}),
        },
        "model_info": model_info,
    }


class FakeGateway:
    """A gateway that answers exactly the pins a test names."""

    def __init__(self, answers, headers=None, *, followups=None):
        """Configure responses by deployment, with optional follow-up overrides."""
        self.answers = answers
        self.headers = headers or {}
        self.followups = followups or {}
        self.calls = []

    def post(self, path, body, timeout=None):
        return self._answer(path, body)

    def post_with_headers(self, path, body, timeout=None):
        """Return a body and headers, using a follow-up override when configured."""
        payload = self._answer(path, body)
        model = body.get("model")
        if body.get("tools") and len(body.get("messages") or []) > 1:
            if model in self.followups:
                return self.followups[model]
        return payload, self.headers.get(model, {})

    def _answer(self, path, body):
        self.calls.append((path, body.get("model")))
        if body.get("tools"):
            stated = self.answers.get((body.get("model"), "tools"))
            if stated is not None:
                return stated
            messages = body.get("messages") or []
            if len(messages) == 1:
                return {
                    "choices": [{
                        "message": {
                            "tool_calls": [{
                                "id": "call_1",
                                "function": {
                                    "name": TOOL_PROBE_NAME,
                                    "arguments": json.dumps({"nonce": "auto-pool-tool-probe"}),
                                },
                            }],
                        }
                    }]
                }
            return {"choices": [{"message": {"content": "done"}}]}
        model = body.get("model")
        key = (model, path)
        if key in self.answers:
            return self.answers[key]
        return {"error_status": 404}


class RecordTest(unittest.TestCase):
    def test_every_row_is_one_inventory_entry(self):
        rows = [
            row("alpha", "dep-a"),
            row("alpha", "dep-b"),
            row("beta", "dep-c"),
        ]
        receipt = audit.run(rows, declared_only=True)
        self.assertEqual(receipt["totals"]["registered_rows"], 3)
        self.assertEqual(receipt["totals"]["eligible_rows"], 3)
        self.assertTrue(receipt["totals"]["accounted"])
        # Two deployments under one group stay distinct rows.
        self.assertEqual(len({
            item["deployment"] for item in receipt["rows"]
        }), 3)

    def test_skips_keep_their_reason_and_denominator(self):
        rows = [
            row("auto", "router"),
            row("alias-name", "dep-alias"),
            row("blocked", "dep-blocked", blocked=True),
            {"model_name": "no-id", "litellm_params": {}, "model_info": {"mode": "chat"}},
            row("ok", "dep-ok"),
        ]
        receipt = audit.run(rows, aliases=("alias-name",), declared_only=True)
        reasons = {item["group"]: item["skip"] for item in receipt["rows"]}
        self.assertEqual(reasons["auto"], "router")
        self.assertEqual(reasons["alias-name"], "alias")
        self.assertEqual(reasons["blocked"], "blocked")
        self.assertEqual(reasons["no-id"], "no_deployment_id")
        self.assertIsNone(reasons["ok"])
        self.assertEqual(receipt["totals"]["eligible_rows"], 1)
        self.assertEqual(receipt["totals"]["skipped_rows"], 4)
        self.assertTrue(receipt["totals"]["accounted"])
        self.assertEqual(len(receipt["unknown_rows"]), 4)

    def test_operations_are_cells_not_a_group_summary(self):
        rows = [row("vision", "dep-v", supported_endpoints=["/v1/chat/completions",
                                                           "/v1/images/generations"])]
        receipt = audit.run(rows, declared_only=True)
        cells = receipt["cells"]
        self.assertEqual(
            {(cell["operation"], cell["dimension"]) for cell in cells},
            {("/v1/chat/completions", "output"), ("/v1/chat/completions", "tools"),
             ("/v1/images/generations", "output")},
        )
        self.assertEqual(receipt["totals"]["unknown"], 3)
        self.assertFalse(receipt["coverage"]["complete"])


class ProbeTest(unittest.TestCase):
    def test_receipt_records_pinned_tool_followup(self):
        """Emit tool follow-up diagnostics without changing the verified verdict."""
        path = "/v1/chat/completions"
        final = {"choices": [{"message": {"content": "done"}}]}
        matching = {"x-litellm-model-id": "dep-a"}
        cases = (
            ("headerless success", final, {}, {
                "status": "supported", "reason": "ok", "roundtrip": True,
                "serving_id_missing": True,
            }),
            ("matching identity", final, matching, {
                "status": "supported", "reason": "ok", "roundtrip": True,
            }),
            ("mismatched identity", final, {"x-litellm-model-id": "dep-b"}, {
                "status": "unknown", "reason": "deployment_mismatch",
            }),
            ("headerless error", {"error_status": 400}, {}, {
                "status": "supported", "reason": "ok", "roundtrip": False,
                "followup": "http_400", "serving_id_missing": True,
            }),
        )
        for scenario, payload, headers, expected in cases:
            with self.subTest(scenario=scenario), TemporaryDirectory() as home:
                gateway = FakeGateway(
                    {("dep-a", path): final}, headers={"dep-a": matching},
                    followups={"dep-a": (payload, headers)},
                )
                receipt = audit.run([row("alpha", "dep-a")], gateway)
                report = audit.load(audit.write(receipt, Path(home) / "audit.json"))
                tools = next(cell for cell in report["cells"]
                             if cell["dimension"] == "tools")
                self.assertEqual(gateway.calls, [(path, "dep-a")] * 3)
                self.assertEqual(tools, {
                    "deployment": audit.fingerprint("dep-a"),
                    "operation": path, "dimension": "tools", **expected,
                })

    def test_tools_need_a_verified_roundtrip(self):
        gateway = FakeGateway({
            ("dep-a", "/v1/chat/completions"): {
                "model": "gpt-x", "choices": [{"message": {"content": "ok"}}],
            },
        }, headers={"dep-a": {"x-litellm-model-id": "dep-a"}})
        receipt = audit.run([row("alpha", "dep-a")], gateway)
        statuses = {
            (cell["operation"], cell["dimension"]): cell["status"]
            for cell in receipt["cells"]
        }
        self.assertEqual(statuses[("/v1/chat/completions", "output")], "supported")
        self.assertEqual(statuses[("/v1/chat/completions", "tools")], "supported")
        self.assertTrue(receipt["coverage"]["complete"])

    def test_refusal_is_verified_unsupported_but_rate_limit_is_unknown(self):
        gateway = FakeGateway({
            ("dep-no", "/v1/chat/completions"): {"error_status": 400},
        })

        def answer(path, body, timeout=None):
            if body.get("tools"):
                return {"error_status": 400}
            return {"error_status": 429}

        gateway.post = answer
        gateway.post_with_headers = lambda path, body, timeout=None: (
            answer(path, body), {"x-litellm-model-id": "dep-no"}
        )
        receipt = audit.run([row("beta", "dep-no")], gateway)
        statuses = {
            (cell["operation"], cell["dimension"]): (cell["status"], cell["reason"])
            for cell in receipt["cells"]
        }
        self.assertEqual(statuses[("/v1/chat/completions", "output")],
                         ("unknown", "http_429"))
        self.assertEqual(statuses[("/v1/chat/completions", "tools")],
                         ("unsupported", "http_400"))
        self.assertEqual(receipt["totals"]["unknown"], 1)

    def test_empty_image_payload_is_not_success(self):
        gateway = FakeGateway({
            ("dep-img", "/v1/images/generations"): {"data": []},
            ("dep-img", "/v1/chat/completions"): {"error_status": 400},
        })
        gateway.post = lambda path, body, timeout=None: (
            gateway.answers.get((body.get("model"), path))
            or {"error_status": 400}
        )
        gateway.post_with_headers = lambda path, body, timeout=None: (
            gateway.post(path, body), {}
        )
        receipt = audit.run(
            [row("paint", "dep-img", mode="image_generation",
                 supported_endpoints=["/v1/images/generations"])],
            gateway, paid_media=True,
        )
        cell = next(c for c in receipt["cells"] if c["operation"].startswith("/v1/images"))
        self.assertEqual(cell["status"], "unknown")
        self.assertEqual(cell["reason"], "empty_image_data")

    def test_media_probe_requires_explicit_spend(self):
        gateway = FakeGateway({
            ("dep-img", "/v1/images/generations"): {"data": [{"url": "x"}]},
        })
        row_image = row("paint", "dep-img", mode="image_generation",
                        supported_endpoints=["/v1/images/generations"])
        receipt = audit.run([row_image], gateway)
        cell = receipt["cells"][0]
        self.assertEqual(cell["status"], "unknown")
        self.assertEqual(cell["reason"], "media_requires_opt_in")
        self.assertEqual(gateway.calls, [])

    def test_fallback_answer_is_unknown(self):
        gateway = FakeGateway(
            {("dep-a", "/v1/chat/completions"): {
                "choices": [{"message": {"content": "ok"}}],
            }},
            headers={"dep-a": {"x-litellm-model-id": "dep-other"}},
        )
        receipt = audit.run([row("alpha", "dep-a")], gateway)
        output = next(
            cell for cell in receipt["cells"] if cell["dimension"] == "output"
        )
        self.assertEqual(output["status"], "unknown")
        self.assertTrue(output["reason"].startswith("fallback_"))

    def test_declared_only_never_claims_support(self):
        rows = [row("alpha", "dep-a", supports_function_calling=True)]
        receipt = audit.run(rows, declared_only=True)
        self.assertEqual(receipt["totals"]["verified_supported"], 0)
        self.assertEqual(receipt["totals"]["unknown"], 2)
        self.assertIn("not_probed", {c["reason"] for c in receipt["cells"]})

    def test_limit_leaves_the_rest_unprobed_but_inventoried(self):
        gateway = FakeGateway({
            ("dep-a", "/v1/chat/completions"): {
                "choices": [{"message": {"content": "ok"}}],
            },
        }, headers={"dep-a": {"x-litellm-model-id": "dep-a"}})
        receipt = audit.run([row("alpha", "dep-a"), row("beta", "dep-b")],
                            gateway, limit=1)
        self.assertEqual(receipt["totals"]["registered_rows"], 2)
        self.assertEqual(receipt["coverage"]["rows_probed"], 1)
        self.assertEqual(receipt["totals"]["unknown"], 2)
        self.assertTrue(receipt["totals"]["accounted"])


class EvidenceTest(unittest.TestCase):
    def test_evidence_keeps_unknown_tools_unknown(self):
        receipt = audit.run([row("alpha", "dep-a", supported_endpoints=[
            "/v1/chat/completions"])], declared_only=True)
        evidence = audit.evidence(receipt)
        deployment = evidence["alpha"]["deployments"][0]
        self.assertEqual(deployment["tools"], "unknown")
        self.assertIn("/v1/chat/completions", deployment["operations"])

    def test_evidence_preserves_image_input_evidence(self):
        rows = [row("alpha", "dep-a", supports_vision=True,
                    supported_parameters=["image"])]
        receipt = audit.run(rows, declared_only=True)
        deployment = audit.evidence(receipt)["alpha"]["deployments"][0]
        self.assertTrue(deployment["vision"])
        self.assertEqual(deployment["input"], "supported")
        from auto_router_pool import contracts
        self.assertEqual(
            contracts.verdict(
                contracts.text(vision=True, input=contracts.IMAGE),
                audit.evidence(receipt)["alpha"]),
            [])
        # A row without the explicit token stays unknown through the audit.
        receipt = audit.run(
            [row("alpha", "dep-a", supports_vision=True)], declared_only=True)
        deployment = audit.evidence(receipt)["alpha"]["deployments"][0]
        self.assertEqual(deployment["input"], "unknown")

    def test_verified_cell_is_the_only_source_of_tool_support(self):
        gateway = FakeGateway({
            ("dep-a", "/v1/chat/completions"): {
                "choices": [{"message": {"content": "ok"}}],
            },
        }, headers={"dep-a": {"x-litellm-model-id": "dep-a"}})
        receipt = audit.run([row("alpha", "dep-a", supports_function_calling=True)],
                            gateway)
        evidence = audit.evidence(receipt)
        self.assertEqual(evidence["alpha"]["deployments"][0]["tools"], "supported")

    def test_apply_writes_only_verified_records(self):
        gateway = FakeGateway({
            ("dep-a", "/v1/chat/completions"): {
                "choices": [{"message": {"content": "ok"}}],
            },
            ("dep-b", "/v1/chat/completions"): {"error_status": 429},
            ("dep-b", "tools"): {"error_status": 429},
        }, headers={"dep-a": {"x-litellm-model-id": "dep-a"}})
        rows = [
            row("alpha", "dep-a"),
            row("beta", "dep-b", supports_function_calling=True),
        ]
        receipt = audit.run(rows, gateway)
        written, count = audit.apply(rows, receipt)
        self.assertEqual(count, 1)
        self.assertEqual(written[0]["model_info"]["tool_calling"]["status"], "supported")
        self.assertNotIn("tool_calling", written[1]["model_info"])

    def test_public_receipt_does_not_name_a_live_deployment(self):
        rows = [row("alpha", "live-deployment-id-123")]
        receipt = audit.run(rows, declared_only=True)
        encoded = json.dumps(receipt)
        self.assertNotIn("live-deployment-id-123", encoded)
        self.assertNotIn("example.test", encoded)


class CliTest(unittest.TestCase):
    def test_receipt_flag_is_accepted(self):
        from auto_router_pool.cli import parse_args

        args = parse_args(["--audit-receipt", "receipt.json"])
        self.assertEqual(str(args.audit_receipt), "receipt.json")
        self.assertTrue(parse_args(["--audit"]).audit)


class AuditVisionEvidenceTest(unittest.TestCase):
    def test_audit_evidence_preserves_vision_support_for_contract_checks(self):
        row = {
            "model_name": "vision-model",
            "litellm_params": {"model": "openai/vision-model"},
            "model_info": {
                "id": "dep-v",
                "mode": "chat",
                "supports_vision": True,
                "supported_parameters": ["image"],
                "tool_calling": {"status": "supported", "verified": True},
            },
        }
        from auto_router_pool import contracts

        receipt = audit.run([row])
        evidence = audit.evidence(receipt)
        self.assertTrue(evidence["vision-model"]["deployments"][0]["vision"])
        contract = contracts.text(tools=True, vision=True)
        self.assertEqual(contracts.verdict(contract, evidence["vision-model"]), [])

    def test_audit_evidence_rejects_a_row_without_vision_and_reads_modalities(self):
        from auto_router_pool import contracts

        def chat_row(name, deployment, **info):
            return {
                "model_name": name,
                "litellm_params": {"model": "openai/" + name},
                "model_info": {
                    "id": deployment,
                    "mode": "chat",
                    "tool_calling": {"status": "supported", "verified": True},
                    **info,
                },
            }

        rows = [
            chat_row("text-only", "dep-t"),
            # No supported_parameters token: the modalities alone must
            # carry the vision evidence, or this fixture would pass on
            # the parameter path and never test the modalities path.
            chat_row("image-input", "dep-i", input_modalities=["text", "image"]),
        ]
        evidence = audit.evidence(audit.run(rows))
        contract = contracts.text(tools=True, vision=True)

        blind = evidence["text-only"]
        self.assertIs(blind["deployments"][0]["vision"], False)
        reasons = contracts.verdict(contract, blind)
        self.assertEqual(
            [r for r in reasons if r.startswith("vision_unsupported:")],
            ["vision_unsupported:%s" % blind["deployments"][0]["deployment"]],
        )

        seeing = evidence["image-input"]
        self.assertIs(seeing["deployments"][0]["vision"], True)
        self.assertEqual(contracts.verdict(contract, seeing), [])


if __name__ == "__main__":
    unittest.main()
