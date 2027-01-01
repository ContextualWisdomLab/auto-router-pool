import copy
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

from auto_router_pool import quarantine, rate_limit

try:
    from hypothesis import given, settings
    from hypothesis import strategies as st
    _HAS_HYPOTHESIS = True
except ImportError:  # pragma: no cover - the property test is skipped without it
    given = settings = st = None
    _HAS_HYPOTHESIS = False


class GatewayClient:
    """A fake gateway that merges a PATCH the way LiteLLM does: None is dropped.

    It keeps its own copy of the registry, so what the sweep believes in memory
    and what the gateway stored can be compared.
    """

    def __init__(self, rows):
        self.rows = copy.deepcopy(rows)
        self.calls = []

    def post(self, path, body, timeout=None):
        self.calls.append(("POST", path, body))
        for row in self.rows:
            info = row["model_info"]
            if info.get("id") == body.get("model_id"):
                info["blocked"] = path == "/model/block"
        return {}

    def patch(self, path, body):
        self.calls.append(("PATCH", path, body))
        deployment = path.split("/")[2]
        for row in self.rows:
            if row["model_info"].get("id") == deployment:
                row["model_info"].update(
                    {k: v for k, v in body["model_info"].items() if v is not None}
                )
        return {}


class FakeClient:
    def __init__(self):
        self.calls = []

    def post(self, path, body, timeout=None):
        self.calls.append(("POST", path, body))
        return {}

    def patch(self, path, body):
        self.calls.append(("PATCH", path, body))
        return {}

    def get(self, path):
        self.calls.append(("GET", path, {}))
        return {"data": []}


class SweepMutationClient(FakeClient):
    def __init__(self, rows, *, patch_error=None, patch_raises=False, block_error=None,
                 rollback_error=None, rollback_raises=False,
                 rollback_applies=True, retry_marker_applies=True):
        super().__init__()
        self.registry = deepcopy(rows)
        self.patch_error = patch_error
        self.patch_raises = patch_raises
        self.block_error = block_error
        self.rollback_error = rollback_error
        self.rollback_raises = rollback_raises
        self.rollback_applies = rollback_applies
        self.retry_marker_applies = retry_marker_applies
        self.marker_writes = 0

    def post(self, path, body, timeout=None):
        super().post(path, body, timeout)
        deployment = body["model_id"]
        target = next(r["model_info"] for r in self.registry
                      if r["model_info"]["id"] == deployment)
        if path == "/model/block":
            target["blocked"] = True
            if isinstance(self.block_error, BaseException):
                raise self.block_error
            return {"error_status": self.block_error} if self.block_error else {}
        if path == "/model/unblock":
            if self.rollback_applies:
                target["blocked"] = False
            if self.rollback_raises:
                raise OSError("unblock outcome unknown")
            if self.rollback_error:
                return {"error_status": self.rollback_error}
        return {}

    def patch(self, path, body):
        super().patch(path, body)
        deployment = path.split("/")[2]
        target = next(r["model_info"] for r in self.registry
                      if r["model_info"]["id"] == deployment)
        marker_value = body["model_info"].get(quarantine.MARKER)
        if marker_value:
            self.marker_writes += 1
            if self.marker_writes == 1:
                if self.patch_raises:
                    raise OSError("marker persistence failed")
                if self.patch_error is not None:
                    return {"error_status": self.patch_error}
            if self.marker_writes > 1 and not self.retry_marker_applies:
                return {"error_status": 503}
        target.update(body["model_info"])
        return {}

    def get(self, path):
        self.calls.append(("GET", path, None))
        return {"data": deepcopy(self.registry)}


class StaleReplicaClient(SweepMutationClient):
    """The first ``stale_gets`` readbacks come from a replica that has not reloaded."""

    def __init__(self, rows, stale_info, *, stale_gets=1, **kwargs):
        super().__init__(rows, **kwargs)
        self.stale_info = stale_info
        self.stale_gets = stale_gets

    def get(self, path):
        data = super().get(path)["data"]
        if self.stale_gets > 0:
            self.stale_gets -= 1
            for entry in data:
                if entry["model_info"]["id"] in self.stale_info:
                    entry["model_info"] = deepcopy(self.stale_info[entry["model_info"]["id"]])
        return {"data": data}


def row(name, mid, blocked=False, marked=False, window=400000):
    info = {"id": mid, "mode": "chat", "blocked": blocked, "max_input_tokens": window}
    if marked:
        info[quarantine.MARKER] = True
    return {"model_name": name, "litellm_params": {"model": "openai/" + name},
            "model_info": info}


def budget_row(name, mid, credential="cred", blocked=False, marked=False, order=1,
               mode="chat"):
    info = {"id": mid, "mode": mode, "blocked": blocked}
    if marked:
        info[quarantine.BUDGET_MARKER] = True
    return {
        "model_name": name,
        "litellm_params": {"litellm_credential_name": credential, "order": order},
        "model_info": info,
    }


class BudgetSweepTest(unittest.TestCase):
    def test_budget_exceeded_blocks_every_deployment_sharing_the_credential(self):
        rows = [budget_row("a", "1"), budget_row("b", "2", order=2)]
        client = FakeClient()
        actions = quarantine.budget_sweep(
            client, rows, lambda mid: "budget_exceeded", apply=True
        )
        self.assertEqual([item["action"] for item in actions], ["blocked", "blocked"])
        self.assertTrue(all(
            row["model_info"]["blocked"]
            and row["model_info"][quarantine.BUDGET_MARKER]
            for row in rows
        ))
        self.assertEqual(
            [call[1] for call in client.calls if call[0] == "POST"],
            ["/model/block", "/model/block"],
        )
        self.assertEqual(
            [call[1] for call in client.calls if call[0] == "PATCH"],
            ["/model/1/update", "/model/2/update"],
        )

    def test_an_already_marked_deployment_is_left_alone(self):
        rows = [budget_row("a", "1", blocked=True, marked=True)]
        client = FakeClient()
        self.assertEqual(
            quarantine.budget_sweep(
                client, rows, lambda mid: "budget_exceeded", apply=True
            ),
            [],
        )
        self.assertEqual(client.calls, [])

    def test_an_already_blocked_deployment_is_adopted_without_blocking_again(self):
        rows = [budget_row("a", "1", blocked=True)]
        client = FakeClient()
        actions = quarantine.budget_sweep(
            client, rows, lambda mid: "budget_exceeded", apply=True
        )
        self.assertEqual(actions[0]["action"], "adopted")
        self.assertNotIn("/model/block", [call[1] for call in client.calls])
        self.assertIn(
            ("PATCH", "/model/1/update", {"model_info": {quarantine.BUDGET_MARKER: True}}),
            client.calls,
        )

    def test_recovery_unblocks_only_our_budget_marks(self):
        rows = [
            budget_row("a", "1", blocked=True, marked=True),
            budget_row("b", "2", blocked=True),
        ]
        client = FakeClient()
        actions = quarantine.budget_sweep(client, rows, lambda mid: "ok", apply=True)
        self.assertEqual(actions, [{
            "model": "a", "deployment": "1",
            "action": "unblocked", "reason": "budget_recovered",
        }])
        self.assertFalse(rows[0]["model_info"]["blocked"])
        self.assertFalse(rows[0]["model_info"][quarantine.BUDGET_MARKER])
        self.assertTrue(rows[1]["model_info"]["blocked"])
        self.assertEqual(
            [call[2] for call in client.calls if call[1] == "/model/unblock"],
            [{"model_id": "1"}],
        )

    def test_budget_recovery_preserves_manual_and_triage_blocks(self):
        rows = [budget_row("a", "1", blocked=True, marked=True),
                budget_row("b", "2", blocked=True, marked=True)]
        for deployment, marker in zip(rows, (quarantine.CLIPROXY_MANUAL_BLOCK,
                                              quarantine.TRIAGE_MARKER)):
            deployment["model_info"][marker] = True
        client = FakeClient()
        actions = quarantine.budget_sweep(client, rows, lambda mid: "ok", apply=True)
        self.assertEqual([action["action"] for action in actions], ["cleared", "cleared"])
        self.assertTrue(all(deployment["model_info"]["blocked"] for deployment in rows))
        self.assertNotIn("/model/unblock", [call[1] for call in client.calls])

    def test_another_failure_changes_nothing(self):
        rows = [budget_row("a", "1")]
        self.assertEqual(
            quarantine.budget_sweep(
                FakeClient(), rows, lambda mid: "unhealthy", apply=True
            ),
            [],
        )
        self.assertFalse(rows[0]["model_info"]["blocked"])

    def test_a_preview_writes_nothing(self):
        rows = [budget_row("a", "1")]
        client = FakeClient()
        actions = quarantine.budget_sweep(client, rows, lambda mid: "budget_exceeded")
        self.assertEqual(actions[0]["action"], "blocked")
        self.assertEqual(client.calls, [])

    def test_mixed_credential_splits_zero_cost_and_paid_buckets(self):
        free_row = budget_row("model-alpha", "free-1", credential="OpenRouter")
        free_row["model_info"].update({"input_cost_per_token": 0.0, "output_cost_per_token": 0.0})
        paid_row = budget_row("model-beta", "paid-1", credential="OpenRouter", order=2)
        paid_row["model_info"].update({"input_cost_per_token": 2e-7, "output_cost_per_token": 6e-7})
        client = FakeClient()

        def health(mid):
            return "credits_exhausted" if mid == "paid-1" else "ok"

        actions = quarantine.budget_sweep(client, [free_row, paid_row], health, apply=True)
        self.assertEqual(actions, [{
            "model": "model-beta", "deployment": "paid-1",
            "action": "blocked", "reason": "credits_exhausted",
        }])
        self.assertFalse(free_row["model_info"]["blocked"])
        self.assertTrue(paid_row["model_info"]["blocked"])
        self.assertTrue(paid_row["model_info"][quarantine.BUDGET_MARKER])

    def test_unhealthy_bad_canary_falls_through_to_next_group_in_bucket(self):
        bad_ocr = budget_row("mistral-ocr-3", "ocr-1", credential="Mistral")
        bad_ocr["model_info"]["max_input_tokens"] = None
        chat_a = budget_row("codestral-latest", "chat-1", credential="Mistral")
        chat_a["model_info"]["max_input_tokens"] = 256000
        chat_b = budget_row("ministral-8b-latest", "chat-2", credential="Mistral")
        chat_b["model_info"]["max_input_tokens"] = 256000
        client = FakeClient()
        probed = []

        def health(mid):
            probed.append(mid)
            # Even if first chat canary returns unhealthy, second proves exhaustion.
            if mid == "chat-1":
                return "unhealthy"
            if mid == "chat-2":
                return "credits_exhausted"
            return "unhealthy"

        actions = quarantine.budget_sweep(
            client, [bad_ocr, chat_a, chat_b], health, apply=True
        )
        # Valid-window chat models are probed ahead of the unconfigured OCR row.
        self.assertEqual(probed, ["chat-1", "chat-2"])
        self.assertEqual(len(actions), 3)
        self.assertTrue(all(a["action"] == "blocked" and a["reason"] == "credits_exhausted" for a in actions))
        self.assertTrue(all(r["model_info"]["blocked"] for r in (bad_ocr, chat_a, chat_b)))


    def test_free_bucket_credit_exhausted_deployment_does_not_block_healthy_siblings(self):
        mispriced = budget_row("gemma-4-26b-a4b-it", "el-1", credential="experientiallabs-shared")
        mispriced["model_info"].update({"input_cost_per_token": 0.0, "output_cost_per_token": 0.0})
        healthy_chat = budget_row("gemma-4-31b-it", "el-2", credential="experientiallabs-shared")
        healthy_chat["model_info"].update({"input_cost_per_token": 0.0, "output_cost_per_token": 0.0})
        healthy_decision = budget_row(
            "gpt-6-luna-decisions:free", "el-3", credential="experientiallabs-shared", mode="decisions"
        )
        healthy_decision["model_info"].update({"input_cost_per_token": 0.0, "output_cost_per_token": 0.0})
        client = FakeClient()

        def health(mid):
            return "credits_exhausted" if mid == "el-1" else "ok"

        actions = quarantine.budget_sweep(
            client, [mispriced, healthy_chat, healthy_decision], health, apply=True
        )
        self.assertEqual(actions, [{
            "model": "gemma-4-26b-a4b-it", "deployment": "el-1",
            "action": "blocked", "reason": "credits_exhausted",
        }])
        self.assertTrue(mispriced["model_info"]["blocked"])
        self.assertTrue(mispriced["model_info"][quarantine.BUDGET_MARKER])
        self.assertFalse(healthy_chat["model_info"]["blocked"])
        self.assertFalse(healthy_chat["model_info"].get(quarantine.BUDGET_MARKER, False))
        self.assertFalse(healthy_decision["model_info"]["blocked"])
        self.assertFalse(healthy_decision["model_info"].get(quarantine.BUDGET_MARKER, False))

    def test_free_bucket_recovery_unblocks_only_healthy_siblings(self):
        credit_fail = budget_row(
            "gemma-4-26b-a4b-it", "el-1", credential="experientiallabs-shared",
            blocked=True, marked=True,
        )
        healthy_chat = budget_row(
            "gemma-4-31b-it", "el-2", credential="experientiallabs-shared",
            blocked=True, marked=True,
        )
        healthy_decision = budget_row(
            "gpt-6-luna-decisions:free", "el-3", credential="experientiallabs-shared",
            blocked=True, marked=True, mode="decisions",
        )
        permission_fail = budget_row(
            "ergo-1.0:free", "el-4", credential="experientiallabs-shared",
            blocked=True, marked=True,
        )
        for item in (credit_fail, healthy_chat, healthy_decision, permission_fail):
            item["model_info"].update({"input_cost_per_token": 0.0, "output_cost_per_token": 0.0})
        client = FakeClient()
        responses = {
            "el-1": "credits_exhausted",
            "el-2": "ok",
            "el-3": "ok",
            "el-4": "unhealthy",
        }
        actions = quarantine.budget_sweep(
            client, [credit_fail, healthy_chat, healthy_decision, permission_fail],
            lambda mid: responses[mid], apply=True,
        )
        self.assertEqual(
            [(a["model"], a["action"], a["reason"]) for a in actions],
            [
                ("gemma-4-31b-it", "unblocked", "budget_recovered"),
                ("gpt-6-luna-decisions:free", "unblocked", "budget_recovered"),
            ],
        )
        self.assertTrue(credit_fail["model_info"]["blocked"])
        self.assertTrue(credit_fail["model_info"][quarantine.BUDGET_MARKER])
        self.assertFalse(healthy_chat["model_info"]["blocked"])
        self.assertFalse(healthy_chat["model_info"][quarantine.BUDGET_MARKER])
        self.assertFalse(healthy_decision["model_info"]["blocked"])
        self.assertFalse(healthy_decision["model_info"][quarantine.BUDGET_MARKER])
        self.assertTrue(permission_fail["model_info"]["blocked"])
        self.assertTrue(permission_fail["model_info"][quarantine.BUDGET_MARKER])

    def test_free_bucket_deduplicates_probes_for_shared_deployment_id(self):
        primary = budget_row("gpt-6-luna-decisions", "el-dec", credential="experientiallabs-shared", mode="decisions")
        alias = budget_row("gpt-6-luna-decisions:free", "el-dec", credential="experientiallabs-shared", mode="decisions")
        for item in (primary, alias):
            item["model_info"].update({"input_cost_per_token": 0.0, "output_cost_per_token": 0.0})
        probed = []
        client = FakeClient()

        def health(mid):
            probed.append(mid)
            return "credits_exhausted"

        actions = quarantine.budget_sweep(client, [primary, alias], health, apply=True)
        self.assertEqual(probed, ["el-dec"])
        self.assertEqual(len(actions), 1)
        self.assertTrue(primary["model_info"]["blocked"])
        self.assertTrue(alias["model_info"]["blocked"])
        self.assertTrue(alias["model_info"][quarantine.BUDGET_MARKER])
        self.assertEqual([call[1] for call in client.calls if call[0] == "POST"], ["/model/block"])

    def test_free_bucket_recovery_preserves_other_block_markers(self):
        marked = budget_row("gemma-4-31b-it", "el-2", credential="experientiallabs-shared", blocked=True, marked=True)
        marked["model_info"].update({
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
            quarantine.TRIAGE_MARKER: True,
        })
        client = FakeClient()
        actions = quarantine.budget_sweep(client, [marked], lambda mid: "ok", apply=True)
        self.assertEqual(actions, [{
            "model": "gemma-4-31b-it", "deployment": "el-2",
            "action": "cleared", "reason": "budget_recovered",
        }])
        self.assertTrue(marked["model_info"]["blocked"])
        self.assertFalse(marked["model_info"][quarantine.BUDGET_MARKER])
        self.assertNotIn("/model/unblock", [call[1] for call in client.calls])


    def test_free_bucket_recovery_preserves_structure_block_marker(self):
        marked = budget_row("gemma-4-31b-it", "el-2", credential="experientiallabs-shared", blocked=True, marked=True)
        marked["model_info"].update({
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
            quarantine.STRUCTURE_MARKER: True,
        })
        client = FakeClient()
        actions = quarantine.budget_sweep(client, [marked], lambda mid: "ok", apply=True)
        self.assertEqual(actions, [{
            "model": "gemma-4-31b-it", "deployment": "el-2",
            "action": "cleared", "reason": "budget_recovered",
        }])
        self.assertTrue(marked["model_info"]["blocked"])
        self.assertFalse(marked["model_info"][quarantine.BUDGET_MARKER])
        self.assertTrue(marked["model_info"][quarantine.STRUCTURE_MARKER])
        self.assertNotIn("/model/unblock", [call[1] for call in client.calls])

    def test_unblock_failure_preserves_budget_marker_for_retry(self):
        marked = budget_row("gemma-4-31b-it", "el-2", credential="experientiallabs-shared", blocked=True, marked=True)
        marked["model_info"].update({"input_cost_per_token": 0.0, "output_cost_per_token": 0.0})

        class FailingUnblockClient(FakeClient):
            def post(self, path, body):
                self.calls.append(("POST", path, body))
                return {"error_status": 502}

        client = FailingUnblockClient()
        actions = quarantine.budget_sweep(client, [marked], lambda mid: "ok", apply=True)
        self.assertEqual(actions, [{
            "model": "gemma-4-31b-it", "deployment": "el-2",
            "action": "failed", "detail": "unblock_502",
        }])
        self.assertTrue(marked["model_info"]["blocked"])
        self.assertTrue(marked["model_info"][quarantine.BUDGET_MARKER])
        self.assertEqual([call[0] for call in client.calls], ["POST"])

    def test_patch_failure_reports_failed_and_does_not_suppress_retry(self):
        primary = budget_row("gemma-4-26b-a4b-it", "el-1", credential="experientiallabs-shared")
        alias = budget_row("gemma-4-26b-a4b-it-alias", "el-1", credential="experientiallabs-shared")
        for item in (primary, alias):
            item["model_info"].update({"input_cost_per_token": 0.0, "output_cost_per_token": 0.0})

        class FlakyPatchClient(FakeClient):
            def __init__(self):
                super().__init__()
                self.patch_calls = 0

            def patch(self, path, body):
                self.calls.append(("PATCH", path, body))
                self.patch_calls += 1
                if self.patch_calls == 1:
                    return {"error_status": 500}
                return {}

        client = FlakyPatchClient()
        actions = quarantine.budget_sweep(client, [primary, alias], lambda mid: "credits_exhausted", apply=True)
        self.assertEqual(actions[0], {
            "model": "gemma-4-26b-a4b-it", "deployment": "el-1",
            "action": "failed", "detail": "metadata_500",
        })
        self.assertTrue(primary["model_info"]["blocked"])
        self.assertFalse(primary["model_info"].get(quarantine.BUDGET_MARKER, False))
        self.assertEqual(actions[1], {
            "model": "gemma-4-26b-a4b-it-alias", "deployment": "el-1",
            "action": "blocked", "reason": "credits_exhausted",
        })
        self.assertTrue(alias["model_info"][quarantine.BUDGET_MARKER])

    def test_recovery_patch_failure_keeps_budget_marker_for_retry(self):
        marked = budget_row("gemma-4-31b-it", "el-2", credential="experientiallabs-shared", blocked=True, marked=True)
        marked["model_info"].update({
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
            quarantine.TRIAGE_MARKER: True,
        })

        class FailingPatchClient(FakeClient):
            def patch(self, path, body):
                self.calls.append(("PATCH", path, body))
                return {"error_status": 503}

        client = FailingPatchClient()
        actions = quarantine.budget_sweep(client, [marked], lambda mid: "ok", apply=True)
        self.assertEqual(actions, [{
            "model": "gemma-4-31b-it", "deployment": "el-2",
            "action": "failed", "detail": "metadata_503",
        }])
        self.assertTrue(marked["model_info"]["blocked"])
        self.assertTrue(marked["model_info"][quarantine.BUDGET_MARKER])


    def test_mixed_paid_bucket_does_not_bulk_unblock_when_blocked_canary_still_exhausted(self):
        exempt_ok = budget_row(
            "deepseek-flash-latest", "el-ok", credential="experientiallabs-shared",
            blocked=False, marked=False,
        )
        exhausted_a = budget_row(
            "claude-opus-5-5", "el-paid-1", credential="experientiallabs-shared",
            blocked=True, marked=True,
        )
        exhausted_b = budget_row(
            "gpt-6-luna-decisions", "el-paid-2", credential="experientiallabs-shared",
            blocked=True, marked=True, mode="decisions",
        )
        for item in (exempt_ok, exhausted_a, exhausted_b):
            item["model_info"].update({"input_cost_per_token": 3e-7, "output_cost_per_token": 1.2e-6})
        client = FakeClient()
        probed = []

        def health(mid):
            probed.append(mid)
            return "ok" if mid == "el-ok" else "credits_exhausted"

        actions = quarantine.budget_sweep(
            client, [exempt_ok, exhausted_a, exhausted_b], health, apply=True
        )
        self.assertEqual(probed, ["el-ok", "el-paid-1", "el-paid-2"])
        self.assertEqual(actions, [])
        self.assertFalse(exempt_ok["model_info"]["blocked"])
        self.assertTrue(exhausted_a["model_info"]["blocked"])
        self.assertTrue(exhausted_a["model_info"][quarantine.BUDGET_MARKER])
        self.assertTrue(exhausted_b["model_info"]["blocked"])
        self.assertTrue(exhausted_b["model_info"][quarantine.BUDGET_MARKER])
        self.assertEqual(client.calls, [])

    def test_mixed_paid_bucket_recovers_when_blocked_canary_returns_ok(self):
        exempt_ok = budget_row(
            "deepseek-flash-latest", "el-ok", credential="experientiallabs-shared",
            blocked=False, marked=False,
        )
        recovered = budget_row(
            "claude-opus-5-5", "el-paid-1", credential="experientiallabs-shared",
            blocked=True, marked=True,
        )
        for item in (exempt_ok, recovered):
            item["model_info"].update({"input_cost_per_token": 3e-7, "output_cost_per_token": 1.2e-6})
        client = FakeClient()
        probed = []

        def health(mid):
            probed.append(mid)
            return "ok"

        actions = quarantine.budget_sweep(
            client, [exempt_ok, recovered], health, apply=True
        )
        self.assertEqual(probed, ["el-ok", "el-paid-1"])
        self.assertEqual(actions, [{
            "model": "claude-opus-5-5", "deployment": "el-paid-1",
            "action": "unblocked", "reason": "budget_recovered",
        }])
        self.assertFalse(recovered["model_info"]["blocked"])
        self.assertFalse(recovered["model_info"][quarantine.BUDGET_MARKER])

    def test_mixed_paid_bucket_does_not_unblock_when_first_blocked_canary_is_ok_and_second_exhausted(self):
        exempt_ok = budget_row(
            "deepseek-flash-latest", "el-ok", credential="experientiallabs-shared",
            blocked=False, marked=False,
        )
        marked_exempt = budget_row(
            "a-credit-exempt", "el-paid-ok", credential="experientiallabs-shared",
            blocked=True, marked=True,
        )
        marked_exhausted = budget_row(
            "b-exhausted", "el-paid-402", credential="experientiallabs-shared",
            blocked=True, marked=True,
        )
        for item in (exempt_ok, marked_exempt, marked_exhausted):
            item["model_info"].update({"input_cost_per_token": 3e-7, "output_cost_per_token": 1.2e-6})
        client = FakeClient()
        probed = []

        def health(mid):
            probed.append(mid)
            return "credits_exhausted" if mid == "el-paid-402" else "ok"

        actions = quarantine.budget_sweep(
            client, [exempt_ok, marked_exempt, marked_exhausted], health, apply=True
        )
        self.assertEqual(probed, ["el-ok", "el-paid-ok", "el-paid-402"])
        self.assertEqual(actions, [])
        self.assertTrue(marked_exempt["model_info"]["blocked"])
        self.assertTrue(marked_exhausted["model_info"]["blocked"])
        self.assertEqual(client.calls, [])

    def test_mixed_paid_bucket_probes_same_name_blocked_siblings_when_groups_scarce(self):
        exempt_ok = budget_row(
            "deepseek-flash-latest", "el-ok", credential="experientiallabs-shared",
            blocked=False, marked=False,
        )
        sibling_ok = budget_row(
            "gpt-6-luna", "el-luna-1", credential="experientiallabs-shared",
            blocked=True, marked=True,
        )
        sibling_exhausted = budget_row(
            "gpt-6-luna", "el-luna-2", credential="experientiallabs-shared",
            blocked=True, marked=True,
        )
        for item in (exempt_ok, sibling_ok, sibling_exhausted):
            item["model_info"].update({"input_cost_per_token": 3e-7, "output_cost_per_token": 1.2e-6})
        client = FakeClient()
        probed = []

        def health(mid):
            probed.append(mid)
            return "credits_exhausted" if mid == "el-luna-2" else "ok"

        actions = quarantine.budget_sweep(
            client, [exempt_ok, sibling_ok, sibling_exhausted], health, apply=True
        )
        self.assertEqual(probed, ["el-ok", "el-luna-1", "el-luna-2"])
        self.assertEqual(actions, [])
        self.assertTrue(sibling_ok["model_info"]["blocked"])
        self.assertTrue(sibling_exhausted["model_info"]["blocked"])
        self.assertEqual(client.calls, [])

    def test_unhealthy_decision_groups_flags_rate_limited_decision_classifier(self):
        dec = {
            "model_name": "gpt-6-luna-decisions",
            "litellm_params": {"model": "openai/gpt-6-luna-decisions:free"},
            "model_info": {"id": "el-dec-free", "mode": "decisions", "blocked": False},
        }
        chat = row("glm-5.3-flash", "chat-1")
        report = {
            "available": True,
            "rows": [
                {
                    "model_id": "el-dec-free",
                    "model": "openai/gpt-6-luna-decisions:free",
                    "call_type": "adecisions",
                    "requests": 20, "ok": 2, "permanent": 0,
                    "rate_limited": 18, "upstream_error": 0, "timeout": 0, "unknown": 0,
                },
                {
                    "model_id": "chat-1",
                    "model": "openai/glm-5.3-flash",
                    "call_type": "acompletion",
                    "requests": 20, "ok": 2, "permanent": 0,
                    "rate_limited": 18, "upstream_error": 0, "timeout": 0, "unknown": 0,
                },
            ],
        }
        self.assertEqual(
            quarantine.unhealthy_decision_groups([dec, chat], report),
            {"gpt-6-luna-decisions"},
        )
        dec_stats = quarantine.decision_failure_stats_from_report([dec, chat], report)
        self.assertEqual(len(dec_stats), 1)
        self.assertEqual(dec_stats[0]["model_id"], "el-dec-free")
        self.assertEqual(dec_stats[0]["bad"], 18)


    def test_unhealthy_decision_groups_flags_free_decision_on_single_rate_limit(self):
        dec = {
            "model_name": "gpt-6-luna-decisions",
            "litellm_params": {"model": "openai/gpt-6-luna-decisions:free"},
            "model_info": {"id": "el-dec-free", "mode": "decisions", "blocked": False, "is_free": True},
        }
        report = {
            "available": True,
            "rows": [{
                "model_id": "el-dec-free",
                "model": "openai/gpt-6-luna-decisions:free",
                "call_type": "adecisions",
                "requests": 54, "ok": 53, "permanent": 0,
                "rate_limited": 1, "upstream_error": 0, "timeout": 0, "unknown": 0,
            }],
        }
        self.assertEqual(
            quarantine.unhealthy_decision_groups([dec], report),
            {"gpt-6-luna-decisions"},
        )
        self.assertIn("adecisions", quarantine.SPEND_FAILURE_QUERY)
        self.assertIn("asystemone", quarantine.SPEND_FAILURE_QUERY)
        self.assertIn("free_limit", quarantine.SPEND_FAILURE_QUERY)

    def test_unhealthy_decision_groups_does_not_use_free_suffix_without_card_declaration(self):
        suffix_only = {
            "model_name": "gpt-6-luna-decisions:free",
            "litellm_params": {"model": "openai/gpt-6-luna-decisions:free"},
            "model_info": {"id": "el-dec-suffix", "mode": "decisions", "blocked": False},
        }
        zero_priced = {
            "model_name": "zero-priced-decisions",
            "litellm_params": {"model": "openai/zero-priced-decisions"},
            "model_info": {
                "id": "el-dec-zero",
                "mode": "decisions",
                "blocked": False,
                "input_cost_per_token": 0.0,
                "output_cost_per_token": 0.0,
            },
        }
        report = {
            "available": True,
            "rows": [
                {
                    "model_id": "el-dec-suffix",
                    "model": "openai/gpt-6-luna-decisions:free",
                    "call_type": "adecisions",
                    "requests": 54, "ok": 53, "permanent": 0,
                    "rate_limited": 1, "upstream_error": 0, "timeout": 0, "unknown": 0,
                },
                {
                    "model_id": "el-dec-zero",
                    "model": "openai/zero-priced-decisions",
                    "call_type": "adecisions",
                    "requests": 54, "ok": 53, "permanent": 0,
                    "rate_limited": 1, "upstream_error": 0, "timeout": 0, "unknown": 0,
                },
            ],
        }
        self.assertEqual(
            quarantine.unhealthy_decision_groups([suffix_only, zero_priced], report),
            {"zero-priced-decisions"},
        )


class BlockedRecoverySweepTest(unittest.TestCase):
    def test_a_healthy_stale_credit_block_is_unblocked_and_marker_cleared(self):
        stale = row("a", "1", blocked=True)
        stale["model_info"]["experientiallabs_credit_blocked"] = True
        client = FakeClient()
        actions = quarantine.blocked_recovery_sweep(
            client, [stale], lambda _: "ok", apply=True
        )
        self.assertEqual([item["action"] for item in actions], ["unblocked"])
        self.assertFalse(stale["model_info"]["blocked"])
        self.assertFalse(stale["model_info"]["experientiallabs_credit_blocked"])
        self.assertEqual([call[1] for call in client.calls if call[0] == "POST"],
                         ["/model/unblock"])
        self.assertEqual(client.calls[-1][0], "PATCH")

    def test_a_healthy_plain_block_is_unblocked_but_failed_probe_is_kept(self):
        blocked = row("a", "1", blocked=True)
        blocked["model_info"]["experientiallabs_credit_blocked"] = False
        client = FakeClient()
        actions = quarantine.blocked_recovery_sweep(
            client, [blocked], lambda _: "unhealthy", apply=True
        )
        self.assertEqual(actions, [])
        self.assertTrue(blocked["model_info"]["blocked"])
        self.assertNotIn("POST", [call[0] for call in client.calls])
        actions = quarantine.blocked_recovery_sweep(
            client, [blocked], lambda _: "ok", apply=True
        )
        self.assertEqual(actions[0]["action"], "unblocked")
        self.assertFalse(blocked["model_info"]["blocked"])
        self.assertEqual(client.calls[-1][1], "/model/unblock")

    def test_operator_bans_and_other_sweeps_are_not_overridden(self):
        manual = row("a", "1", blocked=True)
        manual["model_info"]["auto_pool_manual_block"] = True
        budget = budget_row("b", "2", blocked=True, marked=True)
        banned = row("c", "3", blocked=True)
        calls = []
        def healthy(mid):
            calls.append(mid)
            return "ok"
        actions = quarantine.blocked_recovery_sweep(
            FakeClient(), [manual, budget, banned], healthy, apply=True,
            operator_bans={"c"},
        )
        self.assertEqual(actions, [])
        self.assertEqual(calls, [])
        self.assertTrue(all(r["model_info"]["blocked"] for r in (manual, budget, banned)))

    # A live-failure block records a real-traffic failure. A 1-token probe
    # answering ``ok`` is the very condition that block exists to outlast (the
    # request that passes the probe is the one that fails mid-stream), so the
    # probe may lift it only once ``LIVE_FAILURE_RETRY_HOURS`` has elapsed, the
    # same rule ``live_failure_sweep`` applies. Live evidence 2026-12-22:
    # inkling-2-small was blocked 17:43, 18:44 and 19:17 and re-admitted by the
    # next ``blocked_recovery_sweep`` each time.
    NOW = datetime(2026, 12, 22, 19, 17, tzinfo=timezone.utc)

    def live_failure_row(self, blocked_at, mid="1"):
        blocked = row("a", mid, blocked=True)
        blocked["model_info"].update({
            quarantine.LIVE_FAILURE_MARKER: True,
            quarantine.LIVE_FAILURE_AT: blocked_at,
            quarantine.LIVE_FAILURE_REASON: "anthropic_messages:13/13",
        })
        return blocked

    def test_a_live_failure_block_survives_a_healthy_probe_inside_the_window(self):
        blocked_at = (self.NOW - timedelta(minutes=34)).strftime("%Y-%m-%dT%H:%M:%SZ")
        blocked = self.live_failure_row(blocked_at)
        client = FakeClient()
        probed = []

        def healthy(mid):
            probed.append(mid)
            return "ok"

        actions = quarantine.blocked_recovery_sweep(
            client, [blocked], healthy, apply=True, now=self.NOW
        )
        self.assertEqual(actions, [])
        self.assertEqual(probed, [])
        self.assertEqual(client.calls, [])
        self.assertTrue(blocked["model_info"]["blocked"])
        self.assertTrue(blocked["model_info"][quarantine.LIVE_FAILURE_MARKER])
        self.assertEqual(blocked["model_info"][quarantine.LIVE_FAILURE_AT], blocked_at)

    def test_the_window_closes_at_the_same_instant_live_failure_sweep_lifts_it(self):
        retry = timedelta(hours=quarantine.LIVE_FAILURE_RETRY_HOURS)
        just_inside = (self.NOW - retry + timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        exactly_elapsed = (self.NOW - retry).strftime("%Y-%m-%dT%H:%M:%SZ")
        inside = self.live_failure_row(just_inside, "inside")
        elapsed = self.live_failure_row(exactly_elapsed, "elapsed")
        actions = quarantine.blocked_recovery_sweep(
            FakeClient(), [inside, elapsed], lambda _: "ok", apply=True, now=self.NOW
        )
        self.assertEqual([a["deployment"] for a in actions], ["elapsed"])
        self.assertTrue(inside["model_info"]["blocked"])
        lifted = quarantine.live_failure_sweep(
            FakeClient(), [self.live_failure_row(exactly_elapsed, "again")], [], [],
            apply=True, now=self.NOW,
        )
        self.assertEqual([a["deployment"] for a in lifted], ["again"])

    def test_a_wrongly_blocked_live_failure_deployment_recovers_after_the_window(self):
        stale = self.live_failure_row("2026-12-16T10:42:26Z")
        client = FakeClient()
        actions = quarantine.blocked_recovery_sweep(
            client, [stale], lambda _: "ok", apply=True, now=self.NOW
        )
        self.assertEqual([item["action"] for item in actions], ["unblocked"])
        self.assertFalse(stale["model_info"]["blocked"])
        self.assertFalse(stale["model_info"][quarantine.LIVE_FAILURE_MARKER])
        self.assertEqual(stale["model_info"][quarantine.LIVE_FAILURE_AT], "")
        self.assertEqual(stale["model_info"][quarantine.LIVE_FAILURE_REASON], "")
        posts = [call for call in client.calls if call[0] == "POST"]
        patches = [call for call in client.calls if call[0] == "PATCH"]
        self.assertEqual([call[1] for call in posts], ["/model/unblock"])
        self.assertEqual(
            patches[0][2]["model_info"], quarantine.LIVE_FAILURE_CLEARED
        )

    def test_a_live_failure_block_without_a_readable_time_recovers_on_a_healthy_probe(self):
        # live_failure_sweep cannot lift a block whose time it cannot read, so the
        # probe is the only way out; nothing proves the block is inside the window.
        for blocked_at in (None, "", "not-a-time"):
            blocked = self.live_failure_row(blocked_at)
            actions = quarantine.blocked_recovery_sweep(
                FakeClient(), [blocked], lambda _: "ok", apply=True, now=self.NOW
            )
            self.assertEqual([a["action"] for a in actions], ["unblocked"], blocked_at)

    def test_only_a_blocked_deployment_with_an_id_is_a_recovery_candidate(self):
        live = row("a", "live")
        no_id = row("a", "x", blocked=True)
        del no_id["model_info"]["id"]
        probed = []
        actions = quarantine.blocked_recovery_sweep(
            FakeClient(), [live, no_id], lambda mid: probed.append(mid) or "ok",
            apply=True, now=self.NOW,
        )
        self.assertEqual((actions, probed), ([], []))

    def test_live_failure_sweep_cannot_lift_a_block_it_cannot_date(self):
        # This is why recovery must own the undated case.
        for blocked_at in (None, "not-a-time"):
            undated = self.live_failure_row(blocked_at)
            self.assertEqual(
                quarantine.live_failure_sweep(
                    FakeClient(), [undated], [], [], apply=True, now=self.NOW
                ),
                [],
            )
            self.assertTrue(undated["model_info"]["blocked"])
        no_id = self.live_failure_row("2026-12-16T10:42:26Z")
        del no_id["model_info"]["id"]
        self.assertEqual(
            quarantine.live_failure_sweep(
                FakeClient(), [no_id], [], [], apply=True, now=self.NOW
            ),
            [],
        )

    def test_an_unhealthy_probe_never_lifts_a_live_failure_block(self):
        stale = self.live_failure_row("2026-12-16T10:42:26Z")
        actions = quarantine.blocked_recovery_sweep(
            FakeClient(), [stale], lambda _: "rate_limited", apply=True, now=self.NOW
        )
        self.assertEqual(actions, [])
        self.assertTrue(stale["model_info"]["blocked"])
        self.assertTrue(stale["model_info"][quarantine.LIVE_FAILURE_MARKER])

    def test_a_naive_clock_is_read_as_utc(self):
        blocked_at = (self.NOW - timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
        blocked = self.live_failure_row(blocked_at)
        actions = quarantine.blocked_recovery_sweep(
            FakeClient(), [blocked], lambda _: "ok", apply=True,
            now=self.NOW.replace(tzinfo=None),
        )
        self.assertEqual(actions, [])

    def test_the_default_clock_keeps_a_block_made_just_now(self):
        blocked_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        blocked = self.live_failure_row(blocked_at)
        self.assertEqual(
            quarantine.blocked_recovery_sweep(
                FakeClient(), [blocked], lambda _: "ok", apply=True
            ),
            [],
        )

    def test_recovery_leaves_no_live_failure_reason_or_time_in_the_registry(self):
        # LiteLLM merges a PATCH with ``exclude_none=True``: a None is dropped, so
        # clearing a field with None left it in the registry (50 rows, 26 of them
        # unblocked, on 2026-12-22). The cleared value must be one it keeps.
        stale = self.live_failure_row("2026-12-16T10:42:26Z")
        gateway = GatewayClient([stale])
        quarantine.blocked_recovery_sweep(
            gateway, [stale], lambda _: "ok", apply=True, now=self.NOW
        )
        stored = gateway.rows[0]["model_info"]
        self.assertFalse(stored["blocked"])
        self.assertFalse(stored[quarantine.LIVE_FAILURE_MARKER])
        self.assertEqual(stored[quarantine.LIVE_FAILURE_AT], "")
        self.assertEqual(stored[quarantine.LIVE_FAILURE_REASON], "")
        for call in gateway.calls:
            if call[0] == "PATCH":
                self.assertNotIn(None, call[2]["model_info"].values())

    def test_recovery_also_clears_fields_an_earlier_none_write_left_behind(self):
        leftover = row("a", "1", blocked=True)
        leftover["model_info"].update({
            quarantine.LIVE_FAILURE_MARKER: False,
            quarantine.LIVE_FAILURE_AT: "2026-12-16T10:42:26Z",
            quarantine.LIVE_FAILURE_REASON: "anthropic_messages:12/12",
        })
        gateway = GatewayClient([leftover])
        actions = quarantine.blocked_recovery_sweep(
            gateway, [leftover], lambda _: "ok", apply=True, now=self.NOW
        )
        self.assertEqual([a["action"] for a in actions], ["unblocked"])
        stored = gateway.rows[0]["model_info"]
        self.assertEqual(stored[quarantine.LIVE_FAILURE_AT], "")
        self.assertEqual(stored[quarantine.LIVE_FAILURE_REASON], "")

    def test_a_preview_reports_the_recovery_and_writes_nothing(self):
        stale = self.live_failure_row("2026-12-16T10:42:26Z")
        client = FakeClient()
        actions = quarantine.blocked_recovery_sweep(
            client, [stale], lambda _: "ok", apply=False, now=self.NOW
        )
        self.assertEqual([a["action"] for a in actions], ["unblocked"])
        self.assertEqual(client.calls, [])

    def test_a_refused_unblock_is_reported_and_keeps_the_live_failure_fields(self):
        stale = self.live_failure_row("2026-12-16T10:42:26Z")

        class Refusing(FakeClient):
            def post(self, path, body, timeout=None):
                super().post(path, body, timeout)
                return {"error_status": 500}

        client = Refusing()
        actions = quarantine.blocked_recovery_sweep(
            client, [stale], lambda _: "ok", apply=True, now=self.NOW
        )
        self.assertEqual(actions[0]["action"], "failed")
        self.assertEqual(actions[0]["detail"], "unblock_500")
        self.assertTrue(stale["model_info"]["blocked"])
        self.assertTrue(stale["model_info"][quarantine.LIVE_FAILURE_MARKER])
        self.assertEqual([call[0] for call in client.calls], ["POST"])

    def test_a_credit_only_recovery_sends_no_live_failure_fields(self):
        plain = row("a", "1", blocked=True)
        plain["model_info"][quarantine.STALE_CREDIT_MARKER] = True
        client = FakeClient()
        quarantine.blocked_recovery_sweep(client, [plain], lambda _: "ok", apply=True)
        patches = [call for call in client.calls if call[0] == "PATCH"]
        self.assertEqual(patches[0][2], {"model_info": {quarantine.STALE_CREDIT_MARKER: False}})

    def test_the_cooldown_sweep_clears_with_values_the_gateway_keeps(self):
        elapsed = self.live_failure_row("2026-12-16T10:42:26Z")
        gateway = GatewayClient([elapsed])
        quarantine.live_failure_sweep(
            gateway, [elapsed], [], [], apply=True, now=self.NOW
        )
        stored = gateway.rows[0]["model_info"]
        self.assertFalse(stored["blocked"])
        self.assertFalse(stored[quarantine.LIVE_FAILURE_MARKER])
        self.assertEqual(stored[quarantine.LIVE_FAILURE_AT], "")
        self.assertEqual(stored[quarantine.LIVE_FAILURE_REASON], "")
        self.assertEqual(elapsed["model_info"][quarantine.LIVE_FAILURE_AT], "")

    def test_a_cleared_time_is_read_as_unknown_and_blocks_nothing_by_itself(self):
        self.assertIsNone(quarantine._parse_iso(quarantine.LIVE_FAILURE_CLEARED[
            quarantine.LIVE_FAILURE_AT
        ]))

    def test_readers_treat_a_cleared_live_failure_row_as_not_owned(self):
        # pool.single_unit_groups gates on the marker, so a row cleared with
        # False / "" reads the same as one that never carried it.
        from auto_router_pool import pool

        cleared = row("g", "cleared", blocked=True)
        cleared["model_info"].update(quarantine.LIVE_FAILURE_CLEARED)
        owned = row("g", "owned", blocked=True)
        owned["model_info"][quarantine.LIVE_FAILURE_MARKER] = True
        found = pool.single_unit_groups([row("g", "live"), cleared, owned])
        self.assertEqual(found[0]["blocked"], 2)
        self.assertEqual(found[0]["blocked_without_marker"], 1)


@unittest.skipUnless(_HAS_HYPOTHESIS, "hypothesis is not installed")
class LiveFailureWindowPropertyTest(unittest.TestCase):
    BASE = datetime(2026, 12, 1, tzinfo=timezone.utc)

    if _HAS_HYPOTHESIS:
        @settings(max_examples=300, deadline=None)
        @given(
            block_offset=st.integers(0, 40 * 86400),
            now_offset=st.integers(0, 40 * 86400),
            probe=st.sampled_from(["ok", "unhealthy", "rate_limited", "unknown", "timeout"]),
            retry_hours=st.integers(1, 72),
        )
        def test_a_probe_lifts_a_live_failure_block_only_after_the_window(
            self, block_offset, now_offset, probe, retry_hours
        ):
            blocked_at = self.BASE + timedelta(seconds=block_offset)
            now = self.BASE + timedelta(seconds=now_offset)
            blocked = row("a", "1", blocked=True)
            blocked["model_info"].update({
                quarantine.LIVE_FAILURE_MARKER: True,
                quarantine.LIVE_FAILURE_AT: blocked_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
                quarantine.LIVE_FAILURE_REASON: "anthropic_messages:13/13",
            })
            actions = quarantine.blocked_recovery_sweep(
                FakeClient(), [blocked], lambda _: probe, apply=True,
                now=now, retry_hours=retry_hours,
            )
            elapsed = now - blocked_at >= timedelta(hours=retry_hours)
            lifted = probe == "ok" and elapsed
            self.assertEqual(bool(actions), lifted)
            self.assertEqual(blocked["model_info"]["blocked"], not lifted)
            # Never earlier than the sweep that owns the block would lift it.
            if actions:
                self.assertGreaterEqual(now - blocked_at, timedelta(hours=retry_hours))


class SweepTest(unittest.TestCase):
    def test_group_success_only_clears_synthetic_until_triage_health_recovers(self):
        triaged = row("g", "triage", blocked=True)
        triaged["model_info"][quarantine.TRIAGE_MARKER] = True
        rows = [row("g", "live"), row("g", "synthetic", blocked=True, marked=True), triaged]
        client = FakeClient()
        probed = []

        def health(mid):
            probed.append(mid)
            return "rate_limited"

        result = quarantine.sweep(client, rows, ["g"], lambda _: (True, ""), True, health=health)
        self.assertEqual(probed, ["triage"])
        self.assertEqual([item["deployment"] for item in result], ["synthetic"])
        self.assertTrue(triaged["model_info"]["blocked"])

        result = quarantine.sweep(
            client, rows, ["g"], lambda _: (True, ""), True,
            health=lambda mid: "ok" if mid == "triage" else "unknown",
        )
        self.assertEqual([item["deployment"] for item in result], ["triage"])
        self.assertFalse(triaged["model_info"]["blocked"])

    def test_a_failing_group_is_narrowed_not_removed(self):
        rows = [row("g", "a"), row("g", "b")]
        client = FakeClient()
        actions = quarantine.sweep(client, rows, ["g"], lambda name: (False, "unavailable_429"), apply=True)
        self.assertEqual(actions, [{"model": "g", "deployment": "b", "action": "blocked",
                                    "reason": "unavailable_429"}])
        self.assertFalse(rows[0]["model_info"]["blocked"])
        self.assertTrue(rows[1]["model_info"]["blocked"])
        self.assertTrue(rows[1]["model_info"][quarantine.MARKER])

    def test_a_failed_group_probe_blocks_only_the_deployment_that_fails_alone(self):
        # The live claude-haiku-5-5 case: the group probe fell back, and the
        # positional rule blocked a sibling whose own health answered ok.
        rows = [row("g", "first-bad"), row("g", "healthy"), row("g", "dead")]
        client = FakeClient()
        actions = quarantine.sweep(
            client, rows, ["g"], lambda name: (False, "fallback_other"), apply=True,
            health=lambda mid: "ok" if mid == "healthy" else "unhealthy",
        )
        self.assertEqual(
            [(a["deployment"], a["action"]) for a in actions],
            [("first-bad", "blocked"), ("dead", "blocked")],
        )
        self.assertFalse(rows[1]["model_info"]["blocked"])

    def test_a_failed_group_probe_with_every_deployment_healthy_blocks_nothing(self):
        rows = [row("g", "a"), row("g", "b")]
        client = FakeClient()
        actions = quarantine.sweep(
            client, rows, ["g"], lambda name: (False, "fallback_other"), apply=True,
            health=lambda mid: "ok",
        )
        self.assertEqual(actions, [{"model": "g", "action": "kept",
                                    "reason": "fallback_other;deployments_healthy"}])
        self.assertEqual(client.calls, [])

    def test_a_group_whose_every_deployment_fails_still_keeps_one(self):
        rows = [row("g", "a"), row("g", "b")]
        actions = quarantine.sweep(
            FakeClient(), rows, ["g"], lambda name: (False, "unavailable_500"),
            apply=True, health=lambda mid: "unhealthy",
        )
        self.assertEqual([a["deployment"] for a in actions], ["b"])
        self.assertFalse(rows[0]["model_info"]["blocked"])
    def test_marker_patch_error_rolls_back_block_without_claiming_ownership(self):
        rows = [row("g", "a"), row("g", "b")]
        client = SweepMutationClient(rows, patch_error=500)
        actions = quarantine.sweep(
            client, rows, ["g"], lambda _: (False, "unavailable_500"), apply=True,
        )
        self.assertEqual(actions, [{
            "model": "g", "deployment": "b", "action": "failed",
            "detail": "metadata_500;block_rolled_back",
        }])
        self.assertEqual([call[1] for call in client.calls if call[0] in ("POST", "PATCH")], [
            "/model/block", "/model/b/update", "/model/unblock",
        ])
        self.assertFalse(rows[1]["model_info"]["blocked"])
        self.assertNotIn(quarantine.MARKER, rows[1]["model_info"])

    def test_marker_patch_exception_with_unblock_error_persists_and_recovers_ownership(self):
        rows = [row("g", "a"), row("g", "b")]
        client = SweepMutationClient(
            rows, patch_raises=True, rollback_error=503, rollback_applies=False,
        )
        actions = quarantine.sweep(
            client, rows, ["g"], lambda _: (False, "unavailable_500"), apply=True,
        )
        self.assertEqual(actions, [{
            "model": "g", "deployment": "b", "action": "failed",
            "detail": "metadata_unreachable;ownership_persisted",
        }])
        self.assertTrue(rows[1]["model_info"]["blocked"])
        self.assertTrue(rows[1]["model_info"][quarantine.MARKER])
        self.assertEqual(
            [call[1] for call in client.calls if call[0] == "PATCH"],
            ["/model/b/update", "/model/b/update"],
        )
        self.assertEqual(client.calls[-1], ("GET", "/model/info", None))

        # Simulate the next run reading the gateway's fresh registry snapshot.
        fresh_rows = client.get("/model/info")["data"]
        client.rollback_error = None
        client.rollback_applies = True
        recovered = quarantine.sweep(
            client, fresh_rows, ["g"], lambda _: (True, "ok"), apply=True,
        )
        self.assertEqual(recovered, [{
            "model": "g", "deployment": "b", "action": "unblocked",
        }])
        self.assertFalse(fresh_rows[1]["model_info"]["blocked"])
        self.assertFalse(fresh_rows[1]["model_info"][quarantine.MARKER])
        self.assertEqual(client.get("/model/info")["data"], fresh_rows)

    def test_failed_rollback_and_marker_retry_leave_truthful_unresolved_state(self):
        rows = [row("g", "a"), row("g", "b")]
        client = SweepMutationClient(
            rows, patch_raises=True, rollback_raises=True,
            rollback_applies=False, retry_marker_applies=False,
        )
        actions = quarantine.sweep(
            client, rows, ["g"], lambda _: (False, "unavailable_500"), apply=True,
        )
        self.assertEqual(actions, [{
            "model": "g", "deployment": "b", "action": "failed",
            "detail": "metadata_unreachable;unresolved;rollback_unreachable;marker_503",
        }])
        self.assertTrue(rows[1]["model_info"]["blocked"])
        self.assertNotIn(quarantine.MARKER, rows[1]["model_info"])
        self.assertEqual(
            [call[1] for call in client.calls if call[0] == "PATCH"],
            ["/model/b/update", "/model/b/update"],
        )
        fresh_rows = client.get("/model/info")["data"]
        self.assertTrue(fresh_rows[1]["model_info"]["blocked"])
        self.assertNotIn(quarantine.MARKER, fresh_rows[1]["model_info"])

    def test_ambiguous_block_response_is_compensated(self):
        for error in (503, TimeoutError("response lost")):
            with self.subTest(error=error), TemporaryDirectory() as tmp:
                path = Path(tmp) / "pending.json"
                rows = [row("g", "a"), row("g", "b")]
                client = SweepMutationClient(rows, block_error=error)
                actions = quarantine.sweep(
                    client, rows, ["g"], lambda _: (False, "unavailable_500"),
                    apply=True, recovery_path=path,
                )
                self.assertEqual(actions[0]["action"], "failed")
                self.assertIn("block_rolled_back", actions[0]["detail"])
                self.assertEqual(client.get("/model/info")["data"], rows)
                self.assertFalse(rows[1]["model_info"]["blocked"])
                self.assertNotIn(quarantine.MARKER, rows[1]["model_info"])

    def test_unresolved_write_recovers_from_receipt_on_next_tick(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pending.json"
            rows = [row("g", "a"), row("g", "b")]
            rows[1]["litellm_params"]["api_key"] = "fake-secret-not-for-receipts"
            client = SweepMutationClient(
                rows, patch_error=500, rollback_raises=True,
                rollback_applies=False, retry_marker_applies=False,
            )
            actions = quarantine.sweep(
                client, rows, ["g"], lambda _: (False, "unavailable_500"),
                apply=True, recovery_path=path,
            )
            self.assertIn("unresolved", actions[0]["detail"])
            receipt = path.read_text()
            self.assertNotIn("fake-secret-not-for-receipts", receipt)
            self.assertNotIn("litellm_params", receipt)
            fresh = client.get("/model/info")["data"]
            self.assertTrue(fresh[1]["model_info"]["blocked"])
            self.assertNotIn(quarantine.MARKER, fresh[1]["model_info"])

            # Use a new client and no managed groups: a later plan may drop the group.
            recovered = SweepMutationClient(fresh)
            actions = quarantine.sweep(
                recovered, fresh, [], lambda _: (True, "ok"),
                apply=True, recovery_path=path, verify_delays=(0.5,), sleep=lambda _: None,
            )
            self.assertEqual(actions[0]["action"], "unblocked")
            self.assertEqual(recovered.calls[0], ("GET", "/model/info", None))
            self.assertFalse(recovered.get("/model/info")["data"][1]["model_info"]["blocked"])
            self.assertEqual(path.read_text().strip(), "{}")
            recovered.calls.clear()
            self.assertEqual(quarantine.sweep(
                recovered, fresh, [], lambda _: (True, "ok"),
                apply=True, recovery_path=path,
            ), [])
            self.assertEqual(recovered.calls, [])

    def test_receipt_survives_interruption_after_block(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pending.json"
            rows = [row("g", "a"), row("g", "b")]
            client = SweepMutationClient(rows, block_error=KeyboardInterrupt())
            with self.assertRaises(KeyboardInterrupt):
                quarantine.sweep(
                    client, rows, ["g"], lambda _: (False, "unavailable_500"),
                    apply=True, recovery_path=path,
                )
            fresh = client.get("/model/info")["data"]
            self.assertTrue(fresh[1]["model_info"]["blocked"])
            self.assertNotIn(quarantine.MARKER, fresh[1]["model_info"])

            # Protect a manual block acquired since the interrupted tick.
            fresh[1]["model_info"][quarantine.CLIPROXY_MANUAL_BLOCK] = True
            client = SweepMutationClient(fresh)
            actions = quarantine.sweep(
                client, fresh, [], lambda _: (True, "ok"), apply=True, recovery_path=path,
            )
            self.assertEqual(actions[0]["detail"], "unresolved;other_block_owner")
            self.assertEqual(client.calls, [("GET", "/model/info", None)])
            self.assertIn('"b"', path.read_text())

    def test_stale_reads_never_override_snapshot_block_owners(self):
        for owner in (quarantine.MARKER, quarantine.CLIPROXY_MANUAL_BLOCK,
                      quarantine.TRIAGE_MARKER):
            with self.subTest(owner=owner), TemporaryDirectory() as tmp:
                path = Path(tmp) / "pending.json"
                path.write_text(json.dumps({"b": quarantine._quarantine_receipt("g", "b")}))
                rows = [row("g", "a"), row("g", "b", blocked=True)]
                rows[1]["model_info"][owner] = True
                stale = {"b": row("g", "b", blocked=True)["model_info"]}
                client = StaleReplicaClient(rows, stale, stale_gets=10)
                actions = quarantine.sweep(
                    client, rows, [], lambda _: (True, "ok"), apply=True,
                    recovery_path=path, verify_delays=(0.5,), sleep=lambda _: None,
                )
                self.assertEqual(actions[0]["action"], "failed")
                self.assertIn("b", json.loads(path.read_text()))
                self.assertTrue(client.registry[1]["model_info"][owner])
                self.assertFalse(any(call[1] == "/model/unblock" for call in client.calls))

    def test_acknowledged_writes_report_unresolved_when_all_readbacks_are_stale(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pending.json"
            rows = [row("g", "a"), row("g", "b")]
            stale = {"b": row("g", "b")["model_info"]}
            client = StaleReplicaClient(rows, stale, stale_gets=10)
            actions = quarantine.sweep(
                client, rows, ["g"], lambda _: (False, "unavailable_500"), apply=True,
                recovery_path=path, verify_delays=(0.5,), sleep=lambda _: None,
            )
            self.assertEqual(actions[0]["action"], "failed")
            self.assertIn("unresolved", actions[0]["detail"])
            self.assertIn("b", json.loads(path.read_text()))
            self.assertTrue(client.registry[1]["model_info"]["blocked"])
            self.assertTrue(client.registry[1]["model_info"][quarantine.MARKER])
            self.assertFalse(any(call[1] == "/model/unblock" for call in client.calls))

    def test_stale_unblocked_reads_after_marker_error_keep_receipt(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pending.json"
            rows = [row("g", "a"), row("g", "b")]
            stale = {"b": row("g", "b")["model_info"]}
            client = StaleReplicaClient(rows, stale, stale_gets=10, patch_error=500)
            actions = quarantine.sweep(
                client, rows, ["g"], lambda _: (False, "unavailable_500"), apply=True,
                recovery_path=path, verify_delays=(0.5,), sleep=lambda _: None,
            )
            self.assertIn("unresolved", actions[0]["detail"])
            self.assertIn("b", json.loads(path.read_text()))
            self.assertTrue(client.registry[1]["model_info"]["blocked"])
            self.assertFalse(any(call[1] == "/model/unblock" for call in client.calls))

    def test_lost_triage_marker_clear_response_stays_owned(self):
        class UnpersistedTriageClear(SweepMutationClient):
            def patch(self, path, body):
                self.calls.append(("PATCH", path, body))
                return {"error_status": 503}

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pending.json"
            path.write_text(json.dumps({"b": quarantine._quarantine_receipt("g", "b")}))
            rows = [row("g", "a"), row("g", "b", blocked=True)]
            rows[1]["model_info"][quarantine.TRIAGE_MARKER] = True
            client = UnpersistedTriageClear(rows)
            actions = quarantine.sweep(
                client, rows, ["g"], lambda _: (True, "ok"), apply=True,
                recovery_path=path, verify_delays=(0.5,), sleep=lambda _: None,
                health=lambda _: "ok",
            )
            self.assertEqual(actions[0]["detail"], "unresolved;other_block_owner")
            self.assertEqual(actions[1]["action"], "failed")
            self.assertTrue(client.registry[1]["model_info"][quarantine.TRIAGE_MARKER])
            self.assertTrue(rows[1]["model_info"][quarantine.TRIAGE_MARKER])
            self.assertIn("b", json.loads(path.read_text()))

    def test_unconfirmed_triage_unblock_preserves_owner(self):
        class UnconfirmedTriage(SweepMutationClient):
            def post(self, path, body, timeout=None):
                self.calls.append(("POST", path, body))
                return {}

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pending.json"
            path.write_text(json.dumps({"b": quarantine._quarantine_receipt("g", "b")}))
            rows = [row("g", "a"), row("g", "b", blocked=True)]
            rows[1]["model_info"][quarantine.TRIAGE_MARKER] = True
            client = UnconfirmedTriage(rows)
            actions = quarantine.sweep(
                client, rows, ["g"], lambda _: (True, "ok"), apply=True,
                recovery_path=path, verify_delays=(0.5,), sleep=lambda _: None,
                health=lambda _: "ok",
            )
            self.assertEqual(actions[1]["action"], "failed")
            self.assertTrue(client.registry[1]["model_info"][quarantine.TRIAGE_MARKER])
            self.assertFalse(any(call[0] == "PATCH" for call in client.calls))
            self.assertIn("b", json.loads(path.read_text()))

    def test_healthy_triage_unblock_waits_for_readback_before_clearing_owner(self):
        class StaleTriage(SweepMutationClient):
            def get(self, path):
                data = super().get(path)
                if any(call[1] == "/model/unblock" for call in self.calls):
                    data["data"][1]["model_info"]["blocked"] = False
                return data

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pending.json"
            path.write_text(json.dumps({"b": quarantine._quarantine_receipt("g", "b")}))
            rows = [row("g", "a"), row("g", "b", blocked=True)]
            rows[1]["model_info"][quarantine.TRIAGE_MARKER] = True
            client = StaleTriage(rows, rollback_error=503, rollback_applies=False)
            actions = quarantine.sweep(
                client, rows, ["g"], lambda _: (True, "ok"), apply=True,
                recovery_path=path, verify_delays=(0.5,), sleep=lambda _: None,
                health=lambda _: "ok",
            )
            self.assertEqual(actions[0]["detail"], "unresolved;other_block_owner")
            self.assertTrue(client.registry[1]["model_info"]["blocked"])
            self.assertTrue(client.registry[1]["model_info"][quarantine.TRIAGE_MARKER])
            self.assertIn("b", json.loads(path.read_text()))
            self.assertFalse(any(call[0] == "PATCH" for call in client.calls))

    def test_other_owner_recovery_never_unblocks_a_manual_block(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pending.json"
            path.write_text(json.dumps({"b": quarantine._quarantine_receipt("g", "b")}))
            rows = [row("g", "a"), row("g", "b", blocked=True)]
            info = rows[1]["model_info"]
            info[quarantine.TRIAGE_MARKER] = True
            info[quarantine.STRUCTURE_MARKER] = True
            client = SweepMutationClient(rows)
            actions = quarantine.sweep(
                client, rows, ["g"], lambda _: (True, "ok"), apply=True,
                recovery_path=path, verify_delays=(0.5,), sleep=lambda _: None,
                health=lambda _: "ok",
            )
            self.assertEqual(actions[0]["detail"], "unresolved;other_block_owner")
            self.assertTrue(client.registry[1]["model_info"]["blocked"])
            self.assertFalse(any(call[1] == "/model/unblock" for call in client.calls))

    def test_pending_triage_retains_a_newer_other_owner(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pending.json"
            path.write_text(json.dumps({"b": quarantine._quarantine_receipt("g", "b")}))
            rows = [row("g", "a"), row("g", "b", blocked=True)]
            rows[1]["model_info"][quarantine.TRIAGE_MARKER] = True
            registry = deepcopy(rows)
            registry[1]["model_info"][quarantine.STRUCTURE_MARKER] = True
            client = SweepMutationClient(registry)
            actions = quarantine.sweep(
                client, rows, ["g"], lambda _: (True, "ok"), apply=True,
                recovery_path=path, verify_delays=(0.5,), sleep=lambda _: None,
                health=lambda _: "ok",
            )
            self.assertEqual(actions[0]["detail"], "unresolved;other_block_owner")
            self.assertFalse(any(call[1] == "/model/unblock" for call in client.calls))
            self.assertTrue(client.registry[1]["model_info"]["blocked"])
            self.assertTrue(client.registry[1]["model_info"][quarantine.STRUCTURE_MARKER])

    def test_lost_receipt_preserves_newly_observed_triage_owner(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pending.json"
            path.write_text(json.dumps({"b": quarantine._quarantine_receipt("g", "b")}))
            rows = [row("g", "a"), row("g", "b")]
            registry = deepcopy(rows)
            registry[1]["model_info"]["blocked"] = True
            registry[1]["model_info"][quarantine.TRIAGE_MARKER] = True
            client = SweepMutationClient(registry)
            actions = quarantine.sweep(
                client, rows, ["g"], lambda _: (False, "unavailable_500"), apply=True,
                recovery_path=path, verify_delays=(0.5,), sleep=lambda _: None,
            )
            self.assertEqual(actions[0]["detail"], "unresolved;other_block_owner")
            self.assertEqual([call[1] for call in client.calls if call[0] == "POST"], [])
            self.assertTrue(client.registry[1]["model_info"]["blocked"])
            self.assertTrue(client.registry[1]["model_info"][quarantine.TRIAGE_MARKER])
            self.assertTrue(rows[1]["model_info"]["blocked"])
            self.assertTrue(rows[1]["model_info"][quarantine.TRIAGE_MARKER])
            self.assertIn("b", json.loads(path.read_text()))

    def test_pending_receipt_does_not_deadlock_healthy_triage(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pending.json"
            path.write_text(json.dumps({"b": quarantine._quarantine_receipt("g", "b")}))
            rows = [row("g", "a"), row("g", "b", blocked=True)]
            rows[1]["model_info"][quarantine.TRIAGE_MARKER] = True
            client = SweepMutationClient(rows)
            actions = quarantine.sweep(
                client, rows, ["g"], lambda _: (True, "ok"), apply=True,
                recovery_path=path, verify_delays=(0.5,), sleep=lambda _: None,
                health=lambda _: "ok",
            )
            self.assertEqual(actions[0]["detail"], "unresolved;other_block_owner")
            self.assertEqual(actions[1]["action"], "unblocked")
            self.assertIn("b", json.loads(path.read_text()))
            self.assertFalse(client.registry[1]["model_info"]["blocked"])
            actions = quarantine.sweep(
                client, deepcopy(client.registry), [], lambda _: (True, "ok"), apply=True,
                recovery_path=path, verify_delays=(0.5,), sleep=lambda _: None,
            )
            self.assertEqual(actions[0]["action"], "cleared")
            self.assertEqual(json.loads(path.read_text()), {})

    def test_receipt_follows_a_renamed_deployment_id(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pending.json"
            path.write_text(json.dumps({"b": quarantine._quarantine_receipt("old", "b")}))
            rows = [row("new", "a"), row("new", "b", blocked=True)]
            client = SweepMutationClient(rows)
            actions = quarantine.sweep(
                client, rows, [], lambda _: (True, "ok"), apply=True,
                recovery_path=path, verify_delays=(0.5,), sleep=lambda _: None,
            )
            self.assertEqual(actions[0]["action"], "unblocked")
            self.assertFalse(client.registry[1]["model_info"]["blocked"])
            self.assertEqual(json.loads(path.read_text()), {})

    def test_triage_preview_does_not_mutate_caller_rows(self):
        rows = [row("g", "a"), row("g", "b", blocked=True)]
        rows[1]["model_info"][quarantine.TRIAGE_MARKER] = True
        original = deepcopy(rows)
        client = FakeClient()
        actions = quarantine.sweep(
            client, rows, ["g"], lambda _: (True, "ok"), apply=False,
            health=lambda _: "ok",
        )
        self.assertEqual(actions[0]["action"], "unblocked")
        self.assertEqual(rows, original)
        self.assertEqual(client.calls, [])

    def test_inconsistent_receipt_readbacks_do_not_clear_evidence(self):
        from unittest.mock import patch

        present = row("g", "b", blocked=True)["model_info"]
        unblocked = row("g", "b")["model_info"]
        traces = (
            (None, quarantine._ABSENT),
            (present, quarantine._ABSENT),
            (present, unblocked),
            (None, unblocked),
            (quarantine._ABSENT, unblocked),
            (unblocked, quarantine._ABSENT),
        )
        for trace in traces:
            with self.subTest(trace=trace), TemporaryDirectory() as tmp:
                path = Path(tmp) / "pending.json"
                path.write_text(json.dumps({"b": quarantine._quarantine_receipt("g", "b")}))
                rows = [row("g", "a"), row("g", "b", blocked=True)]
                client = SweepMutationClient(rows)
                with patch.object(quarantine, "_quarantine_readback", side_effect=trace):
                    actions = quarantine.sweep(
                        client, rows, [], lambda _: (True, "ok"), apply=True,
                        recovery_path=path, verify_delays=(0.5,), sleep=lambda _: None,
                    )
                self.assertEqual(actions[0]["action"], "failed")
                self.assertIn("unresolved", actions[0]["detail"])
                self.assertIn("b", json.loads(path.read_text()))
                self.assertFalse(any(call[0] == "POST" for call in client.calls))

    def test_consistent_stale_receipt_readbacks_leave_unproven_block_held(self):
        from unittest.mock import patch

        for label in ("unblocked", "absent"):
            with self.subTest(label=label), TemporaryDirectory() as tmp:
                path = Path(tmp) / "pending.json"
                path.write_text(json.dumps({"b": quarantine._quarantine_receipt("g", "b")}))
                rows = [row("g", "a"), row("g", "b", blocked=True)]
                client = SweepMutationClient(rows)
                stale = row("g", "b")["model_info"] if label == "unblocked" else quarantine._ABSENT
                with patch.object(quarantine, "_quarantine_readback", return_value=stale):
                    actions = quarantine.sweep(
                        client, rows, [], lambda _: (True, "ok"), apply=True,
                        recovery_path=path, verify_delays=(0.5,), sleep=lambda _: None,
                    )
                self.assertEqual(actions[0]["action"], "failed")
                self.assertIn("b", json.loads(path.read_text()))
                self.assertFalse(any(call[1] == "/model/unblock" for call in client.calls))

    def test_no_verification_window_cannot_prove_a_receipt_negative(self):
        for exists in (False, True):
            with self.subTest(exists=exists), TemporaryDirectory() as tmp:
                path = Path(tmp) / "pending.json"
                path.write_text(json.dumps({"b": quarantine._quarantine_receipt("g", "b")}))
                rows = [row("g", "a")] + ([row("g", "b")] if exists else [])
                client = SweepMutationClient(rows)
                actions = quarantine.sweep(
                    client, rows, [], lambda _: (True, "ok"), apply=True,
                    recovery_path=path, verify_delays=(), sleep=lambda _: None,
                )
                self.assertEqual(actions[0]["action"], "failed")
                self.assertIn("b", json.loads(path.read_text()))

    def test_mixed_receipt_then_healthy_probe_never_clears_ownership(self):
        class ConflictingGateway(SweepMutationClient):
            def __init__(self, rows):
                super().__init__(rows)
                self.tries = 0

            def get(self, path):
                data = super().get(path)
                self.tries += 1
                if self.tries == 1:
                    data["data"][1]["model_info"].pop(quarantine.MARKER, None)
                if self.tries == 2:
                    data["data"][1]["model_info"]["blocked"] = False
                    data["data"][1]["model_info"].pop(quarantine.MARKER, None)
                return data

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pending.json"
            path.write_text(json.dumps({"b": quarantine._quarantine_receipt("g", "b")}))
            rows = [row("g", "a"), row("g", "b", blocked=True, marked=True)]
            registry = deepcopy(rows)
            client = ConflictingGateway(registry)
            actions = quarantine.sweep(
                client, rows, ["g"], lambda _: (True, "ok"), apply=True,
                recovery_path=path, verify_delays=(0.5,), sleep=lambda _: None,
            )
            self.assertEqual(actions[0]["action"], "failed")
            self.assertIn("b", json.loads(path.read_text()))
            self.assertFalse(any(call[0] in ("POST", "PATCH") for call in client.calls))
            self.assertTrue(client.registry[1]["model_info"][quarantine.MARKER])

    def test_failed_marker_response_does_not_undo_a_delayed_marker(self):
        class DelayedMarkerReplica(SweepMutationClient):
            def __init__(self, rows):
                super().__init__(rows)
                self.stale_marker_reads = 2

            def patch(self, path, body):
                super().patch(path, body)
                return {"error_status": 503}

            def get(self, path):
                data = super().get(path)
                info = data["data"][1]["model_info"]
                if self.stale_marker_reads > 0:
                    self.stale_marker_reads -= 1
                    info.pop(quarantine.MARKER, None)
                return data

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pending.json"
            rows = [row("g", "a"), row("g", "b")]
            client = DelayedMarkerReplica(rows)
            actions = quarantine.sweep(
                client, rows, ["g"], lambda _: (False, "unavailable_500"), apply=True,
                recovery_path=path, verify_delays=(0.5,), sleep=lambda _: None,
            )
            self.assertNotIn("/model/unblock", [call[1] for call in client.calls])
            self.assertTrue(client.registry[1]["model_info"]["blocked"])
            self.assertTrue(client.registry[1]["model_info"][quarantine.MARKER])
            self.assertEqual(actions[0]["detail"], "metadata_503;ownership_persisted")
            self.assertEqual(json.loads(path.read_text()), {})

    def test_failed_rollback_with_a_stale_unblocked_read_keeps_receipt(self):
        class StaleAfterRollback(SweepMutationClient):
            def __init__(self, rows, **kwargs):
                super().__init__(rows, **kwargs)
                self.stale_unblocked_reads = 2

            def get(self, path):
                data = super().get(path)
                if any(call[1] == "/model/unblock" for call in self.calls):
                    self.stale_unblocked_reads -= 1
                    if self.stale_unblocked_reads >= 0:
                        data["data"][1]["model_info"]["blocked"] = False
                return data

        for raises, applies in ((False, False), (True, False), (False, True)):
            with self.subTest(raises=raises, applies=applies), TemporaryDirectory() as tmp:
                path = Path(tmp) / "pending.json"
                rows = [row("g", "a"), row("g", "b")]
                client = StaleAfterRollback(
                    rows, patch_error=500, rollback_error=503, rollback_raises=raises,
                    rollback_applies=applies,
                )
                actions = quarantine.sweep(
                    client, rows, ["g"], lambda _: (False, "unavailable_500"), apply=True,
                    recovery_path=path, verify_delays=(0.5,), sleep=lambda _: None,
                )
                self.assertIn("unresolved", actions[0]["detail"])
                self.assertIn("b", json.loads(path.read_text()))
                self.assertEqual(client.registry[1]["model_info"]["blocked"], not applies)
                fresh_client = SweepMutationClient(client.registry)
                recovered = quarantine.sweep(
                    fresh_client, deepcopy(client.registry), [], lambda _: (True, "ok"),
                    apply=True, recovery_path=path, verify_delays=(0.5,), sleep=lambda _: None,
                )
                self.assertNotIn("b", json.loads(path.read_text()))
                self.assertFalse(fresh_client.registry[1]["model_info"]["blocked"])
                self.assertIn(recovered[0]["detail"], ("not_blocked", "block_rolled_back"))

    def test_stale_clear_after_failed_unblock_keeps_ownership_marker(self):
        class StaleAfterFailedRelease(SweepMutationClient):
            def get(self, path):
                data = super().get(path)
                data["data"][1]["model_info"]["blocked"] = False
                return data

        for raises in (False, True):
            with self.subTest(raises=raises), TemporaryDirectory() as tmp:
                path = Path(tmp) / "pending.json"
                rows = [row("g", "a"), row("g", "b", blocked=True, marked=True)]
                client = StaleAfterFailedRelease(
                    rows, rollback_error=503, rollback_raises=raises, rollback_applies=False,
                )
                actions = quarantine.sweep(
                    client, rows, ["g"], lambda _: (True, "ok"), apply=True,
                    recovery_path=path, verify_delays=(0.5,), sleep=lambda _: None,
                )
                self.assertEqual(actions[0]["action"], "failed")
                self.assertEqual(client.registry[1]["model_info"][quarantine.MARKER], True)
                self.assertFalse(any(call[0] == "PATCH" for call in client.calls))

    def test_failed_unblock_with_late_other_owner_never_clears_marker(self):
        class OtherOwnerAppears(SweepMutationClient):
            def post(self, path, body, timeout=None):
                result = super().post(path, body, timeout)
                if path == "/model/unblock":
                    self.registry[1]["model_info"][quarantine.CLIPROXY_MANUAL_BLOCK] = True
                return result

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pending.json"
            rows = [row("g", "a"), row("g", "b", blocked=True, marked=True)]
            client = OtherOwnerAppears(rows)
            actions = quarantine.sweep(
                client, rows, ["g"], lambda _: (True, "ok"), apply=True,
                recovery_path=path, verify_delays=(0.5,), sleep=lambda _: None,
            )
            self.assertEqual(actions[0]["action"], "failed")
            self.assertTrue(client.registry[1]["model_info"][quarantine.MARKER])
            self.assertFalse(any(call[0] == "PATCH" for call in client.calls))

    def test_healthy_release_retries_stale_unblock_and_marker_readbacks(self):
        class LaggingRelease(SweepMutationClient):
            def __init__(self, rows):
                super().__init__(rows)
                self.released = False
                self.stale_unblock_reads = 1
                self.stale_marker_reads = 1

            def post(self, path, body, timeout=None):
                result = super().post(path, body, timeout)
                if path == "/model/unblock":
                    self.released = True
                return result

            def get(self, path):
                data = super().get(path)
                info = data["data"][1]["model_info"]
                if self.stale_unblock_reads > 0:
                    self.stale_unblock_reads -= 1
                    info["blocked"] = True
                if self.released and any(call[0] == "PATCH" for call in self.calls) and self.stale_marker_reads > 0:
                    self.stale_marker_reads -= 1
                    info[quarantine.MARKER] = True
                return data

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pending.json"
            rows = [row("g", "a"), row("g", "b", blocked=True, marked=True)]
            client = LaggingRelease(rows)
            slept = []
            actions = quarantine.sweep(
                client, rows, ["g"], lambda _: (True, "ok"), apply=True,
                recovery_path=path, verify_delays=(0.5,), sleep=slept.append,
            )
            self.assertEqual(actions, [{"model": "g", "deployment": "b", "action": "unblocked"}])
            self.assertEqual(slept, [0.5, 0.5])
            self.assertFalse(client.registry[1]["model_info"]["blocked"])
            self.assertFalse(client.registry[1]["model_info"][quarantine.MARKER])

    def test_healthy_multiple_blocked_siblings_narrow_normally(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pending.json"
            rows = [row("g", "a"), row("g", "b"), row("g", "c")]
            client = SweepMutationClient(rows)
            actions = quarantine.sweep(
                client, rows, ["g"], lambda _: (False, "unavailable_500"), apply=True,
                recovery_path=path, verify_delays=(0.5,), sleep=lambda _: None,
            )
            self.assertEqual([action["deployment"] for action in actions], ["b", "c"])
            self.assertEqual([action["action"] for action in actions], ["blocked", "blocked"])
            self.assertEqual(json.loads(path.read_text()), {})

    def test_uncertain_block_with_unknown_siblings_stops_narrowing(self):
        class UnreadableBlock(SweepMutationClient):
            def get(self, path):
                self.calls.append(("GET", path, None))
                return {"error_status": 503}

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pending.json"
            rows = [row("g", "a"), row("g", "b"), row("g", "c")]
            client = UnreadableBlock(rows, block_error=503)
            actions = quarantine.sweep(
                client, rows, ["g"], lambda _: (False, "unavailable_500"), apply=True,
                recovery_path=path, verify_delays=(0.5,), sleep=lambda _: None,
            )
            self.assertEqual(actions[0]["deployment"], "b")
            self.assertIn("unresolved", actions[0]["detail"])
            blocked = [call[2]["model_id"] for call in client.calls if call[1] == "/model/block"]
            self.assertEqual(blocked, ["b"])
            self.assertEqual(list(json.loads(path.read_text())), ["b"])

    def test_failed_block_compensates_immediately_when_block_is_visible(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pending.json"
            rows = [row("g", "a"), row("g", "b")]
            client = SweepMutationClient(rows, block_error=503)
            slept = []
            actions = quarantine.sweep(
                client, rows, ["g"], lambda _: (False, "unavailable_500"), apply=True,
                recovery_path=path, verify_delays=(0.5, 1.0), sleep=slept.append,
            )
            self.assertEqual(slept, [])
            self.assertEqual(actions[0]["detail"], "block_503;block_rolled_back")
            self.assertEqual(json.loads(path.read_text()), {})
            self.assertFalse(client.registry[1]["model_info"]["blocked"])

    def test_stale_replica_readback_does_not_undo_a_complete_block(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pending.json"
            rows = [row("g", "a"), row("g", "b")]
            stale = {"b": {"id": "b", "mode": "chat", "blocked": True, "max_input_tokens": 400000}}
            client = StaleReplicaClient(rows, stale)
            slept = []
            actions = quarantine.sweep(
                client, rows, ["g"], lambda _: (False, "unavailable_500"),
                apply=True, recovery_path=path, verify_delays=(0.5,), sleep=slept.append,
            )
            self.assertEqual(actions, [{"model": "g", "deployment": "b",
                                        "action": "blocked", "reason": "unavailable_500"}])
            self.assertEqual(slept, [0.5])
            self.assertNotIn("/model/unblock", [call[1] for call in client.calls])
            self.assertEqual(path.read_text().strip(), "{}")

    def test_unconverged_readback_keeps_receipt_instead_of_compensating(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pending.json"
            rows = [row("g", "a"), row("g", "b")]
            stale = {"b": {"id": "b", "mode": "chat", "blocked": True, "max_input_tokens": 400000}}
            client = StaleReplicaClient(rows, stale, stale_gets=5)
            actions = quarantine.sweep(
                client, rows, ["g"], lambda _: (False, "unavailable_500"),
                apply=True, recovery_path=path, verify_delays=(0.5,), sleep=lambda _: None,
            )
            self.assertEqual(actions, [{"model": "g", "deployment": "b", "action": "failed",
                                        "detail": "metadata_unconfirmed;unresolved;readback_unconverged"}])
            self.assertNotIn("/model/unblock", [call[1] for call in client.calls])
            self.assertIn('"b"', path.read_text())

    def test_stale_unblocked_readback_after_marker_failure_keeps_receipt_honest(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pending.json"
            rows = [row("g", "a"), row("g", "b")]
            stale = {"b": {"id": "b", "mode": "chat", "blocked": False, "max_input_tokens": 400000}}
            client = StaleReplicaClient(rows, stale, patch_error=500)
            actions = quarantine.sweep(
                client, rows, ["g"], lambda _: (False, "unavailable_500"),
                apply=True, recovery_path=path, verify_delays=(0.5,), sleep=lambda _: None,
            )
            # The retry sees the block, so it is compensated, not forgotten.
            self.assertEqual(actions[0]["detail"], "metadata_500;block_rolled_back")
            self.assertIn("/model/unblock", [call[1] for call in client.calls])
            self.assertFalse(client.get("/model/info")["data"][1]["model_info"]["blocked"])
            self.assertEqual(path.read_text().strip(), "{}")

    def test_pending_receipt_is_not_cleared_by_one_stale_unblocked_readback(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pending.json"
            path.write_text(json.dumps({"b": quarantine._quarantine_receipt("g", "b")}))
            rows = [row("g", "a"), row("g", "b", blocked=True)]
            stale = {"b": {"id": "b", "mode": "chat", "blocked": False, "max_input_tokens": 400000}}
            client = StaleReplicaClient(rows, stale)
            actions = quarantine.sweep(
                client, rows, [], lambda _: (True, "ok"),
                apply=True, recovery_path=path, verify_delays=(0.5, 1.0), sleep=lambda _: None,
            )
            self.assertEqual(actions[0]["action"], "failed")
            self.assertIn("b", json.loads(path.read_text()))
            self.assertNotIn("/model/unblock", [call[1] for call in client.calls])
            actions = quarantine.sweep(
                client, rows, [], lambda _: (True, "ok"),
                apply=True, recovery_path=path, verify_delays=(0.5,), sleep=lambda _: None,
            )
            self.assertEqual(actions[0]["action"], "unblocked")
            self.assertIn("/model/unblock", [call[1] for call in client.calls])
            self.assertFalse(client.get("/model/info")["data"][1]["model_info"]["blocked"])

    def test_recovery_waits_for_a_marker_still_replicating(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pending.json"
            path.write_text(json.dumps({"b": quarantine._quarantine_receipt("g", "b")}))
            rows = [row("g", "a"), row("g", "b", blocked=True, marked=True)]
            stale = {"b": {"id": "b", "mode": "chat", "blocked": True, "max_input_tokens": 400000}}
            client = StaleReplicaClient(rows, stale)
            actions = quarantine.sweep(
                client, rows, [], lambda _: (True, "ok"),
                apply=True, recovery_path=path, verify_delays=(0.5,), sleep=lambda _: None,
            )
            self.assertEqual(actions, [{"model": "g", "deployment": "b",
                                        "action": "retained", "detail": "ownership_persisted"}])
            self.assertNotIn("/model/unblock", [call[1] for call in client.calls])
            self.assertEqual(path.read_text().strip(), "{}")

    def test_receipt_for_a_deleted_deployment_clears_only_after_settled_reads(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pending.json"
            path.write_text(json.dumps({"gone": quarantine._quarantine_receipt("g", "gone")}))
            rows = [row("g", "a"), row("g", "b")]
            client = SweepMutationClient(rows)
            slept = []
            actions = quarantine.sweep(
                client, rows, ["g"], lambda _: (False, "unavailable_500"),
                apply=True, recovery_path=path, verify_delays=(0.5,), sleep=slept.append,
            )
            self.assertEqual(actions, [
                {"model": "g", "deployment": "gone", "action": "cleared",
                 "detail": "deployment_absent"},
                {"model": "g", "deployment": "b", "action": "blocked",
                 "reason": "unavailable_500"},
            ])
            self.assertEqual(slept, [0.5])
            self.assertEqual(path.read_text().strip(), "{}")
            self.assertEqual([c[1] for c in client.calls if c[0] == "POST"], ["/model/block"])

    def test_receipt_for_a_block_that_never_landed_clears_after_the_reload_window(self):
        # Interrupted after the receipt write but before /model/block: the row is
        # really unblocked. Only a full window of unblocked reads clears the
        # receipt; keeping it forever would stop this group being narrowed.
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pending.json"
            path.write_text(json.dumps({"b": quarantine._quarantine_receipt("g", "b")}))
            rows = [row("g", "a"), row("g", "b")]
            client = SweepMutationClient(rows)
            slept = []
            actions = quarantine.sweep(
                client, rows, ["g"], lambda _: (False, "unavailable_500"),
                apply=True, recovery_path=path, verify_delays=(0.5, 1.0), sleep=slept.append,
            )
            self.assertEqual(slept, [0.5, 1.0])
            self.assertEqual(actions, [
                {"model": "g", "deployment": "b", "action": "cleared", "detail": "not_blocked"},
                {"model": "g", "deployment": "b", "action": "blocked", "reason": "unavailable_500"},
            ])
            self.assertEqual(path.read_text().strip(), "{}")

    def test_unreadable_registry_keeps_the_receipt(self):
        class Failing(SweepMutationClient):
            def get(self, path):
                self.calls.append(("GET", path, None))
                return {"error_status": 503}

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pending.json"
            path.write_text(json.dumps({"b": quarantine._quarantine_receipt("g", "b")}))
            rows = [row("g", "a"), row("g", "b", blocked=True)]
            actions = quarantine.sweep(
                Failing(rows), rows, [], lambda _: (True, "ok"),
                apply=True, recovery_path=path, verify_delays=(0.5,), sleep=lambda _: None,
            )
            self.assertEqual(actions[0]["detail"], "unresolved;readback_unavailable")
            self.assertIn('"b"', path.read_text())

    def test_receipt_outside_the_group_does_not_freeze_narrowing(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pending.json"
            # The deployment now serves another group, so the receipt cannot be read back.
            path.write_text(json.dumps({"x": quarantine._quarantine_receipt("g", "x")}))
            rows = [row("g", "a"), row("g", "b"), row("h", "x", blocked=True)]
            client = SweepMutationClient(rows)
            actions = quarantine.sweep(
                client, rows, ["g"], lambda _: (False, "unavailable_500"),
                apply=True, recovery_path=path, verify_delays=(), sleep=lambda _: None,
            )
            self.assertEqual(actions[0]["detail"], "unresolved;readback_unavailable")
            self.assertEqual(actions[1], {"model": "g", "deployment": "b",
                                          "action": "blocked", "reason": "unavailable_500"})
            self.assertIn('"x"', path.read_text())

    def test_settled_first_readback_never_sleeps(self):
        rows = [row("g", "a"), row("g", "b", blocked=True, marked=True)]
        slept = []
        observed = quarantine._settled_readback(
            SweepMutationClient(rows), "g", "b", lambda seen: seen.get("blocked"),
            (0.5, 1.0), slept.append,
        )
        self.assertTrue(observed["blocked"])
        self.assertEqual(slept, [])

    def test_a_row_without_model_info_is_skipped_not_crashed(self):
        rows = [row("g", "a"), row("g", "b"), {"model_name": "g"}]
        rows[2]["litellm_params"] = {"model": "openai/g"}
        client = SweepMutationClient(rows[:2])
        actions = quarantine.sweep(
            client, rows, ["g"], lambda _: (False, "unavailable_500"), apply=True,
        )
        self.assertEqual(actions, [
            {"model": "g", "deployment": "b", "action": "blocked", "reason": "unavailable_500"},
            {"model": "g", "action": "skipped", "reason": "no_deployment_id"},
        ])

    def test_unwritable_receipt_prevents_block(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "missing" / "pending.json"
            rows = [row("g", "a"), row("g", "b")]
            client = SweepMutationClient(rows)
            actions = quarantine.sweep(
                client, rows, ["g"], lambda _: (False, "unavailable_500"),
                apply=True, recovery_path=path,
            )
            self.assertEqual(actions[0]["detail"], "recovery_receipt_write_failed")
            self.assertEqual(client.calls, [])
            self.assertFalse(rows[1]["model_info"]["blocked"])

    def test_failed_recovery_unblock_keeps_durable_marker(self):
        rows = [row("g", "a"), row("g", "b", blocked=True, marked=True)]
        client = SweepMutationClient(rows, rollback_raises=True, rollback_applies=False)
        actions = quarantine.sweep(client, rows, ["g"], lambda _: (True, "ok"), apply=True)
        self.assertEqual(actions[0]["action"], "failed")
        self.assertTrue(rows[1]["model_info"]["blocked"])
        self.assertTrue(client.get("/model/info")["data"][1]["model_info"][quarantine.MARKER])
        self.assertFalse(any(call[0] == "PATCH" for call in client.calls))

    def test_a_group_registered_in_the_wrong_mode_is_not_narrowed(self):
        # The provider rejected the chat shape, so no deployment is proven dead;
        # narrowing would take a live model out of routing for a catalogue bug.
        rows = [row("g", "a"), row("g", "b")]
        actions = quarantine.sweep(
            FakeClient(), rows, ["g"], lambda name: (False, "not_chat"), apply=True
        )
        self.assertEqual(
            actions, [{"model": "g", "action": "skipped", "reason": "not_chat"}]
        )
        self.assertFalse(any(item["model_info"]["blocked"] for item in rows))

    def test_the_last_live_deployment_is_left_alone(self):
        rows = [row("g", "a")]
        actions = quarantine.sweep(FakeClient(), rows, ["g"], lambda name: (False, "unavailable_500"))
        self.assertEqual(actions[0]["action"], "kept")
        self.assertFalse(rows[0]["model_info"]["blocked"])

    def test_only_our_own_block_is_lifted(self):
        rows = [row("g", "a", blocked=True, marked=True), row("g", "b", blocked=True)]
        client = FakeClient()
        actions = quarantine.sweep(client, rows, ["g"], lambda name: (True, "ok"), apply=True)
        self.assertEqual(actions, [{"model": "g", "deployment": "a", "action": "unblocked"}])
        self.assertIn(("POST", "/model/unblock", {"model_id": "a"}), client.calls)
        self.assertNotIn(("POST", "/model/unblock", {"model_id": "b"}), client.calls)

    def test_recovery_considers_blocked_context_when_live_sibling_is_too_small(self):
        rows = [row("g", "long", blocked=True, marked=True), row("g", "short", window=10000)]
        client = FakeClient()
        actions = quarantine.sweep(client, rows, ["g"], lambda name: (True, "ok"), apply=True)
        self.assertEqual(actions, [{"model": "g", "deployment": "long", "action": "unblocked"}])

    def test_a_preview_run_writes_nothing(self):
        rows = [row("g", "a"), row("g", "b")]
        client = FakeClient()
        quarantine.sweep(client, rows, ["g"], lambda name: (False, "unavailable_429"))
        self.assertEqual(client.calls, [])

    def test_last_context_floor_deployment_is_not_blocked(self):
        # A holds the only deployment above the context floor (400k) but is
        # unhealthy; B is healthy yet below the floor (32k < 128k). Blocking A
        # would drop the group below the floor, so A is kept instead.
        rows = [
            row("g", "long", window=400000, marked=False),
            row("g", "short", window=32000, marked=False),
        ]
        client = FakeClient()
        actions = quarantine.sweep(
            client, rows, ["g"],
            probe=lambda name: (False, "unavailable_500"),
            health=lambda dep: "unhealthy" if dep == "long" else "ok",
        )
        kept = [a for a in actions if a["action"] == "kept"]
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["deployment"], "long")
        self.assertFalse(rows[0]["model_info"]["blocked"])
        self.assertFalse(rows[1]["model_info"]["blocked"])

    def test_last_context_floor_deployment_is_kept_without_per_deployment_health(self):
        # With no deployment-scoped health the sweep narrows to the first live
        # row; when that row is the short one, the only long-context deployment
        # must still not be blocked.
        for order in (("short", "long"), ("long", "short")):
            with self.subTest(order=order):
                rows = [
                    row("g", dep, window=400000 if dep == "long" else 32000,
                        marked=False)
                    for dep in order
                ]
                client = FakeClient()
                actions = quarantine.sweep(
                    client, rows, ["g"],
                    probe=lambda name: (False, "unavailable_500"), apply=True,
                )
                long_row = next(r for r in rows if r["model_info"]["id"] == "long")
                self.assertFalse(long_row["model_info"]["blocked"])
                self.assertNotIn(
                    ("POST", "/model/block", {"model_id": "long"}),
                    [tuple(c) for c in client.calls],
                )
                self.assertTrue(actions)


class LiveFailureSweepTest(unittest.TestCase):
    def test_blocks_managed_deployment_failing_on_live_surface_even_when_acompletion_passes(self):
        from datetime import datetime, timezone

        rows = [
            {
                "model_name": "glm-5.3-flash",
                "litellm_params": {"model": "hosted_vllm/z-ai/glm-5.3-flash"},
                "model_info": {"id": "glm-1", "mode": "chat", "blocked": False, "max_input_tokens": 1000000},
            },
            row("claude-opus-5-5", "opus-1"),
        ]
        stats = [
            {"model_id": "glm-1", "model": "hosted_vllm/z-ai/glm-5.3-flash", "call_type": "acompletion", "ok": 40, "bad": 0},
            {"model_id": "glm-1", "model": "hosted_vllm/z-ai/glm-5.3-flash", "call_type": "anthropic_messages", "ok": 1, "bad": 41},
            {"model_id": "opus-1", "model": "openai/claude-opus-5-5", "call_type": "anthropic_messages", "ok": 300, "bad": 2},
        ]
        client = FakeClient()
        now = datetime(2026, 11, 27, 10, 0, 0, tzinfo=timezone.utc)
        actions = quarantine.live_failure_sweep(
            client, rows, ["glm-5.3-flash", "claude-opus-5-5"], stats, apply=True, now=now
        )
        self.assertEqual(actions, [{
            "model": "glm-5.3-flash",
            "deployment": "glm-1",
            "action": "blocked",
            "reason": "anthropic_messages:41/42",
        }])
        self.assertTrue(rows[0]["model_info"]["blocked"])
        self.assertTrue(rows[0]["model_info"][quarantine.LIVE_FAILURE_MARKER])
        self.assertEqual(rows[0]["model_info"][quarantine.LIVE_FAILURE_AT], "2026-11-27T10:00:00Z")
        self.assertFalse(rows[1]["model_info"]["blocked"])
        self.assertIn(("POST", "/model/block", {"model_id": "glm-1"}), client.calls)

    def test_synthetic_sweep_does_not_unblock_live_failure_marker(self):
        rows = [
            {
                "model_name": "glm-5.3-flash",
                "litellm_params": {"model": "hosted_vllm/z-ai/glm-5.3-flash"},
                "model_info": {
                    "id": "glm-1",
                    "mode": "chat",
                    "blocked": True,
                    "max_input_tokens": 1000000,
                    quarantine.LIVE_FAILURE_MARKER: True,
                },
            }
        ]
        client = FakeClient()
        actions = quarantine.sweep(client, rows, ["glm-5.3-flash"], lambda name: (True, "ok"), apply=True)
        self.assertEqual(actions, [])
        self.assertTrue(rows[0]["model_info"]["blocked"])
        self.assertEqual(client.calls, [])

    def test_transport_migration_resets_stale_model_string_failures(self):
        rows = [
            {
                "model_name": "nemotron-3.5-lightning",
                "litellm_params": {"model": "hosted_vllm/nvidia/nemotron-3.5-lightning"},
                "model_info": {"id": "nem-1", "mode": "chat", "blocked": False, "max_input_tokens": 1000000},
            },
            row("claude-opus-5-5", "opus-1"),
        ]
        stats = [
            {"model_id": "nem-1", "model": "openai/nvidia/nemotron-3.5-lightning", "call_type": "aresponses", "ok": 0, "bad": 10},
        ]
        client = FakeClient()
        actions = quarantine.live_failure_sweep(client, rows, ["nemotron-3.5-lightning"], stats, apply=True)
        self.assertEqual(actions, [])
        self.assertFalse(rows[0]["model_info"]["blocked"])

    def test_unmanaged_models_are_ignored(self):
        rows = [
            {
                "model_name": "clef",
                "litellm_params": {"model": "hosted_vllm/clef"},
                "model_info": {"id": "clef-1", "mode": "chat", "blocked": False, "max_input_tokens": 200000},
            },
            row("claude-opus-5-5", "opus-1"),
        ]
        stats = [
            {"model_id": "clef-1", "model": "hosted_vllm/clef", "call_type": "acompletion", "ok": 0, "bad": 10},
        ]
        actions = quarantine.live_failure_sweep(FakeClient(), rows, ["claude-opus-5-5"], stats, apply=True)
        self.assertEqual(actions, [])
        self.assertFalse(rows[0]["model_info"]["blocked"])

    def test_never_empties_last_eligible_chat_model(self):
        rows = [
            {
                "model_name": "glm-5.3-flash",
                "litellm_params": {"model": "hosted_vllm/z-ai/glm-5.3-flash"},
                "model_info": {"id": "glm-1", "mode": "chat", "blocked": False, "max_input_tokens": 1000000},
            }
        ]
        stats = [
            {"model_id": "glm-1", "model": "hosted_vllm/z-ai/glm-5.3-flash", "call_type": "anthropic_messages", "ok": 0, "bad": 10},
        ]
        client = FakeClient()
        actions = quarantine.live_failure_sweep(client, rows, ["glm-5.3-flash"], stats, apply=True)
        self.assertEqual(actions[0]["action"], "kept")
        self.assertFalse(rows[0]["model_info"]["blocked"])
        self.assertEqual(client.calls, [])

    def test_cooldown_unblocks_only_our_live_failure_mark_after_retry_hours(self):
        from datetime import datetime, timezone

        rows = [
            {
                "model_name": "glm-5.3-flash",
                "litellm_params": {"model": "hosted_vllm/z-ai/glm-5.3-flash"},
                "model_info": {
                    "id": "glm-auto",
                    "mode": "chat",
                    "blocked": True,
                    "max_input_tokens": 1000000,
                    quarantine.LIVE_FAILURE_MARKER: True,
                    quarantine.LIVE_FAILURE_AT: "2026-11-26T09:00:00Z",
                    quarantine.LIVE_FAILURE_REASON: "anthropic_messages:41/42",
                },
            },
            {
                "model_name": "glm-5.3-flash",
                "litellm_params": {"model": "hosted_vllm/z-ai/glm-5.3-flash"},
                "model_info": {
                    "id": "glm-manual",
                    "mode": "chat",
                    "blocked": True,
                    "max_input_tokens": 1000000,
                },
            },
        ]
        client = FakeClient()
        early = datetime(2026, 11, 27, 8, 59, 0, tzinfo=timezone.utc)
        self.assertEqual(quarantine.live_failure_sweep(client, rows, [], [], apply=True, now=early), [])
        later = datetime(2026, 11, 27, 9, 0, 1, tzinfo=timezone.utc)
        actions = quarantine.live_failure_sweep(client, rows, [], [], apply=True, now=later)
        self.assertEqual(actions, [{
            "model": "glm-5.3-flash",
            "deployment": "glm-auto",
            "action": "unblocked",
            "reason": "live_failure_cooldown_elapsed",
        }])
        self.assertFalse(rows[0]["model_info"]["blocked"])
        self.assertFalse(rows[0]["model_info"][quarantine.LIVE_FAILURE_MARKER])
        self.assertTrue(rows[1]["model_info"]["blocked"])

    def test_preview_writes_nothing(self):
        rows = [
            {
                "model_name": "glm-5.3-flash",
                "litellm_params": {"model": "hosted_vllm/z-ai/glm-5.3-flash"},
                "model_info": {"id": "glm-1", "mode": "chat", "blocked": False, "max_input_tokens": 1000000},
            },
            row("claude-opus-5-5", "opus-1"),
        ]
        stats = [
            {"model_id": "glm-1", "model": "hosted_vllm/z-ai/glm-5.3-flash", "call_type": "anthropic_messages", "ok": 0, "bad": 8},
        ]
        client = FakeClient()
        actions = quarantine.live_failure_sweep(client, rows, ["glm-5.3-flash"], stats, apply=False)
        self.assertEqual(actions[0]["action"], "blocked")
        self.assertEqual(client.calls, [])

    def test_cooldown_keeps_other_block_owners(self):
        for marker in (quarantine.MARKER, quarantine.BUDGET_MARKER):
            with self.subTest(marker=marker):
                deployment = row("g", "long", blocked=True)
                deployment["model_info"].update({
                    quarantine.LIVE_FAILURE_MARKER: True,
                    quarantine.LIVE_FAILURE_AT: "2020-01-01T00:00:00Z",
                    marker: True,
                })
                client = FakeClient()
                actions = quarantine.live_failure_sweep(client, [deployment], [], [], apply=True)
                self.assertEqual(actions, [])
                self.assertEqual(client.calls, [])
                self.assertTrue(deployment["model_info"]["blocked"])

    def test_short_live_sibling_cannot_replace_last_eligible_deployment(self):
        stats = [{"model_id": "a", "model": "openai/g", "bad": 8}]
        for has_alternative in (False, True):
            with self.subTest(has_alternative=has_alternative):
                rows = [row("g", "a"), row("g", "b", window=10000),
                        row("legacy-batch", "batch")]
                if has_alternative:
                    rows.append(row("other", "c"))
                actions = quarantine.live_failure_sweep(FakeClient(), rows, ["g"], stats)
                self.assertEqual(actions[0]["action"], "blocked" if has_alternative else "kept")

    def test_failed_metadata_patch_reports_failure_and_attempts_rollback(self):
        class FailureClient(FakeClient):
            def post(self, path, body, timeout=None):
                super().post(path, body, timeout)
                return {"error_status": 503} if path == "/model/unblock" and rollback_fails else {}

            def patch(self, path, body):
                super().patch(path, body)
                return {"error_status": 500}

        stats = [{"model_id": "a", "model": "openai/g", "bad": 8}]
        for rollback_fails in (False, True):
            with self.subTest(rollback_fails=rollback_fails):
                rows = [row("g", "a"), row("g", "b")]
                client = FailureClient()
                actions = quarantine.live_failure_sweep(client, rows, ["g"], stats, apply=True)
                self.assertEqual([call[1] for call in client.calls],
                                 ["/model/block", "/model/a/update", "/model/unblock"])
                self.assertEqual(actions[0]["action"], "failed")
                self.assertEqual(actions[0]["detail"], "metadata_500;" + (
                    "rollback_503" if rollback_fails else "block_rolled_back"
                ))
                self.assertEqual(rows[0]["model_info"]["blocked"], rollback_fails)
                self.assertNotIn(quarantine.LIVE_FAILURE_MARKER, rows[0]["model_info"])

    def test_spend_failure_stats_fails_closed_on_runner_error(self):
        class Fail:
            returncode = 1
            stdout = ""

        self.assertEqual(quarantine.spend_failure_stats(runner=lambda *a, **k: Fail()), [])

    def test_spend_failure_window_reads_start_time_as_utc(self):
        """The naive UTC start-time column is compared in UTC."""
        self.assertIn('"startTime" AT TIME ZONE $$UTC$$', quarantine.SPEND_FAILURE_QUERY)
        self.assertNotIn('"startTime" >= CURRENT_TIMESTAMP', quarantine.SPEND_FAILURE_QUERY)

    def test_spend_failure_query_ignores_fallback_and_context_window_errors(self):
        query = quarantine.SPEND_FAILURE_QUERY
        self.assertIn("NOT ILIKE '%%unknown provider%%'", query)
        self.assertIn("NOT ILIKE '%%Context Window exceeded%%'", query)
        self.assertIn("NOT ILIKE '%%No models have context window%%'", query)

    def test_spend_failure_query_returns_fixed_categories_without_raw_errors(self):
        query = quarantine.SPEND_FAILURE_QUERY
        for category in (
            "permanent", "unsupported_effort", "rate_limited",
            "upstream_error", "timeout", "unknown",
        ):
            self.assertIn(f"AS {category}", query)
        self.assertNotIn("SELECT error_message", query)
        self.assertIn("default_transaction_read_only=on", query)
        self.assertIn("AS requests", query)
        self.assertIn("NOT ILIKE '%%context_length_exceeded%%'", query)
        self.assertIn("NOT ILIKE '%%maximum context length%%'", query)

    def test_spend_failure_report_separates_empty_window_from_unavailable(self):
        class Complete:
            returncode = 0
            stdout = "[]"

        class Broken:
            returncode = 1
            stdout = ""

        self.assertEqual(
            quarantine.spend_failure_report(runner=lambda *a, **k: Complete()),
            {"available": True, "rows": []},
        )
        self.assertEqual(
            quarantine.spend_failure_report(runner=lambda *a, **k: Broken()),
            {"available": False, "rows": []},
        )

    def test_failure_stats_from_report_counts_rate_limit_incidence(self):
        # Unsupported-effort, upstream, timeout and unknown failures stay
        # out, but rate-limit incidence is allocation evidence (ADR 0047).
        report = {
            "available": True,
            "rows": [{
                "model_id": "dep-effort", "model": "provider/model",
                "call_type": "acompletion", "requests": 27,
                "ok": 0, "permanent": 0, "unsupported_effort": 10,
                "rate_limited": 8, "upstream_error": 4,
                "timeout": 3, "unknown": 2,
            }, {
                "model_id": "dep-permanent", "model": "provider/other",
                "call_type": "anthropic_messages", "requests": 10,
                "ok": 1, "permanent": 3, "unsupported_effort": 2,
                "rate_limited": 1, "upstream_error": 2,
                "timeout": 1, "unknown": 0,
            }],
        }

        self.assertEqual(quarantine.failure_stats_from_report(report), [{
            "model_id": "dep-effort", "model": "provider/model",
            "call_type": "acompletion", "requests": 27,
            "ok": 0, "bad": 8, "rate_limited": 8,
            "context_limited": 0, "permanent": 0,
        }, {
            "model_id": "dep-permanent", "model": "provider/other",
            "call_type": "anthropic_messages", "requests": 10,
            "ok": 1, "bad": 4, "rate_limited": 1,
            "context_limited": 0, "permanent": 3,
        }])
        self.assertEqual(
            quarantine.failure_stats_from_report({"available": False, "rows": []}), []
        )

    def test_permanent_sql_count_is_not_reduced_by_unsupported_effort_again(self):
        """A distinct effort-shape failure cannot cancel a permanent HTTP failure."""
        class Complete:
            returncode = 0
            stdout = json.dumps([{
                "model_id": "dep", "model": "provider/model", "call_type": "acompletion",
                "requests": 9, "ok": 0, "permanent": 8, "unsupported_effort": 1,
                "rate_limited": 0, "upstream_error": 0, "timeout": 0, "unknown": 0,
            }])

        stats = quarantine.spend_failure_stats(runner=lambda *args, **kwargs: Complete())
        self.assertEqual(stats, [{
            "model_id": "dep", "model": "provider/model", "call_type": "acompletion",
            "requests": 9, "ok": 0, "bad": 8, "rate_limited": 0,
            "context_limited": 0, "permanent": 8,
        }])
        # These are disjoint SQL predicates: the adapter must not reinterpret
        # permanent as a pre-exclusion total when building legacy sweep input.
        self.assertIn("AND NOT (COALESCE", quarantine.SPEND_FAILURE_QUERY)
        permanent_predicate = quarantine.SPEND_FAILURE_QUERY.split("AS permanent", 1)[0]
        self.assertIn("UnsupportedParamsError", permanent_predicate)
        self.assertIn("reasoning_effort", permanent_predicate)

    def test_spend_failure_report_discards_malformed_rows_and_bounds_categories(self):
        class Complete:
            returncode = 0
            stdout = json.dumps([
                {
                    "model_id": "d1", "model": "provider/model", "call_type": "acompletion",
                    "requests": 12, "ok": 2, "permanent": 3,
                    "unsupported_effort": 5, "effort_attempts": 5,
                    "rate_limited": 1, "upstream_error": 1,
                    "timeout": 0, "unknown": 0,
                    "error_message": "secret must not escape",
                },
                {"model_id": None, "model": "bad", "call_type": "acompletion"},
                "not-a-row",
            ])

        result = quarantine.spend_failure_report(runner=lambda *a, **k: Complete())
        self.assertTrue(result["available"])
        self.assertEqual(len(result["rows"]), 1)
        self.assertEqual(result["rows"][0]["unsupported_effort"], 5)
        self.assertNotIn("error_message", result["rows"][0])

class CliproxyRecoverySweepTest(unittest.TestCase):
    def _cp_row(self, name, dep_id, upstream, *, blocked=True, extra_info=None):
        info = {"id": dep_id, "mode": "chat", "blocked": blocked}
        if extra_info:
            info.update(extra_info)
        return {
            "model_name": name,
            "litellm_params": {
                "model": upstream,
                "api_base": "http://192.168.68.3:8317/v1",
                "litellm_credential_name": quarantine.CLIPROXY_CREDENTIAL,
            },
            "model_info": info,
        }

    def test_recovery_health_probes_use_bounded_parallelism_before_writes(self):
        """Independent deployment probes must not hold the controller lock one timeout at a time."""
        from threading import Barrier

        rows = [self._cp_row("first", "cp-1", "openai/first", extra_info={quarantine.MARKER: True}),
                self._cp_row("second", "cp-2", "openai/second", extra_info={quarantine.MARKER: True})]
        barrier = Barrier(2)
        def health(identifier):
            barrier.wait(timeout=3)
            return "unhealthy"
        client = FakeClient()
        actions = quarantine.cliproxy_recovery_sweep(client, rows, health, workers=2, apply=True)
        self.assertEqual([row["deployment"] for row in actions], ["cp-1", "cp-2"])
        self.assertTrue(all(row["reason"] == "health_unhealthy" for row in actions))
        self.assertEqual(client.calls, [])
        self.assertTrue(all(row["model_info"]["blocked"] for row in rows))

    def test_unblocks_recovered_cliproxy_deployments_and_deduplicates_probes(self):
        rows = [
            self._cp_row("claude-sonnet-5-5", "cp-1", "anthropic/claude-sonnet-5-5",
                         extra_info={quarantine.MARKER: True}),
            self._cp_row("claude-sonnet-5-5-high", "cp-2", "anthropic/claude-sonnet-5-5"),
            self._cp_row("gpt-6-astra", "cp-3", "openai/gpt-6-astra"),
        ]
        probed = []

        def fake_health(mid):
            probed.append(mid)
            return "ok" if mid == "cp-1" else "rate_limited"

        class RecoveryClient(FakeClient):
            def get(self, path):
                return {"data": [{"model_info": {
                    "id": "cp-1", "blocked": False, quarantine.MARKER: False,
                }}]}

        client = RecoveryClient()

        def direct(mid):
            return {"ok": mid == "cp-1", "deployment_id": mid}
        actions = quarantine.cliproxy_recovery_sweep(
            client, rows, fake_health,
            catalog_ids={"claude-sonnet-5-5", "gpt-6-astra"},
            retired=set(), apply=True, workers=1, direct_verify=direct,
        )
        # Every deployment ID is probed independently; no shared group result.
        self.assertEqual(probed, ["cp-1"])
        self.assertEqual([a["deployment"] for a in actions], ["cp-1"])
        self.assertEqual(actions[0]["action"], "unblocked")
        self.assertFalse(rows[0]["model_info"]["blocked"])
        self.assertFalse(rows[0]["model_info"][quarantine.MARKER])
        self.assertTrue(rows[1]["model_info"]["blocked"])
        self.assertTrue(rows[2]["model_info"]["blocked"])
        unblocks = [c[2]["model_id"] for c in client.calls if c[1] == "/model/unblock"]
        self.assertEqual(unblocks, ["cp-1"])

    def test_respects_safety_exclusions_and_catalog_membership(self):
        rows = [
            self._cp_row("__advisor_helper", "cp-int", "anthropic/claude-fable-5-2"),
            self._cp_row("claude-haiku-4-5-blocked", "cp-blk", "anthropic/claude-fable-5-2"),
            self._cp_row("claude-opus-4-5", "cp-ret", "anthropic/claude-opus-5-5"),
            self._cp_row("claude-fable-5-2", "cp-live", "anthropic/claude-fable-5-2",
                         extra_info={quarantine.LIVE_FAILURE_MARKER: True}),
            self._cp_row("claude-fable-5-1", "cp-man", "anthropic/claude-fable-5-1",
                         extra_info={quarantine.CLIPROXY_MANUAL_BLOCK: True}),
            self._cp_row("gpt-5.5", "cp-absent", "openai/gpt-5.5"),
            {
                "model_name": "gpt-6-astra",
                "litellm_params": {"model": "openai/gpt-6-astra", "litellm_credential_name": "OpenAI-API-other"},
                "model_info": {"id": "other-1", "mode": "chat", "blocked": True},
            },
        ]
        probed = []
        client = FakeClient()
        actions = quarantine.cliproxy_recovery_sweep(
            client, rows, lambda mid: (probed.append(mid), "ok")[1],
            catalog_ids={"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5"},
            retired={"claude-opus-4-5"},
            apply=True,
            workers=1,
        )
        self.assertEqual(probed, [])
        self.assertEqual(actions, [])
        self.assertEqual(client.calls, [])

    def test_health_is_pinned_per_deployment_and_no_state_backoff_is_written(self):
        rows = [
            self._cp_row("gpt-6-astra", "cp-rl", "openai/gpt-6-astra",
                         extra_info={quarantine.MARKER: True}),
            self._cp_row("deepseek-v4-pro", "cp-nf", "deepseek/devin/deepseek-v4-pro",
                         extra_info={quarantine.MARKER: True}),
        ]
        probed = []
        def health(mid):
            probed.append(mid)
            return "rate_limited"
        actions = quarantine.cliproxy_recovery_sweep(
            FakeClient(), rows, health,
            catalog_ids={"gpt-6-astra", "devin/deepseek-v4-pro"},
            retired=set(), apply=True,
            direct_verify=lambda mid: {"ok": True, "deployment_id": mid},
        )
        self.assertEqual(probed, ["cp-nf", "cp-rl"])
        self.assertTrue(all(item["action"] == "kept" for item in actions))

    def test_alias_projection_is_probed_once_and_foreign_blocks_veto_recovery(self):
        """Repeated registry IDs do not repeat writes or bypass manual evidence."""
        from copy import deepcopy

        owned = self._cp_row("canonical", "cp-id", "openai/upstream",
                             extra_info={quarantine.MARKER: True})
        alias = deepcopy(owned)
        alias["model_name"] = "redirect"
        probed = []
        actions = quarantine.cliproxy_recovery_sweep(
            FakeClient(), [owned, alias],
            lambda mid: (probed.append(mid), "ok")[1],
            catalog_ids={"upstream"},
            direct_verify=lambda mid: {"ok": True, "deployment_id": mid},
        )
        self.assertEqual(probed, ["cp-id"])
        self.assertEqual(len(actions), 1)
        alias["model_info"][quarantine.CLIPROXY_MANUAL_BLOCK] = True
        probed.clear()
        actions = quarantine.cliproxy_recovery_sweep(
            FakeClient(), [owned, alias],
            lambda mid: (probed.append(mid), "ok")[1],
            catalog_ids={"upstream"},
            direct_verify=lambda mid: {"ok": True, "deployment_id": mid},
        )
        self.assertEqual(actions, [])
        self.assertEqual(probed, [])

    def test_retired_alias_markers_cannot_veto_the_live_target(self):
        owned = self._cp_row("canonical", "cp-id", "openai/upstream",
                             extra_info={quarantine.MARKER: True})
        for marker in (quarantine.CLIPROXY_MANUAL_BLOCK, quarantine.LIVE_FAILURE_MARKER,
                       "foreign_blocked"):
            with self.subTest(marker=marker):
                retired = self._cp_row("retired", "cp-id", "openai/upstream",
                                       extra_info={marker: True})
                actions = quarantine.cliproxy_recovery_sweep(
                    FakeClient(), [retired, owned], lambda mid: "ok", retired={"retired"},
                    direct_verify=lambda mid: {"ok": True, "deployment_id": mid},
                )
                self.assertEqual([(a["model"], a["action"]) for a in actions],
                                 [("canonical", "would_probe")])

    def test_cooldown_is_never_reset_or_reprobed_globally(self):
        rows = [self._cp_row("claude-fable-5-2", "cp-claude", "anthropic/claude-fable-5-2",
                             extra_info={quarantine.MARKER: True})]
        reset_calls = []
        client = FakeClient()
        actions = quarantine.cliproxy_recovery_sweep(
            client, rows,
            lambda _mid: ("rate_limited", "all credentials for model are cooling down"),
            catalog_ids={"claude-fable-5-2"}, retired=set(), apply=True,
            reset_cooldowns=lambda: reset_calls.append(True),
            direct_verify=lambda mid: {"ok": True, "deployment_id": mid},
        )
        self.assertEqual(reset_calls, [])
        self.assertEqual(actions[0]["reason"], "health_rate_limited")
        self.assertEqual(client.calls, [])

    def test_preview_never_resets_cliproxy_cooldowns(self):
        rows = [self._cp_row("claude-fable-5-2", "cp-claude", "anthropic/claude-fable-5-2")]
        reset_calls = []
        actions = quarantine.cliproxy_recovery_sweep(
            FakeClient(), rows,
            lambda _mid: ("rate_limited", "all credentials are cooling down"),
            catalog_ids={"claude-fable-5-2"},
            retired=set(),
            apply=False,
            workers=1,
            reset_cooldowns=lambda: (reset_calls.append(True), "service_restart")[1],
        )
        self.assertEqual(reset_calls, [])
        self.assertEqual(actions, [])

    def test_a_malformed_block_response_does_not_escape_the_rollback(self):
        """A failed rollback must not leave the deployment unblocked.

        Client parses successful responses with json.loads and does not catch
        decoding errors, so a malformed block response would raise out of the
        sweep -- after the unblock, before the block was restored.
        """
        rows = [self._cp_row("claude-fable-5-2", "cp-1", "anthropic/claude-fable-5-2",
                             extra_info={quarantine.MARKER: True})]

        class GarbledBlock(FakeClient):
            def post(self, path, body, timeout=None):
                self.calls.append(("POST", path, body))
                if path == "/model/block":
                    raise ValueError("Expecting value: line 1 column 1")
                return {}

        client = GarbledBlock()
        actions = quarantine.cliproxy_recovery_sweep(
            client, rows, lambda mid: "ok",
            catalog_ids={"claude-fable-5-2"}, retired=set(), apply=True,
            workers=1, direct_verify=lambda mid: {"ok": False, "reason": "bad_answer"},
        )
        self.assertEqual(actions[0]["action"], "failed")
        self.assertIn("reblock_error:ValueError", actions[0]["detail"])
        # The block call itself was still attempted: the rollback path ran.
        self.assertEqual(
            [c[1] for c in client.calls if c[1] == "/model/block"],
            ["/model/block"],
        )

    def test_null_unblock_response_keeps_the_blocked_deployment_out_of_the_pool(self):
        """A provisional unblock whose body is JSON `null` is a failed unblock:
        the sweep must re-block, not release, and no verification escapes."""
        rows = [self._cp_row("claude-fable-5-2", "cp-1", "anthropic/claude-fable-5-2",
                             extra_info={quarantine.MARKER: True})]

        class NullUnblock(FakeClient):
            def post(self, path, body, timeout=None):
                self.calls.append(("POST", path, body))
                if path == "/model/unblock":
                    return None
                return {}

        client = NullUnblock()
        verified = []
        actions = quarantine.cliproxy_recovery_sweep(
            client, rows, lambda mid: "ok",
            catalog_ids={"claude-fable-5-2"}, retired=set(), apply=True,
            workers=1,
            direct_verify=lambda mid: (verified.append(mid),
                                       {"ok": True, "deployment_id": mid})[1],
        )
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0]["action"], "failed")
        self.assertIn("unblock_malformed_response", actions[0]["detail"])
        self.assertIn("reblocked", actions[0]["detail"])
        # Pinned verification never ran after an unproven unblock.
        self.assertEqual(verified, [])
        self.assertEqual(
            [c[1] for c in client.calls],
            ["/model/unblock", "/model/block"],
        )

    def test_array_unblock_response_keeps_the_blocked_deployment_out_of_the_pool(self):
        """A provisional unblock whose body is a JSON array is a failed unblock,
        so the sweep re-blocks and keeps the deployment quarantined."""
        rows = [self._cp_row("claude-fable-5-2", "cp-1", "anthropic/claude-fable-5-2",
                             extra_info={quarantine.MARKER: True})]

        class ArrayUnblock(FakeClient):
            def post(self, path, body, timeout=None):
                self.calls.append(("POST", path, body))
                if path == "/model/unblock":
                    return [{"error_status": "unreachable"}]
                return {}

        client = ArrayUnblock()
        verified = []
        actions = quarantine.cliproxy_recovery_sweep(
            client, rows, lambda mid: "ok",
            catalog_ids={"claude-fable-5-2"}, retired=set(), apply=True,
            workers=1,
            direct_verify=lambda mid: (verified.append(mid),
                                       {"ok": True, "deployment_id": mid})[1],
        )
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0]["action"], "failed")
        self.assertIn("unblock_malformed_response", actions[0]["detail"])
        self.assertEqual(verified, [])
        self.assertEqual(
            [c[1] for c in client.calls],
            ["/model/unblock", "/model/block"],
        )

    def test_null_rollback_response_after_identity_mismatch_reports_but_continues(self):
        """A rollback that returns null is treated as a failed re-block; the
        sweep records it and carries on instead of raising out of the boundary."""
        rows = [self._cp_row("claude-fable-5-2", "cp-1", "anthropic/claude-fable-5-2",
                             extra_info={quarantine.MARKER: True})]

        class NullRollback(FakeClient):
            def post(self, path, body, timeout=None):
                self.calls.append(("POST", path, body))
                if path == "/model/block":
                    return None
                return {}

        client = NullRollback()
        actions = quarantine.cliproxy_recovery_sweep(
            client, rows, lambda mid: "ok",
            catalog_ids={"claude-fable-5-2"}, retired=set(), apply=True,
            workers=1, direct_verify=lambda mid: {"ok": False, "reason": "bad_answer"},
        )
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0]["action"], "failed")
        self.assertIn("reblock_malformed_response", actions[0]["detail"])

    def test_array_block_response_unblock_path_still_reblocks(self):
        """A block response that is a JSON array is reblocked as a failed unblock,
        keeping the deployment blocked after the provisional unblock."""
        rows = [self._cp_row("claude-fable-5-2", "cp-1", "anthropic/claude-fable-5-2",
                             extra_info={quarantine.MARKER: True})]

        class ArrayBlock(FakeClient):
            def post(self, path, body, timeout=None):
                self.calls.append(("POST", path, body))
                return [{"ok": False}] if path == "/model/block" else {}

        client = ArrayBlock()
        actions = quarantine.cliproxy_recovery_sweep(
            client, rows, lambda _mid: "ok",
            catalog_ids={"claude-fable-5-2"}, retired=set(), apply=True,
            workers=1,
            direct_verify=lambda _mid: {"ok": False, "reason": "bad_answer"},
        )
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0]["action"], "failed")
        self.assertIn("bad_answer;reblock_malformed_response:list", actions[0]["detail"])
        self.assertEqual(
            [c[1] for c in client.calls],
            ["/model/unblock", "/model/block"],
        )

    def test_array_unblock_response_reblocks_without_running_verification(self):
        row = self._cp_row("candidate", "cp-array-unblock", "openai/candidate",
                           extra_info={quarantine.MARKER: True})

        class ArrayUnblock(FakeClient):
            def post(self, path, body, timeout=None):
                self.calls.append(("POST", path, body))
                return [{"ok": False}] if path == "/model/unblock" else {}

        client = ArrayUnblock()
        verified = []
        actions = quarantine.cliproxy_recovery_sweep(
            client, [row], lambda _identifier: "ok", catalog_ids={"candidate"},
            retired=set(), apply=True, workers=1,
            direct_verify=lambda identifier: (
                verified.append(identifier), {"ok": True, "deployment_id": identifier}
            )[1],
        )
        self.assertEqual(actions[0]["action"], "failed")
        self.assertIn("unblock_malformed_response", actions[0]["detail"])
        self.assertEqual(verified, [])
        self.assertEqual([call[1] for call in client.calls],
                         ["/model/unblock", "/model/block"])

    def test_a_lost_unblock_response_reblocks_instead_of_releasing(self):
        """The provisional unblock sits inside the recovery boundary.

        If the unblock reached the server but the response was lost, the sweep
        must not move on: the marker stays, the block is restored, and no
        unverified route escapes the next sweep's blocked-only filter.
        """
        rows = [self._cp_row("claude-fable-5-2", "cp-1", "anthropic/claude-fable-5-2",
                             extra_info={quarantine.MARKER: True})]
        probed = []

        class LostResponse(FakeClient):
            def post(self, path, body, timeout=None):
                self.calls.append(("POST", path, body))
                if path == "/model/unblock":
                    return {"error_status": "unreachable"}
                return {}

        client = LostResponse()
        verified = []
        actions = quarantine.cliproxy_recovery_sweep(
            client, rows, lambda mid: (probed.append(mid), "ok")[1],
            catalog_ids={"claude-fable-5-2"}, retired=set(), apply=True,
            workers=1,
            direct_verify=lambda mid: (verified.append(mid),
                                       {"ok": True, "deployment_id": mid})[1],
        )
        self.assertEqual(actions[0]["action"], "failed")
        self.assertIn("unblock_unreachable", actions[0]["detail"])
        self.assertIn("reblocked", actions[0]["detail"])
        # Health probes run before writes; pinned verification must not run
        # after a failed unblock.
        self.assertEqual(probed, ["cp-1"])
        self.assertEqual(verified, [])
        self.assertEqual(
            [c[1] for c in client.calls],
            ["/model/unblock", "/model/block"],
        )

    def test_a_raised_unblock_transport_error_is_boundary_failure_too(self):
        rows = [self._cp_row("claude-fable-5-2", "cp-1", "anthropic/claude-fable-5-2",
                             extra_info={quarantine.MARKER: True})]

        class Raising(FakeClient):
            def post(self, path, body, timeout=None):
                self.calls.append(("POST", path, body))
                if path == "/model/unblock":
                    raise TimeoutError("response lost")
                return {}

        client = Raising()
        verified = []
        actions = quarantine.cliproxy_recovery_sweep(
            client, rows, lambda mid: "ok",
            catalog_ids={"claude-fable-5-2"}, retired=set(), apply=True,
            workers=1,
            direct_verify=lambda mid: (verified.append(mid),
                                       {"ok": True, "deployment_id": mid})[1],
        )
        self.assertEqual(actions[0]["action"], "failed")
        self.assertIn("unblock_error:TimeoutError", actions[0]["detail"])
        self.assertEqual(verified, [])
        self.assertEqual([c[1] for c in client.calls][1:], ["/model/block"])


class VerifyDeploymentsTest(unittest.TestCase):
    """Persistent manual-block markers must survive quarantine recovery.
    
    A deployment blocked by an operator ban (auto_pool_manual_block=True) must not
    be unblocked by verify_deployments even when the deployment is healthy and not
    in the current ban list. The marker persists until the operator explicitly
    removes it, not automatically when the ban list changes.
    """

    def _structure_row(self, name, dep_id, *, blocked=False, markers=None):
        info = {"id": dep_id, "mode": "chat", "blocked": blocked}
        if markers:
            info.update(markers)
        return {
            "model_name": name,
            "litellm_params": {"model": "anthropic/" + name},
            "model_info": info,
        }

    def test_manual_block_marker_prevents_unblock_even_when_healthy(self):
        """Deployment with auto_pool_manual_block stays blocked despite healthy probe."""
        rows = [
            self._structure_row(
                "gpt-6-astra", "dep-1",
                blocked=True,
                markers={quarantine.STRUCTURE_MARKER: True, quarantine.CLIPROXY_MANUAL_BLOCK: True}
            ),
        ]
        client = FakeClient()
        actions = quarantine.verify_deployments(
            client, rows, ["gpt-6-astra"],
            lambda mid: ("ok", None),
            apply=True,
            operator_bans=set(),  # Not in current ban list
        )
        # Should skip unblocking because of persistent manual block marker
        self.assertEqual(actions, [])
        self.assertTrue(rows[0]["model_info"]["blocked"])
        self.assertEqual(client.calls, [])

    def test_structure_recovery_keeps_a_budget_block(self):
        """A recovered model id does not lift a credential budget block."""
        for other in (quarantine.BUDGET_MARKER, quarantine.TRIAGE_MARKER,
                      quarantine.LIVE_FAILURE_MARKER):
            with self.subTest(marker=other):
                rows = [self._structure_row(
                    "gpt-6-astra", "dep-1", blocked=True,
                    markers={quarantine.STRUCTURE_MARKER: True, other: True},
                )]
                client = FakeClient()
                client.get = lambda path: {"data": [{
                    "model_name": "gpt-6-astra",
                    "model_info": {
                        "id": "dep-1", "blocked": True,
                        quarantine.STRUCTURE_MARKER: False,
                        quarantine.BLOCKED_REASON_FIELD: "",
                    },
                }]}
                actions = quarantine.verify_deployments(
                    client, rows, ["gpt-6-astra"], lambda mid: ("ok", None),
                    apply=True,
                )
                self.assertEqual(actions[0]["reason"], "structure_recovered")
                self.assertNotIn("/model/unblock", [c[1] for c in client.calls])
                info = rows[0]["model_info"]
                self.assertTrue(info["blocked"])
                self.assertFalse(info[quarantine.STRUCTURE_MARKER])
                self.assertTrue(info[other])

    def test_model_in_current_ban_list_is_not_unblocked(self):
        """Deployment in current operator_bans set stays blocked."""
        rows = [
            self._structure_row(
                "gpt-6-astra", "dep-1",
                blocked=True,
                markers={quarantine.STRUCTURE_MARKER: True}
            ),
        ]
        client = FakeClient()
        actions = quarantine.verify_deployments(
            client, rows, ["gpt-6-astra"],
            lambda mid: ("ok", None),
            apply=True,
            operator_bans={"gpt-6-astra"},  # In current ban list
        )
        # Should skip unblocking because model is in ban list
        self.assertEqual(actions, [])
        self.assertTrue(rows[0]["model_info"]["blocked"])
        self.assertEqual(client.calls, [])

    def test_recovery_readback_retries_until_replicas_converge(self):
        """A stale sibling replica must not re-block a healthy deployment."""
        rows = [self._structure_row(
            "gpt-6-astra", "dep-1", blocked=True,
            markers={quarantine.STRUCTURE_MARKER: True})]
        client = FakeClient()
        client.base = "http://gateway"
        stale = {"data": [{"model_name": "gpt-6-astra", "model_info": {
            "id": "dep-1", "blocked": True, quarantine.STRUCTURE_MARKER: True}}]}
        fresh = {"data": [{"model_name": "gpt-6-astra", "model_info": {
            "id": "dep-1", "blocked": False, quarantine.STRUCTURE_MARKER: False}}]}
        reads = iter([stale, stale, fresh])
        client.get = lambda path, timeout=None: next(reads)
        with mock.patch.object(quarantine.time, "sleep") as sleep:
            actions = quarantine.verify_deployments(
                client, rows, ["gpt-6-astra"], lambda mid: ("ok", None),
                apply=True, operator_bans=set())
        self.assertEqual(actions[0]["action"], "cleared")
        self.assertEqual(sleep.call_count, 2)
        self.assertNotIn(("POST", "/model/block", {"model_id": "dep-1"}), client.calls)

    def test_each_recovery_gets_its_own_readback_retry_schedule(self):
        """An earlier recovery exhausting its delays must not re-block the next.

        The first deployment never converges and consumes the whole retry
        schedule; the second is healthy behind one stale readback and must
        still get its own retries instead of a single stale read.
        """
        rows = [
            self._structure_row("a-model", "dep-a", blocked=True,
                                markers={quarantine.STRUCTURE_MARKER: True}),
            self._structure_row("b-model", "dep-b", blocked=True,
                                markers={quarantine.STRUCTURE_MARKER: True}),
        ]
        client = FakeClient()
        client.base = "http://gateway"
        reads = {"count": 0}

        def get(path, timeout=None):
            reads["count"] += 1
            # dep-a: initial read plus one per delay, all stale.
            # dep-b: one stale read, then the converged row.
            if reads["count"] <= len(quarantine.READBACK_DELAYS) + 2:
                dep = "dep-a" if reads["count"] <= len(quarantine.READBACK_DELAYS) + 1 else "dep-b"
                return {"data": [{"model_name": "x", "model_info": {
                    "id": dep, "blocked": True,
                    quarantine.STRUCTURE_MARKER: True}}]}
            return {"data": [{"model_name": "b-model", "model_info": {
                "id": "dep-b", "blocked": False,
                quarantine.STRUCTURE_MARKER: False}}]}

        client.get = get
        with mock.patch.object(quarantine.time, "sleep"):
            actions = quarantine.verify_deployments(
                client, rows, ["a-model", "b-model"],
                lambda mid: ("ok", None), apply=True, operator_bans=set())
        by_model = {a["model"]: a for a in actions}
        self.assertEqual(by_model["a-model"]["action"], "failed")
        self.assertEqual(by_model["b-model"]["action"], "cleared")
        self.assertNotIn(
            ("POST", "/model/block", {"model_id": "dep-b"}), client.calls)

    def test_healthy_deployment_without_manual_markers_is_unblocked(self):
        """Healthy deployment with structure marker and no manual block is unblocked."""
        rows = [
            self._structure_row(
                "gpt-6-astra", "dep-1",
                blocked=True,
                markers={quarantine.STRUCTURE_MARKER: True}
            ),
        ]
        client = FakeClient()
        # The gateway reads back the cleared row, as a converged replica would.
        client.get = lambda path: {"data": [{
            "model_name": "gpt-6-astra",
            "model_info": {"id": "dep-1", "blocked": False,
                           quarantine.STRUCTURE_MARKER: False},
        }]}
        actions = quarantine.verify_deployments(
            client, rows, ["gpt-6-astra"],
            lambda mid: ("ok", None),
            apply=True,
            operator_bans=set(),
        )
        # Should unblock because deployment is healthy and no manual markers
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0]["action"], "cleared")
        self.assertFalse(rows[0]["model_info"]["blocked"])
        self.assertFalse(rows[0]["model_info"][quarantine.STRUCTURE_MARKER])
        # Verify unblock and marker clear were called
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(client.calls[0][1], "/model/unblock")
        self.assertEqual(client.calls[1][1], "/model/dep-1/update")

    def test_quarantined_deployment_is_not_unblocked(self):
        """Deployment with auto_pool_quarantined marker stays blocked."""
        rows = [
            self._structure_row(
                "gpt-6-astra", "dep-1",
                blocked=True,
                markers={quarantine.STRUCTURE_MARKER: True, quarantine.MARKER: True}
            ),
        ]
        client = FakeClient()
        actions = quarantine.verify_deployments(
            client, rows, ["gpt-6-astra"],
            lambda mid: ("ok", None),
            apply=True,
            operator_bans=set(),
        )
        # Should skip unblocking because of quarantine marker
        self.assertEqual(actions, [])
        self.assertTrue(rows[0]["model_info"]["blocked"])
        self.assertEqual(client.calls, [])
class RecentTrafficTest(unittest.TestCase):
    class SpendClient:
        def __init__(self, *pages):
            self.pages = list(pages)
            self.paths = []

        def get(self, path):
            self.paths.append(path)
            return self.pages.pop(0) if self.pages else {"data": []}

    def test_only_groups_inside_the_window_count(self):
        from datetime import datetime, timezone

        client = self.SpendClient({"data": [
            {"model_group": "busy", "startTime": "2026-12-01T11:58:00+00:00"},
            {"model_group": "busy", "startTime": "2026-12-01T11:57:00+00:00"},
            {"model_group": "idle", "startTime": "2026-12-01T11:40:00+00:00"},
            {"model_group": "", "startTime": "2026-12-01T11:59:00+00:00"},
        ]})
        traffic = quarantine.recent_traffic(
            client, now=datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
        )
        self.assertEqual(traffic, [{
            "model_group": "busy", "requests": 2,
            "last": "2026-12-01T11:58:00+00:00",
        }])
        self.assertIn("end_date=2026-12-02", client.paths[0])
        self.assertIn("start_date=2026-11-30", client.paths[0])

    def test_failed_attempts_are_not_live_traffic(self):
        from datetime import datetime, timezone

        client = self.SpendClient({"data": [
            {"model_group": "depleted", "status": "failure",
             "startTime": "2026-12-01T11:59:00+00:00"},
            {"model_group": "depleted", "status": "failure",
             "startTime": "2026-12-01T11:58:00+00:00"},
            {"model_group": "healthy", "status": "success",
             "startTime": "2026-12-01T11:58:00+00:00"},
        ]})
        traffic = quarantine.recent_traffic(
            client, now=datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
        )
        self.assertEqual([item["model_group"] for item in traffic], ["healthy"])

    def test_an_unreadable_log_is_unknown_not_empty(self):
        class Broken:
            def get(self, path):
                return {"error_status": 503}

        self.assertIsNone(quarantine.recent_traffic(Broken()))
        self.assertIsNone(quarantine.in_use_models(None))
        self.assertEqual(quarantine.in_use_models([]), set())

    def test_a_group_serving_traffic_is_not_narrowed_by_a_failed_probe(self):
        rows = [row("g", "a"), row("g", "b")]
        client = FakeClient()
        actions = quarantine.sweep(
            client, rows, ["g"], lambda name: (False, "unavailable_429"),
            apply=True, in_use={"g"},
        )
        self.assertEqual(
            actions, [{"model": "g", "action": "skipped", "reason": "in_use"}]
        )
        self.assertEqual(client.calls, [])
        self.assertFalse(any(item["model_info"]["blocked"] for item in rows))

    def test_an_unreadable_traffic_log_never_empties_a_group(self):
        rows = [row("g", "a"), row("g", "b")]
        actions = quarantine.sweep(
            FakeClient(), rows, ["g"], lambda name: (False, "unavailable_500"),
            apply=True, in_use=None,
        )
        self.assertEqual(actions[0]["reason"], "in_use_unknown")
        self.assertFalse(any(item["model_info"]["blocked"] for item in rows))

    def test_recovery_still_runs_while_a_group_is_in_use(self):
        rows = [row("g", "a", blocked=True, marked=True), row("g", "b")]
        client = FakeClient()
        actions = quarantine.sweep(
            client, rows, ["g"], lambda name: (True, "ok"), apply=True, in_use={"g"},
        )
        self.assertEqual(actions[0]["action"], "unblocked")


class CliproxyQuotaRecoveryTest(unittest.TestCase):
    """Direct Codex quota evidence and safe proxy cooldown reset."""

    def test_probe_codex_oauth_quota_skips_disabled_expired_and_redacts_tokens(self):
        import io
        import tempfile
        import urllib.error
        from pathlib import Path

        class _FakeResp:
            def __init__(self, body: bytes):
                self._body = body

            def read(self):
                return self._body

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        seen_headers = []

        def opener(req, timeout=10.0):
            seen_headers.append(dict(req.header_items()))
            return _FakeResp(json.dumps({
                "plan_type": "pro",
                "rate_limit": {
                    "allowed": True,
                    "limit_reached": False,
                    "primary_window": {"used_percent": 1, "reset_at": 1798323526},
                },
                "model_usage": {"gpt-6-astra": {"available": True}},
            }).encode())

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            oauth = home / "oauth"
            oauth.mkdir()
            secret = "eyJ-super-secret-token"
            (oauth / "codex-active.json").write_text(json.dumps({
                "type": "codex", "disabled": False, "access_token": secret,
                "account_id": "acc-1", "expired": "2030-01-01T00:00:00+00:00",
            }))
            (oauth / "codex-disabled.json").write_text(json.dumps({
                "type": "codex", "disabled": True, "access_token": "tok2",
                "expired": "2030-01-01T00:00:00+00:00",
            }))
            (oauth / "codex-expired.json").write_text(json.dumps({
                "type": "codex", "disabled": False, "access_token": "tok3",
                "expired": "2020-01-01T00:00:00+00:00",
            }))
            (oauth / "claude-other.json").write_text(json.dumps({
                "type": "claude", "disabled": False, "access_token": "tok4",
            }))
            result = quarantine.probe_codex_oauth_quota(
                home, opener=opener, now=1797000000.0,
            )
            self.assertEqual(result["checked"], 1)
            self.assertEqual(result["accounts"][0]["file"], "codex-active.json")
            self.assertTrue(result["accounts"][0]["allowed"])
            self.assertFalse(result["accounts"][0]["limit_reached"])
            self.assertNotIn(secret, json.dumps(result))
            self.assertEqual(len(seen_headers), 1)
            self.assertEqual(seen_headers[0].get("Chatgpt-account-id"), "acc-1")
            # Ensure io is used if HTTPError closes cleanly.
            def failing_opener(req, timeout=10.0):
                raise urllib.error.HTTPError(
                    req.full_url, 401, "Unauthorized", {}, io.BytesIO(b"")
                )
            failed = quarantine.probe_codex_oauth_quota(
                home, opener=failing_opener, now=1797000000.0,
            )
            self.assertEqual(failed["checked"], 0)

    def test_heal_stuck_cliproxy_cooldowns_previews_resets_and_throttles(self):
        import tempfile
        from pathlib import Path

        stuck_report = {
            "stuck_count": 1,
            "stuck": [{"upstream": "gpt-6.3-astra", "reason": "upstream_quota_already_reset"}],
        }
        calls = []

        def fake_reset(base, *, management_key=""):
            calls.append((base, management_key))
            return "service_restart"

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            state_file = home / rate_limit.STATE_FILE
            state_file.write_text(json.dumps({
                "version": 2, "deployments": {"cp-astra": {
                    "deployment": "cp-astra", "started_at": 900.0,
                    "state": "not_recovering", "upstream": "gpt-6.3-astra",
                }},
            }))

            preview = quarantine.heal_stuck_cliproxy_cooldowns(
                stuck_report, home=home, apply=False, now=1000.0,
                reset_cooldowns=fake_reset,
            )
            self.assertEqual(preview["action"], "would_reset")
            self.assertEqual(calls, [])

            healed = quarantine.heal_stuck_cliproxy_cooldowns(
                stuck_report, home=home, apply=True, now=1000.0,
                min_interval=600.0, reset_cooldowns=fake_reset,
            )
            self.assertEqual(healed["action"], "reset")
            self.assertEqual(healed["method"], "service_restart")
            self.assertEqual(len(calls), 1)
            saved = json.loads(state_file.read_text())
            self.assertEqual(saved["last_reset_at"], 1000.0)
            self.assertIn("cp-astra", saved["deployments"])

            # A v2 episode save preserves the reset throttle timestamp.
            self.assertTrue(rate_limit.save_state(state_file, {}, 1100.0))
            self.assertEqual(json.loads(state_file.read_text())["last_reset_at"], 1000.0)

            throttled = quarantine.heal_stuck_cliproxy_cooldowns(
                stuck_report, home=home, apply=True, now=1200.0,
                min_interval=600.0, reset_cooldowns=fake_reset,
            )
            self.assertEqual(throttled["action"], "throttled")
            self.assertEqual(len(calls), 1)

            again = quarantine.heal_stuck_cliproxy_cooldowns(
                stuck_report, home=home, apply=True, now=1700.0,
                min_interval=600.0, reset_cooldowns=fake_reset,
            )
            self.assertEqual(again["action"], "reset")
            self.assertEqual(len(calls), 2)

    def test_heal_refuses_a_restart_whose_throttle_cannot_be_recorded(self):
        """Without a written ``last_reset_at`` every later tick would restart again."""
        import tempfile
        from pathlib import Path
        from unittest import mock

        stuck_report = {"stuck_count": 1, "stuck": [{"upstream": "u", "reason": "overdue"}]}
        calls = []

        def fake_reset(base, *, management_key=""):
            calls.append(base)
            return "service_restart"

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(quarantine.jsonstore, "write_atomic", return_value=False):
            (Path(tmp) / rate_limit.STATE_FILE).write_text('{"version": 2, "deployments": {}}')
            for now in (1000.0, 1001.0):
                healed = quarantine.heal_stuck_cliproxy_cooldowns(
                    stuck_report, home=Path(tmp), apply=True, now=now,
                    min_interval=600.0, reset_cooldowns=fake_reset,
                )
                self.assertEqual(healed["action"], "failed")
                self.assertEqual(healed["reason"], "throttle_record_write_failed")
        self.assertEqual(calls, [])

    def test_heal_refuses_without_home_and_rolls_back_throttle_on_failed_reset(self):
        import tempfile
        from pathlib import Path

        stuck_report = {"stuck_count": 1, "stuck": [{"upstream": "u", "reason": "overdue"}]}
        calls = []

        # Without home, apply=True must refuse so it cannot loop unthrottled.
        no_home = quarantine.heal_stuck_cliproxy_cooldowns(
            stuck_report, home=None, apply=True, now=1000.0,
            reset_cooldowns=lambda base, *, management_key="": (calls.append(base) or "service_restart"),
        )
        self.assertEqual(no_home["action"], "failed")
        self.assertEqual(no_home["reason"], "throttle_record_write_failed")
        self.assertEqual(calls, [])

        # When reset fails (returns None), last_reset_at is rolled back so next tick retries.
        outcomes = [None, "service_restart"]
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / rate_limit.STATE_FILE).write_text('{"version": 2, "deployments": {}}')
            first = quarantine.heal_stuck_cliproxy_cooldowns(
                stuck_report, home=home, apply=True, now=1000.0,
                min_interval=600.0,
                reset_cooldowns=lambda _b, *, management_key="": outcomes.pop(0),
            )
            self.assertEqual(first["action"], "failed")
            self.assertEqual(first["reason"], "reset_unavailable")
            saved = json.loads((home / rate_limit.STATE_FILE).read_text())
            self.assertNotIn("last_reset_at", saved)

            second = quarantine.heal_stuck_cliproxy_cooldowns(
                stuck_report, home=home, apply=True, now=1010.0,
                min_interval=600.0,
                reset_cooldowns=lambda _b, *, management_key="": outcomes.pop(0),
            )
            self.assertEqual(second["action"], "reset")

        # When reset fails and rollback write also fails, report throttle_restore_failed.
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / rate_limit.STATE_FILE).write_text('{"version": 2, "deployments": {}}')
            writes = [True, False]
            with mock.patch.object(
                quarantine.jsonstore, "write_atomic", side_effect=lambda *_a, **_kw: writes.pop(0)
            ):
                failed_restore = quarantine.heal_stuck_cliproxy_cooldowns(
                    stuck_report, home=home, apply=True, now=2000.0,
                    min_interval=600.0,
                    reset_cooldowns=lambda _b, *, management_key="": None,
                )
            self.assertEqual(failed_restore["action"], "failed")
            self.assertEqual(failed_restore["reason"], "throttle_restore_failed")

    def test_heal_never_creates_a_throttle_only_file_over_unsaved_episodes(self):
        import tempfile
        from pathlib import Path

        stuck = [{"upstream": "u", "reason": "overdue"}]
        calls = []
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            v2 = home / rate_limit.STATE_FILE
            v2.with_name(rate_limit.LEGACY_STATE_FILE).write_text(json.dumps({"models": {
                "u": {"deployments": ["d1"], "first_seen": 1.0, "last_seen": 2.0}}}))

            def heal(saved):
                return quarantine.heal_stuck_cliproxy_cooldowns(
                    {"stuck": stuck, "state_saved": saved}, home=home, apply=True, now=1000.0,
                    reset_cooldowns=lambda _b, *, management_key="": calls.append(1))

            # A failed save, and a report that never saved, both leave v1 readable.
            for saved in (False, None):
                self.assertEqual(heal(saved)["reason"], "episode_state_unsaved")
                self.assertFalse(v2.exists())
                self.assertEqual(rate_limit.load_state(v2)["d1"]["started_at"], 1.0)
            # An older v2 document is not touched after a failed save either.
            v2.write_text('{"version": 2, "deployments": {}}')
            self.assertEqual(heal(False)["reason"], "episode_state_unsaved")
            self.assertNotIn("last_reset_at", json.loads(v2.read_text()))
        self.assertEqual(calls, [])

    def test_reset_cliproxy_cooldowns_sets_xdg_runtime_dir_for_systemd_user(self):
        import os
        import types
        from unittest import mock

        captured = {}

        def fake_runner(cmd, **kwargs):
            captured["cmd"] = cmd
            captured["env"] = kwargs.get("env") or {}
            return types.SimpleNamespace(returncode=0)

        with mock.patch.dict(os.environ, {}, clear=True):
            method = quarantine.reset_cliproxy_cooldowns(
                "http://host.docker.internal:8317",
                runner=fake_runner,
                ready_check=lambda: True,
            )
        self.assertEqual(method, "service_restart")
        self.assertEqual(captured["cmd"], ["systemctl", "--user", "restart", quarantine.CLIPROXY_SERVICE])
        self.assertTrue(captured["env"].get("XDG_RUNTIME_DIR", "").startswith("/run/user/"))

    def test_probe_claude_oauth_quota_parses_windows_and_redacts_tokens(self):
        import tempfile
        from pathlib import Path

        class _FakeResp:
            def __init__(self, body: bytes):
                self._body = body

            def read(self):
                return self._body

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def opener(_req, timeout=10.0):
            return _FakeResp(json.dumps({
                "five_hour": {"utilization": 12.5, "resets_at": "2026-12-20T14:10:00+00:00"},
                "seven_day": {"utilization": 34.0, "resets_at": "2026-12-24T13:00:00+00:00"},
            }).encode())

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            oauth = home / "oauth"
            oauth.mkdir()
            secret = "sk-ant-oat01-super-secret"
            (oauth / "claude-active.json").write_text(json.dumps({
                "type": "claude", "disabled": False, "access_token": secret,
                "expired": "2030-01-01T00:00:00+00:00",
            }))
            result = quarantine.probe_claude_oauth_quota(
                home, opener=opener, now=1797775200.0,
            )
            self.assertEqual(result["checked"], 1)
            self.assertTrue(result["accounts"][0]["allowed"])
            self.assertFalse(result["accounts"][0]["limit_reached"])
            self.assertNotIn(secret, json.dumps(result))

    def test_oauth_exhausted_deployment_ids_marks_depleted_native_providers(self):
        from datetime import datetime, timezone

        rows = [
            {
                "model_name": "claude-opus-5-5",
                "litellm_params": {
                    "model": "openai/claude-opus-5-5",
                    "litellm_credential_name": quarantine.CLIPROXY_CREDENTIAL,
                },
                "model_info": {"id": "dep-claude", "blocked": False},
            },
            {
                "model_name": "gpt-6-astra",
                "litellm_params": {
                    "model": "openai/gpt-6-astra",
                    "litellm_credential_name": quarantine.CLIPROXY_CREDENTIAL,
                },
                "model_info": {"id": "dep-codex", "blocked": False},
            },
            {
                "model_name": "gpt-6-astra",
                "litellm_params": {
                    "model": "openai/gpt-6-astra",
                    "litellm_credential_name": "direct-openai",
                },
                "model_info": {"id": "dep-direct", "blocked": False},
            },
            {
                "model_name": "openrouter-model",
                "litellm_params": {
                    "model": "openai/vendor/openrouter-model",
                    "litellm_credential_name": quarantine.CLIPROXY_CREDENTIAL,
                },
                "model_info": {"id": "dep-or", "blocked": False},
            },
        ]
        owners = {"claude-opus-5-5": "anthropic", "gpt-6-astra": "openai"}
        quotas = {
            "claude": {
                "checked": 1,
                "accounts": [{
                    "file": "claude-a.json",
                    "allowed": False,
                    "limit_reached": True,
                    "windows": {
                        "five_hour": {
                            "utilization": 100.0,
                            "resets_at": "2026-12-21T05:10:00+00:00",
                        }
                    },
                }],
            },
            "codex": {
                "checked": 1,
                "accounts": [{
                    "file": "codex-a.json",
                    "plan_type": "pro",
                    "allowed": False,
                    "limit_reached": True,
                }],
            },
        }
        before_reset = datetime(2026, 12, 21, 4, 30, tzinfo=timezone.utc)
        after_reset = datetime(2026, 12, 21, 5, 15, tzinfo=timezone.utc)

        self.assertEqual(
            quarantine.oauth_exhausted_deployment_ids(
                rows, quotas, owners, now_dt=before_reset
            ),
            {"dep-claude", "dep-codex"},
        )
        # Once Claude's 5h window resets, Claude clears while Codex stays exhausted.
        self.assertEqual(
            quarantine.oauth_exhausted_deployment_ids(
                rows, quotas, owners, now_dt=after_reset
            ),
            {"dep-codex"},
        )

    def test_oauth_exhausted_deployment_ids_never_invents_exhaustion_on_empty_probe(self):
        rows = [
            {
                "model_name": "claude-opus-5-5",
                "litellm_params": {
                    "model": "openai/claude-opus-5-5",
                    "litellm_credential_name": quarantine.CLIPROXY_CREDENTIAL,
                },
                "model_info": {"id": "dep-claude", "blocked": False},
            },
        ]
        owners = {"claude-opus-5-5": "anthropic"}
        empty = {"claude": {"checked": 0, "accounts": []}, "codex": {"checked": 0, "accounts": []}}
        self.assertEqual(quarantine.oauth_exhausted_deployment_ids(rows, empty, owners), set())
        self.assertEqual(quarantine.oauth_exhausted_deployment_ids(rows, {}, owners), set())
        self.assertEqual(quarantine.oauth_exhausted_deployment_ids(rows, empty, {}), set())

    def test_oauth_exhausted_respects_claude_model_scoped_weekly_windows(self):
        from datetime import datetime, timezone

        rows = [
            {
                "model_name": "claude-opus-5-5",
                "litellm_params": {
                    "model": "openai/claude-opus-5-5",
                    "litellm_credential_name": quarantine.CLIPROXY_CREDENTIAL,
                },
                "model_info": {"id": "dep-opus", "blocked": False},
            },
            {
                "model_name": "claude-sonnet-5-5",
                "litellm_params": {
                    "model": "openai/claude-sonnet-5-5",
                    "litellm_credential_name": quarantine.CLIPROXY_CREDENTIAL,
                },
                "model_info": {"id": "dep-sonnet", "blocked": False},
            },
        ]
        owners = {"claude-opus-5-5": "anthropic", "claude-sonnet-5-5": "anthropic"}
        quotas = {
            "claude": {
                "checked": 1,
                "accounts": [{
                    "file": "claude-a.json",
                    "allowed": False,
                    "limit_reached": True,
                    "windows": {
                        "five_hour": {"utilization": 15.0, "resets_at": "2026-12-21T08:00:00+00:00"},
                        "seven_day": {"utilization": 60.0, "resets_at": "2026-12-24T13:00:00+00:00"},
                        "seven_day_sonnet": {"utilization": 100.0, "resets_at": "2026-12-24T13:00:00+00:00"},
                    },
                }],
            },
            "codex": {"checked": 0, "accounts": []},
        }
        now_dt = datetime(2026, 12, 21, 5, 0, tzinfo=timezone.utc)
        self.assertEqual(
            quarantine.oauth_exhausted_deployment_ids(rows, quotas, owners, now_dt=now_dt),
            {"dep-sonnet"},
        )

    def test_oauth_exhausted_retains_previous_ids_on_transient_probe_failure(self):
        rows = [
            {
                "model_name": "claude-opus-5-5",
                "litellm_params": {
                    "model": "openai/claude-opus-5-5",
                    "litellm_credential_name": quarantine.CLIPROXY_CREDENTIAL,
                },
                "model_info": {"id": "dep-claude", "blocked": False},
            },
            {
                "model_name": "claude-sonnet-5-5",
                "litellm_params": {
                    "model": "openai/claude-sonnet-5-5",
                    "litellm_credential_name": quarantine.CLIPROXY_CREDENTIAL,
                },
                "model_info": {"id": "dep-other", "blocked": False},
            },
        ]
        owners = {"claude-opus-5-5": "anthropic", "claude-sonnet-5-5": "anthropic"}
        empty_quotas = {"claude": {"checked": 0, "accounts": []}, "codex": {"checked": 0, "accounts": []}}
        # When probe checked 0 accounts, preserve previously confirmed exhausted id without inventing new ones.
        self.assertEqual(
            quarantine.oauth_exhausted_deployment_ids(
                rows, empty_quotas, owners, previous_ids={"dep-claude"}
            ),
            {"dep-claude"},
        )
        # When owners lookup failed/empty, still retain live previous_ids.
        self.assertEqual(
            quarantine.oauth_exhausted_deployment_ids(
                rows, empty_quotas, {}, previous_ids={"dep-claude", "dep-removed"}
            ),
            {"dep-claude"},
        )

    def test_claude_upstream_available_honors_account_block_with_sub_cap_windows(self):
        from datetime import datetime, timezone

        now_dt = datetime(2026, 12, 21, 5, 0, tzinfo=timezone.utc)
        # Account marked allowed=False / limit_reached=True even though no window hit 100%:
        # must be treated as unavailable rather than open.
        blocked_sub_cap = {
            "claude": {
                "checked": 1,
                "accounts": [{
                    "file": "claude-blocked.json",
                    "allowed": False,
                    "limit_reached": True,
                    "windows": {
                        "five_hour": {"utilization": 20.0, "resets_at": "2026-12-21T08:00:00+00:00"},
                        "seven_day": {"utilization": 30.0, "resets_at": "2026-12-24T13:00:00+00:00"},
                    },
                }],
            },
        }
        self.assertIsNone(
            quarantine._claude_upstream_available(
                "claude-opus-5-5", "anthropic", blocked_sub_cap, now_dt=now_dt, model_scoped=True
            )
        )
        # Account explicitly disallowed (allowed=False, limit_reached=False) even with a Sonnet window at 100%:
        # Opus must also be treated as unavailable.
        explicitly_disallowed = {
            "claude": {
                "checked": 1,
                "accounts": [{
                    "file": "claude-suspended.json",
                    "allowed": False,
                    "limit_reached": False,
                    "windows": {
                        "five_hour": {"utilization": 10.0, "resets_at": "2026-12-21T08:00:00+00:00"},
                        "seven_day_sonnet": {"utilization": 100.0, "resets_at": "2026-12-24T13:00:00+00:00"},
                    },
                }],
            },
        }
        self.assertIsNone(
            quarantine._claude_upstream_available(
                "claude-opus-5-5", "anthropic", explicitly_disallowed, now_dt=now_dt, model_scoped=True
            )
        )


class CodexInconclusiveQuotaTest(unittest.TestCase):
    def test_empty_rate_limit_dict_is_inconclusive_not_exhausted(self):
        import io
        import json
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as home:
            oauth_dir = Path(home) / "oauth"
            oauth_dir.mkdir()
            (oauth_dir / "codex-a.json").write_text(json.dumps({
                "type": "codex",
                "access_token": "tok",
                "account_id": "acct-1",
                "plan_type": "plus",
            }))

            class FakeResp(io.BytesIO):
                def __enter__(self): return self
                def __exit__(self, *a): return False

            result = quarantine.probe_codex_oauth_quota(
                Path(home),
                opener=lambda req, timeout=10.0: FakeResp(b'{"rate_limit": {}}'),
            )
            self.assertEqual(result["checked"], 0)
            self.assertEqual(result["accounts"], [])

        rows = [{
            "model_name": "gpt-5",
            "litellm_params": {"model": "openai/gpt-5", "litellm_credential_name": quarantine.CLIPROXY_CREDENTIAL},
            "model_info": {"id": "dep-gpt5"},
        }]
        # Even if a caller passes checked=1 with missing quota fields, do not mark newly exhausted.
        exhausted = quarantine.oauth_exhausted_deployment_ids(
            rows,
            {"codex": {"checked": 1, "accounts": [{"file": "codex-a.json", "plan_type": "plus"}]}, "claude": {"checked": 0, "accounts": []}},
            {"gpt-5": "openai"},
            previous_ids=(),
        )
        self.assertEqual(exhausted, set())
        # Previous confirmed exhaustion is preserved when inconclusive.
        retained = quarantine.oauth_exhausted_deployment_ids(
            rows,
            {"codex": {"checked": 1, "accounts": [{"file": "codex-a.json", "plan_type": "plus"}]}, "claude": {"checked": 0, "accounts": []}},
            {"gpt-5": "openai"},
            previous_ids=("dep-gpt5",),
        )
        self.assertEqual(retained, {"dep-gpt5"})

    def test_inconclusive_paid_account_blocks_free_account_from_clearing_paid_exhaustion(self):
        import io
        import json
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as home:
            oauth_dir = Path(home) / "oauth"
            oauth_dir.mkdir()
            (oauth_dir / "01-paid.json").write_text(json.dumps({
                "type": "codex",
                "access_token": "tok-paid",
                "account_id": "acct-paid",
                "plan_type": "plus",
            }))
            (oauth_dir / "02-free.json").write_text(json.dumps({
                "type": "codex",
                "access_token": "tok-free",
                "account_id": "acct-free",
                "plan_type": "free",
            }))

            class FakeResp(io.BytesIO):
                def __enter__(self): return self
                def __exit__(self, *a): return False

            def fake_opener(req, timeout=10.0):
                auth = req.get_header("Authorization") or ""
                if "tok-paid" in auth:
                    return FakeResp(b'{"rate_limit": {}}')
                return FakeResp(b'{"plan_type": "free", "rate_limit": {"allowed": true, "limit_reached": false}}')

            codex = quarantine.probe_codex_oauth_quota(Path(home), opener=fake_opener)
            self.assertEqual(codex["checked"], 1)
            self.assertTrue(codex["paid_present"])
            quotas = {"codex": codex, "claude": {"checked": 0, "accounts": []}}
            self.assertIsNone(
                quarantine._codex_upstream_available("gpt-5", "openai", quotas)
            )
            rows = [{
                "model_name": "gpt-5",
                "litellm_params": {"model": "openai/gpt-5", "litellm_credential_name": quarantine.CLIPROXY_CREDENTIAL},
                "model_info": {"id": "dep-gpt5"},
            }]
            # Retained previous exhaustion must NOT be cleared by the free account.
            retained = quarantine.oauth_exhausted_deployment_ids(
                rows, quotas, {"gpt-5": "openai"}, previous_ids=("dep-gpt5",),
            )
            self.assertEqual(retained, {"dep-gpt5"})
            # And without previous exhaustion, inconclusive paid probe must NOT mark newly exhausted.
            fresh = quarantine.oauth_exhausted_deployment_ids(
                rows, quotas, {"gpt-5": "openai"}, previous_ids=(),
            )
            self.assertEqual(fresh, set())

    def test_probe_codex_oauth_quota_respects_live_downgrade_to_free_and_null_rate_limit_paid(self):
        import io
        import json
        import tempfile
        from pathlib import Path

        class FakeResp(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self, *a): return False

        # Case 1: auth file says stale "pro", live API says downgraded "free".
        with tempfile.TemporaryDirectory() as home:
            oauth_dir = Path(home) / "oauth"
            oauth_dir.mkdir(parents=True, exist_ok=True)
            (oauth_dir / "01-downgraded.json").write_text(json.dumps({
                "type": "codex",
                "access_token": "tok-down",
                "account_id": "acct-down",
                "plan_type": "pro",
            }))

            def opener_free(req, timeout=10.0):
                return FakeResp(b'{"plan_type": "free", "rate_limit": {"allowed": true, "limit_reached": false}}')

            codex = quarantine.probe_codex_oauth_quota(Path(home), opener=opener_free)
            self.assertEqual(codex["checked"], 1)
            self.assertFalse(codex["paid_present"])

        # Case 2: auth file omits plan_type, live API returns paid plan_type with rate_limit: null.
        with tempfile.TemporaryDirectory() as home:
            oauth_dir = Path(home) / "oauth"
            oauth_dir.mkdir(parents=True, exist_ok=True)
            (oauth_dir / "01-paid-null.json").write_text(json.dumps({
                "type": "codex",
                "access_token": "tok-paid-null",
                "account_id": "acct-paid-null",
            }))

            def opener_paid_null(req, timeout=10.0):
                return FakeResp(b'{"plan_type": "plus", "rate_limit": null}')

            codex = quarantine.probe_codex_oauth_quota(Path(home), opener=opener_paid_null)
            self.assertEqual(codex["checked"], 0)
            self.assertTrue(codex["paid_present"])
            self.assertEqual(codex["unverified"], 1)
            self.assertEqual(codex["unverified_paid"], 1)

    def test_oauth_exhausted_retains_previous_id_when_model_owner_missing(self):
        rows = [
            {
                "model_name": "claude-opus-5-5",
                "litellm_params": {"model": "openai/claude-opus-5-5", "litellm_credential_name": quarantine.CLIPROXY_CREDENTIAL},
                "model_info": {"id": "dep-claude"},
            },
            {
                "model_name": "gemini-3-pro",
                "litellm_params": {"model": "openai/gemini-3-pro", "litellm_credential_name": quarantine.CLIPROXY_CREDENTIAL},
                "model_info": {"id": "dep-gemini"},
            },
        ]
        quotas = {
            "codex": {"checked": 1, "paid_present": True, "accounts": [{"plan_type": "plus", "allowed": True, "limit_reached": False}]},
            "claude": {"checked": 0, "accounts": []},
        }
        # Partial /models response has gpt-5 and gemini-3-pro (non-OAuth), but omits claude-opus-5-5.
        owners = {"gpt-5": "openai", "gemini-3-pro": "google"}
        res = quarantine.oauth_exhausted_deployment_ids(
            rows, quotas, owners, previous_ids=("dep-claude", "dep-gemini"),
        )
        self.assertIn("dep-claude", res)
        self.assertNotIn("dep-gemini", res)

    def test_partial_account_probe_failure_does_not_mark_new_exhaustion_for_codex_or_claude(self):
        import io
        import json
        import tempfile
        import urllib.error
        from pathlib import Path

        class FakeResp(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self, *a): return False

        # Codex: paid account A exhausted, paid account B HTTP 500 -> do NOT invent new exhaustion, DO retain previous.
        with tempfile.TemporaryDirectory() as home:
            oauth_dir = Path(home) / "oauth"
            oauth_dir.mkdir(parents=True, exist_ok=True)
            (oauth_dir / "01-paid-a.json").write_text(json.dumps({
                "type": "codex", "access_token": "tok-a", "account_id": "a", "plan_type": "plus",
            }))
            (oauth_dir / "02-paid-b.json").write_text(json.dumps({
                "type": "codex", "access_token": "tok-b", "account_id": "b", "plan_type": "plus",
            }))

            def codex_opener(req, timeout=10.0):
                if "tok-a" in (req.get_header("Authorization") or ""):
                    return FakeResp(b'{"plan_type": "plus", "rate_limit": {"allowed": false, "limit_reached": true}}')
                raise urllib.error.HTTPError(req.full_url, 500, "err", {}, io.BytesIO(b""))

            codex = quarantine.probe_codex_oauth_quota(Path(home), opener=codex_opener)
            self.assertEqual(codex["checked"], 1)
            self.assertEqual(codex["unverified_paid"], 1)
            quotas = {"codex": codex, "claude": {"checked": 0, "accounts": []}}
            rows = [{
                "model_name": "gpt-5",
                "litellm_params": {"model": "openai/gpt-5", "litellm_credential_name": quarantine.CLIPROXY_CREDENTIAL},
                "model_info": {"id": "dep-gpt5"},
            }]
            self.assertEqual(
                quarantine.oauth_exhausted_deployment_ids(rows, quotas, {"gpt-5": "openai"}, previous_ids=()),
                set(),
            )
            self.assertEqual(
                quarantine.oauth_exhausted_deployment_ids(rows, quotas, {"gpt-5": "openai"}, previous_ids=("dep-gpt5",)),
                {"dep-gpt5"},
            )

        # Claude: account A 100% future reset, account B HTTP 500 -> do NOT invent new exhaustion, DO retain previous.
        with tempfile.TemporaryDirectory() as home:
            oauth_dir = Path(home) / "oauth"
            oauth_dir.mkdir(parents=True, exist_ok=True)
            (oauth_dir / "01-cl-a.json").write_text(json.dumps({
                "type": "claude", "access_token": "tok-cl-a",
            }))
            (oauth_dir / "02-cl-b.json").write_text(json.dumps({
                "type": "claude", "access_token": "tok-cl-b",
            }))

            def claude_opener(req, timeout=10.0):
                if "tok-cl-a" in (req.get_header("Authorization") or ""):
                    return FakeResp(b'{"five_hour": {"utilization": 100.0, "resets_at": "2099-01-01T00:00:00Z"}}')
                raise urllib.error.HTTPError(req.full_url, 503, "err", {}, io.BytesIO(b""))

            claude = quarantine.probe_claude_oauth_quota(Path(home), opener=claude_opener)
            self.assertEqual(claude["checked"], 1)
            self.assertEqual(claude["unverified"], 1)
            quotas = {"codex": {"checked": 0, "accounts": []}, "claude": claude}
            rows = [{
                "model_name": "claude-opus-5-5",
                "litellm_params": {"model": "openai/claude-opus-5-5", "litellm_credential_name": quarantine.CLIPROXY_CREDENTIAL},
                "model_info": {"id": "dep-claude"},
            }]
            self.assertEqual(
                quarantine.oauth_exhausted_deployment_ids(rows, quotas, {"claude-opus-5-5": "anthropic"}, previous_ids=()),
                set(),
            )
            self.assertEqual(
                quarantine.oauth_exhausted_deployment_ids(rows, quotas, {"claude-opus-5-5": "anthropic"}, previous_ids=("dep-claude",)),
                {"dep-claude"},
            )

    def test_free_codex_account_cannot_clear_exhaustion_when_unknown_plan_account_unverified(self):
        import io
        import json
        import tempfile
        import urllib.error
        from pathlib import Path

        class FakeResp(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self, *a): return False

        with tempfile.TemporaryDirectory() as home:
            oauth_dir = Path(home) / "oauth"
            oauth_dir.mkdir(parents=True, exist_ok=True)
            # Account A omits plan_type in auth file and fails its probe (could be paid).
            (oauth_dir / "01-unknown.json").write_text(json.dumps({
                "type": "codex", "access_token": "tok-unknown", "account_id": "acct-u",
            }))
            # Account B is an open free account.
            (oauth_dir / "02-free.json").write_text(json.dumps({
                "type": "codex", "access_token": "tok-free", "account_id": "acct-f", "plan_type": "free",
            }))

            def opener(req, timeout=10.0):
                if "tok-unknown" in (req.get_header("Authorization") or ""):
                    raise urllib.error.HTTPError(req.full_url, 500, "err", {}, io.BytesIO(b""))
                return FakeResp(b'{"plan_type": "free", "rate_limit": {"allowed": true, "limit_reached": false}}')

            codex = quarantine.probe_codex_oauth_quota(Path(home), opener=opener)
            self.assertEqual(codex["checked"], 1)
            self.assertFalse(codex["paid_present"])
            self.assertEqual(codex["unverified_paid"], 1)
            quotas = {"codex": codex, "claude": {"checked": 0, "accounts": []}}
            self.assertIsNone(quarantine._codex_upstream_available("gpt-5", "openai", quotas))
            rows = [{
                "model_name": "gpt-5",
                "litellm_params": {"model": "openai/gpt-5", "litellm_credential_name": quarantine.CLIPROXY_CREDENTIAL},
                "model_info": {"id": "dep-gpt5"},
            }]
            self.assertEqual(
                quarantine.oauth_exhausted_deployment_ids(rows, quotas, {"gpt-5": "openai"}, previous_ids=("dep-gpt5",)),
                {"dep-gpt5"},
            )
            self.assertEqual(
                quarantine.oauth_exhausted_deployment_ids(rows, quotas, {"gpt-5": "openai"}, previous_ids=()),
                set(),
            )


class CliproxyRecoveryDefaultsTest(unittest.TestCase):
    def _row(self, dep):
        return {"model_name": "g", "litellm_params": {
                    "model": "openai/gpt",
                    "litellm_credential_name": quarantine.CLIPROXY_CREDENTIAL},
                "model_info": {"id": dep, "mode": "chat", "blocked": True,
                               quarantine.MARKER: True}}

    def test_paused_answers_are_retried_over_the_documented_default_delays(self):
        # A caller that omits pause_delays still gets the module's documented
        # reload-retry schedule, not a single probe.
        attempts = []
        pauses = []
        class UnpausingClient:
            def __init__(self):
                self.calls = []
            def post(self, path, body, timeout=None):
                self.calls.append((path, body["model_id"]))
                return {}
            def patch(self, path, body):
                return {}
            def get(self, path):
                return {"data": [{"model_info": {
                    "id": "cp-1", "blocked": False, quarantine.MARKER: False,
                }}]}
        client = UnpausingClient()
        def verify(dep):
            attempts.append(dep)
            if len(attempts) <= 2:
                return {"ok": False, "reason": "deployment_paused"}
            return {"ok": True, "deployment_id": dep}
        actions = quarantine.cliproxy_recovery_sweep(
            client, [self._row("cp-1")], lambda mid: "ok",
            retired=set(), apply=True, workers=1, direct_verify=verify,
            sleep=pauses.append,
        )
        self.assertEqual(actions[0]["action"], "unblocked")
        self.assertEqual(len(attempts), 3)
        self.assertEqual(pauses, list(quarantine.CLIPROXY_PAUSE_DELAYS[:2]))

    def test_paused_retry_budget_outlasts_one_replica_reload_cycle(self):
        # LiteLLM replicas reload configuration every ~30s; a retry schedule
        # that expires inside one cycle would re-block a healthy unblock.
        self.assertGreater(sum(quarantine.CLIPROXY_PAUSE_DELAYS), 30.0)

    def test_a_stale_marker_readback_is_retried_before_reblocking(self):
        # The first readback after the marker PATCH can land on a replica that
        # has not reloaded yet; the sweep must retry across the convergence
        # budget and only re-block after it expires.
        rows = [self._row("cp-1")]
        pauses = []

        class ConvergingClient:
            def __init__(self):
                self.reads = 0

            def post(self, path, body, timeout=None):
                return {}

            def patch(self, path, body):
                return {}

            def get(self, path):
                self.reads += 1
                if self.reads == 1:
                    # A replica that has not reloaded the marker patch yet.
                    return {"data": [{"model_info": {
                        "id": "cp-1", "blocked": False,
                        quarantine.MARKER: True,
                    }}]}
                return {"data": [{"model_info": {
                    "id": "cp-1", "blocked": False, quarantine.MARKER: False,
                }}]}

        actions = quarantine.cliproxy_recovery_sweep(
            ConvergingClient(), rows, lambda mid: "ok",
            retired=set(), apply=True, workers=1,
            direct_verify=lambda mid: {"ok": True, "deployment_id": mid},
            sleep=pauses.append,
        )
        self.assertEqual(actions[0]["action"], "unblocked")
        self.assertEqual(pauses, [quarantine.VERIFY_DELAYS[0]])

    def test_a_marker_readback_that_never_converges_still_reblocks(self):
        rows = [self._row("cp-1")]
        pauses = []

        class StaleClient:
            def post(self, path, body, timeout=None):
                return {}

            def patch(self, path, body):
                return {}

            def get(self, path):
                return {"data": [{"model_info": {
                    "id": "cp-1", "blocked": False, quarantine.MARKER: True,
                }}]}

        actions = quarantine.cliproxy_recovery_sweep(
            StaleClient(), rows, lambda mid: "ok",
            retired=set(), apply=True, workers=1,
            direct_verify=lambda mid: {"ok": True, "deployment_id": mid},
            sleep=pauses.append,
        )
        self.assertEqual(actions[0]["action"], "failed")
        self.assertIn("deployment_readback_mismatch", actions[0]["detail"])
        self.assertEqual(pauses, list(quarantine.VERIFY_DELAYS))


class ObserveQuarantineOwnershipMarkersTest(unittest.TestCase):
    def test_observe_quarantine_copies_other_ownership_markers_from_readback(self):
        info = {"id": "dep-1", "blocked": True}
        observed = {
            "id": "dep-1",
            "blocked": True,
            quarantine.MARKER: True,
            quarantine.CLIPROXY_MANUAL_BLOCK: True,
        }
        quarantine._observe_quarantine(info, observed)
        self.assertTrue(info.get(quarantine.MARKER))
        self.assertTrue(info.get(quarantine.CLIPROXY_MANUAL_BLOCK))
        self.assertTrue(quarantine._other_block(info))

    def test_recovery_never_unblocks_an_operator_manual_block(self):
        # The operator's ban marker is a distinct owner: a pending receipt for the
        # same deployment must not turn into an /model/unblock of that ban.
        from auto_router_pool import operator_bans

        self.assertIn(operator_bans.MARKER, quarantine._other_block_markers())
        info = {"id": "dep-1"}
        observed = {"id": "dep-1", "blocked": True, operator_bans.MARKER: True}
        client = FakeClient()
        resolution = quarantine._rollback_quarantine(
            client, "g", info, observed, retry_marker=True,
        )
        self.assertEqual(resolution, "unresolved;other_block_owner")
        self.assertEqual([call for call in client.calls if call[0] == "POST"], [])
        self.assertTrue(info["blocked"])

    def test_a_live_deployment_held_by_another_owner_is_reported_skipped(self):
        # Nothing is written and the row stays live, so neither mode may say "blocked".
        for apply in (False, True):
            with self.subTest(apply=apply):
                rows = [row("g", "a"), row("g", "b")]
                rows[1]["model_info"][quarantine.CLIPROXY_MANUAL_BLOCK] = True
                client = FakeClient()
                actions = quarantine.sweep(
                    client, rows, ["g"], lambda _: (False, "unavailable_500"), apply=apply,
                )
                self.assertEqual(actions, [{
                    "model": "g", "deployment": "b", "action": "skipped",
                    "reason": "other_block_owner",
                }])
                self.assertEqual(client.calls, [])
                self.assertFalse(rows[1]["model_info"]["blocked"])

    def test_sweep_preview_does_not_mutate_caller_rows(self):
        rows = [
            {"model_name": "m", "model_info": {"id": "d1", "blocked": False, "max_input_tokens": 128000}},
            {"model_name": "m", "model_info": {"id": "d2", "blocked": False, "max_input_tokens": 128000}},
        ]
        actions = quarantine.sweep(None, rows, ["m"], lambda _n: (False, "err"), apply=False)
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0]["action"], "blocked")
        self.assertEqual(actions[0]["deployment"], "d2")
        self.assertFalse(rows[1]["model_info"].get("blocked"))
        self.assertNotIn(quarantine.MARKER, rows[1]["model_info"])




class OperatorGroupGuardTest(unittest.TestCase):
    """A pause automation wrote must be liftable after the group leaves
    the managed set, and recovery-only groups are never newly paused."""

    def _rows(self):
        def row(name, dep, credential, **info):
            return {
                "model_name": name,
                "litellm_params": {
                    "model": f"openai/{name}",
                    "litellm_credential_name": credential,
                },
                "model_info": {
                    "id": dep, "mode": "chat", "is_free": True,
                    "max_input_tokens": 524288, **info,
                },
            }
        return [
            row("k-exaone_v2.5", "dep-manual", "exaone2"),
            row(
                "k-exaone_v2.5", "dep-sibling", "exaone1", blocked=True,
                auto_pool_quarantined=True,
                credential_auto_sync="credential-auto-sync-v1",
            ),
            row(
                "k-exaone", "dep-shadow-1", "exaone1",
                credential_auto_sync="credential-auto-sync-v1",
            ),
            row(
                "k-exaone", "dep-shadow-2", "exaone2",
                credential_auto_sync="credential-auto-sync-v1",
            ),
        ]

    def test_quarantined_unmanaged_group_recovers(self):
        rows = self._rows()
        client = GatewayClient(rows)
        actions = quarantine.sweep(
            client, rows, {"k-exaone"},
            lambda name: (name == "k-exaone_v2.5", "probe"),
            apply=True, health=lambda dep: "unhealthy",
        )
        blocked = {a["deployment"] for a in actions if a["action"] == "blocked"}
        self.assertNotIn("dep-manual", blocked)
        self.assertNotIn("dep-sibling", blocked)
        unblocked = {a["deployment"] for a in actions if a["action"] == "unblocked"}
        self.assertIn("dep-sibling", unblocked)
        stored = {r["model_info"]["id"]: r["model_info"] for r in client.rows}
        self.assertFalse(stored["dep-sibling"].get("blocked"))
        self.assertFalse(stored["dep-manual"].get("blocked"))

    def test_recovery_only_group_probe_failure_blocks_nothing(self):
        rows = self._rows()
        client = GatewayClient(rows)
        actions = quarantine.sweep(
            client, rows, set(),
            lambda name: (False, "probe_failed"),
            apply=True, health=lambda dep: "unhealthy",
        )
        self.assertEqual(
            [a for a in actions if a["action"] == "blocked"], []
        )
        self.assertFalse(any(
            call[1] == "/model/block" for call in client.calls
        ))

    def test_same_credential_deployments_are_judged_separately(self):
        # exaone1 serves the operator group and the shadow group. Declared
        # free rows are probed per deployment: one deployment's budget
        # verdict must not pause its credential sibling, and both can be on.
        rows = self._rows()
        for row in rows:
            row["model_info"].pop("blocked", None)
            row["model_info"].pop("auto_pool_quarantined", None)
        client = GatewayClient(rows)
        actions = quarantine.budget_sweep(
            client, rows,
            lambda dep: "ok" if dep in ("dep-manual", "dep-sibling")
            else "budget_exceeded",
            apply=True,
        )
        blocked = {a["deployment"] for a in actions if a["action"] == "blocked"}
        self.assertNotIn("dep-manual", blocked)
        self.assertNotIn("dep-sibling", blocked)
        self.assertEqual(quarantine._billing_class(rows[0]), "free")


if __name__ == "__main__":
    unittest.main()
