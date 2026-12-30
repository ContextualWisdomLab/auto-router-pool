"""Regressions for the withdrawal and audit follow-up."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from auto_router_pool import catalog, client, tool_verify


def row(name, identifier):
    return {
        "model_name": name,
        "litellm_params": {"model": f"example/{name}"},
        "model_info": {"id": identifier, "mode": "chat"},
    }


def missing(_client, _item):
    return {"status": "unknown", "reason": "http_404"}


def confirmed_missing(_client, _item):
    return {
        "status": "unknown",
        "reason": "http_404",
        "cause": "model_not_found",
    }


class RemovalFollowupTest(TestCase):
    def test_no_id_is_not_reported_as_removed(self):
        transport = mock.Mock()
        result = catalog.remove_deployment(transport, row("a", None), "discovery_404")
        self.assertEqual(result["action"], "remove_failed")
        transport.post.assert_not_called()

    def test_catalog_delete_exception_is_reported(self):
        transport = mock.Mock()
        transport.post.side_effect = OSError("private endpoint detail")
        result = catalog.remove_deployment(transport, row("a", "dep-a"), "discovery_404")
        self.assertEqual(result["action"], "remove_failed")
        self.assertNotIn("private endpoint detail", repr(result))

    def test_catalog_invalid_delete_response_is_not_success(self):
        transport = mock.Mock()
        transport.post.return_value = None
        result = catalog.remove_deployment(transport, row("a", "dep-a"), "discovery_404")
        self.assertEqual(result["action"], "remove_failed")

    def test_limit_reserves_a_confirmation_probe_for_one_withdrawal(self):
        transport = mock.Mock()
        transport.post.return_value = {}
        transport.get.return_value = {"data": []}
        probes = mock.Mock(side_effect=confirmed_missing)
        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                transport,
                [row("a", "dep-a"), row("b", "dep-b"), row("c", "dep-c")],
                Path(home), apply=True, workers=1, limit=2, probe=probes,
            )
        self.assertEqual(probes.call_count, 2)
        self.assertEqual([entry["deployment"] for entry in report["removed"]], ["dep-a"])
        self.assertEqual(report["not_probed_this_run"], 2)
        transport.post.assert_called_once_with("/model/delete", {"id": "dep-a"})

    def test_odd_limit_never_exceeds_the_probe_budget(self):
        # limit=3: two first probes plus at most one confirmation. The old
        # reserve-half arithmetic confirmed both and spent four round-trips.
        transport = mock.Mock()
        transport.post.return_value = {}
        transport.get.return_value = {"data": []}
        probes = mock.Mock(side_effect=confirmed_missing)
        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                transport,
                [row("a", "dep-a"), row("b", "dep-b"), row("c", "dep-c")],
                Path(home), apply=True, workers=1, limit=3, probe=probes,
            )
        self.assertEqual(probes.call_count, 3)
        self.assertEqual([entry["deployment"] for entry in report["removed"]], ["dep-a"])
        self.assertIn("dep-b", [entry["deployment"] for entry in report["unresolved"]])

    def test_limit_one_probes_once_and_deletes_nothing_unconfirmed(self):
        transport = mock.Mock()
        probes = mock.Mock(side_effect=confirmed_missing)
        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                transport, [row("a", "dep-a")], Path(home),
                apply=True, workers=1, limit=1, probe=probes,
            )
        self.assertEqual(probes.call_count, 1)
        self.assertEqual(report["removed"], [])
        self.assertEqual(report["would_remove"], [])
        transport.post.assert_not_called()

    def test_unused_confirmation_budget_probes_the_next_deployment(self):
        transport = mock.Mock()
        probes = mock.Mock(return_value={"status": "supported", "reason": "ok"})
        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                transport,
                [row("a", "dep-a"), row("b", "dep-b"), row("c", "dep-c")],
                Path(home), apply=True, workers=1, limit=3, probe=probes,
            )
        self.assertEqual(probes.call_count, 3)
        self.assertEqual(report["probed"], 3)
        self.assertEqual(report["not_probed_this_run"], 0)

    def test_delete_exception_preserves_other_accepted_deletions(self):
        transport = mock.Mock()
        transport.post.side_effect = [{}, OSError("private endpoint detail")]
        transport.get.return_value = {"data": []}
        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                transport, [row("a", "dep-a"), row("b", "dep-b")], Path(home),
                apply=True, workers=1, probe=confirmed_missing,
            )
            ledger = catalog.load_removed(Path(home))
        self.assertEqual([entry["deployment"] for entry in report["removed"]], ["dep-a"])
        self.assertIn("a", ledger)
        self.assertNotIn("b", ledger)
        self.assertTrue(any(error.get("deployment") == "dep-b" for error in report["remove_errors"]))
        self.assertNotIn("private endpoint detail", repr(report))

    def test_readback_exception_leaves_withdrawal_unresolved(self):
        transport = mock.Mock()
        transport.post.return_value = {}
        transport.get.side_effect = ValueError("private endpoint detail")
        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                transport, [row("a", "dep-a")], Path(home), apply=True,
                workers=1, probe=missing,
            )
        self.assertEqual(report["removed"], [])
        self.assertEqual([entry["deployment"] for entry in report["unresolved"]], ["dep-a"])
        self.assertTrue(any(
            str(error.get("error", "")).startswith("remove_readback_failed")
            for error in report["remove_errors"]
        ))
        self.assertNotIn("private endpoint detail", repr(report))

class ErrorMessageFollowupTest(TestCase):
    def test_nested_metadata_is_not_interpreted_as_message(self):
        body = {"detail": [{"msg": "unsupported parameter", "input": "model_not_found"}]}
        self.assertEqual(client.error_message(body), "unsupported parameter")
        self.assertFalse(client._is_model_gone_body(body))
        self.assertFalse(client._is_model_gone_body({"detail": [{"input": "model_not_found"}]}))

    def test_ambiguous_invalid_model_parameter_complaint_is_not_withdrawal(self):
        self.assertFalse(client._is_model_gone_body({
            "error": {"message": "Invalid model: image input not supported"}
        }))
        self.assertTrue(client._is_model_gone_body({
            "error": {"message": "Invalid model: vendor/example-v2"}
        }))
