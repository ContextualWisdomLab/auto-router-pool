import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from auto_router_pool import catalog, cli, tool_verify


def row(name, identifier, route="openai/gpt", mode="chat", **info):
    payload = {"id": identifier, "mode": mode}
    payload.update(info)
    return {
        "model_name": name,
        "litellm_params": {"model": route},
        "model_info": payload,
    }


def verified(status) -> dict:
    return {"tool_calling": {"status": status, "verified": True}}


class FakeClient:
    def __init__(self, after=None, delete_status=None):
        self.patch = mock.Mock(return_value={})
        self.post = mock.Mock(return_value=(
            {} if delete_status is None else {"error_status": delete_status}
        ))
        self.get = mock.Mock(return_value={
            "data": after or [], "error_status": None,
        })


def respond(mapping):
    def probe(client, item):
        answer = mapping[item["binding"]]
        if isinstance(answer, Exception):
            raise answer
        return answer
    return probe


class VerifyTest(unittest.TestCase):
    def test_only_unverified_deployments_are_probed(self):
        rows = [
            row("a", "dep-a"),
            row("b", "dep-b", supports_function_calling=True),
            row("c", "dep-c", **verified("supported")),
        ]
        client = FakeClient()
        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                client, rows, Path(home), apply=False, workers=1,
                probe=respond({
                    "dep-a": {"status": "supported", "reason": "ok"},
                    "dep-b": {"status": "unsupported", "reason": "http_400"},
                }),
            )
        self.assertEqual(report["chat_deployments"], 3)
        self.assertEqual(report["already_verified"], 1)
        # dep-b carries a card claim, so the probe answers a gap instead of
        # re-measuring an answered question.
        self.assertEqual(report["probed"], 1)
        self.assertEqual(report["probe_supported"], 1)
        self.assertEqual(report["probe_unsupported"], 0)
        self.assertEqual(report["unverified_with_claim"], 1)
        self.assertEqual(report["written"], 0)
        self.assertEqual(report["coverage"]["verified_deployments"], 1)
        self.assertEqual(report["coverage"]["projected_verified"], 2)
        self.assertFalse(report["coverage"]["projected_complete"])
        self.assertTrue(report["coverage"]["info_complete"])
        self.assertFalse(report["coverage"]["complete"])
        client.patch.assert_not_called()

    def test_apply_writes_only_verified_answers_and_reads_them_back(self):
        rows = [row("a", "dep-a"), row("b", "dep-b")]
        after = [
            row("a", "dep-a", **verified("supported")),
            row("b", "dep-b", **verified("unsupported")),
        ]
        client = FakeClient(after)
        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                client, rows, Path(home), apply=True, workers=1,
                probe=respond({
                    "dep-a": {"status": "supported", "reason": "ok"},
                    "dep-b": {"status": "unsupported", "reason": "http_400"},
                }),
            )
            stored = json.loads(
                (Path(home) / "tool-calling-verification.json").read_text()
            )
        self.assertEqual(report["written"], 2)
        self.assertTrue(report["coverage"]["complete"])
        self.assertEqual(report["errors"], [])
        self.assertEqual(stored["written"], 2)
        first = client.patch.call_args_list[0]
        self.assertEqual(first.args[0], "/model/dep-a/update")
        self.assertEqual(
            first.args[1]["model_info"]["tool_calling"]["status"], "supported",
        )

    def test_an_unknown_probe_is_reported_not_written(self):
        rows = [row("a", "dep-a")]
        client = FakeClient()
        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                client, rows, Path(home), apply=True, workers=1,
                probe=respond({
                    "dep-a": {"status": "unknown", "reason": "http_429"},
                }),
            )
        self.assertEqual(report["probe_unknown"], 1)
        self.assertEqual(report["unresolved"][0]["reason"], "http_429")
        self.assertEqual(report["written"], 0)
        self.assertFalse(report["coverage"]["complete"])
        client.patch.assert_not_called()

    def test_an_unreachable_probe_keeps_its_cause_on_the_worklist(self):
        rows = [row("a", "dep-a")]
        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                FakeClient(), rows, Path(home), workers=1,
                probe=respond({"dep-a": {
                    "status": "unknown", "reason": "http_503",
                    "cause": "auth_unavailable",
                }}),
            )
        self.assertEqual(report["unresolved"][0]["reason"], "http_503")
        self.assertEqual(report["unresolved"][0]["cause"], "auth_unavailable")

    def test_a_stale_behavioural_verdict_is_re_probed(self):
        # The old single-method probe stored a behavioural miss as a verified
        # unsupported. That record is evidence of the old method, not of the
        # endpoint, so the gap pass must revisit it.
        rows = [row("a", "dep-a", tool_calling={
            "status": "unsupported", "verified": True,
            "reason": "empty_final_answer",
        })]
        client = FakeClient([row("a", "dep-a", **verified("supported"))])
        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                client, rows, Path(home), apply=True, workers=1,
                probe=respond({"dep-a": {"status": "supported", "reason": "ok"}}),
            )
        self.assertEqual(report["stale_behavioural"], 1)
        self.assertEqual(report["already_verified"], 0)
        self.assertEqual(report["written"], 1)
        self.assertTrue(report["coverage"]["complete"])

    def test_a_follow_up_failure_is_stored_as_diagnostic(self):
        """Keep both diagnostics in the verified record and the report on disk."""
        rows = [row("a", "dep-a")]
        client = FakeClient([row("a", "dep-a", tool_calling={
            "status": "supported", "verified": True,
            "roundtrip": False, "followup": "empty_final_answer",
            "serving_id_missing": True,
        })])
        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                client, rows, Path(home), apply=True, workers=1,
                probe=respond({"dep-a": {
                    "status": "supported", "reason": "ok",
                    "roundtrip": False, "followup": "empty_final_answer",
                    "serving_id_missing": True,
                }}),
            )
            stored = json.loads(
                (Path(home) / "tool-calling-verification.json").read_text()
            )
        self.assertEqual(report["written"], 1)
        self.assertEqual(report["diagnostics_expected"], 1)
        self.assertEqual(report["diagnostics_written"], 1)
        self.assertTrue(report["patches"][0]["diagnostics_stored"])
        record = client.patch.call_args.args[1]["model_info"]["tool_calling"]
        self.assertEqual(record["status"], "supported")
        self.assertFalse(record["roundtrip"])
        self.assertEqual(record["followup"], "empty_final_answer")
        self.assertIs(record["serving_id_missing"], True)
        self.assertEqual(stored["patches"][0]["model_info"]["tool_calling"], record)

    def test_missing_readback_diagnostic_does_not_unverify_verdict(self):
        rows = [row("a", "dep-a")]
        client = FakeClient([row("a", "dep-a", tool_calling={
            "status": "supported", "verified": True,
            "roundtrip": False, "serving_id_missing": True,
        })])
        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                client, rows, Path(home), apply=True, workers=1,
                probe=respond({"dep-a": {
                    "status": "supported", "reason": "ok",
                    "roundtrip": False, "followup": "empty_final_answer",
                    "serving_id_missing": True,
                }}),
            )
        self.assertEqual(report["written"], 1)
        self.assertEqual(report["diagnostics_expected"], 1)
        self.assertEqual(report["diagnostics_written"], 0)
        self.assertTrue(report["patches"][0]["stored"])
        self.assertFalse(report["patches"][0]["diagnostics_stored"])
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["diagnostic_errors"], [{
            "group": "a", "deployment": "dep-a",
            "error": "diagnostic_readback_missing", "fields": ["followup"],
        }])
        self.assertEqual(report["coverage"]["verified_deployments"], 1)
        self.assertTrue(report["coverage"]["complete"])

    def test_a_failed_readback_is_unverified_not_counted(self):
        rows = [row("a", "dep-a")]
        client = FakeClient(after=[])
        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                client, rows, Path(home), apply=True, workers=1,
                probe=respond({"dep-a": {"status": "supported", "reason": "ok"}}),
            )
        self.assertEqual(report["written"], 0)
        self.assertEqual(report["errors"][0]["error"], "readback_missing")
        self.assertFalse(report["coverage"]["complete"])

    def test_an_unreadable_registry_fails_verdicts_and_diagnostics(self):
        """A failed /model/info readback stores neither verdict nor diagnostics.

        Covers both failure shapes (an ``error_status`` answer and a non-dict
        body): each patch is reported ``stored=False``, a patch carrying
        diagnostic fields is ``diagnostics_stored=False`` with its exact field
        list, and a patch without diagnostics gets no diagnostic error.
        """
        rows = [row("a", "dep-a"), row("b", "dep-b")]
        answers = {
            "dep-a": {
                "status": "supported", "reason": "ok",
                "roundtrip": False, "serving_id_missing": True,
            },
            "dep-b": {"status": "unsupported", "reason": "http_400"},
        }
        failures = {
            "error_status": {"error_status": 503, "data": []},
            "non_dict": None,
        }
        for label, readback in failures.items():
            with self.subTest(readback=label):
                client = FakeClient()
                client.get.return_value = readback
                with TemporaryDirectory() as home:
                    report = tool_verify.verify(
                        client, rows, Path(home), apply=True, workers=1,
                        probe=respond(answers),
                    )
                self.assertEqual(client.patch.call_count, 2)
                client.get.assert_called_once_with("/model/info")
                self.assertEqual(report["errors"], [{"error": "readback_failed"}])
                self.assertEqual(report["written"], 0)
                patches = {p["deployment"]: p for p in report["patches"]}
                self.assertIs(patches["dep-a"]["stored"], False)
                self.assertIs(patches["dep-b"]["stored"], False)
                self.assertIs(patches["dep-a"]["diagnostics_stored"], False)
                self.assertNotIn("diagnostics_stored", patches["dep-b"])
                self.assertEqual(report["diagnostics_expected"], 1)
                self.assertEqual(report["diagnostics_written"], 0)
                self.assertEqual(report["diagnostic_errors"], [{
                    "group": "a", "deployment": "dep-a",
                    "error": "diagnostic_readback_failed",
                    "fields": ["roundtrip", "serving_id_missing"],
                }])
                self.assertEqual(report["coverage"]["verified_deployments"], 0)
                self.assertFalse(report["coverage"]["complete"])

    def test_a_confirmed_404_deletes_the_deployment(self):
        rows = [row("a", "dep-a")]
        client = FakeClient(after=[row("anchor", "dep-anchor")])
        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                client, rows, Path(home), apply=True, workers=1,
                probe=respond({"dep-a": {
                    "status": "unknown", "reason": "http_404",
                    "cause": "model_not_found",
                }}),
            )
            ledger = catalog.load_removed(Path(home))
        self.assertEqual(len(report["would_remove"]), 1)
        self.assertEqual(len(report["removed"]), 1)
        self.assertEqual(report["unresolved"], [])
        client.post.assert_called_once_with("/model/delete", {"id": "dep-a"})
        self.assertIn("a", ledger)
        self.assertEqual(ledger["a"]["reason"], "tool_probe_404")
        self.assertTrue(report["coverage"]["complete"])

    def test_unconfirmed_removal_ledger_is_reported_without_hiding_deletion(self):
        """A failed ledger write must not let an unverified deletion proceed."""
        rows = [row("a", "dep-a")]
        client = FakeClient(after=[row("still-live", "dep-live")])
        with TemporaryDirectory() as home, \
                mock.patch.object(catalog.jsonstore, "write_atomic", return_value=False):
            report = tool_verify.verify(
                client, rows, home, apply=True, workers=1,
                probe=respond({"dep-a": {
                    "status": "unknown", "reason": "http_404",
                    "cause": "model_not_found",
                }}),
            )
            self.assertEqual(report["removed"], [])
            affected = report["remove_errors"][0]["affected"]
            self.assertEqual([{key: item[key] for key in ("group", "deployment")}
                              for item in affected],
                             [{"group": "a", "deployment": "dep-a"}])
            self.assertEqual(report["remove_errors"][0]["error"],
                             "removal_ledger_unconfirmed")
            client.post.assert_not_called()
            # Checked while the directory still exists: a deleted directory would
            # read as empty and make these assertions vacuous.
            self.assertTrue(Path(home).is_dir())
            self.assertEqual(catalog.load_removed(Path(home)), {})
            self.assertEqual(catalog.load_pending_removals(Path(home)), {})

    def test_delete_404_persists_intent_before_delete_and_recovers_after_restart(self):
        """An unconfirmed final ledger write cannot lose a confirmed deletion."""
        rows = [row("a", "dep-a")]
        client = FakeClient(after=[row("anchor", "dep-anchor")])
        with TemporaryDirectory() as home:
            home = Path(home)
            real_write = catalog.jsonstore.write_atomic

            def fail_ledger(path, data):
                if Path(path).name == catalog.REMOVED_FILE:
                    return False
                return real_write(path, data)

            with mock.patch.object(catalog.jsonstore, "write_atomic", side_effect=fail_ledger):
                report = tool_verify.verify(
                    client, rows, home, apply=True, workers=1, write_report=False,
                    probe=respond({"dep-a": {"status": "unknown", "reason": "http_404"}}),
                )
            self.assertEqual([item["deployment"] for item in report["removed"]], ["dep-a"])
            error = next(item for item in report["remove_errors"]
                         if item["error"] == "removal_ledger_unconfirmed")
            self.assertEqual(error["affected"][0]["group"], "a")
            self.assertEqual(error["affected"][0]["deployment"], "dep-a")
            self.assertEqual(error["affected"][0]["reason"], "tool_probe_404")
            self.assertEqual(error["affected"][0]["at"],
                             catalog.load_pending_removals(home)["dep-a"]["at"])
            self.assertEqual(catalog.load_removed(home), {})
            after_restart = FakeClient(after=[row("still-live", "dep-live")])
            self.assertEqual(catalog.reconcile_pending_removals(after_restart, home), [])
            self.assertIn("a", catalog.active_removed(catalog.load_removed(home)))
            self.assertEqual(catalog.load_pending_removals(home), {})

    def test_a_post_replace_intent_sync_failure_keeps_recovery_visible(self):
        import errno
        import os
        import stat

        if os.name != "posix":
            self.skipTest("directory sync is attempted only on POSIX")
        rows = [row("a", "dep-a")]
        client = FakeClient(after=[row("a", "dep-a"), row("anchor", "dep-anchor")])
        real_sync = os.fsync
        directory_syncs = []

        def fail_intent_directory(fd):
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                directory_syncs.append(fd)
                raise OSError(errno.EIO, "directory sync failed")
            real_sync(fd)

        with TemporaryDirectory() as directory:
            home = Path(directory)
            with mock.patch.object(catalog.jsonstore.os, "fsync", side_effect=fail_intent_directory):
                report = tool_verify.verify(
                    client, rows, home, apply=True, workers=1, write_report=False,
                    probe=respond({"dep-a": {"status": "unknown", "reason": "http_404"}}),
                )
            self.assertTrue(directory_syncs)
            self.assertEqual(report["remove_errors"][0]["error"], "removal_ledger_unconfirmed")
            self.assertEqual(report["remove_errors"][0]["affected"][0]["deployment"], "dep-a")
            self.assertNotIn(("/model/delete", {"id": "dep-a"}), [
                (call.args[0], call.args[1]) for call in client.post.call_args_list
            ])
            # The new intent may be visible after replace, but it is never treated as confirmed.
            self.assertEqual(report["removed"], [])

    def test_delete_is_not_sent_when_durable_intent_cannot_be_recorded(self):
        rows = [row("a", "dep-a")]
        client = FakeClient(after=[row("anchor", "dep-anchor")])
        with TemporaryDirectory() as home, \
                mock.patch.object(catalog.jsonstore, "write_atomic", return_value=False):
            report = tool_verify.verify(
                client, rows, Path(home), apply=True, workers=1, write_report=False,
                probe=respond({"dep-a": {"status": "unknown", "reason": "http_404"}}),
            )
        client.post.assert_not_called()
        self.assertEqual(report["removed"], [])
        self.assertEqual(report["remove_errors"][0]["error"], "removal_ledger_unconfirmed")
        affected = report["remove_errors"][0]["affected"]
        self.assertEqual([{key: item[key] for key in ("group", "deployment")}
                          for item in affected],
                         [{"group": "a", "deployment": "dep-a"}])

    def test_ledger_failure_preserves_pending_identity_and_confirmation(self):
        rows = [row("a", "dep-a")]
        client = FakeClient(after=[row("anchor", "dep-anchor")])
        with TemporaryDirectory() as directory:
            home = Path(directory)
            real_write = catalog.jsonstore.write_atomic

            def fail_ledger(path, data):
                if Path(path).name == catalog.REMOVED_FILE:
                    return False
                return real_write(path, data)

            with mock.patch.object(catalog.jsonstore, "write_atomic", side_effect=fail_ledger):
                report = tool_verify.verify(
                    client, rows, home, apply=True, workers=1, write_report=False,
                    probe=respond({"dep-a": {"status": "unknown", "reason": "http_404"}}),
                )
            self.assertEqual([item["deployment"] for item in report["removed"]], ["dep-a"])
            self.assertEqual(report["remove_errors"][0]["error"], "removal_ledger_unconfirmed")
            self.assertEqual(report["remove_errors"][0]["affected"][0]["deployment"], "dep-a")
            pending = catalog.load_pending_removals(home)
            self.assertEqual(pending["dep-a"]["group"], "a")
            self.assertNotIn("a", catalog.load_removed(home))
            intent_at = pending["dep-a"]["at"]
            after_restart = FakeClient(after=[row("anchor", "dep-anchor")])
            self.assertEqual(catalog.reconcile_pending_removals(after_restart, home), [])
            self.assertEqual(catalog.load_removed(home)["a"]["at"], intent_at)

    def test_a_failed_readback_keeps_the_accepted_deletes_reported_as_removed(self):
        rows = [row("a", "dep-a")]
        client = FakeClient(after=[row("anchor", "dep-anchor")])
        client.get = mock.Mock(return_value={"error_status": 503})
        with TemporaryDirectory() as directory:
            home = Path(directory)
            report = tool_verify.verify(
                client, rows, home, apply=True, workers=1, write_report=False,
                probe=respond({"dep-a": {"status": "unknown", "reason": "http_404"}}),
            )
            client.post.assert_called_once_with("/model/delete", {"id": "dep-a"})
            self.assertEqual([item["deployment"] for item in report["removed"]], ["dep-a"])
            error = next(item for item in report["remove_errors"]
                         if item["error"] == "remove_readback_failed")
            self.assertEqual(error["affected"], [{"group": "a", "deployment": "dep-a"}])
            # Unconfirmed, so the intent stays pending and nothing is claimed durable.
            self.assertIn("dep-a", catalog.load_pending_removals(home))
            self.assertEqual(catalog.load_removed(home), {})

    def test_a_raising_readback_does_not_abort_the_verification_pass(self):
        rows = [row("a", "dep-a")]
        client = FakeClient(after=[row("anchor", "dep-anchor")])
        client.get = mock.Mock(side_effect=OSError("registry unreachable"))
        with TemporaryDirectory() as directory:
            report = tool_verify.verify(
                client, rows, Path(directory), apply=True, workers=1, write_report=False,
                probe=respond({"dep-a": {"status": "unknown", "reason": "http_404"}}),
            )
        self.assertEqual([item["deployment"] for item in report["removed"]], ["dep-a"])
        self.assertTrue(any(item["error"] == "remove_readback_failed"
                            for item in report["remove_errors"]))

    def test_a_refused_delete_is_not_also_reported_as_still_present(self):
        rows = [row("a", "dep-a"), row("b", "dep-b")]
        client = FakeClient(after=[row("a", "dep-a"), row("anchor", "dep-anchor")])
        client.post = mock.Mock(side_effect=lambda path, body, **_: (
            {"error_status": 503} if body["id"] == "dep-a" else {}
        ))
        with TemporaryDirectory() as directory:
            report = tool_verify.verify(
                client, rows, Path(directory), apply=True, workers=1, write_report=False,
                probe=respond({
                    "dep-a": {"status": "unknown", "reason": "http_404"},
                    "dep-b": {"status": "unknown", "reason": "http_404"},
                }),
            )
        errors = [(item["error"], item.get("deployment")) for item in report["remove_errors"]]
        self.assertIn(("delete_503", "dep-a"), errors)
        self.assertNotIn(("remove_readback_present", "dep-a"), errors)
        self.assertEqual([item["deployment"] for item in report["removed"]], ["dep-b"])

    def test_a_preview_never_reconciles_a_pending_deletion(self):
        with TemporaryDirectory() as directory:
            home = Path(directory)
            intent = {"group": "gone", "deployment": "dep-gone", "reason": "tool_probe_404"}
            catalog.prepare_removals(home, [intent])
            before = (home / catalog.PENDING_REMOVALS_FILE).read_bytes()
            client = FakeClient(after=[row("anchor", "dep-anchor")])
            report = tool_verify.verify(client, [], home, apply=False, workers=1,
                                        write_report=False)
            self.assertEqual(report["removed"], [])
            self.assertEqual((home / catalog.PENDING_REMOVALS_FILE).read_bytes(), before)
            self.assertFalse((home / catalog.REMOVED_FILE).exists())
            client.post.assert_not_called()
    def test_a_confirmed_404_records_the_withdrawn_route(self):
        rows = [row("a", "dep-a", route="openrouter/vendor/a")]
        with TemporaryDirectory() as home:
            tool_verify.verify(
                FakeClient(after=[row("anchor", "dep-anchor")]), rows,
                Path(home), apply=True, workers=1,
                probe=respond({"dep-a": {"status": "unknown", "reason": "http_404"}}),
            )
            ledger = catalog.load_removed(Path(home))
        self.assertEqual(ledger["a"]["routes"], ["openrouter/vendor/a"])

    def test_a_model_gone_400_is_a_withdrawal(self):
        # SOUL item 2: a 400 that rejects the model id itself is the same
        # withdrawal a 404 states, confirmed and recorded the same way.
        rows = [row("a", "dep-a")]
        client = FakeClient(after=[row("anchor", "dep-anchor")])
        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                client, rows, Path(home), apply=True, workers=1,
                probe=respond({"dep-a": {
                    "status": "unknown", "reason": "http_400",
                    "cause": "model_not_found",
                }}),
            )
            ledger = catalog.load_removed(Path(home))
        self.assertEqual(len(report["removed"]), 1)
        client.post.assert_called_once_with("/model/delete", {"id": "dep-a"})
        self.assertEqual(ledger["a"]["reason"], "tool_probe_404")

    def test_a_litellm_block_condition_400_is_never_removed(self):
        # SOUL item 2 exception: LiteLLM's own "no healthy deployments" 400 is
        # router state, not a withdrawn model.
        rows = [row("a", "dep-a")]
        client = FakeClient()
        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                client, rows, Path(home), apply=True, workers=1,
                probe=respond({"dep-a": {
                    "status": "unknown", "reason": "litellm_block_condition",
                    "cause": "no_healthy_deployment",
                }}),
            )
            ledger = catalog.load_removed(Path(home))
        self.assertEqual(report["would_remove"], [])
        self.assertEqual(report["removed"], [])
        client.post.assert_not_called()
        self.assertEqual(ledger, {})

    def test_a_plain_400_tool_denial_is_not_a_withdrawal(self):
        rows = [row("a", "dep-a")]
        client = FakeClient([row("a", "dep-a", **verified("unsupported"))])
        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                client, rows, Path(home), apply=True, workers=1,
                probe=respond({"dep-a": {"status": "unsupported", "reason": "http_400"}}),
            )
        self.assertEqual(report["would_remove"], [])
        client.post.assert_not_called()

    def test_a_404_that_recovers_on_confirmation_is_not_deleted(self):
        calls = {"n": 0}

        def probe(client, item):
            calls["n"] += 1
            if calls["n"] == 1:
                return {"status": "unknown", "reason": "http_404"}
            return {"status": "supported", "reason": "ok"}

        rows = [row("a", "dep-a")]
        client = FakeClient([row("a", "dep-a", **verified("supported"))])
        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                client, rows, Path(home), apply=True, workers=1, probe=probe,
            )
        self.assertEqual(report["removed"], [])
        self.assertEqual(report["written"], 1)
        client.post.assert_not_called()

    def test_a_transient_failure_is_not_removed(self):
        rows = [row("a", "dep-a")]
        client = FakeClient()
        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                client, rows, Path(home), apply=True, workers=1,
                probe=respond({"dep-a": {
                    "status": "unknown", "reason": "http_503",
                }}),
            )
        self.assertEqual(report["would_remove"], [])
        self.assertEqual(report["removed"], [])
        client.post.assert_not_called()

    def test_a_preview_lists_404_without_deleting(self):
        rows = [row("a", "dep-a")]
        client = FakeClient()
        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                client, rows, Path(home), apply=False, workers=1,
                probe=respond({"dep-a": {
                    "status": "unknown", "reason": "http_404",
                }}),
            )
        self.assertEqual(len(report["would_remove"]), 1)
        self.assertEqual(report["removed"], [])
        client.post.assert_not_called()

    def test_a_probe_exception_becomes_unknown_not_lost(self):
        rows = [row("a", "dep-a")]
        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                FakeClient(), rows, Path(home), workers=1,
                probe=respond({"dep-a": RuntimeError("boom")}),
            )
        self.assertEqual(report["probe_unknown"], 1)
        self.assertIn("probe_error_RuntimeError",
                      report["unresolved"][0]["reason"])

    def test_routers_aliases_blocked_and_non_chat_rows_are_accounted_for(self):
        rows = [
            row("a", "dep-a"),
            row("alias", "dep-alias"),
            row("blocked", "dep-blocked", blocked=True),
            row("embed", "dep-embed", mode="embedding"),
        ]
        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                FakeClient(), rows, Path(home), workers=1, aliases={"alias"},
                probe=respond({"dep-a": {"status": "supported", "reason": "ok"}}),
            )
        self.assertEqual(report["chat_deployments"], 1)
        self.assertEqual(report["probed"], 1)
        self.assertEqual(report["excluded"], {
            "alias": 1, "blocked": 1, "not_tool_operation": 1,
        })

    def test_the_limit_bounds_one_runs_round_trips(self):
        rows = [row("a", "dep-a"), row("b", "dep-b"), row("c", "dep-c")]
        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                FakeClient(), rows, Path(home), workers=1, limit=1,
                probe=respond({
                    "dep-a": {"status": "supported", "reason": "ok"},
                    "dep-b": {"status": "supported", "reason": "ok"},
                    "dep-c": {"status": "supported", "reason": "ok"},
                }),
            )
        self.assertEqual(report["probed"], 1)
        self.assertEqual(report["not_probed_this_run"], 2)
        self.assertFalse(report["coverage"]["projected_complete"])

    def test_a_claim_is_measured_when_the_caller_needs_admission(self):
        # ``contracts`` accepts only a verified record, so a group whose live
        # deployment merely advertises tools is dropped whole. The plan passes
        # ``include_claims`` and the round-trip turns the claim into evidence.
        rows = [row("a", "dep-a", supports_function_calling=True)]
        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                FakeClient(), rows, Path(home), workers=1, include_claims=True,
                probe=respond({
                    "dep-a": {"status": "supported", "reason": "ok"},
                }),
            )
        self.assertEqual(report["probed"], 1)
        self.assertEqual(report["probe_supported"], 1)
        self.assertEqual(report["unverified_with_claim"], 1)
        # The ADR 0003 denominator is unchanged: this deployment still has tool
        # information (the claim), so it is not a missing-information row.
        self.assertEqual(report["missing_tool_info"], 0)
        self.assertEqual(report["worklist"], 1)

    def test_a_contradicted_denial_is_re_probed_before_it_bars_the_group(self):
        # One deployment's verified denial removes the whole group from every
        # tool role, even when a sibling deployment of the same group proved a
        # round-trip. The denial is re-measured before it is allowed to do
        # that; a denial the whole group agrees on is left alone, because
        # nothing contradicts it.
        denied: dict = {
            "tool_calling": {
                "status": "unsupported", "verified": True, "method": "forced",
                "reason": "http_400",
            }
        }
        proven: dict = {
            "tool_calling": {
                "status": "supported", "verified": True, "method": "forced",
                "reason": "ok",
            }
        }
        rows = [
            row("split", "dep-old", **denied),
            row("split", "dep-new", **proven),
            row("uniform", "dep-only", **denied),
        ]
        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                FakeClient(), rows, Path(home), workers=1,
                probe=respond({
                    "dep-old": {"status": "supported", "reason": "ok"},
                }),
            )
        probed = [patch["deployment"] for patch in report["patches"]]
        self.assertEqual(probed, ["dep-old"])
        self.assertNotIn("dep-only", probed)

    def test_a_blocked_proven_sibling_still_contradicts_a_live_denial(self):
        # Live claude-opus-5-5 and claude-fable-5-2 each had a stale http_400
        # denial on their unblocked deployment while a temporarily blocked
        # sibling already proved a tool round-trip.
        denied: dict = {
            "tool_calling": {
                "status": "unsupported", "verified": True, "method": "tool_roundtrip",
                "reason": "http_400",
            }
        }
        proven: dict = {
            "tool_calling": {
                "status": "supported", "verified": True, "method": "tool_roundtrip",
                "reason": "ok",
            }
        }
        rows = [
            row("opus", "dep-live", **denied),
            row("opus", "dep-blocked", blocked=True, **proven),
            row("uniform", "dep-only", **denied),
        ]
        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                FakeClient(), rows, Path(home), workers=1,
                probe=respond({
                    "dep-live": {"status": "supported", "reason": "ok"},
                }),
            )
        probed = [patch["deployment"] for patch in report["patches"]]
        self.assertEqual(probed, ["dep-live"])
        self.assertNotIn("dep-only", probed)

    def test_a_negative_claim_is_not_re_probed_for_admission(self):
        rows = [row("a", "dep-a", supports_function_calling=False)]
        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                FakeClient(), rows, Path(home), workers=1, include_claims=True,
                probe=respond({}),
            )
        self.assertEqual(report["probed"], 0)
        self.assertEqual(report["worklist"], 0)

    def test_the_worklist_can_be_scoped_to_the_routed_groups(self):
        rows = [row("a", "dep-a"), row("b", "dep-b")]
        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                FakeClient(), rows, Path(home), workers=1, groups={"a"},
                probe=respond({
                    "dep-a": {"status": "supported", "reason": "ok"},
                }),
            )
        self.assertEqual(report["chat_deployments"], 1)
        self.assertEqual(report["probed"], 1)
        self.assertEqual(
            [answer["deployment"] for answer in report["unresolved"]], [],
        )


class CliTest(unittest.TestCase):
    def test_the_mode_is_available(self):
        args = cli.parse_args([
            "--verify-tool-calling", "--tool-probe-limit", "5",
            "--tool-probe-workers", "2",
        ])
        self.assertTrue(args.verify_tool_calling)
        self.assertEqual(args.tool_probe_limit, 5)
        self.assertEqual(args.tool_probe_workers, 2)


class PreviewOverlaySharedDeploymentIdTest(unittest.TestCase):
    def test_preview_overlay_updates_both_original_and_alias_rows_sharing_id(self):
        original = {
            "model_name": "primary-group",
            "model_info": {"id": "dep-shared"},
        }
        alias = {
            "model_name": "alias-group",
            "model_info": {"id": "dep-shared"},
        }
        report = {
            "patches": [{
                "deployment": "dep-shared",
                "status": "supported",
                "model_info": {"tool_calling": {"status": "supported", "verified": True}},
            }]
        }
        cli.apply_preview_tool_evidence([original, alias], report)
        evidence = cli.role_tool_evidence([original, alias])
        self.assertEqual(evidence["primary-group"], 1.0)
        self.assertEqual(evidence["alias-group"], 1.0)


class PR185ReviewFixesTest(unittest.TestCase):
    def test_field_does_not_exist_400_is_not_classified_as_model_gone(self):
        from auto_router_pool import client as client_mod

        class FakeClient:
            def post(self, path, body, timeout=None):
                return {
                    "error_status": 400,
                    "error_body": {
                        "error": {
                            "message": (
                                "The field 'tool_choice' does not exist "
                                "for this model; tools are not supported"
                            )
                        },
                    },
                }

            def post_with_headers(self, path, body, timeout=None):
                return self.post(path, body, timeout), {}

        answer = client_mod.probe_tool_roundtrip(FakeClient(), "field-reject")
        self.assertNotEqual(answer.get("cause"), "model_not_found")
        self.assertEqual(answer["status"], "unsupported")

    def test_record_removed_waits_for_confirmed_readback(self):
        import tempfile
        from unittest import mock
        from auto_router_pool import catalog, tool_verify

        row = {
            "model_name": "still-live",
            "litellm_params": {"model": "openrouter/vendor/still-live"},
            "model_info": {"id": "dep-live", "mode": "chat"},
        }
        client = mock.Mock()
        client.post.return_value = {}
        # Readback shows dep-live is still registered -> must NOT record in removal ledger.
        client.get.return_value = {"data": [row]}
        with tempfile.TemporaryDirectory() as home:
            result = tool_verify.verify(
                client,
                [row],
                Path(home),
                apply=True,
                workers=1,
                probe=lambda _c, _m: {
                    "status": "unknown",
                    "verified": False,
                    "reason": "http_404",
                    "cause": "model_not_found",
                    "served": "dep-live",
                    "fallbacks": "0",
                },
            )
            ledger = catalog.load_removed(Path(home))
        self.assertEqual(result["removed"], [])
        self.assertNotIn("still-live", ledger)

    def test_parameter_does_not_exist_with_leading_model_word_is_not_withdrawal(self):
        from auto_router_pool import client as client_mod

        class FakeClient:
            def post_with_headers(self, _path, _body, timeout=None):
                return (
                    {
                        "error_status": 400,
                        "error_body": (
                            "For this model the field 'tool_choice' does not exist; "
                            "tools are not supported"
                        ),
                    },
                    {},
                )

        answer = client_mod.probe_tool_roundtrip(FakeClient(), "field-reject-2")
        self.assertNotEqual(answer.get("cause"), "model_not_found")
        self.assertEqual(answer["status"], "unsupported")
        self.assertFalse(client_mod._is_model_gone_message("invalid model parameter: tool_choice is not supported"))
        self.assertFalse(client_mod._is_model_gone_message("model 'tool_choice' does not exist"))
        self.assertFalse(client_mod._is_model_gone_message("model 'temperature' does not exist"))
        self.assertTrue(client_mod._is_model_gone_message("invalid model: gpt-4-gone"))
        self.assertTrue(client_mod._is_model_gone_message("the model 'gpt-4-gone' does not exist"))

    def test_http_422_model_not_found_is_treated_as_withdrawal(self):
        from auto_router_pool import tool_verify

        self.assertTrue(tool_verify._missing({
            "status": "unknown",
            "reason": "http_422",
            "cause": "model_not_found",
        }))
        self.assertFalse(tool_verify._missing({
            "status": "unknown",
            "reason": "http_422",
            "cause": "client_parameter_incompatible",
        }))

    def test_readback_failure_retries_and_preserves_withdrawal_in_ledger(self):
        import tempfile
        from unittest import mock
        from auto_router_pool import catalog, tool_verify

        row = {
            "model_name": "gone-readback-fail",
            "litellm_params": {"model": "openrouter/vendor/gone-readback-fail"},
            "model_info": {"id": "dep-gone-rb", "mode": "chat"},
        }
        # Case 1: transient readback error recovers on second attempt.
        client_recover = mock.Mock()
        client_recover.post.return_value = {}
        client_recover.get.side_effect = [{"error_status": 502}, {"data": [{"model_name": "anchor", "model_info": {"id": "dep-anchor"}}]}]
        with tempfile.TemporaryDirectory() as home:
            result = tool_verify.verify(
                client_recover, [row], Path(home), apply=True, workers=1,
                probe=lambda _c, _m: {
                    "status": "unknown", "verified": False,
                    "reason": "http_404", "cause": "model_not_found",
                    "served": "dep-gone-rb", "fallbacks": "0",
                },
            )
            ledger = catalog.load_removed(Path(home))
        self.assertEqual([e["deployment"] for e in result["removed"]], ["dep-gone-rb"])
        self.assertIn("gone-readback-fail", ledger)

        # Case 2: persistent readback error still records route in ledger.
        client_fail = mock.Mock()
        client_fail.post.return_value = {}
        client_fail.get.return_value = {"error_status": 503}
        with tempfile.TemporaryDirectory() as home:
            result = tool_verify.verify(
                client_fail, [row], Path(home), apply=True, workers=1,
                probe=lambda _c, _m: {
                    "status": "unknown", "verified": False,
                    "reason": "http_422", "cause": "model_not_found",
                    "served": "dep-gone-rb", "fallbacks": "0",
                },
            )
            ledger = catalog.load_removed(Path(home))
            # The delete was accepted, so it is reported as removed; without
            # a usable readback nothing is claimed durable in the ledger
            # yet. The intent stays pending carrying the withdrawn route,
            # and the next reconciliation records it.
            self.assertEqual(
                [entry["deployment"] for entry in result["removed"]],
                ["dep-gone-rb"],
            )
            self.assertEqual(
                result["remove_errors"][0]["error"], "remove_readback_failed"
            )
            self.assertEqual(ledger, {})
            pending = catalog.load_pending_removals(Path(home))
            self.assertEqual(
                pending["dep-gone-rb"]["route"],
                "openrouter/vendor/gone-readback-fail",
            )
            client_reconcile = mock.Mock()
            client_reconcile.get.return_value = {"data": [
                {"model_name": "anchor", "model_info": {"id": "dep-anchor"}},
            ]}
            self.assertEqual(
                catalog.reconcile_pending_removals(client_reconcile, Path(home)),
                [],
            )
            ledger = catalog.load_removed(Path(home))
            self.assertIn(
                "openrouter/vendor/gone-readback-fail",
                ledger["gone-readback-fail"].get("routes", []),
            )




class ModelGoneEdgeCasesAndStaleReadbackTest(unittest.TestCase):
    def test_connector_and_colon_param_errors_are_not_model_gone(self):
        from auto_router_pool import client as client_mod
        self.assertFalse(client_mod._is_model_gone_message("invalid model for function calling"))
        self.assertFalse(client_mod._is_model_gone_message("invalid model: tool_choice is not supported"))
        self.assertFalse(client_mod._is_model_gone_message("invalid model: 'tool_choice' is not supported"))
        self.assertTrue(client_mod._is_model_gone_message("invalid model: gpt-99"))
        self.assertFalse(client_mod._is_model_gone_message("invalid model."))

    def test_model_ids_that_start_with_a_parameter_word_are_still_model_gone(self):
        from auto_router_pool import client as client_mod
        self.assertTrue(client_mod._is_model_gone_message('model "functions/custom" does not exist'))
        self.assertTrue(client_mod._is_model_gone_message("model tool.v2 does not exist"))
        self.assertTrue(client_mod._is_model_gone_message("invalid model functions/custom"))
        self.assertTrue(client_mod._is_model_gone_message("invalid model: tools-pro-1"))
        # The bare words stay parameters, including before a sentence period.
        self.assertFalse(client_mod._is_model_gone_message("model function does not exist"))
        self.assertFalse(client_mod._is_model_gone_message("invalid model: tool_choice."))
        self.assertFalse(client_mod._is_model_gone_message("invalid model for function calling"))
        self.assertFalse(client_mod._is_model_gone_message("invalid model name is missing"))
        self.assertFalse(client_mod._is_model_gone_message("invalid model name is required"))
        self.assertFalse(client_mod._is_model_gone_message("invalid model name is not supported"))

    def test_a_model_id_format_complaint_is_not_model_gone(self):
        from auto_router_pool import client as client_mod
        self.assertTrue(client_mod._is_model_gone_message("invalid model id"))
        for message in (
            "invalid model id is missing",
            "invalid model id is required",
            "invalid model id format",
            "invalid model id: tool_choice is not supported",
        ):
            with self.subTest(message=message):
                self.assertFalse(client_mod._is_model_gone_message(message))
        for message in (
            "invalid model id",
            "invalid model id: gpt-x",
            "invalid model id 'gpt-x'",
            "invalid model id gpt-x",
            "model id does not exist",
            "model id gpt-x does not exist",
        ):
            with self.subTest(message=message):
                self.assertTrue(client_mod._is_model_gone_message(message))

    def test_non_scalar_error_codes_are_classified_without_raising(self):
        from auto_router_pool import client as client_mod

        for value in ({"kind": "x"}, ["x"]):
            for error_body in (
                {"code": value, "type": value, "message": "bad request"},
                {"error": {"code": value, "type": value, "message": "bad request"}},
            ):
                class Reject:
                    def post(self, path, body, timeout=None):
                        return {"error_status": 400, "error_body": error_body}

                with self.subTest(error_body=error_body):
                    answer = client_mod.probe_tool_roundtrip(Reject(), "gpt")
                    self.assertEqual(answer["status"], "unsupported")
        # A usable string beside the malformed value still decides.
        self.assertTrue(client_mod._is_model_gone_body(
            {"error": {"type": {"kind": "x"}, "code": "model_not_found"}}
        ))

    def test_quoted_parameter_rejection_body_is_not_model_gone(self):
        from auto_router_pool import client as client_mod
        body = {"error": {"message": "invalid model: 'tool_choice' is not supported for \"gpt\""}}
        # str(dict) escapes the quote; the decision must read the message itself.
        self.assertFalse(client_mod._is_model_gone_body(body))
        self.assertTrue(client_mod._is_model_gone_body(
            {"error": {"message": "bad request", "code": "model_not_found"}}
        ))
        self.assertTrue(client_mod._is_model_gone_body(
            {"error": {"message": "unknown provider for model grok-3"}}
        ))

    def test_quoted_parameter_rejection_never_reaches_the_removal_path(self):
        from auto_router_pool import client as client_mod

        class Reject:
            def post(self, path, body, timeout=None):
                return {"error_status": 400, "error_body": {"error": {
                    "message": "invalid model: 'tool_choice' is not supported for \"gpt\"",
                }}}

        answer = client_mod.probe_tool_roundtrip(Reject(), "gpt")
        self.assertNotEqual(answer.get("cause"), "model_not_found")

    def test_error_message_extracts_nested_detail_strings_not_their_repr(self):
        from auto_router_pool import client as client_mod
        # A parameter rejection nested in detail[].msg must not read as a
        # withdrawal just because Python escapes the quotes on str().
        body = {"detail": [{"msg": "invalid model: 'tool_choice' is not supported for \"gpt\""}]}
        self.assertEqual(
            client_mod.error_message(body),
            "invalid model: 'tool_choice' is not supported for \"gpt\"",
        )
        self.assertFalse(client_mod._is_model_gone_body(body))
        # A real withdrawal in a nested detail field still withdraws.
        body2 = {"detail": [{"message": "model_not_found"}]}
        self.assertTrue(client_mod._is_model_gone_body(body2))

    def test_nested_non_message_detail_fields_are_not_scanned_for_withdrawal(self):
        from auto_router_pool import client as client_mod

        cases = (
            {"detail": [{"msg": "Unsupported parameter", "input": "model_not_found"}]},
            {"error": {"message": "Bad request", "param": "model_not_found"}},
        )
        for body in cases:
            with self.subTest(body=body):
                self.assertNotIn("model_not_found", client_mod.error_message(body))
                self.assertFalse(client_mod._is_model_gone_body(body))

    def test_stale_readback_sleeps_between_retries_and_reports_stale_error(self):
        rows = [{
            "model_name": "stale",
            "litellm_params": {"model": "openrouter/vendor/stale"},
            "model_info": {"id": "dep-stale", "mode": "chat"},
        }]
        slept = []

        class StaleClient:
            def post(self, path, body):
                return {}
            def get(self, path):
                if path == "/model/info":
                    return {"data": rows}
                return {}

        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                StaleClient(), rows, Path(home), workers=1, apply=True,
                probe=lambda _c, _m: {"status": "unknown", "verified": False, "reason": "http_404", "cause": "model_not_found", "served": "dep-stale", "fallbacks": "0"},
                verify_delays=(0.1, 0.2),
                sleep=slept.append,
            )
            ledger = catalog.load_removed(Path(home))
        self.assertEqual(slept, [0.1, 0.2])
        self.assertEqual(report["removed"], [])
        self.assertEqual(ledger, {})
        self.assertTrue(
            any(err.get("error") == "remove_readback_stale" and "dep-stale" in err.get("deployments", [])
                for err in report["remove_errors"])
        )


class PreviewEvidenceTest(unittest.TestCase):
    def test_preview_uses_verified_probe_patches_without_gateway_writes(self):
        rows = [
            row("supported", "dep-supported"),
            row("unsupported", "dep-unsupported"),
            row("unknown", "dep-unknown"),
        ]
        client = FakeClient()
        with TemporaryDirectory() as home:
            report = tool_verify.verify(
                client, rows, Path(home), apply=False, workers=1,
                probe=respond({
                    "dep-supported": {"status": "supported", "reason": "ok"},
                    "dep-unsupported": {"status": "unsupported", "reason": "http_400"},
                    "dep-unknown": {"status": "unknown", "reason": "timeout"},
                }),
            )
            cli.apply_preview_tool_evidence(rows, report)

        self.assertEqual(cli.role_tool_evidence(rows), {
            "supported": 1.0,
            "unsupported": 0.0,
            "unknown": None,
        })
        self.assertEqual(report["written"], 0)
        client.patch.assert_not_called()
        client.post.assert_not_called()

    def test_preview_overlay_maps_verified_results_without_gateway_write(self):
        rows = [
            row("supported", "dep-supported"),
            row("unsupported", "dep-unsupported"),
            row("unknown", "dep-unknown"),
            row("advertised", "dep-advertised", supports_function_calling=True),
        ]
        report = {
            "patches": [
                {"deployment": "dep-supported", "status": "supported",
                 "model_info": {"tool_calling": {"status": "supported", "verified": True}}},
                {"deployment": "dep-unsupported", "status": "unsupported",
                 "model_info": {"tool_calling": {"status": "unsupported", "verified": True}}},
                {"deployment": "dep-unknown", "status": "unknown",
                 "model_info": {"tool_calling": {"status": "unknown", "verified": False}}},
            ],
        }
        cli.apply_preview_tool_evidence(rows, report)
        evidence = cli.role_tool_evidence(rows)
        self.assertEqual(evidence["supported"], 1.0)
        self.assertEqual(evidence["unsupported"], 0.0)
        self.assertIsNone(evidence["unknown"])
        self.assertIsNone(evidence["advertised"])



if __name__ == "__main__":
    unittest.main()
