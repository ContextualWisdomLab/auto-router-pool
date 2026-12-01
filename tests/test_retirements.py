import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

from auto_router_pool import extra_catalogs, retirements


class FakeClient:
    def __init__(self):
        self.calls = []

    def post(self, path, body=None, timeout=None):
        self.calls.append((path, body))
        return {"ok": True}


def write(home: Path, name: str, payload) -> None:
    (home / name).write_text(json.dumps(payload))


class NoticeParsingTest(unittest.TestCase):
    def test_an_azure_model_object_names_its_inference_shutdown(self):
        notice = retirements.notice_from_item({
            "id": "gpt-4o-2024-05-13",
            "lifecycleStatus": "Deprecating",
            "deprecation": {"inference": "2027-01-14", "fineTune": "2026-03-01"},
        })
        self.assertEqual(notice, {
            "retires_at": "2027-01-14", "stage": "deprecated",
        })

    def test_anthropic_separates_the_deprecation_date_from_retirement(self):
        notice = retirements.notice_from_item({
            "id": "claude-x",
            "lifecycle": "deprecated",
            "deprecated_at": "2026-11-01T00:00:00Z",
        })
        self.assertEqual(notice, {"stage": "deprecated", "deprecated_at": "2026-11-01"})
        self.assertNotIn("retires_at", notice)

    def test_a_shutdown_date_and_replacement_are_read_from_a_compatible_catalogue(self):
        notice = retirements.notice_from_item({
            "id": "gpt-5-chat", "shutdown_date": "2026-04-15", "replacement": "gpt-5.3-chat",
            "status": "active",
        })
        self.assertEqual(notice["retires_at"], "2026-04-15")
        self.assertEqual(notice["replacement"], "gpt-5.3-chat")
        self.assertNotIn("stage", notice)

    def test_an_active_model_object_creates_no_notice(self):
        self.assertEqual(retirements.notice_from_item(
            {"id": "gemma-4", "lifecycle": "active", "status": "GenerallyAvailable"}
        ), {})

    def test_dates_are_strictly_iso(self):
        self.assertEqual(retirements.parse_date("2027-01-14T00:00:00Z"), date(2027, 1, 14))
        self.assertIsNone(retirements.parse_date("January 14, 2027"))
        self.assertIsNone(retirements.parse_date(True))
        self.assertIsNone(retirements.parse_date(""))


class LedgerTest(unittest.TestCase):
    DISCOVERED = [{
        "credential": "azure-playground",
        "provider": "openai",
        "models": [{"id": "gpt-4o"}],
        "notices": [
            {"model": "gpt-4o", "retires_at": "2027-01-14", "stage": "deprecated"},
            {"model": "gpt-4o-mini", "retires_at": "2027-04-14"},
        ],
    }, {"credential": "offline", "provider": "openai", "error": "http_401"}]

    def test_collect_keeps_models_and_ignores_failed_credentials(self):
        notices = retirements.collect(self.DISCOVERED)
        self.assertEqual([notice["model"] for notice in notices], ["gpt-4o", "gpt-4o-mini"])
        self.assertEqual(notices[0]["source"], "openai")

    def test_absorb_is_idempotent_and_keeps_the_first_sighting(self):
        with tempfile.TemporaryDirectory() as home_str:
            home = Path(home_str)
            first = retirements.absorb(home, self.DISCOVERED, now="2026-12-01T00:00:00+00:00")
            self.assertEqual(first, {"recorded": 2, "added": 2, "tracked": 2})
            retirements.absorb(home, self.DISCOVERED, now="2026-12-02T00:00:00+00:00")
            ledger = retirements.load_ledger(home / retirements.LEDGER_FILE)
            self.assertEqual(ledger["models"]["gpt-4o"]["first_seen"], "2026-12-01T00:00:00+00:00")
            self.assertEqual(ledger["models"]["gpt-4o"]["last_seen"], "2026-12-02T00:00:00+00:00")
            self.assertEqual(ledger["models"]["gpt-4o"]["retires_at"], "2027-01-14")

    def test_a_moved_date_and_a_retired_stage_replace_the_old_value(self):
        entries = {}
        now = "2026-12-01T00:00:00+00:00"
        retirements.merge(entries, [{"model": "m", "retires_at": "2026-12-20"}], now)
        retirements.merge(entries, [{"model": "m", "retires_at": "2027-02-01"}], now)
        self.assertEqual(entries["m"]["retires_at"], "2027-02-01")
        # A healthy stage never clears a notice that is already recorded.
        retirements.merge(entries, [{"model": "m", "stage": "active"}], now)
        self.assertNotIn("stage", entries["m"])

    def test_a_declaration_can_retire_immediately_or_on_a_date(self):
        with tempfile.TemporaryDirectory() as home_str:
            home = Path(home_str)
            write(home, retirements.DECLARED_FILE, {"models": [
                {"model": "gpt-4.1", "retires_at": "2027-04-14", "replacement": "gpt-5.1",
                 "source": "https://example.test/retirements"},
                {"model": "legacy-chat", "retired": True},
            ]})
            self.assertEqual(retirements.retired_now(home, date(2026, 12, 1)),
                             {"legacy-chat"})
            self.assertEqual(retirements.retired_now(home, date(2027, 5, 1)),
                             {"legacy-chat", "gpt-4.1"})
            scheduled = retirements.report(home, date(2026, 12, 1))["scheduled"]
            self.assertEqual(scheduled[0]["days_left"], 134)
            self.assertEqual(scheduled[0]["replacement"], "gpt-5.1")
            self.assertFalse(scheduled[0]["notice_due"])

    def test_a_malformed_declaration_is_an_error_not_a_silent_skip(self):
        with tempfile.TemporaryDirectory() as home_str:
            home = Path(home_str)
            write(home, retirements.DECLARED_FILE, {"models": [{"retires_at": "2027-01-01"}]})
            with self.assertRaisesRegex(ValueError, "needs model"):
                retirements.load_declared(home / retirements.DECLARED_FILE)
            write(home, retirements.DECLARED_FILE, {"models": [{"model": "m"}]})
            with self.assertRaisesRegex(ValueError, "needs retires_at or stage"):
                retirements.load_declared(home / retirements.DECLARED_FILE)

    def test_the_legacy_undated_list_still_retires_immediately(self):
        with tempfile.TemporaryDirectory() as home_str:
            home = Path(home_str)
            write(home, retirements.LEGACY_FILE, ["retired-model"])
            self.assertIn("retired-model", retirements.retired_now(home, date(2026, 1, 1)))

    def test_an_expired_notice_reaches_every_registration_path(self):
        with tempfile.TemporaryDirectory() as home_str:
            home = Path(home_str)
            write(home, retirements.LEDGER_FILE, {"models": {"old-model": {
                "model": "old-model", "retires_at": "2026-11-01", "source": "openai",
            }}})
            self.assertIn("old-model", retirements.retired_now(home, date(2026, 12, 1)))
            self.assertIn("old-model", extra_catalogs.retired_names(home))

    def test_report_buckets_by_what_the_operator_has_to_do(self):
        with tempfile.TemporaryDirectory() as home_str:
            home = Path(home_str)
            write(home, retirements.LEDGER_FILE, {"models": {
                "gone": {"model": "gone", "retires_at": "2026-11-20"},
                "soon": {"model": "soon", "retires_at": "2026-12-20"},
                "later": {"model": "later", "retires_at": "2027-06-01"},
                "soft": {"model": "soft", "stage": "deprecated"},
                "healthy": {"model": "healthy", "stage": "active"},
            }})
            report = retirements.report(home, date(2026, 12, 1), lead_days=30)
            self.assertEqual([item["model"] for item in report["expired"]], ["gone"])
            self.assertEqual([item["model"] for item in report["notice_due"]], ["soon"])
            self.assertEqual([item["model"] for item in report["scheduled"]], ["soon", "later"])
            self.assertEqual([item["model"] for item in report["deprecated"]], ["soft"])


class ReplacementSuggestionTest(unittest.TestCase):
    ROWS = [
        {
            "model_name": "auto",
            "litellm_params": {"complexity_router_config": {
                "tiers": {"SIMPLE": ["gpt-6.1-sol"]}}},
            "model_info": {},
        },
        {"model_name": "gpt-5", "litellm_params": {"litellm_credential_name": "openai"},
         "model_info": {"mode": "chat"}},
        {"model_name": "gpt-6.1-sol", "litellm_params": {"litellm_credential_name": "openai"},
         "model_info": {"mode": "chat"}},
        {"model_name": "gpt-5.1", "litellm_params": {"litellm_credential_name": "openai"},
         "model_info": {"mode": "chat"}},
        {"model_name": "claude-haiku-5-5", "litellm_params": {"litellm_credential_name": "anthropic"},
         "model_info": {"mode": "chat"}},
        {"model_name": "gpt-image-2", "litellm_params": {"litellm_credential_name": "openai"},
         "model_info": {"mode": "image_generation"}},
    ]

    def test_a_registered_provider_successor_is_marked(self):
        report = {"scheduled": [{"model": "o3", "replacement": "gpt-6.1-sol"}],
                  "expired": []}
        retirements.attach_replacements(report, self.ROWS, {"o3"})
        self.assertTrue(report["scheduled"][0]["replacement_registered"])

    def test_without_a_provider_successor_the_newest_same_credential_model_is_suggested(self):
        report = {"scheduled": [{"model": "gpt-5"}], "expired": []}
        retirements.attach_replacements(report, self.ROWS, {"gpt-5"})
        suggestion = report["scheduled"][0]["suggested_replacement"]
        self.assertEqual(suggestion["model"], "gpt-6.1-sol")
        self.assertEqual(suggestion["reason"], "same_credential")

    def test_a_retired_candidate_is_skipped(self):
        report = {"scheduled": [{"model": "gpt-5"}], "expired": []}
        retirements.attach_replacements(report, self.ROWS, {"gpt-5", "gpt-6.1-sol"})
        self.assertEqual(
            report["scheduled"][0]["suggested_replacement"]["model"], "gpt-5.1"
        )

    def test_an_unmatched_mode_yields_no_suggestion(self):
        rows = self.ROWS + [{
            "model_name": "text-embedding-3-large",
            "litellm_params": {}, "model_info": {"mode": "embedding"},
        }]
        report = {"scheduled": [{"model": "text-embedding-3-large"}], "expired": []}
        retirements.attach_replacements(report, rows, {"text-embedding-3-large"})
        self.assertNotIn("suggested_replacement", report["scheduled"][0])


class EnforcementTest(unittest.TestCase):
    ROWS = [
        {
            "model_name": "old-model",
            "litellm_params": {"model": "openai/old-model", "litellm_credential_name": "cred"},
            "model_info": {"id": "owned-1", "credential_auto_sync": "credential-auto-sync-v1"},
        },
        {
            "model_name": "old-model",
            "litellm_params": {"model": "openai/old-model-unrelated"},
            "model_info": {"id": "manual-1"},
        },
        {
            "model_name": "live-model",
            "litellm_params": {"model": "openai/live-model"},
            "model_info": {"id": "owned-2", "credential_auto_sync": "credential-auto-sync-v1"},
        },
    ]

    def test_only_auto_registered_deployments_of_a_retired_model_are_deleted(self):
        client = FakeClient()
        result = retirements.retire_expired(client, self.ROWS, {"old-model"}, apply=True)
        self.assertEqual([item["deployment"] for item in result["retired"]], ["owned-1"])
        self.assertEqual([item["deployment"] for item in result["manual_retained"]], ["manual-1"])
        self.assertEqual([(path, body) for path, body in client.calls],
                         [("/model/delete", {"id": "owned-1"})])

    def test_a_preview_writes_nothing(self):
        client = FakeClient()
        result = retirements.retire_expired(client, self.ROWS, {"old-model"})
        self.assertEqual(result["retired"][0]["action"], "would_delete")
        self.assertEqual(client.calls, [])

    def test_a_failed_delete_is_reported(self):
        class Refusing(FakeClient):
            def post(self, path, body=None, timeout=None):
                self.calls.append((path, body))
                return {"error_status": 500}

        result = retirements.retire_expired(Refusing(), self.ROWS, {"old-model"}, apply=True)
        self.assertEqual(result["retired"], [])
        self.assertEqual(result["failed"][0]["detail"], "error_500")

    def test_sync_writes_the_report_and_returns_the_expired_names(self):
        with tempfile.TemporaryDirectory() as home_str:
            home = Path(home_str)
            write(home, retirements.LEDGER_FILE, {"models": {
                "old-model": {"model": "old-model", "retires_at": "2026-11-01"},
            }})
            result = retirements.sync(
                FakeClient(), self.ROWS, home, apply=True, today=date(2026, 12, 1)
            )
            self.assertEqual(result["retired"][0]["model"], "old-model")
            self.assertEqual(result["retired_models"], ["old-model"])
            self.assertTrue((home / retirements.REPORT_FILE).exists())


if __name__ == "__main__":
    unittest.main()
