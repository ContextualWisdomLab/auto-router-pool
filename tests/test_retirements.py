import json
import tempfile
import unittest
from unittest import mock
from datetime import date
from pathlib import Path
from typing import ClassVar

from auto_router_pool import extra_catalogs, retirements


class FakeClient:
    def __init__(self, aliases=None):
        self.calls = []
        self.aliases = dict(aliases or {})

    def get(self, path, timeout=None):
        return {"current_values": {"model_group_alias": dict(self.aliases)}}

    def post(self, path, body=None, timeout=None) -> dict:
        self.calls.append((path, body))
        if path == "/config/update":
            assert body is not None
            self.aliases = body["router_settings"]["model_group_alias"]
        return {"ok": True}


def write(home: Path, name: str, payload) -> None:
    (home / name).write_text(json.dumps(payload))


class NoticeParsingTest(unittest.TestCase):
    def test_litellm_catalogue_deprecation_is_recorded_without_retirement(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            payload = {
                "openai/model-a": {
                    "litellm_provider": "openai",
                    "deprecation_date": "2027-02-01",
                    "deprecation_source": "https://provider.example/lifecycle",
                },
                "bad-date": {"deprecation_date": "not-a-date"},
            }
            report = retirements.litellm_catalog_notices(
                home, fetcher=lambda _: payload, now=100,
            )
            self.assertEqual(report["catalog_models"], 2)
            self.assertEqual(report["deprecation_notices"], 1)
            notices = report.get("notices") or []
            self.assertEqual(len(notices), 1)
            notice = notices[0]
            self.assertEqual(notice["deprecated_at"], "2027-02-01")
            self.assertEqual(notice["source_url"], "https://provider.example/lifecycle")
            self.assertNotIn("retires_at", notice)
            self.assertEqual(retirements.retired_now(home, date(2026, 12, 14)), set())
            retirements.absorb(home, [{"provider": "litellm", "notices": notices}],
                               trusted_source=retirements.LITELLM_CATALOG_URL)
            lifecycle = retirements.report(home, date(2026, 12, 14))
            self.assertEqual(lifecycle["deprecated"][0]["deprecated_at"], "2027-02-01")
            self.assertEqual(lifecycle["deprecated"][0]["source_url"],
                             "https://provider.example/lifecycle")

    def test_catalogue_source_requires_tls_default_port_and_provider(self):
        item = {"notices": [{"model": "m", "retires_at": "2027-01-01"}]}
        self.assertEqual(retirements.collect([{**item, "provider": "openai", "api_base": "http://api.openai.com/v1"}]), [])
        self.assertEqual(retirements.collect([{**item, "provider": "openai", "api_base": "https://api.openai.com:8443/v1"}]), [])
        self.assertEqual(retirements.collect([{**item, "api_base": "https://evil.example/v1"}]), [])

    def test_catalogue_source_accepts_scoped_azure_and_google_alias(self):
        azure = {"provider": "azure", "api_base": "https://contoso.openai.azure.com/v1",
                 "notices": [{"model": "m", "retires_at": "2027-01-01"}]}
        google = {"provider": "google_ai_studio", "api_base": "https://generativelanguage.googleapis.com/v1",
                  "notices": [{"model": "g", "retires_at": "2027-01-01"}]}
        self.assertEqual(retirements.collect([azure])[0]["source"], "azure")
        self.assertEqual(retirements.collect([google])[0]["source"], "gemini")
        lookalike = {**azure, "api_base": "https://contoso.openai.azure.com.example/v1"}
        self.assertEqual(retirements.collect([lookalike]), [])

    def test_litellm_requires_pinned_source_authority(self):
        record = {"provider": "litellm", "api_base": "https://evil.example/v1",
                  "notices": [{"model": "m", "retires_at": "2027-01-01"}]}
        self.assertEqual(retirements.collect([record]), [])
        self.assertEqual(retirements.collect([record], trusted_source=retirements.LITELLM_CATALOG_URL)[0]["source"], "litellm")

    def test_litellm_catalogue_rejects_cross_authority_redirect_without_caching(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            handler = retirements._PinnedRedirectHandler()
            request = retirements.urllib.request.Request(retirements.LITELLM_CATALOG_URL)
            with self.assertRaisesRegex(ValueError, "another authority"):
                handler.redirect_request(
                    request, mock.Mock(), 302, "Found", mock.Mock(),
                    "https://attacker.example/catalog.json",
                )
            # Explicit :0 must never coerce to default :443, while explicit :443 matches omitted port.
            self.assertTrue(
                retirements._same_authority(
                    "https://raw.githubusercontent.com/a.json",
                    "https://raw.githubusercontent.com:443/b.json",
                )
            )
            self.assertFalse(
                retirements._same_authority(
                    "https://raw.githubusercontent.com/a.json",
                    "https://raw.githubusercontent.com:0/b.json",
                )
            )
            with mock.patch.object(retirements.urllib.request, "build_opener") as build:
                opener = build.return_value
                opener.open.side_effect = ValueError("redirect rejected")
                report = retirements.litellm_catalog_notices(home, now=100)
            self.assertIn("error", report)
            self.assertFalse((home / retirements.LITELLM_CATALOG_CACHE).exists())

    def test_blank_provider_canonical_openai_notice_reaches_retirement_ledger(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            discovered = [{
                "api_base": "https://api.openai.com/v1",
                "notices": [{"model": "gpt-retired", "retires_at": "2026-01-01"}],
            }]
            result = retirements.absorb(home, discovered, now="2025-12-01T00:00:00+00:00")
            self.assertEqual(result["recorded"], 1)
            self.assertIn("gpt-retired", retirements.retired_now(home, date(2026, 2, 1)))

    def test_litellm_catalogue_empty_response_is_an_error(self):
        with tempfile.TemporaryDirectory() as directory:
            report = retirements.litellm_catalog_notices(
                Path(directory), fetcher=lambda _: {}, now=100,
            )
            self.assertIn("error", report)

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
    DISCOVERED: ClassVar[list] = [{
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
    ROWS: ClassVar[list] = [
        {
            "model_name": "auto",
            "litellm_params": {"complexity_router_config": {
                "tiers": {"SIMPLE": ["gpt-6.1-sol"]}}},
            "model_info": {},
        },
        {"model_name": "gpt-5", "litellm_params": {"litellm_credential_name": "openai"},
         "model_info": {"id": "g5", "mode": "chat"}},
        {"model_name": "gpt-6.1-sol", "litellm_params": {"litellm_credential_name": "openai"},
         "model_info": {"id": "g61", "mode": "chat"}},
        {"model_name": "gpt-5.1", "litellm_params": {"litellm_credential_name": "openai"},
         "model_info": {"id": "g51", "mode": "chat"}},
        {"model_name": "claude-haiku-5-5", "litellm_params": {"litellm_credential_name": "anthropic"},
         "model_info": {"id": "ch55", "mode": "chat"}},
        {"model_name": "gpt-image-2", "litellm_params": {"litellm_credential_name": "openai"},
         "model_info": {"id": "img2", "mode": "image_generation"}},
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

    def test_an_alias_row_is_not_a_candidate_but_its_target_is(self):
        # LiteLLM repeats the target deployment under the alias name. Only the
        # name the deployment declares for itself is a real group.
        rows = [
            {"model_name": "gpt-5.6-sol",
             "litellm_params": {"model": "openai/gpt-5.6-sol"},
             "model_info": {"id": "shared", "key": "gpt-5.6-sol", "mode": "chat"}},
            {"model_name": "gpt-4-legacy",
             "litellm_params": {"model": "openai/gpt-5.6-sol"},
             "model_info": {"id": "shared", "key": "gpt-5.6-sol", "mode": "chat"}},
        ]
        modes, _, _, _, alive = retirements._registered_index(rows)
        self.assertIn("gpt-5.6-sol", modes)
        self.assertIn("gpt-5.6-sol", alive)
        self.assertNotIn("gpt-4-legacy", modes)

    def test_a_fully_blocked_group_is_not_a_replacement(self):
        rows = self.ROWS + [{
            "model_name": "gpt-6.2-sol",
            "litellm_params": {"litellm_credential_name": "openai"},
            "model_info": {"id": "g62", "mode": "chat", "blocked": True},
        }]
        report = {"scheduled": [{"model": "gpt-5"}], "expired": []}
        retirements.attach_replacements(report, rows, {"gpt-5"})
        self.assertNotEqual(
            report["scheduled"][0]["suggested_replacement"]["model"], "gpt-6.2-sol"
        )

    def test_a_blocked_provider_successor_is_not_marked_registered(self):
        rows = [{
            "model_name": "gpt-5.6-sol",
            "litellm_params": {"litellm_credential_name": "openai"},
            "model_info": {"id": "b", "mode": "chat", "blocked": True},
        }]
        report = {"scheduled": [{"model": "o3", "replacement": "gpt-5.6-sol"}],
                  "expired": []}
        retirements.attach_replacements(report, rows, {"o3"})
        self.assertFalse(report["scheduled"][0]["replacement_registered"])

    def test_an_unmatched_mode_yields_no_suggestion(self):
        rows = self.ROWS + [{
            "model_name": "text-embedding-3-large",
            "litellm_params": {}, "model_info": {"id": "emb3", "mode": "embedding"},
        }]
        report = {"scheduled": [{"model": "text-embedding-3-large"}], "expired": []}
        retirements.attach_replacements(report, rows, {"text-embedding-3-large"})
        self.assertNotIn("suggested_replacement", report["scheduled"][0])


class RedirectTest(unittest.TestCase):
    @staticmethod
    def row(name, identifier, mode="chat", **info):
        return {"model_name": name, "litellm_params": {"model": f"openai/{name}"},
                "model_info": {"id": identifier, "mode": mode, **info}}

    def expired(self, model, replacement=None, suggestion=None):
        record = {"model": model}
        if replacement:
            record.update(replacement=replacement, replacement_registered=True)
        if suggestion:
            record["suggested_replacement"] = {"model": suggestion,
                                               "reason": "same_credential"}
        return record

    def test_an_expired_group_is_aliased_to_its_successor(self):
        rows = [self.row("gpt-4", "1"), self.row("gpt-5.6-sol", "2")]
        plan = retirements.redirect_plan(
            {"expired": [self.expired("gpt-4", "gpt-5.6-sol")]},
            rows, {"gpt-4"}, removed_ids={"1"}, existing={},
        )
        self.assertEqual(plan["aliases"], {"gpt-4": "gpt-5.6-sol"})
        self.assertEqual(plan["actions"][0]["action"], "would_alias")

    def test_a_surviving_manual_route_wins_over_the_alias(self):
        rows = [self.row("gpt-4", "1"), self.row("gpt-5.6-sol", "2")]
        plan = retirements.redirect_plan(
            {"expired": [self.expired("gpt-4", "gpt-5.6-sol")]},
            rows, {"gpt-4"}, removed_ids=set(), existing={},
        )
        self.assertEqual(plan["aliases"], {})

    def test_an_already_deleted_group_is_aliased_by_its_provider_successor(self):
        rows = [self.row("gpt-5.6-sol", "2")]
        plan = retirements.redirect_plan(
            {"expired": [self.expired("gpt-4", "gpt-5.6-sol")]},
            rows, {"gpt-4"}, removed_ids=set(), existing={},
        )
        self.assertEqual(plan["aliases"], {"gpt-4": "gpt-5.6-sol"})

    def test_a_never_registered_name_is_not_aliased_on_a_guess(self):
        rows = [self.row("gpt-6-luna", "2")]
        plan = retirements.redirect_plan(
            {"expired": [self.expired("openai/gpt-5-image", suggestion="gpt-6-luna")]},
            rows, {"openai/gpt-5-image"}, removed_ids=set(), existing={},
        )
        self.assertEqual(plan["aliases"], {})

    def test_the_local_suggestion_is_used_when_the_provider_target_is_absent(self):
        rows = [self.row("o3", "1"), self.row("gpt-6-luna", "2")]
        plan = retirements.redirect_plan(
            {"expired": [self.expired("o3", suggestion="gpt-6-luna")]},
            rows, {"o3"}, removed_ids={"1"}, existing={},
        )
        self.assertEqual(plan["aliases"], {"o3": "gpt-6-luna"})

    def test_a_chain_of_retired_successors_resolves_to_a_live_group(self):
        rows = [self.row("a", "1"), self.row("b", "2"), self.row("c", "3")]
        report = {"expired": [self.expired("a", "b"), self.expired("b", "c")]}
        plan = retirements.redirect_plan(
            report, rows, {"a", "b"}, removed_ids={"1", "2"}, existing={},
        )
        self.assertEqual(plan["aliases"], {"a": "c", "b": "c"})

    def test_a_chain_never_aliases_onto_a_contract_the_source_did_not_serve(self):
        # b's own successor was recorded against b, not a: a multi-hop target
        # must still honour a's output, tools, context and reasoning contract,
        # and a source with no remaining row cannot show compatibility at all.
        tools = {"tool_calling": {"status": "supported", "verified": True}}
        cases = {
            "output": ([self.row("a", "1"), self.row("b", "2"),
                        self.row("c", "3", mode="image_generation")]),
            "tools": ([self.row("a", "1", **tools), self.row("b", "2", **tools),
                       self.row("c", "3")]),
            "context": ([self.row("a", "1", max_input_tokens=400000),
                         self.row("b", "2", max_input_tokens=400000),
                         self.row("c", "3", max_input_tokens=8192)]),
            "reasoning": ([self.row("a", "1", supports_reasoning=True),
                           self.row("b", "2", supports_reasoning=True),
                           self.row("c", "3", supports_reasoning=False)]),
            "advertised_tools": ([self.row("a", "1", supports_function_calling=True),
                                  self.row("b", "2", supports_function_calling=True),
                                  self.row("c", "3")]),
            "no_source_evidence": ([self.row("b", "2"), self.row("c", "3")]),
        }
        report = {"expired": [self.expired("a", "b"), self.expired("b", "c")]}
        for label, rows in cases.items():
            with self.subTest(contract=label):
                plan = retirements.redirect_plan(
                    report, rows, {"a", "b"}, removed_ids={"1", "2"}, existing={},
                )
                self.assertNotIn("a", plan["aliases"])
                self.assertIn({"from": "a", "action": "no_replacement"}, plan["actions"])

    def test_a_chain_whose_target_honours_the_source_contract_is_kept(self):
        tools = {"tool_calling": {"status": "supported", "verified": True}}
        rows = [
            self.row("a", "1", max_input_tokens=200000, supports_reasoning=True, **tools),
            self.row("b", "2", max_input_tokens=200000, supports_reasoning=True, **tools),
            self.row("c", "3", max_input_tokens=400000, supports_reasoning=True, **tools),
        ]
        report = {"expired": [self.expired("a", "b"), self.expired("b", "c")]}
        plan = retirements.redirect_plan(
            report, rows, {"a", "b"}, removed_ids={"1", "2"}, existing={},
        )
        self.assertEqual(plan["aliases"], {"a": "c", "b": "c"})

    def test_alias_expansion_does_not_count_as_a_surviving_group(self):
        rows = [self.row("gpt-4", "sol-1"), self.row("gpt-5.6-sol", "sol-1")]
        plan = retirements.redirect_plan(
            {"expired": [self.expired("gpt-4", "gpt-5.6-sol")]},
            rows, {"gpt-4"}, removed_ids=set(), existing={"gpt-4": "gpt-5.6-sol"},
        )
        self.assertEqual(plan["aliases"], {"gpt-4": "gpt-5.6-sol"})
        self.assertEqual(plan["actions"], [])

    def test_an_alias_row_never_deletes_the_successors_deployment(self):
        rows = [
            {"model_name": "gpt-4", "litellm_params": {"model": "openai/gpt-5.6-sol"},
             "model_info": {"id": "sol-1", "auto_pool_catalog": True}},
            {"model_name": "gpt-5.6-sol", "litellm_params": {"model": "openai/gpt-5.6-sol"},
             "model_info": {"id": "sol-1", "auto_pool_catalog": True}},
        ]
        client = FakeClient()
        result = retirements.retire_expired(
            client, rows, {"gpt-4"}, apply=True, aliases={"gpt-4"}
        )
        self.assertEqual(result["retired"], [])
        self.assertEqual(client.calls, [])

    def test_a_saved_decision_is_retried_after_its_deployment_is_gone(self):
        # The deployment was deleted last run and the alias write failed. The
        # replacement mode is no longer readable from the roster.
        rows = [self.row("gpt-6-luna", "2")]
        plan = retirements.redirect_plan(
            {"expired": []}, rows, {"o3"}, removed_ids={"1"}, existing={},
            saved={"o3": "gpt-6-luna"},
        )
        self.assertEqual(plan["aliases"], {"o3": "gpt-6-luna"})
        self.assertEqual(plan["actions"][0]["action"], "would_alias")

    def test_a_saved_chain_is_followed_to_its_end(self):
        # Both hops were recorded before their deployments were deleted, so the
        # records are gone and only the saved decisions remain.
        # b's own saved hop still resolves; a's second hop was chosen for b, and
        # with a's rows gone nothing shows c serves a's contract (ADR 0010).
        rows = [self.row("c", "3")]
        plan = retirements.redirect_plan(
            {"expired": []}, rows, {"a", "b"}, removed_ids={"1", "2"},
            existing={}, saved={"a": "b", "b": "c"},
        )
        self.assertEqual(plan["aliases"], {"b": "c"})
        self.assertIn({"from": "a", "action": "no_replacement"}, plan["actions"])

    def test_a_saved_chain_resolves_while_the_source_rows_show_compatibility(self):
        # The tick that deletes a still reads its rows: the chain is judged
        # against them, and a compatible end is aliased.
        rows = [self.row("a", "1"), self.row("b", "2"), self.row("c", "3")]
        plan = retirements.redirect_plan(
            {"expired": []}, rows, {"a", "b"}, removed_ids={"1", "2"},
            existing={}, saved={"a": "b", "b": "c"},
        )
        self.assertEqual(plan["aliases"], {"a": "c", "b": "c"})

    def test_a_saved_target_that_is_now_blocked_is_not_aliased(self):
        rows = [{"model_name": "gpt-6-luna",
                 "litellm_params": {"model": "openai/gpt-6-luna"},
                 "model_info": {"id": "2", "mode": "chat", "blocked": True}}]
        plan = retirements.redirect_plan(
            {"expired": []}, rows, {"o3"}, removed_ids={"1"}, existing={},
            saved={"o3": "gpt-6-luna"},
        )
        self.assertEqual(plan["aliases"], {})
        self.assertEqual(plan["actions"][0]["action"], "no_replacement")

    def test_a_manual_route_sharing_an_alias_row_id_is_kept(self):
        # The alias expansion row shares the deployment id, but the manual
        # deployment is still a live route, so no alias may replace it.
        rows = [self.row("old-model", "X"), self.row("legacy-old", "X"),
                self.row("target", "2")]
        plan = retirements.redirect_plan(
            {"expired": []}, rows, {"old-model"}, removed_ids=set(),
            existing={"legacy-old": "target"}, saved={"old-model": "target"},
        )
        self.assertNotIn("old-model", plan["aliases"])

    def test_a_stale_alias_is_cleared(self):
        rows = [self.row("gpt-6-luna", "2")]
        plan = retirements.redirect_plan(
            {"expired": []}, rows, {"gpt-4"}, removed_ids=set(),
            existing={"gpt-4": "removed-model"},
        )
        self.assertEqual(plan["aliases"], {})
        self.assertEqual(plan["actions"][0]["action"], "would_clear")

    def test_an_unreadable_alias_map_blocks_the_write(self):
        class Unreadable:
            def get(self, path, timeout=None):
                return {"error_status": 503}
        self.assertIsNone(retirements.current_aliases(Unreadable()))

    def test_apply_writes_the_map_and_confirms_the_readback(self):
        class Proxy:
            def __init__(self):
                self.aliases = {}
                self.posts = []
            def get(self, path, timeout=None):
                return {"current_values": {"model_group_alias": dict(self.aliases)}}
            def post(self, path, body, timeout=None):
                self.posts.append((path, body))
                self.aliases = body["router_settings"]["model_group_alias"]
                return {"ok": True}
        proxy = Proxy()
        actions = [{"from": "gpt-4", "to": "gpt-5.6-sol", "action": "would_alias"}]
        retirements.apply_redirects(
            proxy, {"gpt-4": "gpt-5.6-sol"}, actions, apply=True
        )
        self.assertEqual(proxy.posts[0][0], "/config/update")
        self.assertEqual(actions[0]["action"], "aliased")


class DerivedAliasTest(unittest.TestCase):
    def test_a_redirect_is_identified_from_the_registry(self):
        # The alias map was unreadable, but the shared deployment id still says
        # one of these names is a redirect; the target declares itself.
        rows = [
            {"model_name": "gpt-5.6-sol",
             "litellm_params": {"model": "openai/gpt-5.6-sol"},
             "model_info": {"id": "shared", "key": "gpt-5.6-sol"}},
            {"model_name": "gpt-4-legacy",
             "litellm_params": {"model": "openai/gpt-5.6-sol"},
             "model_info": {"id": "shared", "key": "gpt-5.6-sol"}},
        ]
        self.assertEqual(retirements.derived_aliases(rows), {"gpt-4-legacy": ""})

    def test_unique_deployments_are_not_aliases(self):
        rows = [{"model_name": "solo", "litellm_params": {},
                 "model_info": {"id": "one"}}]
        self.assertEqual(retirements.derived_aliases(rows), {})


class EnforcementTest(unittest.TestCase):
    ROWS: ClassVar[list] = [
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

    def test_another_tools_sync_marker_is_not_ownership(self):
        rows = [{
            "model_name": "old-model",
            "litellm_params": {"model": "openai/old-model"},
            "model_info": {"id": "other-1", "inventory_sync": "v1"},
        }]
        client = FakeClient()
        result = retirements.retire_expired(client, rows, {"old-model"}, apply=True)
        self.assertEqual(result["retired"], [])
        self.assertEqual([i["deployment"] for i in result["manual_retained"]], ["other-1"])
        self.assertEqual(client.calls, [])

    def test_an_alias_row_does_not_hide_the_successors_own_deployment(self):
        rows = [
            {"model_name": "gpt-4", "litellm_params": {"model": "openai/gpt-5.6-sol"},
             "model_info": {"id": "sol-1", "auto_pool_catalog": "auto_pool_catalog"}},
            {"model_name": "gpt-5.6-sol", "litellm_params": {"model": "openai/gpt-5.6-sol"},
             "model_info": {"id": "sol-1", "auto_pool_catalog": "auto_pool_catalog"}},
        ]
        client = FakeClient()
        result = retirements.retire_expired(
            client, rows, {"gpt-5.6-sol"}, apply=True, aliases={"gpt-4"}
        )
        self.assertEqual([i["deployment"] for i in result["retired"]], ["sol-1"])
        self.assertEqual(client.calls, [("/model/delete", {"id": "sol-1"})])

    def test_a_group_a_router_tier_still_names_is_kept(self):
        rows = [
            {
                "model_name": "old-model",
                "litellm_params": {"model": "openai/old-model"},
                "model_info": {
                    "id": "owned-1",
                    "credential_auto_sync": "credential-auto-sync-v1",
                },
            },
            {
                "model_name": "auto",
                "litellm_params": {"complexity_router_config": {
                    "tiers": {"medium": ["old-model"]},
                }},
                "model_info": {},
            },
        ]
        client = FakeClient()
        result = retirements.retire_expired(client, rows, {"old-model"}, apply=True)
        self.assertEqual(result["retired"], [])
        self.assertEqual(result["retained"][0]["detail"], "router_tier_reference")
        self.assertEqual(client.calls, [])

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

    def test_a_failed_alias_write_keeps_its_decision_for_the_next_run(self):
        class AliasFailing(FakeClient):
            def post(self, path, body=None, timeout=None):
                self.calls.append((path, body))
                if path == "/config/update":
                    return {"error_status": 500}
                return {"ok": True}

        with tempfile.TemporaryDirectory() as home_str:
            home = Path(home_str)
            write(home, retirements.LEDGER_FILE, {"models": {
                "old-model": {"model": "old-model", "retires_at": "2026-11-01"},
            }})
            retirements.sync(
                AliasFailing(), self.ROWS, home, apply=True,
                today=date(2026, 12, 1),
            )
            saved = json.loads((home / retirements.REPLACEMENT_FILE).read_text())
            self.assertEqual(saved, {"old-model": "live-model"})

            # Next run: the deployment is gone, so nothing on the roster can
            # still say what old-model was. The saved decision has to carry it.
            rows = [row for row in self.ROWS if row["model_name"] != "old-model"]
            result = retirements.sync(
                FakeClient(), rows, home, apply=True, today=date(2026, 12, 1)
            )
            self.assertEqual(
                next(item for item in result["redirects"]
                 if item.get("to") == "live-model")["action"],
                "aliased",
            )
            saved = json.loads((home / retirements.REPLACEMENT_FILE).read_text())
            self.assertEqual(saved, {})

    def test_a_pending_chain_resolves_past_the_hop_written_this_run(self):
        # ``a`` still has a manual deployment, so its alias stays pending. Its
        # saved ``a -> b`` must not outlive ``b -> c`` as a dead middle hop: the
        # decision is re-recorded against the final live target.
        rows = [
            {"model_name": "a", "litellm_params": {"model": "openai/a"},
             "model_info": {"id": "m1"}},
            {"model_name": "b", "litellm_params": {"model": "openai/b"},
             "model_info": {"id": "o2",
                            "credential_auto_sync": "credential-auto-sync-v1"}},
            {"model_name": "c", "litellm_params": {"model": "openai/c"},
             "model_info": {"id": "o3"}},
        ]
        with tempfile.TemporaryDirectory() as home_str:
            home = Path(home_str)
            write(home, retirements.LEDGER_FILE, {"models": {
                "a": {"model": "a", "retires_at": "2026-11-01"},
                "b": {"model": "b", "retires_at": "2026-11-01"},
            }})
            write(home, retirements.REPLACEMENT_FILE, {"a": "b", "b": "c"})
            retirements.sync(
                FakeClient(), rows, home, apply=True, today=date(2026, 12, 1)
            )
            saved = json.loads((home / retirements.REPLACEMENT_FILE).read_text())
            self.assertEqual(saved, {"a": "c"})

    def test_a_pending_chain_keeps_every_hop_it_still_resolves_through(self):
        # ``a`` has a manual deployment, so its alias stays pending while
        # ``b -> c`` and ``c -> d`` are written this run. The saved decision has
        # to lead to the live end of the chain, not to a hop whose deployment is
        # already gone.
        rows = [
            {"model_name": name, "litellm_params": {"model": f"openai/{name}"},
             "model_info": {"id": identifier}}
            for name, identifier in (
                ("a", "m1"),
                ("b", "o2"),
                ("c", "o3"),
                ("d", "o4"),
            )
        ]
        for row in rows[1:]:
            row["model_info"]["credential_auto_sync"] = "credential-auto-sync-v1"
        with tempfile.TemporaryDirectory() as home_str:
            home = Path(home_str)
            write(home, retirements.LEDGER_FILE, {"models": {
                name: {"model": name, "retires_at": "2026-11-01"}
                for name in ("a", "b", "c")
            }})
            write(home, retirements.REPLACEMENT_FILE,
                  {"a": "b", "b": "c", "c": "d"})
            retirements.sync(
                FakeClient(), rows, home, apply=True, today=date(2026, 12, 1)
            )
            saved = json.loads((home / retirements.REPLACEMENT_FILE).read_text())
            # Every hop the pending chain still needs is kept and the chain is
            # collapsed onto the live target, so ``a`` reaches ``d``.
            self.assertEqual(saved, {"a": "d"})


class RetirementReplacementsTest(unittest.TestCase):
    def test_replacement_requires_expired_name_and_an_eligible_target(self):
        for name in ("", "  old  "):
            for registered in (False, True):
                for local in ("", "  local  "):
                    with self.subTest(name=name, registered=registered, local=local):
                        record = {"model": name, "replacement": "  next  ",
                                  "replacement_registered": registered,
                                  "suggested_replacement": {"model": local}}
                        target = "next" if registered else local.strip()
                        expected = {name.strip(): target} if name.strip() and target else {}
                        self.assertEqual(retirements.retirement_replacements(
                            {"expired": [record]}), expected)

    def test_provider_replacement_wins(self):
        report = {"expired": [
            {"model": "gpt-4o", "replacement": "gpt-5.1", "replacement_registered": True},
        ]}
        self.assertEqual(
            retirements.retirement_replacements(report),
            {"gpt-4o": "gpt-5.1"},
        )

    def test_local_suggestion_is_fallback(self):
        report = {"expired": [
            {"model": "gpt-5", "suggested_replacement": {"model": "gpt-6.1-sol"}},
        ]}
        self.assertEqual(
            retirements.retirement_replacements(report),
            {"gpt-5": "gpt-6.1-sol"},
        )

    def test_no_replacement_is_omitted(self):
        report = {"expired": [{"model": "orphan-model"}]}
        self.assertEqual(retirements.retirement_replacements(report), {})

    def test_scheduled_not_expired_is_ignored(self):
        report = {"scheduled": [
            {"model": "soon", "replacement": "later"},
        ]}
        self.assertEqual(retirements.retirement_replacements(report), {})


if __name__ == "__main__":
    unittest.main()
