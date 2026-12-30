from copy import deepcopy
import io
import json
import os
import time
import unittest
from collections import Counter
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import ClassVar
from unittest import mock

from auto_router_pool import assign, cli, client, maintenance, psychometrics


class FakeClient:
    def __init__(self, ids):
        self.ids = ids

    def get(self, path):
        return {"data": [{"id": name} for name in self.ids]}


IDS = [
    "brand-2-sol", "brand-2-astra", "brand-1.5-terra", "brand-luna",
    "vendor/brand-2-sol", "other-model",
]


class DiscoverTest(unittest.TestCase):
    def test_no_filter_returns_every_direct_id(self):
        found = cli.discover(FakeClient(IDS))
        self.assertNotIn("vendor/brand-2-sol", found)
        self.assertEqual(len(found), 5)

    def test_aliases_are_not_discovered_as_candidates(self):
        client = FakeClient(["gpt-4.1", "gpt-4.1-alias"])
        found = cli.discover(
            client, aliases={"gpt-4.1-alias": "gpt-4.1"},
        )
        self.assertEqual(found, ["gpt-4.1"])

    def test_prefix(self):
        self.assertEqual(
            cli.discover(FakeClient(IDS), "brand-2"),
            ["brand-2-astra", "brand-2-sol"],
        )

    def test_suffixes(self):
        self.assertEqual(
            cli.discover(FakeClient(IDS), suffixes=("sol", "astra")),
            ["brand-2-astra", "brand-2-sol"],
        )

    def test_prefix_and_suffixes_intersect(self):
        self.assertEqual(
            cli.discover(FakeClient(IDS), "brand-2", ("astra",)),
            ["brand-2-astra"],
        )


def info_row(name, blocked=False):
    return {"model_name": name, "model_info": {"blocked": blocked}}


class ExcludedModelsTest(unittest.TestCase):
    def test_removed_group_is_kept_when_a_sibling_deployment_survives(self):
        rows = [info_row("model-a"), info_row("model-b")]
        excluded = {"model-a", "model-removed"}
        names = cli.filter_excluded_models(
            ("model-a", "model-b", "model-removed"), excluded, rows
        )
        self.assertEqual(names, ["model-a", "model-b"])

    def test_removed_group_without_a_registry_row_is_excluded(self):
        rows = [info_row("model-a")]
        excluded = {"model-removed"}
        names = cli.filter_excluded_models(
            ("model-a", "model-removed"), excluded, rows
        )
        self.assertEqual(names, ["model-a"])

    def test_retired_group_is_excluded_even_when_registry_row_remains(self):
        rows = [info_row("model-a"), info_row("retired")]
        names = cli.filter_excluded_models(
            ("model-a", "retired"), set(), rows, retired={"retired"},
        )
        self.assertEqual(names, ["model-a"])

    def test_property_all_retired_candidates_are_removed(self):
        # Property over every subset of the candidate names.
        names = ("model-a", "model-b", "model-c")
        rows = [info_row(name) for name in names]
        for mask in range(1 << len(names)):
            retired = {name for bit, name in enumerate(names) if mask & (1 << bit)}
            kept = cli.filter_excluded_models(names, set(), rows, retired=retired)
            self.assertEqual(set(kept), set(names) - retired)


class CatalogueTest(unittest.TestCase):
    ROWS = [info_row("brand-2-sol"), info_row("brand-2-astra")] + [
        {"model_name": name, "model_info": {},
         "litellm_params": {"complexity_router_config": {"tiers": {}}}}
        for name in ("auto", "auto-security", "auto-strix")
    ] + [info_row("__advisor_fable"), info_row("vendor/brand-2-sol")]

    def test_rows_are_a_catalogue_without_a_proxy(self):
        self.assertEqual(
            cli.catalogue(self.ROWS), ["brand-2-astra", "brand-2-sol"]
        )

    def test_routers_and_internal_groups_are_excluded(self):
        found = cli.catalogue([
            {"model_name": name, "litellm_params": {
                "model": "auto_router/complexity_router"}, "model_info": {}}
            for name in ("auto", "auto-classify")
        ] + [info_row("__advisor_fable"), info_row("model-a")])
        self.assertEqual(found, ["model-a"])

    def test_router_rows_are_not_candidates(self):
        advisor = {"model_name": "auto-advisor", "model_info": {},
                   "litellm_params": {"complexity_router_config": {"tiers": {}}}}
        self.assertEqual(cli.catalogue([advisor, info_row("model-a")]), ["model-a"])

    def test_a_model_group_alias_is_a_redirect_not_a_candidate(self):
        rows = self.ROWS + [info_row("gpt-4")]
        self.assertEqual(
            cli.catalogue(rows, aliases={"gpt-4": "brand-2-sol"}),
            ["brand-2-astra", "brand-2-sol"],
        )

    def test_filters_apply_to_both_sources(self):
        self.assertEqual(cli.catalogue(self.ROWS, "brand-2", ("astra",)),
                         ["brand-2-astra"])
        self.assertEqual(cli.discover(FakeClient(["auto", "brand-2-sol"]), suffixes=("sol",)),
                         ["brand-2-sol"])


class ActiveExcludedModelsTest(unittest.TestCase):
    def test_removed_group_is_kept_when_a_sibling_deployment_is_live(self):
        rows = [
            {"model_name": "shared", "model_info": {"id": "dep-2"}},
            {"model_name": "other", "model_info": {"id": "dep-3"}},
        ]
        self.assertEqual(
            cli.active_excluded_models(rows, removed={"shared", "gone"}),
            {"gone"},
        )


class ExplorationTest(unittest.TestCase):
    @staticmethod
    def chat(name):
        return {
            "model_name": name,
            "litellm_params": {"model": "openrouter/" + name},
            "model_info": {"mode": "chat", "max_input_tokens": 200000},
        }

    def test_an_unreachable_free_route_does_not_take_the_slot(self):
        # The live plan filled the slot with a withdrawn free route and a
        # stealth listing whose upstream answered 403; the tier then carried a
        # model no request could reach. Reachability is the same evidence a
        # measured member needs.
        rows = [self.chat("flint-latest"), self.chat("ergo-1.0:free"),
                self.chat("tinsel-alpha"), self.chat("k-exaone_v2.5")]
        found = cli.exploration_groups(
            names=["k-exaone_v2.5", "flint-latest", "ergo-1.0:free",
                   "tinsel-alpha"],
            candidates={"k-exaone_v2.5"},
            reachable={"k-exaone_v2.5", "flint-latest"},
            stealth={"tinsel-alpha"},
            free={"flint-latest", "ergo-1.0:free", "tinsel-alpha"},
            rows=rows,
        )
        self.assertEqual(found, ["flint-latest"])

    def test_a_measured_candidate_never_needs_the_slot(self):
        rows = [self.chat("flint-latest")]
        found = cli.exploration_groups(
            names=["flint-latest"], candidates={"flint-latest"},
            reachable={"flint-latest"}, stealth=set(),
            free={"flint-latest"}, rows=rows,
        )
        self.assertEqual(found, [])


class SettingsTest(unittest.TestCase):
    def test_home_honours_environment(self):
        with mock.patch.dict(os.environ, {"AUTO_POOL_HOME": "/tmp/arp"}):
            self.assertEqual(cli.default_home(), Path("/tmp/arp"))

    def test_csv_ignores_blank_entries(self):
        self.assertEqual(cli.csv(" a, ,b "), ("a", "b"))
        self.assertEqual(cli.csv(""), ())
        self.assertEqual(cli.csv(None), ())

    def test_missing_credentials_exit_nonzero(self):
        args = cli.parse_args(["--home", "/tmp/arp-test", "--env-file", "/dev/null"])
        with mock.patch.dict(os.environ, {"LITELLM_MASTER_KEY": "", "CPAPI_API_KEY": ""}):
            self.assertEqual(cli.run(args), 1)

    def test_catalogue_proxy_key_is_optional(self):
        settings = cli.Settings(key="sk-litellm")
        self.assertEqual(cli.required_env(settings), [])
        self.assertEqual(cli.required_env(cli.Settings(key="")), ["LITELLM_MASTER_KEY"])


class MaintenanceTest(unittest.TestCase):
    def test_health_report_prints_the_error_report_before_failing(self):
        """A torn episode file must not hide the collected health summary."""
        with TemporaryDirectory() as home:
            client = mock.Mock()
            client.get.side_effect = lambda path: {"data": []} if path == "/model/info" else {}
            settings = cli.Settings(home=Path(home), key="test")
            (Path(home) / "cliproxy-rate-limit-episodes-v2.json").write_text("not-json")
            with mock.patch.object(cli.Settings, "from_env", return_value=settings), \
                    mock.patch.object(cli, "Client", return_value=client), \
                    redirect_stdout(io.StringIO()) as out:
                self.assertEqual(cli.run(cli.parse_args(["--health-report"])), 1)
            result = json.loads(out.getvalue())
            self.assertFalse(result["cliproxy_rate_limit"]["state_readable"])
            self.assertEqual(result["cliproxy_rate_limit"]["state_error"], "state_read_failed")
            self.assertIn("health", result)

    def test_health_report_keeps_the_maintenance_rate_limit_measurement(self):
        """--maintenance --health-report prints the probed report, not the stored one."""
        with TemporaryDirectory() as home:
            client = mock.Mock()
            client.get.side_effect = lambda path: {"data": []} if path == "/model/info" else {}
            settings = cli.Settings(home=Path(home), key="test")
            (Path(home) / "cliproxy-rate-limit-episodes-v2.json").write_text("not-json")
            measured = {"stuck": [], "cleared": [{"deployment": "d1"}], "state_saved": None}
            with mock.patch.object(cli.Settings, "from_env", return_value=settings), \
                    mock.patch.object(cli, "Client", return_value=client), \
                    mock.patch.object(cli, "cliproxy_rate_limit_report", return_value=measured), \
                    redirect_stdout(io.StringIO()) as out:
                code = cli.run(cli.parse_args(["--maintenance", "--health-report"]))
            result = json.loads(out.getvalue())
            self.assertEqual(result["cliproxy_rate_limit"], measured)
            # The torn file still fails the run after the report is printed.
            self.assertEqual(code, 1)

    def test_price_lookup_uses_repaired_upstream_only_after_successful_patch(self):
        for status in ({}, {"error_status": 503}):
            with self.subTest(status=status), TemporaryDirectory() as home:
                model = "example/known"
                stale = [{
                    "model_name": "alias",
                    "litellm_params": {"model": model + "-high"},
                    "model_info": {"id": "dep"},
                }]
                fresh = [{**stale[0], "litellm_params": {"model": model}}]
                client = mock.Mock()
                client.get.side_effect = [{"data": stale}, {"data": fresh}]
                client.patch.return_value = status
                settings = cli.Settings(home=Path(home), key="test")
                catalog = settings.home / "litellm-model-prices-main.json"
                catalog.write_text(json.dumps({model: {"input_cost_per_token": 0.001}}))
                with mock.patch.object(cli.Settings, "from_env", return_value=settings), \
                        mock.patch.object(cli, "Client", return_value=client), \
                        redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(cli.run(cli.parse_args(["--maintenance", "--apply"])), 0)
                result = json.loads(out.getvalue())
                if status:
                    self.assertEqual(result["effort_suffix"][0]["action"], "failed")
                    self.assertEqual(result["price_sync"], [])
                    self.assertEqual(client.get.call_count, 1)
                else:
                    self.assertEqual(result["effort_suffix"][0]["action"], "updated")
                    self.assertEqual(result["price_sync"][0]["price_key"], model)
                    self.assertEqual(client.get.call_count, 2)


class AuditModeTest(unittest.TestCase):
    def _run(self, argv):
        rows = [{"model_name": "alpha",
                 "model_info": {"id": "dep-a", "mode": "chat"}}]
        receipt = {"totals": {"accounted": True}}
        with TemporaryDirectory() as home:
            settings = cli.Settings(home=Path(home), key="test")
            with mock.patch.object(cli.Settings, "from_env", return_value=settings), \
                    mock.patch.object(cli, "Client", return_value=mock.Mock()), \
                    mock.patch.object(cli, "models", return_value=rows) as models, \
                    mock.patch.object(cli.retirements, "current_aliases",
                                      return_value={"alias-name"}), \
                    mock.patch("auto_router_pool.audit.run",
                               return_value=receipt) as audit_run, \
                    mock.patch.object(cli, "prompt_cache_drop_pass") as upkeep, \
                    redirect_stdout(io.StringIO()) as out:
                code = cli.run(cli.parse_args(argv))
        return code, json.loads(out.getvalue()), models, audit_run, upkeep, rows

    def test_audit_alone_reads_rows_and_aliases_and_exits(self):
        code, result, models, audit_run, upkeep, rows = self._run(["--audit"])
        self.assertEqual(code, 0)
        self.assertEqual(result, {"audit": {"totals": {"accounted": True}}})
        models.assert_called_once()
        audit_run.assert_called_once()
        self.assertEqual(audit_run.call_args.args[0], rows)
        self.assertEqual(audit_run.call_args.kwargs["aliases"], {"alias-name"})
        upkeep.assert_not_called()

    def test_audit_combined_with_upkeep_is_an_explicit_error(self):
        # Both flags are terminal modes; the upkeep dispatch must not
        # silently swallow the audit and exit 0.
        for flag in ("--maintenance", "--sync-catalogs", "--health-report"):
            with self.subTest(flag=flag):
                code, result, models, audit_run, upkeep, _ = self._run(
                    ["--audit", flag])
                self.assertEqual(code, 1)
                self.assertEqual(result["error"], "audit_conflicts_with_upkeep")
                models.assert_not_called()
                audit_run.assert_not_called()
                upkeep.assert_not_called()

    def test_audit_conflict_with_apply_writes_nothing(self):
        # --audit --maintenance --apply is rejected, so the rejection must
        # come before the recovery replay and the response-guard
        # registration an --apply run performs first: a refused run
        # changes no state.
        with TemporaryDirectory() as home:
            home = Path(home)
            receipt = home / "auto-pool-apply-recovery.json"
            receipt.write_text("{}")
            settings = cli.Settings(home=home, key="test")
            with mock.patch.object(cli.Settings, "from_env",
                                   return_value=settings), \
                    mock.patch.object(cli, "Client",
                                      return_value=mock.Mock()), \
                    mock.patch.object(cli, "apply_changes") as replay, \
                    mock.patch.object(
                        cli.response_guard, "ensure_response_guard") as guard, \
                    mock.patch.object(cli, "models") as models, \
                    redirect_stdout(io.StringIO()) as out:
                code = cli.run(cli.parse_args(
                    ["--audit", "--maintenance", "--apply"]))
            result = json.loads(out.getvalue())
            self.assertEqual(code, 1)
            self.assertEqual(result["error"], "audit_conflicts_with_upkeep")
            replay.assert_not_called()
            guard.assert_not_called()
            models.assert_not_called()
            self.assertEqual(receipt.read_text(), "{}")
            self.assertFalse((home / "auto-pool-fallback-pending").exists())


class CooldownCapOnlyCliTest(unittest.TestCase):
    def run_cli(self, argv):
        with TemporaryDirectory() as home:
            client = mock.Mock()
            client.get.side_effect = (
                lambda path: {"data": []} if path == "/model/info" else {}
            )
            settings = cli.Settings(home=Path(home), key="test")
            with mock.patch.object(cli.Settings, "from_env", return_value=settings), \
                    mock.patch.object(cli, "Client", return_value=client), \
                    mock.patch.object(cli, "repair_cooldowns", return_value={}) as repair, \
                    mock.patch.object(cli, "exempt_router_cooldowns", return_value={}) as exempt, \
                    redirect_stdout(io.StringIO()) as out:
                code = cli.run(cli.parse_args(argv))
            return code, json.loads(out.getvalue()), repair, exempt

    def test_cap_only_without_repair_is_an_explicit_error(self):
        # --cooldown-cap-only only modifies --repair-cooldowns. Alone it
        # must not fall through to a full refresh or exit 0 doing nothing.
        code, result, repair, exempt = self.run_cli(["--cooldown-cap-only"])
        self.assertEqual(code, 1)
        self.assertEqual(
            result["error"], "cooldown_cap_only_requires_repair_cooldowns"
        )
        repair.assert_not_called()
        exempt.assert_not_called()

    def test_cap_only_repair_skips_router_exemption(self):
        # The five-minute cap-only pass caps TTLs; pinning routers open
        # patches model_info and belongs to the full repair pass.
        code, result, repair, exempt = self.run_cli(
            ["--repair-cooldowns", "--cooldown-cap-only"]
        )
        self.assertEqual(code, 0)
        self.assertEqual(repair.call_args.kwargs["cap_only"], True)
        exempt.assert_not_called()
        self.assertEqual(
            result["router_cooldowns"], {"skipped": "cooldown_cap_only"}
        )

    def test_full_repair_still_exempts_routers(self):
        code, result, repair, exempt = self.run_cli(["--repair-cooldowns"])
        self.assertEqual(code, 0)
        self.assertEqual(repair.call_args.kwargs["cap_only"], False)
        exempt.assert_called_once()
        self.assertEqual(result["router_cooldowns"], {})


class RetirementModeTest(unittest.TestCase):
    def test_the_mode_deletes_only_auto_registered_rows_past_their_date(self):
        with TemporaryDirectory() as home:
            home = Path(home)
            (home / "model-retirements.json").write_text(json.dumps({"models": {
                "old-model": {"model": "old-model", "retires_at": "2020-01-01"},
            }}))
            client = mock.Mock()
            client.get.return_value = {"data": [
                {
                    "model_name": "old-model",
                    "litellm_params": {"model": "openai/old-model"},
                    "model_info": {
                        "id": "dep-1",
                        "credential_auto_sync": "credential-auto-sync-v1",
                    },
                },
                {
                    "model_name": "old-model",
                    "litellm_params": {"model": "openai/old-model"},
                    "model_info": {"id": "manual-1"},
                },
            ]}
            client.post.return_value = {}
            settings = cli.Settings(home=home, key="test")
            with mock.patch.object(cli.Settings, "from_env", return_value=settings), \
                    mock.patch.object(cli, "Client", return_value=client), \
                    redirect_stdout(io.StringIO()) as out:
                self.assertEqual(cli.run(cli.parse_args(["--retirements", "--apply"])), 0)
            result = json.loads(out.getvalue())["retirements"]
            self.assertEqual([item["deployment"] for item in result["retired"]], ["dep-1"])
            self.assertEqual(
                [item["deployment"] for item in result["manual_retained"]], ["manual-1"]
            )
            client.post.assert_called_once_with("/model/delete", {"id": "dep-1"})

    def test_an_unreadable_ledger_stops_the_run(self):
        with TemporaryDirectory() as home:
            home = Path(home)
            (home / "model-retirements.json").write_text("{not json")
            client = mock.Mock()
            client.get.return_value = {"data": []}
            settings = cli.Settings(home=home, key="test")
            with mock.patch.object(cli.Settings, "from_env", return_value=settings), \
                    mock.patch.object(cli, "Client", return_value=client), \
                    redirect_stdout(io.StringIO()) as out:
                self.assertEqual(cli.run(cli.parse_args(["--apply"])), 1)
            self.assertEqual(
                json.loads(out.getvalue())["error"], "retirements_unreadable"
            )


class SelectedModelsTest(unittest.TestCase):
    def test_collects_models_from_every_managed_router(self):
        rows = [
            {"model_name": "auto", "model_info": {},
             "litellm_params": {"complexity_router_config": {
                 "tiers": {"SIMPLE": ["budget"], "COMPLEX": ["primary", "premium"]}}}},
            {"model_name": "auto-security", "model_info": {},
             "litellm_params": {"complexity_router_config": {
                 "tiers": {"MEDIUM": ["primary"]}}}},
            info_row("plain-model"),
        ]
        self.assertEqual(cli.selected_models(rows), ["budget", "premium", "primary"])

    def test_operator_router_label_is_not_filtered_as_a_model(self):
        rows = [{
            "model_name": "my-controller", "model_info": {},
            "litellm_params": {"complexity_router_config": {
                "tiers": {"SIMPLE": ["budget"], "COMPLEX": ["primary"]}}},
        }, info_row("plain-model")]
        self.assertEqual(cli.selected_models(rows), ["budget", "primary"])
        # All registry-derived names, not a hardcoded tuple, are excluded from
        # model availability, so a custom label does not get probed as a model.
        self.assertNotIn("my-controller", cli.catalogue(rows))

    def test_aliases_are_not_probe_targets(self):
        rows = [
            {"model_name": "auto", "model_info": {},
             "litellm_params": {"complexity_router_config": {
                 "tiers": {"COMPLEX": ["primary", "gpt-4"]}}}},
        ]
        self.assertEqual(cli.selected_models(rows), ["gpt-4", "primary"])
        self.assertEqual(cli.selected_models(rows, {"gpt-4": "primary"}), ["primary"])


class WatchProbeTest(unittest.TestCase):
    def test_a_not_chat_verdict_is_not_a_catalogue_change(self):
        verdicts = {
            "ok": (True, "ok"),
            "embed": (False, "not_chat"),
            "down": (False, "unavailable_429"),
        }
        with mock.patch.object(cli, "probe", side_effect=lambda _c, name: verdicts[name]):
            self.assertEqual(cli.unavailable_chat(None, list(verdicts)), ["down"])

    def test_a_model_serving_traffic_is_not_replanned_away(self):
        # A failed probe while the group is answering real requests is the probe
        # losing a race, not a reason to move live traffic to another role.
        with mock.patch.object(cli, "probe", return_value=(False, "unavailable_429")):
            self.assertEqual(
                cli.unavailable_chat(None, ["busy", "idle"], in_use={"busy"}), ["idle"]
            )
            self.assertEqual(
                cli.unavailable_chat(None, ["busy", "idle"], in_use=None), []
            )


class StubClient:
    def __init__(self, result):
        self.result = result

    def post(self, *args, **kwargs):
        return self.result


class ProbeTest(unittest.TestCase):
    def test_a_probe_explicitly_bypasses_the_response_cache(self):
        seen = {}

        class Capture:
            def post(self, path, body, timeout=None):
                seen.update(body)
                return {"model": "m"}

        self.assertEqual(client.probe_with_usage(Capture(), "m")[0], True)
        self.assertEqual(seen["cache"], {"no-cache": True, "no-store": True})

    def test_cooldown_is_unavailable(self):
        self.assertEqual(client.probe(StubClient({"error_status": 429}), "gpt-6.2-sol"),
                         (False, "unavailable_429"))

    def test_rejected_model_is_unavailable(self):
        self.assertEqual(client.probe(StubClient({"error_status": 400}), "m"),
                         (False, "unavailable_400"))

    def test_a_provider_saying_not_a_chat_model_is_its_own_verdict(self):
        # LM Studio and oMLX answer this instead of a bare 400 when the group is
        # registered in the wrong mode: nothing is broken, the registration is.
        result = {
            "error_status": 400,
            "error_body": {"error": {
                "message": "Model 'embeddinggemma-2@8bit' is not an LLM / chat model",
            }},
        }
        self.assertEqual(client.probe(StubClient(result), "embeddinggemma"),
                         (False, "not_chat"))

    def test_a_model_that_says_it_serves_another_route_is_not_chat(self):
        result = {
            "error_status": 400,
            "error_body": {"error": {
                "message": "This model does not serve chat. POST /v1/audio/transcriptions",
            }},
        }
        self.assertEqual(client.probe(StubClient(result), "transcribe"),
                         (False, "not_chat"))

    def test_a_generic_400_is_still_an_unavailable_status(self):
        result = {"error_status": 400,
                  "error_body": {"error": {"message": "bad request: missing messages"}}}
        self.assertEqual(client.probe(StubClient(result), "m"), (False, "unavailable_400"))

    def test_fallback_answer_is_not_availability(self):
        self.assertEqual(
            client.probe(StubClient({"model": "gemini-3.8-flash"}), "gpt-6.1-sol"),
            (False, "fallback_gemini-3.8-flash"),
        )

    def test_model_answering_itself_is_ok(self):
        self.assertEqual(client.probe(StubClient({"model": "grok-4.7"}), "grok-4.7"),
                         (True, "ok"))

    def test_timeout_is_a_status_not_a_crash(self):
        with mock.patch("urllib.request.urlopen", side_effect=TimeoutError()):
            result = client.Client("http://127.0.0.1:4000", "k").get("/model/info")
        self.assertEqual(result["error_status"], "unreachable")


class UsageTest(unittest.TestCase):
    def test_a_zero_cost_usage_is_free(self):
        self.assertIs(client.usage_free({
            "cost": 0.0,
            "cost_details": {"upstream_inference_cost": 0},
        }), True)

    def test_a_positive_cost_is_paid(self):
        self.assertIs(client.usage_free({"cost": 0.0001}), False)

    def test_a_free_route_answers_without_a_cost(self):
        # NIM and exaone are free: nothing to bill, so no cost field.
        self.assertIs(client.usage_free({"prompt_tokens": 7}), True)

    def test_byok_is_not_a_free_tier(self):
        self.assertIs(client.usage_free({"cost": 0.0, "is_byok": True}), False)

    def test_a_string_cost_is_still_read(self):
        self.assertIs(client.usage_free({"cost": "0.0"}), True)
        self.assertIs(client.usage_free({"cost": "0.001"}), False)

    def test_probe_keeps_the_usage_observation(self):
        result = {"model": "m", "usage": {"cost": 0.0, "total_tokens": 10}}
        self.assertEqual(
            client.probe_with_usage(StubClient(result), "m"),
            (True, "ok", {"free": True, "cost": 0.0, "price": 0.0}),
        )

    def test_a_free_route_is_priced_at_zero_without_a_cost_field(self):
        # NIM and exaone are free: the gateway has nothing to bill, so the
        # answer carries no cost and the call costs zero.
        result = {"model": "m", "usage": {"total_tokens": 19, "prompt_tokens": 18}}
        self.assertEqual(
            client.probe_with_usage(StubClient(result), "m"),
            (True, "ok", {"free": True, "cost": None, "price": 0.0}),
        )

    def test_the_measured_price_is_the_billed_cost_per_token(self):
        usage = {"cost": 0.0004, "total_tokens": 20, "prompt_tokens": 16}
        self.assertEqual(client.measured_price(usage), 0.00002)


class MeasuredPricingTest(unittest.TestCase):
    def row(self, name, info=None):
        return {"model_name": name, "model_info": info or {}}

    def test_a_measured_zero_cost_probe_makes_a_group_free(self):
        pricing = cli.measured_pricing(
            [self.row("a")], {"a": {"free": True, "price": 0.0}}, {}
        )
        self.assertIn("a", pricing["free"])
        self.assertEqual(pricing["measured"]["a"], 0.0)

    def test_a_measured_positive_cost_vetoes_a_declaration(self):
        pricing = cli.measured_pricing(
            [self.row("a", {"is_free": True})],
            {"a": {"free": False, "price": 1e-6}},
            {},
        )
        self.assertNotIn("a", pricing["free"])

    def test_a_declaration_fills_a_group_the_probe_could_not_bill(self):
        pricing = cli.measured_pricing(
            [self.row("a", {"is_free": True})], {}, {}
        )
        self.assertIn("a", pricing["free"])

    def test_a_model_scored_through_another_is_reported_as_such(self):
        pricing = cli.measured_pricing([], {}, {"alias": "base", "own": "own"})
        self.assertEqual(pricing["scored_via"], {"alias"})


class MicroTest(unittest.TestCase):
    def row(self, name):
        return {"model_name": name, "model_info": {"max_input_tokens": 400000}}

    def test_probe_failure_is_dropped(self):
        micro, reasons = cli.usable_micro(
            StubClient({"error_status": 429}), [self.row("micro")], {}, ["micro"]
        )
        self.assertEqual(micro, [])
        self.assertEqual(reasons, {"micro": "unavailable_429"})

    def test_candidate_is_not_probed_again(self):
        class NoProbe:
            def post(self, *args, **kwargs):
                raise AssertionError("a candidate micro model was probed again")

        micro, reasons = cli.usable_micro(
            NoProbe(), [self.row("micro")], {"micro": {}}, ["micro"]
        )
        self.assertEqual(micro, ["micro"])
        self.assertEqual(reasons, {})

    def test_a_retired_micro_is_dropped_even_when_it_answers(self):
        micro, reasons = cli.usable_micro(
            StubClient({}), [self.row("old-micro")], {}, ["old-micro"],
            retired={"old-micro"},
        )
        self.assertEqual(micro, [])
        self.assertEqual(reasons, {"old-micro": "retired"})

    def test_unregistered_micro_is_dropped(self):
        micro, reasons = cli.usable_micro(StubClient({}), [], {}, ["ghost"])
        self.assertEqual(micro, [])
        self.assertEqual(reasons, {"ghost": "unregistered"})


class DeploymentClient:
    def __init__(self, health_states, block_result=None):
        self.health_states = {key: list(value) for key, value in health_states.items()}
        self.block_result = block_result or {"blocked": True}
        self.blocks = []
        self.calls = {}

    def get(self, path, timeout=None):
        if "spend/logs" in path:
            return {"data": []}
        model_id = path.split("model_id=", 1)[1]
        index = self.calls.get(model_id, 0)
        self.calls[model_id] = index + 1
        state = self.health_states[model_id][index]
        if state == "rate_limited":
            # LiteLLM scopes by ?model_id= and leaves the field out of endpoints.
            return {"error_status": 429, "error_body": {"unhealthy_endpoints": [
                {"error": "429 rate limit exceeded"}
            ]}}
        if state == "ok":
            return {"healthy_endpoints": [{"model_id": model_id}]}
        if state == "unhealthy":
            return {"healthy_endpoints": [], "unhealthy_endpoints": [
                {"error": "503 high demand"}
            ]}
        if state == "budget":
            return {"error_status": 503, "error_body": {"unhealthy_endpoints": [{
                "error": "litellm.BadRequestError: Budget has been exceeded! "
                         "Current cost: 500.009, Max budget: 500.0",
            }]}}
        return {"error_status": 500}

    def post(self, path, body, timeout=None):
        self.blocks.append((path, body))
        return self.block_result


def deployment_row(name, model_id, blocked=False):
    return {"model_name": name, "model_info": {"id": model_id, "blocked": blocked}}


class DeploymentHealthTest(unittest.TestCase):
    def test_health_report_in_a_429_body_is_read(self):
        client_ = DeploymentClient({"m": ["rate_limited"]})
        self.assertEqual(client.deployment_health(client_, "m"), "rate_limited")

    def test_healthy_endpoint_is_ok(self):
        client_ = DeploymentClient({"m": ["ok"]})
        self.assertEqual(client.deployment_health(client_, "m"), "ok")

    def test_plain_429_without_a_report_is_rate_limited(self):
        class Plain:
            def get(self, path, timeout=None):
                return {"error_status": 429}
        self.assertEqual(client.deployment_health(Plain(), "m"), "rate_limited")

    def test_non_429_endpoint_error_is_not_flakiness(self):
        client_ = DeploymentClient({"m": ["unhealthy"]})
        self.assertEqual(client.deployment_health(client_, "m"), "unhealthy")

    def test_budget_error_is_its_own_state(self):
        client_ = DeploymentClient({"m": ["budget"]})
        self.assertEqual(client.deployment_health(client_, "m"), "budget_exceeded")

    def test_plain_422_budget_body_is_budget_exceeded(self):
        class Plain:
            def get(self, path, timeout=None):
                return {"error_status": 422, "error_body": {"error": {"message": (
                    "Budget has been exceeded! Current cost: 500.009, "
                    "Max budget: 500.0")}}}
        self.assertEqual(client.deployment_health(Plain(), "m"), "budget_exceeded")

    def test_a_model_name_holding_budget_words_is_not_a_budget(self):
        class Plain:
            def get(self, path, timeout=None):
                return {"error_status": 429, "error_body": {"error": {
                    "message": "Rate limit exceeded", "model": "budget-chat",
                }}}
        self.assertEqual(client.deployment_health(Plain(), "m"), "rate_limited")

    def test_a_429_naming_a_budget_group_does_not_retire_the_credential(self):
        # "Rate limit exceeded for model budget-chat" holds both budget words.
        # It is a temporary 429, so it must not block every deployment on the
        # credential the way a spent budget does.
        class Plain:
            def get(self, path, timeout=None):
                return {"error_status": 429, "error_body": {"error": {
                    "message": "Rate limit exceeded for model budget-chat",
                }}}
        self.assertEqual(client.deployment_health(Plain(), "m"), "rate_limited")

    def test_a_429_that_really_spent_the_budget_is_still_a_budget(self):
        class Plain:
            def get(self, path, timeout=None):
                return {"error_status": 429, "error_body": {"error": {
                    "message": "Budget has been exceeded! Max budget: 500.0",
                }}}
        self.assertEqual(client.deployment_health(Plain(), "m"), "budget_exceeded")

    def test_a_spent_budget_beats_its_usage_limit_wording(self):
        # "usage limit reached" is how LiteLLM words a spent key budget; reading
        # it as a temporary limit would leave the exhausted credential serving.
        class Plain:
            def get(self, path, timeout=None):
                return {"error_status": 429, "error_body": {"error": {
                    "message": "Budget has been exceeded! usage limit reached",
                }}}
        self.assertEqual(client.deployment_health(Plain(), "m"), "budget_exceeded")

    def test_endpoint_429_naming_a_budget_group_is_a_rate_limit(self):
        # The health report reaches the same verdict as an HTTP 429: a group
        # whose name holds both budget words is not evidence the budget is spent.
        class Plain:
            def get(self, path, timeout=None):
                return {"error_status": 429, "error_body": {"unhealthy_endpoints": [{
                    "error": "Rate limit exceeded for model budget-chat"}]}}
        self.assertEqual(client.deployment_health(Plain(), "m"), "rate_limited")

    def test_a_bare_429_in_an_endpoint_report_is_still_a_rate_limit(self):
        # The status is direct evidence even when the snippet is only the code.
        class Plain:
            def get(self, path, timeout=None):
                return {"error_status": 429, "error_body": {"unhealthy_endpoints": [
                    {"error": "429"}]}}
        self.assertEqual(client.deployment_health(Plain(), "m"), "rate_limited")

    def test_an_endpoint_budget_error_with_a_cost_holding_429_is_a_budget(self):
        class Plain:
            def get(self, path, timeout=None):
                return {"error_status": 429, "error_body": {"unhealthy_endpoints": [{
                    "error": "Budget has been exceeded! Current cost: 4.429"}]}}
        self.assertEqual(client.deployment_health(Plain(), "m"), "budget_exceeded")

    def test_a_cost_containing_429_is_not_a_rate_limit(self):
        # LiteLLM renders ``Current cost: 4.429``; the digits are not a status.
        class Plain:
            def get(self, path, timeout=None):
                return {"error_status": 429, "error_body": {"error": {
                    "message": "Budget has been exceeded! Current cost: 4.429, "
                               "Max budget: 4.0",
                }}}
        self.assertEqual(client.deployment_health(Plain(), "m"), "budget_exceeded")

    def test_plain_422_shape_error_is_not_a_dead_endpoint(self):
        class Plain:
            def get(self, path, timeout=None):
                return {"error_status": 422,
                        "error_body": {"error": {"message": "missing required field"}}}
        self.assertEqual(client.deployment_health(Plain(), "m"), "unknown")


class BudgetSignalTest(unittest.TestCase):
    def test_litellm_budget_messages_are_recognised(self):
        for text in (
            "Budget has been exceeded! Current cost: 500, Max budget: 500",
            "ExceededBudget: crossed spend within a budget",
            "budget_exceeded",
        ):
            self.assertTrue(client.budget_exceeded(text), text)

    def test_hosted_vllm_too_many_requests_is_rate_limited(self):
        self.assertTrue(
            client.rate_limited(
                "Hosted_vllmException: Too Many Requests", numeric=False
            )
        )

    def test_other_failures_are_not_budget(self):
        for text in (
            "insufficient_credits: no available platform credits",
            "429 rate limit exceeded",
            "budget model not found",
        ):
            self.assertFalse(client.budget_exceeded(text), text)

    def test_openrouter_402_is_classified_as_credits_exhausted(self):
        class OpenRouter402:
            def get(self, path, timeout=None):
                return {
                    "error_status": 503,
                    "error_body": {
                        "healthy_endpoints": [],
                        "unhealthy_endpoints": [{
                            "error": (
                                'litellm.APIError: OpenrouterException - '
                                '{"error":{"message":"Insufficient credits.",'
                                '"code":402,"metadata":{"limit_source":"openrouter_credits"}}}'
                            )
                        }],
                    },
                }

        self.assertEqual(client.deployment_health(OpenRouter402(), "m"), "credits_exhausted")

    def test_subscription_required_is_classified_as_credits_exhausted(self):
        class MistralSub402:
            def get(self, path, timeout=None):
                return {
                    "error_status": 503,
                    "error_body": {
                        "healthy_endpoints": [],
                        "unhealthy_endpoints": [{
                            "error": (
                                "litellm.APIError: APIError: OpenAIException - "
                                "You need a subscription to access this API."
                            )
                        }],
                    },
                }

        self.assertEqual(client.deployment_health(MistralSub402(), "m"), "credits_exhausted")


class TriageTest(unittest.TestCase):
    def test_blocks_only_the_intermittent_deployment(self):
        rows = [deployment_row("m", "a"), deployment_row("m", "b")]
        client_ = DeploymentClient({"a": ["ok", "rate_limited", "ok"],
                                    "b": ["ok", "ok", "ok"]})
        blocked, note = cli.triage_deployments(client_, rows, "m", apply=True)
        self.assertEqual(blocked, ["a"])
        self.assertEqual(note, "blocked")
        self.assertTrue(rows[0]["model_info"]["blocked"])
        self.assertFalse(rows[1]["model_info"]["blocked"])
        self.assertEqual(client_.blocks, [("/model/block", {"model_id": "a"})])

    def test_preview_reports_without_writing(self):
        rows = [deployment_row("m", "a"), deployment_row("m", "b")]
        client_ = DeploymentClient({"a": ["ok", "rate_limited", "ok"],
                                    "b": ["ok", "ok", "ok"]})
        blocked, note = cli.triage_deployments(client_, rows, "m", apply=False)
        self.assertEqual((blocked, note), (["a"], "would_block"))
        self.assertEqual(client_.blocks, [])
        self.assertFalse(rows[0]["model_info"]["blocked"])

    def test_single_deployment_is_never_blocked(self):
        rows = [deployment_row("m", "a")]
        client_ = DeploymentClient({"a": ["ok", "rate_limited", "ok"]})
        self.assertEqual(cli.triage_deployments(client_, rows, "m", apply=True),
                         ([], "single_deployment"))
        self.assertEqual(client_.blocks, [])

    def test_a_group_serving_traffic_is_not_triaged(self):
        rows = [deployment_row("m", "a"), deployment_row("m", "b")]
        client_ = DeploymentClient({"a": ["ok", "rate_limited", "ok"],
                                    "b": ["ok", "ok", "ok"]})
        self.assertEqual(
            cli.triage_deployments(client_, rows, "m", apply=True, in_use={"m"}),
            ([], "in_use"),
        )
        self.assertEqual(client_.blocks, [])

    def test_unknown_traffic_is_treated_as_possibly_in_use(self):
        rows = [deployment_row("m", "a"), deployment_row("m", "b")]
        client_ = DeploymentClient({"a": ["ok", "rate_limited", "ok"],
                                    "b": ["ok", "ok", "ok"]})
        self.assertEqual(
            cli.triage_deployments(client_, rows, "m", apply=True, in_use=None),
            ([], "in_use_unknown"),
        )

    def test_no_stable_sibling_means_a_group_outage_not_a_bad_deployment(self):
        rows = [deployment_row("m", "a"), deployment_row("m", "b")]
        client_ = DeploymentClient({"a": ["ok", "rate_limited", "ok"],
                                    "b": ["ok", "rate_limited", "ok"]})
        self.assertEqual(
            cli.triage_deployments(client_, rows, "m", apply=True),
            ([], "no_stable_sibling"),
        )
        self.assertEqual(client_.blocks, [])


class RefreshTest(unittest.TestCase):
    def setUp(self):
        contexts = ExitStack()
        self.addCleanup(contexts.close)
        self.aa_get_variants = cli.aa.get_variants
        self.home = Path(contexts.enter_context(TemporaryDirectory()))
        # A routable pool states its operation and carries the tool evidence the
        # capability probe writes; a row with neither is unverified, and the
        # contract withholds every tier rather than assuming chat.
        self.rows = [
            {"model_name": name, "model_info": {
                "id": name, "max_input_tokens": 400000, "mode": "chat",
                "tool_calling": {
                    "status": "supported", "verified": True,
                    "method": "tool_roundtrip",
                },
                "supports_reasoning": True,
            }}
            for name in ("pool-primary", "pool-budget")
        ]
        self.router = {
            "model_name": "auto",
            # A router is pinned open by the cooldown exemption; a pool already in
            # that state writes nothing on a refresh.
            "model_info": {"id": "auto", "max_input_tokens": 400000,
                           **maintenance.ROUTER_COOLDOWN_EXEMPT},
            "litellm_params": {"complexity_router_config": {"tiers": {}}},
        }
        self.rows.append(self.router)
        self.fallbacks = [{"auto": ["old"]}, {"other": ["keep"]}]
        self.fallback_error_at = None
        self.probes = Counter()
        self.patch_count = 0
        self.state_path = self.home / "auto-pool-state.json"
        contexts.enter_context(mock.patch.object(cli.Settings, "from_env",
                                          return_value=cli.Settings(home=self.home, key="test")))
        contexts.enter_context(mock.patch.object(cli, "Client", return_value=self))
        contexts.enter_context(mock.patch.object(cli.aa, "get_variants", side_effect=self.variants))
        # The tick reads cooldown state from Redis and spend logs from
        # PostgreSQL; unit tests must never shell out to live containers, so
        # both are stubbed from the fixture.
        self.cooldown = (set(), True)
        contexts.enter_context(mock.patch.object(
            cli, "cooldown_lookup", side_effect=lambda rows: self.cooldown))
        contexts.enter_context(mock.patch.object(
            cli, "spend_failure_report",
            return_value={"available": False, "rows": []},
        ))
        from auto_router_pool import spend_logs

        contexts.enter_context(mock.patch.object(
            spend_logs, "fetch",
            side_effect=lambda *args, **kwargs: (
                self.get("/spend/logs/v2").get("data", [])
            ),
        ))
        # Quota-history worth reads the same database aggregated by
        # deployment; stubbed unmeasured so no test shells out for it.
        contexts.enter_context(mock.patch.object(
            spend_logs, "spend_between", return_value=None))

    def variants(self, name, *args, **kwargs):
        entry = {"index": 60, "in": 1, "out": 3} if name == "pool-primary" else {
            "index": 30, "in": 0.1, "out": 0.2,
        }
        return {"max": entry}, None

    def get(self, path):
        if path.startswith("/spend/logs/v2"):
            # The pool prices a run from the token mix its own traffic measured,
            # so the fixture is a log with tokens in it: a role's cost is a fact
            # about the workload, not a profile this test could write down.
            return {"data": [
                {
                    "model_group": "pool-primary" if turn % 2 else "pool-budget",
                    "prompt_tokens": 900 + turn,
                    "completion_tokens": 120,
                    "total_tokens": 1020 + turn,
                    "status": "success",
                    "startTime": f"2026-12-01T00:{turn // 8:02d}:{(turn % 8) * 7:02d}Z",
                }
                for turn in range(24)
            ]}
        if path == self.fallback_error_at:
            return {"error_status": 503}
        if path == "/model/info":
            return {"data": self.rows}
        if path == "/credentials":
            return {"credentials": []}
        if path == "/router/settings":
            return {"current_values": {"fallbacks": self.fallbacks}}
        raise AssertionError(path)

    def post(self, path, body, timeout=None):
        if path == "/v1/chat/completions":
            name = body["model"]
            self.probes[name] += 1
            if name.startswith("auto"):
                # A router answers with the deployment that served the call, not
                # with its own name: echoing the router is what the check calls
                # ``router_name_echoed``.
                config = (self.router.get("litellm_params") or {}).get(
                    "complexity_router_config") or {}
                members = sorted({
                    member for entries in (config.get("tiers") or {}).values()
                    for member in (entries or [])
                })
                if members:
                    return {"model": members[0]}
            if name in ("pool-failed", "pool-recovered") and self.probes[name] == 1:
                return {"error_status": 429}
            return {"model": name}
        if path == "/auto_router/validate_complexity_router_config":
            return {"valid": True}
        if path == "/config/update":
            if path == self.fallback_error_at:
                return {"error_status": 503}
            self.fallbacks = body["router_settings"]["fallbacks"]
            return {"ok": True}
        raise AssertionError(path)

    def patch(self, path, body):
        self.assertEqual(path, "/model/auto/update")
        # A deployment patch merges: the gateway keeps the keys it was not sent.
        for key, value in body.items():
            if isinstance(value, dict):
                self.router.setdefault(key, {}).update(value)
            else:
                self.router[key] = value
        self.patch_count += 1

    def test_refresh_passes_verified_tool_evidence_to_the_role_program(self):
        self.rows.append({
            "model_name": "other-unmeasured",
            "model_info": {"id": "other-unmeasured", "mode": "chat",
                           "supports_function_calling": True},
        })
        with mock.patch.object(cli, "roles", wraps=cli.roles) as role_program:
            code, _ = self.refresh()

        self.assertEqual(code, 0)
        self.assertEqual(role_program.call_count, 1)
        options = role_program.call_args.kwargs
        self.assertEqual(options["tools"], {
            "pool-primary": 1.0,
            "pool-budget": 1.0,
            "other-unmeasured": None,
            "auto": None,
        })
        self.assertEqual(options["require_tools"], {
            "premium": True, "primary": True, "runner_up": True,
            "budget": False,
        })

    def test_role_tool_requirements_follow_enforced_contracts(self):
        self.assertEqual(cli.role_tool_requirements(), {
            "premium": True, "primary": True, "runner_up": True,
            "budget": False,
        })

    def test_a_tick_reports_missing_cooldown_evidence(self):
        # Redis unreachable or malformed: the lookup fails open with no ids, and
        # the summary must say so instead of reading as "nothing is cooling".
        self.cooldown = (set(), False)
        code, output = self.refresh("--apply")
        self.assertEqual(code, 0)
        self.assertTrue(output["no_cooldown_evidence"])

    def test_a_tick_with_cooldown_evidence_does_not_report_a_gap(self):
        self.cooldown = (set(), True)
        code, output = self.refresh("--apply")
        self.assertEqual(code, 0)
        self.assertFalse(output["no_cooldown_evidence"])

    def test_an_applied_tick_purges_a_ledgered_route_still_registered(self):
        # SOUL item 3: the upstream withdrew this route (ledgered), yet a row
        # for it is still in /model/info. The tick deletes it before planning,
        # and leaves the healthy pool untouched.
        from auto_router_pool import catalog

        healthy_before = [
            (row.get("model_name"), (row.get("model_info") or {}).get("id"))
            for row in self.rows
        ]
        self.rows.append({
            "model_name": "pool-gone",
            "litellm_params": {"model": "openrouter/vendor/pool-gone"},
            "model_info": {"id": "dead-gone", "max_input_tokens": 400000,
                           "mode": "chat"},
        })
        catalog.record_removed(self.home, ["pool-gone"], "tool_probe_404",
                               routes={"pool-gone": ["openrouter/vendor/pool-gone"]})
        deleted = []
        original = self.post

        def post(path, body, timeout=None):
            if path == "/model/delete":
                deleted.append(body["id"])
                self.rows[:] = [
                    row for row in self.rows
                    if (row.get("model_info") or {}).get("id") != body["id"]
                ]
                return {}
            return original(path, body, timeout=timeout)

        self.post = post
        code, output = self.refresh("--apply")
        self.assertEqual(code, 0)
        self.assertEqual(deleted, ["dead-gone"])
        self.assertEqual(
            [item["deployment"] for item in output["purge_removed"]["removed"]],
            ["dead-gone"],
        )
        self.assertNotIn("pool-gone", output["status"])
        healthy_after = [
            (row.get("model_name"), (row.get("model_info") or {}).get("id"))
            for row in self.rows
        ]
        self.assertEqual(healthy_after, healthy_before)

    def test_a_preview_tick_lists_the_purge_without_deleting(self):
        from auto_router_pool import catalog

        self.rows.append({
            "model_name": "pool-gone",
            "litellm_params": {"model": "openrouter/vendor/pool-gone"},
            "model_info": {"id": "dead-gone", "max_input_tokens": 400000,
                           "mode": "chat"},
        })
        catalog.record_removed(self.home, ["pool-gone"], "tool_probe_404",
                               routes={"pool-gone": ["openrouter/vendor/pool-gone"]})
        code, output = self.refresh()
        self.assertEqual(code, 0)
        self.assertEqual(
            [item["deployment"] for item in output["purge_removed"]["would_remove"]],
            ["dead-gone"],
        )
        self.assertEqual(output["purge_removed"]["removed"], [])

    def test_purge_reread_failure_keeps_healthy_snapshot_minus_deleted(self):
        from auto_router_pool import catalog

        baseline_code, baseline_output = self.refresh()
        self.assertEqual(baseline_code, 0)
        expected_healthy = set(baseline_output["status"])
        self.rows.append({
            "model_name": "pool-gone",
            "litellm_params": {"model": "openrouter/vendor/pool-gone"},
            "model_info": {"id": "dead-gone", "max_input_tokens": 400000,
                           "mode": "chat"},
        })
        catalog.record_removed(
            self.home, ["pool-gone"], "tool_probe_404",
            routes={"pool-gone": ["openrouter/vendor/pool-gone"]},
        )
        model_info_calls = [0]
        orig_get = self.get
        orig_post = self.post

        def get(path, timeout=None):
            if path == "/model/info":
                model_info_calls[0] += 1
                # Call 2 is the purge readback; call 3 is the re-read after it.
                if model_info_calls[0] == 3:
                    return {"error_status": 503}
            return orig_get(path)

        def post(path, body, timeout=None):
            if path == "/model/delete":
                self.rows[:] = [
                    row for row in self.rows
                    if (row.get("model_info") or {}).get("id") != body["id"]
                ]
                return {}
            return orig_post(path, body, timeout=timeout)

        self.get = get
        self.post = post
        code, output = self.refresh("--apply")
        self.assertEqual(code, 0)
        self.assertEqual(
            [item["deployment"] for item in output["purge_removed"]["removed"]],
            ["dead-gone"],
        )
        # Exact healthy model set remained in status (rows was NOT wiped or corrupted).
        self.assertEqual(set(output["status"]), expected_healthy)
        self.assertNotIn("pool-gone", output["status"])

    def test_purge_reread_json_error_keeps_healthy_snapshot_minus_deleted(self):
        from auto_router_pool import catalog

        self.rows.append({
            "model_name": "pool-gone",
            "litellm_params": {"model": "openrouter/vendor/pool-gone"},
            "model_info": {"id": "dead-gone", "max_input_tokens": 400000,
                           "mode": "chat"},
        })
        catalog.record_removed(
            self.home, ["pool-gone"], "tool_probe_404",
            routes={"pool-gone": ["openrouter/vendor/pool-gone"]},
        )
        model_info_calls = [0]
        reread_raised = []
        orig_get = self.get
        orig_post = self.post

        def get(path, timeout=None):
            if path == "/model/info":
                model_info_calls[0] += 1
                if model_info_calls[0] == 3:
                    reread_raised.append(True)
                    raise ValueError("Expecting value: line 1 column 1")
            return orig_get(path)

        def post(path, body, timeout=None):
            if path == "/model/delete":
                self.rows[:] = [
                    row for row in self.rows
                    if (row.get("model_info") or {}).get("id") != body["id"]
                ]
                return {}
            return orig_post(path, body, timeout=timeout)

        self.get = get
        self.post = post
        # The refresh must survive the malformed re-read and plan from the
        # snapshot minus the confirmed deletion. (Exit code is not asserted:
        # it is decided by the rest of the plan, not by this re-read.)
        _code, output = self.refresh("--apply")
        self.assertEqual(reread_raised, [True])
        self.assertEqual(
            [item["deployment"] for item in output["purge_removed"]["removed"]],
            ["dead-gone"],
        )
        self.assertNotIn("pool-gone", output["status"])

    def test_a_confirmed_purge_stays_excluded_even_when_re_read_listed_it(self):
        # SOUL item 3 / CodeRabbit: a replica can still list a deleted row right
        # after its own readback, so a confirmed deletion must stay out of the
        # rest of this tick whether /model/info re-reads or not.
        from auto_router_pool import catalog

        self.rows.append({
            "model_name": "pool-gone",
            "litellm_params": {"model": "openrouter/vendor/pool-gone"},
            "model_info": {"id": "dead-gone", "max_input_tokens": 400000,
                           "mode": "chat"},
        })
        catalog.record_removed(self.home, ["pool-gone"], "tool_probe_404",
                               routes={"pool-gone": ["openrouter/vendor/pool-gone"]})
        orig_get = self.get
        orig_post = self.post
        seen_deleted = []

        def post(path, body, timeout=None):
            if path == "/model/delete":
                seen_deleted.append(body["id"])
                self.rows[:] = [
                    row for row in self.rows
                    if (row.get("model_info") or {}).get("id") != body["id"]
                ]
                return {}
            return orig_post(path, body, timeout=timeout)

        # The re-read lists the deleted row again (replica delay): success path
        # must still exclude it, and it must not be planned or routed.
        def get(path, timeout=None):
            if path == "/model/info":
                return {"data": list(self.rows)}
            return orig_get(path)

        self.get = get
        self.post = post
        code, output = self.refresh("--apply")
        self.assertEqual(code, 0)
        self.assertEqual(seen_deleted, ["dead-gone"])
        self.assertEqual(
            [item["deployment"] for item in output["purge_removed"]["removed"]],
            ["dead-gone"],
        )
        self.assertNotIn("pool-gone", output["status"])
        self.assertEqual(set(output["status"]), {"pool-primary", "pool-budget"})

    def test_purge_reread_retains_fresh_registry_fields_and_audit_only(self):
        from auto_router_pool import audit, catalog

        gone = {
            "model_name": "pool-gone",
            "litellm_params": {"model": "example/pool-gone"},
            "model_info": {"id": "dead-gone", "mode": "chat"},
        }
        self.rows.append(gone)
        catalog.record_removed(
            self.home, ["pool-gone"], "tool_probe_404",
            routes={"pool-gone": ["example/pool-gone"]},
        )
        receipt = self.home / "audit.json"
        receipt.write_text(json.dumps({"cells": [{
            "deployment": audit.fingerprint("pool-budget"),
            "dimension": "tools", "status": "unsupported",
        }]}))
        original_post = self.post
        original_get = self.get
        reads_after_delete = []
        original_blocked = bool((self.rows[1].get("model_info") or {}).get("blocked"))

        def post(path, body, timeout=None):
            if path == "/model/delete":
                self.rows[:] = [r for r in self.rows if r is not gone]
                return {}
            return original_post(path, body, timeout=timeout)

        def get(path, timeout=None):
            if path == "/model/info" and gone not in self.rows:
                reads_after_delete.append(1)
                rows = [
                    {**r, "model_info": dict(r.get("model_info") or {})}
                    for r in self.rows
                ]
                for r in rows:
                    if r.get("model_name") == "pool-budget":
                        r["model_info"]["blocked"] = not original_blocked
                return {"data": rows}
            return original_get(path)

        self.post, self.get = post, get
        with (
            mock.patch.object(cli, "case_normalize_pass", return_value=[]),
            mock.patch.object(cli, "router_metadata_pass", return_value=[]),
            mock.patch.object(cli, "price_sync_pass", return_value=[]),
            mock.patch.object(cli, "sync_catalog", return_value={"actions": []}) as sync,
        ):
            self.refresh("--apply", "--audit-receipt", str(receipt))
        self.assertGreaterEqual(len(reads_after_delete), 2)
        self.assertNotIn(
            "dead-gone", [
                (row.get("model_info") or {}).get("id")
                for row in sync.call_args.args[1]
            ]
        )
        fresh = next(
            r for r in sync.call_args.args[1] if r["model_name"] == "pool-budget"
        )
        self.assertTrue(fresh["model_info"]["blocked"])
        self.assertEqual(fresh["model_info"]["tool_calling"]["status"], "unsupported")
        self.assertEqual(fresh["model_info"]["tool_calling"]["method"], "deployment_audit")

    def test_confirmed_purge_remains_excluded_after_later_registry_reload(self):
        from auto_router_pool import catalog

        gone = {
            "model_name": "pool-gone",
            "litellm_params": {"model": "example/pool-gone"},
            "model_info": {"id": "dead-gone", "mode": "chat"},
        }
        self.rows.append(gone)
        catalog.record_removed(
            self.home, ["pool-gone"], "tool_probe_404",
            routes={"pool-gone": ["example/pool-gone"]},
        )
        original_post = self.post
        original_get = self.get
        reads_after_delete = []

        def post(path, body, timeout=None):
            if path == "/model/delete":
                self.rows[:] = [r for r in self.rows if r is not gone]
                return {}
            return original_post(path, body, timeout=timeout)

        def get(path, timeout=None):
            if path == "/model/info":
                reads_after_delete.append(1)
                rows = list(self.rows)
                if len(reads_after_delete) >= 4:
                    rows.append(gone)
                return {"data": rows}
            return original_get(path)

        self.post, self.get = post, get
        with (
            mock.patch.object(cli, "case_normalize_pass", return_value=[{"action": "updated"}]),
            mock.patch.object(cli, "sync_catalog", return_value={"actions": []}) as sync,
        ):
            self.refresh("--apply")
        self.assertGreaterEqual(len(reads_after_delete), 3)
        self.assertNotIn("dead-gone", [
            (r.get("model_info") or {}).get("id") for r in sync.call_args.args[1]
        ])

    def test_a_quarantine_tick_reports_the_deployment_sweep(self):
        # The sweep result used to be written into ``output`` before that dict
        # existed, which aborted the whole tick after the plan was built.
        code, output = self.refresh("--apply", "--quarantine")
        self.assertEqual(code, 0)
        self.assertIn("structure_quarantine", output)

    def test_sweep_verified_recovery_is_reconciled_before_availability(self):
        """A deployment a sweep unblocked must not be excluded by the stale verdict."""
        rate_limit_record = {
            "deployment": "pool-primary", "model": "pool-primary",
            "upstream": "u", "state": "not_recovering", "availability_held": True,
        }
        stale_report = {
            "cooling": [], "not_recovering": [rate_limit_record], "other": [],
            "cleared": [], "state_saved": True, "state_readable": True,
            "cooling_count": 0, "not_recovering_count": 1, "stuck": [rate_limit_record],
            "stuck_count": 1,
        }
        with mock.patch.object(cli.rate_limit, "cliproxy_rate_limit_watch",
                               return_value=stale_report), \
                mock.patch.object(cli, "blocked_recovery_sweep", return_value=[
                    {"model": "pool-primary", "deployment": "pool-primary",
                     "action": "unblocked", "reason": "health_recovered"},
                ]), \
                mock.patch.object(cli, "cliproxy_recovery_sweep", return_value=[]), \
                mock.patch.object(cli, "live_failure_sweep", return_value=[]):
            code, output = self.refresh("--apply", "--quarantine")
        self.assertEqual(code, 0)
        report = output["cliproxy_rate_limit"]
        self.assertEqual(report["not_recovering"], [])
        self.assertEqual(report["not_recovering_count"], 0)
        self.assertEqual(report["cleared"][0]["reason"], "recovery_sweep_unblocked")
        # Recovery admits the member to the solve. The single-unit frontier
        # is withheld independently once enough redundant text tiers exist.
        frontier = next(item for item in output["tier_relaxations"]
                        if item["tier"] == cli.FRONTIER)
        self.assertEqual(frontier["members"], ["pool-primary"])
        self.assertTrue(any(
            gap.get("tier") == cli.FRONTIER and gap.get("withheld") == ["pool-primary"]
            and gap.get("units") == 1 for gap in output["tier_gaps"]
        ))
        published = self.router["litellm_params"]["complexity_router_config"]["tiers"]
        self.assertIn("pool-primary", published[cli.T_CODE])
        self.assertNotIn(cli.FRONTIER, published)

    def test_preview_keeps_the_measured_not_recovering_list(self):
        """A healthy preview's exclusion lists are its own measurements."""
        self.cooldown = ({"pool-primary"}, True)
        measured = {
            "cooling": [], "not_recovering": [
                {"deployment": "pool-primary", "model": "pool-primary",
                 "state": "not_recovering", "availability_held": True},
            ], "other": [], "cleared": [], "state_saved": None, "state_readable": True,
            "cooling_count": 0, "not_recovering_count": 1, "stuck_count": 1,
        }
        with mock.patch.object(cli.rate_limit, "cliproxy_rate_limit_watch",
                               return_value=measured), \
                mock.patch.object(cli, "cliproxy_recovery_sweep", return_value=[]), \
                mock.patch.object(cli, "blocked_recovery_sweep", return_value=[]), \
                mock.patch.object(cli, "live_failure_sweep", return_value=[]):
            code, output = self.refresh("--quarantine")
        self.assertEqual(code, 0)
        report = output["cliproxy_rate_limit"]
        self.assertEqual([item["deployment"] for item in report["not_recovering"]],
                         ["pool-primary"])
        self.assertEqual(report["not_recovering_count"], 1)
        # The measured verdict excludes the group from this preview's plan: the
        # frontier tier falls to the sibling instead of naming the held model.
        self.assertEqual(output["frontier"]["efforts"], {"auto": {"pool-budget": "max"}})

    def test_an_unreadable_episode_file_stops_an_applied_tick(self):
        """Without --quarantine the snapshot read is the only gate before planning."""
        (self.home / "cliproxy-rate-limit-episodes-v2.json").write_text("not-json")
        code, result = self.refresh("--apply")
        self.assertEqual(code, 1)
        self.assertEqual(result["result"], "rate_limit_state_read_failed")
        self.assertEqual(self.patch_count, 0)
        self.assertTrue((self.home / "auto-pool-replan-pending").exists())

    def test_an_unmeasured_population_claims_no_linked_scale(self):
        code, output = self.refresh("--apply")
        self.assertEqual(code, 0)
        links = output["score_link"]
        self.assertTrue(links)
        for report in links.values():
            self.assertTrue(report["dimensions"])
            # This roster reports no task eval, so no construct has an
            # observation to equate: the comparison is unavailable rather
            # than a percentile over the two models that happen to be present.
            self.assertTrue(all(size == 0 for size in report["population"].values()))
            self.assertEqual(report["comparable"], [])

    def test_reference_population_restores_resolved_slug_from_cache(self):
        cache = {
            "nemotron-3-5-super-vl": {
                "variants": {"max": {"tasks": {"frontierCode20": 75}}},
            },
            "nemotron-3-5-super-vl-120b-a12b": {
                "resolved_to": "nemotron-3-5-super-vl",
                "variants": {"max": {"tasks": {"frontierCode20": 75}}},
            },
        }
        cli.aa._resolved.clear()
        population = cli.reference_population(cache, {})
        self.assertEqual(len(population), 1)
        self.assertEqual(population["nemotron-3-5-super-vl"]["max"]["tasks"]["frontierCode20"], 75)

    def test_reference_population_deduplicates_aa_slug_and_gateway_name(self):
        cache = {
            "gpt-4-1": {"variants": {"max": {"tasks": {"frontierCode20": 75}}}},
        }
        candidates = {
            "gpt-4.1": {"max": {"tasks": {"frontierCode20": 75}}},
            "other": {"max": {"tasks": {"frontierCode20": 50}}},
        }
        with mock.patch.object(cli.aa, "resolved_slug", side_effect=lambda slug: {
            "gpt-4-1": "gpt-4-1", "gpt-4.1": "gpt-4-1", "other": "other",
        }[slug]):
            population = cli.reference_population(cache, candidates)
        observed = psychometrics.capture(
            population, {"code": "frontierCode20"}
        )["observed"]["code"]
        self.assertEqual(sorted(observed.values()), [50.0, 75.0])

    def test_reference_population_counts_a_base_model_benchmark_once(self):
        # ``edge-chat`` borrows ``base-chat``'s AA ladder; the cached row and
        # the candidate are one benchmark observation, not two.
        cache = {"base-chat": {"variants": {"max": {"tasks": {"frontierCode20": 75}}}}}
        candidates = {
            "edge-chat": {"max": {"tasks": {"frontierCode20": 75}}},
            "other": {"max": {"tasks": {"frontierCode20": 50}}},
        }
        with mock.patch.object(cli.aa, "resolved_slug", side_effect=lambda slug: slug):
            population = cli.reference_population(
                cache, candidates, base_models={"edge-chat": "base-chat"}
            )
        self.assertEqual(sorted(population), ["base-chat", "other"])

    def test_same_model_alias_does_not_move_other_candidates_scores(self):
        candidates = {
            "gpt-4.1": {"max": {"tasks": {"frontierCode20": 75}}},
            "other": {"max": {"tasks": {"frontierCode20": 50}}},
        }
        dimensions = {"code": "frontierCode20"}
        no_alias = cli.reference_population({}, candidates)
        aliased_candidates = {
            **candidates,
            "gpt-4.1-alias": candidates["gpt-4.1"],
        }
        with_alias = cli.reference_population(
            {}, aliased_candidates, aliases={"gpt-4.1-alias": "gpt-4.1"}
        )
        before = psychometrics.link(
            candidates, dimensions,
            psychometrics.capture(no_alias, dimensions), no_alias,
        )
        after = psychometrics.link(
            candidates, dimensions,
            psychometrics.capture(with_alias, dimensions), with_alias,
        )
        self.assertEqual(
            before["other"]["max"]["dims"]["code"],
            after["other"]["max"]["dims"]["code"],
        )

    def test_a_measured_population_publishes_its_reference_digest(self):
        def measured(name, *args, **kwargs):
            score = 80 if name == "pool-primary" else 40
            entry = {"index": score, "in": 1, "out": 3,
                     "tasks": {"frontierCode20": float(score),
                               "terminalBench41": float(score)}}
            return {"max": entry}, None

        # A moved score has to be traceable to the fixed form and its digest,
        # not to whichever models happened to be routed this tick.
        patcher = mock.patch.object(cli.aa, "get_variants", side_effect=measured)
        patcher.start()
        self.addCleanup(patcher.stop)
        # The cache is the measured in-scope population: it is written from an
        # AA read, not from the shortlist this tick can route, so it may hold a
        # model the routing filters would drop.
        (self.home / "auto-pool-aa-cache.json").write_text(json.dumps({
            "pool-primary": {"schema": cli.aa.CACHE_SCHEMA, "variants": {"max": {
                "index": 80, "in": 1, "out": 3,
                "tasks": {"frontierCode20": 80.0,
                              "terminalBench41": 80.0},
            }}},
            "pool-budget": {"schema": cli.aa.CACHE_SCHEMA, "variants": {"max": {
                "index": 40, "in": 0.1, "out": 0.2,
                "tasks": {"frontierCode20": 40.0,
                              "terminalBench41": 40.0},
            }}},
            "pool-blocked": {"schema": cli.aa.CACHE_SCHEMA, "variants": {"max": {
                "index": 70, "in": 1, "out": 3,
                "tasks": {"frontierCode20": 70.0,
                              "terminalBench41": 70.0},
            }}},
        }))
        code, output = self.refresh("--apply")
        self.assertEqual(code, 0)
        code_link = output["score_link"]["auto"]
        self.assertEqual(code_link["population"]["code"], 3)
        self.assertTrue(code_link["base_form"].startswith("deferred"))
        self.assertEqual(code_link["comparable"], [])
        self.assertFalse((self.home / "auto-pool-score-base-form.json").exists())

    def test_a_blocked_tier_member_forces_a_replan(self):
        # The block is live the moment it is written, while a tier only changes
        # when a tick re-plans. Waiting for an unrelated catalogue change keeps
        # the blocked group in the tier and every request that picks it fails.
        rows = [{
            "model_name": "auto",
            "model_info": {"blocked": False},
            "litellm_params": {"complexity_router_config": {
                "tiers": {"SIMPLE": ["dead", "alive"]}}},
        }, {
            "model_name": "dead",
            "model_info": {"blocked": True},
            "litellm_params": {"model": "openai/dead"},
        }, {
            "model_name": "alive",
            "model_info": {"blocked": False},
            "litellm_params": {"model": "openai/alive"},
        }]
        self.assertEqual(cli.blocked_tier_members(rows), ["dead"])
        # A member with any unblocked deployment still serves, so it is not a
        # reason to rebuild the tiers.
        rows.append({
            "model_name": "dead",
            "model_info": {"blocked": False},
            "litellm_params": {"model": "openai/dead"},
        })
        self.assertEqual(cli.blocked_tier_members(rows), [])

    def test_the_coverage_audit_publishes_every_construct(self):
        code, output = self.refresh("--apply")
        self.assertEqual(code, 0)
        report = output["coverage"]
        self.assertTrue(report["constructs"])
        # The audit runs over the whole taxonomy, not only the constructs this
        # router happens to route: an unmeasured construct is a coverage gap to
        # publish, not an absence to hide.
        self.assertEqual(set(report["constructs"]), set(cli.TASK_DIMENSIONS))
        self.assertEqual(report["merged"], {})
        self.assertTrue(report["dimensions"])

    def test_inverted_task_scale_is_not_reported_comparable(self):
        """A linked report must agree with the transform that withholds inverted anchors."""
        population = {
            name: {"max": {"index": score, "in": 1.0, "out": 1.0,
                           "tasks": {"omniscience": score}}}
            for name, score in (("pool-primary", 80.0), ("pool-budget", 40.0),
                                ("reference", 60.0))
        }
        base = psychometrics.capture(population, cli.TASK_DIMENSIONS)
        (self.home / "auto-pool-score-base-form.json").write_text(json.dumps(base))

        def inverted(name, *args, **kwargs):
            score = 40.0 if name == "pool-primary" else 80.0
            variants, error = self.variants(name)
            return {effort: {**entry, "tasks": {"omniscience": score}}
                    for effort, entry in variants.items()}, error

        with mock.patch.object(cli.aa, "get_variants", side_effect=inverted):
            _, output = self.refresh()
        report = output["score_link"]["auto"]
        self.assertGreater(report["anchors"]["broad"]["inversions"], 0)
        self.assertNotIn("broad", report["comparable"])
        self.assertEqual(report["anchors"]["broad"]["reason"], "anchor_order_inversion")

    def test_a_shortlist_only_population_defers_the_base_form(self):
        # With no measured cache the only population on offer is the models this
        # tick could route, so the fixed form waits instead of freezing that
        # shortlist as the scale.
        code, output = self.refresh("--apply")
        self.assertEqual(code, 0)
        self.assertTrue(
            output["score_link"]["auto"]["base_form"].startswith("deferred")
        )

    def test_refresh_cannot_freeze_calendar_from_a_shortlist(self):
        path = self.home / "auto-pool-score-base-form.json"
        fields = dict(cli.TASK_DIMENSIONS)
        del fields["calendar"]
        path.write_text(json.dumps({"version": 1, "fields": fields,
                                    "observed": {"code": {"pool-primary": 50.0}}}))
        before = path.read_bytes()

        def measured(name, *args, **kwargs):
            variants, error = self.variants(name)
            variants["max"]["tasks"] = {"calendarBench": 0.75}
            return variants, error

        with mock.patch.object(cli.aa, "get_variants", side_effect=measured):
            code, report = self.refresh("--apply")
        self.assertEqual(code, 0)
        self.assertTrue(report["score_link"]["auto"]["base_form"].startswith("deferred"))
        self.assertEqual(path.read_bytes(), before)

    def test_frozen_quality_is_attached_before_role_program(self):
        """The role solver receives separate pinned metrics, not a judge average."""
        from auto_router_pool import quality_evidence

        metrics = {metric: metric + "-task" for metric in quality_evidence.REQUIRED_METRICS}
        evidence = quality_evidence.Evidence(
            metrics,
            {("pool-primary", "pool-primary", "max"): {
                metric: {"low": 80.0, "score": 82.0, "high": 84.0} for metric in metrics
            }},
            "sha256:fixture", {"name": "holdout", "revision": "d1"},
            {"name": "outcome", "revision": "r1"},
        )
        settings = cli.Settings(home=self.home, key="test", quality_config=self.home / "quality.json")
        with mock.patch.object(cli.Settings, "from_env", return_value=settings), \
                mock.patch.object(quality_evidence, "load", return_value=evidence), \
                mock.patch.object(cli, "roles", side_effect=RuntimeError("infeasible")) as program:
            code, report = self.refresh("--apply")
        self.assertEqual(code, 1)
        self.assertEqual(report["error"], "infeasible")
        coefficients = program.call_args.args[0]
        self.assertEqual(coefficients["pool-primary"]["max"]["dims"],
                         {"intel": 60, **dict.fromkeys(metrics, 80)})
        self.assertEqual(coefficients["pool-budget"]["max"]["dims"], {"intel": 30})
        self.assertEqual(program.call_args.kwargs["quality_floors"], dict.fromkeys(metrics, 80))
        self.assertEqual(self.patch_count, 0)

    def test_invalid_frozen_evidence_keeps_previous_router(self):
        """A mismatched offline evidence pin refuses before the role program."""
        from auto_router_pool import quality_evidence

        settings = cli.Settings(home=self.home, key="test", quality_config=self.home / "quality.json")
        with mock.patch.object(cli.Settings, "from_env", return_value=settings), \
                mock.patch.object(quality_evidence, "load", side_effect=quality_evidence.QualityEvidenceError("file_hash_unexpected")), \
                mock.patch.object(cli, "roles") as program:
            code, report = self.refresh("--apply")
        self.assertEqual(code, 1)
        self.assertEqual(report["result"], "quality_evidence_refused")
        program.assert_not_called()
        self.assertEqual(self.patch_count, 0)

    def refresh(self, *flags):
        out = io.StringIO()
        with redirect_stdout(out):
            result = cli.run(cli.parse_args(["--prefix", "pool-", *flags]))
        return result, json.loads(out.getvalue())

    def test_refresh_enriches_retirements_and_replaces_before_contract_filtering(self):
        retired = "retired-model"
        successor = "pool-successor"
        self.rows.append({"model_name": successor, "model_info": {
            "id": successor, "max_input_tokens": 400000, "mode": "chat",
            "tool_calling": {"status": "supported", "verified": True,
                             "method": "tool_roundtrip"},
            "output_modalities": ["text"], "supported_endpoints": ["/v1/chat/completions"],
            "reasoning_effort_levels": ["low", "medium", "high", "xhigh", "max"],
        }})
        self.rows.append({"model_name": retired, "model_info": {
            "id": retired, "max_input_tokens": 400000, "mode": "chat",
            "tool_calling": {"status": "supported", "verified": True,
                             "method": "tool_roundtrip"},
            "output_modalities": ["text"], "supported_endpoints": ["/v1/chat/completions"],
            "reasoning_effort_levels": ["low", "medium", "high", "xhigh", "max"],
        }})
        report = {"expired": [{"model": retired, "replacement": successor}],
                  "scheduled": [], "deprecated": []}
        self.home.joinpath("model-retirements.json").write_text(json.dumps({
            "models": {retired: {"model": retired, "retires_at": "2020-01-01",
                                 "replacement": successor}}
        }))
        cli.save_state(
            self.state_path, "previous", {},
            tiers={"auto": {cli.T_CODE: [(retired, "max")]}},
        )
        # The tier's floor is a measured construct vector, so the fixture needs
        # a captured base form and task-bearing AA rows: aggregate scores alone
        # cannot certify the code tier.
        from auto_router_pool.psychometrics import capture
        fields = dict(cli.TASK_DIMENSIONS)
        scores = {"pool-primary": 60.0, "pool-budget": 30.0, retired: 30.0, successor: 60.0}

        def with_tasks(name, *args, **kwargs):
            score = scores.get(name, 30.0)
            return {"max": {"index": score, "in": 1.0, "out": 2.0,
                            "tasks": {field: score for field in fields.values()}}}, None

        population = {name: {"max": {"index": score, "in": 1.0, "out": 2.0,
                                     "tasks": {f: score for f in fields.values()}}}
                      for name, score in scores.items()}
        population.update({
            name: {"max": {"tasks": {f: score for f in fields.values()}}}
            for name, score in (("reference-a", 45.0), ("reference-b", 75.0))
        })
        (self.home / "auto-pool-score-base-form.json").write_text(
            json.dumps(capture(population, fields)))
        mock.patch.object(cli.aa, "get_variants", side_effect=with_tasks).start()
        self.addCleanup(mock.patch.stopall)
        original_routers = cli.routers
        observed = {}

        def retirements_attached(value, rows, names):
            value["expired"][0]["replacement_registered"] = True

        def inspect_plan(*args, **kwargs):
            observed["unavailable"] = set(kwargs.get("unavailable", ()))
            observed["evidence"] = kwargs.get("evidence")
            observed["floors"] = kwargs.get("floors")
            observed["task_floors"] = kwargs.get("task_floors")
            return original_routers(*args, **kwargs)

        with mock.patch.object(cli.retirements, "report", return_value=report), \
             mock.patch.object(cli.retirements, "retired_now", return_value={retired}), \
             mock.patch.object(cli.retirements, "attach_replacements", side_effect=retirements_attached) as attach, \
             mock.patch.object(cli, "routers", side_effect=inspect_plan), \
             mock.patch.object(cli, "roles", wraps=cli.roles):
            code, output = self.refresh("--apply")
        self.assertEqual(code, 0, output)
        attach.assert_called_once()
        self.assertNotIn(retired, observed["unavailable"])
        self.assertTrue(observed["floors"])
        plan = output["retirement_replacements"]
        if not any(item["action"] in ("replaced", "already_member")
                   and item["successor"] == successor for item in plan):
            print("replacement receipts:", plan)
            print("role floors:", observed.get("floors"))
            print("task floors:", observed.get("task_floors"))
        self.assertTrue(any(item["action"] in ("replaced", "already_member")
                            and item["successor"] == successor for item in plan))
        self.assertNotIn(retired, [item["model"] for item in
                                   output["tiers"]["auto"][cli.T_CODE]])
        self.assertIn(successor, [item["model"] for item in
                                  output["tiers"]["auto"][cli.T_CODE]])
        self.assertTrue(any(
            item.get("reason") == "retirement_replacement"
            for item in output["tier_gaps"]
        ) is False)

    def test_an_in_place_cache_upgrade_is_reported_apart_from_refetches(self):
        """A schema upgrade costs no fetch, so it is not counted as a refetch."""
        (self.home / "auto-pool-aa-cache.json").write_text(json.dumps({
            "pool-retired": {"fetched": 1, "schema": 5, "variants": {"max": {
                "index": 10, "numeric": {"frontiercode20": 10.0}}}},
        }))
        code, output = self.refresh()
        self.assertEqual(code, 0)
        self.assertEqual(output["aa_refresh"], {"stale_refetched": 0, "upgraded_in_place": 1})

    def test_a_structural_aa_failure_still_saves_the_refetch_progress(self):
        """Discarding the cache on ``aa_unparseable`` retried the same oldest pages every tick."""
        cache_file = self.home / "auto-pool-aa-cache.json"
        cache_file.write_text(json.dumps({
            "pool-retired": {"fetched": 1, "schema": 5, "variants": {"max": {
                "index": 10, "numeric": {"frontiercode20": 10.0}}}},
        }))
        with mock.patch.object(cli.aa, "get_variants", return_value=({}, "missing_array")):
            code, output = self.refresh()
        self.assertEqual((code, output.get("result")), (1, "aa_unparseable"))
        saved = json.loads(cache_file.read_text())["pool-retired"]
        self.assertEqual(saved["schema"], cli.aa.CACHE_SCHEMA)
        self.assertIn("refetch_tried", saved)

    def test_an_interrupted_cache_save_keeps_the_previous_cache(self):
        """A save cut short must not leave an unreadable cache that the next tick reads as empty."""
        from auto_router_pool import jsonstore

        cache_file = self.home / "auto-pool-aa-cache.json"
        before = json.dumps({"pool-retired": {"fetched": 1, "schema": 5, "variants": {
            "max": {"index": 10, "numeric": {"frontiercode20": 10.0}}}}})
        cache_file.write_text(before)

        def interrupted(*args, **kwargs):
            raise OSError("interrupted")

        with mock.patch.object(cli.aa, "get_variants", return_value=({}, "missing_array")), \
                mock.patch.object(jsonstore.os, "replace", side_effect=interrupted):
            code, output = self.refresh()
        self.assertEqual((code, output.get("result")), (1, "aa_unparseable"))
        self.assertEqual(cache_file.read_text(), before)

    def test_a_confirmed_withdrawal_is_not_a_live_candidate(self):
        """A reachable upstream cannot turn an AA 404 into its old benchmark score."""
        cache = {"pool-primary": {
            "schema": cli.aa.CACHE_SCHEMA, "fetched": time.time(),
            "absent_schema": cli.aa.CACHE_SCHEMA, "absent_fetched": time.time(),
            "absent_base": cli.aa.site_root(cli.aa.DEFAULT_BASE),
            "variants": {"max": {"index": 99.0, "in": 1.0, "out": 2.0}},
        }}
        variants, error = self.aa_get_variants("pool-primary", cache, fetch=lambda _: self.fail("not due"))
        self.assertEqual((variants, error), ({}, "no_aa_entry"))
        self.assertEqual(cli.reference_population(cache, {}), {"pool-primary": cache["pool-primary"]["variants"]})

    def test_unscored_renamed_page_does_not_enter_refresh_candidates(self):
        """A reachable alias must not route on an unscored target's old score."""
        import urllib.error
        from email.message import Message

        alias, canonical = "pool-primary", "provider-pool-primary"
        old = {"max": {"index": 99.0, "in": 1.0, "out": 2.0}}
        (self.home / "auto-pool-aa-cache.json").write_text(json.dumps({
            alias: {"schema": cli.aa.CACHE_SCHEMA, "fetched": 0,
                    "resolved_slug": canonical, "variants": old},
        }))

        def fetch(url):
            if url.endswith("/" + alias):
                raise urllib.error.HTTPError(url, 404, "gone", Message(), io.BytesIO())
            if url.endswith("/sitemap.xml"):
                return f"<urlset><url><loc>{cli.aa.DEFAULT_BASE}{canonical}</loc></url></urlset>"
            payload = json.dumps([{"slug": canonical}]).replace('"', '\\"')
            return f'<html><script>self.x={{"initialModels":{payload}}}</script></html>'

        def measured(name, cache, **kwargs):
            if name not in (alias, canonical):
                return self.variants(name, cache, **kwargs)
            kwargs["fetch"] = fetch
            return self.aa_get_variants(name, cache, **kwargs)

        with mock.patch.object(cli.aa, "get_variants", side_effect=measured), \
                mock.patch.dict(cli.aa._index_cache, {}, clear=True):
            code, output = self.refresh("--refresh-scores")
        self.assertEqual(output["status"][alias], "aa_unscored")
        self.assertEqual(output["tier_plan"]["candidates"], 1)
        self.assertFalse(any(alias in tier["entries"]
                             for tier in output["tier_plan"]["assignments"]))
        self.assertEqual(code, 0)
        saved = json.loads((self.home / "auto-pool-aa-cache.json").read_text())
        self.assertEqual(saved[alias]["variants"], old)
        self.assertIn("unscored_at", saved[alias])
        with mock.patch.object(cli.aa, "get_variants", side_effect=measured), \
                mock.patch.dict(cli.aa._index_cache, {}, clear=True):
            code, output = self.refresh()
        self.assertEqual(code, 0)
        self.assertEqual(output["status"][alias], "aa_unscored")
        self.assertEqual(output["tier_plan"]["candidates"], 1)

    def test_a_cached_aa_redirect_is_one_model_in_the_reference_population(self):
        cache = {"brand-2-sol": {"variants": {"max": {"index": 1}},
                                 "resolved_to": "creator-brand-2-sol"},
                 "creator-brand-2-sol": {"variants": {"max": {"index": 1}}}}
        with mock.patch.dict(cli.aa._resolved, {}, clear=True):
            cli.aa.remember_resolutions(cache)
            population = cli.reference_population(cache, {})
        self.assertEqual(list(population), ["creator-brand-2-sol"])

    def test_a_stale_redirect_copy_never_outranks_its_target(self):
        """Registered key first: ``setdefault`` adopted the copy's 57.3 over the target's 61.0."""
        for marker in ("resolved_to", "resolved_slug"):
            cache = {"brand-2-sol": {"variants": {"max": {"index": 57.3}},
                                     marker: "creator-brand-2-sol"},
                     "creator-brand-2-sol": {"variants": {"max": {"index": 61.0}}}}
            with self.subTest(marker=marker), mock.patch.dict(cli.aa._resolved, {}, clear=True):
                cli.aa.remember_resolutions(cache)
                population = cli.reference_population(
                    cache, {"creator-brand-2-sol": {"max": {"index": 61.0}}})
                self.assertEqual(population, {"creator-brand-2-sol": {"max": {"index": 61.0}}})

    def test_refused_router_keeps_live_fallbacks_and_ownership(self):
        """An unapplied proposed map must never claim or prune live handoffs."""
        old = {"SIMPLE": ["pool-primary", "pool-budget"]}
        self.router["litellm_params"]["complexity_router_config"] = {
            "tiers": old,
            "tier_model_configs": {"SIMPLE": [
                {"model_name": "pool-primary", "litellm_params": {"reasoning_effort": "max"}},
                {"model_name": "pool-budget", "litellm_params": {"reasoning_effort": "max"}},
            ]},
        }
        observed = []

        def refuse(*args, **kwargs):
            kwargs["refused"]["auto"] = {"reason": "test_refusal"}
            return []

        def reconcile(client, rows, **kwargs):
            if kwargs.get("planned_tiers") is not None:
                observed.append(kwargs["planned_tiers"])
            return {"added": [], "pruned": [], "written": False}

        cli.save_state(self.state_path, "previous", {}, tiers={
            "auto": {"SIMPLE": [("pool-primary", "max"), ("pool-budget", "max")]},
        })
        before = self.state_path.read_bytes()
        with mock.patch.object(cli, "plan", side_effect=refuse), \
                mock.patch.object(cli, "ensure_tier_fallbacks", side_effect=reconcile):
            code, output = self.refresh("--apply")
        self.assertEqual(code, 1)
        self.assertEqual(output["result"], "routing_plan_infeasible")
        self.assertEqual(self.state_path.read_bytes(), before)
        self.assertEqual(observed, [])
        saved = json.loads(self.state_path.read_text())
        self.assertEqual(saved["tiers"]["auto"]["SIMPLE"],
                         [["pool-primary", "max"], ["pool-budget", "max"]])
        self.assertEqual(self.patch_count, 0)

    def test_classifier_lost_after_limit_writes_is_not_saved_as_applied(self):
        """A replan with no classifier keeps the live routers and the retry marker."""
        written = {"written": [{"deployment": "x", "fields": {"rpm": 1}}], "failed": []}
        infeasible = (None, {"capacity_status": "infeasible"})
        with mock.patch.object(cli, "select_classifier",
                               side_effect=[("pool-budget", {}), infeasible]) as select, \
                mock.patch.object(cli, "apply_limits", return_value=written), \
                mock.patch.object(cli, "rows_with_written_limits",
                                  side_effect=lambda rows, _written: rows), \
                mock.patch.object(cli, "apply_changes") as publish:
            code, output = self.refresh("--apply")
        self.assertEqual(select.call_count, 2)
        self.assertEqual(code, 1)
        self.assertEqual(output["result"], "routing_plan_infeasible")
        self.assertEqual(output["refused_routers"]["auto"]["reason"], "classifier_infeasible")
        self.assertEqual(output["limits"], written)
        publish.assert_not_called()
        self.assertFalse(self.state_path.exists())
        self.assertTrue((self.state_path.parent / "auto-pool-replan-pending").exists())

    def test_one_refused_router_prevents_partial_router_application(self):
        """A sibling plan cannot make an incomplete required router program succeed."""
        original = cli.plan
        self.rows.append({"model_name": "auto-advisor", "model_info": {"id": "advisor"},
                          "litellm_params": {"complexity_router_config": {"tiers": {}}}})
        cli.save_state(self.state_path, "previous", {})
        before = self.state_path.read_bytes()

        def partial(*args, **kwargs):
            changes = original(*args, **kwargs)
            self.assertTrue(changes)
            kwargs["refused"]["auto-advisor"] = {"reason": "no_text_tier"}
            return changes

        with mock.patch.object(cli, "plan", side_effect=partial):
            code, output = self.refresh("--apply")
        self.assertEqual(code, 1)
        self.assertEqual(output["result"], "routing_plan_infeasible")
        self.assertEqual(self.patch_count, 0)
        self.assertIn("router:auto-advisor:no_text_tier", output["constraints"])
        self.assertEqual(self.state_path.read_bytes(), before)

    def test_an_unsolvable_role_program_names_its_constraints(self):
        """The log carried a bare solver code, so no one could say what failed."""
        gap = {"program": "roles", "relaxed": "infeasible",
               "barred": {"budget": {"candidates": 4, "admissible": 0, "unavailable": 4}},
               "attempted": ["quality_floors:budget"]}

        def fail(*args, gaps=None, **kwargs):
            gaps.append(gap)
            raise assign.RoleAssignmentFailed("role_assignment_no_solution:budget")

        with mock.patch.object(cli, "roles", side_effect=fail):
            code, output = self.refresh()
        self.assertEqual((code, output["result"]), (1, "routing_plan_infeasible"))
        self.assertEqual(output["constraints"], [
            "solver:role_assignment_no_solution:budget",
            "role:budget:no_admissible_candidate(0/4 models admissible;unavailable=4)",
            "relaxation_failed:quality_floors:budget",
        ])

    def test_role_gaps_are_included_for_frontier_solver_failure(self):
        gap = {"program": "roles", "relaxed": "capacity:budget:tpm"}
        with mock.patch.object(cli, "place", side_effect=RuntimeError("membership_solver_failed:frontier")), \
                mock.patch.object(cli, "roles", side_effect=lambda *a, gaps=None, **k: (
                    gaps.append(gap), {"premium": ("p", None, 40.0, {"index": 40}),
                                       "primary": ("q", None, 30.0, {"index": 30}),
                                       "runner_up": ("r", None, 20.0, {"index": 20}),
                                       "budget": ("b", None, 10.0, {"index": 10})}
                )[1]):
            code, output = self.refresh()
        self.assertEqual((code, output["result"]), (1, "routing_plan_infeasible"))
        self.assertIn("relaxed:capacity:budget:tpm", output["constraints"])

    def test_role_gaps_are_included_for_frontier_membership_solver_failure(self):
        gap = {"program": "roles", "relaxed": "capacity:runner_up:rpm"}
        with mock.patch.object(cli, "place", side_effect=RuntimeError("membership_solver_failed:place")), \
                mock.patch.object(cli, "roles", side_effect=lambda *a, gaps=None, **k: (
                    gaps.append(gap), {"premium": ("p", None, 40.0, {"index": 40}),
                                       "primary": ("q", None, 30.0, {"index": 30}),
                                       "runner_up": ("r", None, 20.0, {"index": 20}),
                                       "budget": ("b", None, 10.0, {"index": 10})}
                )[1]):
            code, output = self.refresh()
        self.assertEqual((code, output["result"]), (1, "routing_plan_infeasible"))
        self.assertIn("relaxed:capacity:runner_up:rpm", output["constraints"])

    def test_role_gap_with_admissible_candidate_is_not_called_unadmissible(self):
        constraints = cli.infeasible_constraints(role_gaps=[{
            "relaxed": "infeasible",
            "barred": {"primary": {"candidates": 4, "admissible": 2,
                                    "unavailable": 2}},
        }])
        self.assertEqual(constraints, [
            "role:primary:no_feasible_assignment(2/4 models admissible;unavailable=2)"
        ])

    def test_role_gap_with_no_admissible_candidate_keeps_specific_reason(self):
        constraints = cli.infeasible_constraints(role_gaps=[{
            "relaxed": "infeasible",
            "barred": {"premium": {"candidates": 4, "admissible": 0,
                                    "unavailable": 4}},
        }])
        self.assertEqual(constraints, [
            "role:premium:no_admissible_candidate(0/4 models admissible;unavailable=4)"
        ])

    def test_infeasible_constraints_helper_is_total_over_odd_input(self):
        self.assertEqual(cli.infeasible_constraints(), [])
        self.assertEqual(
            cli.infeasible_constraints({"auto": {"reason": "default_violates_hard_rows",
                                                 "violations": ["no_deployment_evidence"]}}),
            ["router:auto:default_violates_hard_rows:no_deployment_evidence"],
        )
        self.assertEqual(cli.infeasible_constraints({
            "auto": {"reason": "incomplete_task_evidence", "tiers": [
                {"tier": "SIMPLE", "role": "primary", "missing": ["code"]}
            ]}
        }), ["router:auto:incomplete_task_evidence:tier=SIMPLE:role=primary:missing=code"])

    def test_refused_plan_cannot_be_verified_as_successful_live_routing(self):
        """A healthy incumbent is not evidence that the proposed program solved."""
        def refuse(*args, **kwargs):
            kwargs["refused"]["auto"] = {"reason": "no_text_tier"}
            return []

        with mock.patch.object(cli, "plan", side_effect=refuse), \
                mock.patch.object(cli, "verification") as verify:
            code, output = self.refresh("--verify")
        self.assertEqual(code, 1)
        self.assertEqual(output["result"], "routing_plan_infeasible")
        verify.assert_not_called()
        self.assertEqual(self.patch_count, 0)

    def test_membership_solver_failure_is_reported_without_writing_router(self):
        """Numerical solver failure preserves ownership and forces a watch retry."""
        cli.save_state(self.state_path, "previous", {})
        before = self.state_path.read_bytes()
        with mock.patch.object(cli, "routers", side_effect=RuntimeError("membership_solver_failed:fixture")):
            code, output = self.refresh("--apply")
        self.assertEqual((code, output["result"]), (1, "routing_plan_infeasible"))
        self.assertEqual(output["error"], "membership_solver_failed:fixture")
        self.assertEqual(self.state_path.read_bytes(), before)
        self.assertTrue((self.home / "auto-pool-replan-pending").exists())
        self.assertEqual(self.patch_count, 0)

    def test_underlying_membership_failure_in_frontier_is_reported(self):
        """The earlier descriptive frontier must not bypass the refusal boundary."""
        cli.save_state(self.state_path, "previous", {})
        before = self.state_path.read_bytes()
        with mock.patch("auto_router_pool.assign.optimize.choose", return_value=None):
            code, output = self.refresh("--apply")
        self.assertEqual((code, output["result"]), (1, "routing_plan_infeasible"))
        self.assertTrue(output["error"].startswith("membership_solver_failed:"))
        self.assertEqual(self.state_path.read_bytes(), before)
        self.assertTrue((self.home / "auto-pool-replan-pending").exists())
        self.assertEqual(self.patch_count, 0)

    def test_watch_retries_measurement_refusal_with_matching_saved_fingerprint(self):
        """A refusal must bypass watch even when only measurements changed."""
        self.assertEqual(self.refresh("--apply")[0], 0)
        before = self.state_path.read_bytes()
        self.patch_count = 0

        def refuse(*args, **kwargs):
            kwargs["refused"]["auto"] = {"reason": "no_text_tier"}
            return []

        with mock.patch.object(cli, "plan", side_effect=refuse):
            self.assertEqual(self.refresh("--apply")[0], 1)
        marker = self.home / "auto-pool-replan-pending"
        self.assertTrue(marker.exists())
        self.assertEqual(self.state_path.read_bytes(), before)
        with mock.patch.object(cli, "plan", side_effect=refuse) as program:
            code, output = self.refresh("--watch", "--apply")
        program.assert_called_once()
        self.assertEqual((code, output["result"]), (1, "routing_plan_infeasible"))
        self.assertEqual(self.patch_count, 0)
        self.assertEqual(self.refresh("--watch", "--apply")[0], 0)
        self.assertFalse(marker.exists())

    def test_missing_specialist_is_not_a_required_router(self):
        """A science-only specialist gap cannot veto a deployed conversational router."""
        def measured(name, *args, **kwargs):
            variants, error = self.variants(name)
            return {effort: {**entry, "tasks": {
                "ifbench": 80.0, "omniscience": 80.0,
                "terminalBenchScience": entry["index"],
            }} for effort, entry in variants.items()}, error

        population = {name: measured(name)[0] for name in ("pool-primary", "pool-budget")}
        base = psychometrics.capture(population, cli.TASK_DIMENSIONS)
        (self.home / "auto-pool-score-base-form.json").write_text(json.dumps(base))
        original = cli.routers

        def record_attempt(*args, **kwargs):
            result = original(*args, **kwargs)
            stage = (
                "task" if any(kwargs["task_ladders"].values()) else "aggregate"
            )
            for key in ("constraints", "excluded", "relaxations", "gaps"):
                kwargs[key].append({"sentinel": stage})
            if stage == "task":
                # This router has an explicit empty task ladder: score_map
                # deliberately withholds it rather than using aggregate data.
                self.assertIn("auto-strix", kwargs["task_ladders"])
                self.assertFalse(kwargs["task_ladders"]["auto-strix"])
                self.assertTrue(any(item.get("router") == "auto-strix"
                                    for item in kwargs["relaxations"]))
            return result

        with mock.patch.object(cli.aa, "get_variants", side_effect=measured), \
                mock.patch.object(cli, "routers", side_effect=record_attempt):
            code, output = self.refresh("--apply")
        self.assertEqual(code, 0)
        self.assertTrue(any(
            gap.get("router") == "auto-security"
            and gap.get("relaxed") == "task_scale_incomplete"
            for gap in output["tier_gaps"]
        ))
        self.assertNotIn("auto-security", output["refused_routers"])
        for rows in (output["tier_constraints"], output["capability_contracts"]["excluded"]):
            # ADR 0026: the construct solve is kept and the aggregate solve
            # fills only missing tiers, so both solves leave diagnostics.
            self.assertEqual([r["sentinel"] for r in rows if "sentinel" in r],
                             ["task", "aggregate"])
        for key in ("tier_relaxations", "tier_gaps"):
            attempts = [(r["sentinel"], r["scale"], r["discarded"])
                        for r in output[key] if "sentinel" in r]
            self.assertEqual(attempts, [("task", "task", False), ("aggregate", "aggregate", False)])
        discarded_strix = [
            r for r in output['tier_relaxations']
            if r.get('router') == 'auto-strix' and not r.get('discarded')
        ]
        self.assertTrue(discarded_strix)
        # score_map solves a router present in task_ladders on the task scale
        # even when its ladder is empty; no aggregate score was used for it.
        self.assertTrue(all(r['scale'] == 'task' for r in discarded_strix))
        self.assertNotIn("auto-strix", output["refused_routers"])
        self.assertGreater(self.patch_count, 0)

    def test_normal_aggregate_relaxations_have_scale_and_discarded_tags(self):
        code, output = self.refresh()
        self.assertEqual(code, 0)
        self.assertTrue(output['tier_relaxations'])
        self.assertTrue(all(
            receipt.get('scale') == 'aggregate' and receipt.get('discarded') is False
            for receipt in output['tier_relaxations']
        ))

    def test_normal_mixed_scale_relaxations_match_each_routers_score_source(self):
        original = cli.routers

        def record_mixed(*args, **kwargs):
            # Only one router has task evidence; the remaining routers use the
            # aggregate ladders in the same (non-fallback) planning call.
            kwargs['task_ladders']['auto'] = kwargs['ladders']
            for router in cli.TIER_FLOORS:
                kwargs['relaxations'].append({'router': router, 'sentinel': True})
            result = original(*args, **kwargs)
            for router, required in cli.TIER_FLOORS.items():
                result.setdefault(router, {}).update({
                    tier: [('pool-primary', 'max')] for tier in required
                })
            return result

        with mock.patch.object(cli, 'routers', side_effect=record_mixed):
            code, output = self.refresh()
        self.assertEqual(code, 0)
        receipts = [r for r in output['tier_relaxations'] if r.get('sentinel')]
        self.assertEqual(len(receipts), len(cli.TIER_FLOORS))
        for receipt in receipts:
            self.assertEqual(receipt.get('scale'),
                             'task' if receipt['router'] == 'auto' else 'aggregate')
            self.assertIs(receipt.get('discarded'), False)

    def test_tier_fallbacks_are_reconciled_after_the_router_plan_is_applied(self):
        observed = []
        original = cli.ensure_tier_fallbacks

        def inspect_plan(client, rows, **kwargs):
            if kwargs.get("apply"):
                config = self.router["litellm_params"]["complexity_router_config"]
                observed.append(dict(config.get("tiers") or {}))
            return original(client, rows, **kwargs)

        with mock.patch.object(cli, "ensure_tier_fallbacks", side_effect=inspect_plan):
            code, _ = self.refresh("--apply")
        self.assertEqual(code, 0)
        self.assertTrue(observed)
        self.assertTrue(observed[0])

    def test_subfloor_solver_result_preserves_router_and_state(self):
        cli.save_state(self.state_path, "old-fingerprint", {"primary": "pool-primary"})
        original_state = self.state_path.read_bytes()
        with mock.patch(
            "auto_router_pool.cli.roles",
            side_effect=RuntimeError("role_assignment_quality_floor:primary"),
        ):
            code, report = self.refresh("--apply")
        self.assertEqual(code, 1)
        self.assertEqual(report["error"], "role_assignment_quality_floor:primary")
        self.assertEqual(self.patch_count, 0)
        self.assertEqual(self.fallbacks, [{"auto": ["old"]}, {"other": ["keep"]}])
        self.assertEqual(self.state_path.read_bytes(), original_state)

    def test_role_solver_failure_preserves_active_router_and_state(self):
        cli.save_state(self.state_path, "old-fingerprint", {"primary": "pool-primary"})
        original_state = self.state_path.read_bytes()

        with mock.patch("auto_router_pool.assign.optimize.choose_pool",
                        return_value=None):
            code, report = self.refresh("--apply")

        self.assertEqual(code, 1)
        self.assertEqual(report["result"], "routing_plan_infeasible")
        self.assertTrue((self.home / "auto-pool-replan-pending").exists())
        self.assertTrue(
            report["error"].startswith("role_assignment_no_solution:")
        )
        self.assertEqual(self.patch_count, 0)
        self.assertEqual(self.fallbacks, [{"auto": ["old"]}, {"other": ["keep"]}])
        self.assertEqual(self.state_path.read_bytes(), original_state)

    def test_post_replace_state_sync_failure_is_not_reported_as_applied(self):
        import errno
        import stat

        if os.name != "posix":
            self.skipTest("directory sync is only attempted on POSIX")
        real_sync = os.fsync
        failed = []

        def fail_state_directory_sync(fd):
            if stat.S_ISDIR(os.fstat(fd).st_mode) and self.state_path.exists():
                failed.append(True)
                raise OSError(errno.EIO, "directory sync failed")
            real_sync(fd)

        with mock.patch.object(cli.jsonstore.os, "fsync", side_effect=fail_state_directory_sync):
            code, output = self.refresh("--apply")
        self.assertTrue(failed)
        self.assertEqual(code, 1)
        self.assertEqual(output["result"], "state_write_failed")
        self.assertTrue((self.home / "auto-pool-fallback-pending").exists())
        self.assertIn("fingerprint", json.loads(self.state_path.read_text()))

    def test_an_unconfirmed_removal_ledger_stops_the_refresh(self):
        receipt = {"error": "removal_ledger_unconfirmed", "removed": ["gone"]}
        with mock.patch.object(cli, "sync_catalog", return_value=receipt):
            code, output = self.refresh("--apply")
        self.assertEqual(code, 1)
        self.assertEqual(output["result"], "removal_ledger_unconfirmed")
        self.assertEqual(output["catalog_sync"], receipt)
        self.assertTrue((self.home / "auto-pool-replan-pending").exists())

    def test_an_unchanged_refresh_with_unconfirmed_state_reports_failure(self):
        self.assertEqual(self.refresh("--apply")[0], 0)
        with mock.patch.object(cli.jsonstore, "write_atomic", return_value=False):
            code, output = self.refresh("--apply")
        self.assertEqual(code, 1)
        self.assertEqual(output["result"], "state_write_failed")
        self.assertTrue((self.home / "auto-pool-fallback-pending").exists())

    def test_an_unconfirmed_tool_probe_ledger_stops_the_refresh(self):
        receipt = {"remove_errors": [{"error": "removal_ledger_unconfirmed"}],
                   "removed": [{"group": "gone"}], "written": 0}
        with mock.patch.object(cli.tool_verify, "verify", return_value=receipt):
            code, output = self.refresh("--apply")
        self.assertEqual(code, 1)
        self.assertEqual(output["result"], "removal_ledger_unconfirmed")
        self.assertEqual(output["tool_evidence"], receipt)
        self.assertTrue((self.home / "auto-pool-replan-pending").exists())

    def test_an_unconfirmed_refresh_state_is_reported_and_keeps_the_retry_marker(self):
        with mock.patch.object(cli.jsonstore, "write_atomic", return_value=False):
            code, output = self.refresh("--apply")
        self.assertEqual(code, 1)
        self.assertEqual(output["result"], "state_write_failed")
        self.assertTrue((self.home / "auto-pool-fallback-pending").exists())

    def test_a_route_that_does_not_dispatch_is_not_an_applied_tick(self):
        # The config was accepted; the probe landed on the router's own name, so
        # the route is unverified. The pending marker has to survive and the exit
        # code has to say the tick failed.
        failed = {"ok": False, "routers": [{"router": "auto", "ok": False,
                                            "reason": "router_name_echoed"}]}
        with mock.patch.object(cli, "routing_check", return_value=failed):
            code, report = self.refresh("--apply")
        self.assertEqual((code, report["result"]), (1, "routing_failed"))
        self.assertTrue((self.home / "auto-pool-fallback-pending").exists())

    def test_apply_recovers_receipt_even_with_an_empty_plan(self):
        receipt_path = self.home / "auto-pool-apply-recovery.json"
        pending_path = self.home / "auto-pool-fallback-pending"
        from auto_router_pool import apply
        apply._receipt_write(receipt_path, [{
            "id": "auto", "model_name": "auto",
            "model_info": {"max_input_tokens": 123},
            "previous_model_info": dict(self.router["model_info"]),
        }], attempted=1)
        self.router["model_info"]["max_input_tokens"] = 123
        pending_path.touch()
        original_receipt = receipt_path.read_bytes()
        with mock.patch.object(cli, "plan", return_value=[]), \
                mock.patch.object(cli, "routing_check", return_value={"ok": True}):
            code, _ = self.refresh()
            self.assertEqual(code, 0)
            self.assertEqual(self.patch_count, 0)
            self.assertEqual(receipt_path.read_bytes(), original_receipt)
            self.assertTrue(pending_path.exists())
            code, report = self.refresh("--apply", "--watch")
        self.assertEqual((code, report["changed"]), (0, 0))
        self.assertEqual(self.patch_count, 1)
        self.assertEqual(self.router["model_info"]["max_input_tokens"], 400000)
        self.assertFalse(receipt_path.exists())
        self.assertFalse(pending_path.exists())

    def test_malformed_receipts_reject_before_planning(self):
        receipt = self.home / "auto-pool-apply-recovery.json"
        for value in ([], None, {}, {"schema": 1, "changes": []},
                      {"schema": 1, "changes": [{}]},
                      {"schema": 1, "changes": [{"id": "auto"}]},
                      {"schema": 2, "changes": []}):
            with self.subTest(value=value), mock.patch.object(cli, "plan") as plan:
                receipt.write_text(json.dumps(value))
                code, report = self.refresh("--apply")
                self.assertEqual((code, report["result"]), (1, "rejected"))
                self.assertIn("invalid recovery receipt", report["error"])
                plan.assert_not_called()
                self.assertEqual(self.patch_count, 0)
                self.assertEqual(json.loads(receipt.read_text()), value)

    def test_legacy_receipt_fails_closed_without_a_progress_boundary(self):
        receipt_path = self.home / "auto-pool-apply-recovery.json"
        old = {"schema": 1, "changes": [{
            "id": "auto", "model_name": "auto",
            "model_info": {"max_input_tokens": 123},
            "previous_model_info": dict(self.router["model_info"]),
        }]}
        receipt_path.write_text(json.dumps(old))
        self.router["model_info"]["max_input_tokens"] = 123
        with mock.patch.object(cli, "plan") as plan:
            code, report = self.refresh("--apply")
        self.assertEqual((code, report["result"]), (1, "rejected"))
        self.assertIn("legacy recovery receipt", report["error"])
        self.assertEqual(self.patch_count, 0)
        self.assertEqual(json.loads(receipt_path.read_text()), old)
        plan.assert_not_called()

    def test_failed_receipt_recovery_preserves_pending_marker_and_aborts(self):
        receipt_path = self.home / "auto-pool-apply-recovery.json"
        pending_path = self.home / "auto-pool-fallback-pending"
        from auto_router_pool import apply
        apply._receipt_write(receipt_path, [{
            "id": "auto", "model_name": "auto",
            "model_info": {"max_input_tokens": 123},
            "previous_model_info": dict(self.router["model_info"]),
        }], attempted=1)
        self.router["model_info"]["max_input_tokens"] = 123
        pending_path.touch()
        original_receipt = receipt_path.read_bytes()
        cli.save_state(self.state_path, "old-fingerprint", {})
        original_state = self.state_path.read_bytes()
        with mock.patch.object(self, "patch", return_value={"error_status": 503}) as patch, \
                mock.patch.object(cli, "plan", return_value=[]) as plan:
            code, report = self.refresh("--apply", "--watch")
        self.assertEqual((code, report["result"]), (1, "rejected"))
        self.assertEqual(report["error"], "recovery_incomplete: auto")
        patch.assert_called_once()
        plan.assert_not_called()
        self.assertEqual(receipt_path.read_bytes(), original_receipt)
        self.assertTrue(pending_path.exists())
        self.assertEqual(self.state_path.read_bytes(), original_state)
        self.assertEqual(self.fallbacks, [{"auto": ["old"]}, {"other": ["keep"]}])

    def test_local_io_failure_before_writes_is_rejected(self):
        with mock.patch.object(cli, "backup", side_effect=OSError("disk full")):
            code, report = self.refresh("--apply")
        self.assertEqual(code, 1)
        self.assertEqual(report["result"], "rejected")
        self.assertEqual(self.patch_count, 0)

    def test_local_io_failure_after_a_write_is_not_reported_as_rejected(self):
        def write_then_fail(*args, **kwargs):
            self.patch_count += 1
            raise OSError("receipt cleanup failed")
        with mock.patch.object(cli, "apply_changes", side_effect=write_then_fail):
            code, report = self.refresh("--apply")
        self.assertEqual(code, 1)
        self.assertEqual(report["result"], "apply_incomplete")
        self.assertIn("receipt cleanup failed", report["error"])
        self.assertTrue((self.home / "auto-pool-fallback-pending").exists())

    def test_runtime_failure_after_a_write_is_not_reported_as_rejected(self):
        for error in (RuntimeError("forward patch failed; rollback_incomplete: auto"),
                      ValueError("registry unavailable")):
            with self.subTest(error=str(error)):
                self.patch_count = 0

                def write_then_fail(*args, **kwargs):
                    self.patch_count += 1
                    raise error
                with mock.patch.object(cli, "apply_changes", side_effect=write_then_fail):
                    code, report = self.refresh("--apply")
                self.assertEqual((code, report["result"]), (1, "apply_incomplete"))
                self.assertIn(str(error), report["error"])
                self.assertTrue((self.home / "auto-pool-fallback-pending").exists())

    def test_runtime_failure_before_any_write_is_rejected(self):
        with mock.patch.object(cli, "validate", side_effect=RuntimeError("plan invalid")):
            code, report = self.refresh("--apply")
        self.assertEqual((code, report["result"]), (1, "rejected"))
        self.assertEqual(self.patch_count, 0)

    def test_watch_retries_failed_fallback_without_repatching_routers(self):
        for name in ("other", "keep"):
            self.rows.append({"model_name": name, "model_info": {
                "id": name, "max_input_tokens": 400000, "mode": "chat",
            }})
        cli.save_state(self.state_path, cli.fingerprint(self.rows, cli.catalogue(self.rows)), {})
        original_state = self.state_path.read_text()
        # An unreadable fallback graph stops the tick before the router PATCH,
        # so that tick is a plain rejection; a fallback write that fails after
        # the routers were patched leaves the tick incomplete, not rejected.
        for path, flags, result in (("/router/settings", (), "rejected"),
                                    ("/config/update", ("--watch",), "apply_incomplete")):
            with self.subTest(path=path):
                self.fallback_error_at = path
                code, output = self.refresh("--apply", *flags)
                self.assertEqual((code, output["result"]), (1, result))
                self.assertEqual(self.patch_count, 0 if path == "/router/settings" else 1)

                self.assertEqual(self.fallbacks[0], {"auto": ["old"]})
                self.assertEqual(self.state_path.read_text(), original_state)
        self.assertEqual(self.refresh("--watch")[1]["result"], "unchanged")
        self.assertEqual(self.state_path.read_text(), original_state)

        self.fallback_error_at = None
        code, output = self.refresh("--apply", "--watch")
        self.assertEqual((code, output["result"], output["changed"]), (0, "applied", 0))
        self.assertEqual(self.patch_count, 1)
        # The light tiers widen to both pool models (the price cap gives way
        # before the quality floor), so the managed tier handoff joins them;
        # the ``auto`` router itself still carries no group-level fallback.
        self.assertEqual(
            self.fallbacks, [{"other": ["keep"]}, {"pool-budget": ["pool-primary"]}],
        )
        self.assertFalse(any("auto" in edge for edge in self.fallbacks))
        self.assertEqual(self.refresh("--apply", "--watch")[1]["skipped"], "no catalogue change")

    # Operator bans (issue #104)

    def ban_gateway(self, banned, *, persist_block=True):
        """Write the ban file and record deployment writes the gateway receives.

        The fixture ``post``/``patch`` accept router writes only; a ban adds a
        block and a marker update per deployment. ``persist_block=False`` is a
        gateway that acknowledges the block but never stores it.
        """
        from auto_router_pool import operator_bans

        (self.home / operator_bans.DEFAULT_FILENAME).write_text(json.dumps(banned))
        writes = []
        get, post, patch = self.get, self.post, self.patch

        def gateway_get(path):
            # A readback is the gateway's stored copy, never the caller's rows.
            if path == "/model/info":
                return {"data": deepcopy(self.rows)}
            return get(path)

        def gateway_post(path, body, timeout=None):
            if path == "/model/block":
                writes.append(("block", body["model_id"]))
                for row in self.rows:
                    if persist_block and row["model_info"].get("id") == body["model_id"]:
                        row["model_info"]["blocked"] = True
                return {}
            return post(path, body, timeout)

        def gateway_patch(path, body):
            if path == "/model/auto/update":
                return patch(path, body)
            writes.append(("update", path))
            for row in self.rows:
                if path == f"/model/{row['model_info'].get('id')}/update":
                    row["model_info"].update(body.get("model_info") or {})
            return {}

        self.get, self.post, self.patch = gateway_get, gateway_post, gateway_patch
        return writes

    def routed(self, output):
        tiers = self.router["litellm_params"]["complexity_router_config"].get("tiers") or {}
        return {
            "tiers": {member for members in tiers.values() for member in members},
            "default": output["default_model"]["model"],
            "classifier": output["classifier"].get("model"),
            "fallbacks": json.dumps(self.fallbacks),
        }

    def test_a_ban_survives_two_applied_refreshes_and_spares_its_prefix_neighbour(self):
        # Without the ban the cheaper pool-budget is default, classifier and a
        # tier member. The registry still lists it on both runs, as an upstream
        # catalogue that keeps advertising a model would.
        neighbour = deepcopy(self.rows[1])
        neighbour["model_name"] = neighbour["model_info"]["id"] = "pool-budget-extra"
        self.rows.insert(2, neighbour)
        writes = self.ban_gateway(["pool-budget"])

        for _ in range(2):
            code, output = self.refresh("--apply")
            self.assertEqual(code, 0)
            routed = self.routed(output)
            self.assertNotIn("pool-budget", routed["tiers"])
            self.assertNotIn("pool-budget", (routed["default"], routed["classifier"]))
            self.assertNotIn('"pool-budget"', routed["fallbacks"])
            self.assertIn("pool-budget-extra", routed["tiers"])
        self.assertTrue(self.rows[1]["model_info"]["blocked"])
        self.assertTrue(self.rows[1]["model_info"]["auto_pool_manual_block"])
        self.assertNotIn("blocked", neighbour["model_info"])
        self.assertEqual({target for _, target in writes},
                         {"pool-budget", "/model/pool-budget/update"})

    def test_a_ban_preview_writes_nothing(self):
        writes = self.ban_gateway(["pool-budget"])
        code, output = self.refresh()
        self.assertEqual((code, output["result"]), (0, "preview"))
        self.assertEqual((writes, self.patch_count), ([], 0))
        # The preview plan itself excludes the banned model, as apply
        # would. The plan is the output's tier map; the live router still
        # carries its pre-preview tiers, so reading those would assert
        # nothing about the preview.
        planned = {
            entry["model"]
            for tier_map in output["tiers"].values()
            for entries in tier_map.values()
            for entry in entries
        }
        self.assertNotIn("pool-budget", planned)
        self.assertNotIn(
            "pool-budget",
            (output["default_model"]["model"],
             output["classifier"].get("model")),
        )

    def test_a_malformed_ban_list_stops_the_refresh_before_any_write(self):
        for banned in ({"models": "pool-budget"}, [" pool-budget"], {"models": [], "x": 1}):
            with self.subTest(banned=banned):
                writes = self.ban_gateway(banned)
                code, output = self.refresh("--apply")
                self.assertEqual((code, output["error"]), (1, "operator_bans_unreadable"))
                self.assertEqual((writes, self.patch_count), ([], 0))

    def test_a_failed_ban_readback_stops_before_any_router_write(self):
        writes = self.ban_gateway(["pool-budget"], persist_block=False)
        code, output = self.refresh("--apply")
        self.assertEqual(code, 1)
        self.assertEqual(output["error"], "operator_bans_failed")
        self.assertIn("readback", output["detail"])
        self.assertEqual(writes[0], ("update", "/model/pool-budget/update"))
        self.assertEqual(self.patch_count, 0)

    def test_sync_catalogs_malformed_readback_stops_router_writes(self):
        # Malformed: neither a list nor a dict with only a "models" key.
        writes = self.ban_gateway({"invalid": True})
        code, output = self.refresh("--sync-catalogs", "--apply", "--prefix", "pool-")
        self.assertEqual(code, 1)
        self.assertIn("operator_bans_unreadable", output.get("error", ""))
        self.assertEqual((writes, self.patch_count), ([], 0))

    def test_sync_catalogs_operator_bans_readback_verification(self):
        # Test that operator_bans.enforce raises ValueError on failed readback
        # when the banned deployment cannot be verified (missing blocked or MARKER).
        import json
        import tempfile
        from pathlib import Path
        from auto_router_pool import operator_bans

        # Create rows with a deployment
        rows = [
            {"model_name": "pool-primary", "model_info": {"id": "dep-1"}},
        ]

        # Create ban file
        with tempfile.TemporaryDirectory() as tmpdir:
            ban_path = Path(tmpdir) / "auto-pool-bans.json"
            ban_path.write_text(json.dumps({"models": ["pool-primary"]}))

            # Create a client that returns rows without the marker
            class ClientNoMarker:
                def __init__(self, rows):
                    self.rows = rows
                def get(self, path):
                    return {"data": [
                        {"model_name": "pool-primary", "model_info": {"id": "dep-1"}}
                    ]}
                def post(self, path, body):
                    return {"error_status": None}
                def patch(self, path, body):
                    return {"error_status": None}

            client = ClientNoMarker(rows)
            try:
                operator_bans.enforce(client, rows, {"pool-primary"}, apply=True)
                # If we get here, readback didn't fail as expected
                self.fail("Expected ValueError for failed readback")
            except ValueError as e:
                # Expected - readback failed because marker is missing
                self.assertIn("readback", str(e).lower().replace("\n", " "))

    def test_sync_catalogs_operator_bans_readback_all_deployments(self):
        # Test that operator_bans.enforce requires ALL expected deployments in readback
        from auto_router_pool import operator_bans
        rows = [
            {"model_name": "alpha", "model_info": {"id": "a", "blocked": True, "auto_pool_manual_block": True}},
            {"model_name": "alpha", "model_info": {"id": "b"}},
        ]

        # The enforce function expects ALL expected deployments to be in the readback
        # If we only return one of two, it should fail
        class PartialReadbackClient:
            def get(self, path):
                return {"data": [
                    {"model_name": "alpha", "model_info": {
                        "id": "a", "blocked": True,
                        "auto_pool_manual_block": True,
                    }}
                ]}
            def post(self, path, body):
                return {"error_status": None}
            def patch(self, path, body):
                return {"error_status": None}

        with self.assertRaisesRegex(ValueError, "readback"):
            operator_bans.enforce(PartialReadbackClient(), rows, {"alpha"}, apply=True)

    def test_watch_reconciles_stale_tier_handoffs_without_router_changes(self):
        for name in ("other", "keep"):
            self.rows.append({"model_name": name, "model_info": {
                "id": name, "max_input_tokens": 400000, "mode": "chat",
            }})
        code, _ = self.refresh("--apply")
        self.assertEqual(code, 0)
        self.patch_count = 0
        saved = json.loads(self.state_path.read_text())
        current = saved["tiers"]
        router = next(iter(current))
        tier = next(iter(current[router]))
        members = current[router][tier]
        stale = "stale-former-member"
        previous = json.loads(json.dumps(current))
        previous[router][tier].append([stale, None])
        saved["tiers"] = previous
        self.state_path.write_text(json.dumps(saved))
        source = members[0][0]
        self.fallbacks = [{source: [stale]}, {"other": ["keep"]}]

        code, output = self.refresh("--apply", "--watch")

        self.assertEqual(code, 0)
        self.assertEqual(self.patch_count, 0)
        self.assertNotIn(stale, json.dumps(self.fallbacks))
        self.assertIn({"other": ["keep"]}, self.fallbacks)
        self.assertTrue(output["tier_fallbacks"]["pruned"])

    def test_shared_capacity_solve_failure_prevents_router_publication(self):
        with mock.patch.object(cli, "capacity_report", side_effect=RuntimeError(
            "capacity_solver_failed:shared_allowances"
        )):
            code, output = self.refresh("--apply")
        self.assertEqual((code, output["result"]), (1, "routing_plan_infeasible"))
        self.assertEqual(output["error"], "capacity_solver_failed:shared_allowances")
        self.assertEqual(self.patch_count, 0)

    def test_missing_shared_capacity_solver_is_reported_before_any_router_write(self):
        measured = {
            'limits': {'pool-primary': {'rpm': 40, 'turns': 50}},
            'deployment_limits': {},
        }
        # One group spans two distinct provider allowances. Earlier solvers in
        # this tick must still work before the injected overlapping witness.
        self.rows[0]['litellm_params'] = {
            'model': 'openai/shared', 'litellm_credential_name': 'key-a',
        }
        self.rows.append({
            'model_name': 'pool-primary',
            'model_info': {
                'id': 'primary-2', 'mode': 'chat', 'max_input_tokens': 400000,
                'supports_reasoning': True,
                'tool_calling': {'status': 'supported', 'verified': True,
                                 'method': 'tool_roundtrip'},
            },
            'litellm_params': {'model': 'openai/shared', 'litellm_credential_name': 'key-b'},
        })
        from auto_router_pool import limits, optimize

        real_residual = limits._group_residual
        reached = []

        def unavailable_for_overlapping_allowances(bounds):
            # Group estimates can contain several distinct allowances. Calling
            # the real solver with overlapping witnesses exercises the branch
            # that cannot use the independent-group closed form.
            if not bounds or len(bounds[0][0]) < 2:
                return real_residual(bounds)
            keys = set(bounds[0][0])
            overlapping = [(keys, bounds[0][1]),
                           ({next(iter(keys)), ('extra-key', 'shared')}, 30)]
            reached.append(True)
            with mock.patch.object(optimize, '_solver', return_value=None):
                return real_residual(overlapping)

        cli.save_state(self.state_path, 'previous', {})
        before = self.state_path.read_bytes()
        with mock.patch.object(cli, 'measure_limits', return_value=measured), \
                mock.patch('auto_router_pool.limits._group_residual',
                           side_effect=unavailable_for_overlapping_allowances):
            code, output = self.refresh('--apply')
        self.assertTrue(reached)
        self.assertEqual((code, output['result']), (1, 'routing_plan_infeasible'))
        self.assertEqual(output['error'], 'capacity_solver_failed:shared_allowances')
        self.assertEqual(self.patch_count, 0)
        self.assertEqual(self.state_path.read_bytes(), before)
        self.assertTrue((self.home / 'auto-pool-replan-pending').exists())

    def test_refresh_ranks_and_reports_spend_capacity_on_uncapped_rows(self):
        measured = {
            "limits": {"pool-primary": {"rpm": 12, "tpm": 700, "turns": 40}},
            "deployment_limits": {"pool-budget": {"rpm": 8, "tpm": 200, "turns": 40}},
        }
        with mock.patch.object(cli, "measure_limits", return_value=measured), \
                mock.patch.object(cli, "routers", wraps=cli.routers) as solve:
            code, output = self.refresh()
        self.assertEqual(code, 0)
        self.assertEqual(solve.call_args.kwargs["capacity"], {
            "pool-primary": (12, 700), "pool-budget": (8, 200),
        })
        after = output["capacity"]["auto"]["after"]
        self.assertEqual((after["rpm"], after["tpm"]), (20, 900))
        self.assertEqual(output["limits"]["would_write"], [])
    def test_watch_plans_a_full_refresh_when_a_managed_default_is_retired(self):
        # A default outside the prefix, retired by the legacy list, must force
        # a full re-plan on watch: skipping on fingerprint match would keep a
        # model no request may reach serving as the router default.
        code, _ = self.refresh("--apply")
        self.assertEqual(code, 0)
        cfg = self.router["litellm_params"]["complexity_router_config"]
        self.assertNotEqual(cfg.get("default_model"), "legacy-default")
        cfg["default_model"] = "legacy-default"
        self.router["litellm_params"]["complexity_router_default_model"] = "legacy-default"
        (self.home / "retired-commercial-models.json").write_text(
            json.dumps(["legacy-default"])
        )
        self.patch_count = 0
        code, output = self.refresh("--apply", "--watch")
        # A watch run must not take the "no catalogue change" exit while a
        # managed router's default is retired.
        self.assertNotEqual(output.get("skipped"), "no catalogue change")
        self.assertEqual(code, 0)
        self.assertGreater(self.patch_count, 0)
        self.assertNotEqual(
            self.router["litellm_params"]["complexity_router_config"].get(
                "default_model"), "legacy-default")
        # Once replaced, the drift is gone: the next watch tick skips again
        # instead of re-planning on every tick.
        self.patch_count = 0
        code, output = self.refresh("--apply", "--watch")
        self.assertEqual((code, output.get("skipped")), (0, "no catalogue change"))
        self.assertEqual(self.patch_count, 0)

    def test_apply_rewrites_a_retired_default_without_other_changes(self):
        # apply.plan had no params_changed for a default-only change, so a
        # retired default stayed live on a normal --apply refresh too. The first
        # apply publishes the tiers, so only the default differs afterwards.
        code, _ = self.refresh("--apply")
        self.assertEqual(code, 0)
        cfg = self.router["litellm_params"]["complexity_router_config"]
        cfg["default_model"] = "legacy-default"
        self.router["litellm_params"]["complexity_router_default_model"] = "legacy-default"
        (self.home / "retired-commercial-models.json").write_text(
            json.dumps(["legacy-default"])
        )
        self.patch_count = 0
        code, output = self.refresh("--apply")
        self.assertEqual(code, 0)
        self.assertGreater(self.patch_count, 0)
        self.assertNotEqual(
            self.router["litellm_params"]["complexity_router_config"].get(
                "default_model"), "legacy-default")
        self.assertNotEqual(
            self.router["litellm_params"].get(
                "complexity_router_default_model"), "legacy-default")

    def test_a_retired_default_is_replaced_when_no_candidate_meets_the_default_contract(self):
        # With no candidate meeting the default program, the slot was
        # infeasible and plan() retained the live default even when it was
        # retired; the watcher then re-planned on every tick. The slot's program
        # is relaxed instead, and every dropped constraint is reported.
        code, _ = self.refresh("--apply")
        self.assertEqual(code, 0)
        solve = cli.pick_default

        def floored_infeasible(*args, **kwargs):
            if kwargs.get("floor") is not None:
                return "", {"basis": "infeasible", "effort": None, "index": None}
            return solve(*args, **kwargs)

        self.enterContext(mock.patch.object(cli, "pick_default", side_effect=floored_infeasible))
        cfg = self.router["litellm_params"]["complexity_router_config"]
        cfg["default_model"] = "legacy-default"
        self.router["litellm_params"]["complexity_router_default_model"] = "legacy-default"
        (self.home / "retired-commercial-models.json").write_text(
            json.dumps(["legacy-default"])
        )
        self.patch_count = 0
        code, output = self.refresh("--apply", "--watch")
        self.assertEqual(code, 0)
        self.assertGreater(self.patch_count, 0)
        note = output["default_model"]
        self.assertIn(note["model"], ("pool-primary", "pool-budget"))
        # The budget index floor is the last quality constraint dropped, and
        # its drop is reported on its own.
        self.assertEqual(note["relaxed"], ["quality_floors", "index_floor"])
        self.assertEqual(note["replaces"], ["legacy-default"])
        self.assertEqual(
            self.router["litellm_params"]["complexity_router_config"]["default_model"],
            note["model"])
        self.assertEqual(
            self.router["litellm_params"]["complexity_router_default_model"], note["model"])
        # The retirement drift is gone, so the next tick takes the fast path.
        self.patch_count = 0
        code, output = self.refresh("--apply", "--watch")
        self.assertEqual((code, output.get("skipped")), (0, "no catalogue change"))
        self.assertEqual(self.patch_count, 0)

    def test_router_defaults_follow_the_router_structure_not_its_label(self):
        def router(name):
            return {"model_name": name, "litellm_params": {
                "complexity_router_config": {"tiers": {}},
                "complexity_router_default_model": "old"}}

        plain = {"model_name": "pool-primary", "litellm_params": {
            "complexity_router_default_model": "not-a-router"}}
        for label in ("auto", "smart-pool"):
            with self.subTest(label=label):
                self.assertEqual(cli.router_defaults([router(label), plain]), {"old"})

    def test_the_rpm_replan_still_replaces_a_retired_default(self):
        # A written RPM limit re-selects the LLM classifier and re-plans. That
        # second plan() call had no retirement set, so a router whose only
        # difference was its retired default planned no change and kept it.
        code, _ = self.refresh("--apply")
        self.assertEqual(code, 0)
        cfg = self.router["litellm_params"]["complexity_router_config"]
        cfg["default_model"] = "legacy-default"
        self.router["litellm_params"]["complexity_router_default_model"] = "legacy-default"
        (self.home / "retired-commercial-models.json").write_text(
            json.dumps(["legacy-default"])
        )
        calls = []
        real_plan = cli.plan

        def recording_plan(*args, **kwargs):
            calls.append(kwargs.get("retired"))
            return real_plan(*args, **kwargs)

        self.enterContext(mock.patch.object(cli, "plan", side_effect=recording_plan))
        self.enterContext(mock.patch.object(cli, "apply_limits", return_value={
            "written": [{"id": "pool-budget", "fields": {"rpm": 1000}}],
        }))
        code, output = self.refresh("--apply")
        self.assertEqual(code, 0)
        self.assertEqual(output["classifier"]["type"], "llm")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls, [{"legacy-default"}, {"legacy-default"}])
        self.assertNotEqual(
            self.router["litellm_params"]["complexity_router_config"].get("default_model"),
            "legacy-default")
        self.assertNotEqual(
            self.router["litellm_params"].get("complexity_router_default_model"),
            "legacy-default")

    def test_watch_fast_path_persists_and_reuses_classifier_demand_rpm(self):
        self.rows.append({
            "model_name": "free-decision",
            "litellm_params": {"model": "openai/free-decision"},
            "model_info": {
                "id": "free-dec-1",
                "mode": "decisions",
                "blocked": False,
                "is_free": True,
                "input_cost_per_token": 0.0,
                "output_cost_per_token": 0.0,
            },
        })
        measured = {
            "limits": {"auto": {"rpm": 120.0}},
            "deployment_limits": {},
        }
        with mock.patch.object(cli, "measure_limits", return_value=measured):
            code, output = self.refresh("--apply")
        self.assertEqual(code, 0)
        saved = json.loads(self.state_path.read_text())
        self.assertEqual(saved.get("classifier_demand_rpm"), 120.0)
        router_cfg = self.router["litellm_params"]["complexity_router_config"]
        self.assertEqual(router_cfg.get("classifier_type"), "llm")

        self.patch_count = 0
        with mock.patch.object(
            cli, "measure_limits",
            side_effect=AssertionError("watch should use fast path"),
        ):
            code, output = self.refresh("--apply", "--watch")
        self.assertEqual(code, 0)
        self.assertEqual(output.get("skipped"), "no catalogue change")
        self.assertEqual(self.patch_count, 0)

    def test_watch_reports_fallback_failure_with_nonzero_status(self):
        code, _ = self.refresh("--apply")
        self.assertEqual(code, 0)
        self.fallback_error_at = "/router/settings"

        code, output = self.refresh("--apply", "--watch")

        self.assertEqual(code, 1)
        self.assertEqual(output["result"], "fallbacks_failed")
        self.assertTrue((self.home / "auto-pool-fallback-pending").exists())

    def test_unchanged_apply_reconciles_stale_tier_handoffs(self):
        for name in ("other", "keep"):
            self.rows.append({"model_name": name, "model_info": {
                "id": name, "max_input_tokens": 400000, "mode": "chat",
            }})
        code, _ = self.refresh("--apply")
        self.assertEqual(code, 0)
        self.patch_count = 0
        state = json.loads(self.state_path.read_text())
        tiers = state["tiers"]
        router = next(iter(tiers))
        tier = next(iter(tiers[router]))
        members = tiers[router][tier]
        source = members[0][0]
        stale = "stale-former-member"
        old_tiers = json.loads(json.dumps(tiers))
        old_tiers[router][tier].append([stale, None])
        state["tiers"] = old_tiers
        self.state_path.write_text(json.dumps(state))
        self.fallbacks = [{source: [stale]}, {"other": ["keep"]}]

        code, output = self.refresh("--apply")

        self.assertEqual(code, 0)
        self.assertEqual(self.patch_count, 0)
        self.assertNotIn(stale, json.dumps(self.fallbacks))
        self.assertIn({"other": ["keep"]}, self.fallbacks)
        self.assertTrue(output["tier_fallbacks"]["pruned"])

    def test_applied_tick_exits_nonzero_when_fallback_reconciliation_fails(self):
        with mock.patch.object(
            cli, "ensure_tier_fallbacks", return_value={"error": "update_503"},
        ):
            code, output = self.refresh("--apply")

        self.assertEqual(code, 1)
        self.assertEqual(output["result"], "fallbacks_failed")
        self.assertTrue((self.home / "auto-pool-fallback-pending").exists())

    def test_failed_fallback_reconcile_keeps_prior_tier_ownership_for_retry(self):
        for name in ("other", "keep"):
            self.rows.append({"model_name": name, "model_info": {
                "id": name, "max_input_tokens": 400000, "mode": "chat",
            }})
        code, _ = self.refresh("--apply")
        self.assertEqual(code, 0)
        state_before = self.state_path.read_bytes()
        tiers = json.loads(state_before)["tiers"]
        router = next(iter(tiers))
        tier = next(iter(tiers[router]))
        members = tiers[router][tier]
        source = members[0][0]
        stale = "stale-former-member"
        previous = json.loads(json.dumps(tiers))
        previous[router][tier].append([stale, None])
        state = json.loads(state_before)
        state["tiers"] = previous
        self.state_path.write_text(json.dumps(state))
        old_state = self.state_path.read_bytes()
        self.fallbacks = [{source: [stale]}, {"other": ["keep"]}]
        self.fallback_error_at = "/config/update"

        code, output = self.refresh("--apply")

        self.assertEqual((code, output["result"]), (1, "fallbacks_failed"))
        self.assertEqual(self.state_path.read_bytes(), old_state)
        self.assertIn(stale, json.dumps(self.fallbacks))
        self.fallback_error_at = None

        code, output = self.refresh("--apply")

        self.assertEqual(code, 0)
        self.assertNotIn(stale, json.dumps(self.fallbacks))
        self.assertIn({"other": ["keep"]}, self.fallbacks)
        self.assertTrue(output["tier_fallbacks"]["pruned"])

    def test_micro_reuses_candidate_failure_and_keeps_recovered_and_standalone_models(self):
        for name in ("pool-failed", "pool-recovered", "standalone"):
            self.rows.append({"model_name": name, "model_info": {
                "max_input_tokens": 400000, "mode": "chat",
                "tool_calling": {
                    "status": "supported", "verified": True,
                    "method": "tool_roundtrip",
                },
            }})

        with mock.patch.object(cli, "triage_deployments",
                               side_effect=lambda _, rows, name, **kw: (
                                   (["flaky"], "blocked") if name == "pool-recovered"
                                   else ([], "single_deployment")
                               )):
            code, output = self.refresh("--apply", "--micro", "pool-failed,pool-recovered,standalone")

        self.assertEqual(code, 0)
        self.assertEqual(output["status"]["pool-failed"], "unavailable_429;single_deployment")
        self.assertEqual(self.probes["pool-failed"], 1)
        self.assertEqual(self.probes["pool-recovered"], 2)
        self.assertEqual(self.probes["standalone"], 1)
        selected = cli.selected_models(self.rows)
        self.assertNotIn("pool-failed", selected)
        self.assertIn("pool-recovered", selected)
        self.assertIn("standalone", selected)

    def test_watch_does_not_chat_probe_a_media_tier_member(self):
        # An image group has no chat turn to answer, so probing it would report a
        # failure and re-plan on every tick.
        self.rows.extend([
            {"model_name": "pool-image",
             "model_info": {"id": "pool-image", "mode": "image_generation",
                            "max_input_tokens": 400000}},
            {"model_name": "pool-embed",
             "model_info": {"id": "pool-embed", "mode": "embedding",
                            "max_input_tokens": 400000}},
        ])
        self.router["litellm_params"]["complexity_router_config"]["tiers"] = {
            "IMAGE": ["pool-image"], "SIMPLE": ["pool-primary", "pool-embed"],
        }
        self.assertEqual(
            cli.chat_solvers(self.rows, catalog={}), ["pool-primary"]
        )

    def test_a_not_chat_answer_is_reported_not_triaged(self):
        self.rows.append({
            "model_name": "pool-embed",
            "model_info": {"id": "pool-embed", "max_input_tokens": 400000},
        })
        real = cli.probe_with_usage

        def fake(litellm, name):
            if name == "pool-embed":
                return False, "not_chat", None
            return real(litellm, name)

        def triage(_litellm, _rows, name, **kwargs):
            self.assertNotEqual(name, "pool-embed")
            return [], "single_deployment"

        with mock.patch.object(cli, "probe_with_usage", side_effect=fake), \
                mock.patch.object(cli, "triage_deployments", side_effect=triage):
            code, output = self.refresh()

        self.assertEqual(code, 0)
        self.assertEqual(output["status"]["pool-embed"], "not_chat")

    def test_auto_keeps_min_tiers_when_only_one_text_tier_is_redundant(self):
        from auto_router_pool import tiers as tiers_mod

        self.rows.append({
            "model_name": "pool-budget",
            "model_info": {"id": "pool-budget-2", "max_input_tokens": 400000},
        })
        measured = {
            "auto": {
                tiers_mod.T_CHAT: [("pool-budget", "high")],
                tiers_mod.T_CODE: [("pool-primary", "medium")],
                tiers_mod.T_OPS: [("pool-primary", "high")],
            },
            "auto-classify": {"MEDIUM": [("pool-budget", "high")]},
            "auto-security": {"MEDIUM": [("pool-primary", "medium")]},
            "auto-advisor": {"MEDIUM": [("pool-budget", "high")]},
        }
        seen_min_tiers = []
        real_redundant = cli.redundant

        def spy(tier_map, units, gaps=None, *, min_tiers=1, router="auto"):
            seen_min_tiers.append(min_tiers)
            return real_redundant(tier_map, units, gaps, min_tiers=min_tiers, router=router)

        with mock.patch.object(cli, "routers", return_value=measured),                 mock.patch.object(cli, "redundant", side_effect=spy):
            code, _output = self.refresh("--apply")

        self.assertEqual(code, 0)
        self.assertIn(tiers_mod.MIN_TIERS, seen_min_tiers)
        published = self.router['litellm_params']['complexity_router_config']['tiers']
        self.assertEqual(published, {
            tiers_mod.T_CHAT: ['pool-budget'],
            tiers_mod.T_CODE: ['pool-primary'],
            tiers_mod.T_OPS: ['pool-primary'],
        })
        self.assertGreaterEqual(len(published), tiers_mod.MIN_TIERS)
        with mock.patch.object(cli, "routers", return_value=measured), \
                mock.patch.object(cli, 'redundant', side_effect=lambda tier_map, *a, **k: {}):
            bad_code, bad_output = self.refresh('--apply')
        # ADR 0026 partial fill still needs a fallback member per tier.
        # This fixture admits only one role model per tier contract, so no
        # partial tier can publish and the tick stays infeasible.
        self.assertNotEqual(bad_code, 0)
        self.assertEqual(bad_output["partial_plan"]["partial_tier_fills"], [])

    def test_incomplete_task_evidence_keeps_the_live_router(self):
        self.rows.append({
            "model_name": "pool-premium",
            "model_info": {
                "id": "pool-premium",
                "max_input_tokens": 400000,
                "mode": "chat",
                "supports_reasoning": True,
                "tool_calling": {
                    "status": "supported", "verified": True,
                    "method": "tool_roundtrip",
                },
            },
            "litellm_params": {"model": "openai/pool-premium"},
        })
        self.router["litellm_params"]["complexity_router_config"] = {
            "tiers": {"SIMPLE": ["pool-budget"]},
            "tier_model_configs": {"SIMPLE": [{
                "model_name": "pool-budget",
                "litellm_params": {"reasoning_effort": "medium"},
            }]},
            "default_model": "pool-budget",
        }
        code_score = {"pool-primary": 80.0, "pool-budget": 40.0, "pool-premium": 90.0}
        cache = {
            model: {"variants": {"max": {
                "index": score,
                "in": 1.0,
                "out": 2.0,
                "tasks": {"frontierCode20": score},
            }}}
            for model, score in code_score.items()
        }
        # Keep task measurements in the refresh response as well as the seed
        # cache; AA refreshes replace a stale cache entry with this live result.
        def variants_with_code(name, *args, **kwargs):
            return {
                "max": {
                    "index": code_score[name], "in": 1.0, "out": 2.0,
                    "tasks": {"frontierCode20": code_score[name]},
                }
            }, None
        self.addCleanup(mock.patch.object(
            cli.aa, "get_variants", side_effect=variants_with_code
        ).stop)
        patcher = mock.patch.object(
            cli.aa, "get_variants", side_effect=variants_with_code
        )
        patcher.start()
        # The fixed reference includes the task fields absent from the refresh.
        # The comparable current code vector therefore leaves all other required
        # dimensions uncovered, which should refuse this router instead of
        # substituting aggregate scores.
        from auto_router_pool.psychometrics import capture
        all_fields = dict(cli.TASK_DIMENSIONS)
        population = {
            model: {"max": {
                "index": score,
                "in": 1.0,
                "out": 2.0,
                "tasks": {
                    "frontierCode20": score,
                    "terminalBench41": score,
                    "omniscience": score,
                    "ifbench": score,
                    "gdpval": score,
                    "mmmuPro": score,
                    "hleDiamond": score,
                    "terminalBenchScience": score,
                },
            }}
            for model, score in code_score.items()
        }
        population.update({
            name: {"max": {"tasks": {
                field: score for field in all_fields.values()
            }}}
            for name, score in (("reference-a", 55.0), ("reference-b", 65.0))
        })
        base_form = capture(population, all_fields)
        (self.home / "auto-pool-score-base-form.json").write_text(json.dumps(base_form))
        (self.home / "auto-pool-aa-cache.json").write_text(json.dumps(cache))
        code, output = self.refresh("--apply")
        self.assertEqual(code, 0)
        self.assertNotIn("auto", output["refused_routers"])
        self.assertTrue(any(
            gap.get("router") == "auto"
            and gap.get("relaxed") == "task_scale_incomplete"
            and gap.get("missing_tiers")
            for gap in output["tier_gaps"]
        ))
        self.assertEqual(output["tier_plan"]["task_scale"]["auto"], 0)



class ProxyDiscoverRouterFilterTest(unittest.TestCase):
    def test_discover_excludes_managed_routers(self):
        from unittest import mock
        fake = mock.Mock()
        fake.get.return_value = {
            "data": [
                {"id": "auto"},
                {"id": "auto-classify"},
                {"id": "my-custom-router"},
                {"id": "claude-opus-5-5"},
            ]
        }
        self.assertEqual(
            cli.discover(fake),
            ["claude-opus-5-5", "my-custom-router"],
        )
        self.assertEqual(
            cli.discover(fake, router_names={"auto", "auto-classify", "my-custom-router"}),
            ["claude-opus-5-5"],
        )




class FilteredStaticRoutersTest(unittest.TestCase):
    def test_static_router_names_are_filtered_even_without_exclude_set(self):
        result = cli.filtered(["auto", "auto-strix", "gpt-5"])
        self.assertEqual(result, ["gpt-5"])




class LiveFallbackDispatchTest(unittest.TestCase):
    """The host wrapper is now a flag, so only one script has to be scheduled."""

    def test_live_fallbacks_delegates_to_the_packaged_sanitizer(self):
        import tempfile
        from pathlib import Path
        from unittest import mock

        env = Path(tempfile.mkdtemp()) / "gateway.env"
        env.write_text("LITELLM_MASTER_KEY=test-key\n")
        seen = {}

        def fake_main(argv):
            seen["argv"] = argv
            return 0

        with mock.patch("auto_router_pool.live.main", fake_main):
            code = cli.run(cli.parse_args(
                ["--live-fallbacks", "--apply", "--env-file", str(env)]
            ))

        self.assertEqual(code, 0)
        self.assertIn("--apply", seen["argv"])
        self.assertIn("--base-url", seen["argv"])
        self.assertIn(str(env), seen["argv"])

    def test_a_preview_run_forwards_no_apply_flag(self):
        import tempfile
        from pathlib import Path
        from unittest import mock

        env = Path(tempfile.mkdtemp()) / "gateway.env"
        env.write_text("LITELLM_MASTER_KEY=test-key\n")
        seen = {}

        def fake_main(argv):
            seen["argv"] = argv
            return 0

        with mock.patch("auto_router_pool.live.main", fake_main):
            cli.run(cli.parse_args(["--live-fallbacks", "--env-file", str(env)]))

        self.assertNotIn("--apply", seen["argv"])


class OAuthStateTest(unittest.TestCase):
    def test_save_state_persists_and_clears_oauth_exhausted(self):
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "auto-pool-state.json"
            cli.save_state(
                path, "fp-1", {"m": "h"},
                oauth_exhausted=["gpt-6-astra", "claude-opus-5-5"],
                oauth_exhausted_deployments=["dep-2", "dep-1"],
            )
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["oauth_exhausted"], ["claude-opus-5-5", "gpt-6-astra"])
            self.assertEqual(saved["oauth_exhausted_deployments"], ["dep-1", "dep-2"])

            cli.save_state(
                path, "fp-1", {"m": "h"},
                oauth_exhausted=[],
                oauth_exhausted_deployments=[],
            )
            cleared = json.loads(path.read_text(encoding="utf-8"))
            self.assertNotIn("oauth_exhausted", cleared)
            self.assertNotIn("oauth_exhausted_deployments", cleared)

    def test_cliproxy_oauth_exhausted_ids_retains_previous_ids_on_probe_exception(self):
        from unittest import mock

        rows = [
            {
                "model_name": "claude-opus-5-5",
                "litellm_params": {
                    "model": "openai/claude-opus-5-5",
                    "litellm_credential_name": cli.CLIPROXY_CREDENTIAL,
                },
                "model_info": {"id": "dep-claude", "blocked": False},
            },
        ]
        settings = cli.Settings()
        with mock.patch("auto_router_pool.cli.probe_cliproxy_oauth_quotas", side_effect=OSError("timeout")):
            retained = cli.cliproxy_oauth_exhausted_ids(
                rows, settings, previous_ids=["dep-claude", "dep-gone"]
            )
            empty = cli.cliproxy_oauth_exhausted_ids(rows, settings)
        self.assertEqual(retained, {"dep-claude"})
        self.assertEqual(empty, set())



class OAuthQuotaStateSeparationTest(unittest.TestCase):
    def test_oauth_quota_observation_persists_independently_of_state_fingerprint(self):
        import json
        import tempfile
        from unittest import mock
        with tempfile.TemporaryDirectory() as home:
            home_path = Path(home)
            state_path = home_path / "state.json"
            state = {
                "fingerprint": "fp-old",
                "scores": {},
                "checked_at": "2026-12-21T00:00:00+00:00",
                "oauth_exhausted_deployments": ["dep-state"],
            }
            state_path.write_text(json.dumps(state))
            # Before any quota state file exists, fall back to state.json (non-empty).
            self.assertEqual(cli._load_oauth_quota_ids(home_path, state), ["dep-state"])
            # Saving a confirmed exhaustion writes oauth-quota-state.json without touching state.json.
            self.assertTrue(cli._save_oauth_quota_ids(home_path, ["dep-d"]))
            self.assertEqual(cli._load_oauth_quota_ids(home_path, state), ["dep-d"])
            self.assertEqual(cli.load_json(state_path)["fingerprint"], "fp-old")
            self.assertEqual(cli.load_json(state_path)["oauth_exhausted_deployments"], ["dep-state"])
            # A newer state.json timestamp supersedes an older quota observation file
            # (for example if quota file write failed before save_state() succeeded).
            newer_state = {
                "checked_at": "2099-01-01T00:00:00+00:00",
                "oauth_exhausted_deployments": ["dep-newer"],
            }
            self.assertEqual(cli._load_oauth_quota_ids(home_path, newer_state), ["dep-newer"])
            # Write failure returns False to caller.
            with mock.patch("auto_router_pool.cli.jsonstore.write_atomic", return_value=False):
                self.assertFalse(cli._save_oauth_quota_ids(home_path, ["dep-x"]))

    def test_failed_oauth_probe_sets_observed_false_so_stale_ids_are_not_restamped(self):
        from unittest import mock
        rows = [{
            "model_name": "claude-opus-5-5",
            "litellm_params": {"model": "openai/claude-opus-5-5", "litellm_credential_name": cli.CLIPROXY_CREDENTIAL},
            "model_info": {"id": "dep-claude", "blocked": False},
        }]
        status = {}
        with mock.patch("auto_router_pool.cli.probe_cliproxy_oauth_quotas", side_effect=OSError("timeout")):
            retained = cli.cliproxy_oauth_exhausted_ids(
                rows, cli.Settings(), previous_ids=["dep-claude"], probe_status=status,
            )
        self.assertEqual(retained, {"dep-claude"})
        self.assertFalse(status.get("observed"))

    def test_all_blocked_cliproxy_deployments_retain_previous_ids_and_do_not_observe_empty(self):
        rows = [{
            "model_name": "claude-opus-5-5",
            "litellm_params": {"model": "openai/claude-opus-5-5", "litellm_credential_name": cli.CLIPROXY_CREDENTIAL},
            "model_info": {"id": "dep-claude", "blocked": True},
        }]
        status = {}
        retained = cli.cliproxy_oauth_exhausted_ids(
            rows, cli.Settings(), previous_ids=["dep-claude", "dep-removed"], probe_status=status,
        )
        self.assertEqual(retained, {"dep-claude"})
        self.assertFalse(status.get("observed"))
        # When no CLIProxy deployments exist at all, empty result IS observed.
        empty_status = {}
        empty_result = cli.cliproxy_oauth_exhausted_ids(
            [], cli.Settings(), previous_ids=["dep-claude"], probe_status=empty_status,
        )
        self.assertEqual(empty_result, set())
        self.assertTrue(empty_status.get("observed"))


class CapacityReportTest(unittest.TestCase):
    """Usable RPM/TPM before and after a plan, over the same registry rows."""

    ROWS = [
        {"model_name": "a", "model_info": {"id": "a1", "rpm": 10, "tpm": 100},
         "litellm_params": {"model": "openai/a", "litellm_credential_name": "k"}},
        {"model_name": "b", "model_info": {"id": "b1", "blocked": True, "rpm": 50},
         "litellm_params": {"model": "openai/b", "litellm_credential_name": "k"}},
        {"model_name": "c", "model_info": {"id": "c1"},
         "litellm_params": {"model": "openai/c", "litellm_credential_name": "k", "rpm": 7}},
        {"model_name": "d", "model_info": {"id": "d1"},
         "litellm_params": {"model": "openai/d", "litellm_credential_name": "k"}},
    ]

    def test_router_members_reads_every_entry_shape(self):
        found = cli.router_members({
            "auto": {"x": [("a", "high"), "c", {"model_name": "d"}, ("", None)]},
            "empty": {},
        })
        self.assertEqual(found, {"auto": {"a", "c", "d"}, "empty": set()})

    def test_group_capacity_is_per_group(self):
        self.assertEqual(
            cli.group_capacity(self.ROWS, ["a", "b", "c"]),
            {"a": (10.0, 100.0), "b": (0.0, 0.0), "c": (7.0, 0.0)},
        )

    def test_cooled_deployments_add_no_capacity(self):
        rows = cli.unavailable_rows(self.ROWS, {"a1"})
        self.assertTrue(rows[0]["model_info"]["blocked"])
        self.assertNotIn("blocked", self.ROWS[0]["model_info"])
        self.assertEqual(cli.group_capacity(rows, ["a"]), {"a": (0.0, 0.0)})
        self.assertEqual(cli.unavailable_rows(self.ROWS, ()), self.ROWS)

    def test_policy_in_env_file_reaches_the_planner_and_watch_fingerprint(self):
        from auto_router_pool import assign, limits, pool, tiers

        before = pool.fingerprint([], [])
        with TemporaryDirectory() as home, mock.patch.dict(os.environ, {}, clear=True):
            path = Path(home) / "policy.json"
            path.write_text(json.dumps({
                "capacity_min_turns": 7, "capacity_min_minutes": 1,
                "capacity_headroom": 0.5, "tier_min_members": 4, "min_tiers": 3,
            }))
            env = Path(home) / "env"
            env.write_text(f"AUTO_POOL_POLICY={path}\nLITELLM_MASTER_KEY=fixture\n")

            def inspect(args, settings):
                self.assertEqual(limits.MIN_TURNS, 7)
                self.assertEqual(tiers.MIN_TIERS, 3)
                from contextvars import Context
                self.assertEqual(Context().run(pool.fingerprint, [], []), before)
                self.assertTrue(assign._capacity_measured({"rpm": 2, "turns": 7}))
                self.assertEqual(limits.usable_capacity(self.ROWS, ["a"])["rpm"], 5)
                self.assertIn("a", limits.observed_limits([
                    {"model_group": "a", "status": "success", "startTime": 100},
                ]))
                receipts = []
                tiers._frontier("a", "a", "a", {"a": {}}, None, relaxations=receipts)
                self.assertEqual(receipts[0]["want"], 4)
                self.assertNotEqual(pool.fingerprint([], []), before)
                return 0

            with mock.patch.object(cli, "_run_locked", side_effect=inspect) as run:
                self.assertEqual(cli.main(["--env-file", str(env), "--home", home]), 0)
                run.assert_called_once()
        self.assertEqual(pool.fingerprint([], []), before)

    def test_routing_policy_version_changes_watch_fingerprint(self):
        # An objective change (ADR 0034/0035) moves no catalogue row and no
        # policy value; the version in the fingerprint is what forces the
        # watch tick to re-plan instead of serving the old objective plan.
        from auto_router_pool import pool

        before = pool.fingerprint([], [])
        with mock.patch.object(pool, "ROUTING_POLICY_VERSION",
                               pool.ROUTING_POLICY_VERSION + 1):
            self.assertNotEqual(pool.fingerprint([], []), before)
        self.assertEqual(pool.fingerprint([], []), before)

    def test_bad_policy_in_env_file_stops_before_the_gateway(self):
        with TemporaryDirectory() as home, mock.patch.dict(os.environ, {}, clear=True):
            env = Path(home) / "env"
            env.write_text(f"AUTO_POOL_POLICY={home}/missing.json\n", encoding="utf-8")
            with redirect_stdout(io.StringIO()) as out, mock.patch.object(cli, "Client") as client:
                self.assertEqual(cli.main(["--env-file", str(env), "--home", home]), 2)
                client.assert_not_called()
            self.assertEqual(json.loads(out.getvalue())["error"], "policy_unloaded")

    def test_before_and_after_name_blocked_and_unmeasured(self):
        report = cli.capacity_report(
            self.ROWS,
            {"auto": {"t": [("b", "high"), ("d", "high")]}},
            {"auto": {"t": [("a", "high"), ("c", "high")]}, "new": {"t": [("d", None)]}},
        )
        self.assertEqual(report["auto"]["before"]["rpm"], 0)
        self.assertEqual(report["auto"]["before"]["blocked"], ["b1"])
        self.assertEqual(report["auto"]["before"]["unmeasured"], ["d1"])
        self.assertEqual(
            (report["auto"]["after"]["rpm"], report["auto"]["after"]["tpm"]), (17, 100),
        )
        self.assertEqual(report["new"]["before"]["rpm"], 0)
        self.assertEqual(report["new"]["after"]["unmeasured"], ["d1"])





class RefreshLockWaitTest(unittest.TestCase):
    """The hourly catalogue sync must queue behind a watch tick, not skip."""

    def test_acquire_waits_for_the_holder_then_takes_the_lock(self):
        import fcntl
        import threading

        with TemporaryDirectory() as home:
            path = Path(home) / "auto-pool-refresh.lock"
            path.touch()
            with path.open("r") as holder, path.open("r") as waiter:
                fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
                # No wait budget: the watch tick's own behaviour, skip at once.
                self.assertFalse(cli.acquire_refresh_lock(waiter, 0))
                threading.Timer(
                    0.2, fcntl.flock, args=(holder, fcntl.LOCK_UN)
                ).start()
                started = time.monotonic()
                self.assertTrue(cli.acquire_refresh_lock(waiter, 5))
                self.assertGreaterEqual(time.monotonic() - started, 0.15)

    def test_acquire_gives_up_after_the_wait_budget(self):
        import fcntl

        with TemporaryDirectory() as home:
            path = Path(home) / "auto-pool-refresh.lock"
            path.touch()
            with path.open("r") as holder, path.open("r") as waiter:
                fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
                started = time.monotonic()
                self.assertFalse(cli.acquire_refresh_lock(waiter, 0.3))
                self.assertLess(time.monotonic() - started, 2)


if __name__ == "__main__":
    unittest.main()
