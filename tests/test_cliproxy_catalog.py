"""Tests for credential-bound full CLIProxyAPI catalogue reconciliation."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from auto_router_pool import cliproxy_catalog
from auto_router_pool.cliproxy_catalog import (
    CatalogSyncError,
    Config,
    _reconcile,
    credential_row,
    model_ids,
    plan,
    sync,
)


CREDENTIAL = [{"credential_name": "shared", "credential_values": {"api_key": "masked"}}]
CONFIG = Config("shared", "openai", "http://host.docker.internal:8317", 2, 10)


def test_model_ids_deduplicates_cards_without_suffix_filtering():
    """All IDs remain eligible while duplicate cards collapse deterministically."""
    assert model_ids(["gpt-6.2-sol", {"id": "gpt-6.2-sol"}, {"id": "gemini-4-argon"}]) == [
        "gpt-6.2-sol", "gemini-4-argon"
    ]


def test_credential_row_requires_exactly_one_saved_credential():
    """Missing and duplicate LiteLLM credentials fail closed."""
    try:
        credential_row([], "shared")
    except CatalogSyncError as error:
        assert "missing_or_ambiguous" in str(error)
    else:
        raise AssertionError("missing credential was accepted")
    try:
        credential_row(CREDENTIAL * 2, "shared")
    except CatalogSyncError as error:
        assert "missing_or_ambiguous" in str(error)
    else:
        raise AssertionError("duplicate credential was accepted")


def test_plan_uses_exact_identity_not_public_name():
    """A same-name deployment on another credential does not satisfy the route."""
    existing = [{
        "model_name": "gpt-6.2-sol",
        "litellm_params": {
            "model": "openai/gpt-6.2-sol", "custom_llm_provider": "openai",
            "api_base": "https://api.example/v1", "litellm_credential_name": "foreign",
        }, "model_info": {"id": "foreign-id"},
    }]
    result = plan(existing, ["gpt-6.2-sol"], CREDENTIAL, CONFIG)
    assert result["created"] == 1
    body = result["actions"][0]["body"]
    assert body["model_name"] == "gpt-6.2-sol"
    assert body["litellm_params"]["litellm_credential_name"] == "shared"
    assert body["litellm_params"]["api_base"] == "http://host.docker.internal:8317/v1"


def test_alias_projection_cannot_rename_or_retire_a_live_canonical_group():
    """An alias sharing a deployment UUID cannot become another model's public identity."""
    real = {"model_name": "current", "litellm_params": {"model": "openai/current"},
            "model_info": {"id": "shared", "mode": "chat"}}
    alias = {**real, "model_name": "retired-name"}
    for rows in ([alias, real], [real, alias]):
        report = plan(rows, ["current"], CREDENTIAL, CONFIG, retired={"retired-name"})
        assert report["actions"][0]["body"]["model_name"] == "current"
        assert report["omitted"] == []
    declared = plan([alias], ["current"], CREDENTIAL, CONFIG, aliases={"retired-name"})
    assert declared["actions"][0]["body"]["model_name"] == "current"


def test_public_sync_reads_alias_sources_once_and_refuses_unreadable_settings():
    """Canonical naming must use the gateway redirect map, never a projected alias row."""
    alias = {"model_name": "retired-name", "litellm_params": {"model": "openai/current"},
             "model_info": {"id": "shared", "mode": "chat"}}
    for settings in ({"current_values": {"model_group_alias": {"retired-name": "current"}}},
                     {"error_status": 503}):
        client = Mock()
        client.get.side_effect = lambda path: {"credentials": CREDENTIAL} if path == "/credentials" else settings
        discover = Mock(return_value=["current"])
        with TemporaryDirectory() as home, patch.dict("os.environ", {
                "CLIPROXY_CREDENTIAL": "shared", "CLIPROXY_PROVIDER": "openai",
                "CLIPROXY_BASE": CONFIG.api_base}):
            report = sync(client, Path(home), [alias], discover=discover)
        if "error_status" in settings:
            assert report == {"skipped": "router_settings_unavailable"}
            discover.assert_not_called()
        else:
            assert report["actions"][0]["body"]["model_name"] == "current"
        assert [call.args[0] for call in client.get.call_args_list].count("/router/settings") == 1
        client.post.assert_not_called()


def test_chat_route_does_not_inherit_a_batch_public_group():
    """The same upstream on a batch route is not a chat-group identity."""
    chat = {"model_name": "model", "litellm_params": {"model": "openai/model"},
            "model_info": {"id": "chat", "mode": "chat", "base_model": "model"}}
    batch = {"model_name": "model-batch", "litellm_params": {"model": "openai/model"},
             "model_info": {"id": "batch", "mode": "batch", "base_model": "model-batch"}}
    for existing in ([chat, batch], [batch, chat]):
        result = plan(existing, ["model"], CREDENTIAL, CONFIG)
        assert result["actions"][0]["body"]["model_name"] == "model"
        assert batch["model_info"]["mode"] == "batch"


def test_batch_only_upstream_does_not_define_the_new_chat_group():
    """An operator's non-chat group is not silently given a chat sibling."""
    existing = [{"model_name": "batch-only", "litellm_params": {"model": "openai/model"},
                 "model_info": {"id": "batch", "mode": "batch", "base_model": "batch-only"}}]
    result = plan(existing, ["model"], CREDENTIAL, CONFIG)
    assert result["actions"][0]["body"]["model_name"] == "model"


def test_id_only_listing_does_not_claim_chat_operation():
    """Discovery of an identifier is not evidence that its endpoint serves chat."""
    result = plan([], ["unknown"], CREDENTIAL, CONFIG)
    assert "mode" not in result["actions"][0]["body"]["model_info"]


def test_explicit_card_operation_is_preserved_without_name_inference():
    """Operation comes from a card field, including for misleading public IDs."""
    result = plan([], [{"id": "sounds-like-chat", "mode": "image_generation"}], CREDENTIAL, CONFIG)
    assert result["actions"][0]["body"]["model_info"]["mode"] == "image_generation"


def test_nonchat_card_cannot_reuse_existing_chat_public_group():
    """Matching upstream IDs do not make incompatible operation groups interchangeable."""
    existing = [{"model_name": "model", "litellm_params": {"model": "openai/model"},
                 "model_info": {"id": "chat", "mode": "chat", "base_model": "model"}}]
    result = plan(existing, [{"id": "model", "mode": "image_generation"}], CREDENTIAL, CONFIG)
    body = result["actions"][0]["body"]
    assert body["model_name"] == "model-image-generation"
    assert body["model_info"]["mode"] == "image_generation"


def test_plan_preserves_manual_same_transport_route():
    """A manual route with exact identity is left untouched and not duplicated."""
    existing = [{
        "model_name": "manual",
        "litellm_params": {
            "model": "openai/gpt-6.2-sol", "custom_llm_provider": "openai",
            "api_base": "http://host.docker.internal:8317/v1", "litellm_credential_name": "shared",
        }, "model_info": {"id": "manual-id"},
    }]
    result = plan(existing, ["gpt-6.2-sol"], CREDENTIAL, CONFIG)
    assert result["created"] == 0
    assert result["actions"] == []


def test_owned_missing_operation_is_reconciled_without_recreating_or_erasing_metadata():
    """Only an owned exact deployment can receive a newly observed operation."""
    card = {"id": "image", "mode": "image_generation"}
    body = plan([], ["image"], CREDENTIAL, CONFIG)["actions"][0]["body"]
    row = dict(body, model_info=dict(body["model_info"], id="old-id", blocked=True, note="preserve"))
    result = plan([row], [card], CREDENTIAL, CONFIG)
    action = result["actions"][0]
    assert action["action"] == "update"
    assert result["created"] == 0
    assert "blocked" not in action["body"]["model_info"]
    client = Mock()
    client.patch.return_value = {}
    updated = dict(row, model_info=dict(row["model_info"], mode="image_generation"))
    client.get.return_value = {"data": [updated]}
    applied = _reconcile(client, [row], CREDENTIAL, CONFIG, [card], apply=True)
    assert applied["applied"] == 1
    client.post.assert_not_called()
    client.patch.assert_called_once_with("/model/old-id/update", {"model_info": {"mode": "image_generation"}})
    assert plan([updated], [card], CREDENTIAL, CONFIG)["actions"] == []
    assert "mode" not in row["model_info"]


def test_operation_updates_are_bounded_and_do_not_overwrite_group_contracts():
    """An unknown owned sibling cannot change the meaning of a pinned chat group."""
    cards = [{"id": name, "mode": "image_generation"} for name in ("a", "b", "c")]
    initial = plan([], ["a", "b", "c"], CREDENTIAL,
                   Config("shared", "openai", CONFIG.api_base, 3, 10))
    rows = [dict(action["body"], model_info=dict(action["body"]["model_info"], id=str(i)))
            for i, action in enumerate(initial["actions"])]
    result = plan(rows, cards, CREDENTIAL, CONFIG)
    assert result["selected"] == 2
    assert result["created"] == 0
    assert result["pending"] == 1
    sibling = {"model_name": "a", "model_info": {"id": "manual", "mode": "chat"}}
    blocked = plan(rows + [sibling], cards, CREDENTIAL, CONFIG)
    assert not any(action["upstream"] == "a" for action in blocked["actions"])
    assert blocked["conflicts"][0]["upstream"] == "a"
    assert plan(rows, cards, CREDENTIAL, CONFIG, banned={"a", "b", "c"})["actions"] == []
    conflicting = [cards[0], {"id": "b", "mode": "chat"}]
    siblings = [rows[0], dict(rows[1], model_name="a")]
    proposed_conflict = plan(siblings, conflicting, CREDENTIAL, CONFIG)
    assert proposed_conflict["actions"] == []
    assert len(proposed_conflict["conflicts"]) == 2


def test_manual_and_conflicting_operations_are_reported_without_rewrites():
    """A card cannot authorize taking ownership or changing a declared operation."""
    card = {"id": "image", "mode": "image_generation"}
    body = plan([], ["image"], CREDENTIAL, CONFIG)["actions"][0]["body"]
    for owned, mode in ((False, None), (False, "chat"), (True, "chat")):
        info = dict(body["model_info"], id="existing")
        if not owned:
            info.pop(cliproxy_catalog.OWNER_MARKER)
        if mode:
            info["mode"] = mode
        row = dict(body, model_info=info)
        client = Mock()
        report = _reconcile(client, [row], CREDENTIAL, CONFIG, [card], apply=True)
        assert report["actions"] == []
        assert report["errors"][0]["error"] == "operation_metadata_conflict"
        client.post.assert_not_called()
        client.patch.assert_not_called()


def test_owned_operation_update_failure_does_not_count_as_applied():
    """A refused PATCH is reported without retrying registration or deleting the route."""
    body = plan([], ["image"], CREDENTIAL, CONFIG)["actions"][0]["body"]
    row = dict(body, model_info=dict(body["model_info"], id="old-id"))
    client = Mock()
    client.patch.return_value = {"error_status": 503}
    report = _reconcile(client, [row], CREDENTIAL, CONFIG,
                        [{"id": "image", "mode": "image_generation"}], apply=True)
    assert report["applied"] == 0
    assert report["errors"][0]["error"] == "update_503"
    client.post.assert_not_called()
    client.get.assert_not_called()


def test_plan_rotates_bounded_window_and_reports_pending():
    """A small cap eventually visits every discovered ID instead of dropping the tail."""
    result = plan([], ["a", "b", "c"], CREDENTIAL, CONFIG, cursor=0)
    assert result["selected"] == 2
    assert result["pending"] == 1
    next_result = plan([], ["a", "b", "c"], CREDENTIAL, CONFIG, cursor=result["next_cursor"])
    assert next_result["actions"][0]["upstream"] == "c"


def test_plan_refuses_registry_overflow():
    """The registry ceiling is a hard constraint, not a truncation reason."""
    try:
        plan([{}] * 11, ["new"], CREDENTIAL, Config("shared", "openai", CONFIG.api_base, 2, 10))
    except CatalogSyncError as error:
        assert "ceiling" in str(error)
    else:
        raise AssertionError("registry ceiling was ignored")


def test_sync_reports_write_failure_without_deleting_anything():
    """A failed create is reported truthfully and never triggers cleanup."""
    client = Mock()
    client.post.return_value = {"error_status": 503}
    report = _reconcile(client, [], CREDENTIAL, CONFIG, ["gpt-6.2-sol"], apply=True)
    assert report["applied"] == 0
    assert report["errors"] == [{"upstream": "gpt-6.2-sol", "error": "create_503"}]
    assert not any(call.args[0] == "/model/delete" for call in client.method_calls)


def test_sync_requires_exact_readback_identity():
    """A created ID is not counted until its exact route is read back."""
    client = Mock()
    client.post.return_value = {"model_id": "new-id"}
    client.get.return_value = {"data": [{"model_info": {"id": "new-id"}}]}
    report = _reconcile(client, [], CREDENTIAL, CONFIG, ["gpt-6.2-sol"], apply=True)
    assert report["applied"] == 0
    assert report["errors"][0]["error"] == "deployment_readback_mismatch"


def test_sync_verifies_exact_created_route():
    """A complete readback records exactly one applied deployment."""
    client = Mock()
    client.post.return_value = {"model_id": "new-id"}
    client.get.side_effect = lambda path: {"data": [{
        "model_name": "gpt-6.2-sol",
        "model_info": {"id": "new-id", "mode": "chat", "base_model": "gpt-6.2-sol",
                       "litellm_provider": "openai", "cliproxy_route_sync": "cliproxy-route-sync-v1",
                       "cliproxy_upstream_model": "gpt-6.2-sol"},
        "litellm_params": {"model": "openai/gpt-6.2-sol", "custom_llm_provider": "openai",
                           "api_base": "http://host.docker.internal:8317/v1",
                           "litellm_credential_name": "shared", "order": 1},
    }]}
    report = _reconcile(client, [], CREDENTIAL, CONFIG, ["gpt-6.2-sol"], apply=True)
    assert report["applied"] == 1
    assert report["verified"] == ["new-id"]


def test_created_route_requires_readback_of_the_declared_operation():
    """A matching transport cannot certify an image card read back as chat or unknown."""
    card = {"id": "image", "mode": "image_generation"}
    body = plan([], [card], CREDENTIAL, CONFIG)["actions"][0]["body"]
    for mode in (None, "chat", "image_generation"):
        row = dict(body, model_info=dict(body["model_info"], id="new-id"))
        if mode is None:
            row["model_info"].pop("mode")
        else:
            row["model_info"]["mode"] = mode
        client = Mock()
        client.post.return_value = {"model_id": "new-id"}
        client.get.return_value = {"data": [row]}
        report = _reconcile(client, [], CREDENTIAL, CONFIG, [card], apply=True)
        assert report["applied"] == int(mode == "image_generation")
        assert bool(report["errors"]) == (mode != "image_generation")


def test_sync_rechecks_readback_without_repeating_create():
    """A delayed registry view is re-read, never repaired by another create."""
    body = plan([], ["new"], CREDENTIAL, CONFIG)["actions"][0]["body"]
    row = dict(body, model_info=dict(body["model_info"], id="new-id"))
    client = Mock()
    client.post.return_value = {"model_id": "new-id"}
    client.get.side_effect = [{"data": []}, {"data": [row]}]
    report = _reconcile(client, [], CREDENTIAL, CONFIG, ["new"], apply=True)
    assert report["applied"] == 1
    assert report["errors"] == []
    assert client.get.call_count == 2
    client.post.assert_called_once_with("/model/new", body)


def test_reconciliation_converges_without_revisiting_existing_prefix():
    """A second scheduled tick can create the tail after earlier creates exist."""
    first = plan([], ["a", "b", "c"], CREDENTIAL, CONFIG)
    rows = [dict(action["body"], model_info=dict(action["body"]["model_info"], id=str(index)))
            for index, action in enumerate(first["actions"])]
    second = plan(rows, ["a", "b", "c"], CREDENTIAL, CONFIG)
    assert [action["upstream"] for action in second["actions"]] == ["c"]
    assert second["pending"] == 0


def test_public_sync_uses_explicit_trusted_transport_and_saved_identity():
    """Legacy private routes cannot override a validated explicit configuration."""
    client = Mock()
    client.get.return_value = {"credentials": CREDENTIAL}
    discover = Mock(return_value=["gpt-6.2-sol"])
    rows = [{"model_name": "legacy", "litellm_params": {
        "litellm_credential_name": "shared", "custom_llm_provider": "gemini",
        "model": "gemini/legacy", "api_base": "http://192.0.2.1:8317/v1beta",
    }, "model_info": {"id": "old"}}]
    with TemporaryDirectory() as home, patch.dict("os.environ", {
        "CLIPROXY_CREDENTIAL": "shared", "CLIPROXY_PROVIDER": "openai",
        "CLIPROXY_BASE": CONFIG.api_base,
    }):
        report = sync(client, Path(home), rows, discover=discover, targets=["gpt-6.2-sol"])
    assert len(report["actions"]) == 1
    assert report["actions"][0]["body"]["litellm_params"]["custom_llm_provider"] == "openai"
    client.post.assert_not_called()
    discover.assert_called_once()


def test_target_missing_is_not_reported_as_unchanged():
    """An absent advertised ID remains an actionable target error."""
    report = _reconcile(Mock(), [], CREDENTIAL, CONFIG, ["other"], targets=["missing"])
    assert report["errors"] == [{"upstream": "missing", "error": "target_not_discovered"}]


def test_invalid_transport_refuses_before_using_saved_credential():
    """Untrusted endpoints cannot receive the stored credential during discovery."""
    client = Mock()
    client.get.return_value = {"credentials": CREDENTIAL}
    discover = Mock()
    with TemporaryDirectory() as home, patch.dict("os.environ", {
        "CLIPROXY_CREDENTIAL": "shared", "CLIPROXY_PROVIDER": "openai",
        "CLIPROXY_BASE": "http://192.0.2.1:8317",
    }):
        report = sync(client, Path(home), [], discover=discover)
    assert report["skipped"] == "CLIProxyAPI_transport_is_not_trusted"
    discover.assert_not_called()


def test_invalid_runtime_limits_persist_a_refusal_before_credential_access():
    """Bad operator configuration cannot crash the tick or leave a stale success report."""
    import json

    for variable in ("CLIPROXY_MAX_PER_RUN", "CLIPROXY_MAX_REGISTRY"):
        for value in ("zero", "0", "-1"):
            client = Mock()
            discover = Mock()
            with TemporaryDirectory() as home, patch.dict("os.environ", {variable: value}):
                report = sync(client, Path(home), [], discover=discover)
                assert report == {"skipped": "catalogue_validation_failed"}
                assert json.loads((Path(home) / "cliproxy-catalog-sync-report.json").read_text()) == report
            client.get.assert_not_called()
            client.post.assert_not_called()
            discover.assert_not_called()


def test_runtime_limits_are_positive_integers_and_have_defaults():
    """Bad work limits refuse configuration rather than silently changing scope."""
    assert Config.from_env({}).max_per_run == 32
    assert Config.from_env({"CLIPROXY_MAX_PER_RUN": " "}).max_per_run == 32
    assert Config.from_env({"CLIPROXY_MAX_PER_RUN": "3", "CLIPROXY_MAX_REGISTRY": "40"}).max_registry == 40
    for value in ("zero", "0", "-1"):
        try:
            Config.from_env({"CLIPROXY_MAX_PER_RUN": value})
        except CatalogSyncError:
            pass
        else:
            raise AssertionError("invalid work cap was accepted")


def test_invalid_transport_provider_cursor_and_empty_catalogue_refuse():
    """Unsafe inputs cannot produce a partial or guessed registration plan."""
    cases = [
        (Config("shared", "unknown", CONFIG.api_base), ["new"], 0),
        (Config("shared", "openai", "file:///tmp/proxy"), ["new"], 0),
        (Config("shared", "openai", "http://user:pass@localhost:8317"), ["new"], 0),
        (CONFIG, ["new"], -1),
        (CONFIG, [], 0),
    ]
    for config, ids, cursor in cases:
        try:
            plan([], ids, CREDENTIAL, config, cursor=cursor)
        except CatalogSyncError:
            pass
        else:
            raise AssertionError("invalid catalogue configuration was accepted")
    assert model_ids([None, {}, {"id": 1}, " ", {"id": " valid "}]) == ["valid"]


def test_registry_ceiling_counts_alias_ids_once_but_unknown_rows_individually():
    """Alias projections do not consume deployment capacity; unidentified rows do."""
    config = Config("shared", "openai", CONFIG.api_base, 2, 2)
    projection = {"model_info": {"id": "one"}}
    assert plan([projection, projection], ["new"], CREDENTIAL, config)["created"] == 1
    try:
        plan([projection, {}], ["new"], CREDENTIAL, config)
    except CatalogSyncError as error:
        assert str(error) == "registry ceiling would be exceeded"
    else:
        raise AssertionError("unidentified row was ignored at registry ceiling")


def test_same_tail_upstreams_share_public_group_without_numeric_suffix():
    """Two provider paths with one tail are two deployments of one public model."""
    rows = [{"model_name": "tail", "litellm_params": None,
             "model_info": {"id": "existing"}},
            {"model_name": "unrelated", "litellm_params": {"model": None},
             "model_info": {"id": "unrelated"}}]
    result = plan(rows, ["publisher/tail", "other/tail"], CREDENTIAL, CONFIG)
    assert [action["body"]["model_name"] for action in result["actions"]] == ["tail", "tail"]
    assert rows[0]["model_name"] == "tail"


def test_route_base_preserves_provider_api_suffixes():
    """Already-qualified paths never acquire a duplicate version segment."""
    for provider, base in (("openai", CONFIG.api_base + "/v1"),
                           ("gemini", CONFIG.api_base + "/v1beta")):
        result = plan([], ["new"], CREDENTIAL, Config("shared", provider, base))
        assert result["actions"][0]["body"]["litellm_params"]["api_base"] == base


def test_create_failures_missing_ids_and_invalid_readback_never_count_as_applied():
    """Only a complete exact registry match can certify a successful create."""
    for response, category in (
        (None, "create_failed"),
        ({"error_status": "unreachable"}, "create_failed"),
        ({"model_info": {}}, "missing_id"),
        ({"model_id": 123}, "missing_id"),
    ):
        client = Mock()
        client.post.return_value = response
        report = _reconcile(client, [], CREDENTIAL, CONFIG, lambda: ["new"], apply=True)
        assert report["applied"] == 0
        assert report["errors"][0]["error"] == category
        client.get.assert_not_called()
    client = Mock()
    client.post.return_value = {"model_info": {"id": "created"}}
    client.get.return_value = {"error_status": 503}
    report = _reconcile(client, [], CREDENTIAL, CONFIG, ["new"], apply=True)
    assert report["applied"] == 0
    assert report["errors"][0]["error"] == "deployment_readback_invalid"
    assert client.get.call_count == 2


def test_present_routes_do_not_trigger_writes_during_apply():
    """Applying an already-reconciled catalogue does not create or update rows."""
    body = plan([], ["new"], CREDENTIAL, CONFIG)["actions"][0]["body"]
    row = dict(body, model_info=dict(body["model_info"], id="existing"))
    client = Mock()
    report = _reconcile(client, [row], CREDENTIAL, CONFIG, ["new"], apply=True)
    assert report["applied"] == 0
    assert report["errors"] == []
    client.post.assert_not_called()
    client.get.assert_not_called()


def test_public_sync_requires_readable_unique_saved_credentials_and_persists_refusal():
    """A preview refusal is recorded without invoking authenticated discovery."""
    for response, category in (
        ({"error_status": 503}, "credentials_unavailable"),
        ({"credentials": []}, "credential_missing_or_ambiguous"),
        ({"credentials": CREDENTIAL * 2}, "credential_missing_or_ambiguous"),
    ):
        with TemporaryDirectory() as home, patch.dict("os.environ", {
            "CLIPROXY_CREDENTIAL": "shared", "CLIPROXY_PROVIDER": "openai",
            "CLIPROXY_BASE": CONFIG.api_base,
        }):
            client = Mock()
            client.get.return_value = response
            discover = Mock()
            report = sync(client, Path(home), [], discover=discover)
            assert report == {"skipped": category}
            assert (Path(home) / "cliproxy-catalog-sync-report.json").is_file()
            assert not (Path(home) / "cliproxy-catalog-sync-report.tmp").exists()
            discover.assert_not_called()
            client.post.assert_not_called()


def test_saved_transport_overrides_environment_and_default_discovery_stays_credential_bound():
    """Saved nonsecret identity remains authoritative over conflicting host hints."""
    saved = [{"credential_name": "shared", "credential_values": {
        "provider": "gemini", "api_base": CONFIG.api_base + "/v1beta",
    }, "credential_info": {"provider": "openai", "api_base": "http://localhost:9999"}}]
    client = Mock()
    client.get.return_value = {"credentials": saved}
    with TemporaryDirectory() as home, patch.dict("os.environ", {
        "CLIPROXY_CREDENTIAL": "shared", "CLIPROXY_PROVIDER": "openai",
        "CLIPROXY_BASE": "http://localhost:9999",
    }), patch("auto_router_pool.extra_catalogs.proxy_models", return_value=[
        {"id": "new", "mode": "image_generation"},
    ]) as discover:
        report = sync(client, Path(home), [])
    assert report["actions"][0]["body"]["model_info"]["mode"] == "image_generation"
    params = report["actions"][0]["body"]["litellm_params"]
    assert params["custom_llm_provider"] == "gemini"
    assert params["api_base"] == CONFIG.api_base + "/v1beta"
    discover.assert_called_once_with(CONFIG.api_base + "/v1beta", credential="shared", include_cards=True)


def test_consistent_existing_transport_is_used_only_when_saved_and_runtime_hints_absent():
    """A single evidenced transport can be reused without inventing a host mapping."""
    rows = [
        {"litellm_params": None},
        {"litellm_params": {"litellm_credential_name": "foreign"}},
        {"model_info": {"id": "one"}, "litellm_params": {
            "model": "openai/old", "litellm_credential_name": "shared",
            "custom_llm_provider": "openai", "api_base": CONFIG.api_base + "/v1",
        }},
        {"model_info": {"id": "two"}, "litellm_params": {
            "model": "unqualified", "litellm_credential_name": "shared",
        }},
    ]
    client = Mock()
    client.get.return_value = {"credentials": CREDENTIAL}
    with TemporaryDirectory() as home, patch.dict("os.environ", {
        "CLIPROXY_CREDENTIAL": "shared", "CLIPROXY_PROVIDER": "", "CLIPROXY_BASE": "",
    }):
        report = sync(client, Path(home), rows, discover=lambda: ["new"])
    assert report["actions"][0]["body"]["litellm_params"]["api_base"] == CONFIG.api_base + "/v1"


def test_saved_transport_hints_can_be_split_between_credential_sections():
    """Information metadata may fill only the still-missing saved transport fields."""
    saved = [{"credential_name": "shared", "credential_values": {
        "custom_llm_provider": "openai",
    }, "credential_info": {"provider": "gemini", "api_base": CONFIG.api_base}}]
    rows = [{"litellm_params": {"litellm_credential_name": "shared",
                              "custom_llm_provider": "openai", "api_base": CONFIG.api_base}}]
    client = Mock()
    client.get.return_value = {"credentials": saved}
    with TemporaryDirectory() as home, patch.dict("os.environ", {
        "CLIPROXY_CREDENTIAL": "shared", "CLIPROXY_PROVIDER": "", "CLIPROXY_BASE": "",
    }):
        report = sync(client, Path(home), rows, discover=lambda: ["new"])
    params = report["actions"][0]["body"]["litellm_params"]
    assert params["custom_llm_provider"] == "openai"
    assert params["api_base"] == CONFIG.api_base + "/v1"


def test_discovery_exception_is_redacted_and_unrecognized_validation_uses_generic_category():
    """Internal exception bodies never become operator report text."""
    client = Mock()
    client.get.return_value = {"credentials": CREDENTIAL}
    with TemporaryDirectory() as home, patch.dict("os.environ", {
        "CLIPROXY_CREDENTIAL": "shared", "CLIPROXY_PROVIDER": "openai",
        "CLIPROXY_BASE": CONFIG.api_base,
    }):
        for error, category in ((RuntimeError("private detail"), "discovery_failed"),
                                (CatalogSyncError("private detail"), "catalogue_validation_failed")):
            report = sync(client, Path(home), [], discover=Mock(side_effect=error))
            assert report == {"skipped": category}


def test_readback_rejects_each_reachability_identity_mismatch():
    """A wrong public group, transport or ownership is not a verified deployment."""
    from copy import deepcopy

    body = plan([], ["new"], CREDENTIAL, CONFIG)["actions"][0]["body"]
    row: dict = dict(body, model_info=dict(body["model_info"], id="created"))
    for field in ("model", "custom_llm_provider", "api_base", "litellm_credential_name"):
        wrong = deepcopy(row)
        wrong["litellm_params"][field] = "wrong"
        assert not cliproxy_catalog._matches_body(wrong, body)
    wrong = deepcopy(row)
    wrong["model_name"] = "wrong"
    assert not cliproxy_catalog._matches_body(wrong, body)
    wrong = deepcopy(row)
    wrong["model_info"]["cliproxy_route_sync"] = "foreign"
    assert not cliproxy_catalog._matches_body(wrong, body)
    for field in ("litellm_params", "model_info"):
        wrong = deepcopy(row)
        wrong[field] = None
        assert not cliproxy_catalog._matches_body(wrong, body)


def test_lifecycle_omissions_use_exact_upstream_and_canonical_public_identity():
    """Policy exclusions do not consume the create cap or edit operator routes."""
    existing = [{"model_name": "canonical", "litellm_params": {
        "model": "openai/provider/alias", "litellm_credential_name": "foreign",
    }, "model_info": {"id": "manual", "base_model": "canonical"}}]
    result = plan(existing, ["provider/alias", "retired", "free:free", "next", "tail"],
                  CREDENTIAL, CONFIG, banned={"canonical"}, retired={"retired"})
    assert [action["upstream"] for action in result["actions"]] == ["free:free", "next"]
    assert result["pending"] == 1
    assert result["omitted"] == [
        {"upstream": "provider/alias", "model": "canonical", "reasons": ["operator_banned"]},
        {"upstream": "retired", "model": "retired", "reasons": ["retired"]},
    ]
    assert existing[0]["model_info"] == {"id": "manual", "base_model": "canonical"}


def test_policy_can_name_exact_upstream_and_reports_both_reasons():
    """A provider-qualified ban is not reduced to a suffix or provider guess."""
    result = plan([], ["provider/model"], CREDENTIAL, CONFIG,
                  banned={"provider/model"}, retired={"provider/model"})
    assert result["created"] == 0
    assert result["omitted"][0]["reasons"] == ["operator_banned", "retired"]


def test_public_sync_reads_bans_and_retirements_from_runtime_home_before_discovery():
    """Standalone and scheduled sync share the same persisted policy authority."""
    import json

    with TemporaryDirectory() as folder, patch.dict("os.environ", {
        "CLIPROXY_CREDENTIAL": "shared", "CLIPROXY_PROVIDER": "openai",
        "CLIPROXY_BASE": CONFIG.api_base,
    }):
        home = Path(folder)
        (home / "auto-pool-bans.json").write_text(json.dumps(["banned"]))
        (home / "retired-commercial-models.json").write_text(json.dumps(["retired"]))
        client = Mock()
        client.get.return_value = {"credentials": CREDENTIAL}
        report = sync(client, home, [], discover=lambda: ["banned", "retired", "allowed"])
        assert [action["upstream"] for action in report["actions"]] == ["allowed"]
        assert {item["reasons"][0] for item in report["omitted"]} == {"operator_banned", "retired"}
        client.post.assert_not_called()
        assert json.loads((home / "cliproxy-catalog-sync-report.json").read_text())["omitted"] == report["omitted"]


def test_unreadable_lifecycle_ledgers_refuse_before_credentials_or_discovery():
    """An unreadable policy cannot become an empty ban or retirement list."""
    for filename, reason in (("auto-pool-bans.json", "operator_bans_unreadable"),
                             ("retired-commercial-models.json", "retirements_unreadable")):
        with TemporaryDirectory() as folder:
            home = Path(folder)
            (home / filename).write_text("not json")
            client, discover = Mock(), Mock()
            report = sync(client, home, [], apply=True, discover=discover)
            assert report == {"skipped": reason}
            client.get.assert_not_called()
            client.post.assert_not_called()
            discover.assert_not_called()
