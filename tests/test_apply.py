import unittest

from auto_router_pool import apply

TIERS = {"SIMPLE": ["small", "large"]}


def model(name, cap, tiers=None):
    return {
        "model_name": name,
        "model_info": {"id": name + "-id", "max_input_tokens": cap},
        "litellm_params": {
            "complexity_router_config": {"tiers": tiers or {}, "tier_model_configs": {}}
        },
    }


def router(name, cap, tier_map):
    tiers, configs = apply.build(tier_map)
    row = model(name, cap, tiers)
    row["litellm_params"]["complexity_router_config"]["tier_model_configs"] = configs
    return row


class FakeClient:
    def __init__(self, rows):
        self.rows = rows
        self.patches = []

    def patch(self, path, body):
        self.patches.append(body)
        ident = path.split("/")[2]
        for row in self.rows:
            if row["model_info"]["id"] == ident:
                row["model_info"].update(body.get("model_info") or {})
                row["litellm_params"].update(body.get("litellm_params") or {})

    def get(self, path):
        return {"data": self.rows}


class FrozenClient(FakeClient):
    def patch(self, path, body):
        self.patches.append(body)


class ContextCapTest(unittest.TestCase):
    def test_smallest_solver_window_wins(self):
        rows = [model("router", 500000, TIERS), model("small", 131072), model("large", 400000)]
        self.assertEqual(apply.context_cap(rows, TIERS), 131072)

    def test_undeclared_window_proves_no_floor(self):
        rows = [model("router", 500000, TIERS), model("small", None), model("large", 400000)]
        self.assertIsNone(apply.context_cap(rows, TIERS))

    def test_empty_tiers_have_no_floor(self):
        self.assertIsNone(apply.context_cap([model("router", 500000)], {}))

    def test_blocked_deployment_does_not_lower_context_cap(self):
        rows = [
            model("router", 500000, TIERS),
            {"model_name": "small", "model_info": {"id": "s-blocked", "max_input_tokens": 131072, "blocked": True}},
            {"model_name": "small", "model_info": {"id": "s-live", "max_input_tokens": 1048576, "blocked": False}},
            model("large", 524288),
        ]
        self.assertEqual(apply.context_cap(rows, TIERS), 524288)

    def test_drift_lists_routers_above_their_tiers(self):
        rows = [
            router("auto", 500000, {"SIMPLE": [("small", "low")]}),
            model("small", 131072),
            router("auto-advisor", 400000, {"SIMPLE": [("large", "high")]}),
            model("large", 400000),
        ]
        self.assertEqual(apply.context_drift(rows, ("auto", "auto-advisor")), ["auto"])
        self.assertEqual(apply.context_drift(rows), ["auto"])


class OutputCompatibilityTest(unittest.TestCase):
    def test_initial_retry_and_default_never_contain_a_video_group(self):
        rows = [router("auto", 500000, {"SIMPLE": [("text", "low")]}),
                model("text", 200000), model("video", 200000)]
        rows[-1]["model_info"]["mode"] = "video_generation"
        for tier_map, default in (
            ({"SIMPLE": [("video", "low"), ("text", "low")]}, "text"),
            ({"SIMPLE": [("text", "low"), ("video", "low")]}, "text"),
            ({"SIMPLE": [("text", "low")]}, "video"),
        ):
            with self.subTest(tier_map=tier_map, default=default):
                with self.assertRaisesRegex(ValueError, "incompatible"):
                    apply.plan(rows, {"auto": tier_map}, default)

    def test_catalog_video_mode_rejects_a_chat_label(self):
        rows = [router("auto", 500000, {"SIMPLE": [("text", "low")]}),
                model("text", 200000), model("mixed", 200000)]
        rows[-1]["litellm_params"]["model"] = "provider/video-upstream"
        with self.assertRaisesRegex(ValueError, "incompatible"):
            apply.plan(
                rows, {"auto": {"SIMPLE": [("text", "low"), ("mixed", "low")]}},
                "text", catalog={"video-upstream": {"mode": "video_generation"}},
            )

    def test_mixed_video_and_chat_group_is_not_an_eligible_retry(self):
        rows = [router("auto", 500000, {"SIMPLE": [("text", "low")]}),
                model("text", 200000), model("mixed", 200000),
                model("mixed", 200000)]
        rows[-1]["model_info"]["mode"] = "video_generation"
        with self.assertRaisesRegex(ValueError, "incompatible"):
            apply.plan(rows, {"auto": {"SIMPLE": [("text", "low"),
                                                  ("mixed", "low")]}}, "text")

    def test_rejected_plan_does_not_patch_existing_config(self):
        rows = [router("auto", 500000, {"SIMPLE": [("text", "low")]}),
                model("text", 200000), model("video", 200000)]
        rows[-1]["model_info"]["mode"] = "video_generation"
        previous = rows[0]["litellm_params"]["complexity_router_config"].copy()
        client = FakeClient(rows)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            apply.plan(rows, {"auto": {"SIMPLE": [("video", "low")]}}, "text")
        self.assertEqual(rows[0]["litellm_params"]["complexity_router_config"], previous)
        self.assertEqual(client.patches, [])


class PlanTest(unittest.TestCase):
    def test_cap_only_change_leaves_params_alone(self):
        rows = [router("auto", 500000, {"SIMPLE": [("small", "low")]}), model("small", 131072)]
        changes = apply.plan(rows, {"auto": {"SIMPLE": [("small", "low")]}}, "small")
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0]["model_info"], {"max_input_tokens": 131072})
        self.assertNotIn("litellm_params", changes[0])
        self.assertEqual(changes[0]["previous_max_input_tokens"], 500000)

    def test_matching_cap_is_unchanged(self):
        rows = [router("auto", 131072, {"SIMPLE": [("small", "low")]}), model("small", 131072)]
        self.assertEqual(apply.plan(rows, {"auto": {"SIMPLE": [("small", "low")]}}, "small"), [])

    def test_context_compaction_model_is_unpinned(self):
        row = router("auto", 131072, {"SIMPLE": [("small", "low")]})
        row["litellm_params"]["complexity_router_config"]["context_compaction"] = {
            "model": "retired-model",
            "max_tokens": 4096,
            "trigger_ratio": 0.8,
        }
        rows = [row, model("small", 131072)]
        changes = apply.plan(rows, {"auto": {"SIMPLE": [("small", "low")]}}, "small")
        self.assertEqual(len(changes), 1)
        compaction = changes[0]["config"]["context_compaction"]
        self.assertNotIn("model", compaction)
        self.assertEqual(compaction["max_tokens"], 4096)

    def test_disabled_context_compaction_stays_disabled(self):
        row = router("auto", 131072, {"SIMPLE": [("small", "low")]})
        row["litellm_params"]["complexity_router_config"]["context_compaction"] = False
        rows = [row, model("small", 131072)]
        changes = apply.plan(rows, {"auto": {"SIMPLE": [("small", "low")]}}, "small")
        self.assertEqual(len(changes), 0)


class ClassifierTest(unittest.TestCase):
    def row_with_classifier(self, model_name, timeout, tiers=None):
        row = router("auto", 400000, tiers or {"SIMPLE": [("small", "low")], "MEDIUM": [("budget", "high")]})
        row["litellm_params"]["complexity_router_config"]["classifier_llm_config"] = {
            "model": model_name,
            "timeout_ms": timeout,
        }
        return row

    def test_plan_pins_classifier_to_budget(self):
        rows = [self.row_with_classifier("luna", 10000), model("small", 400000), model("budget", 400000)]
        changes = apply.plan(rows, {"auto": {"SIMPLE": [("small", "low")], "MEDIUM": [("budget", "high")]}}, "small", "budget")
        self.assertEqual(len(changes), 1)
        classifier = changes[0]["config"]["classifier_llm_config"]
        self.assertEqual(classifier["model"], "budget")
        self.assertEqual(classifier["timeout_ms"], apply.CLASSIFIER_TIMEOUT_MS)

    def test_pinned_classifier_is_unchanged(self):
        rows = [self.row_with_classifier("budget", apply.CLASSIFIER_TIMEOUT_MS),
                model("small", 400000), model("budget", 400000)]
        self.assertEqual(
            apply.plan(rows, {"auto": {"SIMPLE": [("small", "low")], "MEDIUM": [("budget", "high")]}}, "small", "budget"),
            [],
        )

    def test_classifier_drift_flags_foreign_model(self):
        rows = [self.row_with_classifier("luna", 30000)]
        self.assertEqual(apply.classifier_drift(rows), ["auto"])

    def test_classifier_drift_flags_short_timeout(self):
        rows = [self.row_with_classifier("small", 10000)]
        self.assertEqual(apply.classifier_drift(rows), ["auto"])

    def test_classifier_drift_ignores_matching_config(self):
        rows = [self.row_with_classifier("small", apply.CLASSIFIER_TIMEOUT_MS)]
        self.assertEqual(apply.classifier_drift(rows), [])

    def test_classifier_change_is_verified(self):
        rows = [self.row_with_classifier("luna", 10000), model("small", 400000), model("budget", 400000)]
        client = FakeClient(rows)
        changes = apply.plan(rows, {"auto": {"SIMPLE": [("small", "low")], "MEDIUM": [("budget", "high")]}}, "small", "budget")
        apply.apply(client, changes)
        classifier = rows[0]["litellm_params"]["complexity_router_config"]["classifier_llm_config"]
        self.assertEqual(classifier["model"], "budget")


class ApplyTest(unittest.TestCase):
    def test_apply_patches_cap_and_verifies(self):
        rows = [router("auto", 500000, {"SIMPLE": [("small", "low")]}), model("small", 131072)]
        client = FakeClient(rows)
        changes = apply.plan(rows, {"auto": {"SIMPLE": [("small", "low")]}}, "small")
        apply.apply(client, changes)
        self.assertEqual(rows[0]["model_info"]["max_input_tokens"], 131072)
        self.assertEqual(client.patches, [{"model_info": {"max_input_tokens": 131072}}])

    def test_verification_failure_rolls_back(self):
        rows = [router("auto", 500000, {"SIMPLE": [("small", "low")]}), model("small", 131072)]
        client = FrozenClient(rows)
        changes = apply.plan(rows, {"auto": {"SIMPLE": [("small", "low")]}}, "small")
        with self.assertRaises(RuntimeError):
            apply.apply(client, changes)
        self.assertEqual(
            client.patches,
            [
                {"model_info": {"max_input_tokens": 131072}},
                {"model_info": {"max_input_tokens": 500000}},
            ],
        )


class FallbackClient:
    def __init__(self, result):
        self.result = result
        self.posts = []

    def get(self, path):
        return self.result

    def post(self, path, body):
        self.posts.append((path, body))
        return {"ok": True}


class AutoFallbackTest(unittest.TestCase):
    def test_removes_only_the_auto_edge(self):
        client = FallbackClient({"current_values": {"fallbacks": [
            {"auto": ["old"]}, {"other": ["keep"]}
        ]}})
        self.assertTrue(apply.clear_auto_fallback(client))
        self.assertEqual(client.posts, [("/config/update", {
            "router_settings": {"fallbacks": [{"other": ["keep"]}]}
        })])

    def test_every_auto_router_edge_is_removed(self):
        # ``auto-strix`` is the same kind of second router as ``auto``: leaving
        # it lets a failed tier retry outside the tier map.
        client = FallbackClient({"current_values": {"fallbacks": [
            {"auto": ["old"]}, {"auto-strix": ["old"]},
            {"auto-classify": ["old"]}, {"other": ["keep"]},
        ]}})
        self.assertTrue(apply.clear_auto_fallback(client))
        self.assertEqual(client.posts[0][1]["router_settings"]["fallbacks"],
                         [{"other": ["keep"]}])

    def test_an_absent_auto_edge_is_not_rewritten(self):
        client = FallbackClient({"current_values": {"fallbacks": [
            {"other": ["keep"]}
        ]}})
        self.assertFalse(apply.clear_auto_fallback(client))
        self.assertEqual(client.posts, [])

    def test_settings_error_leaves_fallbacks_untouched(self):
        client = FallbackClient({"error_status": "unreachable"})
        with self.assertRaises(RuntimeError):
            apply.clear_auto_fallback(client)
        self.assertEqual(client.posts, [])


class ContractTest(unittest.TestCase):
    def test_contract_is_written_with_the_tiers(self):
        rows = [router("auto", 400000, {"SIMPLE": [("small", "low")]}), model("small", 400000)]
        contract = {
            "tier_definitions": [{"name": "SIMPLE", "description": "d"}],
            "fallback_tier": "SIMPLE",
        }
        changes = apply.plan(
            rows, {"auto": {"SIMPLE": [("small", "low")]}}, "small",
            extras={"auto": contract},
        )
        self.assertTrue(changes)
        self.assertEqual(changes[0]["config"]["fallback_tier"], "SIMPLE")

    def test_custom_tiers_drop_the_builtin_affinity_contract(self):
        rows = [router("auto", 400000, {"SIMPLE": [("small", "low")]}), model("small", 400000)]
        rows[0]["litellm_params"]["complexity_router_config"].update(
            {"session_affinity": True, "classifier_fallback": "default_model"}
        )
        changes = apply.plan(
            rows, {"auto": {"SIMPLE": [("small", "low")]}}, "small",
            extras={"auto": {"tier_definitions": [{"name": "SIMPLE", "description": "d"}]}},
        )
        config = changes[0]["config"]
        self.assertFalse(config["session_affinity"])
        self.assertNotIn("classifier_fallback", config)

    def test_matching_contract_needs_no_write(self):
        rows = [router("auto", 400000, {"SIMPLE": [("small", "low")]}), model("small", 400000)]
        contract = {"tier_definitions": [{"name": "SIMPLE", "description": "d"}]}
        rows[0]["litellm_params"]["complexity_router_config"].update(contract)
        self.assertEqual(
            apply.plan(
                rows, {"auto": {"SIMPLE": [("small", "low")]}}, "small",
                extras={"auto": contract},
            ),
            [],
        )


class MediaCapTest(unittest.TestCase):
    def test_media_deployments_do_not_bound_the_window(self):
        rows = [
            {"model_name": "chatty", "model_info": {"id": "7b1c0e5a-3f2d-4a10-9c88-2f4f0d6a1b11", "mode": "chat", "max_input_tokens": 400000}},
            {"model_name": "painter", "model_info": {"id": "p", "mode": "image_generation"}},
        ]
        self.assertEqual(apply.context_cap(rows, {"T": ["chatty", "painter"]}), 400000)


if __name__ == "__main__":
    unittest.main()


class DecisionClassifierPlanTest(unittest.TestCase):
    def row(self):
        row = router("auto", 400000, {"SIMPLE": [("small", "low")]})
        row["litellm_params"]["complexity_router_config"]["classifier_llm_config"] = {
            "model": "small", "timeout_ms": apply.CLASSIFIER_TIMEOUT_MS,
        }
        return row

    def decision(self, blocked=False):
        return {"model_name": "clef", "litellm_params": {},
                "model_info": {"id": "1f0b6c33-9c1e-4f57-8a2c-6d2b9e7c4a55", "mode": "decision", "blocked": blocked}}

    def test_plan_writes_the_decision_classifier(self):
        rows = [self.row(), model("small", 400000), self.decision()]
        changes = apply.plan(
            rows, {"auto": {"SIMPLE": [("small", "low")]}}, "small",
            {"type": apply.DECISION_CLASSIFIER, "model": "clef"},
        )
        config = changes[0]["config"]
        self.assertEqual(config["classifier_type"], "oss_classifier")
        self.assertEqual(
            config["opensource_classifier_config"]["deployment_name"], "clef"
        )
        self.assertEqual(
            config["opensource_classifier_config"]["timeout_ms"],
            apply.DECISION_CLASSIFIER_TIMEOUT_MS,
        )

    def test_switching_back_to_the_llm_judge_changes_the_type(self):
        row = self.row()
        row["litellm_params"]["complexity_router_config"].update({
            "classifier_type": "oss_classifier",
            "opensource_classifier_config": {"deployment_name": "clef",
                                             "timeout_ms": 30000},
        })
        rows = [row, model("small", 400000)]
        changes = apply.plan(
            rows, {"auto": {"SIMPLE": [("small", "low")]}}, "small", "small"
        )
        config = changes[0]["config"]
        self.assertEqual(config["classifier_type"], "llm")
        self.assertEqual(config["classifier_llm_config"]["model"], "small")
        self.assertNotIn("opensource_classifier_config", config)

    def test_a_blocked_decision_deployment_is_drift(self):
        row = self.row()
        row["litellm_params"]["complexity_router_config"].update({
            "classifier_type": "oss_classifier",
            "opensource_classifier_config": {"deployment_name": "clef",
                                             "timeout_ms": 30000},
        })
        self.assertEqual(apply.classifier_drift([row, self.decision(True)]), ["auto"])

    def test_an_llm_judge_is_drift_while_a_decision_model_is_usable(self):
        self.assertEqual(
            apply.classifier_drift([self.row(), self.decision()]), ["auto"]
        )

    def test_the_decision_form_is_verified_on_read_back(self):
        rows = [self.row(), model("small", 400000), self.decision()]
        client = FakeClient(rows)
        changes = apply.plan(
            rows, {"auto": {"SIMPLE": [("small", "low")]}}, "small",
            {"type": apply.DECISION_CLASSIFIER, "model": "clef"},
        )
        apply.apply(client, changes)
        config = rows[0]["litellm_params"]["complexity_router_config"]
        self.assertEqual(config["classifier_type"], "oss_classifier")
        self.assertEqual(config["opensource_classifier_config"]["deployment_name"], "clef")

    def test_validate_surfaces_server_rejection_detail(self):
        class RejectingClient:
            def post(self, path, body):
                return {"valid": False, "error": "opensource_classifier_config invalid"}

        with self.assertRaisesRegex(ValueError, "server rejected auto: opensource_classifier_config invalid"):
            apply.validate(RejectingClient(), [{"model_name": "auto", "config": {}}])


class RoutingClient:
    def __init__(self, rows, answers, settings=None):
        self.rows = rows
        self.answers = list(answers)
        self.settings = settings
        self.posts = []

    def get(self, path):
        if path == "/router/settings" and self.settings is not None:
            return {"current_values": self.settings}
        return {"data": self.rows}

    def post(self, path, body, **kwargs):
        self.posts.append((path, body))
        return self.answers.pop(0)

    def post_with_headers(self, path, body, **kwargs):
        payload = self.post(path, body)
        return payload, payload.pop("_headers", {})


def live_router(tiers, default=None):
    return {
        "model_name": "auto",
        "model_info": {"id": "auto", "blocked": False},
        "litellm_params": {"complexity_router_config": {
            "tiers": tiers,
            "default_model": default,
            "classifier_type": "llm",
        }},
    }


class RoutingCheckTest(unittest.TestCase):
    TIERS = {"SIMPLE": ["budget"], "COMPLEX": ["primary"]}

    def test_a_served_tier_member_is_proof_of_dispatch(self):
        client = RoutingClient(
            [live_router(self.TIERS)], [{"model": "budget", "choices": [{"finish_reason": "stop"}]}]
        )
        result = apply.routing_check(client)
        self.assertTrue(result["ok"])
        self.assertEqual(result["routers"][0]["tier"], "SIMPLE")
        self.assertEqual(client.posts[0][1]["model"], "auto")
        self.assertTrue(client.posts[0][1]["cache"]["no-cache"])

    def test_an_answer_outside_the_tiers_is_not_a_working_router(self):
        client = RoutingClient([live_router(self.TIERS)], [{"model": "foreign"}])
        result = apply.routing_check(client)
        self.assertFalse(result["ok"])
        self.assertEqual(result["routers"][0]["reason"], "served_outside_tiers")

    def test_a_declared_fallback_of_a_tier_member_is_recorded(self):
        # A member can hand to a group the pool declared as its fallback; that is
        # a routed answer with a path, so it counts and the path is named.
        client = RoutingClient(
            [live_router(self.TIERS)],
            [{"model": "spare", "choices": [{}]}],
            settings={"fallbacks": [{"budget": ["spare"]}]},
        )
        result = apply.routing_check(client)
        entry = result["routers"][0]
        self.assertTrue(result["ok"])
        self.assertEqual(entry["reason"], "member_fallback")
        self.assertEqual(entry["via"], "budget")
        self.assertEqual(entry["tier"], "SIMPLE")

    def test_a_served_model_with_no_fallback_path_stays_outside_the_tiers(self):
        client = RoutingClient(
            [live_router(self.TIERS)],
            [{"model": "foreign"}],
            settings={"fallbacks": [{"budget": ["other"]}]},
        )
        result = apply.routing_check(client)
        self.assertFalse(result["ok"])
        self.assertEqual(result["routers"][0]["reason"], "served_outside_tiers")

    def test_the_declared_default_model_counts_as_inside_the_router(self):
        client = RoutingClient(
            [live_router(self.TIERS, default="fallback")], [{"model": "fallback"}]
        )
        result = apply.routing_check(client)
        self.assertTrue(result["ok"])
        self.assertEqual(result["routers"][0]["reason"], "default_model")

    def test_video_result_is_not_proof_of_text_tier_default_or_fallback(self):
        video = {"model_name": "video", "model_info": {
            "id": "video-id", "mode": "video_generation"}, "litellm_params": {}}
        for tiers_map, default, settings in (
            ({"SIMPLE": ["video"]}, None, None),
            ({"SIMPLE": ["budget"]}, "video", None),
            ({"SIMPLE": ["budget"]}, None, {"fallbacks": [{"budget": ["video"]}]}),
        ):
            with self.subTest(tiers_map=tiers_map, default=default):
                client = RoutingClient(
                    [live_router(tiers_map, default), video],
                    [{"model": "video", "choices": [{}]}], settings=settings,
                )
                result = apply.routing_check(client)
                self.assertFalse(result["ok"])
                self.assertEqual(result["routers"][0]["reason"], "incompatible_output")

    def test_video_spend_success_is_not_proof_of_text_dispatch(self):
        rows = [live_router({"SIMPLE": ["video"]}),
                {"model_name": "video", "model_info": {
                    "id": "video-id", "mode": "video_generation"}, "litellm_params": {}}]
        client = RoutingClient(rows, [{"error_status": 429}])
        result = apply.routing_check(client, routes=[{
            "model_group": "auto", "model_id": "video-id", "status": "success",
        }])
        self.assertFalse(result["ok"])

    def test_video_tier_is_not_proof_for_chat_probe(self):
        rows = [live_router({apply.T_VIDEO: ["video"]}),
                {"model_name": "video", "model_info": {
                    "id": "video-id", "mode": "video_generation"}, "litellm_params": {}}]
        client = RoutingClient(rows, [{"model": "video", "choices": [{}]}])
        result = apply.routing_check(client)
        self.assertFalse(result["ok"])
        self.assertEqual(result["routers"][0]["reason"], "incompatible_output")

    def test_video_tier_spend_cannot_override_chat_429(self):
        rows = [live_router({apply.T_VIDEO: ["video"]}),
                {"model_name": "video", "model_info": {
                    "id": "video-id", "mode": "video_generation"}, "litellm_params": {}}]
        client = RoutingClient(rows, [{"error_status": 429}])
        result = apply.routing_check(client, routes=[{
            "model_group": "auto", "model_id": "video-id", "status": "success",
        }])
        self.assertFalse(result["ok"])
        self.assertEqual(result["routers"][0]["reason"], "unavailable_429")

    def test_a_failed_request_reports_the_status(self):
        client = RoutingClient(
            [live_router(self.TIERS)], [{"error_status": 503}]
        )
        result = apply.routing_check(client)
        self.assertFalse(result["ok"])
        self.assertEqual(result["routers"][0]["reason"], "unavailable_503")

    def test_real_traffic_proves_dispatch_when_the_probe_is_rate_limited(self):
        rows = [live_router(self.TIERS),
                {"model_name": "budget", "model_info": {"id": "dep-1"},
                 "litellm_params": {}}]
        client = RoutingClient(rows, [{"error_status": 429}])
        result = apply.routing_check(client, routes=[{
            "model_group": "auto", "model_id": "dep-1", "status": "success",
            "startTime": "2026-12-01T12:00:00+00:00",
        }])
        self.assertTrue(result["ok"])
        self.assertEqual(result["routers"][0]["reason"], "spend_logs")
        self.assertEqual(result["routers"][0]["tier"], "SIMPLE")

    def test_failed_traffic_outside_the_tiers_is_not_proof(self):
        rows = [live_router(self.TIERS),
                {"model_name": "budget", "model_info": {"id": "dep-1"},
                 "litellm_params": {}}]
        client = RoutingClient(rows, [{"error_status": 429}])
        result = apply.routing_check(client, routes=[{
            "model_group": "auto", "model_id": "dep-1", "status": "failure",
        }])
        self.assertFalse(result["ok"])

    def test_the_deployment_id_header_names_the_serving_group(self):
        router = live_router(self.TIERS)
        rows = [router, {"model_name": "budget", "model_info": {"id": "dep-1", "blocked": False},
                         "litellm_params": {}}]
        client = RoutingClient(
            rows,
            [{"model": "auto", "choices": [{}],
              "_headers": {"x-litellm-model-id": "dep-1",
                           "x-litellm-attempted-retries": "0"}}],
        )
        result = apply.routing_check(client)
        self.assertTrue(result["ok"])
        self.assertEqual(result["routers"][0]["served"], "budget")
        self.assertEqual(result["routers"][0]["tier"], "SIMPLE")
        self.assertEqual(result["routers"][0]["retries"], "0")

    def test_a_deployment_listed_under_an_alias_still_counts(self):
        # model_group_alias repeats the same deployment id under a second name,
        # so the served group must be matched against every name of that id.
        router = live_router(self.TIERS)
        rows = [router,
                {"model_name": "budget", "model_info": {"id": "dep-1"},
                 "litellm_params": {}},
                {"model_name": "budget-preview", "model_info": {"id": "dep-1"},
                 "litellm_params": {}}]
        client = RoutingClient(
            rows, [{"model": "auto", "_headers": {"x-litellm-model-id": "dep-1"}}]
        )
        result = apply.routing_check(client)
        self.assertTrue(result["ok"])
        self.assertEqual(result["routers"][0]["served"], "budget")
        self.assertEqual(result["routers"][0]["tier"], "SIMPLE")

    def test_an_unreadable_model_info_is_reported_as_an_error(self):
        class Down:
            def get(self, path):
                return {"error_status": 503}

        self.assertEqual(
            apply.routing_check(Down())["error"], "model_info_503"
        )

    def test_no_router_configured_is_not_a_pass(self):
        self.assertFalse(apply.routing_check(RoutingClient([], []))["ok"])


class TierIntegrityTest(unittest.TestCase):
    def test_missing_and_blocked_members_are_reported(self):
        rows = [
            live_router({"SIMPLE": ["budget", "ghost"],
                         "COMPLEX": ["blocked"]}, default="budget"),
            {"model_name": "budget", "model_info": {"id": "b", "blocked": False},
             "litellm_params": {}},
            {"model_name": "blocked", "model_info": {"id": "c", "blocked": True},
             "litellm_params": {}},
        ]
        result = apply.tier_integrity(rows)
        self.assertFalse(result["ok"])
        self.assertIn("auto: unregistered tier members ['ghost']", result["issues"])
        blocked_issue = next(
            issue for issue in result["issues"] if "blocked tier members" in issue
        )
        self.assertIn("'blocked'", blocked_issue)
        self.assertIn("'ghost'", blocked_issue)

    def test_a_healthy_map_passes(self):
        rows = [
            live_router({"SIMPLE": ["budget"]}, default="budget"),
            {"model_name": "budget", "model_info": {"id": "b", "blocked": False},
             "litellm_params": {}},
        ]
        result = apply.tier_integrity(rows)
        self.assertTrue(result["ok"])
        self.assertEqual(result["issues"], [])


class TierFallbackClient:
    def __init__(self, fallbacks):
        self.settings = {"current_values": {"fallbacks": fallbacks}}
        self.posts = []

    def get(self, path):
        return self.settings

    def post(self, path, body):
        self.posts.append((path, body))
        self.settings = {"current_values": body["router_settings"]}
        return {"ok": True}


class AutoFallbackEdgesTest(unittest.TestCase):
    def test_reports_every_managed_router_source(self):
        client = TierFallbackClient([
            {"auto": ["premium"]}, {"auto-strix": ["premium"]},
            {"leaf": ["other"]},
        ])
        self.assertEqual(apply.auto_fallback_edges(client), ["auto", "auto-strix"])

    def test_a_clean_graph_and_an_unreadable_one_report_nothing(self):
        self.assertEqual(apply.auto_fallback_edges(TierFallbackClient([{"leaf": ["x"]}])), [])

        class Broken:
            def get(self, path):
                return {"error_status": 500}

        self.assertEqual(apply.auto_fallback_edges(Broken()), [])


class TierFallbackTest(unittest.TestCase):
    def rows(self, entries):
        return [live_router({"SIMPLE": entries})]

    def test_every_tier_member_gets_the_next_member_as_a_fallback(self):
        client = TierFallbackClient([])
        result = apply.ensure_tier_fallbacks(
            client, self.rows(["cheap", "mid", "premium"]), apply=True
        )
        self.assertTrue(result["written"])
        self.assertEqual(
            result["added"],
            [
                {"source": "cheap", "target": "mid"},
                {"source": "cheap", "target": "premium"},
                {"source": "mid", "target": "premium"},
            ],
        )
        self.assertEqual(client.posts[0][0], "/config/update")

    def test_the_last_tier_member_gets_no_wrapping_edge(self):
        # Wrapping to the tier start closes a loop. The last member already has
        # the resort chain ``live.sanitize`` appends to every group.
        client = TierFallbackClient([])
        result = apply.ensure_tier_fallbacks(
            client, self.rows(["cheap", "mid"]), apply=True
        )
        self.assertNotIn({"source": "mid", "target": "cheap"}, result["added"])

    def test_a_single_member_tier_gets_no_edge(self):
        client = TierFallbackClient([])
        result = apply.ensure_tier_fallbacks(client, self.rows(["only"]), apply=True)
        self.assertEqual(result["added"], [])

    def test_an_alias_gets_no_handoff_and_loses_its_edge(self):
        # A retired name redirected by ``model_group_alias`` is not a deployment.
        client = TierFallbackClient([{"old-eol": ["cheap"]}])
        client.settings["current_values"]["model_group_alias"] = {"old-eol": "cheap"}
        result = apply.ensure_tier_fallbacks(
            client, self.rows(["old-eol", "cheap"]), apply=True
        )
        self.assertIn({"source": "old-eol", "target": "cheap"}, result["pruned"])
        self.assertEqual(result["added"], [])
        self.assertTrue(result["written"])

    def test_an_edge_into_another_request_family_is_pruned(self):
        # LiteLLM does not compare families, so an image group pointed at the
        # chat router is written and then tried: the retry is a 503 about an
        # endpoint the target never served. This pass owns the graph, so this is
        # where the request family of every edge is checked.
        rows = self.rows(["cheap", "mid"])
        rows.append({
            "model_name": "paint",
            "model_info": {"id": "paint", "blocked": False,
                           "mode": "image_generation"},
            "litellm_params": {"model": "openai/paint"},
        })
        client = TierFallbackClient([{"paint": ["auto"]}])
        result = apply.ensure_tier_fallbacks(client, rows, apply=True)
        self.assertIn({"source": "paint", "target": "auto"}, result["pruned"])
        self.assertTrue(result["written"])
        written = client.posts[0][1]["router_settings"]["fallbacks"]
        self.assertNotIn("paint", [next(iter(entry)) for entry in written])

    def test_a_same_family_edge_is_kept(self):
        rows = self.rows(["cheap", "mid"])
        client = TierFallbackClient([{"mid": ["solo"]}])
        result = apply.ensure_tier_fallbacks(client, rows, apply=True)
        self.assertEqual(result["pruned"], [])

    def test_video_fallback_from_a_text_group_is_pruned_and_read_back(self):
        rows = self.rows(["text", "spare"])
        rows.extend((model("text", 200000), model("spare", 200000),
                     model("video", 200000)))
        rows[-1]["model_info"]["mode"] = "video_generation"
        client = TierFallbackClient([{"text": ["video"]}])
        result = apply.ensure_tier_fallbacks(client, rows, apply=True)
        self.assertTrue(result["written"])
        self.assertIn({"source": "text", "target": "video"}, result["pruned"])
        self.assertEqual(result["lingering"], [])
        self.assertNotIn("video", client.settings["current_values"]["fallbacks"][0]["text"])

    def test_a_failed_readback_is_not_reported_as_written(self):
        class ReadbackFailing(TierFallbackClient):
            reads = 0

            def get(self, path):
                self.reads += 1
                if self.reads > 1:
                    return {"error_status": 503}
                return super().get(path)

        client = ReadbackFailing([])
        result = apply.ensure_tier_fallbacks(
            client, self.rows(["cheap", "mid"]), apply=True
        )
        self.assertFalse(result["written"])
        self.assertEqual(result["error"], "readback_503")

    def test_a_cycle_that_leaves_the_tier_is_still_skipped(self):
        # ``mid`` already reaches ``cheap`` through a group outside the tier, so
        # closing it here would turn a price-equal handoff into a loop across
        # tiers -- which is the shape that produced premium redirects before.
        client = TierFallbackClient([{"mid": ["outside"]}, {"outside": ["cheap"]}])
        result = apply.ensure_tier_fallbacks(
            client, self.rows(["cheap", "mid"]), apply=True
        )
        self.assertNotIn({"source": "cheap", "target": "mid"}, result["added"])

    def test_the_old_wrap_edge_is_replaced_by_the_forward_handoff(self):
        # The wrap-around implementation left ``mid -> cheap``. Keeping it would
        # both close the loop and make ``_reaches`` veto ``cheap -> mid``, so the
        # reverse edge is dropped and the forward one written in the same pass.
        client = TierFallbackClient([{"mid": ["cheap"]}])
        result = apply.ensure_tier_fallbacks(
            client, self.rows(["cheap", "mid"]), apply=True
        )
        self.assertEqual(result["pruned"], [{"source": "mid", "target": "cheap"}])
        self.assertIn({"source": "cheap", "target": "mid"}, result["added"])
        written = client.posts[0][1]["router_settings"]["fallbacks"]
        self.assertEqual(written, [{"cheap": ["mid"]}])

    def test_existing_edges_are_preserved_and_not_duplicated(self):
        client = TierFallbackClient([{"cheap": ["other"]}])
        result = apply.ensure_tier_fallbacks(
            client, self.rows(["cheap", "mid"]), apply=True
        )
        self.assertIn({"source": "cheap", "target": "mid"}, result["added"])
        written = client.posts[0][1]["router_settings"]["fallbacks"]
        self.assertIn({"cheap": ["other", "mid"]}, written)

    def test_a_preview_writes_nothing(self):
        client = TierFallbackClient([])
        result = apply.ensure_tier_fallbacks(client, self.rows(["a", "b"]))
        self.assertEqual(result["added"], [{"source": "a", "target": "b"}])
        self.assertEqual(client.posts, [])
