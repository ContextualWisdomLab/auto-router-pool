import copy
import threading
import unittest

from auto_router_pool import quarantine


class FakeClient:
    def __init__(self):
        self.posts = []
        self.patches = []

    def post(self, path, body):
        self.posts.append((path, body))
        return {"ok": True}

    def patch(self, path, body):
        self.patches.append((path, body))
        return {"ok": True}


def row(name, deployment, blocked=False):
    return {
        "model_name": name,
        "model_info": {"id": deployment, "blocked": blocked},
        "litellm_params": {"model": "gemini/x"},
    }


class StructureErrorTest(unittest.TestCase):
    def test_a_rejected_model_id_is_structural(self):
        self.assertTrue(quarantine.structure_error(
            'geminiexception bad request - {"message": "GetModelRequest.name: '
            'unexpected model name format"}'
        ))

    def test_a_rate_limit_is_not_structural(self):
        self.assertFalse(quarantine.structure_error("429 rate limit exceeded"))

    def test_unknown_provider_for_model_and_model_not_found_are_structural(self):
        self.assertTrue(quarantine.structure_error(
            'litellm.NotFoundError: OpenAIException - unknown provider for model grok-3'
        ))
        self.assertTrue(quarantine.structure_error(
            '{"error":{"code":"model_not_found","message":"unknown model"}}'
        ))

    def test_devin_account_model_unavailable_is_structural(self):
        self.assertTrue(quarantine.structure_error(
            "litellm.BadGatewayError: OpenAIException - devin upstream error "
            "(not_found): This model is no longer available for your account."
        ))
        # provider auth errors alone are not structural EOL signals; only the
        # upstream withdrawal message counts.
        self.assertFalse(quarantine.structure_error(
            "litellm.ServiceUnavailableError: OpenAIException - auth_unavailable: "
            "no auth available (providers=devin, model=devin/grok-4-6)"
        ))

    def test_unavailable_for_free_is_structural(self):
        self.assertTrue(quarantine.structure_error(
            'OpenrouterException - {"error":{"message":"This model is '
            'unavailable for free. The paid version is available"}}'
        ))

    def test_a_cooldown_is_not_structural(self):
        self.assertFalse(quarantine.structure_error("deployment is cooling down"))

    def test_model_name_containing_blocked_model_is_not_gateway_denial(self):
        self.assertTrue(quarantine.structure_error("invalid model 'unblocked model'"))
        self.assertTrue(quarantine.structure_error(
            "model not found; request blocked by upstream policy"
        ))
        self.assertFalse(quarantine.structure_error("Model is blocked"))
        self.assertTrue(quarantine.structure_error(
            'Model is blocked; model name "model not found"'
        ))
        self.assertFalse(quarantine.structure_error(
            '{"error":{"message":"Model is blocked","code":403}}'
        ))


class VerifyDeploymentsTest(unittest.TestCase):
    def health_from(self, answers):
        return lambda model_id: answers.get(model_id, ("unknown", ""))

    def test_a_broken_deployment_is_blocked_while_its_sibling_answers(self):
        rows = [row("g", "good"), row("g", "bad")]
        client = FakeClient()
        actions = quarantine.verify_deployments(
            client, rows, {"g"},
            self.health_from({
                "good": ("ok", ""),
                "bad": ("unhealthy", "GetModelRequest.name: unexpected model name format"),
            }),
            apply=True,
        )
        self.assertEqual([a["deployment"] for a in actions], ["bad"])
        self.assertEqual(actions[0]["action"], "blocked")
        self.assertEqual(client.posts, [("/model/block", {"model_id": "bad"})])
        self.assertTrue(rows[1]["model_info"]["blocked"])

    def test_a_cooling_deployment_is_left_alone(self):
        rows = [row("g", "a"), row("g", "b")]
        client = FakeClient()
        actions = quarantine.verify_deployments(
            client, rows, {"g"},
            self.health_from({"a": ("rate_limited", ""), "b": ("ok", "")}),
            apply=True,
        )
        self.assertEqual(actions, [])
        self.assertEqual(client.posts, [])

    def test_the_last_usable_deployment_is_never_blocked(self):
        rows = [row("g", "only-1", blocked=True), row("g", "only-2")]
        client = FakeClient()
        actions = quarantine.verify_deployments(
            client, rows, {"g"},
            self.health_from({
                "only-1": ("unknown", ""),
                "only-2": ("unhealthy", "model not found"),
            }),
            apply=True,
        )
        self.assertEqual(actions[0]["action"], "kept")
        self.assertEqual(client.posts, [])

    def test_recovery_readback_mismatch_rolls_back_block(self):
        rows = [row("g", "fixed")]
        rows[0]["model_info"][quarantine.STRUCTURE_MARKER] = True
        rows[0]["model_info"]["blocked"] = True
        client = FakeClient()
        actions = quarantine.verify_deployments(
            client, rows, {"g"}, self.health_from({"fixed": ("ok", "")}), apply=True,
        )
        self.assertEqual(actions[0]["action"], "failed")
        self.assertEqual(actions[0]["detail"], "deployment_readback_mismatch;block_rolled_back")
        self.assertEqual(client.posts, [
            ("/model/unblock", {"model_id": "fixed"}),
            ("/model/block", {"model_id": "fixed"}),
        ])
        self.assertTrue(rows[0]["model_info"]["blocked"])

    def test_an_already_known_broken_deployment_is_not_reblocked(self):
        rows = [row("g", "a"), row("g", "bad", blocked=True)]
        rows[1]["model_info"][quarantine.STRUCTURE_MARKER] = True
        client = FakeClient()
        actions = quarantine.verify_deployments(
            client, rows, {"g"},
            self.health_from({
                "a": ("ok", ""),
                "bad": ("unhealthy", "unexpected model name format"),
            }),
            apply=True,
        )
        self.assertEqual(actions, [])

    def test_a_group_in_use_is_not_judged(self):
        rows = [row("g", "a"), row("g", "bad")]
        client = FakeClient()
        actions = quarantine.verify_deployments(
            client, rows, {"g"},
            self.health_from({
                "a": ("ok", ""),
                "bad": ("unhealthy", "unexpected model name format"),
            }),
            apply=True, in_use={"g"},
        )
        self.assertEqual(actions, [])

    def test_a_preview_writes_nothing(self):
        rows = [row("g", "a"), row("g", "bad")]
        client = FakeClient()
        actions = quarantine.verify_deployments(
            client, rows, {"g"},
            self.health_from({
                "a": ("ok", ""),
                "bad": ("unhealthy", "unexpected model name format"),
            }),
        )
        self.assertEqual(actions[0]["action"], "blocked")
        self.assertEqual(client.posts, [])
        self.assertFalse(rows[1]["model_info"]["blocked"])

    def test_blocked_reason_is_filled_on_structural_rejection(self):
        rows = [row("g", "good"), row("g", "bad")]
        client = FakeClient()
        actions = quarantine.verify_deployments(
            client, rows, {"g"},
            self.health_from({
                "good": ("ok", ""),
                "bad": ("unhealthy", "GetModelRequest.name: unexpected model name format"),
            }),
            apply=True,
        )
        self.assertEqual(actions[0]["action"], "blocked")
        self.assertTrue(rows[1]["model_info"]["blocked"])
        self.assertTrue(rows[1]["model_info"][quarantine.STRUCTURE_MARKER])
        reason = rows[1]["model_info"][quarantine.BLOCKED_REASON_FIELD]
        self.assertIn("unexpected model name format", reason)

    def test_blocked_reason_is_not_set_for_model_block_400(self):
        rows = [row("g", "good"), row("g", "bad")]
        client = FakeClient()
        actions = quarantine.verify_deployments(
            client, rows, {"g"},
            self.health_from({
                "good": ("ok", ""),
                "bad": ("unhealthy", "the model is blocked by the gateway"),
            }),
            apply=True,
        )
        self.assertEqual(actions, [])
        self.assertFalse(rows[1]["model_info"]["blocked"])
        self.assertNotIn(quarantine.BLOCKED_REASON_FIELD, rows[1]["model_info"])

    def test_404_model_not_found_is_structural_with_blocked_reason(self):
        rows = [row("g", "good"), row("g", "bad")]
        client = FakeClient()
        actions = quarantine.verify_deployments(
            client, rows, {"g"},
            self.health_from({
                "good": ("ok", ""),
                "bad": ("unhealthy", '{"code":"model_not_found","message":"unknown model"}'),
            }),
            apply=True,
        )
        self.assertEqual(actions[0]["action"], "blocked")
        self.assertTrue(rows[1]["model_info"][quarantine.STRUCTURE_MARKER])
        self.assertIn("model_not_found", rows[1]["model_info"][quarantine.BLOCKED_REASON_FIELD])

    def test_auth_unavailable_503_is_not_structural(self):
        # Provider auth errors alone are not structural EOL signals; only the
        # upstream withdrawal message counts.
        rows = [row("g", "good"), row("g", "bad")]
        client = FakeClient()
        actions = quarantine.verify_deployments(
            client, rows, {"g"},
            self.health_from({
                "good": ("ok", ""),
                "bad": ("unhealthy", "auth_unavailable: no auth available"),
            }),
            apply=True,
        )
        self.assertEqual(actions, [])
        self.assertFalse(rows[1]["model_info"]["blocked"])
        self.assertNotIn(quarantine.BLOCKED_REASON_FIELD, rows[1]["model_info"])

    def test_recovery_clears_blocked_reason(self):
        rows = [row("g", "fixed")]
        rows[0]["model_info"][quarantine.STRUCTURE_MARKER] = True
        rows[0]["model_info"]["blocked"] = True
        rows[0]["model_info"][quarantine.BLOCKED_REASON_FIELD] = "upstream_model_rejected: old"
        client = FakeClient()
        actions = quarantine.verify_deployments(
            client, rows, {"g"}, self.health_from({"fixed": ("ok", "")}), apply=True,
        )
        self.assertEqual(actions[0]["action"], "failed")
        self.assertEqual(actions[0]["detail"], "deployment_readback_mismatch;block_rolled_back")
        self.assertTrue(rows[0]["model_info"]["blocked"])
        self.assertEqual(
            rows[0]["model_info"][quarantine.BLOCKED_REASON_FIELD],
            "upstream_model_rejected: old",
        )

    def test_503_is_structural_blocked_reason(self):
        rows = [row("g", "good"), row("g", "bad")]
        client = FakeClient()
        actions = quarantine.verify_deployments(
            client, rows, {"g"},
            self.health_from({
                "good": ("ok", ""),
                "bad": ("unhealthy", "devin upstream error (not_found): This model is no longer available for your account"),
            }),
            apply=True,
        )
        self.assertEqual(actions[0]["action"], "blocked")
        self.assertIn("no longer available for your account", rows[1]["model_info"][quarantine.BLOCKED_REASON_FIELD])

    def test_rate_limit_is_not_structural(self):
        rows = [row("g", "good"), row("g", "bad")]
        client = FakeClient()
        actions = quarantine.verify_deployments(
            client, rows, {"g"},
            self.health_from({
                "good": ("ok", ""),
                "bad": ("rate_limited", "cooling down"),
            }),
            apply=True,
        )
        self.assertEqual(actions, [])
        self.assertFalse(rows[1]["model_info"]["blocked"])


class MergingGateway:
    """Exercise writes against the gateway's model-info merge and null rules."""

    def __init__(self, rows):
        self.rows = copy.deepcopy(rows)
        self.posts = []
        self.patches = []
        self.fail_patch = False
        self.fail_post: str | None = None
        self.hide_readback = False
        self.null_clears = False

    def get(self, path) -> dict:
        assert path == "/model/info"
        if self.hide_readback:
            return {"error_status": "unreachable"}
        return {"data": copy.deepcopy(self.rows)}

    def post(self, path, body):
        self.posts.append((path, body))
        if self.fail_post == path:
            return {"error_status": 503}
        info: dict = next(row["model_info"] for row in self.rows if row["model_info"]["id"] == body["model_id"])
        info["blocked"] = path == "/model/block"
        return {"ok": True}

    def patch(self, path, body):
        self.patches.append((path, body))
        if self.fail_patch:
            return {"error_status": 503}
        deployment = path.split("/")[2]
        info: dict = next(row["model_info"] for row in self.rows if row["model_info"]["id"] == deployment)
        info.update({
            k: v for k, v in body["model_info"].items()
            if v is not None or self.null_clears
        })
        return {"ok": True}


class VerifiedQuarantineTest(unittest.TestCase):
    def test_preview_matches_apply_without_mutating_input(self):
        rows = [row("g", "a"), row("g", "b")]
        original = copy.deepcopy(rows)
        def health(_):
            return "unhealthy", "invalid model"
        preview = quarantine.verify_deployments(MergingGateway(rows), rows, {"g"}, health)
        applied_rows = copy.deepcopy(rows)
        actual = quarantine.verify_deployments(
            MergingGateway(applied_rows), applied_rows, {"g"}, health, apply=True,
        )
        self.assertEqual(rows, original)
        self.assertEqual([x["action"] for x in preview], [x["action"] for x in actual])
        self.assertEqual([x["action"] for x in preview], ["blocked", "kept"])
        self.assertEqual(preview[1]["reason"], "last_deployment")

    def test_lost_patch_response_does_not_unblock_marked_deployment(self):
        class LostResponse(MergingGateway):
            def patch(self, path, body):
                super().patch(path, body)
                return {"error_status": "unreachable"}

        rows = [row("g", "a"), row("g", "b")]
        client = LostResponse(rows)
        result = quarantine.verify_deployments(
            client, rows, {"g"}, lambda _: ("unhealthy", "invalid model"), apply=True,
        )
        self.assertEqual(result[0]["detail"], "metadata_write_uncertain")
        self.assertEqual(client.posts, [("/model/block", {"model_id": "a"})])
        self.assertTrue(client.rows[0]["model_info"][quarantine.STRUCTURE_MARKER])

    def test_failed_rollback_keeps_last_sibling_unblocked(self):
        rows = [row("g", "a"), row("g", "b")]
        client = MergingGateway(rows)
        client.fail_patch = True
        client.fail_post = "/model/unblock"
        actions = quarantine.verify_deployments(
            client, rows, {"g"}, lambda _: ("unhealthy", "invalid model"), apply=True,
        )
        self.assertEqual([a["action"] for a in actions], ["failed", "kept"])
        self.assertTrue(rows[0]["model_info"]["blocked"])
        self.assertFalse(rows[1]["model_info"]["blocked"])

    def test_recovery_rollback_restores_ownership_on_gateway(self):
        rows = [row("g", "a", blocked=True)]
        rows[0]["model_info"].update({quarantine.STRUCTURE_MARKER: True,
                                      quarantine.BLOCKED_REASON_FIELD: "invalid model"})
        client = MergingGateway(rows)
        client.hide_readback = True
        actions = quarantine.verify_deployments(
            client, rows, {"g"}, lambda _: ("ok", ""), apply=True,
        )
        self.assertEqual(actions[0]["action"], "failed")
        self.assertEqual(client.rows, rows)

    def test_preview_simulates_recovery_for_sibling_guard(self):
        rows = [row("g", "a", blocked=True), row("g", "b")]
        rows[0]["model_info"][quarantine.STRUCTURE_MARKER] = True
        before = copy.deepcopy(rows)

        def health(deployment):
            return ("ok", "") if deployment == "a" else ("unhealthy", "invalid model")

        preview = quarantine.verify_deployments(MergingGateway(rows), rows, {"g"}, health)
        self.assertEqual(rows, before)
        actual = quarantine.verify_deployments(MergingGateway(rows), rows, {"g"}, health, apply=True)
        self.assertEqual(preview, actual)
        self.assertEqual([a["action"] for a in preview], ["cleared", "blocked"])

    def test_existing_manual_block_is_never_released_on_patch_failure(self):
        rows = [row("g", "good"), row("g", "manual", blocked=True), row("g", "bad")]
        client = MergingGateway(rows)
        client.fail_patch = True
        quarantine.verify_deployments(
            client, rows, {"g"},
            lambda deployment: (
                ("ok", "") if deployment == "good"
                else ("unhealthy", "invalid model")
            ), apply=True,
        )
        self.assertEqual(client.posts[0], ("/model/block", {"model_id": "bad"}))
        self.assertTrue(client.rows[1]["model_info"]["blocked"])
        self.assertNotIn(("/model/unblock", {"model_id": "manual"}), client.posts)

    def test_recovery_clears_real_gateway_metadata_and_checks_readback(self):
        rows = [row("g", "fixed", blocked=True)]
        info = rows[0]["model_info"]
        info[quarantine.STRUCTURE_MARKER] = True
        info[quarantine.BLOCKED_REASON_FIELD] = "upstream_model_rejected: invalid model"
        client = MergingGateway(rows)
        actions = quarantine.verify_deployments(
            client, rows, {"g"}, lambda _: ("ok", ""), apply=True,
        )
        self.assertEqual(actions[0]["action"], "cleared")
        actual = client.get("/model/info")["data"][0]["model_info"]
        self.assertIs(actual["blocked"], False)
        self.assertIs(actual[quarantine.STRUCTURE_MARKER], False)
        self.assertEqual(actual[quarantine.BLOCKED_REASON_FIELD], "")
        self.assertEqual(info[quarantine.BLOCKED_REASON_FIELD], "")

    def test_recovery_does_not_clear_other_owners(self):
        for marker in (quarantine.MARKER, quarantine.BUDGET_MARKER,
                       quarantine.TRIAGE_MARKER, quarantine.LIVE_FAILURE_MARKER,
                       quarantine.CLIPROXY_MANUAL_BLOCK):
            with self.subTest(marker=marker):
                rows = [row("g", "fixed", blocked=True)]
                rows[0]["model_info"].update({quarantine.STRUCTURE_MARKER: True, marker: True})
                client = MergingGateway(rows)
                quarantine.verify_deployments(client, rows, {"g"}, lambda _: ("ok", ""), apply=True)
                self.assertEqual(client.posts, [])
                self.assertTrue(client.rows[0]["model_info"]["blocked"])

    def test_failed_unblock_keeps_marker_and_reason(self):
        rows = [row("g", "fixed", blocked=True)]
        rows[0]["model_info"].update({quarantine.STRUCTURE_MARKER: True,
                                      quarantine.BLOCKED_REASON_FIELD: "upstream_model_rejected: invalid"})
        client = MergingGateway(rows)
        client.fail_post = "/model/unblock"
        result = quarantine.verify_deployments(client, rows, {"g"}, lambda _: ("ok", ""), apply=True)
        self.assertEqual(result[0]["action"], "failed")
        self.assertEqual(client.patches, [])
        self.assertTrue(rows[0]["model_info"][quarantine.STRUCTURE_MARKER])
        self.assertTrue(client.rows[0]["model_info"]["blocked"])

    def test_failed_or_ambiguous_readback_is_not_reported_as_success(self):
        rows = [row("g", "fixed", blocked=True)]
        rows[0]["model_info"].update({quarantine.STRUCTURE_MARKER: True,
                                      quarantine.BLOCKED_REASON_FIELD: "upstream_model_rejected: invalid"})
        client = MergingGateway(rows)
        client.hide_readback = True
        result = quarantine.verify_deployments(client, rows, {"g"}, lambda _: ("ok", ""), apply=True)
        self.assertEqual(result[0]["action"], "failed")
        self.assertTrue(rows[0]["model_info"]["blocked"])


class VerifyDeploymentsConcurrencyTest(unittest.TestCase):
    def test_health_verdicts_are_collected_concurrently(self):
        # The watch tick is probe-bound; asking deployments one at a time
        # made this sweep a sequential tail. A barrier of four only trips
        # when the health calls actually overlap.
        rows = [row("g", f"d{i}") for i in range(4)]
        barrier = threading.Barrier(4, timeout=10)

        def health(deployment):
            barrier.wait()
            return ("ok", "")

        result = quarantine.verify_deployments(
            FakeClient(), rows, {"g"}, health, apply=False
        )
        self.assertEqual(result, [])

    def test_groups_in_use_are_never_probed(self):
        rows = [row("g", "d1"), row("h", "d2")]
        probed = []

        def health(deployment):
            probed.append(deployment)
            return ("ok", "")

        quarantine.verify_deployments(
            FakeClient(), rows, {"g", "h"}, health, apply=False, in_use={"g"}
        )
        self.assertEqual(probed, ["d2"])


if __name__ == "__main__":
    unittest.main()
