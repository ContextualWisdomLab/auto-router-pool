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

    def test_a_recovered_deployment_is_unblocked(self):
        rows = [row("g", "fixed")]
        rows[0]["model_info"][quarantine.STRUCTURE_MARKER] = True
        rows[0]["model_info"]["blocked"] = True
        client = FakeClient()
        actions = quarantine.verify_deployments(
            client, rows, {"g"}, self.health_from({"fixed": ("ok", "")}), apply=True,
        )
        self.assertEqual(actions[0]["action"], "cleared")
        self.assertEqual(client.posts, [("/model/unblock", {"model_id": "fixed"})])
        self.assertFalse(rows[0]["model_info"]["blocked"])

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
        self.assertEqual(actions[0]["action"], "cleared")
        self.assertFalse(rows[0]["model_info"]["blocked"])
        self.assertNotIn(quarantine.BLOCKED_REASON_FIELD, rows[0]["model_info"])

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


if __name__ == "__main__":
    unittest.main()
