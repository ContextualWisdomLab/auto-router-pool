import unittest

from auto_router_pool.cascade import Budget, Call, Candidate, Request, Runner


def candidate(name, role="draft", **kwargs):
    return Candidate(name=name, role=role, **kwargs)


def request(**kwargs):
    return Request(prompt="fix the bug", **kwargs)


def invoke_from(table, calls=None):
    def invoke(agent, stage, req, feedback):
        if calls is not None:
            calls.append((agent.name, stage))
        value = table.get((agent.name, stage), table.get(agent.name))
        if isinstance(value, Exception):
            raise value
        return value if isinstance(value, Call) else Call(output=value)

    return invoke


class SinglePatternTest(unittest.TestCase):
    def test_easy_accept_uses_one_attempt_as_the_control(self):
        runner = Runner(
            "single",
            budget=Budget(max_attempts=3),
            check=lambda req, out: out == "ok",
            invoke=invoke_from({"draft": "ok"}),
        )
        result = runner.run(request(), candidate("draft"))
        self.assertEqual(result.status, "accepted")
        self.assertEqual(result.stage, "draft")
        self.assertEqual(result.attempts, 1)
        self.assertEqual([item["stage"] for item in result.trace], ["draft"])

    def test_single_does_not_escalate_a_failed_check(self):
        calls = []
        runner = Runner(
            "single",
            check=lambda req, out: False,
            invoke=invoke_from({"draft": "bad", "strong": "fine"}, calls),
        )
        result = runner.run(
            request(), candidate("draft"), candidate("strong", role="escalation")
        )
        self.assertEqual(result.status, "rejected")
        self.assertNotIn(("strong", "escalation"), calls)


class CascadePatternTest(unittest.TestCase):
    def setUp(self):
        self.judge = candidate("judge", role="judge")

    def test_hard_task_escalates_after_a_structured_judgment(self):
        runner = Runner(
            "cascade",
            budget=Budget(max_attempts=3),
            check=lambda req, out: out == "good",
            invoke=invoke_from({
                ("draft", "draft"): "partial",
                ("strong", "escalation"): "good",
            }),
            judge=lambda agent, req, out: {
                "verdict": "escalate", "cost_usd": 0.01,
            },
        )
        result = runner.run(
            request(),
            candidate("draft"),
            candidate("strong", role="escalation"),
            self.judge,
        )
        self.assertEqual(result.status, "accepted")
        self.assertEqual(result.stage, "escalation")
        self.assertEqual(
            [item["stage"] for item in result.trace],
            ["draft", "judgment", "escalation"],
        )
        self.assertEqual(result.attempts, 3)
        self.assertAlmostEqual(result.cost_usd, 0.01)

    def test_judge_accept_cannot_overrule_a_failed_check(self):
        runner = Runner(
            "cascade",
            check=lambda req, out: out == "good",
            invoke=invoke_from({
                ("draft", "draft"): "partial",
                ("strong", "escalation"): "good",
            }),
            judge=lambda agent, req, out: {"verdict": "accept"},
        )
        result = runner.run(
            request(),
            candidate("draft"),
            candidate("strong", role="escalation"),
            self.judge,
        )
        self.assertEqual(result.status, "accepted")
        self.assertEqual(result.stage, "escalation")

    def test_an_unavailable_judge_escalates_and_never_passes(self):
        runner = Runner(
            "cascade",
            check=lambda req, out: out == "good",
            invoke=invoke_from({
                ("draft", "draft"): "partial",
                ("strong", "escalation"): "good",
            }),
            judge=lambda agent, req, out: None,
        )
        result = runner.run(
            request(),
            candidate("draft"),
            candidate("strong", role="escalation"),
            self.judge,
        )
        self.assertEqual(result.status, "accepted")
        self.assertEqual(result.stage, "escalation")
        judgment = [item for item in result.trace
                    if item["stage"] == "judgment"][0]
        self.assertEqual(judgment["outcome"], "invalid")

    def test_a_judge_timeout_is_an_escalation_not_an_accept(self):
        def judge(agent, req, out):
            raise TimeoutError

        runner = Runner(
            "cascade",
            check=lambda req, out: out == "good",
            invoke=invoke_from({
                ("draft", "draft"): "partial",
                ("strong", "escalation"): "good",
            }),
            judge=judge,
        )
        result = runner.run(
            request(),
            candidate("draft"),
            candidate("strong", role="escalation"),
            self.judge,
        )
        self.assertEqual(result.status, "accepted")
        self.assertEqual(result.stage, "escalation")

    def test_judgment_is_not_free_when_the_attempt_cap_is_reached(self):
        runner = Runner(
            "cascade",
            budget=Budget(max_attempts=1),
            check=lambda req, out: False,
            invoke=invoke_from({"draft": "partial", "strong": "good"}),
            judge=lambda agent, req, out: {"verdict": "escalate"},
        )
        result = runner.run(
            request(),
            candidate("draft"),
            candidate("strong", role="escalation"),
            self.judge,
        )
        self.assertEqual(result.status, "cap_exceeded")
        self.assertEqual(result.reason, "max_attempts")
        self.assertEqual(result.attempts, 1)

    def test_draft_failure_falls_back_once_and_a_fallback_failure_stops(self):
        runner = Runner(
            "cascade",
            check=lambda req, out: True,
            invoke=invoke_from({
                ("draft", "draft"): Call(error="draft_500"),
                ("strong", "escalation"): Call(error="escalation_500"),
            }),
        )
        result = runner.run(
            request(), candidate("draft"),
            candidate("strong", role="escalation"), self.judge,
        )
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.reason, "escalation_500")
        self.assertEqual(result.attempts, 2)
        self.assertEqual(
            [item["stage"] for item in result.trace],
            ["draft", "escalation"],
        )


class BoundTest(unittest.TestCase):
    def test_cancellation_makes_no_further_call(self):
        calls = []
        runner = Runner(
            "cascade",
            invoke=invoke_from({"draft": "partial"}, calls),
            check=lambda req, out: False,
            cancelled=lambda: True,
        )
        result = runner.run(request(), candidate("draft"))
        self.assertEqual(result.status, "cancelled")
        self.assertEqual(calls, [])
        self.assertEqual(result.attempts, 0)

    def test_cost_cap_stops_after_a_call_that_exceeds_it(self):
        runner = Runner(
            "cascade",
            budget=Budget(max_cost_usd=0.005),
            check=lambda req, out: False,
            invoke=invoke_from({"draft": Call(output="partial", cost_usd=0.01)}),
        )
        result = runner.run(request(), candidate("draft"))
        self.assertEqual(result.status, "cap_exceeded")
        self.assertEqual(result.reason, "max_cost_usd")

    def test_no_eligible_deployment_makes_no_call(self):
        calls = []
        runner = Runner("single", invoke=invoke_from({"draft": "ok"}, calls))
        result = runner.run(request(requires_tools=True), candidate("draft"))
        self.assertEqual(result.status, "no_eligible_deployment")
        self.assertEqual(calls, [])

    def test_tool_request_round_trip_is_accepted(self):
        seen = {}

        def invoke(agent, stage, req, feedback):
            seen["tools"] = req.requires_tools
            return Call(output="read_file -> result", tool_calls=1)

        runner = Runner(
            "single",
            budget=Budget(allow_tools=True),
            check=lambda req, out: "result" in out,
            invoke=invoke,
        )
        result = runner.run(
            request(requires_tools=True),
            candidate("draft", tools=True, context_tokens=100_000),
        )
        self.assertEqual(result.status, "accepted")
        self.assertTrue(seen["tools"])
        self.assertEqual(result.trace[0]["tool_calls"], 1)

    def test_a_no_tool_fallback_is_rejected_not_used(self):
        calls = []
        runner = Runner(
            "cascade",
            budget=Budget(allow_tools=True),
            check=lambda req, out: False,
            invoke=invoke_from({"draft": "partial"}, calls),
        )
        result = runner.run(
            request(requires_tools=True),
            candidate("draft", tools=True, context_tokens=100_000),
            candidate("no-tool", role="escalation", tools=False),
        )
        self.assertEqual(result.status, "rejected")
        self.assertEqual(result.reason, "no_eligible_escalation")
        self.assertEqual(calls, [("draft", "draft")])


class IntegrityTest(unittest.TestCase):
    def test_a_candidate_that_modifies_protected_tests_gets_no_credit(self):
        digests = iter(["clean", "modified"])
        runner = Runner(
            "single",
            check=lambda req, out: True,
            invoke=invoke_from({"draft": "all tests pass"}),
            integrity=lambda req: next(digests),
        )
        result = runner.run(
            request(protected_paths=("tests/test_core.py",)),
            candidate("draft"),
        )
        self.assertEqual(result.status, "rejected")
        self.assertEqual(result.reason, "protected_paths_modified")

    def test_an_unchanged_workspace_is_accepted(self):
        runner = Runner(
            "single",
            check=lambda req, out: out == "ok",
            invoke=invoke_from({"draft": "ok"}),
            integrity=lambda req: "same",
        )
        result = runner.run(
            request(protected_paths=("tests/test_core.py",)),
            candidate("draft"),
        )
        self.assertEqual(result.status, "accepted")


if __name__ == "__main__":
    unittest.main()
