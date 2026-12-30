import asyncio
import sys
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from auto_router_pool import response_guard
from auto_router_pool.response_guard_callback import (
    _rg_chunk_verdict,
    response_guard_verdict,
)


def chat(content="", finish="stop", **message):
    return {"choices": [{"finish_reason": finish,
                          "message": {"content": content, **message}}]}


class VerdictTest(unittest.TestCase):
    def test_refusal_shapes(self):
        self.assertEqual(response_guard_verdict(chat(finish="content_filter")), "refusal")
        self.assertEqual(response_guard_verdict(chat(refusal="no")), "refusal")
        self.assertEqual(response_guard_verdict(chat(
            provider_specific_fields={"stop_reason": "refusal"})), "refusal")
        self.assertEqual(response_guard_verdict(
            {"stop_reason": "refusal", "content": []}, "anthropic_messages"), "refusal")
        self.assertEqual(response_guard_verdict(
            {"output": [{"type": "message", "content": [{"type": "refusal", "refusal": "no"}]}]},
            "responses"), "refusal")

    def test_empty_shapes(self):
        self.assertEqual(response_guard_verdict(chat()), "empty")
        self.assertEqual(response_guard_verdict(chat(finish="length")), "empty")
        self.assertEqual(response_guard_verdict({"choices": []}), "empty")
        self.assertEqual(response_guard_verdict(
            {"stop_reason": "end_turn", "content": []}, "anthropic_messages"), "empty")
        self.assertEqual(response_guard_verdict({"output": []}, "responses"), "empty")
        self.assertEqual(response_guard_verdict(
            {"output": [{"type": "reasoning", "summary": []}]}, "responses"), "empty")

    def test_real_output_passes(self):
        self.assertIsNone(response_guard_verdict(chat("answer")))
        self.assertIsNone(response_guard_verdict(chat(tool_calls=[{"id": "1"}])))
        self.assertIsNone(response_guard_verdict(chat(reasoning_content="thinking")))
        self.assertIsNone(response_guard_verdict(
            {"stop_reason": "tool_use",
             "content": [{"type": "tool_use", "name": "f", "input": {}}]},
            "anthropic_messages"))
        self.assertIsNone(response_guard_verdict(
            {"output": [{"type": "function_call", "name": "f", "arguments": "{}"}]},
            "responses"))
        self.assertIsNone(response_guard_verdict({"data": []}, "aembedding"))

    def test_chunk_verdicts(self):
        def chunk(delta, finish=None):
            return {"choices": [{"delta": delta, "finish_reason": finish}]}
        self.assertEqual(_rg_chunk_verdict(chunk({"refusal": "no"})), ("refusal", False))
        self.assertEqual(_rg_chunk_verdict(chunk({}, "content_filter")), ("refusal", False))
        self.assertEqual(_rg_chunk_verdict(chunk({}, "stop")), ("empty", False))
        self.assertEqual(_rg_chunk_verdict(chunk({"content": "hi"})), (None, True))
        self.assertEqual(_rg_chunk_verdict(chunk({"role": "assistant"})), (None, False))


class FakeClient:
    def __init__(self, names=("advisor_boundary.boundary",)):
        self.names = list(names)
        self.posts = []

    def get(self, path):
        assert path == "/get/config/callbacks"
        return {"callbacks": [{"name": name} for name in self.names]}

    def post(self, path, body):
        self.posts.append((path, body))
        self.names = body["litellm_settings"]["callbacks"]
        return {"message": "ok"}


class InstallTest(unittest.TestCase):
    def test_install_and_register_idempotently(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp)
            advisor = home / "advisor_boundary.py"
            advisor.write_text("boundary = object()\n")
            client = FakeClient()
            first = response_guard.ensure_response_guard(client, home, apply=True)
            self.assertTrue(first["written"])
            self.assertTrue(first["restart_required"])
            text = advisor.read_text()
            self.assertIn(response_guard.BEGIN, text)
            self.assertIn("class ResponseGuard", text)
            compile(text, "advisor_boundary.py", "exec")
            self.assertEqual(client.names[-1], response_guard.CALLBACK_NAME)
            second = response_guard.ensure_response_guard(client, home, apply=True)
            self.assertFalse(second["written"])
            self.assertEqual(len(client.posts), 1)
            self.assertEqual(advisor.read_text(), text)

    def test_missing_advisor_skips(self):
        with TemporaryDirectory() as tmp:
            report = response_guard.ensure_response_guard(FakeClient(), tmp, apply=True)
            self.assertEqual(report["skipped"], "advisor_boundary_missing")

    def test_unreadable_callbacks_fail_closed(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "advisor_boundary.py").write_text("x = 1\n")
            client = mock.Mock()
            client.get.return_value = {"error_status": 503}
            report = response_guard.ensure_response_guard(client, home, apply=True)
            self.assertEqual(report["error"], "callbacks_unreadable")
            self.assertNotIn(response_guard.BEGIN, (home / "advisor_boundary.py").read_text())


class StreamGuardTest(unittest.TestCase):
    def test_pre_output_refusal_raises_before_yielding(self):
        # Load the callback source with a fake LiteLLM surface so the
        # stream wrapper patch can be exercised without the gateway.
        source = Path(response_guard.CALLBACK_SOURCE).read_text()

        class MidStream(Exception):
            def __init__(self, message, model, llm_provider, original_exception,
                         generated_content="", is_pre_first_chunk=False):
                super().__init__(message)
                self.original_exception = original_exception
                self.is_pre_first_chunk = is_pre_first_chunk

        class ContentPolicy(Exception):
            def __init__(self, message, model, llm_provider):
                super().__init__(message)
                self.message = message

        class Guardrail:
            def __init__(self, guardrail_name=None):
                self.guardrail_name = guardrail_name

        chunks = [
            {"choices": [{"delta": {"role": "assistant"}, "finish_reason": None}]},
            {"choices": [{"delta": {"refusal": "no"}, "finish_reason": "content_filter"}]},
        ]

        class Wrapper:
            model = "primary"
            custom_llm_provider = "custom"

            def __init__(self):
                self.items = iter(chunks)

            def __aiter__(self):
                return self

            async def __anext__(self):
                try:
                    return next(self.items)
                except StopIteration:
                    raise StopAsyncIteration from None

            def __next__(self):
                return next(self.items)

        litellm = types.ModuleType("litellm")
        litellm.ContentPolicyViolationError = ContentPolicy
        exceptions = types.ModuleType("litellm.exceptions")
        exceptions.MidStreamFallbackError = MidStream
        guardrail_mod = types.ModuleType("litellm.integrations.custom_guardrail")
        guardrail_mod.CustomGuardrail = Guardrail
        streaming = types.ModuleType("litellm.litellm_core_utils.streaming_handler")
        streaming.CustomStreamWrapper = Wrapper
        modules = {
            "litellm": litellm,
            "litellm.exceptions": exceptions,
            "litellm.integrations": types.ModuleType("litellm.integrations"),
            "litellm.integrations.custom_guardrail": guardrail_mod,
            "litellm.litellm_core_utils": types.ModuleType("litellm.litellm_core_utils"),
            "litellm.litellm_core_utils.streaming_handler": streaming,
        }
        namespace = {}
        with mock.patch.dict(sys.modules, modules):
            exec(compile(source, "response_guard_callback.py", "exec"), namespace)

        async def collect():
            wrapper = Wrapper()
            return [chunk async for chunk in wrapper]

        with self.assertRaises(MidStream) as caught:
            asyncio.run(collect())
        self.assertTrue(caught.exception.is_pre_first_chunk)
        self.assertIsInstance(caught.exception.original_exception, ContentPolicy)


if __name__ == "__main__":
    unittest.main()
