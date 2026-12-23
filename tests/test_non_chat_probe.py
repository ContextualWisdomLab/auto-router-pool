"""Transcription and media deployments never receive a chat probe or a chat tier turn.

The registry labelled whisper, gpt-4o-transcribe and deepgram groups ``mode=chat``.
The discovery path then sent each one a one-token ``/v1/chat/completions`` call, and
the provider answered ``This model does not serve chat. POST /v1/audio/transcriptions``.
These tests pin the fix: a declared non-chat endpoint or a named route removes the
deployment from every chat probe and every chat tier.
"""

import random
import unittest

from auto_router_pool import catalog, client, capabilities, pool

CHAT = "/v1/chat/completions"
TRANSCRIPTION = "/v1/audio/transcriptions"
NOT_CHAT_MESSAGE = (
    "This model does not serve chat. POST /v1/audio/transcriptions on this same "
    "API host with the same API key and model id. Do not send messages."
)


class RecordingGateway:
    """Answers the chat probe with the provider's refusal and records every call."""

    def __init__(self, rows, answer=None, served=None):
        self.rows = rows
        self.served = served
        self.calls = []
        self.patches = []
        self.answer = answer or {
            "error_status": 400,
            "error_body": {"error": {"message": NOT_CHAT_MESSAGE}},
        }

    def get(self, path, timeout=None):
        self.calls.append(("GET", path))
        return {"data": self.rows}

    def post(self, path, body, timeout=None):
        self.calls.append(("POST", path))
        if path == CHAT:
            return self.answer
        return {"error_status": 404}

    def post_with_headers(self, path, body, timeout=None):
        headers = {"x-litellm-model-id": self.served} if self.served else {}
        return self.post(path, body, timeout), headers

    def patch(self, path, body):
        self.patches.append((path, body))
        return {}

    def chat_posts(self):
        return [call for call in self.calls if call == ("POST", CHAT)]


def row(name, mode="chat", endpoints=None, identifier=None, **extra):
    info = {"mode": mode, "id": identifier or name + "-id", **extra}
    if endpoints is not None:
        info["supported_endpoints"] = endpoints
    return {"model_name": name, "model_info": info,
            "litellm_params": {"model": "openai/" + name}}


class ChatProbeRegressionTest(unittest.TestCase):
    def test_a_declared_transcription_row_is_never_chat_probed(self):
        rows = [row("whisper-1", endpoints=[TRANSCRIPTION])]
        gateway = RecordingGateway(rows)
        catalog.probe_missing_capabilities(gateway, rows, limit=5, rotation=0)
        self.assertEqual(gateway.chat_posts(), [])

    def test_an_undeclared_row_that_refuses_chat_records_the_route_it_names(self):
        rows = [row("deepgram-nova-3")]
        gateway = RecordingGateway(rows, served="deepgram-nova-3-id")
        records = catalog.probe_new_deployments(gateway, ["deepgram-nova-3"])
        self.assertEqual(gateway.chat_posts(), [("POST", CHAT)])
        self.assertEqual(records[0]["action"], "non_chat")
        _, body = gateway.patches[0]
        self.assertEqual(
            body["model_info"]["supported_endpoints"], [TRANSCRIPTION]
        )
        self.assertEqual(body["model_info"]["mode"], "audio_transcription")

    def test_the_recorded_route_keeps_the_row_out_of_the_next_run(self):
        rows = [row("deepgram-nova-3")]
        gateway = RecordingGateway(rows, served="deepgram-nova-3-id")
        catalog.probe_new_deployments(gateway, ["deepgram-nova-3"])
        learned = [row("deepgram-nova-3", mode="audio_transcription", endpoints=[TRANSCRIPTION])]
        second = RecordingGateway(learned)
        catalog.probe_missing_capabilities(second, learned, limit=5, rotation=0)
        self.assertEqual(second.chat_posts(), [])

    def test_a_refusal_without_a_named_route_writes_nothing(self):
        rows = [row("mystery")]
        gateway = RecordingGateway(rows, served="mystery-id", answer={
            "error_status": 400,
            "error_body": {"error": {"message": "This model does not serve chat."}},
        })
        records = catalog.probe_new_deployments(gateway, ["mystery"])
        self.assertEqual(records[0]["detail"], "no_route_named")
        self.assertEqual(gateway.patches, [])

    def test_an_unrecognized_named_route_is_not_learned(self):
        rows = [row("mystery")]
        gateway = RecordingGateway(rows, served="mystery-id", answer={
            "error_status": 400,
            "error_body": {"error": {
                "message": "This model does not serve chat. POST /v1/private/control",
            }},
        })
        self.assertIsNone(client.not_chat_route(gateway.answer))
        records = catalog.probe_new_deployments(gateway, ["mystery"])
        self.assertEqual(records[0]["detail"], "no_route_named")
        self.assertEqual(gateway.patches, [])

    def test_probe_with_usage_returns_none_observation_on_not_chat(self):
        gateway = RecordingGateway([row("whisper-1")], answer={
            "error_status": 400,
            "error_body": {"error": {"message": NOT_CHAT_MESSAGE}},
        })
        ok, reason, observation = client.probe_with_usage(gateway, "whisper-1")
        self.assertFalse(ok)
        self.assertEqual(reason, "not_chat")
        self.assertIsNone(observation)

    def test_sibling_refusal_does_not_mislabel_first_deployment(self):
        rows = [
            row("shared-name", identifier="dep-chat"),
            row("shared-name", identifier="dep-audio"),
        ]
        gateway = RecordingGateway(rows, answer={
            "error_status": 400,
            "error_body": {"error": {"message": NOT_CHAT_MESSAGE}},
        })
        records = catalog.probe_new_deployments(gateway, ["shared-name"])
        self.assertEqual(records[0]["detail"], "unattributed")
        self.assertEqual(gateway.patches, [])

    def test_a_one_row_refusal_needs_a_matching_serving_id(self):
        for served in (None, "id-fallback"):
            with self.subTest(served=served):
                gateway = RecordingGateway([row("m", identifier="id-m")], served=served)
                records = catalog.probe_new_deployments(gateway, ["m"])
                self.assertEqual(records[0]["detail"], "unattributed")
                self.assertEqual(gateway.patches, [])

    def test_a_responses_only_chat_row_keeps_its_chat_route(self):
        source = {"supported_endpoints": ["/v1/responses"]}
        self.assertEqual(
            capabilities._endpoints({**source, "mode": "chat"}), [CHAT, "/v1/responses"])
        self.assertEqual(
            capabilities._endpoints({**source, "mode": "responses"}), ["/v1/responses"])

    def test_plan_keeps_the_learned_non_chat_mode_over_the_catalogue(self):
        OWNER = catalog.OWNER
        learned = {"model_name": "whisper-1",
                   "model_info": {"id": "w-id", "mode": "audio_transcription",
                                  "supported_endpoints": [TRANSCRIPTION], OWNER: OWNER},
                   "litellm_params": {"model": "openai/whisper-1"}}
        entry = {"model": {"mode": "chat", "slug": "whisper-1",
                           "output_modalities": ["text"], "status": "active"},
                 "providers": [{"routable": True, "provider_model_id": "whisper-1",
                                "input_nano_usd_per_million": 0,
                                "output_nano_usd_per_million": 0}]}
        planned = catalog.plan(["whisper-1"], {"whisper-1": entry}, [learned], prices={})
        updates = [body for action, body in planned if action == "update"]
        self.assertTrue(updates)
        info = updates[0]["model_info"]
        self.assertEqual(info["mode"], "audio_transcription")
        self.assertEqual(info["supported_endpoints"], [TRANSCRIPTION])

    def test_a_suffixed_route_is_not_stored_as_the_transcription_endpoint(self):
        refusal = {"error_status": 400, "error_body": {"error": {
            "message": "This model does not serve chat. POST /v1/audio/transcriptions-private",
        }}}
        self.assertIsNone(client.not_chat_route(refusal))

    def test_a_media_mode_row_naming_responses_keeps_its_own_endpoint(self):
        # A media row that also names the Responses route must resolve to the
        # route its mode implies, and must not be registered as chat-admitted.
        for mode, implied in capabilities.MODE_ENDPOINTS.items():
            if CHAT in implied:
                continue
            with self.subTest(mode=mode):
                source = {"mode": mode, "supported_endpoints": ["/v1/responses"]}
                self.assertEqual(capabilities._endpoints(source), list(implied))
                declared = capabilities.from_catalogues(None, source)
                self.assertFalse(capabilities.chat_admitted(declared))

    def test_responses_endpoint_survives_alongside_audio_transcriptions(self):
        from auto_router_pool import capabilities

        endpoints = capabilities._endpoints({
            "supported_endpoints": ["/v1/responses", TRANSCRIPTION],
        })
        self.assertIn("/v1/responses", endpoints)
        self.assertTrue(capabilities.chat_admitted({"supported_endpoints": endpoints}))

    def test_the_route_is_read_only_from_a_refusal_of_chat(self):
        refusal = {"error_status": 400, "error_body": {"error": {"message": NOT_CHAT_MESSAGE}}}
        self.assertEqual(client.not_chat_route(refusal), TRANSCRIPTION)
        overload = {"error_status": 429, "error_body": {"error": {"message": NOT_CHAT_MESSAGE}}}
        self.assertIsNone(client.not_chat_route(overload))
        self.assertIsNone(client.not_chat_route(
            {"error_status": 400, "error_body": {"error": {"message": "bad request"}}}))


class ChatAdmissionTest(unittest.TestCase):
    def test_a_transcription_group_is_not_a_chat_tier_member(self):
        rows = [row("whisper-1", endpoints=[TRANSCRIPTION])]
        self.assertFalse(pool.chat_capable(rows, "whisper-1"))

    def test_a_chat_group_that_also_exposes_decisions_stays_admitted(self):
        rows = [row("gpt-6-luna", endpoints=[CHAT, "/v1/decisions"])]
        self.assertTrue(pool.chat_capable(rows, "gpt-6-luna"))

    def test_a_blocked_transcription_sibling_does_not_drop_a_chat_group(self):
        rows = [
            row("shared", endpoints=[TRANSCRIPTION], blocked=True),
            row("shared", endpoints=[CHAT]),
        ]
        self.assertTrue(pool.chat_capable(rows, "shared"))

    def test_a_chat_group_with_a_transcription_sibling_is_not_a_tier_member(self):
        rows = [
            row("shared", endpoints=[CHAT]),
            row("shared", endpoints=[TRANSCRIPTION]),
        ]
        self.assertFalse(pool.chat_capable(rows, "shared"))

    def test_a_responses_only_group_stays_admitted(self):
        self.assertTrue(capabilities.chat_admitted({"supported_endpoints": ["/v1/responses"]}))

    def test_an_undeclared_row_is_not_excluded_without_evidence(self):
        self.assertTrue(capabilities.chat_admitted({}))
        self.assertTrue(capabilities.chat_admitted({"supported_endpoints": []}))


class NonChatPropertyTest(unittest.TestCase):
    """Seeded random registrations: no non-chat row is ever chat-probed or chat-admitted."""

    ENDPOINT_SETS = [
        None, [], [CHAT], [CHAT, "/v1/decisions"], ["/v1/responses"],
        [TRANSCRIPTION], [TRANSCRIPTION, "/v1/realtime/transcription_sessions"],
        ["/v1/images/generations"], ["/v1/videos/generations"], ["/v1/embeddings"],
        ["/v1/decisions"],
    ]
    MODES = ["chat", "completion", "responses", "audio_transcription", "embedding",
             "image_generation", "video_generation", "batch", "decision", "search"]

    def test_no_row_without_a_chat_route_is_ever_chat_probed_or_admitted(self):
        for seed in range(200):
            rng = random.Random(seed)
            rows = []
            for index in range(rng.randint(1, 8)):
                endpoints = rng.choice(self.ENDPOINT_SETS)
                rows.append(row(
                    "group-%d" % index,
                    mode=rng.choice(self.MODES),
                    endpoints=endpoints,
                    identifier="id-%d" % index,
                ))
            gateway = RecordingGateway(rows)
            catalog.probe_missing_capabilities(gateway, rows, limit=50, rotation=0)
            probed = {
                info["model_info"]["id"] for info in rows
                if catalog._chat_identifier(info) is not None
            }
            for info in rows:
                declared = info["model_info"].get("supported_endpoints")
                non_chat_route = isinstance(declared, list) and declared and not any(
                    str(item).lower() in (CHAT, "/v1/responses")
                    for item in declared
                )
                if not capabilities.chat_admitted(info["model_info"]):
                    self.assertNotIn(info["model_info"]["id"], probed, (seed, info))
                    if info["model_info"]["mode"] != "chat":
                        self.assertFalse(pool.chat_capable(rows, info["model_name"]), (seed, info))
                    elif non_chat_route:
                        self.assertFalse(pool.chat_capable(rows, info["model_name"]), (seed, info))
            if not probed:
                self.assertEqual(gateway.chat_posts(), [], seed)


if __name__ == "__main__":
    unittest.main()
