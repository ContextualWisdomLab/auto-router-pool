import io
import unittest
import wave
from unittest import mock

from auto_router_pool import endpoints

FMT_CHUNK = (
    b"fmt " + (16).to_bytes(4, "little")
    + (1).to_bytes(2, "little") + (1).to_bytes(2, "little")
    + (16000).to_bytes(4, "little") + (32000).to_bytes(4, "little")
    + (2).to_bytes(2, "little") + (16).to_bytes(2, "little")
)


def riff(*chunks: bytes) -> bytes:
    body = b"WAVE" + b"".join(chunks)
    return b"RIFF" + len(body).to_bytes(4, "little") + body


class VerdictTest(unittest.TestCase):
    def test_a_status_code_is_not_the_answer(self):
        # The failure this check exists for: a chat deployment answers an image
        # request with 200 and no images.
        ok, reason = endpoints.verdict("image", 200, {"data": []})
        self.assertFalse(ok)
        self.assertEqual(reason, "empty_image_data")

    def test_a_strategy_marker_rejection_is_reported_with_its_message(self):
        ok, reason = endpoints.verdict(
            "ocr", 400,
            {"error": {"message": "Every deployment for it is a strategy router marker"}},
        )
        self.assertFalse(ok)
        self.assertIn("strategy router marker", reason)

    def test_each_family_needs_its_own_payload(self):
        self.assertTrue(endpoints.verdict("chat", 200, {"choices": [{}]})[0])
        self.assertTrue(endpoints.verdict("image", 200, {"data": [{"b64": "x"}]})[0])
        self.assertTrue(endpoints.verdict("video", 200, {"id": "job"})[0])
        self.assertTrue(endpoints.verdict("ocr", 200, {"pages": [{}]})[0])
        self.assertFalse(endpoints.verdict("ocr", 200, {"pages": []})[0])
        self.assertFalse(endpoints.verdict("video", 200, {})[0])

    def test_a_transcription_needs_a_text_field(self):
        # A silent probe transcribes to an empty string, which is a real answer;
        # a response without the field at all is a provider error.
        self.assertTrue(endpoints.verdict("stt", 200, {"text": ""})[0])
        self.assertFalse(endpoints.verdict("stt", 200, {"transcript": "x"})[0])

    def test_a_wav_body_is_the_speech_answer(self):
        ok, reason = endpoints.verdict("tts", 200, endpoints.silence())
        self.assertTrue(ok)
        self.assertEqual(reason, "ok")

    def test_a_wav_with_real_samples_is_speech(self):
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(16000)
            handle.writeframes((1000).to_bytes(2, "little", signed=True) * 16000)
        ok, reason = endpoints.verdict("tts", 200, buffer.getvalue())
        self.assertTrue(ok)
        self.assertEqual(reason, "ok")

    def test_a_header_without_sample_frames_is_not_speech(self):
        # 44 bytes: the data chunk declares 3200 bytes of samples and carries none.
        header_only = riff(FMT_CHUNK, b"data" + (3200).to_bytes(4, "little"))
        self.assertEqual(len(header_only), 44)
        self.assertFalse(endpoints._is_wav(header_only))
        self.assertEqual(endpoints.verdict("tts", 200, header_only),
                         (False, "not_wav"))

    def test_an_unparseable_container_is_not_speech(self):
        # The JUNK chunk claims 2 GiB, which wave.open rejects with RuntimeError.
        huge_junk = riff(
            FMT_CHUNK,
            b"JUNK" + (0x7FFFFFF0).to_bytes(4, "little"),
            b"data" + (0).to_bytes(4, "little"),
        )
        self.assertFalse(endpoints._is_wav(huge_junk))
        self.assertEqual(endpoints.verdict("tts", 200, huge_junk),
                         (False, "not_wav"))

    def test_a_json_object_is_not_speech(self):
        # A 200 with a JSON body is a provider envelope, not audio.
        ok, reason = endpoints.verdict("tts", 200, {})
        self.assertFalse(ok)
        self.assertEqual(reason, "no_audio_body")

    def test_a_rate_limit_is_not_speech(self):
        ok, reason = endpoints.verdict(
            "tts", 429, {"error": {"message": "rate limit exceeded"}},
        )
        self.assertFalse(ok)
        self.assertTrue(reason.startswith("http_429"))

    def test_the_http_caller_returns_audio_bytes_unchanged(self):
        wav = endpoints.silence()

        class Response:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self):
                return wav

        with mock.patch.object(endpoints.urllib.request, "urlopen",
                               return_value=Response()):
            status, payload = endpoints.default_http("http://gateway.test", "k")(
                "POST", "/v1/audio/speech", {"model": "m", "input": "hi"},
            )
        self.assertEqual(status, 200)
        self.assertEqual(payload, wav)

    def test_a_transport_failure_is_a_sanitized_result(self):
        def broken(method, path, body):
            raise TimeoutError("private gateway address")

        results = endpoints.report(broken, "auto", ("chat",))
        self.assertFalse(results["chat"]["ok"])
        self.assertEqual(results["chat"]["reason"], "transport_error")
        self.assertNotIn("TimeoutError", results["chat"]["reason"])
        self.assertNotIn("private gateway address", results["chat"]["reason"])

    def test_default_http_sanitizes_transport_failure(self):
        with mock.patch.object(
            endpoints.urllib.request, "urlopen",
            side_effect=ConnectionError("private gateway address"),
        ):
            status, payload = endpoints.default_http("http://gateway.test", "k")(
                "POST", "/v1/chat/completions", {"model": "m"},
            )

        self.assertEqual(status, 0)
        self.assertEqual(payload, {"error": {"message": "transport_error"}})

    def test_report_asks_every_family(self):
        seen = []

        def fake(method, path, body):
            seen.append(path)
            return 200, {"choices": [{}], "data": [{"b64": "x"}], "text": "hi",
                         "id": "job", "pages": [{}]}

        results = endpoints.report(fake, "auto", ("chat", "image", "stt", "video", "ocr"))
        self.assertEqual(set(results), {"chat", "image", "stt", "video", "ocr"})
        self.assertTrue(all(entry["ok"] for entry in results.values()))
        self.assertEqual(sorted(seen), sorted([
            "/v1/chat/completions", "/v1/images/generations",
            "/v1/audio/transcriptions", "/v1/videos", "/v1/ocr",
        ]))

    def test_the_probe_payload_is_minimal_and_named(self):
        method, path, body = endpoints.request("m", "tts")
        self.assertEqual(path, "/v1/audio/speech")
        assert isinstance(body, dict)
        self.assertEqual(body["model"], "m")
        audio = endpoints.request("m", "stt")[2]
        assert isinstance(audio, tuple)
        raw, content_type = audio
        self.assertIn("multipart/form-data", content_type)
        self.assertIn(b"RIFF", raw)


if __name__ == "__main__":
    unittest.main()
