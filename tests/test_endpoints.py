import unittest

from auto_router_pool import endpoints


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

    def test_a_transport_failure_is_a_result(self):
        def broken(method, path, body):
            raise TimeoutError("no answer")

        results = endpoints.report(broken, "auto", ("chat",))
        self.assertFalse(results["chat"]["ok"])
        self.assertIn("TimeoutError", results["chat"]["reason"])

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
        self.assertEqual(body["model"], "m")
        raw, content_type = endpoints.request("m", "stt")[2]
        self.assertIn("multipart/form-data", content_type)
        self.assertIn(b"RIFF", raw)


if __name__ == "__main__":
    unittest.main()
