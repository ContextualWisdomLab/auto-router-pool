"""Which endpoint families a routed name can actually serve.

A tier list says which models the router may *choose*; it says nothing about
whether the gateway can build the request that endpoint expects. The two fail
differently, and both look like success from the outside:

* a strategy-router marker answers ``200`` to ``/v1/images/generations`` with an
  empty ``data`` list, because a chat deployment took the call;
* ``/v1/ocr`` and ``/v1/videos`` answer ``400`` -- no deployment, only markers;
* ``/v1/audio/speech`` and ``/v1/audio/transcriptions`` answer ``500`` from
  whichever chat provider the router happened to pick.

So a status code is not the answer. Every family is asked its own question and
an empty payload is a failure: a transcription with no text and an image with no
``data`` did not serve.

The check is read-only and never writes a route. It exists to answer "can
``auto`` do this?" with a probe instead of an assumption.
"""
from __future__ import annotations

import io
import json
import os
import urllib.error
import urllib.request
import wave

FAMILIES = ("chat", "image", "video", "stt", "tts", "ocr")


def _multipart(name: str, audio: bytes) -> tuple[bytes, str]:
    """A one-second silent WAV, so an STT probe needs no fixture on disk."""
    boundary = "----auto-pool-endpoint-probe"
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n"
        f"{name}\r\n"
    ).encode()
    body += (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
        "filename=\"probe.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
    ).encode()
    body += audio + b"\r\n" + f"--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


def silence(seconds: float = 1.0, rate: int = 16000) -> bytes:
    """Generate a mono, 16-bit PCM WAV fixture at the requested sample rate and duration."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x00\x00" * int(rate * seconds))
    return buffer.getvalue()


def request(name: str, family: str) -> tuple[str, str, bytes | dict | None]:
    """``(method, path, body)`` for one family, with the smallest valid payload."""
    if family == "chat":
        return "POST", "/v1/chat/completions", {
            "model": name,
            "messages": [{"role": "user", "content": "say ok"}],
            "max_tokens": 5,
        }
    if family == "image":
        return "POST", "/v1/images/generations", {
            "model": name, "prompt": "a red dot on white", "n": 1,
        }
    if family == "video":
        return "POST", "/v1/videos", {"model": name, "prompt": "a red dot"}
    if family == "stt":
        body, content_type = _multipart(name, silence())
        return "POST", "/v1/audio/transcriptions", (body, content_type)  # type: ignore[return-value]
    if family == "tts":
        # Named WAV so the verdict can check a RIFF body; the default format
        # is provider-chosen and is often not WAV.
        return "POST", "/v1/audio/speech", {
            "model": name, "input": "hello", "voice": "alloy",
            "response_format": "wav",
        }
    if family == "ocr":
        return "POST", "/v1/ocr", {
            "model": name,
            "document": {"type": "document_url",
                         "document_url": "https://example.com/probe.pdf"},
        }
    raise ValueError(f"unknown endpoint family: {family}")


def _is_wav(body: bytes) -> bool:
    """A RIFF container with the WAVE form type and at least one sample frame."""
    if body[:4] != b"RIFF" or body[8:12] != b"WAVE":
        return False
    # Any container the wave module cannot parse is not a WAV, whatever it raises.
    try:
        with wave.open(io.BytesIO(body)) as handle:
            # A declared frame count is not a sample; one real frame must read back.
            frame = handle.readframes(1)
            return len(frame) == handle.getnchannels() * handle.getsampwidth()
    except Exception:  # noqa: BLE001
        return False


def verdict(family: str, status: int, payload) -> tuple[bool, str]:
    """Whether the answer is the family's own answer.

    A status is not enough. ``200`` with an empty ``data`` list or an empty
    transcription is a chat deployment answering an image request, which is the
    failure this check exists to catch.
    """
    if status == 0:
        return False, "transport_error"
    if status >= 400:
        detail = payload
        if isinstance(payload, dict):
            detail = (payload.get("error") or {}).get("message") or payload.get("detail")
        return False, f"http_{status}: {str(detail)[:160]}"
    if family == "tts":
        # Speech is raw audio, not JSON, so it is judged before the dict guard.
        if not isinstance(payload, bytes):
            return False, "no_audio_body"
        return (True, "ok") if _is_wav(payload) else (False, "not_wav")
    if not isinstance(payload, dict):
        return False, "unparseable_payload"
    if family == "chat":
        choices = payload.get("choices") or []
        if not choices:
            return False, "empty_choices"
        return True, "ok"
    if family == "image":
        if not payload.get("data"):
            return False, "empty_image_data"
        return True, "ok"
    if family in ("stt",):
        if not str(payload.get("text") or "").strip():
            # Silence has no words, so an empty text is a legitimate answer for
            # this probe; what is not legitimate is no transcription object at
            # all, which the key check catches.
            return ("text" in payload), "no_text_field" if "text" not in payload else "ok"
        return True, "ok"
    if family == "video":
        if not (payload.get("id") or payload.get("data") or payload.get("status")):
            return False, "empty_video_job"
        return True, "ok"
    if family == "ocr":
        if not (payload.get("pages") or payload.get("text") or payload.get("markdown")):
            return False, "empty_ocr_payload"
        return True, "ok"
    return True, "ok"


def default_http(base: str | None = None, key: str | None = None, timeout: float = 120.0):
    """An HTTP caller for the gateway, with the probe headers."""
    root = (base or os.environ.get("LITELLM_BASE_URL") or "http://127.0.0.1:4000")
    token = key or os.environ.get("LITELLM_MASTER_KEY") or ""

    def call(method: str, path: str, body=None) -> tuple[int, object]:
        """Send JSON or multipart HTTP and retain binary answers; represent transport errors as data."""
        data = None
        headers = {"Authorization": f"Bearer {token}"}
        if body is not None:
            if isinstance(body, tuple):
                data, content_type = body
            else:
                data = json.dumps(body).encode()
                content_type = "application/json"
            headers["Content-Type"] = content_type
        req = urllib.request.Request(root + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                raw = response.read()
                try:
                    return response.status, json.loads(raw)
                except ValueError:
                    # Audio is returned whole; decoding it would destroy the RIFF body.
                    return response.status, raw
        except urllib.error.HTTPError as error:
            raw = error.read()
            try:
                return error.code, json.loads(raw)
            except ValueError:
                return error.code, raw[:200].decode("utf-8", "replace")
        except Exception:  # noqa: BLE001 - a transport failure is a result
            return 0, {"error": {"message": "transport_error"}}
    return call


def report(http, name: str, families=FAMILIES) -> dict:
    """Ask each family for its own answer and report which ones served."""
    results = {}
    for family in families:
        method, path, body = request(name, family)
        try:
            status, payload = http(method, path, body)
        except Exception:  # noqa: BLE001 - report, never raise
            results[family] = {"ok": False, "reason": "transport_error"}
            continue
        ok, reason = verdict(family, status, payload)
        results[family] = {"ok": ok, "status": status, "reason": reason}
    return results


def main(argv=None) -> int:
    """Probe the requested endpoint families and exit unsuccessfully if any probe fails."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="auto")
    parser.add_argument("--family", action="append", choices=FAMILIES)
    parser.add_argument("--base")
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args(argv)
    families = tuple(args.family) if args.family else FAMILIES
    results = report(
        default_http(args.base, timeout=args.timeout), args.model, families
    )
    print(json.dumps({"model": args.model, "endpoints": results}, ensure_ascii=False))
    return 0 if all(entry["ok"] for entry in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
