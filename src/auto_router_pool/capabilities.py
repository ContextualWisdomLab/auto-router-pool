"""What a deployment can do: declared by a catalogue, measured by a probe.

Three sources describe the same two fields, in decreasing order of authority:

* the deployment itself, asked one tiny call at a time (``client.supported_*``);
* the public catalogues this package already reads (Experiential Labs rows and
  the LiteLLM price map), which describe the model;
* a sibling deployment's inherited metadata, which describes neither.

This module owns the catalogue half so the registration code does not have to
know how a price entry spells "this model takes xhigh".
"""

from __future__ import annotations

CHAT = "/v1/chat/completions"
EMBEDDINGS = "/v1/embeddings"
IMAGES = "/v1/images/generations"
VIDEOS = "/v1/videos/generations"
AUDIO_TRANSCRIPTIONS = "/v1/audio/transcriptions"

# Effort rungs in the order the router spells them, and the per-rung capability
# flag LiteLLM's price map uses. ``medium`` and ``high`` are the rungs every
# reasoning model accepts when it accepts any, so they have no flag of their own.
# ``none`` is a real rung only where a deployment proves it: Anthropic
# deployments accept ``minimal`` and still reject ``none``, so the two are
# never interchangeable and ``none`` is never inferred from a ladder that
# merely starts at ``minimal``.
EFFORT_ORDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
EFFORT_FLAGS = {
    "none": "supports_none_reasoning_effort",
    "minimal": "supports_minimal_reasoning_effort",
    "low": "supports_low_reasoning_effort",
    "xhigh": "supports_xhigh_reasoning_effort",
    "max": "supports_max_reasoning_effort",
}

MODE_ENDPOINTS = {
    "chat": (CHAT,),
    "embedding": (EMBEDDINGS,),
    "embeddings": (EMBEDDINGS,),
    "image_generation": (IMAGES,),
    "image": (IMAGES,),
    "video_generation": (VIDEOS,),
    "video": (VIDEOS,),
    "audio_transcription": (AUDIO_TRANSCRIPTIONS,),
}


def _strings(value) -> list[str]:
    """Normalize a scalar or collection of declared values into nonempty strings."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value if item]
    return []


def _endpoints(source: dict) -> list[str]:
    """Endpoints a catalogue row names, keeping only the ones this router uses."""
    stated = [item for item in _strings(source.get("supported_endpoints"))]
    known = (CHAT, "/v1/responses", EMBEDDINGS, IMAGES, VIDEOS, AUDIO_TRANSCRIPTIONS)
    # A media-mode row (image, video, embedding, transcription) that also names
    # the Responses route is still that media deployment: keeping the chat route
    # would chat-admit it and drop the endpoint its mode implies.
    implied = MODE_ENDPOINTS.get(str(source.get("mode") or "").lower(), ())
    media = bool(implied) and CHAT not in implied
    found = [
        item for item in stated
        if item in known and not (media and item == "/v1/responses")
    ]
    if found:
        # Consumers look chat rows up by the chat route, so a chat-mode row that
        # names only the Responses route keeps the route its mode implies.
        if (CHAT not in found and "/v1/responses" in found
                and str(source.get("mode") or "").lower() == "chat"):
            return [CHAT, *found]
        return found
    mode = str(source.get("mode") or "").lower()
    if mode in MODE_ENDPOINTS:
        return list(MODE_ENDPOINTS[mode])
    modalities = {
        str(item).lower()
        for item in _strings(source.get("supported_output_modalities"))
        + _strings(source.get("output_modalities"))
    }
    if "image" in modalities:
        return [IMAGES]
    if "video" in modalities:
        return [VIDEOS]
    if "embedding" in modalities:
        return [EMBEDDINGS]
    return []


def _efforts(source: dict) -> list[str]:
    """Effort rungs a catalogue row names, or infers from its capability flags."""
    stated = [item for item in _strings(source.get("reasoning_effort_levels"))]
    options = source.get("reasoning_options")
    if isinstance(options, list):
        for option in options:
            if isinstance(option, dict) and option.get("type") == "effort":
                stated.extend(_strings(option.get("values")))
    if stated:
        return [rung for rung in EFFORT_ORDER if rung in stated]
    if not source.get("supports_reasoning"):
        return []
    rungs = ["medium", "high"]
    for rung, flag in EFFORT_FLAGS.items():
        if source.get(flag) is True:
            rungs.append(rung)
    return [rung for rung in EFFORT_ORDER if rung in rungs]


def mode_for_endpoint(endpoint: str) -> str | None:
    """The registered mode implied by one supported API endpoint."""
    for mode, endpoints in MODE_ENDPOINTS.items():
        if endpoint in endpoints:
            return mode
    return None


def chat_admitted(info: dict | None) -> bool:
    """Whether a registered row may receive a chat turn at all.

    A row that declares its endpoints and names no chat route (``chat/completions``
    or ``responses``) is a transcription, speech or media deployment whatever its
    ``mode`` says: the provider answers ``does not serve chat`` on every turn. A row
    with no declared endpoints is not proof either way and stays admitted, so the
    probe can still measure it.
    """
    stated = (info or {}).get("supported_endpoints")
    if not isinstance(stated, list) or not stated:
        return True
    declared = {str(item).lower() for item in stated}
    return CHAT in declared or "/v1/responses" in declared


def from_catalogues(entry: dict | None, price_entry: dict | None = None) -> dict:
    """``reasoning_effort_levels`` / ``supported_endpoints`` from public rows.

    ``entry`` is an Experiential Labs catalogue row (``{"model": {...}}``) and
    ``price_entry`` a LiteLLM price map record. Either may be missing. A key is
    only returned when a catalogue actually states or implies it, so a caller
    can tell "not known yet" from "known to be empty".
    """
    found: dict = {}
    model = (entry or {}).get("model") or {}
    sources = [source for source in (model, price_entry or {}) if isinstance(source, dict)]
    endpoints: list[str] = []
    efforts: list[str] = []
    for source in sources:
        endpoints = endpoints or _endpoints(source)
        efforts = efforts or _efforts(source)
    for source in sources:
        if isinstance(source.get("reasoning"), bool):
            found["supports_reasoning"] = source["reasoning"]
            break
    if endpoints:
        found["supported_endpoints"] = endpoints
    if efforts:
        found.setdefault("supports_reasoning", True)
        found["reasoning_effort_levels"] = efforts
        default = str(
            model.get("default_reasoning_effort")
            or (price_entry or {}).get("default_reasoning_effort")
            or ""
        )
        if default in efforts:
            found["default_reasoning_effort"] = default
    return found


def missing(info: dict) -> list[str]:
    """Which capability keys a registered row still has no answer for.

    ``tool_calling`` is a key like the other two: a deployment whose probe was
    rate-limited or timed out stores nothing, so treating "stored" as "measured"
    would skip it forever and leave it out of every tool tier. Only a verified
    record counts, which also re-asks a deployment whose stored verdict is
    ``unknown``.
    """
    # An explicit empty list is an answer (measured negative evidence), so
    # only absence or null is unanswered.
    absent = [
        key
        for key in ("reasoning_effort_levels", "supported_endpoints")
        if info.get(key) is None
    ]
    tool = info.get("tool_calling")
    if not (isinstance(tool, dict) and tool.get("verified") is True):
        absent.append("tool_calling")
    return absent
