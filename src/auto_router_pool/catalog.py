"""Register upstream catalogue models the gateway does not carry yet.

A model missing from the registry is invisible to the router however good it is,
and the upstream catalogue is the only place a model exists before anyone adds
it. This stage plans one deployment per eligible catalogue model and writes only
registrations: block flags stay with the quarantine sweep, because a probe can
prove a deployment is dead but cannot prove an account is out of credit.

The transport is chosen from what the catalogue says the model *is*. A model
that serves decisions natively (``/v1/systemone``, "decision model") cannot use
the OpenAI chat transport: that sends ``/v1/decisions`` and the provider refuses
it. Such a model gets the generic SystemOne transport instead, which keeps the
model id and posts the native ``state``/``questions`` body.
"""
from __future__ import annotations

import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request

from . import capabilities
from . import jsonstore
from . import limits
from . import retirements
from . import stored_credentials

API = "https://api.experientiallabs.ai"
CREDENTIAL = "experientiallabs-shared"
OWNER = "auto_pool_catalog"
# The block-flipping predecessor owned the same rows; adopting them migrates the
# transport (clef) instead of leaving a second, dead deployment behind.
LEGACY_OWNER = "experientiallabs-sync-v1"
# The registry was 396 rows when this stage was added; leave headroom for the
# full catalogue instead of failing the whole run at the old 512/768 limits.
MAX_DEPLOYMENTS = 1024

DECISION_WORDS = ("decision model", "systemone")
SEARCH_ENDPOINT = "/v1/search"
ROUTING_SUFFIXES = (
    "-openrouter",
    "-nim",
    "-experiential",
    "-experientiallabs",
    "-cliproxy",
    "-cliproxyapi",
    "-vertex",
    "-bedrock",
    "-azure",
)
COMPATIBLE = {"openai", "xai", "moonshot", "deepseek", "zai", "cognition"}
PUBLISHERS = {
    "openai": ("OpenAI", "openai"), "anthropic": ("Anthropic", "anthropic"),
    "google": ("Google", "gemini"), "gemini": ("Google", "gemini"),
    "vertex": ("Google", "gemini"), "vertex ai": ("Google", "gemini"),
    "xai": ("xAI", "xai"), "x.ai": ("xAI", "xai"), "x-ai": ("xAI", "xai"),
    "moonshot": ("Moonshot AI", "moonshot"), "moonshot ai": ("Moonshot AI", "moonshot"),
    "moonshotai": ("Moonshot AI", "moonshot"),
    "deepseek": ("DeepSeek", "deepseek"),
    "z.ai": ("Z.ai", "zai"), "z-ai": ("Z.ai", "zai"), "zai": ("Z.ai", "zai"),
    "cognition": ("Cognition", "cognition"),
    "perplexity": ("Perplexity", None), "perplexity ai": ("Perplexity", None),
    "mistral": ("Mistral AI", None), "mistralai": ("Mistral AI", None),
    "mistral ai": ("Mistral AI", None),
    "meta": ("Meta", None), "meta-llama": ("Meta", None),
    "llama": ("Meta", None),
    "qwen": ("Alibaba Qwen", None), "alibaba": ("Alibaba Qwen", None),
    "alibaba cloud": ("Alibaba Qwen", None),
    "cohere": ("Cohere", None), "nvidia": ("NVIDIA", None),
    "bytedance": ("ByteDance", None), "bytedance-seed": ("ByteDance", None),
    "inclusionai": ("InclusionAI", None), "inclusion ai": ("InclusionAI", None),
    "greenference": ("Greenference", None), "cloudflare": ("Cloudflare", None),
    "relace": ("Relace", None), "elevenlabs": ("ElevenLabs", None),
    "morph": ("Morph", None), "tencent": ("Tencent", None),
}
# A router such as OpenRouter is not the original supplier; its model id
# prefix (``perplexity/sonar-pro``) is. These names are only used when the
# catalogue's maker field is absent.
PROVIDER_PUBLISHERS = {
    "openai": "OpenAI", "anthropic": "Anthropic", "google": "Google",
    "gemini": "Google", "vertex": "Google", "vertex_ai": "Google",
    "xai": "xAI", "x.ai": "xAI", "moonshot": "Moonshot AI",
    "deepseek": "DeepSeek", "zai": "Z.ai", "z.ai": "Z.ai",
    "perplexity": "Perplexity", "mistral": "Mistral AI", "mistralai": "Mistral AI",
    "meta": "Meta", "meta-llama": "Meta", "qwen": "Alibaba Qwen",
    "alibaba": "Alibaba Qwen", "cohere": "Cohere", "nvidia": "NVIDIA",
    "bytedance": "ByteDance", "inclusionai": "InclusionAI",
    "greenference": "Greenference", "cloudflare": "Cloudflare",
    "relace": "Relace", "elevenlabs": "ElevenLabs", "morph": "Morph",
    "tencent": "Tencent",
}
# Model families whose names survive the catalogue's missing maker field.
FAMILY_PUBLISHERS = (
    ("gpt", "OpenAI"), ("whisper", "OpenAI"), ("o1", "OpenAI"),
    ("o3", "OpenAI"), ("o4", "OpenAI"), ("claude", "Anthropic"),
    ("gemini", "Google"), ("gemma", "Google"), ("grok", "xAI"),
    ("glm", "Z.ai"), ("kimi", "Moonshot AI"), ("qwen", "Alibaba Qwen"),
    ("mistral", "Mistral AI"), ("codestral", "Mistral AI"),
    ("ministral", "Mistral AI"), ("llama", "Meta"), ("muse-spark", "Meta"),
    ("sonar", "Perplexity"), ("perplexity", "Perplexity"),
    ("deepseek", "DeepSeek"), ("nemotron", "NVIDIA"), ("command-r", "Cohere"),
    ("relace", "Relace"), ("scribe", "ElevenLabs"), ("morph", "Morph"),
    ("tencent", "Tencent"),
)


def strip_routing_suffix(name: str) -> str:
    """Remove a provider-routing suffix from a public model group name.

    ``gpt-4o-openrouter`` and ``llama-nim`` are the same models as their bare
    names. Keeping the suffix creates a second group that Artificial Analysis
    cannot score, so discovery always publishes the canonical name.
    """
    value = str(name or "")
    changed = True
    while changed:
        changed = False
        low = value.lower()
        for suffix in ROUTING_SUFFIXES:
            if low.endswith(suffix) and len(value) > len(suffix):
                value = value[: -len(suffix)]
                changed = True
                break
    return value


def _maker_key(maker) -> str:
    """Normalize a publisher label, treating explicit unknown markers as absent."""
    value = maker.strip() if isinstance(maker, str) else ""
    if value.casefold() in {"", "null", "none", "unknown"}:
        return ""
    return value.casefold()


def _publisher(value: str) -> str | None:
    """Resolve a known publisher label or provider ID without guessing a model family."""
    key = _maker_key(value)
    if not key:
        return None
    entry = PUBLISHERS.get(key)
    if entry:
        return entry[0]
    return PROVIDER_PUBLISHERS.get(key.replace(" ", "_")) or PROVIDER_PUBLISHERS.get(key)


def _family_publisher(*names: str) -> str | None:
    """Resolve the first documented publisher family prefix among upstream names."""
    for name in names:
        low = str(name or "").casefold().rsplit("/", 1)[-1]
        if not low:
            continue
        for prefix, publisher in FAMILY_PUBLISHERS:
            if low == prefix or low.startswith(prefix + "-") or low.startswith(prefix + "."):
                return publisher
    return None


def search_endpoint(entry: dict) -> str | None:
    """The search route for a catalogue entry, when it is search-only.

    A search model answers ``/v1/search`` rather than a conversation. It must
    not be registered as chat: the router would send a chat turn it cannot
    answer, and the group would sit in a tier looking healthy.
    """
    model = entry.get("model") or {}
    endpoints = [str(item).lower() for item in (model.get("supported_endpoints") or [])]
    if any("/search" in item for item in endpoints):
        return SEARCH_ENDPOINT
    mode = str(model.get("mode") or model.get("type") or "").lower()
    if mode in {"search", "search_api", "search-api"}:
        return SEARCH_ENDPOINT
    slug = str(model.get("slug") or "").lower()
    if slug.endswith("-search") or slug.endswith("-search-api"):
        return SEARCH_ENDPOINT
    return None

# Gemini, Anthropic, Z.ai and xAI refuse a request that carries
# prompt_cache_key; OpenAI still accepts it.
DROP_PARAM = "prompt_cache_key"
DROP_PROVIDERS = frozenset({"gemini", "anthropic", "zai", "xai"})
DROP_NAME_TOKENS = ("gemini", "claude", "glm", "grok")
REASONING_PARAM = "reasoning_effort"


def load_key(home: Path, environ=None) -> str | None:
    """The Experiential Labs key, from the environment or the sync env file."""
    environ = os.environ if environ is None else environ
    value = environ.get("EXPERIENTIALLABS_API_KEY")
    if value:
        return value
    path = Path(home) / "experientiallabs-sync.env"
    if not path.exists():
        return None
    for line in path.read_text().splitlines():
        name, separator, value = line.strip().removeprefix("export ").partition("=")
        if separator and name.strip().lower() == "experientiallabs_api_key":
            value = value.strip().strip("\"'")
            if value:
                return value
    return None


def _get_json(url: str, key: str | None = None, timeout: float = 60):
    """Read public or bearer-authenticated JSON before the configured deadline."""
    headers = {"Authorization": "Bearer " + key} if key else {}
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def fetch_public(api: str = API, timeout: float = 60) -> dict[str, dict]:
    """Fetch the public catalogue without using a host-side credential."""
    def page_at(offset: int) -> dict:
        """Fetch one bounded public catalogue page."""
        page = _get_json(
            api + "/api/models?" + urllib.parse.urlencode({"limit": 500, "offset": offset}),
            timeout=timeout,
        )
        if not isinstance(page.get("models"), list):
            raise ValueError("invalid public catalogue page")
        return page

    first = page_at(0)
    total = first.get("total", 0)
    if not isinstance(total, int) or total < 0:
        raise ValueError("invalid public catalogue total")
    if total > 20_000:
        raise ValueError("public catalogue did not terminate")
    page_size = len(first["models"])
    if total > page_size and page_size <= 0:
        raise ValueError("public catalogue page is empty before its total")
    offsets = list(range(page_size, total, page_size)) if page_size else []
    pages = [first]
    if offsets:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(offsets))) as pool:
            pages.extend(pool.map(page_at, offsets))

    public: dict[str, dict] = {}
    for page in pages:
        for item in page["models"]:
            slug = ((item or {}).get("model") or {}).get("slug")
            if slug:
                public[slug] = item
    if not public:
        raise ValueError("catalogue is empty")
    return public


def fetch(api: str = API, key: str = "", timeout: float = 60) -> tuple[set[str], dict]:
    """The models this account can call, and the public catalogue rows.

    The authenticated list is the authority for what can be called at all: the
    public catalogue also advertises models the account cannot reach, and
    registering one of those creates a group that can never answer.
    """
    auth = _get_json(api + "/v1/models", key, timeout)
    ids = {item.get("id") for item in auth.get("data") or [] if item.get("id")}
    public = fetch_public(api, timeout)
    if not ids:
        raise ValueError("catalogue is empty")
    return ids, public


def route(entry: dict) -> dict | None:
    """The first routable provider route for a model, if any."""
    routes = [
        item for item in (entry.get("providers") or [])
        if isinstance(item, dict) and item.get("routable")
    ]
    return routes[0] if routes else None


def batch_route(entry: dict) -> dict | None:
    """A provider route for a batch entry, even though it is not chat-routable.

    The catalogue marks batch providers ``routable: null`` because they cannot
    answer a synchronous chat request. That is precisely why the batch model
    still needs a registration of its own.
    """
    routes = [
        item for item in (entry.get("providers") or [])
        if isinstance(item, dict) and item.get("provider")
    ]
    return next((item for item in routes if item.get("routable")), routes[0] if routes else None)


def decisions_endpoint(entry: dict) -> str | None:
    """Which decision API the catalogue says this model speaks, if any.

    Two shapes exist. A native model takes ``state`` + ``questions`` on
    ``/v1/systemone``; an OpenAI-shaped model takes ``input`` + ``questions`` on
    ``/v1/decisions``. They need different transports, and a model that also
    serves chat is capable of deciding but is not decision-only.
    """
    model = entry.get("model") or {}
    endpoints = [str(item).lower() for item in (model.get("supported_endpoints") or [])]
    text = " ".join(
        str(model.get(field) or "") for field in ("description", "display_name", "availability")
    ).lower()
    if any("systemone" in item for item in endpoints) or "systemone" in text:
        return "/v1/systemone"
    decisions = any("/decisions" in item for item in endpoints)
    chat = any("chat/completions" in item for item in endpoints)
    if decisions and not chat:
        return "/v1/decisions"
    # A vendor may state exclusivity in prose instead of an endpoint list.
    if "/decisions" in text and any(
        marker in text for marker in ("decision-only", "not a chat")
    ):
        return "/v1/decisions"
    return None


BATCH_ENDPOINT = "/v1/batches"
# The catalogue carries no shared mode field, so the output modality is what
# makes a model a generator. LiteLLM needs the mode spelled its way, or the
# model is offered as a chat model the router would send a prompt it cannot
# answer.
MEDIA_MODES = {"image": "image_generation", "video": "video_generation"}


def batch_endpoint(entry: dict) -> str | None:
    """The batch route for a catalogue entry, or ``None`` when it is not batch-only.

    LiteLLM marks a batch deployment with ``model_info.mode: batch`` so it is
    not offered as an interactive chat model. The upstream catalogue has no
    shared mode field, so the batch endpoint or the conventional ``-batch`` /
    ``:batch`` name is the claim. A model that also advertises chat is a chat
    model with batch support, not a batch-only deployment.
    """
    model = entry.get("model") or {}
    endpoints = [str(item).lower() for item in (model.get("supported_endpoints") or [])]
    if any("chat/completions" in item for item in endpoints):
        return None
    if any(item.endswith("/batches") or item.endswith("/batch") for item in endpoints):
        return BATCH_ENDPOINT
    provider_id = str((route(entry) or {}).get("provider_model_id") or "").lower()
    slug = str(model.get("slug") or "").lower()
    display = str(model.get("display_name") or "").lower()
    if slug.endswith("-batch") or "(batch)" in display or provider_id.endswith(":batch"):
        return BATCH_ENDPOINT
    return None


def is_decisions_model(entry: dict) -> bool:
    """Whether the catalogue describes a decision-only model.

    The endpoint matters for the transport: registering a native model through
    the OpenAI chat transport would send ``/v1/decisions`` and be refused, while
    an OpenAI-shaped decision model must keep that route.
    """
    model = entry.get("model") or {}
    if str(model.get("mode") or "").lower() in {"decision", "decisions", "evaluation"}:
        return True
    return decisions_endpoint(entry) is not None


def upstream_model(transport: str, slug: str) -> str:
    """``transport/model`` with the provider's own model id, not a path.

    A catalogue slug can carry the supplier's route (``devin/gemini-3-8-flash``)
    while the transport is the native API. Sending ``gemini/devin/gemini-3-8-flash``
    asks Gemini for a model named ``devin/gemini-3-8-flash``, which it rejects with
    ``GetModelRequest.name: unexpected model name format`` -- a 400 the router
    would otherwise spend a retry on. The native APIs take a bare model id, so the
    route prefix is dropped there; an OpenAI-compatible surface keeps the path it
    was given.
    """
    model = (slug or "").strip()
    while model.startswith(transport + "/"):
        model = model[len(transport) + 1:]
    if transport != "openai" and "/" in model:
        model = model.rsplit("/", 1)[-1]
    return transport + "/" + model


def prompt_cache_drop(params: dict) -> dict:
    """Add prompt_cache_key to a deployment that would be sent it and refuse it."""
    model = str(params.get("model") or "")
    provider = model.split("/", 1)[0] if "/" in model else ""
    tail = model.split("/")[-1].lower()
    if provider not in DROP_PROVIDERS and not any(t in tail for t in DROP_NAME_TOKENS):
        return params
    drop = [item for item in (params.get("additional_drop_params") or []) if isinstance(item, str)]
    if DROP_PARAM in drop:
        return params
    return {**params, "additional_drop_params": drop + [DROP_PARAM]}


def is_anthropic_provider(params: dict) -> bool:
    """Whether a deployment routes through LiteLLM's native Anthropic transport."""
    provider = str(params.get("custom_llm_provider") or "").strip().lower()
    if provider == "anthropic":
        return True
    model = str(params.get("model") or "").strip().lower()
    return model.startswith("anthropic/")


def reasoning_effort_allowed(params: dict, info: dict) -> dict:
    """Let LiteLLM pass ``reasoning_effort`` when metadata declares it.

    LiteLLM validates a request parameter against its static provider/model
    map and raises ``UnsupportedParamsError`` for a model it does not know,
    even when the model card and the public catalogue record its effort levels.
    Registering that metadata without allowing the parameter leaves a tier
    whose every request fails. An explicit ``supported_openai_params`` list
    without ``reasoning_effort`` is negative evidence and stays respected.

    Native Anthropic deployments are the exception: LiteLLM already translates
    ``reasoning_effort`` into ``thinking`` / ``output_config.effort`` on that
    transport, and putting ``reasoning_effort`` in ``allowed_openai_params``
    triggers ``apply_openai_param_overrides`` to also forward the raw field
    verbatim, which Anthropic rejects with ``400 Extra inputs are not
    permitted``. Strip it there instead of adding it.
    """
    allowed = [
        item for item in (params.get("allowed_openai_params") or [])
        if isinstance(item, str)
    ]
    if is_anthropic_provider(params):
        if REASONING_PARAM not in allowed:
            return params
        return {
            **params,
            "allowed_openai_params": [
                item for item in allowed if item != REASONING_PARAM
            ],
        }
    declared = info.get("supported_openai_params")
    if isinstance(declared, list) and declared:
        if REASONING_PARAM not in {str(item) for item in declared}:
            return params
    elif info.get("supports_reasoning") is not True and not info.get("reasoning_effort_levels"):
        return params
    if REASONING_PARAM in allowed:
        return params
    return {**params, "allowed_openai_params": allowed + [REASONING_PARAM]}


def resolve_publisher(slug: str, model: dict, provider_route: dict, prices: dict | None):
    """``(publisher, transport)`` from catalogue metadata.

    The upstream transport is often the OpenAI-compatible Experiential surface,
    so ``openai/sonar-pro`` must not make the original supplier disappear. The
    maker field is preferred, then the provider route, then the model-id prefix
    and finally the model family. Only transports verified against the upstream
    API are named; anything else goes through the OpenAI-compatible surface.
    """
    maker = model.get("maker")
    publisher = _publisher(maker) if isinstance(maker, str) else None
    publisher = publisher or _publisher(str(provider_route.get("provider") or ""))

    provider_id = provider_route.get("provider_model_id")
    provider_id = provider_id.lstrip("~") if isinstance(provider_id, str) else ""
    prefix, separator, tail = provider_id.partition("/")
    if not publisher and separator:
        publisher = _publisher(prefix)

    if not publisher:
        publisher = _family_publisher(slug, provider_id, tail)

    native = None
    for value in (maker, provider_route.get("provider"), prefix if separator else ""):
        if isinstance(value, str) and value.strip():
            native = PUBLISHERS.get(value.strip().casefold(), (None, None))[1]
            if native:
                break

    if not publisher and isinstance(prices, dict):
        canonical = next(
            (
                key for key in (slug, provider_id, tail)
                if (prices.get(key) or {}).get("mode") == "chat"
            ),
            None,
        )
        if canonical:
            native = (prices.get(canonical) or {}).get("litellm_provider")
            publisher = _publisher(str(native or ""))

    transport = native if native in COMPATIBLE or native == "anthropic" else "openai"
    return publisher or "Unknown", transport


def _same(previous: dict | None, body: dict) -> bool:
    """Compare all managed route and metadata fields, excluding the deployment ID."""
    if not previous:
        return False
    params = previous.get("litellm_params") or {}
    info = previous.get("model_info") or {}
    return (
        all(params.get(key) == value for key, value in body["litellm_params"].items())
        and all(
            info.get(key) == value
            for key, value in body["model_info"].items()
            if key != "id"
        )
    )


def utc_now() -> str:
    """ISO-8601 UTC stamp, the format the removal ledger is written in."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _price_entry(prices, *keys) -> dict | None:
    """The LiteLLM price-map record for a catalogue model, by any of its names."""
    if not isinstance(prices, dict):
        return None
    for key in keys:
        name = str(key or "").lstrip("~")
        if not name:
            continue
        entry = prices.get(name) or prices.get(name.removesuffix(":free"))
        if isinstance(entry, dict):
            return entry
    return None


REMOVED_FILE = "auto-pool-removed.json"
PENDING_REMOVALS_FILE = "auto-pool-pending-removals.json"
# Action details that mean a withdrawal could not be settled durably.
_REMOVAL_FAILURES = frozenset({
    "removal_intent_unconfirmed", "remove_readback_unavailable",
})
# How long a model the upstream answered 404 for is kept out of discovery. A
# provider that stops serving a model usually restores it (or never does); one
# day is long enough to stop the add/remove loop a discovery tick would run
# every fifteen minutes, and short enough to pick the model up again.
REMOVED_TTL_HOURS = 24


def load_removed(home: Path) -> dict:
    """Names discovery must not re-add yet: ``{name: {"at": ..., "reason": ...}}``."""
    data = jsonstore.read(Path(home) / REMOVED_FILE, {})
    return data if isinstance(data, dict) else {}


def _within_removed_ttl(stamp, moment: datetime) -> bool:
    """Whether an ISO timestamp is still inside ``REMOVED_TTL_HOURS``."""
    try:
        when = datetime.fromisoformat(str(stamp))
    except (TypeError, ValueError):
        return False
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return (moment - when).total_seconds() < REMOVED_TTL_HOURS * 3600


def _unparsed_endpoint(text: str) -> str:
    """Identity for an api_base that cannot be reduced safely, without echoing it."""

    digest = hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()
    return "unparsed-sha256-" + digest[:16]


def _public_endpoint(api_base) -> str:
    """``api_base`` reduced to scheme, host, port and a digest of its path.

    The identity is written to the removal ledger and to plan reports, so URL
    userinfo (``user:pass@``), query values and fragments -- where a token can
    ride -- are dropped. Two endpoints that differ only in those parts are the
    same route. A path can carry a token too, but it also tells two endpoints
    on one host apart, so it is hashed rather than dropped: dropping it would
    let a withdrawal on one path delete a healthy deployment on another.
    """
    text = str(api_base or "").strip()
    if not text:
        return ""
    try:
        parts = urllib.parse.urlsplit(text)
        host = parts.hostname or ""
        port = parts.port
    except ValueError:
        return _unparsed_endpoint(text)
    if not parts.scheme or not host:
        # Not a URL we can reduce safely; keep it distinct without echoing it.
        return _unparsed_endpoint(text)
    netloc = f"[{host}]" if ":" in host else host
    if port is not None:
        netloc = f"{netloc}:{port}"
    endpoint = f"{parts.scheme.lower()}://{netloc}"
    path = parts.path.rstrip("/")
    if path:
        digest = hashlib.sha256(path.encode("utf-8", "surrogatepass")).hexdigest()
        endpoint = f"{endpoint}/path-sha256-{digest[:16]}"
    if parts.query:
        digest = hashlib.sha256(parts.query.encode("utf-8", "surrogatepass")).hexdigest()
        endpoint = f"{endpoint}?query-sha256-{digest[:16]}"
    return endpoint


def route_identity(row: dict) -> str:
    """Canonical non-secret route identity for one deployment row.

    Includes ``litellm_params.model`` and, when present, its endpoint/credential
    qualifiers (``api_base``, ``litellm_credential_name``/``model_info.credential``,
    ``custom_llm_provider``) so two deployments sharing the same model string on
    different endpoints or credentials are tracked independently. The endpoint
    carries no userinfo, query, fragment or readable path (``_public_endpoint``),
    and the credential is its registry name, never its secret.
    """
    params = row.get("litellm_params") or {}
    info = row.get("model_info") or {}
    model = str(params.get("model") or "").strip()
    if not model:
        return ""
    parts = [model]
    api_base = _public_endpoint(params.get("api_base"))
    if api_base:
        parts.append(f"base={api_base}")
    credential = str(
        params.get("litellm_credential_name") or info.get("credential") or ""
    ).strip()
    if credential:
        parts.append(f"cred={credential}")
    provider = str(params.get("custom_llm_provider") or "").strip()
    if provider:
        parts.append(f"provider={provider}")
    return "|".join(parts)


def _active_entry_routes(entry: dict, moment: datetime) -> set[str]:
    """Withdrawn routes of a single ledger entry that are still inside TTL."""
    route_at = entry.get("route_at")
    if isinstance(route_at, dict):
        return {
            str(route) for route, stamp in route_at.items()
            if route and _within_removed_ttl(stamp, moment)
        }
    if not _within_removed_ttl(entry.get("at"), moment):
        return set()
    return {str(route) for route in (entry.get("routes") or []) if route}


def record_removed(
    home: Path,
    names,
    reason: str,
    routes=None,
    now: datetime | None = None,
    at: str | None = None,
) -> dict:
    """Add names to the removal ledger, keeping active per-route TTLs.

    ``routes`` maps a group name to the upstream routes
    (``litellm_params.model``) that were confirmed withdrawn. Each route stores
    its own timestamp in ``route_at`` so an expired withdrawn route is never
    re-purged when a sibling route in the same group is withdrawn later.
    """
    ledger = load_removed(home)
    moment = now or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    stamp = at or (moment.isoformat() if now is not None else utc_now())
    routes = routes or {}
    for name in names:
        if not name:
            continue
        key = str(name)
        previous = ledger.get(key) if isinstance(ledger.get(key), dict) else {}
        route_at: dict[str, str] = {}
        prev_route_at = previous.get("route_at")
        if isinstance(prev_route_at, dict):
            for route, prev_stamp in prev_route_at.items():
                if route and _within_removed_ttl(prev_stamp, moment):
                    route_at[str(route)] = str(prev_stamp)
        else:
            prev_at = previous.get("at")
            if _within_removed_ttl(prev_at, moment):
                for route in previous.get("routes") or []:
                    if route:
                        route_at[str(route)] = str(prev_at)
        for route in routes.get(name, ()):
            if route:
                route_at[str(route)] = stamp
        # An active window is never extended by re-recording the same name:
        # the first stamp and reason stand, and only a newly withdrawn
        # route earns its own route_at stamp.
        active = _within_removed_ttl(previous.get("at"), moment) or bool(
            _active_entry_routes(previous, moment)
        ) if previous else False
        entry: dict = {
            "at": previous.get("at") if active and previous.get("at") else stamp,
            "reason": previous.get("reason") if active and not routes.get(name)
            else reason,
        }
        if route_at:
            entry["routes"] = sorted(route_at)
            entry["route_at"] = dict(sorted(route_at.items()))
        ledger[key] = entry
    if not jsonstore.write_atomic(Path(home) / REMOVED_FILE, ledger):
        raise OSError("removal ledger write unconfirmed; it may already be visible")
    return ledger


def load_pending_removals(home: Path) -> dict[str, dict]:
    """Read delete intents; an unreadable or malformed journal fails closed."""
    path = Path(home) / PENDING_REMOVALS_FILE
    if not path.exists():
        return {}
    data = jsonstore.read(path, None)
    if not isinstance(data, dict) or any(
        not isinstance(key, str) or not isinstance(value, dict)
        or value.get("deployment") != key
        or not isinstance(value.get("group"), str) or not value.get("group")
        or not isinstance(value.get("reason"), str) or not value.get("reason")
        or not isinstance(value.get("at"), str)
        or value.get("phase") not in {"prepared", "deleting"}
        for key, value in data.items()
    ):
        raise OSError("removal intent journal unreadable")
    return data


def prepare_removals(home: Path, entries: list[dict]) -> None:
    """Durably save pending delete identities before sending any delete."""
    pending = load_pending_removals(home)
    ledger = load_removed(home)
    for entry in entries:
        identifier = entry.get("deployment")
        if not isinstance(identifier, str) or not identifier or not entry.get("group"):
            raise OSError("invalid removal intent")
        previous = pending.get(identifier)
        old = ledger.get(entry["group"])
        if isinstance(previous, dict) and previous.get("at"):
            at = previous["at"]
        elif entry["group"] in active_removed(ledger) and isinstance(old, dict):
            at = old["at"]
        else:
            at = utc_now()
        pending[identifier] = {
            "group": entry["group"], "deployment": identifier,
            "reason": entry["reason"], "at": at, "phase": "prepared",
            **({"route": entry["route"]} if entry.get("route") else {}),
        }
    if not jsonstore.write_atomic(Path(home) / PENDING_REMOVALS_FILE, pending):
        raise OSError("removal intent write unconfirmed")


def registry_ids(response) -> set[str] | None:
    """Deployment IDs from a ``/model/info`` answer, or ``None`` when unusable.

    An error status, a missing or empty list and a row without a string ID are
    all "cannot tell", never "nothing is registered": absence is only evidence
    when the registry answered completely.
    """
    rows = response.get("data") if isinstance(response, dict) else None
    if (not isinstance(rows, list) or not rows
            or response.get("error_status") is not None):
        return None
    ids = set()
    for row in rows:
        info = row.get("model_info") if isinstance(row, dict) else None
        identifier = info.get("id") if isinstance(info, dict) else None
        if not isinstance(identifier, str) or not identifier:
            return None
        ids.add(identifier)
    return ids


def reconcile_pending_removals(
    client, home: Path, *, readback: dict | None = None,
) -> list[dict]:
    """Confirm pending IDs against the registry before recording any withdrawal.

    A present ID is not a removal; an absent ID is recorded before the intent is
    cleared. A bad read or either failed save leaves intents for the next run.
    """
    try:
        pending = load_pending_removals(home)
    except OSError:
        return [{"error": "removal_intent_unreadable"}]
    if not pending:
        return []
    ledger_path = Path(home) / REMOVED_FILE
    if ledger_path.exists():
        ledger = jsonstore.read(ledger_path, None)
        if not isinstance(ledger, dict):
            return [{"error": "removal_ledger_unreadable", "affected": list(pending.values())}]
    affected = list(pending.values())
    try:
        response = readback if readback is not None else client.get("/model/info")
    except (OSError, RuntimeError, json.JSONDecodeError):
        return [{"error": "removal_readback_unavailable", "affected": affected}]
    present = registry_ids(response)
    if present is None:
        return [{"error": "removal_readback_unavailable", "affected": affected}]
    confirmed = [item for item in affected if item["deployment"] not in present]
    # If the cleanup write fails, retain live IDs so discovery can retry them;
    # confirmed withdrawals are cleared once recorded on the next successful run.
    remaining = {item["deployment"]: item for item in affected if item["deployment"] in present}
    if confirmed:
        try:
            for item in confirmed:
                record_removed(
                    home, [item["group"]], item["reason"], at=item["at"],
                    routes={item["group"]: [item["route"]]}
                    if item.get("route") else None,
                )
        except OSError:
            return [{"error": "removal_ledger_unconfirmed", "affected": confirmed}]
    if not jsonstore.write_atomic(Path(home) / PENDING_REMOVALS_FILE, remaining):
        return [{"error": "removal_intent_unconfirmed", "affected": affected}]
    return []


def active_removed(ledger: dict, now: datetime | None = None) -> set[str]:
    """Ledger names still inside the cooling window."""
    moment = now or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    alive = set()
    for name, entry in (ledger or {}).items():
        if not isinstance(entry, dict):
            continue
        if _within_removed_ttl(entry.get("at"), moment):
            alive.add(name)
    return alive


# Removal ledger reasons. ``tool_probe_404`` records a deployment a pinned
# probe confirmed withdrawn upstream; it is never used for the LiteLLM block
# condition (a 400 LiteLLM emits when it has no healthy deployment for a
# requested model), which is a router state, not a withdrawn model.
REASON_TOOL_PROBE_404 = "tool_probe_404"


def plan(auth_ids, public: dict, rows: list[dict], prices: dict | None = None,
         retired=(), removed=(), banned=(), *, strict: bool = True,
         ambiguous: list[str] | None = None) -> list[tuple[str, dict]]:
    """One planned action per eligible catalogue model.

    ``create`` and ``update`` bodies are ready to POST/PATCH; ``unchanged`` ones
    are reported but never written. Existing deployments owned by the retired
    sync are adopted so their transport can be corrected in place. ``removed``
    names are ones the upstream answered 404 for: re-adding them on the next
    tick is what turned one dead provider into an add/remove loop.
    """
    retired = set(retired) | set(removed)
    banned = set(banned)
    planned: list[tuple[str, dict]] = []
    planned_names: set[tuple[str, str]] = set()
    planned_orders: dict[str, int] = {}
    creates = 0
    public_folded = {str(key).lower(): value for key, value in public.items()}
    auth_folded = {str(value).lower() for value in auth_ids}
    for slug in sorted(auth_ids):
        if slug in retired:
            continue
        entry = public.get(slug)
        if entry is None:
            entry = public_folded.get(str(slug).lower())
        free = slug.endswith(":free")
        # A free route for a model already served under its base slug belongs
        # to the same group: suffix is not identity, and ``order`` picks the
        # first route. The base slug supplies the canonical group name.
        base_slug = slug.removesuffix(":free") if free else ""
        public_slug = (
            strip_routing_suffix(base_slug)
            if free and base_slug.lower() in auth_folded
            else strip_routing_suffix(slug)
        ).lower()
        # The authenticated endpoint may qualify an id with its provider
        # (``openai/gpt-5``) while the public catalogue keys the same model by
        # its canonical slug (``gpt-5``). Resolve the public row before the
        # registry identity is fixed: looking up only the raw id leaves such a
        # model unregistered even though the endpoint is serving it.
        if entry is None and "/" in str(slug):
            tail = str(slug).rsplit("/", 1)[-1]
            matches = [key for key in public
                       if str(key).rsplit("/", 1)[-1].lower() == tail.lower()]
            if len(matches) == 1:
                entry = public[matches[0]]
                public_slug = strip_routing_suffix(matches[0]).lower()
        if public_slug in banned or slug in banned:
            continue
        # The retirement and removal ledgers name groups, not upstream ids, so a
        # qualified id has to be judged by the canonical name it resolves to.
        # Otherwise ``openai/gpt-6`` re-adds a group removed for answering 404.
        if public_slug in retired:
            continue
        # A free tier is the same model as its base and is often omitted from
        # the public catalogue. The authenticated list proves it can be called,
        # and the base entry supplies the metadata, so only derive that case.
        if entry is None:
            base_key = slug.removesuffix(":free")
            if not free or (base_key not in public and base_key.lower() not in public_folded):
                continue
            entry = public.get(base_key) or public_folded.get(base_key.lower())
        if entry is None:
            continue
        model = entry.get("model") or {}
        batch = batch_endpoint(entry)
        provider_route = batch_route(entry) if batch else route(entry)
        if not provider_route:
            continue
        if model.get("status") != "active":
            continue
        outputs = {str(item).lower() for item in (model.get("output_modalities") or [])}
        # An image generator that also returns text (``gemini-3-pro-image``) is
        # still a generator: registering it as chat would offer it to tiers that
        # send a conversation and get a picture back.
        media = next((mode for output, mode in MEDIA_MODES.items() if output in outputs), None)
        if media is None and "text" not in outputs:
            continue

        same = [
            row for row in rows
            if str(row.get("model_name") or "").casefold() == public_slug.casefold()
        ]

        def route_for(row):
            route = str((row.get("litellm_params") or {}).get("model") or "")
            return not route or route == slug or route.endswith("/" + slug)

        owned = [
            row for row in same
            if (row.get("model_info") or {}).get(OWNER) == OWNER and route_for(row)
        ]
        legacy = [
            row for row in same
            if (row.get("model_info") or {}).get("experientiallabs_sync") == LEGACY_OWNER
            and (row.get("litellm_params") or {}).get("litellm_credential_name") == CREDENTIAL
            and route_for(row)
        ]
        if len(owned) > 1 or len(legacy) > 1:
            if strict:
                raise ValueError("ambiguous owned route for " + slug)
            # Duplicate owned rows are registry debt, not a reason to abandon
            # every other catalogue model. Report the group so dedupe can
            # resolve it; a strict caller still gets the error.
            if ambiguous is not None:
                ambiguous.append(slug)
            continue
        # Media deployments are not probed, so a second route cannot be proven
        # alive the way a chat guest is. A media group registered by someone
        # else is left alone; one this stage owns is still updated in place.
        if media and same and not (owned or legacy):
            continue
        # A batch group that already exists as chat must be corrected in place:
        # mode=chat would keep it out of the batch API, and creating a second
        # group would leave the wrong registration behind.
        previous = (owned or legacy or (same if batch else []) or [None])[0]
        if previous is None:
            order = max(
                [
                    row.get("litellm_params", {}).get("order", 1)
                    for row in same
                ]
                + [planned_orders.get(public_slug, 0)],
                default=0,
            ) + 1
        else:
            order = previous.get("litellm_params", {}).get("order", 1)
        planned_orders[public_slug] = max(planned_orders.get(public_slug, 0), int(order))

        publisher, transport = resolve_publisher(slug, model, provider_route, prices)
        if not isinstance(transport, str) or not transport:
            raise ValueError("catalogue route has no verified provider transport")
        endpoint = decisions_endpoint(entry)
        search = None if endpoint else search_endpoint(entry)
        params: dict
        if batch:
            # A batch variant is often named after the group (``gpt-5.4-batch``)
            # while the provider route carries the model the batch actually
            # runs (``gpt-5.4``). Calling the group name would ask the provider
            # for a model that does not exist.
            provider_id = str(provider_route.get("provider_model_id") or "").lstrip("~")
            # A batch price-map key often carries ``:batch``; the provider's
            # batch API takes the normal slug, so it is not part of the model id.
            provider_id = provider_id.removesuffix(":batch")
            # Some routes already carry a vendor prefix (``anthropic/...``);
            # prepending the transport would double it. OpenRouter exposes
            # ``anthropic/claude-x`` even when the transport is anthropic.
            provider = str(provider_route.get("provider") or "")
            for prefix in (transport, provider):
                if prefix and provider_id.startswith(prefix + "/"):
                    provider_id = provider_id[len(prefix) + 1:]
                    break
            params = {
                "model": upstream_model(transport, provider_id or slug),
                "custom_llm_provider": transport,
            }
        elif media:
            # A generator answers ``/v1/images/generations`` or
            # ``/v1/videos/generations``. Nothing in the catalogue names that
            # endpoint, so the mode is what tells LiteLLM which API to call.
            params = {
                "model": upstream_model(transport, slug),
                "custom_llm_provider": transport,
            }
        elif endpoint == "/v1/systemone":
            params = {
                "model": "hosted_vllm/" + slug,
                "custom_llm_provider": "hosted_vllm",
            }
        elif endpoint == "/v1/decisions" or search:
            # OpenAI's decisions and search shapes are served by the OpenAI
            # transport; only the native SystemOne shape needs the generic one.
            params = {
                "model": "openai/" + slug,
                "custom_llm_provider": "openai",
            }
        else:
            params = {
                "model": upstream_model(transport, slug),
                "custom_llm_provider": transport,
            }
        endpoints = (
            [batch] if batch
            else ([endpoint] if endpoint else ([search] if search else None))
        )
        params.update({
            "api_base": API if transport == "anthropic" else API + "/v1",
            "litellm_credential_name": CREDENTIAL,
            "order": order,
        })
        in_nano = provider_route.get("input_nano_usd_per_million")
        out_nano = provider_route.get("output_nano_usd_per_million")
        if free:
            params["input_cost_per_token"] = 0.0
            params["output_cost_per_token"] = 0.0
        elif isinstance(in_nano, int) and isinstance(out_nano, int):
            params["input_cost_per_token"] = in_nano / 1e15
            params["output_cost_per_token"] = out_nano / 1e15
        params = prompt_cache_drop(params)

        info = {
            "mode": (
                "batch" if batch
                else (media or ("decisions" if endpoint else ("search" if search else "chat")))
            ),
            **(({"is_free": True}) if free else {}),
            OWNER: OWNER,
            "catalog_slug": public_slug,
            "original_maker": publisher,
            "description": (
                str(model.get("description") or model.get("display_name") or slug)
                + " (Publisher: " + publisher + ")"
            ),
            "availability": "Experiential Labs catalog",
        }
        if media:
            # The pool classifies a row by its mode first and its modalities
            # second; writing both keeps the tier stable if a mode is edited.
            info["output_modalities"] = sorted(outputs)
        if (
            free
            and isinstance(in_nano, int) and not isinstance(in_nano, bool)
            and isinstance(out_nano, int) and not isinstance(out_nano, bool)
        ):
            # A free tier is the same model as its base; keep the list price so
            # priority can compare it without treating zero as a real price.
            info["original_input_cost_per_token"] = in_nano / 1e15
            info["original_output_cost_per_token"] = out_nano / 1e15
        if endpoints:
            info["supported_endpoints"] = endpoints
        # The catalogue and the price map describe the model even when the
        # experiment itself does not: fill in the effort ladder and the
        # endpoints from what they already know, so the deployment starts with
        # an answer instead of waiting for a probe. A row that already carries
        # one of these keys is left alone -- it was measured, not inherited.
        for key, value in capabilities.from_catalogues(
            entry, _price_entry(prices, slug, public_slug, provider_route)
        ).items():
            info.setdefault(key, value)
        for field in ("max_input_tokens", "max_output_tokens"):
            value = model.get(field)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                info[field] = value
        params = reasoning_effort_allowed(params, info)
        if previous:
            info["id"] = previous.get("model_info", {}).get("id")
            # A measured non-chat verdict is this deployment's own answer, not
            # inherited catalogue claim: the probe named the route and the
            # serving ID matched. Keep it over the catalogue's chat claim.
            prev_info = previous.get("model_info") or {}
            prev_endpoints = prev_info.get("supported_endpoints")
            if (isinstance(prev_endpoints, list) and prev_endpoints
                    and str(prev_info.get("mode") or "") == "audio_transcription"
                    and prev_endpoints == ["/v1/audio/transcriptions"]):
                info["mode"] = prev_info["mode"]
                info["supported_endpoints"] = list(prev_endpoints)
                params = reasoning_effort_allowed(params, info)
        route_key = (public_slug, str(params.get("model") or ""))
        if route_key in planned_names:
            continue
        planned_names.add(route_key)
        body = {"model_name": public_slug, "litellm_params": params, "model_info": info}
        if previous and info.get("id"):
            action = "unchanged" if _same(previous, body) else "update"
        else:
            action = "create"
            creates += 1
        planned.append((action, body))

    if len(rows) + creates > MAX_DEPLOYMENTS:
        raise ValueError("registry ceiling would be exceeded")
    return planned


def apply_plan(client, planned, *, home: Path | None = None) -> list[dict]:
    """Write created and updated deployments; report every attempted action."""
    results = []
    created: list[str] = []
    for action, body in planned:
        name = body["model_name"]
        if action == "create":
            result = client.post("/model/new", body)
            status = result.get("error_status")
            if status is None:
                created.append(name)
            record = {"model": name, "action": "created" if status is None else "failed"}
        elif action == "update":
            identifier = body["model_info"]["id"]
            result = client.patch(f"/model/{urllib.parse.quote(identifier, safe='')}/update", body)
            status = result.get("error_status")
            record = {"model": name, "action": "updated" if status is None else "failed"}
        else:
            continue
        if status is not None:
            record["detail"] = f"error_{status}"
            # An update that answers 404 names a deployment the gateway no
            # longer has. It is reported, never ledgered: a lost gateway row is
            # no evidence against the upstream, so the next tick re-creates it.
            if status == 404:
                record["removed"] = name
        results.append(record)
    if home is not None:
        results.extend(_settle_update_404s(client, home, planned, results))
    results.extend(probe_new_deployments(client, created, home=home))
    return results


def _settle_update_404s(client, home: Path, planned, results: list[dict]) -> list[dict]:
    """Record an update's 404 only when the registry confirms the ID is gone.

    ``plan`` builds updates from rows it just read, so a 404 is usually a
    replica that has not reloaded yet, not a withdrawn deployment: recording it
    blindly would hide a live group for the whole window. A complete registry
    read that no longer lists the ID is the evidence; a live ID is left alone.
    """
    flagged = {record["removed"] for record in results if record.get("removed")}
    entries = [
        {"group": body["model_name"], "deployment": body["model_info"]["id"],
         "reason": "discovery_404"}
        for action, body in planned
        if action == "update" and body["model_name"] in flagged
        and isinstance(body.get("model_info", {}).get("id"), str)
    ]
    if not entries:
        return []
    try:
        readback = client.get("/model/info")
    except (OSError, RuntimeError):
        readback = None
    present = registry_ids(readback)
    if present is None:
        return [{"error": "removal_readback_unavailable", "affected": entries}]
    gone = [entry for entry in entries if entry["deployment"] not in present]
    if not gone:
        return []
    try:
        prepare_removals(home, gone)
    except OSError:
        return [{"error": "removal_ledger_unconfirmed", "affected": gone}]
    return reconcile_pending_removals(client, home, readback=readback)


def _deleted_readback(client, identifiers: set[str], verify_delays, sleep) -> set[str] | None:
    """Which of ``identifiers`` the registry still lists after a delete.

    ``/model/info`` is retried within a bound because sibling replicas reload
    late. ``None`` means no readback was usable, so nothing is confirmed.
    """
    from .apply import VERIFY_DELAYS  # apply imports this module

    if verify_delays is None:
        verify_delays = (
            VERIFY_DELAYS if isinstance(getattr(client, "base", None), str)
            else (0.0, 0.0)
        )
    live = None
    for delay in (*verify_delays, None):
        try:
            info = client.get("/model/info")
        except Exception:
            info = None
        if (
            isinstance(info, dict) and info.get("error_status") is None
            and isinstance(info.get("data"), list)
        ):
            live = identifiers & {
                str((row.get("model_info") or {}).get("id"))
                for row in info["data"] if isinstance(row, dict)
            }
            if not live:
                break
        if delay:
            sleep(delay)
    return live


def purge_removed(client, rows: list[dict], home: Path,
                  apply: bool = False,
                  now: datetime | None = None,
                  verify_delays: tuple[float, ...] | None = None,
                  sleep=time.sleep) -> dict:
    """Remove ledgered models that are still registered in the pool.

    A confirmed withdrawal (``tool_probe_404`` / ``discovery_404``) is written
    to the removal ledger, but a row can still sit in ``/model/info``: the
    delete failed, or another catalogue sync (credential, LM Studio, stealth)
    registered the same route again, since only Experiential discovery reads
    the ledger. Such a row keeps being routed to a route that cannot answer.

    Only a row whose upstream route (``litellm_params.model``) is still inside
    its own 24-hour withdrawal TTL is deleted: a ledger entry names a group,
    and a sibling on another provider (or a route whose own TTL expired) is
    healthy capacity. A legacy entry without routes is reported in
    ``unverified`` and never deleted on a name alone. Routers are
    configuration and are never touched. A failed delete is reported, not
    raised, and an accepted delete counts as ``removed`` only once a bounded
    ``/model/info`` readback no longer lists the row. Without ``apply`` the rows are listed in ``would_remove`` and
    nothing is written. The ledger entry is kept so discovery does not
    re-register the route inside the cooling window.
    """
    moment = now or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    ledger = load_removed(home)
    alive = active_removed(ledger, now=moment)
    report: dict = {"removed": [], "would_remove": [], "failed": [],
                     "unverified": []}
    accepted: list[dict] = []
    for row in rows:
        name = row.get("model_name")
        if not name or name not in alive or limits.is_router(row):
            continue
        entry = ledger.get(name) or {}
        has_route_info = bool(entry.get("route_at") or entry.get("routes"))
        model_route = str((row.get("litellm_params") or {}).get("model") or "").strip()
        route = route_identity(row)
        identifier = (row.get("model_info") or {}).get("id")
        record = {"model": name, "deployment": identifier, "route": route,
                  "reason": entry.get("reason")}
        if not has_route_info:
            # A legacy entry names only the group. Deleting every row of the
            # group could remove a healthy sibling on another provider, so the
            # row is reported and left for a pinned probe to judge.
            report["unverified"].append(record)
            continue
        routes = _active_entry_routes(entry, moment)
        if route not in routes:
            if route != model_route and model_route and model_route in routes:
                # A legacy model-only ledger entry cannot disambiguate which
                # endpoint or credential was withdrawn; leave it for a pinned
                # probe instead of deleting a potentially healthy sibling.
                report["unverified"].append(record)
            # Otherwise a sibling on a route that was never confirmed withdrawn,
            # or a route whose own 24-hour cooling window has already expired.
            continue
        if not identifier:
            report["failed"].append({**record, "detail": "no_id"})
            continue
        if not apply:
            report["would_remove"].append(record)
            continue
        try:
            result = client.post("/model/delete", {"id": identifier})
        except Exception as error:
            report["failed"].append({
                **record,
                "detail": f"error_{type(error).__name__}",
            })
            continue
        if not isinstance(result, dict):
            report["failed"].append({**record, "detail": "invalid_response"})
            continue
        status = result.get("error_status")
        if status not in (None, 404):
            report["failed"].append({**record, "detail": f"error_{status}"})
            continue
        accepted.append(record)
    if accepted:
        live = _deleted_readback(
            client, {str(record["deployment"]) for record in accepted},
            verify_delays, sleep,
        )
        for record in accepted:
            if live is None:
                report["failed"].append({**record, "detail": "remove_readback_failed"})
            elif str(record["deployment"]) in live:
                report["failed"].append({**record, "detail": "remove_readback_stale"})
            else:
                report["removed"].append(record)
    # The ledger entry is kept: it is what stops discovery re-registering the
    # route inside the cooling window.
    return report


def remove_deployment(client, row: dict, reason: str) -> dict:
    """Delete one deployment the upstream no longer serves.

    Returns the action record. A delete that fails is reported, not raised: the
    next run can try again, and one dead row must not abort the rest of the
    registration. A ``reason`` of ``tool_probe_404`` is recorded in the removal
    ledger by the caller, so discovery never re-registers a withdrawn route.
    """
    identifier = (row.get("model_info") or {}).get("id")
    name = row.get("model_name")
    if not identifier:
        return {"model": name, "action": "remove_failed", "detail": "no_id"}
    try:
        result = client.post("/model/delete", {"id": identifier})
    except (OSError, ValueError, TypeError) as error:
        return {
            "model": name,
            "action": "remove_failed",
            "detail": f"error_{type(error).__name__}",
        }
    if not isinstance(result, dict):
        return {"model": name, "action": "remove_failed", "detail": "invalid_response"}
    status = result.get("error_status")
    record = {
        "model": name,
        "action": "removed" if status in (None, 404) else "remove_failed",
        "reason": reason,
    }
    route = route_identity(row)
    if route:
        record["route"] = route
    if status not in (None, 404):
        record["detail"] = f"error_{status}"
    return record


def _row_name(row) -> str | None:
    """The model name of a registry row, or ``None`` when the row is unusable."""
    name = row.get("model_name") if isinstance(row, dict) else None
    return str(name) if name else None


def _capability_rows(client, names, limit: int | None) -> dict:
    """``{name: row}`` for the requested names, in the order they were asked for."""
    try:
        info = client.get("/model/info")
    except (OSError, RuntimeError, json.JSONDecodeError):
        # A malformed registry answer is no evidence about any deployment,
        # not a reason to abort the run: probe nothing this tick and let
        # the next one ask again, as the removal readback already does.
        return {}
    rows = info.get("data") if isinstance(info, dict) else None
    if not isinstance(rows, list):
        return {}
    wanted = list(dict.fromkeys(names or ()))
    if limit is not None:
        wanted = wanted[:limit]
    by_name = {}
    for row in rows:
        name = _row_name(row)
        if name in wanted and name not in by_name:
            by_name[name] = row
    return by_name


def _well_formed(row) -> bool:
    """Whether a registry row's parameter fields are objects, as the probes need.

    A row whose ``litellm_params`` or ``model_info`` is truthy but not a dict
    cannot be read; it is skipped so it never aborts the probe for later rows.
    """
    return isinstance(row, dict) and all(
        isinstance(row.get(field) or {}, dict)
        for field in ("litellm_params", "model_info")
    )


def _chat_identifier(row: dict) -> str | None:
    """The deployment id to patch, when this row is a chat model worth probing.

    Embeddings, batch and media rows have no effort ladder, and an endpoint
    probe cannot prove a generator without producing one, so they are skipped.
    """
    model_info = row.get("model_info") or {}
    if model_info.get("mode") != "chat" or not capabilities.chat_admitted(model_info):
        return None
    identifier = model_info.get("id")
    # A truthy non-string id (a list or dict from a malformed registry row)
    # is not a deployment that can be probed or patched; skipping the row
    # keeps one bad row from aborting the probe for every later row.
    return identifier if isinstance(identifier, str) and identifier else None


def _attributed(record: dict, identifier: str) -> bool:
    """Whether the probe's evidence belongs to the deployment that was asked.

    A model group is a routing alias: the gateway may answer it from a sibling
    deployment or from a fallback chain. Crediting that success to this row's
    id would mark a deployment with a round-trip it never served, and crediting
    a fallback's 400 would mark a capable one ``unsupported``. Evidence that
    cannot be pinned to the row is ``unknown`` and is not stored; the next tick
    asks again because ``capabilities.missing`` still reports the key.

    A refused first call has no follow-up, so the first call alone names the row.
    A follow-up that failed or came back empty is not a completed round trip,
    so the first call is the evidence there too, unless ``final_served`` names a
    sibling deployment: a follow-up answered elsewhere is rejected, not
    attributed, even when the first call named the row. A completed round trip
    is evidence only when its answer names the row.

    A client that cannot report headers (the lite fixtures) yields no ``served``
    value, which is unattributed, never assumed.
    """
    fallbacks = record.get("fallbacks")
    if str(fallbacks or "0") not in ("", "0"):
        return False
    served = record.get("served")
    if not served or str(served) != str(identifier):
        return False
    final = record.get("final_served")
    if final is not None and str(final) != str(identifier):
        return False
    if "roundtrip" not in record:
        return True
    return record["roundtrip"] is False or (final is not None and str(final) != "")


def _measure_capabilities(client, name: str, identifier: str,
                          group_names=()) -> dict:
    """``{"action": ...}`` for one deployment: measured, deferred, or gone."""
    from .client import (
        effort_probe,
        probe_chat_refusal,
        probe_tool_roundtrip,
        supported_endpoints,
    )

    ok, reason, route, served_id = probe_chat_refusal(client, name)
    if not ok and reason == "not_chat":
        # A transcription or media route refused chat: not a failure, and not a
        # deletion. The named route is stored only when attributed to this row.
        return {"non_chat": route, "reason": reason, "served": served_id}
    if not ok:
        warn_on_400 = reason == "unavailable_400"
        if reason != "unavailable_404":
            return {"remove": False, "reason": reason, "warn_on_400": warn_on_400}
        # Pinning the probe to the deployment id only confirms the 404 when
        # that id is not another group's name (the gateway would route the
        # pinned probe to that group). The row's own group name is the name
        # already probed, so an id equal to it is confirmed by re-probing.
        if identifier in (
            set(group_names or ()) - {name}
        ):
            return {"remove": False, "reason": "unconfirmed_404", "warn_on_400": False}
        for _ in range(2):
            _, pinned_reason, _, _ = probe_chat_refusal(client, str(identifier))
            if pinned_reason != "unavailable_404":
                return {"remove": False, "reason": "unconfirmed_404", "warn_on_400": False}
        return {"remove": True, "reason": reason, "warn_on_400": False}
    effort = effort_probe(client, name)
    measured: dict = {
        "levels": effort["levels"],
        "levels_complete": effort["complete"],
        "endpoints": supported_endpoints(client, name),
    }
    # Text output and tool calling are independent dimensions. Only a verified
    # round-trip is stored; a 429, a shape error or an advertised flag leaves
    # the deployment unknown, which a tool-required tier excludes.
    tool = probe_tool_roundtrip(client, name)
    if tool.get("verified") and _attributed(tool, identifier):
        measured["tool_calling"] = {
            "status": tool["status"],
            "verified": True,
            "method": tool.get("method"),
            "reason": tool.get("reason"),
        }
        # The follow-up's outcome is kept beside the verdict, as tool_verify does.
        for key in ("roundtrip", "followup"):
            if key in tool:
                measured["tool_calling"][key] = tool[key]
    elif tool.get("verified"):
        # The round-trip finished somewhere else in the group; that says
        # nothing about this deployment.
        measured["tool_attribution"] = tool.get("reason")
    return measured


def _store_capabilities(client, name: str, identifier: str, measured: dict) -> dict:
    """Write the measured keys back, reporting what could not be written."""
    patch: dict = {"model_info": {"id": identifier}}
    if measured.get("levels_complete", True):
        # An empty list is measured negative evidence: this deployment accepts
        # no effort rung and must replace any inherited catalogue ladder.
        patch["model_info"]["reasoning_effort_levels"] = measured["levels"]
    if measured["endpoints"]:
        patch["model_info"]["supported_endpoints"] = measured["endpoints"]
    tool = measured.get("tool_calling") or {}
    if tool.get("verified"):
        patch["model_info"]["tool_calling"] = tool
    record = {"model": name, "action": "capabilities",
              "effort_levels": measured["levels"],
              "endpoints": measured["endpoints"]}
    if not measured.get("levels_complete", True):
        record["effort_detail"] = "deferred_transient"
    if tool.get("verified"):
        record["tool_calling"] = tool["status"]
    if measured.get("tool_attribution"):
        record["tool_attribution"] = measured["tool_attribution"]
    if len(patch["model_info"]) == 1:
        record["detail"] = "no_evidence"
        return record
    written = client.patch(
        f"/model/{urllib.parse.quote(identifier, safe='')}/update", patch
    )
    status = written.get("error_status") if isinstance(written, dict) else None
    if status is not None:
        record["detail"] = f"error_{status}"
    return record


def _store_non_chat(client, name: str, identifier: str, route: str | None) -> dict:
    """Record the route a refusing deployment names; without one, write nothing."""
    record = {"model": name, "action": "non_chat", "reason": "not_chat"}
    if not route:
        record["detail"] = "no_route_named"
        return record
    mode = capabilities.mode_for_endpoint(route)
    model_info = {"id": identifier, "supported_endpoints": [route]}
    if mode:
        model_info["mode"] = mode
    written = client.patch(
        f"/model/{urllib.parse.quote(identifier, safe='')}/update",
        {"model_info": model_info},
    )
    status = written.get("error_status") if isinstance(written, dict) else None
    record["endpoints"] = [route]
    if status is not None:
        record["detail"] = f"error_{status}"
    return record


def _never_probe(row: dict) -> bool:
    """Whether a row must never be capability-probed.

    Structural routers are not callable deployments. A known router label
    is also never probed even without its configuration in this row: the
    gateway answers its name as a strategy-router marker, and probing it
    only manufactures a 400. (Limits still judge such a row structurally;
    this is a probe-safety rule, not an identity claim.)
    """
    if limits.is_router(row):
        return True
    from .tiers import ROUTERS

    return row.get("model_name") in ROUTERS


def probe_new_deployments(client, names, limit: int | None = None, *,
                          home: Path | None = None) -> list[dict]:
    """Measure a new deployment's effort rungs and endpoints, then store them.

    Discovery registers what the catalogue claims. The claims are often true of
    the model rather than of this deployment, and a tier that assigns ``xhigh``
    to a provider that rejects it answers 400 for every request placed there.
    So a model this run created -- and only one it created -- is asked directly,
    and the measured answers replace the inherited list.

    A deployment the upstream answers 404 for is *gone*, not broken: on
    OpenRouter a provider withdrawing a model leaves the catalogue row behind.
    The deployment is deleted and named in the removal ledger, so the next tick
    does not register it again only to delete it again.
    """
    results = []
    rows = _capability_rows(client, names, limit)
    group_names = set(rows)
    for name, row in rows.items():
        if not _well_formed(row) or _never_probe(row):
            # A complexity router marker (auto_router/...) is not a callable
            # deployment, so probing it POSTs /v1/embeddings to a name
            # LiteLLM answers 400 for. Never probe one.
            continue
        identifier = _chat_identifier(row)
        if not identifier:
            continue
        measured = _measure_capabilities(client, name, identifier, group_names)
        if measured.get("remove"):
            entry = {"group": name, "deployment": str(identifier),
                     "reason": "discovery_404"}
            try:
                if home is None:
                    raise OSError("removal journal home is required")
                prepare_removals(home, [entry])
            except OSError:
                results.append({"model": name, "action": "remove_failed",
                                "detail": "removal_intent_unconfirmed",
                                "affected": [{"group": name, "deployment": str(identifier)}]})
                continue
            removed = remove_deployment(client, row, "discovery_404")
            if removed.get("action") == "removed":
                try:
                    readback = client.get("/model/info")
                except (OSError, RuntimeError, json.JSONDecodeError):
                    # Malformed JSON is an unavailable readback, not a
                    # reason to abort the run: the pending removal intent
                    # stays for reconciliation.
                    readback = None
                present = registry_ids(readback)
                if present is None:
                    # An unreadable registry leaves the intent for reconciliation.
                    removed["detail"] = "remove_readback_unavailable"
                    removed["affected"] = [{"group": name, "deployment": str(identifier)}]
                elif str(identifier) in present:
                    # A listed deployment is not a withdrawal, even if the
                    # intent cleanup fails. Clear only this deployment's intent.
                    removed["action"] = "remove_failed"
                    try:
                        pending = load_pending_removals(home)
                        pending.pop(str(identifier), None)
                        if not jsonstore.write_atomic(
                            Path(home) / PENDING_REMOVALS_FILE, pending,
                        ):
                            raise OSError("removal intent clear unconfirmed")
                    except OSError:
                        removed["detail"] = "removal_intent_unconfirmed"
                        removed["affected"] = [{
                            "group": name, "deployment": str(identifier),
                        }]
                    else:
                        removed = {"model": name, "action": "remove_failed",
                                   "detail": "remove_readback_present"}
                else:
                    results.extend(reconcile_pending_removals(
                        client, home, readback=readback,
                    ))
            results.append(removed)
            continue
        if "non_chat" in measured:
            # A fallback can answer even for a one-row group, so only a matching
            # serving ID proves this deployment refused.
            if not _attributed(measured, identifier):
                results.append({
                    "model": name,
                    "action": "non_chat",
                    "reason": "not_chat",
                    "detail": "unattributed",
                })
                continue
            results.append(_store_non_chat(client, name, identifier, measured["non_chat"]))
            continue
        if "levels" not in measured:
            # A rate limit or an outage: the next run asks again. A 400 can be
            # a provider's phrasing of a withdrawal, so the record carries the
            # warning flag instead of dropping it with the measured result.
            record = {"model": name, "action": "capabilities",
                      "detail": f"deferred_{measured['reason']}"}
            if measured.get("warn_on_400"):
                record["warn_on_400"] = True
            results.append(record)
            continue
        results.append(_store_capabilities(client, name, identifier, measured))
    return results


PROBE_ROTATION_SECONDS = 1800


def probe_missing_capabilities(client, rows: list[dict], limit: int = 10,
                               rotation: int | None = None, *,
                               home: Path | None = None) -> list[dict]:
    """Probe registered chat models that still have no capability answer.

    Catalogue enrichment fills most of these before the first write. What is
    left is a model neither catalogue describes, so the only remaining source
    is the deployment itself; it is asked when it can answer, and a run that
    finds it unreachable leaves the keys absent for the next run instead of
    writing a guess. ``limit`` keeps one tick from probing the whole registry.

    The window moves one ``limit`` per ``PROBE_ROTATION_SECONDS``. A model that
    cannot answer (a spent credit, a withdrawn route) stays pending by design, so
    a window that always started at the first pending name would be filled by
    the same unreachable models every tick and never reach the healthy ones
    behind them; their tool-calling record would stay unmeasured forever.
    """
    pending = []
    for row in rows:
        if not _well_formed(row) or _never_probe(row):
            # A complexity router marker is not a callable deployment; probing
            # it POSTs /v1/embeddings to a name LiteLLM answers 400 for.
            continue
        model_info = row.get("model_info") or {}
        if model_info.get("mode") != "chat" or model_info.get("blocked"):
            continue
        if not capabilities.chat_admitted(model_info):
            continue
        if not capabilities.missing(model_info):
            continue
        name = row.get("model_name")
        if name and name not in pending:
            pending.append(name)
    if not pending:
        return []
    if rotation is None:
        rotation = int(time.time() // PROBE_ROTATION_SECONDS)
    start = (rotation * limit) % len(pending)
    window = (pending[start:] + pending[:start])[:limit]
    if home is None:
        return probe_new_deployments(client, window, limit=limit)
    return probe_new_deployments(client, window, limit=limit, home=home)


def batch_catalog(auth_ids, public: dict, prices: dict | None = None) -> dict:
    """Batch models the catalogue advertises, split by whether this account can call them.

    Batch entries are commonly listed publicly before a key is granted access.
    Reporting both numbers keeps "no batch model registered" distinguishable
    from "this catalogue has no batch model at all".
    """
    auth = set(auth_ids or ())
    found = {
        slug for slug, entry in (public or {}).items()
        if batch_endpoint(entry)
    }
    authenticated = sorted(found & auth)
    registrable = {
        slug for slug in found
        if batch_route(public[slug]) is not None
    }
    return {
        "found": len(found),
        "authenticated": len(authenticated),
        "registrable": len(registrable),
        "models": authenticated,
        "price_map": sum(
            1 for key in (prices or {}) if str(key).lower().endswith(":batch")
        ),
    }


def _stored_auth_ids(client, credential_name: str, provider_base: str) -> set[str]:
    """Read one stored credential and discover its reachable model IDs."""
    if client is None:
        raise RuntimeError("credential_unavailable")
    response = client.get("/credentials")
    if response.get("error_status") is not None:
        raise RuntimeError("credentials_unavailable")
    credentials = response.get("credentials")
    if not isinstance(credentials, list):
        raise RuntimeError("credentials_unavailable")
    matches = [
        row for row in credentials
        if isinstance(row, dict) and row.get("credential_name") == credential_name
    ]
    if len(matches) != 1:
        raise RuntimeError("credential_missing_or_ambiguous")
    return set(stored_credentials.discover_model_ids(credential_name, provider_base))


def _catalog_snapshot(
    client, key: str | None, api: str, credential_name: str,
    provider_base: str | None,
) -> tuple[set[str], dict[str, dict]]:
    """Get authenticated IDs through the stored boundary for live clients.

    The injectable key remains only for the legacy unit-test seam, where no
    gateway client exists. A live client can never select a host-side secret.
    """
    if key is not None and client is None:
        return fetch(api, key)
    if key is not None:
        raise RuntimeError("host_credential_rejected")
    auth_ids = _stored_auth_ids(client, credential_name, provider_base or api)
    return auth_ids, fetch_public(api)


def sync_batch(client, rows: list[dict], home: Path, *, prices: dict | None = None,
               key: str | None = None, api: str = API, apply: bool = False,
               banned=(), credential_name: str = CREDENTIAL,
               provider_base: str | None = None) -> dict:
    """Register public batch models without requiring chat authentication.

    ``/v1/models`` lists chat models; a batch-only variant is often absent even
    when its batch endpoint and price exist. Only batch entries with a provider
    route are planned, and every one is written as ``mode: batch``.
    """
    try:
        _, public = _catalog_snapshot(
            client, key, api, credential_name, provider_base,
        )
        batch_ids = {
            slug for slug, entry in public.items() if batch_endpoint(entry)
        }
    except RuntimeError as error:
        category = str(error)
        if category in {"credential_unavailable", "credentials_unavailable",
                        "credential_missing_or_ambiguous",
                        "credential_key_unavailable"}:
            return {"source": "experientiallabs", "skipped": "no_credential"}
        if category == "host_credential_rejected":
            return {"source": "experientiallabs", "skipped": category}
        return {"source": "experientiallabs", "error": "stored_credential_discovery_failed"}
    except (OSError, ValueError, urllib.error.URLError):
        return {"source": "experientiallabs", "error": "catalogue_unavailable"}

    try:
        pending_names = {entry["group"] for entry in load_pending_removals(Path(home)).values()}
        removed_names = active_removed(load_removed(Path(home))) | pending_names
        planned = plan(batch_ids, public, rows, prices, removed=removed_names,
                       banned=banned)
    except (OSError, ValueError) as error:
        return {"source": "experientiallabs", "error": "catalogue_plan_failed",
                "detail": str(error)}
    changes = [(action, body) for action, body in planned if action != "unchanged"]
    if apply:
        pending_removal_errors = reconcile_pending_removals(client, Path(home))
        if pending_removal_errors:
            return {"source": "experientiallabs", "error": "removal_reconciliation_failed",
                    "removal_errors": pending_removal_errors}
        try:
            pending_names = {entry["group"] for entry in load_pending_removals(Path(home)).values()}
            removed_names = active_removed(load_removed(Path(home))) | pending_names
            planned = plan(batch_ids, public, rows, prices, removed=removed_names,
                           banned=banned)
        except (OSError, ValueError) as error:
            return {"source": "experientiallabs", "error": "catalogue_plan_failed",
                    "detail": str(error)}
        changes = [(action, body) for action, body in planned if action != "unchanged"]
    summary = {
        "source": "experientiallabs",
        "batch": len(batch_ids),
        "eligible": len(planned),
        "create": sum(action == "create" for action, _ in planned),
        "update": sum(action == "update" for action, _ in planned),
        "unchanged": sum(action == "unchanged" for action, _ in planned),
    }
    if apply:
        summary["actions"] = apply_plan(client, changes, home=Path(home))
    else:
        summary["actions"] = [
            {"model": body["model_name"], "action": action}
            for action, body in changes
        ]
    return summary


def sync(client, rows: list[dict], home: Path, *, prices: dict | None = None,
         key: str | None = None, api: str = API, apply: bool = False,
         banned=()) -> dict:
    """Fetch, plan and (when asked) register missing catalogue models.

    A missing key or an unreachable catalogue is reported, not raised: the
    routing run has to continue with the deployments it already has.
    """
    try:
        auth_ids, public = _catalog_snapshot(
            client, key, api, CREDENTIAL, None,
        )
        retired = sorted(retirements.retired_now(Path(home)))
        batch_ids = {
            slug for slug, entry in public.items() if batch_endpoint(entry)
        }
        removed = active_removed(load_removed(Path(home)))
    except RuntimeError as error:
        category = str(error)
        if category in {"credential_unavailable", "credentials_unavailable",
                        "credential_missing_or_ambiguous",
                        "credential_key_unavailable"}:
            return {"source": "experientiallabs", "skipped": "no_credential"}
        if category == "host_credential_rejected":
            return {"source": "experientiallabs", "skipped": category}
        return {"source": "experientiallabs", "error": "stored_credential_discovery_failed"}
    except (OSError, ValueError, urllib.error.URLError):
        return {"source": "experientiallabs", "error": "catalogue_unavailable"}
    try:
        removed |= {
            entry["group"] for entry in load_pending_removals(Path(home)).values()
        }
    except OSError:
        return {"source": "experientiallabs", "error": "removal_journal_unreadable"}
    if apply:
        pending_removal_errors = reconcile_pending_removals(client, Path(home))
        if pending_removal_errors:
            return {"source": "experientiallabs", "error": "removal_reconciliation_failed",
                    "removal_errors": pending_removal_errors}
    ambiguous: list[str] = []
    try:
        pending_entries = load_pending_removals(Path(home))
        removed = active_removed(load_removed(Path(home)))
        removed |= {entry["group"] for entry in pending_entries.values()}
        planned = plan(
            set(auth_ids) | batch_ids, public, rows, prices, retired, removed,
            banned, strict=False, ambiguous=ambiguous,
        )
    except (OSError, ValueError) as error:
        detail = str(error)
        if detail == "registry ceiling would be exceeded":
            return {
                "source": "experientiallabs", "error": "registry_ceiling",
                "rows": len(rows), "ceiling": MAX_DEPLOYMENTS,
            }
        return {
            "source": "experientiallabs", "error": "catalogue_plan_failed",
            "detail": detail,
        }

    changes = [(action, body) for action, body in planned if action != "unchanged"]
    summary = {
        "source": "experientiallabs",
        "models": len(auth_ids),
        "batch": batch_catalog(auth_ids, public, prices),
        "eligible": len(planned),
        "create": sum(action == "create" for action, _ in planned),
        "update": sum(action == "update" for action, _ in planned),
        "unchanged": sum(action == "unchanged" for action, _ in planned),
        "ambiguous": sorted(set(ambiguous)),
        # Kept out of discovery because the upstream answered 404 for them.
        "removed_recently": sorted(removed),
    }
    if apply:
        actions = apply_plan(client, changes, home=Path(home))
        if any(action.get("error") or action.get("detail") in _REMOVAL_FAILURES
               for action in actions):
            summary["error"] = "removal_reconciliation_failed"
        # Registered rows no catalogue could describe are asked directly, a
        # bounded number per run so one tick cannot probe the whole registry.
        missing_actions = probe_missing_capabilities(client, rows, home=Path(home))
        actions.extend(missing_actions)
        if any(action.get("error") or action.get("detail") in _REMOVAL_FAILURES
               for action in missing_actions):
            summary["error"] = "removal_reconciliation_failed"
        # Only a deletion after the upstream answered 404 is a withdrawal. An
        # update 404 (``removed`` key) means the gateway lost the row, not that
        # the upstream stopped serving it, so it stays out of the ledger: the
        # next tick re-creates the row and its probe judges the upstream. A
        # removal whose readback was unavailable is likewise unconfirmed:
        # its pending intent stays for reconciliation, and neither the
        # model nor its route enters the ledger on an unread registry.
        # The exclusion is per model, not per route: a model with one
        # confirmed and one unconfirmed route is not ledgered on the
        # confirmed route alone while the other may still be registered.
        # Every unsettled removal form counts, not only a removed action
        # whose readback was unavailable: a failed delete, an unconfirmed
        # intent, and the error receipts that name their affected groups
        # all leave a route that may still be registered.
        unsettled = _REMOVAL_FAILURES | {
            "removal_readback_unavailable", "removal_ledger_unconfirmed",
            "removal_ledger_unreadable",
        }
        unconfirmed: set[str] = set()
        for item in actions:
            if not (
                item.get("action") == "remove_failed"
                or item.get("detail") in unsettled
                or item.get("error") in unsettled
            ):
                continue
            if item.get("model"):
                unconfirmed.add(item["model"])
            for affected in item.get("affected") or []:
                if isinstance(affected, dict) and affected.get("group"):
                    unconfirmed.add(affected["group"])
        gone_items = [
            item for item in actions
            if item.get("action") == "removed" and item.get("model")
            and item["model"] not in unconfirmed
        ]
        gone = sorted({item["model"] for item in gone_items})
        if gone:
            routes: dict[str, list[str]] = {}
            for item in gone_items:
                if item.get("route"):
                    routes.setdefault(item["model"], []).append(item["route"])
            try:
                record_removed(Path(home), gone, "discovery_404", routes=routes)
            except OSError:
                summary["error"] = "removal_ledger_unconfirmed"
        summary["removed"] = gone
        summary["actions"] = actions
    else:
        summary["actions"] = [
            {"model": body["model_name"], "action": action}
            for action, body in changes
        ]
    return summary
