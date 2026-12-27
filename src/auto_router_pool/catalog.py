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
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request

from . import capabilities
from . import jsonstore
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
# How long a model the upstream answered 404 for is kept out of discovery. A
# provider that stops serving a model usually restores it (or never does); one
# day is long enough to stop the add/remove loop a discovery tick would run
# every fifteen minutes, and short enough to pick the model up again.
REMOVED_TTL_HOURS = 24


def load_removed(home: Path) -> dict:
    """Names discovery must not re-add yet: ``{name: {"at": ..., "reason": ...}}``."""
    data = jsonstore.read(Path(home) / REMOVED_FILE, {})
    return data if isinstance(data, dict) else {}


def record_removed(home: Path, names, reason: str) -> dict:
    """Add names to the removal ledger, keeping the previous entries."""
    ledger = load_removed(home)
    stamp = utc_now()
    for name in names:
        if name:
            ledger[str(name)] = {"at": stamp, "reason": reason}
    jsonstore.write_atomic(Path(home) / REMOVED_FILE, ledger)
    return ledger


def ledger_removals(actions) -> dict:
    """Public names whose every deployment was deleted this run, with a reason.

    The ledger is keyed by public name. A name with a ``remove_failed`` sibling
    still has a live deployment, so recording it would claim a removal that did
    not happen; the next run retries the delete instead.

    An update that answered 404 carries ``removed``: the gateway no longer has
    that deployment, so the name is recorded to stop re-planning it every tick.
    """
    failed = {
        item.get("model") for item in actions
        if item.get("action") == "remove_failed"
    }
    gone = {}
    for item in actions:
        model = item.get("model")
        if not model or model in failed:
            continue
        if item.get("action") == "removed":
            gone[model] = item.get("reason") or "discovery_404"
        elif item.get("removed") == model:
            gone.setdefault(model, "update_404")
    return gone


def active_removed(ledger: dict, now: datetime | None = None) -> set[str]:
    """Ledger names still inside the cooling window."""
    moment = now or datetime.now(timezone.utc)
    alive = set()
    for name, entry in (ledger or {}).items():
        stamp = entry.get("at") if isinstance(entry, dict) else None
        try:
            when = datetime.fromisoformat(str(stamp))
        except (TypeError, ValueError):
            continue
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        if (moment - when).total_seconds() < REMOVED_TTL_HOURS * 3600:
            alive.add(name)
    return alive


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


PROBE_BUDGET_SECONDS = 60
# Where the pending capability pass stopped, so the next refresh resumes there.
PROBE_CURSOR = "capability-probe-cursor.json"


class _PassBudget:
    """The time left in one capability pass, spent request by request.

    A probe makes several requests in a row, so one that starts just before the
    deadline would otherwise run for its whole timeout. Each request gets no more
    than the time left. A request the pass cut short that then failed leaves the
    measurement partial, which ``spent`` records, and a request after the deadline
    is refused. Only a complete measurement is written.
    """

    def __init__(self, client, deadline: float):
        """Wrap ``client`` so its probe requests count against ``deadline``."""
        self.client = client
        self.deadline = deadline
        self.spent = False

    def expired(self) -> bool:
        """Whether no time is left for another model."""
        return time.monotonic() >= self.deadline

    def _send(self, timeout, send):
        """Run one request with the time left, or refuse it once none is left."""
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            self.spent = True
            return {"error_status": "budget_exhausted"}
        limit = remaining if timeout is None else min(timeout, remaining)
        result = send(limit)
        if (timeout is not None and limit < timeout and isinstance(result, dict)
                and result.get("error_status") == "unreachable"):
            self.spent = True
        return result

    def get(self, path, timeout=None):
        """A registry read keeps the client's own timeout: one listing per pass."""
        return self.client.get(path, timeout=timeout)

    def post(self, path, body, timeout=None):
        """A probe or delete request, within the time left."""
        return self._send(
            timeout, lambda limit: self.client.post(path, body, timeout=limit)
        )

    def post_with_headers(self, path, body, timeout=None):
        """A probe request within the time left, returning ``(payload, headers)``."""
        headers = {}

        def send(limit):
            from .client import _post_with_headers
            payload, seen = _post_with_headers(self.client, path, body, limit)
            headers.update(seen)
            return payload

        return self._send(timeout, send), headers

    def patch(self, path, body):
        """Write a finished measurement; one write is not a probe, so it is not capped."""
        return self.client.patch(path, body)


def apply_plan(client, planned, deadline: float | None = None) -> list[dict]:
    """Write deployments and spend a bounded pass measuring new chat rows.

    Rows not reached before the budget remain without measured capability keys;
    the pending pass resumes them on a later refresh.
    """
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
            # longer has. Nothing to delete, but re-planning it every tick is
            # the loop this ledger exists to break.
            if status == 404:
                record["removed"] = name
        results.append(record)
    if deadline is None:
        deadline = time.monotonic() + PROBE_BUDGET_SECONDS
    results.extend(probe_new_deployments(client, created, deadline=deadline))
    return results


def remove_deployment(client, row: dict, reason: str) -> dict:
    """Delete one deployment the upstream no longer serves.

    Returns the action record. A delete that fails is reported, not raised: the
    next run can try again, and one dead row must not abort the rest of the
    registration.
    """
    identifier = (row.get("model_info") or {}).get("id")
    name = row.get("model_name")
    if not identifier:
        return {"model": name, "action": "removed", "detail": "no_id"}
    result = client.post("/model/delete", {"id": identifier})
    status = result.get("error_status") if isinstance(result, dict) else None
    record = {
        "model": name,
        "action": "removed" if status in (None, 404) else "remove_failed",
        "reason": reason,
    }
    if status not in (None, 404):
        record["detail"] = f"error_{status}"
    return record


def _row_name(row: dict) -> str | None:
    """The model name of a registry row, or ``None`` when the row is unusable."""
    name = row.get("model_name")
    return str(name) if name else None


def _capability_rows(client, names, limit: int | None) -> tuple[dict, set[str]]:
    """Requested rows in caller order and all public names in the registry."""
    info = client.get("/model/info")
    rows = info.get("data") if isinstance(info, dict) else None
    if not isinstance(rows, list):
        return {}, set()
    wanted = list(dict.fromkeys(names or ()))
    if limit is not None:
        wanted = wanted[:limit]
    by_name = {}
    group_names = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = _row_name(row)
        if name:
            group_names.add(name)
        if name in wanted and name not in by_name:
            by_name[name] = row
    # The caller names the order: a resume cursor asks for the models the last
    # pass did not reach first. Rebuilding the dict in registry order would ask
    # the same leading models on every refresh.
    return {name: by_name[name] for name in wanted if name in by_name}, group_names


def _chat_identifier(row: dict) -> str | None:
    """The deployment id to patch, when this row is a chat model worth probing.

    Embeddings, batch and media rows have no effort ladder, and an endpoint
    probe cannot prove a generator without producing one, so they are skipped.
    """
    model_info = row.get("model_info") or {}
    identifier = model_info.get("id")
    if model_info.get("mode") != "chat" or not isinstance(identifier, str) or not identifier:
        return None
    return identifier


def _attributed(record: dict, identifier: str) -> bool:
    """Whether the probe's evidence belongs to the deployment that was asked.

    A model group is a routing alias: the gateway may answer it from a sibling
    deployment or from a fallback chain. Crediting that success to this row's
    id would mark a deployment with a round-trip it never served, and crediting
    a fallback's 400 would mark a capable one ``unsupported``. Evidence that
    cannot be pinned to the row is ``unknown`` and is not stored; the next tick
    asks again because ``capabilities.missing`` still reports the key.

    A refused first call has no follow-up, so the first call alone names the
    row. A follow-up that failed or came back empty is not a completed round
    trip, so the first call is the evidence there too. The follow-up's
    deployment id, when the gateway reported one, still has to name this row;
    a missing id on a failed follow-up is an outage, not another deployment.
    A completed round trip is evidence only when its answer names the row.

    A client that cannot report headers (the lite fixtures) yields no ``served``
    value, which is unattributed, never assumed.
    """
    fallbacks = record.get("fallbacks")
    if str(fallbacks or "0") not in ("", "0"):
        return False
    served = record.get("served")
    if not served or str(served) != str(identifier):
        return False
    # A record with no follow-up (a refusal, a first-turn miss) is decided by
    # the first call. Once a follow-up was sent, a reported deployment id has
    # to name this row. A failed follow-up that reports no id stays attributed
    # to the first call; a completed answer with no id does not.
    final = record.get("final_served")
    if final == "":
        final = None
    if final is not None and str(final) != str(identifier):
        return False
    if "roundtrip" not in record:
        return "final_served" not in record or bool(final)
    return record["roundtrip"] is False or bool(final)


def _measure_capabilities(client, name: str, identifier: str, group_names=()) -> dict:
    """``{"action": ...}`` for one deployment: measured, deferred, or gone."""
    from .client import (
        effort_probe,
        probe_tool_optional,
        probe_tool_roundtrip,
        probe_with_usage,
        supported_endpoints,
    )

    ok, reason, _ = probe_with_usage(client, name)
    if not ok:
        if reason != "unavailable_404":
            return {"remove": False, "reason": reason}
        # A public group sharing the deployment ID makes the request target
        # ambiguous. Repeated 404s then cannot identify the row to delete.
        if identifier == name or identifier in group_names:
            return {"remove": False, "reason": "unconfirmed_404"}
        # A group response does not identify a deployment. Require two 404s
        # pinned to the row that would be deleted; any other result defers it.
        for _ in range(2):
            _, pinned_reason, _ = probe_with_usage(client, identifier)
            if pinned_reason != "unavailable_404":
                return {"remove": False, "reason": "unconfirmed_404"}
        return {"remove": True, "reason": reason}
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
    # A second, lighter probe (optional tool_choice) recovers deployments that
    # reject a forced tool_choice but still emit tool calls when the choice is
    # left to the model. It is only consulted after a verified negative from
    # the strict probe, so a verified "supported" from the strict probe is never
    # downgraded.
    if (tool.get("verified") and tool.get("status") == "unsupported"
            and _attributed(tool, identifier)):
        optional = probe_tool_optional(client, name)
        if optional.get("verified") and optional.get("status") == "supported":
            if _attributed(optional, identifier):
                tool = optional
            else:
                # The optional call proved something, but not that this row
                # served it. Keeping the strict refusal would store a negative
                # the second probe already superseded, and the next pass would
                # not ask again.
                tool = {"verified": False, "reason": "unattributed_optional"}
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


def probe_new_deployments(
    client, names, limit: int | None = None, deadline: float | None = None,
    completed: list | None = None,
) -> list[dict]:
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
    budget = None if deadline is None else _PassBudget(client, deadline)
    probing = client if budget is None else budget
    rows, group_names = _capability_rows(client, names, limit)
    for name, row in rows.items():
        if budget is not None and budget.expired():
            break
        identifier = _chat_identifier(row)
        if not identifier:
            if completed is not None:
                completed.append(name)
            continue
        measured = _measure_capabilities(probing, name, identifier, group_names)
        if budget is not None and budget.spent:
            # The pass ran out mid-measurement: a partial ladder is not evidence,
            # so nothing is written and the model stays first in line next time.
            results.append({"model": name, "action": "capabilities",
                            "detail": "deferred_budget"})
            break
        if completed is not None:
            # A finished attempt, including a rate limit or an outage, is done
            # for this pass. Recording it here is what lets the next refresh
            # start after an unreachable model instead of asking it again. A
            # model that used up the budget stays unrecorded, so it is first
            # next time rather than being skipped.
            completed.append(name)
        if measured.get("remove"):
            results.append(remove_deployment(client, row, "discovery_404"))
            continue
        if "levels" not in measured:
            # A rate limit or an outage: the next run asks again.
            results.append({"model": name, "action": "capabilities",
                            "detail": f"deferred_{measured['reason']}"})
            continue
        results.append(_store_capabilities(client, name, identifier, measured))
    return results



def probe_missing_capabilities(
    client, rows: list[dict], limit: int | None = None,
    deadline: float | None = None, completed: list | None = None,
) -> list[dict]:
    """Probe every registered chat model that still has no capability answer.

    Catalogue enrichment fills most of these before the first write. What is
    left is a model neither catalogue describes, so the only remaining source
    is the deployment itself; it is asked when it can answer, and a run that
    finds it unreachable leaves the keys absent for the next run instead of
    writing a guess. ``deadline`` bounds one pass, and ``completed`` receives
    every model the pass finished so the caller's cursor resumes after it.

    The caller orders ``rows``. A model that cannot answer (a spent credit, a
    withdrawn route) stays pending by design, so a pass that always started at
    the first pending name would be spent on the same unreachable models every
    tick and never reach the healthy ones behind them.
    """
    pending = []
    for row in rows:
        model_info = row.get("model_info") or {}
        if model_info.get("mode") != "chat" or model_info.get("blocked"):
            continue
        if not capabilities.missing(model_info):
            continue
        name = row.get("model_name")
        if name and name not in pending:
            pending.append(name)
    if not pending:
        return []
    window = pending if limit is None else pending[:limit]
    return probe_new_deployments(
        client, window, limit=limit, deadline=deadline, completed=completed,
    )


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
        planned = plan(batch_ids, public, rows, prices, banned=banned)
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
        summary["actions"] = apply_plan(client, changes)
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
    ambiguous: list[str] = []
    try:
        planned = plan(
            set(auth_ids) | batch_ids, public, rows, prices, retired, removed,
            banned, strict=False, ambiguous=ambiguous,
        )
    except ValueError as error:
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
        # One budget covers the models this run created and the ones already
        # registered that still have no capability answer. The cursor records
        # every model the pass finished, so the next refresh starts after it
        # instead of asking the same unreachable models again.
        deadline = time.monotonic() + PROBE_BUDGET_SECONDS
        actions = apply_plan(client, changes, deadline=deadline)
        cursor = jsonstore.read(Path(home) / PROBE_CURSOR, {})
        finished = [
            name for name in ((cursor.get("finished") or []) if isinstance(cursor, dict) else [])
            if isinstance(name, str)
        ]
        known = [
            name for name in (row.get("model_name") for row in rows) if isinstance(name, str)
        ]
        # Start after the last model the previous pass finished, then wrap.
        # Finished models come last, so an unreachable one is not asked again
        # until every model behind it has had its turn.
        start = 0
        for name in reversed(finished):
            if name in known:
                start = known.index(name) + 1
                break
        pending = known[start:] + known[:start]
        rows_by_name: dict[str, list[dict]] = {}
        for row in rows:
            rows_by_name.setdefault(row.get("model_name"), []).append(row)
        ordered = [row for name in pending for row in rows_by_name.get(name, ())]
        completed = []
        actions.extend(probe_missing_capabilities(
            client, ordered, deadline=deadline, completed=completed,
        ))
        if completed:
            jsonstore.write_atomic(Path(home) / PROBE_CURSOR, {"finished": completed})
        removed_reasons = ledger_removals(actions)
        gone = sorted(removed_reasons)
        for model, reason in removed_reasons.items():
            record_removed(Path(home), [model], reason)
        summary["removed"] = gone
        summary["actions"] = actions
    else:
        summary["actions"] = [
            {"model": body["model_name"], "action": action}
            for action, body in changes
        ]
    return summary
