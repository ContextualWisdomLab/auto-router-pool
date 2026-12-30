"""HTTP access to LiteLLM and CLIProxyAPI.

Both speak the OpenAI-compatible API; only the base URL and bearer key differ.
HTTP errors are returned as ``{"error_status": code}`` instead of raising, so a
blocked or rate-limited model is a data point rather than a crash.
"""
from __future__ import annotations

import http.client
import json
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Protocol


class RegistryReader(Protocol):
    """Read registry JSON through either HTTP transport or an in-memory gateway."""

    def get(self, path: str) -> dict:
        """Return one decoded gateway response."""
        ...


class HealthReader(Protocol):
    """Read a deployment health sample with an explicit timeout."""

    def get(self, path: str, timeout: float | None = None) -> dict:
        """Return the health response before the caller's deadline."""
        ...


class ProbeWriter(Protocol):
    """Submit bounded probe requests without requiring a concrete HTTP client."""

    def post(self, path: str, body: dict, timeout: float | None = None) -> dict:
        """Return a probe response or the gateway's structured failure."""
        ...

# One token should not take a full admin timeout; a hung deployment must not
# stall a scheduled refresh. Long enough for a slow reasoning first token.
PROBE_TIMEOUT = 30

# A group probe goes through LiteLLM's own retry and fallback horizon, which
# measured 50-67 s before a fallback answer or a 429 verdict arrived
# (2026-12-29: of 28 groups recorded unreachable at 30 s, 14 resolved by
# 75 s and the other 14 were still silent at 120 s). Cutting at 30 s records
# those verdicts as transport failures. 75 s is the knee: past it nothing
# else resolved. A changepoint check (ADR 0030) confirms it: pooled over
# two 28-group re-probes, the determination-intensity changepoint is 75 s
# (bootstrap 55% at 75 s, 42% at 90 s), and 18 of 19 groups that ever
# determined did so by 75 s. Deployment-pinned capability probes keep
# PROBE_TIMEOUT, because they run sequentially per deployment.
GROUP_PROBE_TIMEOUT = 75

# A probe must reach the deployment. LiteLLM answers a repeated "ping" from its
# own response cache without calling upstream, which looks like a healthy model
# and hides a dead one, so every probe opts out of caching explicitly.
NO_CACHE = {"no-cache": True, "no-store": True}

# LiteLLM's refusal for a request routed to a blocked deployment.
PAUSED_PHRASE = "currently paused"


def transport_error_kind(error: BaseException) -> str:
    """Name the transport failure behind an ``unreachable`` error_status.

    ``timeout`` covers a socket timeout in either phase; urllib does not
    report which phase expired. Against the local gateway a connect timeout
    is not a realistic reading, so in practice this is a read timeout: the
    connection succeeded and no answer arrived inside the budget.
    """
    reason = getattr(error, "reason", error)
    if isinstance(reason, (TimeoutError, socket.timeout)):
        return "timeout"
    if isinstance(reason, ConnectionRefusedError):
        return "connect_refused"
    if isinstance(reason, socket.gaierror):
        return "dns_failure"
    if isinstance(reason, ConnectionResetError):
        return "connect_reset"
    return "transport"


def unavailable_reason(result: dict) -> str:
    """Probe failure reason naming a timeout as a timeout, not unreachable."""
    status = result.get("error_status")
    if status == "unreachable" and result.get("error_kind") == "timeout":
        return "unavailable_timeout"
    return f"unavailable_{status}"


class Client:
    """Authenticated JSON gateway transport with structured HTTP and reachability failures."""
    def __init__(self, base: str, key: str, timeout: float = 120):
        """Store the gateway origin, bearer credential and default request timeout."""
        self.base = base.rstrip("/")
        self.key = key
        self.timeout = timeout

    def request(self, path: str, body=None, method=None, timeout: float | None = None):
        """Return the decoded response or structured transport failure without response headers."""
        return self.request_with_headers(path, body, method, timeout)[0]

    def request_with_headers(
        self, path: str, body=None, method=None, timeout: float | None = None
    ):
        """``(payload, response headers)``; headers are lower-cased.

        LiteLLM reports the deployment, tier cause and retry count of a routed
        request only in response headers, so a caller that has to prove where a
        request landed needs them alongside the body.
        """
        data = json.dumps(body).encode() if body is not None else None
        headers = {
            "Authorization": "Bearer " + self.key,
            "Content-Type": "application/json",
        }
        req = urllib.request.Request(
            self.base + path, data=data, method=method, headers=headers
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as response:
                seen = {name.lower(): value for name, value in response.headers.items()}
                try:
                    payload = json.loads(response.read())
                except (TypeError, ValueError):
                    # Keep serving identity even when a successful response is
                    # not JSON; pinned probes must fail closed on attribution,
                    # not lose the evidence that was independently observed.
                    return {"error_status": "malformed_response",
                            "error_body": "invalid_json"}, seen
                return payload, seen
        except urllib.error.HTTPError as error:
            try:
                body = json.loads(error.read())
            except Exception:
                body = None
            seen = {name.lower(): value for name, value in (error.headers or {}).items()}
            return {"error_status": error.code, "error_body": body}, seen
        except (urllib.error.URLError, TimeoutError, OSError,
                http.client.HTTPException) as error:
            # A hung deployment must be a data point, not a crashed run.
            # Keep the historical error_status for callers that branch on it,
            # but record what actually happened: a refused connection fails
            # at once, while a read timeout means the gateway accepted the
            # request and the answer was still outstanding when the budget
            # ran out. Calling the second "unreachable" hides slow upstreams
            # behind a network-failure label.
            return {"error_status": "unreachable",
                    "error_kind": transport_error_kind(error)}, {}

    def get(self, path: str, timeout: float | None = None):
        """Read a gateway path using the optional per-request timeout."""
        return self.request(path, timeout=timeout)

    def post(self, path: str, body, timeout: float | None = None):
        """Send a JSON POST and return the decoded response or structured failure."""
        return self.request(path, body, "POST", timeout)

    def post_with_headers(self, path: str, body, timeout: float | None = None):
        """Send a JSON POST and retain lower-cased serving and routing response headers."""
        return self.request_with_headers(path, body, "POST", timeout)

    def patch(self, path: str, body):
        """Send a partial JSON update, retrying a lost or stalled worker.

        The public gateway balances across three LiteLLM workers.  A worker can
        hold a stale update lock long enough to exceed the client timeout while
        its siblings answer normally; a single timed-out PATCH therefore looked
        like the router rejected the change.  Retry only transport/5xx failures
        so a 4xx validation error still fails immediately.
        """
        last = {"error_status": "unreachable"}
        for attempt in range(3):
            last = self.request(path, body, "PATCH", timeout=45)
            status = last.get("error_status") if isinstance(last, dict) else None
            if status is None:
                return last
            if status not in ("unreachable", 502, 503, 504, 500):
                return last
            if attempt < 2:
                time.sleep(0.5 * (attempt + 1))
        return last


BUDGET_WORDS = (
    "budget has been exceeded",
    "budget exceeded",
    "budget_exceeded",
    "exceededbudget",
)


def explicit_limit(error) -> bool:
    """Whether the text says *rate limited* rather than merely naming a budget.

    ``"usage limit"`` is a budget signal in LiteLLM's spam message, so it is not
    in this list; only wording that describes a temporary throttle is.
    """
    text = str(error or "").lower()
    return any(phrase in text for phrase in ("rate limit", "rate_limit", "cooling down"))


def budget_exceeded(error) -> bool:
    """Whether an upstream answer is LiteLLM's budget-exceeded error.

    Budget is enforced per key, so this is the one failure that says every
    deployment sharing the credential is unusable, not just the one that
    answered. The check is on the message, never on a credential name.
    """
    text = str(error or "").lower()
    return any(word in text for word in BUDGET_WORDS) or (
        "budget" in text and "exceed" in text
    )


# LiteLLM answers ``400 You passed in model=<id>. There are no healthy
# deployments for this model`` when it is blocking the request itself (the
# model was flagged as blocked, or it is behind a router with no healthy
# deployment). That is a router-state block condition, not evidence the model
# itself is withdrawn: the deployment is still registered and may answer again.
# It must never drive the removal ledger (which the 404 path owns).
LITELLM_BLOCK_CONDITION = "no healthy deployments for this model"

# An upstream 400 that rejects the model id itself (not a parameter): the same
# withdrawal a 404 states, phrased by providers that answer 400 instead.
MODEL_GONE_MARKERS = (
    "model_not_found", "model not found", "no such model",
    "model does not exist", "model id does not exist",
    "unknown provider for model",
    "no longer available for your account",
)
_NON_MODEL_WORDS = (
    r"(?:parameters?|field|tool|tool_choice|tools|option|argument|property|feature|setting"
    r"|capability|endpoint|schema|format|mode|type|value|header|key|id|name|temperature"
    r"|top_p|max_tokens|max_completion_tokens|response_format"
    r"|config|configuration|input|request|function|functions"
    r"|is|are|missing|required|for|with|on|in|to|of|by|from|at|as|the|this|that|a|an)"
)
# A non-model word ends where an identifier would not continue: ``functions``
# alone is a parameter, but ``functions/custom`` or ``tool.v2`` is a model id.
# ``\b`` is not enough because ``/`` and ``.`` are word boundaries; trailing
# punctuation (``tool_choice.``, ``parameter:``) still ends the word, while
# ``tool.v2`` or ``tools:free`` continues an id.
_WORD_END = r"(?![a-z0-9_/@-]|[.:][a-z0-9_])"
_MODEL_ID_TOKEN = (
    r"(?!\b" + _NON_MODEL_WORDS + _WORD_END
    + r")[a-z0-9][a-z0-9_./:@-]{0,120}[0-9./:@-][a-z0-9_./:@-]{0,120}"
)
_INVALID_MODEL_RE = re.compile(
    r"\binvalid model(?:\s+(?:id|name)(?![a-z0-9_/@-]))?"
    r"(?:\s*[:;.,!?]\s*(?:"
    r"['\"`]" + _MODEL_ID_TOKEN + r"['\"`]"
    r"|" + _MODEL_ID_TOKEN + r")"
    r"|\s+id\s*$"
    r"|\s+['\"`](?!" + _NON_MODEL_WORDS + _WORD_END
    + r")[^'\"`\s]{1,120}['\"`]"
    r"|\s+" + _MODEL_ID_TOKEN + r")"
)
_MODEL_DOES_NOT_EXIST_RE = re.compile(
    r"\bmodel(?:\s+id)?\s+"
    r"(?:['\"`](?!" + _NON_MODEL_WORDS + _WORD_END + r")[^'\"`\s]{1,120}['\"`]"
    r"|(?!" + _NON_MODEL_WORDS + _WORD_END + r")[a-z0-9][a-z0-9_./:@-]{1,120})"
    r"\s+does not exist\b"
)


def _is_model_gone_message(message: str) -> bool:
    """Return whether a lower-cased 400/422 message says the model itself is gone.

    ``message`` is the extracted error message (``error_message``), not the
    ``str()`` of a JSON body: Python's repr escapes quotes, which defeated the
    parameter exclusions and read ``invalid model: 'tool_choice' ...`` as a
    withdrawal.
    """
    return (
        any(marker in message for marker in MODEL_GONE_MARKERS)
        or bool(_INVALID_MODEL_RE.search(message))
        or bool(_MODEL_DOES_NOT_EXIST_RE.search(message))
    )


def _error_codes(body) -> set[str]:
    """Lower-cased structured ``code``/``type`` values of an error body.

    Upstream JSON is untrusted: a dict or list value is unhashable, so values
    are collected in a list and only their text enters the set.
    """
    if not isinstance(body, dict):
        return set()
    found = [body.get("code"), body.get("type")]
    error = body.get("error")
    if isinstance(error, dict):
        found += [error.get("code"), error.get("type")]
    return {str(value).lower() for value in found if value}


def _is_model_gone_body(body) -> bool:
    """Whether a 400/422 error body states the requested model is gone."""
    if "model_not_found" in _error_codes(body):
        return True
    return _is_model_gone_message(error_message(body))


# Words that make a 429 a temporary rate limit rather than a spent credential.
# A body can name both -- "Rate limit exceeded for model budget-chat" -- so the
# status and the phrase have to be read together.
RATE_LIMIT_MARKERS = (
    "429", "rate limit", "rate_limit", "too many requests", "usage limit", "cooling down",
)
# The wording only. A bare ``429`` in a body can be a cost figure -- LiteLLM
# renders ``Current cost: 4.429`` -- so a caller that already knows the status,
# or reads a health report rather than a response, must not treat it as proof.
RATE_LIMIT_PHRASES = tuple(marker for marker in RATE_LIMIT_MARKERS if marker != "429")


def rate_limited(error, *, numeric: bool = True) -> bool:
    """Whether an answer says the call was rate limited rather than refused.

    ``numeric=False`` drops the bare ``429`` marker for callers that either
    already know the status or are reading a message where a number is not a
    status: otherwise a spent budget whose cost happens to contain 429 would be
    read as a temporary limit and the exhausted credential would stay in use.
    """
    text = str(error or "").lower()
    markers = RATE_LIMIT_MARKERS if numeric else RATE_LIMIT_PHRASES
    return any(marker in text for marker in markers)


# A local inference server cannot answer a chat request for a model that has no
# chat turn, and says so in the body instead of a status worth reading on its own:
# LM Studio and oMLX answer ``Model 'x' is not an LLM / chat model`` with 400.
# That is proof the group is registered in the wrong mode, not proof its
# deployment is dead, so the two verdicts must not collapse into one.
NOT_CHAT_PHRASES = (
    "not an llm",
    "not an chat model",
    "not a chat model",
    "does not support chat",
    "does not serve chat",
    "not serve chat",
    "not a text generation model",
    "not a completion model",
)


def error_message(body) -> str:
    """The human-readable message of an error body, lower-cased.

    Reads the text out of nested ``error.message``, ``detail[].message`` /
    ``detail[].msg`` and top-level ``message`` / ``detail`` fields without
    ever regex-searching the ``str()`` of a container: a quoted parameter
    name inside a body (``'tool_choice'``) must not read as a withdrawn model
    just because Python escapes its quotes.
    """
    if not isinstance(body, dict):
        return " ".join(dict.fromkeys(_extract_message_strings(body))).lower()
    error = body.get("error")
    message = error.get("message") if isinstance(error, dict) else error
    if not message:
        message = body.get("message") or body.get("detail")
    extracted = _extract_message_strings(message)
    return " ".join(dict.fromkeys(extracted)).lower()


def _extract_message_strings(value) -> list[str]:
    """Flatten nested ``message`` / ``msg`` strings out of a dict or list body."""
    strings: list[str] = []
    if isinstance(value, str):
        strings.append(value)
    elif isinstance(value, dict):
        for key in ("message", "msg", "description"):
            strings.extend(_extract_message_strings(value.get(key)))
    elif isinstance(value, list):
        for item in value:
            strings.extend(_extract_message_strings(item))
    return strings


# Why an unreachable deployment could not answer, in terms the worklist can act
# on. Ordered: a body can name both a throttle and a dead credential, and the
# credential is the blocker an operator has to fix first.
CAUSE_RULES = (
    ("auth_unavailable",
     ("auth_unavailable", "no auth available", "unauthorized", "authentication")),
    ("credits_exhausted",
     ("insufficient_credits", "insufficient credits", "openrouter_credits",
      "no credits", "no available platform credits", "credit balance",
      "out of credits", "payment required", "spending-limit",
      "you need a subscription", "subscription to access")),
    ("model_not_found",
     ("model_not_found", "does not exist", "not found")),
    ("usage_limit",
     ("usage_limit", "usage limit", "cooling down")),
    ("rate_limited",
     ("rate limit", "rate_limit", "too many requests")),
)


def failure_cause(status, error) -> str:
    """Classify an unreachable probe's error body for the coverage worklist.

    The HTTP status alone cannot say whether a model is out of credits, behind
    an expired credential, or merely throttled, and those need different fixes.
    Classification only reads the message; an unreadable body keeps ``http_<n>``
    so a row is never left without a reason.
    """
    text = error_message(error)
    code = str(status if status is not None else "unknown").strip().lower()
    # ``error_status`` is an int for HTTP answers but the string sentinel
    # ``unreachable`` for a transport failure, so it is never coerced.
    if code.isdigit() and int(code) == 402:
        return "credits_exhausted"
    for cause, markers in CAUSE_RULES:
        if any(marker in text for marker in markers):
            return cause
    return f"http_{code}"


def not_a_chat_model(result: dict) -> bool:
    """Whether an upstream answer proves the group is not a chat model at all.

    A registration written by another party can claim ``chat`` for an embedding,
    decision or transcription model, and the registry then looks correct to every
    check that only reads the catalogue. The provider's rejection is the first
    place that claim is tested, so it is read here rather than counted as a
    failed candidate that a quarantine sweep would narrow.
    """
    if result.get("error_status") not in (400, 404, 422):
        return False
    text = error_message(result.get("error_body"))
    return any(phrase in text for phrase in NOT_CHAT_PHRASES)


NOT_CHAT_ROUTE = re.compile(r"does not serve chat\.?\s+post\s+(/v1/[a-z0-9_/-]+)")
NON_CHAT_ROUTES = {"/v1/audio/transcriptions"}


def not_chat_route(result: dict) -> str | None:
    """The endpoint the provider names when it refuses chat for this model.

    The answer ``This model does not serve chat. POST /v1/audio/transcriptions``
    is the upstream's own statement of the route, so the registry can record that
    route rather than a guess. Only a 400/404/422 that carries the phrase counts.
    """
    if not not_a_chat_model(result):
        return None
    match = NOT_CHAT_ROUTE.search(error_message(result.get("error_body")))
    route = match.group(1) if match else None
    return route if route in NON_CHAT_ROUTES else None


def deployment_health_detail(
    client: HealthReader, model_id: str, timeout: float = 25
) -> tuple[str, str]:
    """One health sample plus the lower-cased upstream error snippet, if any."""
    result = client.get(
        "/health?" + urllib.parse.urlencode({"model_id": model_id}), timeout=timeout
    )
    body = result.get("error_body")
    if not isinstance(body, dict):
        body = result

    def reported(key: str) -> list[dict]:
        """Select endpoints for the requested deployment without borrowing another ID's report."""
        endpoints = body.get(key)
        if not isinstance(endpoints, list) or any(
            not isinstance(endpoint, dict) for endpoint in endpoints
        ):
            return []
        endpoints = [endpoint for endpoint in endpoints if isinstance(endpoint, dict)]
        # ``?model_id=`` already scopes the report, and LiteLLM omits the id
        # from each endpoint. Only filter when ids are actually present.
        scoped = [
            endpoint
            for endpoint in endpoints
            if endpoint.get("model_id") == model_id
        ]
        if scoped:
            return scoped
        if any(endpoint.get("model_id") for endpoint in endpoints):
            return []
        return endpoints

    if reported("healthy_endpoints"):
        return "ok", ""
    unhealthy = reported("unhealthy_endpoints")
    if unhealthy:
        error = str(unhealthy[0].get("error", "")).lower()
        # The word order matters: "Rate limit exceeded for model budget-chat"
        # names a budget group, and a budget verdict blocks every deployment on
        # the credential. Only the wording counts here, so a cost figure in the
        # text cannot turn a spent budget into a temporary limit either.
        # A body that names a spent budget is a budget unless it says, in so
        # many words, that the call was rate limited: "Rate limit exceeded for
        # model budget-chat" names a budget *group* and is a limit, while
        # "Budget has been exceeded! usage limit reached" only uses the words
        # "usage limit". Misreading the second as a limit leaves the exhausted
        # credential in service, so the explicit limit phrases are the only ones
        # that outrank a budget.
        if budget_exceeded(error) and not explicit_limit(error):
            return "budget_exceeded", error
        if not explicit_limit(error) and (
            failure_cause(result.get("error_status"), error) == "credits_exhausted"
        ):
            return "credits_exhausted", error
        if rate_limited(error, numeric=False):
            return "rate_limited", error
        # The report answered 429 itself: a bare ``429`` string is not a rate
        # limit *phrase*, but the status is direct evidence and is kept.
        if result.get("error_status") == 429:
            return "rate_limited", error
        return "unhealthy", error
    # A gateway over its key budget can answer with 400/402/422 and no health
    # report at all (``{"error": {"message": "Budget has been exceeded"}}``).
    # The credential is still unusable, so read the body before falling back.
    if result.get("error_status") is not None:
        # Judge the message, not the whole body: a ``model`` or ``param`` field
        # that happens to contain both words is not a spent budget, and this
        # verdict blocks every deployment sharing the credential.
        error = body.get("error") if isinstance(body, dict) else None
        message = error.get("message") if isinstance(error, dict) else error
        if not message and isinstance(body, dict):
            message = body.get("message") or body.get("detail")
        text = str(message or "").lower()
        status = result.get("error_status")
        # A 429 that names a budget group is a temporary limit, so wording that
        # describes a throttle wins -- but only the wording, not the word
        # "usage limit", which is how LiteLLM words a spent key budget
        # ("Budget has been exceeded! usage limit reached").
        if status == 429 and explicit_limit(text):
            return "rate_limited", text[:400]
        if budget_exceeded(text):
            return "budget_exceeded", text[:400]
        if not (status == 429 and explicit_limit(text)) and (
            failure_cause(status, text) == "credits_exhausted"
        ):
            return "credits_exhausted", text[:400]
        if status == 429 and rate_limited(text, numeric=False):
            return "rate_limited", text[:400]
        if status == 429:
            return "rate_limited", ""
    return "unknown", ""


def deployment_health(client: HealthReader, model_id: str, timeout: float = 25) -> str:
    """One health sample for a single deployment.

    ``ok`` means the endpoint answered; ``rate_limited`` means it was a 429 or
    reported as cooling down. The health route may return 429 with an endpoint
    report in the error body, so the body is read before the HTTP status.
    """
    return deployment_health_detail(client, model_id, timeout=timeout)[0]


DECISION_PATHS = ("/v1/decisions", "/v1/systemone")


# The smallest well-formed choice question: one label has to come back, which is
# the same shape the router asks the classifier for a tier.
# The wire shape LiteLLM validates: a choice question carries option objects, each
# with a ``value``, and nothing nests under a ``choice`` key.
DECISION_CHOICE = {
    "questions": [
        {
            "type": "choice",
            "instructions": "Which routing tier fits this request?",
            "choices": [
                {"value": "SIMPLE", "description": "a single lookup or rewrite"},
                {"value": "MEDIUM", "description": "an ordinary implementation request"},
                {"value": "COMPLEX", "description": "multi-step work across several files"},
            ],
        }
    ]
}


# Cloudflare Clef answers the native System One route only, and says so when asked
# on the OpenAI-shaped one, so both have to be tried before a model is written off.
DECISION_SYSTEMONE = {
    "state": "write a for loop",
    "questions": {
        "tier": {
            "type": "choice",
            "instructions": "Which routing tier fits this request?",
            "criteria": {
                "SIMPLE": "a single lookup or rewrite",
                "MEDIUM": "an ordinary implementation request",
                "COMPLEX": "multi-step work across several files",
            },
        }
    },
}


def probe_decision_choice(client: ProbeWriter, model: str):
    """Whether a deployment answers a real choice question.

    Two routes exist for the same capability: the OpenAI-shaped ``/v1/decisions``
    and the native ``/v1/systemone``. A registration can claim either, and a
    provider can accept the route while refusing the shape, so only a 200 proves
    the classifier will work -- anything else keeps the LLM judge, because a
    classifier that cannot answer would break routing outright.
    """
    last = "no_decision_route"
    for path, extra in (
        ("/v1/decisions", {"input": "write a for loop", **DECISION_CHOICE}),
        ("/v1/systemone", DECISION_SYSTEMONE),
    ):
        result = client.post(
            path, {"model": model, **extra}, timeout=PROBE_TIMEOUT
        )
        status = result.get("error_status")
        if status is None:
            return True, f"ok_{path.rsplit('/', 1)[-1]}"
        last = f"unavailable_{status}"
        if type(status) is int and status >= 500:
            # A 5xx or a timeout is the gateway failing, not this route being
            # the wrong one, so the other route would fail the same way.
            break
    return False, last


# Stricter than the published classifier timeout: a group that needs most
# of the budget for one rubric question will time out under real load.
CLASSIFIER_PROBE_TIMEOUT = 15
CLASSIFIER_RUBRIC_TIERS = ("SIMPLE", "MEDIUM", "COMPLEX", "REASONING")
# The published classifier call carries a json_schema response_format and
# this output ceiling (apply.CLASSIFIER_MAX_OUTPUT_TOKENS). The probe must
# mirror both: a group that answers a plain rubric can spend the whole
# budget reasoning under the schema and emit an empty verdict, which is
# how gemma-4-31b-it passed the probe on 2026-12-29 while every live
# classification failed with BadRequestError and fell back.
CLASSIFIER_MAX_OUTPUT_TOKENS = 1024
CLASSIFIER_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "tier",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "tier": {"type": "string", "enum": list(CLASSIFIER_RUBRIC_TIERS)}
            },
            "required": ["tier"],
            "additionalProperties": False,
        },
    },
}


def probe_classifier_rubric(client: ProbeWriter, model: str, effort: str | None = None):
    """Whether a group answers a real classification rubric in time.

    The LLM classifier runs on every router request with fallbacks disabled,
    so a group that is blocked, rate limited, too slow for the classifier
    timeout, or unable to return a tier name silently disables tiering:
    every request falls back instead of being classified. Metadata and the
    quality solve cannot see any of that, so the selected group is asked
    the same shape of question the router asks, and only a reply naming a
    tier proves it can classify.

    The effort rung is part of the proof. A reasoning group can spend the
    whole classification budget thinking at minimal and answer empty,
    while none answers in seconds (measured 2026-12-29); another group
    rejects none outright. The probe therefore tries the derived rung,
    then none, then minimal, then no rung, and returns the rung
    that actually answered so publication uses that rung, not the derived
    guess.
    """
    ladder = []
    for rung in (effort, "none", "minimal", None):
        if rung not in ladder:
            ladder.append(rung)
    last = "no_tier_named"
    for rung in ladder:
        body = {
            "model": model,
            "max_tokens": CLASSIFIER_MAX_OUTPUT_TOKENS,
            "response_format": CLASSIFIER_RESPONSE_FORMAT,
            "messages": [
                {"role": "system", "content": (
                    "Classify the request into exactly one tier. "
                    "Reply with JSON only. Tiers: "
                    + ", ".join(CLASSIFIER_RUBRIC_TIERS) + "."
                )},
                {"role": "user", "content": (
                    # The live classifier reads up to 32,000 characters of
                    # conversation. A one-line probe passed minimal effort
                    # for nemotron-3.5-lightning on 2026-12-29 while real
                    # context spent the whole 1024-token budget thinking
                    # and answered empty; none answered in under a second.
                    # The probe carries comparable context so the rung it
                    # proves is the rung that survives production.
                    "Fix the failing CI in this repository and explain the "
                    "root cause. " + " ".join(
                        f"Log line {index}: the build step reported a "
                        "warning and continued with the next module."
                        for index in range(120)
                    )
                )},
            ],
            "cache": dict(NO_CACHE),
        }
        if rung:
            body["reasoning_effort"] = rung
        result = client.post("/v1/chat/completions", body, timeout=CLASSIFIER_PROBE_TIMEOUT)
        status = result.get("error_status")
        if status is not None:
            last = f"unavailable_{status}"
            continue
        served = result.get("model")
        if served and served != model:
            return False, f"fallback_{served}", None
        choices = result.get("choices") or []
        content = ""
        if choices and isinstance(choices[0], dict):
            content = str((choices[0].get("message") or {}).get("content") or "")
        if any(tier in content.upper() for tier in CLASSIFIER_RUBRIC_TIERS):
            # One success is not proof: a group that answers once and then
            # times out under load was published on 2026-12-29 and every
            # auto request timed out. Confirm at the same rung.
            confirm = client.post(
                "/v1/chat/completions", body, timeout=CLASSIFIER_PROBE_TIMEOUT
            )
            if confirm.get("error_status") is not None:
                last = f"unavailable_{confirm.get('error_status')}"
                continue
            choices = confirm.get("choices") or []
            content = ""
            if choices and isinstance(choices[0], dict):
                content = str(
                    (choices[0].get("message") or {}).get("content") or ""
                )
            if any(tier in content.upper() for tier in CLASSIFIER_RUBRIC_TIERS):
                return True, "ok", rung
            last = "no_tier_named"
            continue
        last = "no_tier_named"
    return False, last, None


def probe_decision(client: ProbeWriter, model: str):
    """Whether a decision endpoint serves this model.

    A decision model answers a schema, not a chat turn, and the schema differs
    per vendor, so a shape error (400/422) still proves the route exists -- that
    is exactly the proof a chat probe cannot give. An auth or alias error means
    the registration itself is wrong and must not be kept.
    """
    last = "no_decision_route"
    for path in DECISION_PATHS:
        result = client.post(
            path, {"model": model}, timeout=PROBE_TIMEOUT
        )
        status = result.get("error_status")
        if status is None:
            return True, "ok"
        if status in (400, 422):
            return True, f"schema_{status}"
        last = f"unavailable_{status}"
        if status in (401, 403, 404):
            continue
        return False, last
    return False, last


def models(client: RegistryReader) -> list[dict]:
    """Read registry rows, returning no inventory when the response has an invalid shape."""
    payload = client.get("/model/info")
    rows = payload.get("data")
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        return []
    return [row for row in rows if isinstance(row, dict)]


def _number(value) -> float | None:
    """A numeric usage field, tolerating providers that JSON-encode it as text."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def usage_free(usage: dict | None) -> bool | None:
    """Whether one completed call was billed as free, from its ``usage`` object.

    LiteLLM returns ``usage.cost`` and ``cost_details`` when it has a price to
    apply. A free route -- a subscription key, an NVIDIA NIM or exaone endpoint
    -- has nothing to bill and answers without a cost field, so a completed call
    with no cost is free. BYOK is not a free tier even when the proxy's own cost
    is zero.
    """
    if not isinstance(usage, dict):
        return None
    if usage.get("is_byok") is True:
        return False
    details = usage.get("cost_details")
    numbers = []
    if isinstance(details, dict):
        numbers = [number for value in details.values() if (number := _number(value)) is not None]
    cost = _number(usage.get("cost"))
    if cost is not None:
        if cost > 0:
            return False
        if numbers and any(value > 0 for value in numbers):
            return False
        return True
    if numbers:
        return all(value == 0 for value in numbers)
    # A free route (subscription key, NIM, exaone) answers with no cost field:
    # the gateway had nothing to bill. This gateway is not passthrough, so a
    # completed call with no cost is a free call.
    return True


def probe_chat_refusal(client: ProbeWriter, model: str) -> tuple[bool, str, str | None, str | None]:
    """Probe ``/v1/chat/completions`` and return ``(ok, reason, non_chat_route, served_id)``.

    Uses ``post_with_headers`` when available so multi-deployment groups can
    attribute a non-chat refusal to the exact serving deployment ID.
    """
    body = {
        "model": model,
        "max_tokens": 1,
        "messages": [{"role": "user", "content": "ping"}],
        "cache": dict(NO_CACHE),
    }
    headers: dict = {}
    if hasattr(client, "post_with_headers"):
        result, raw_headers = client.post_with_headers(
            "/v1/chat/completions", body, timeout=PROBE_TIMEOUT,
        )
        if isinstance(raw_headers, dict):
            headers = {str(k).lower(): v for k, v in raw_headers.items()}
    else:
        result = client.post("/v1/chat/completions", body, timeout=PROBE_TIMEOUT)
    served_id = headers.get("x-litellm-model-id") or None
    status = result.get("error_status") if isinstance(result, dict) else None
    if status is not None:
        if not_a_chat_model(result):
            return False, "not_chat", not_chat_route(result), served_id
        return False, unavailable_reason(result), None, served_id
    served = result.get("model") if isinstance(result, dict) else None
    if served and served != model:
        return False, f"fallback_{served}", None, served_id
    return True, "ok", None, served_id


def probe_with_usage(client: ProbeWriter, model: str):
    """``probe`` plus the free/paid signal from the probe's ``usage`` object.

    The one-token probe is already the cheapest point at which the gateway
    knows which deployment answered, so its usage is the right place to learn
    whether a free tier was actually applied. ``observation`` is ``None`` when
    the response carried no cost information.
    """
    result = client.post(
        "/v1/chat/completions",
        {
            "model": model,
            "max_tokens": 1,
            "messages": [{"role": "user", "content": "ping"}],
            "cache": dict(NO_CACHE),
        },
        timeout=GROUP_PROBE_TIMEOUT,
    )
    status = result.get("error_status")
    if status is not None:
        if not_a_chat_model(result):
            return False, "not_chat", None
        return False, unavailable_reason(result), None
    served = result.get("model")
    if served and served != model:
        # A fallback answer proves only that the fallback is alive.
        return False, f"fallback_{served}", None
    usage = result.get("usage")
    observation = None
    if isinstance(usage, dict):
        observation = {
            "free": usage_free(usage),
            "cost": usage.get("cost"),
            # What this call was actually billed per token. The gateway prices
            # a routed call itself, so this is the real price of the model,
            # unlike a benchmark table or a pinned list price. ``None`` means
            # the answer carried no cost, not that the call was free.
            "price": measured_price(usage),
        }
    return True, "ok", observation


def measured_price(usage: dict | None) -> float | None:
    """Dollars per token actually billed for one completed call.

    A free route (a subscription key, an NVIDIA NIM or exaone endpoint) answers
    without a ``cost`` field at all: the gateway has nothing to bill. So a
    completed call with no cost is priced at zero, which is what it costs. A
    response that carries no usage object is not a completed call and stays
    ``None``.
    """
    if not isinstance(usage, dict):
        return None
    tokens = _number(usage.get("total_tokens"))
    if not tokens or tokens <= 0:
        return None
    cost = _number(usage.get("cost"))
    if cost is None:
        return 0.0
    if cost < 0:
        return None
    return cost / tokens


# ``none`` is probed like every other rung: a deployment that rejects it
# answers 400 and it is recorded as unsupported, instead of being assumed
# from a ``minimal`` rung the deployment does accept.
REASONING_LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def effort_probe(client: ProbeWriter, model: str, levels=REASONING_LEVELS):
    """Measured effort rungs plus whether the whole ladder was answered.

    A catalogue advertises the rungs a *model* is documented to take, while the
    deployment in front of it may be an older build, a proxy that drops the
    field, or a provider that rejects ``xhigh``. A rung is recorded only when a
    one-token call with that effort answered; a validation error means this
    deployment does not take it. Any other failure (429, 5xx, timeout) says
    nothing about the remaining rungs, so ``complete`` is false and the caller
    must not store the partial list as a negative measurement.
    """
    supported = []
    for level in levels:
        result = client.post(
            "/v1/chat/completions",
            {
                "model": model,
                "max_tokens": 1,
                "messages": [{"role": "user", "content": "ping"}],
                "reasoning_effort": level,
                "cache": dict(NO_CACHE),
            },
            timeout=PROBE_TIMEOUT,
        )
        status = result.get("error_status")
        if status is None:
            supported.append(level)
            continue
        if status in (400, 422):
            continue
        return {"levels": supported, "complete": False, "status": status}
    return {"levels": supported, "complete": True}


def supported_efforts(client: ProbeWriter, model: str, levels=REASONING_LEVELS):
    """Effort rungs this deployment accepts, measured one tiny call at a time."""
    return effort_probe(client, model, levels)["levels"]


def supported_endpoints(client: ProbeWriter, model: str):
    """Which of the routed endpoints this deployment actually answers.

    Only chat and embeddings are probed: both are a single cheap round trip. An
    image or video endpoint can only be proven by generating one, which bills a
    real asset, so those stay the catalogue's declared modality and are not
    claimed here.
    """
    found = []
    chat = client.post(
        "/v1/chat/completions",
        {
            "model": model,
            "max_tokens": 1,
            "messages": [{"role": "user", "content": "ping"}],
            "cache": dict(NO_CACHE),
        },
        timeout=PROBE_TIMEOUT,
    )
    if chat.get("error_status") is None:
        found.append("/v1/chat/completions")
    embeddings = client.post(
        "/v1/embeddings", {"model": model, "input": "ping"}, timeout=PROBE_TIMEOUT
    )
    if embeddings.get("error_status") is None:
        found.append("/v1/embeddings")
    return found


def _post_with_headers(client, path: str, body, timeout: float):
    """``(payload, headers)`` from a client that may only implement ``post``.

    The lite clients used by callers and fixtures predate ``request_with_headers``
    and speak only the body, so the served-deployment headers are optional:
    absent headers mean "could not attribute the answer", never "wrong server".
    """
    sender = getattr(client, "post_with_headers", None)
    if sender is None:
        return client.post(path, body, timeout=timeout), {}
    result = sender(path, body, timeout=timeout)
    if isinstance(result, tuple) and len(result) == 2:
        return result
    return result, {}


def verify_deployment(client, model_id: str) -> dict:
    """Prove a no-cache chat answer came from the exact requested deployment.

    A public group name or HTTP 200 is insufficient. Recovery requires the
    gateway's serving-ID header and a nonempty choice, with no fallback or
    unverifiable response allowed to authorize a write.
    """
    payload, headers = _post_with_headers(
        client, "/v1/chat/completions",
        {"model": model_id, "messages": [{"role": "user", "content": "Reply OK."}],
         "max_tokens": 8, "cache": dict(NO_CACHE), "num_retries": 0},
        timeout=PROBE_TIMEOUT,
    )
    if not isinstance(payload, dict) or payload.get("error_status") is not None:
        # LiteLLM refuses every request routed to a blocked deployment with
        # "... is currently paused and cannot accept requests" before the
        # upstream is called, so that answer says nothing about the upstream.
        if isinstance(payload, dict) and PAUSED_PHRASE in error_message(
            payload.get("error_body")
        ).lower():
            return {"ok": False, "reason": "deployment_paused"}
        return {"ok": False, "reason": "direct_request_failed"}
    seen = {str(key).lower(): value for key, value in headers.items()} if isinstance(headers, dict) else {}
    if seen.get("x-litellm-model-id") != model_id:
        return {"ok": False, "reason": "deployment_identity_unproven"}
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return {"ok": False, "reason": "direct_response_empty"}
    message = choices[0].get("message")
    if not isinstance(message, dict) or not message.get("content"):
        return {"ok": False, "reason": "direct_response_empty"}
    return {"ok": True, "deployment_id": model_id, "reason": "direct_pinned_response"}


TOOL_PROBE_NAME = "auto_pool_probe"
TOOL_PROBE_NONCE = "auto-pool-tool-probe"
TOOL_PROBE = {
    "type": "function",
    "function": {
        "name": TOOL_PROBE_NAME,
        "description": "Return the nonce this probe supplied.",
        "parameters": {
            "type": "object",
            "properties": {"nonce": {"type": "string"}},
            "required": ["nonce"],
            "additionalProperties": False,
        },
    },
}


TOOL_PROBE_METHODS = ("forced", "required", "auto", "declared")

# Models whose documented contract *is* a tool call. ScaleDown's ``toolcall``
# (OpenRouter ``scaledown/toolcall``) is a constrained decoder: it always
# returns exactly one schema-valid call and may leave the follow-up answer
# empty, so the ordinary "non-empty final answer" rule would reverse its
# capability. The id is matched whole after a transport prefix is removed; no
# suffix is read as a capability signal.
TOOL_SPECIALISTS = frozenset({"scaledown/toolcall", "toolcall"})


def tool_specialist(model: str) -> bool:
    """Whether this model's contract is a tool call rather than chat prose."""
    key = str(model or "").strip().lower()
    for prefix in ("openrouter/", "litellm/", "openai/"):
        if key.startswith(prefix):
            key = key[len(prefix):]
    return key in TOOL_SPECIALISTS


def _tool_choice(method: str):
    """The ``tool_choice`` value for one probe method, or ``None`` to omit it."""
    if method == "forced":
        return {"type": "function", "function": {"name": TOOL_PROBE_NAME}}
    if method == "required":
        return "required"
    if method == "auto":
        return "auto"
    return None


def _request_shape_rejection(body) -> bool:
    """A 400/422 caused by the request shape, not by missing tool support.

    Kimi, for example, refuses a specified ``tool_choice`` while thinking is
    enabled (``tool_choice 'specified' is incompatible with thinking enabled``)
    and requires ``reasoning_content`` on assistant tool-call history. This is
    an incompatibility of one probe method with the request, not evidence that
    the deployment cannot call tools; another method may succeed and an all-
    methods rejection stays unknown rather than a verified denial.
    """
    message = str(error_message(body) or "").lower()
    if "reasoning_content" in message:
        return True
    return "tool_choice" in message and (
        "thinking" in message or "incompatible" in message
    )


BEHAVIOUR_RANK = {
    "no_tool_call": 1,
    "missing_call_id": 2,
    "wrong_function": 3,
    "bad_arguments": 3,
}


def _better_unknown(current, candidate):
    """Keep the most informative unproven answer across probe methods.

    A later method can be weaker evidence -- a model that answered the wrong
    function under ``forced`` may simply stay silent under ``auto``. The
    wrong-function answer is the one that describes the deployment.
    """
    if current is None:
        return candidate
    return max(
        (current, candidate),
        key=lambda record: BEHAVIOUR_RANK.get(record.get("reason"), 0),
    )


def probe_tool_roundtrip(client: ProbeWriter, model: str, nonce: str = TOOL_PROBE_NONCE,
                         methods=None, *, expected_deployment=None):
    """Prove this deployment accepts tools and can emit a valid call.

    One method is not evidence about an adapter. A provider can reject a named
    ``tool_choice`` and still accept ``required``, accept tools only when the
    choice is left to the model, or emit a call only under ``auto``. So the
    probe tries the documented methods in order and keeps the first valid call.

    A call is valid when it names the probe function, carries the nonce in a
    parseable argument object and has a call id. Only an explicit 400/422
    rejection is a verified negative; a first-turn 200 that answers in prose,
    calls the wrong function or supplies bad arguments is *unproven*, never
    ``unsupported``. That distinction matters: recording a behavioural miss as
    a capability denial removed free models from every tool-bearing tier even
    though their endpoint accepts tools, and the live registry held a tool
    specialist (``toolcall``) as ``empty_final_answer``.

    A valid first-turn call is enough for a tool specialist such as
    ``scaledown/toolcall``; for every other model the follow-up is attempted and
    recorded as ``roundtrip``/``followup``, but a failed or empty follow-up
    keeps the record ``supported`` and does not revoke the proof. A 429/5xx is ``unknown`` with a cause, never a zero.

    A deployment-pinned probe requires a matching serving ID on the first
    response, and rejects a follow-up served by a different deployment as
    ``deployment_mismatch``. A follow-up with no serving ID does not hide the
    answer. ``followup`` stays the outcome cause, and ``serving_id_missing``
    records the gap beside it, on a completed round trip and on an error, a
    malformed body or an empty answer. Group-level probes can still run
    without that binding.

    The returned record is what ``model_info.tool_calling`` stores, so a later
    solve can read activation evidence instead of an advertised flag.
    """
    methods = tuple(methods or TOOL_PROBE_METHODS)
    specialist = tool_specialist(model)
    tried: list[str] = []
    unknown = None
    rejected = None
    for method in methods:
        body = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": f"Call {TOOL_PROBE_NAME} with nonce {nonce}.",
                }
            ],
            "tools": [TOOL_PROBE],
            "cache": dict(NO_CACHE),
        }
        choice = _tool_choice(method)
        if choice is not None:
            body["tool_choice"] = choice
        first, first_headers = _post_with_headers(
            client, "/v1/chat/completions", body, timeout=PROBE_TIMEOUT,
        )
        if not isinstance(first, dict):
            # Body shape is untrusted, but headers independently identify the
            # deployment and must survive malformed payloads.
            first = {}
            first_headers = first_headers if isinstance(first_headers, dict) else {}
        served = {"served": first_headers.get("x-litellm-model-id"),
                  "fallbacks": first_headers.get("x-litellm-attempted-fallbacks"),
                  "retries": first_headers.get("x-litellm-attempted-retries")}
        status = first.get("error_status")
        if expected_deployment is not None and (
            (served["served"] and served["served"] != expected_deployment)
            or (not served["served"] and (status is None or status in (400, 404, 422)))
        ):
            return {"status": "unknown", "verified": False,
                    "reason": "deployment_mismatch" if served["served"] else "deployment_id_missing",
                    "attempts": tried + [method]}
        if status is not None:
            tried.append(method)
            if budget_exceeded(error_message(first.get("error_body"))):
                return {"status": "unknown", "verified": False,
                        "method": "tool_roundtrip", "probe_method": method,
                        "reason": "budget_exceeded", "cause": "credits_exhausted",
                        "attempts": tried, **served}
            if status in (400, 422):
                # LiteLLM itself emits this when it has no healthy deployment
                # for the requested model (a router-state block condition), not
                # because the model cannot call tools. It must not be recorded
                # as a verified tool denial -- that would wrongly strip the
                # group from tool-bearing tiers. Treat it as unproven so the
                # deployment stays measurable and is never a deletion target.
                message = error_message(first.get("error_body") or "")
                if LITELLM_BLOCK_CONDITION in message:
                    unknown = {"status": "unknown", "verified": False,
                               "method": "tool_roundtrip",
                               "probe_method": method,
                               "reason": "litellm_block_condition",
                               "cause": "no_healthy_deployment", **served}
                    # The gateway answers every method the same way.
                    break
                # The upstream rejected the model id itself, not the tools
                # field: the route is gone, the same withdrawal a 404 states.
                # It stays unknown (never a capability denial) and carries the
                # cause the removal pass confirms before deleting.
                if (
                    not _request_shape_rejection(first.get("error_body"))
                    and _is_model_gone_body(first.get("error_body"))
                ):
                    unknown = {"status": "unknown", "verified": False,
                               "method": "tool_roundtrip",
                               "probe_method": method,
                               "reason": f"http_{status}",
                               "cause": "model_not_found", **served}
                    break
                # This method's shape was refused. Another method may still be
                # accepted, so keep the rejection as the verdict of last resort.
                if _request_shape_rejection(first.get("error_body")):
                    unknown = {"status": "unknown", "verified": False,
                               "method": "tool_roundtrip",
                               "probe_method": method,
                               "reason": "request_shape_incompatible",
                               "cause": "client_parameter_incompatible",
                               **served}
                    continue
                rejected = {"status": "unsupported", "verified": True,
                            "method": "tool_roundtrip", "probe_method": method,
                            "reason": f"http_{status}", **served}
                continue
            unknown = {"status": "unknown", "verified": False,
                       "method": "tool_roundtrip", "probe_method": method,
                       "reason": f"http_{status}",
                       "cause": failure_cause(status, first.get("error_body")),
                       **served}
            # An outage is not specific to the method; more attempts only
            # multiply the failure.
            break
        choices = first.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return {"status": "unknown", "verified": False,
                    "method": "tool_roundtrip", "probe_method": method,
                    "reason": "malformed_response", "attempts": tried + [method],
                    **served}
        message = choices[0].get("message")
        if not isinstance(message, dict):
            return {"status": "unknown", "verified": False,
                    "method": "tool_roundtrip", "probe_method": method,
                    "reason": "malformed_response", "attempts": tried + [method],
                    **served}
        calls = message.get("tool_calls") or []
        if not isinstance(calls, list):
            return {"status": "unknown", "verified": False,
                    "method": "tool_roundtrip", "probe_method": method,
                    "reason": "malformed_response", "attempts": tried + [method],
                    **served}
        if not calls:
            # A prose answer is not a pass, but it is not a denial either: the
            # adapter accepted the tools field. Try a stronger method.
            tried.append(method)
            unknown = _better_unknown(unknown, {
                "status": "unknown", "verified": False,
                "method": "tool_roundtrip", "probe_method": method,
                "reason": "no_tool_call", "cause": "behaviour_unproven",
                **served})
            continue
        call = calls[0]
        function = call.get("function") if isinstance(call, dict) else None
        if not isinstance(function, dict):
            return {"status": "unknown", "verified": False,
                    "method": "tool_roundtrip", "probe_method": method,
                    "reason": "malformed_response", "attempts": tried + [method],
                    **served}
        if function.get("name") != TOOL_PROBE_NAME:
            tried.append(method)
            unknown = _better_unknown(unknown, {
                "status": "unknown", "verified": False,
                "method": "tool_roundtrip", "probe_method": method,
                "reason": "wrong_function", "cause": "behaviour_unproven",
                **served})
            continue
        try:
            arguments = json.loads(function.get("arguments") or "")
        except (TypeError, ValueError):
            arguments = None
        if not isinstance(arguments, dict) or arguments.get("nonce") != nonce:
            tried.append(method)
            unknown = _better_unknown(unknown, {
                "status": "unknown", "verified": False,
                "method": "tool_roundtrip", "probe_method": method,
                "reason": "bad_arguments", "cause": "behaviour_unproven",
                **served})
            continue
        call_id = call.get("id")
        if not call_id:
            tried.append(method)
            unknown = _better_unknown(unknown, {
                "status": "unknown", "verified": False,
                "method": "tool_roundtrip", "probe_method": method,
                "reason": "missing_call_id", "cause": "behaviour_unproven",
                **served})
            continue

        result = {"status": "supported", "verified": True,
                  "method": "tool_roundtrip", "probe_method": method,
                  "reason": "ok", "attempts": tried + [method], **served}
        if specialist:
            result["roundtrip"] = False
            result["reason"] = "tool_specialist"
            return result
        second, second_headers = _post_with_headers(
            client, "/v1/chat/completions",
            {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": f"Call {TOOL_PROBE_NAME} with nonce {nonce}.",
                    },
                    message,
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": json.dumps({"nonce": nonce, "ok": True}),
                    },
                ],
                "tools": [TOOL_PROBE],
                "cache": dict(NO_CACHE),
            },
            timeout=PROBE_TIMEOUT,
        )
        if not isinstance(second, dict):
            # Preserve serving identity so a pinned follow-up mismatch still
            # fails closed even when its body is not an object.
            second = {}
            second_headers = second_headers if isinstance(second_headers, dict) else {}
        result.setdefault("final_served",
                          second_headers.get("x-litellm-model-id"))
        sstatus = second.get("error_status")
        # A mismatched follow-up is evidence about a different deployment, so
        # it cannot confirm this pin. A missing serving ID never does that:
        # the first turn already verified, and serving_id_missing records the
        # gap beside the follow-up's own outcome.
        if expected_deployment is not None and result["final_served"] \
                and result["final_served"] != expected_deployment:
            return {"status": "unknown", "verified": False,
                    "reason": "deployment_mismatch",
                    "attempts": tried + [method]}
        if expected_deployment is not None and not result["final_served"]:
            result["serving_id_missing"] = True
        if sstatus is not None:
            result["roundtrip"] = False
            result["followup"] = failure_cause(sstatus, second.get("error_body"))
            return result
        schoices = second.get("choices")
        if not isinstance(schoices, list) or not schoices or not isinstance(schoices[0], dict):
            result["roundtrip"] = False
            result["followup"] = "malformed_final"
            return result
        fmessage = schoices[0].get("message")
        final = fmessage.get("content") if isinstance(fmessage, dict) else None
        if not isinstance(final, str) or not final.strip():
            result["roundtrip"] = False
            result["followup"] = "empty_final_answer"
            return result
        result["roundtrip"] = True
        return result

    if unknown is not None:
        unknown["attempts"] = tried
        return unknown
    if rejected is not None:
        rejected["attempts"] = tried
        return rejected
    return {"status": "unknown", "verified": False,
            "method": "tool_roundtrip", "reason": "no_probe_method",
            "cause": "behaviour_unproven", "attempts": tried}


def probe(client: ProbeWriter, model: str):
    """One-token round trip that must be served by ``model`` itself.

    Returns ``(ok, reason)``. Any error (429/5xx/timeout), or a 200 answered by a
    fallback, means the model cannot serve this run, so it drops out of the
    candidates. Nothing is written to the catalogue, so the next run re-admits
    the model as soon as it answers again.
    """
    ok, reason, _ = probe_with_usage(client, model)
    return ok, reason
