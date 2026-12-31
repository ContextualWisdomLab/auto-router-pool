"""Versioned output/tool contracts and deployment-level capability evidence.

A tier's output is a contract, not a property of a model name. A deployment is
eligible for a tier only when the *exact operation* the tier routes to proves
the required output family and, when the tier needs tools, proves a tool
round-trip on that deployment. The contract version travels with the tier map,
so a coefficient can always be traced to the table it came from.

Evidence is deliberately deployment-scoped. A group may hold a chat deployment
and a video deployment under one name, and LiteLLM may pick either; a group is
compatible only when every unblocked deployment the runtime can choose is
compatible. ``model_info.supported_endpoints`` and ``mode`` are informational
in the pinned engine (v1.109.0 only enforces them for chat when
``enforce_supported_endpoints`` is set), and ``supports_function_calling`` is a
model-level helper claim, so neither is accepted as proof of a deployment's
tool support. The verified record is ``model_info.tool_calling``::

    {"tool_calling": {"status": "supported", "verified": true,
                      "method": "tool_roundtrip", "checked_at": "..."}}

An advertised claim without that record is weaker evidence, not verified proof:
when the deployment is unverified and its model card affirmatively advertises
function calling -- or a public model directory records a positive claim in
``model_info.tool_calling_advertised`` (:mod:`tool_claims`) -- the claim is
retained for audit receipts but cannot satisfy a tool-required tier. A verified
``unsupported`` result always wins, and a deployment with neither a verified
record nor an affirmative claim stays ``unknown`` and is excluded.

Reference (checked 2026-12-06, context for the current pinned engine):

* LiteLLM Model Management -- ``supported_endpoints``/``mode`` are informational
  by default; ``enforce_supported_endpoints`` (v1.109.0) only filters chat.
  https://docs.litellm.ai/docs/proxy/model_management
* LiteLLM Function Calling -- ``supports_function_calling`` is a model lookup.
  https://docs.litellm.ai/docs/completion/function_call
* LiteLLM Responses API tool loop -- the tool result is returned under the same
  ``call_id`` as the ``function_call``.
  https://docs.litellm.ai/docs/providers/openai/responses_api
"""

from __future__ import annotations

from .capabilities import CHAT, EMBEDDINGS, IMAGES, VIDEOS

CONTRACT_VERSION = 3

TEXT = "text"
IMAGE = "image"
VIDEO = "video"
EMBEDDING = "embedding"

OP_OUTPUT = {
    CHAT: TEXT,
    EMBEDDINGS: EMBEDDING,
    IMAGES: IMAGE,
    VIDEOS: VIDEO,
}

# Image operations a deployment may name beside chat. On such a deployment an
# ``image`` request parameter can be the generation or edit input, so it is no
# evidence that chat accepts an image.
IMAGE_ENDPOINTS = frozenset({IMAGES, "/v1/images/edits", "/v1/images/variations"})
# Image operation modes in the pinned engine's price map. ``image_edit`` is not
# in ``MODE_ENDPOINTS`` on purpose: an edit model cannot serve the generation
# operation, but its mode still names an image operation.
IMAGE_MODES = frozenset({"image_generation", "image", "image_edit"})

MODE_ENDPOINTS = {
    "chat": CHAT,
    "embedding": EMBEDDINGS,
    "embeddings": EMBEDDINGS,
    "image_generation": IMAGES,
    "image": IMAGES,
    "video_generation": VIDEOS,
    "video": VIDEOS,
}

TOOLS_REQUIRED = "required"
TOOLS_NOT_REQUIRED = "not_required"

SUPPORTED = "supported"
UNSUPPORTED = "unsupported"
UNKNOWN = "unknown"
# A model card that affirmatively advertises function calling is weaker
# evidence than a deployment round-trip: it says the model can, not that this
# adapter and version did. It is accepted only when no verified record exists,
# and a verified ``unsupported`` result still wins.
ADVERTISED = "advertised"


def text(tools: bool = False, operation: str = CHAT,
         version: int = CONTRACT_VERSION, reasoning: bool = False,
         vision: bool = False, input: str | None = None) -> dict:
    """A text-output contract with optional capability requirements."""
    return {
        "version": version,
        "operation": operation,
        "output": TEXT,
        "forbidden": (IMAGE, VIDEO, EMBEDDING),
        "tools": TOOLS_REQUIRED if tools else TOOLS_NOT_REQUIRED,
        "vision": vision,
        "reasoning": reasoning,
        "input": input,
    }


def media(family: str, operation: str, version: int = CONTRACT_VERSION) -> dict:
    """A generator contract: the request must return that media family."""
    return {
        "version": version,
        "operation": operation,
        "output": family,
        "forbidden": tuple(
            name for name in (TEXT, IMAGE, VIDEO, EMBEDDING) if name != family
        ),
        "tools": TOOLS_NOT_REQUIRED,
    }


def compatible_contract(contract: dict | None) -> bool:
    """Whether a contract names one operation and one output family."""
    return (
        isinstance(contract, dict)
        and contract.get("operation") in OP_OUTPUT
        and contract.get("output") in OP_OUTPUT.values()
        and contract.get("tools") in (TOOLS_REQUIRED, TOOLS_NOT_REQUIRED)
        and isinstance(contract.get("reasoning", False), bool)
        and contract.get("input") in (None, IMAGE)
    )


def _endpoints(info: dict) -> list[str]:
    """Operations this deployment names, from an explicit list or its mode."""
    stated = info.get("supported_endpoints")
    if isinstance(stated, list):
        found = [str(item) for item in stated if str(item) in OP_OUTPUT]
        if found:
            return found
    mode = str(info.get("mode") or "").strip().lower()
    operation = MODE_ENDPOINTS.get(mode)
    if operation:
        return [operation]
    # A row with no mode and no endpoint list may still declare what it emits.
    # Text wins because a chat operation is the one a complexity router routes;
    # a mixed set is flagged as conflicting by ``deployment``.
    modalities = _modalities(info)
    if "text" in modalities:
        return [CHAT]
    for family, endpoint in (
        ("image", IMAGES), ("video", VIDEOS), ("embedding", EMBEDDINGS)
    ):
        if family in modalities:
            return [endpoint]
    return []


def _modalities(info: dict) -> set[str]:
    """Collect normalized output modalities from either supported registry field."""
    values = []
    for key in ("output_modalities", "supported_output_modalities"):
        stated = info.get(key)
        if isinstance(stated, str):
            values.append(stated)
        elif isinstance(stated, (list, tuple, set)):
            values.extend(str(item) for item in stated if item)
    return {value.strip().lower() for value in values}


def _input_status(info: dict) -> str:
    """Image-input support: declared vision evidence plus a chat endpoint.

    An explicit ``image`` token in ``input_modalities``,
    ``supported_parameters`` or ``supported_openai_params`` is evidence, and
    so is ``supports_vision is True`` on a chat deployment that names no
    image generation or edit endpoint or mode. The flag is the declaration
    the catalogue and LiteLLM's model map actually publish for these rows;
    no registration path writes the token form, so requiring the token
    alone left every declared-vision deployment ``input_unknown`` and the
    vision tier unpublished (#276). An explicit ``supports_vision is
    False`` or a declared input modality list without ``image`` outranks
    the flag and any parameter token. Endpoint mismatch is unsupported; a
    chat endpoint with no declaration at all is unknown.
    """
    operations = _endpoints(info)
    if CHAT not in operations:
        return UNSUPPORTED

    def tokens(key: str) -> set[str]:
        stated = info.get(key)
        if isinstance(stated, str):
            return {stated.strip().lower()} if stated.strip() else set()
        if isinstance(stated, (list, tuple, set)):
            return {str(item).strip().lower() for item in stated if item}
        return set()

    if info.get("supports_vision") is False:
        return UNSUPPORTED
    declared_inputs = tokens("input_modalities")
    if declared_inputs and "image" not in declared_inputs:
        return UNSUPPORTED
    if "image" in declared_inputs:
        return SUPPORTED
    if info.get("supports_vision") is True:
        if (
            IMAGES in operations
            or IMAGE_ENDPOINTS & tokens("supported_endpoints")
            or str(info.get("mode") or "").strip().lower() in IMAGE_MODES
        ):
            return UNSUPPORTED
        return SUPPORTED
    # A bare ``image`` in supported_parameters is secondary evidence only:
    # on a deployment that also serves image generation or edit, the same
    # token names that operation's input, not a vision input. Mirror
    # ``supports_vision`` so the two verdicts cannot disagree.
    if (
        IMAGES in operations
        or IMAGE_ENDPOINTS & tokens("supported_endpoints")
        or str(info.get("mode") or "").strip().lower() in IMAGE_MODES
    ):
        return UNKNOWN
    if "image" in tokens("supported_parameters") | tokens(
        "supported_openai_params"
    ):
        return SUPPORTED
    return UNKNOWN


def tool_status(info: dict) -> str:
    """Verified tool-calling status of one deployment.

    Only a record that explicitly says it was verified counts. An advertised
    ``supports_function_calling`` flag or a third-party directory claim is a
    claim about the model, not a measurement of this adapter and version, so it
    never becomes ``supported`` on its own.
    """
    record = info.get("tool_calling")
    if isinstance(record, dict):
        status = str(record.get("status") or "").strip().lower()
        if status in (SUPPORTED, UNSUPPORTED) and record.get("verified") is True:
            return status
    return UNKNOWN


def advertised_claim(info: dict) -> dict | None:
    """The third-party directory claim stored on an unverified deployment.

    ``tool_claims`` writes positive claims from public directories into
    ``model_info.tool_calling_advertised``. Only a positive claim counts, and
    it is deliberately not a verified record: a deployment round-trip still
    outranks it, and the sources travel with the claim so a receipt can name
    the weaker evidence that admitted the member.
    """
    record = info.get("tool_calling_advertised")
    if isinstance(record, dict) and record.get("verified") is not True:
        if str(record.get("status") or "").strip().lower() == SUPPORTED:
            return record
    return None


def supports_vision(info: dict) -> bool:
    """Whether deployment metadata declares image/vision input support.

    ``supports_vision is True`` or ``image`` in ``input_modalities`` is direct
    evidence. An ``image`` token in ``supported_parameters`` or
    ``supported_openai_params`` is secondary evidence of chat image input only:
    it counts when the flag is not explicitly ``False``, no input modality is
    declared, the deployment serves chat, and it names no image generation or
    edit endpoint or mode, where the same token can be that operation's input
    rather than a vision input.
    """
    def tokens(key: str) -> set[str]:
        """Normalised lower-cased items from one metadata field.

        A scalar string is one token, the same reading ``_input_status``
        gives it: ``input_modalities: "image"`` is explicit image-input
        evidence, not a missing field.
        """
        values = info.get(key)
        if isinstance(values, str):
            return {values.strip().lower()} if values.strip() else set()
        if not isinstance(values, (list, tuple, set)):
            return set()
        return {str(item).strip().lower() for item in values if item}

    flag = info.get("supports_vision")
    if flag is True or IMAGE in tokens("input_modalities"):
        return True
    operations = _endpoints(info)
    if (
        flag is False
        or info.get("input_modalities")
        or CHAT not in operations
        or IMAGES in operations
        or IMAGE_ENDPOINTS & tokens("supported_endpoints")
        or str(info.get("mode") or "").strip().lower() in IMAGE_MODES
    ):
        return False
    return IMAGE in tokens("supported_parameters") | tokens("supported_openai_params")


def deployment(row: dict) -> dict:
    """Output and tool evidence for one registered deployment row.

    ``operations`` maps each operation the row names to the output family it
    promises there. A chat row whose output modalities mix text with another
    family is recorded as conflicting: the operation cannot guarantee which
    family the caller receives, so it is not a text deployment for that
    contract.
    """
    info = row.get("model_info") or {}
    identifier = info.get("id") or row.get("model_name") or "?"
    blocked = bool(info.get("blocked"))
    operations: dict[str, dict] = {}
    modalities = _modalities(info)
    for operation in _endpoints(info):
        family = OP_OUTPUT[operation]
        conflict = False
        if operation == CHAT and modalities:
            claimed = modalities & {TEXT, IMAGE, VIDEO, EMBEDDING}
            if claimed and TEXT not in claimed:
                family = sorted(claimed)[0]
            elif TEXT in claimed and len(claimed) > 1:
                conflict = True
        operations[operation] = {"output": family, "conflict": conflict}
    tools = tool_status(info)
    reasoning = info.get("supports_reasoning")
    if type(reasoning) is bool:
        reasoning_status = SUPPORTED if reasoning else UNSUPPORTED
        reasoning_source = info.get("supports_reasoning_source")
    elif info.get("reasoning_effort_levels"):
        reasoning_status = SUPPORTED
        reasoning_source = info.get("reasoning_effort_levels_source")
    else:
        reasoning_status = UNKNOWN
        reasoning_source = None
    advertised = info.get("supports_function_calling")
    claim = advertised_claim(info)
    params = row.get("litellm_params") or {}
    return {
        "deployment": identifier,
        "blocked": blocked,
        # A complexity router is not a configured model the gateway accepts
        # as another router's tier member: the write is rejected with
        # HTTP 400 ("must be a configured model") and the whole batch rolls
        # back. The route identity, not the group label, decides.
        "router": str(params.get("model") or "").startswith("auto_router/"),
        "vision": supports_vision(info),
        "operations": operations,
        "tools": tools,
        "reasoning": reasoning_status,
        "reasoning_source": reasoning_source,
        "advertised_tools": advertised,
        # The directory claim, when one exists, so the tier receipt and the
        # audit can say which weaker evidence admitted the member.
        "tool_claim": (
            {
                "sources": sorted(claim.get("sources") or []) or [
                    str(claim.get("source") or "third_party")
                ],
                "matched": claim.get("matched") or {},
                "checked_at": claim.get("checked_at"),
            }
            if claim is not None else None
        ),
        "tool_evidence": (
            SUPPORTED if tools == SUPPORTED
            else UNSUPPORTED if tools == UNSUPPORTED
            else ADVERTISED if advertised is True or claim is not None
            else UNKNOWN
        ),
        "input": _input_status(info),
    }


def inventory(rows: list[dict]) -> dict[str, dict]:
    """``{model_group: {"deployments": [...]}}`` for every registered group.

    Every row is kept, including blocked and duplicate rows, because a group's
    contract is only as strong as the weakest deployment the runtime can still
    choose. Blocked rows are marked and skipped by ``verdict`` instead of
    deleted, so the inventory denominator stays auditable.
    """
    groups: dict[str, dict] = {}
    for row in rows or ():
        name = row.get("model_name")
        if not name:
            continue
        groups.setdefault(name, {"group": name, "deployments": []})[
            "deployments"
        ].append(deployment(row))
    return groups


def verdict(contract: dict | None, evidence: dict | None) -> list[str] | None:
    """Exclusion reasons for one group, or ``None`` when no contract applies.

    An empty list is admissible. Each reason names the deployment and the
    dimension that failed, so a rejected candidate keeps the evidence of why it
    disappeared instead of being silently pruned.
    """
    if contract is None:
        return None
    if evidence is None:
        # An active contract with no inventory entry is a missing measurement,
        # not a free pass: the group was never audited, so the program cannot
        # claim it satisfies the tier. Callers that have no inventory at all
        # skip the check before reaching here (``tiers._admits`` and friends),
        # so this only rejects a model absent from an inventory that exists.
        return ["no_deployment_evidence"]
    if not compatible_contract(contract):
        return ["contract_invalid"]
    if isinstance(evidence, list):
        deployments = evidence
    else:
        deployments = evidence.get("deployments") or []
    live = [item for item in deployments if not item.get("blocked")]
    if not live:
        return ["no_deployment_evidence"]
    reasons: list[str] = []
    for item in live:
        identifier = item.get("deployment") or "?"
        declared = (item.get("operations") or {}).get(contract["operation"])
        if declared is None:
            if item.get("operations"):
                # The deployment names other operations, so it provably cannot
                # serve this one -- a stronger fact than "not measured yet".
                reasons.append(f"output_mismatch:{identifier}:operation_unsupported")
            else:
                reasons.append(f"output_unverified:{identifier}")
        elif declared.get("conflict") or declared.get("output") != contract["output"]:
            reasons.append(
                "output_mismatch:%s:%s" % (identifier, declared.get("output"))
            )
        if contract.get("vision") and not item.get("vision"):
            reasons.append(f"vision_unsupported:{identifier}")
        if contract.get("reasoning") is True and item.get("reasoning") != SUPPORTED:
            reasons.append(
                "reasoning_%s:%s" % (item.get("reasoning") or UNKNOWN, identifier),
            )
        if contract.get("input") == IMAGE or contract.get("vision") is True:
            # A vision tier routes image input, so declared image-input
            # evidence is required (``_input_status``): a missing declaration
            # is unknown, not a pass, and an explicit no-vision declaration
            # is unsupported even beside an image parameter token.
            item_input = item.get("input")
            if item_input == UNSUPPORTED:
                reasons.append(f"input_unsupported:{identifier}")
            elif item_input != SUPPORTED:
                reasons.append(f"input_unknown:{identifier}")
        if (
            contract["tools"] == TOOLS_REQUIRED
            and item.get("tools") != SUPPORTED
        ):
            # Tool-required contracts accept only a verified round-trip. A
            # model-card claim is retained as evidence, but cannot satisfy the
            # operational routing contract without a successful probe.
            reasons.append(f"tools_{item.get('tools') or UNKNOWN}:{identifier}")
    return reasons


def group_reasoning_evidence(entry: dict | None) -> float | None:
    """Group reasoning capability, only when every live deployment has it."""
    deployments = (
        entry if isinstance(entry, list)
        else (entry or {}).get("deployments") or []
    )
    live = [item for item in deployments if not item.get("blocked")]
    if not live:
        return None
    states = [item.get("reasoning") for item in live]
    if all(state == SUPPORTED for state in states):
        return 1.0
    if all(state == UNSUPPORTED for state in states):
        return 0.0
    return None


def group_tool_evidence(entry: dict | None) -> str:
    """The weakest tool evidence behind a group's unblocked deployments.

    ``supported`` means every live deployment proved a round-trip; ``advertised``
    means at least one was admitted on its model card alone. A caller can use
    this to say which admitted members rest on the weaker evidence.
    """
    deployments = (
        entry if isinstance(entry, list)
        else (entry or {}).get("deployments") or []
    )
    live = [item for item in deployments if not item.get("blocked")]
    if not live:
        return UNKNOWN
    kinds = [item.get("tool_evidence") for item in live]
    if any(kind == UNSUPPORTED for kind in kinds):
        return UNSUPPORTED
    if any(kind == UNKNOWN for kind in kinds):
        return UNKNOWN
    if any(kind == ADVERTISED for kind in kinds):
        return ADVERTISED
    return SUPPORTED


def admitted(contract: dict | None, evidence: dict | None) -> bool:
    """Whether the program may select this group for the contract."""
    return not verdict(contract, evidence)
