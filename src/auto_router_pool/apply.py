"""Diff, validate, patch, verify and roll back router configuration."""
from __future__ import annotations

import concurrent.futures
import copy
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from .capabilities import EFFORT_FLAGS
from .catalog import is_anthropic_provider, strip_routing_suffix
from .limits import is_router, router_names as discover_router_names
from .pool import CHAT_MODES, decision_classifier, feasible_output_cap, row_kind
from . import contracts, policy
from .tiers import (
    MIN_TIER_DEFINITIONS, ROUTERS, T_IMAGE, T_VIDEO, build, contract_errors,
    policies, publishable, tier_contract,
)

CLASSIFIER_TIMEOUT_MS = 30_000
# Output ceiling published with the LLM classifier. Reasoning classifiers
# spend this budget thinking before the verdict; unset, the deployment
# default applies and a schema-shaped call can end empty. The rubric probe
# mirrors this ceiling (client.CLASSIFIER_MAX_OUTPUT_TOKENS).
CLASSIFIER_MAX_OUTPUT_TOKENS = 1024
DECISION_CLASSIFIER = "oss_classifier"
# A decision model answers in one forward pass, but it may be cold or hosted far
# away; the LLM judge's 30s floor is the right order of magnitude for both.
DECISION_CLASSIFIER_TIMEOUT_MS = 30_000
# How much of the conversation the classifier may read before it picks a
# tier. Three messages and 8,000 characters truncate the task definition
# out of tool-result continuations, so a short "continue" after a long
# investigation classifies on its own length. Twelve messages and 32,000
# characters keep the defining instruction and the latest evidence in
# view; the classifier is the cheapest sufficient model, so the input
# cost of reading them is bounded by its price, not the tier model's.
CLASSIFIER_CONTEXT_WINDOW_SIZE = 12
CLASSIFIER_CONTEXT_BUDGET_CHARS = 32_000


def _refuse(refused, router: str, reason: str, **fields) -> None:
    """Record a refused router in either a dict or list, depending on the caller.

    The CLI passes a dict keyed by router; older callers and tests pass a list
    of ``{"router", "reason", ...}`` entries. Both shapes are accepted.
    """
    entry = {"router": router, "reason": reason, **fields}
    if isinstance(refused, dict):
        refused[router] = {k: v for k, v in entry.items() if k != "router"}
    else:
        refused.append(entry)


def _canonical_entries(entries: list[tuple[str, str | None]]) -> list[tuple[str, str | None]] | None:
    """Mirror build's first spelling, rejecting distinct explicit solved efforts.

    An absent effort is not a second solved rung. Keep the first entry's
    serialized value, but check all explicit efforts, even after a bare entry.
    """
    published: dict[str, str | None] = {}
    solved: dict[str, str] = {}
    for model, effort in entries:
        public = strip_routing_suffix(model)
        if not public:
            continue
        if effort and solved.setdefault(public, effort) != effort:
            return None
        published.setdefault(public, effort or None)
    return list(published.items())


def _deployment_efforts(info: dict) -> set[str] | None:
    """Effort rungs one deployment declares, or ``None`` when it declares none.

    An explicit declaration that names no effort at all is different from no
    declaration: it means the provider does not accept reasoning_effort on
    this deployment, so every solved rung is unsafe for it.
    """
    if info.get("supports_reasoning") is False:
        return set()
    params = info.get("supported_openai_params")
    claimed = (
        isinstance(params, list) and params
        and "reasoning_effort" in {str(item) for item in params}
    )
    if isinstance(params, list) and params and not claimed:
        return set()
    levels = info.get("reasoning_effort_levels")
    if isinstance(levels, list):
        # An explicit empty list is measured negative evidence, not absence.
        rungs = {
            str(level) for level in levels if isinstance(level, str) and level
        }
        if not rungs:
            return set()
        # A non-empty ladder is one deployment's evidence, not the whole
        # truth about it: a positive per-rung flag proves a rung the ladder
        # omitted just as it does in the no-ladder branch below. Unioning
        # before the group intersection keeps a rung every deployment
        # actually proved from being dropped because one ladder omitted it.
        rungs |= {
            rung for rung, flag in EFFORT_FLAGS.items() if info.get(flag) is True
        }
        return rungs
    # A deployment that actively claims the parameter but proves no rung must
    # not be treated as unconstrained: no effort is proven safe for it, so it
    # must not be sent ``reasoning_effort`` at all. Azure, for example,
    # rejects the parameter outright for some DeepSeek-V4 deployments. A
    # positive per-rung capability flag is measured evidence even without a
    # catalogue ladder: ``supports_low_reasoning_effort`` proves ``low`` the
    # same way the group pass below reads it. A deployment with no claim at
    # all stays unconstrained (unmeasured), so a sibling's ladder still
    # defines the group.
    if claimed:
        proven = {
            rung for rung, flag in EFFORT_FLAGS.items() if info.get(flag) is True
        }
        if proven:
            return proven
        return set()
    return None


def effort_supports(rows: list[dict]) -> dict[str, set[str] | None]:
    """Effort rungs every deployment of each model group supports.

    A model that only accepts low/high/max must not be sent the tier's medium
    or xhigh effort, and a group whose deployments declare minimal..max must
    not be sent ``none``: support is the intersection across the whole
    group, blocked deployments included, because a blocked deployment is
    only cooling down and the request it later serves carries the same
    published effort. A per-rung ``supports_*_reasoning_effort=False`` flag
    on any deployment vetoes that rung; the flag set on every deployment
    proves a rung a catalogue ladder omitted. Deployments without the
    metadata are left unconstrained, so a catalogue that does not declare a
    ladder keeps its previous behaviour.
    """
    groups: dict[str, list[dict]] = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("model_name"), str):
            continue
        groups.setdefault(row["model_name"], []).append(row.get("model_info") or {})
    found: dict[str, set[str] | None] = {}
    for name, infos in groups.items():
        declared: set[str] | None = None
        for info in infos:
            values = _deployment_efforts(info)
            if values is not None:
                declared = values if declared is None else declared & values
        if declared is None:
            continue
        for rung, flag in EFFORT_FLAGS.items():
            if any(info.get(flag) is False for info in infos):
                declared.discard(rung)
            elif declared and all(info.get(flag) is True for info in infos):
                declared.add(rung)
        found[name] = declared
    return found


def _live_model_infos(rows: list[dict], model: str) -> list[dict]:
    """Return ``model_info`` dicts for all live (unblocked) deployments of ``model``."""
    if not model:
        return []
    return [
        (row.get("model_info") or {})
        for row in rows
        if isinstance(row, dict)
        and row.get("model_name") == model
        and not (row.get("model_info") or {}).get("blocked")
    ]


def _declared_effort_levels(infos: list[dict]) -> set[str] | None:
    """Intersection of declared ``reasoning_effort_levels`` across ``infos``, or ``None``."""
    declared: set[str] | None = None
    for info in infos:
        levels = info.get("reasoning_effort_levels")
        if isinstance(levels, list):
            values = {str(level) for level in levels if isinstance(level, str) and level}
            declared = values if declared is None else declared & values
    return declared


def _rejects_reasoning_effort(rows: list[dict], model: str) -> bool:
    """True when a live deployment of ``model`` explicitly rejects ``reasoning_effort``."""
    for info in _live_model_infos(rows, model):
        if info.get("supports_reasoning") is False:
            return True
        levels = info.get("reasoning_effort_levels")
        if isinstance(levels, list) and not levels:
            return True
        params = info.get("supported_openai_params")
        if isinstance(params, list) and params and "reasoning_effort" not in {
            str(item) for item in params
        }:
            return True
    return False


def _forbids_reasoning_effort_value(rows: list[dict], model: str, value) -> bool:
    """True when ``value`` is not proven supported by every deployment."""
    if not isinstance(value, str) or not value:
        return False
    if _rejects_reasoning_effort(rows, model):
        return True
    supported = effort_supports(rows).get(model)
    if supported is not None:
        return value not in supported
    infos = [
        (row.get("model_info") or {})
        for row in rows
        if isinstance(row, dict) and row.get("model_name") == model
    ]
    if not infos:
        return False
    flag = EFFORT_FLAGS.get(value)
    if flag and any(info.get(flag) is False for info in infos):
        return True
    # With no declared ladder, ``none``/``minimal`` are only safe when every
    # deployment explicitly proves them; absence of a declaration is not
    # proof, and a stale assumed ``none`` must be stripped.
    if value in ("none", "minimal"):
        return not all(info.get(flag) is True for info in infos)
    return False


def classifier_reasoning_effort(rows: list[dict], model: str) -> str | None:
    """Lowest proven reasoning effort for an LLM classifier model, or ``None``.

    Reasoning-capable classifiers can spend their entire short classification
    token budget in reasoning tokens and emit an empty answer unless reasoning
    is explicitly turned down, so the classifier is pinned to the cheapest
    rung every deployment of the group proves it accepts: ``none`` where the
    group declares or explicitly flags it, otherwise the adjacent ``minimal``
    rung. ``none`` is never inferred from a ladder that starts at
    ``minimal`` -- Anthropic deployments accept ``minimal`` and reject
    ``none`` -- and never from a missing declaration. When neither rung is
    proven, ``None`` omits the parameter and the deployment's own default
    applies, rather than publishing an effort it may reject.
    """
    supported = effort_supports(rows).get(model)
    if supported is not None:
        for rung in ("none", "minimal"):
            if rung in supported:
                return rung
        return None
    infos = [
        (row.get("model_info") or {})
        for row in rows
        if isinstance(row, dict) and row.get("model_name") == model
    ]
    if not infos or _rejects_reasoning_effort(rows, model):
        return None
    if not any(info.get("supports_reasoning") is True for info in infos):
        return None
    for rung in ("none", "minimal"):
        flag = EFFORT_FLAGS[rung]
        if all(info.get(flag) is True for info in infos):
            return rung
    return None


def classifier_shape(config: dict) -> tuple[str, str]:
    """``(kind, model)`` for whichever classifier form the config uses.

    A decision model classifies on its own endpoint (``oss_classifier`` plus a
    deployment name); anything else is the chat-completion judge that
    ``classifier_llm_config`` configures.
    """
    if str(config.get("classifier_type")) == DECISION_CLASSIFIER:
        deployment = (config.get("opensource_classifier_config") or {}).get(
            "deployment_name"
        )
        return DECISION_CLASSIFIER, deployment or ""
    return "llm", (config.get("classifier_llm_config") or {}).get("model") or ""


def _classifier_vision(rows, model: str, vision_published: bool) -> dict | None:
    """Classifier image settings for a router publishing a vision tier.

    The classifier only receives images when one of its live deployments
    declares vision; sending image parts to a text-only judge would fail
    every classification, not just image requests. A text-only classifier
    keeps its current settings and modality routing carries the image
    request to the vision tier (#276).
    """
    if not vision_published:
        return None
    if any(
        contracts.supports_vision(info)
        for info in _live_model_infos(rows, model)
    ):
        return {"enabled": True, "max_images": 10}
    return None


def _classifier_vision_changed(rows, model: str, current: dict,
                               vision_published: bool) -> bool:
    desired = _classifier_vision(rows, model, vision_published)
    return desired is not None and current.get("vision") != desired


def _classifier_spec(classifier) -> dict | None:
    """Accept a bare model name (an LLM judge) or an explicit ``{type, model}``."""
    if not classifier:
        return None
    if isinstance(classifier, dict):
        spec = {
            "type": classifier.get("type") or "llm",
            "model": classifier.get("model") or "",
        }
        if "effort" in classifier:
            # The rung a live rubric probe proved, which may differ from
            # the derived guess; publication must use the proven rung.
            spec["effort"] = classifier.get("effort")
        return spec
    return {"type": "llm", "model": classifier}


def _blocked(rows: list[dict], name: str) -> bool:
    """No deployment of this group can answer."""
    group = [row for row in rows if row["model_name"] == name]
    return not group or all(
        (row.get("model_info") or {}).get("blocked") for row in group
    )


def _member_capacities(rows: list[dict], tiers: dict):
    """Per-member (input, feasible output) windows for tier members.

    Returns None when a member declares no input window: an undeclared
    window is unknown, so no safe floor can be proven. The output side is
    None per member when undeclared, and an output declared at or above
    the whole context is replaced by its feasible cap (ADR 0047).
    """
    inputs: dict[str, int] = {}
    outputs: dict[str, int] = {}
    interactive: set[str] = set()
    for row in rows:
        info = row.get("model_info") or {}
        if info.get("blocked"):
            continue
        name = row["model_name"]
        # An image, video or embedding deployment never receives the routed
        # chat request, so its window cannot bound what the router advertises.
        if info.get("mode") is not None and info.get("mode") not in CHAT_MODES:
            continue
        interactive.add(name)
        value = info.get("max_input_tokens")
        if type(value) is int and value > 0:
            inputs[name] = min(inputs.get(name, value), value)
        output = feasible_output_cap(value, info.get("max_output_tokens"))
        if output is not None:
            outputs[name] = min(outputs.get(name, output), output)
    names = {
        model for models in tiers.values() for model in models
        if model and model in interactive
    }
    if not names or any(name not in inputs for name in names):
        return None
    return names, inputs, outputs


def context_output_cap(rows: list[dict], tiers: dict) -> int | None:
    """Smallest feasible output window among the models a router can select.

    The router must not advertise more output than the weakest solver a tier
    can hand a request to. An undeclared output window is unknown, so no
    safe floor can be proven: return None instead of guessing.
    """
    capacities = _member_capacities(rows, tiers)
    if capacities is None:
        return None
    names, _inputs, outputs = capacities
    if any(name not in outputs for name in names):
        return None
    return min(outputs[name] for name in names)


def context_cap(rows: list[dict], tiers: dict) -> int | None:
    """Advertised input window jointly feasible with the output cap.

    Providers enforce input plus output against one total context, so the
    input and output maxima cannot be advertised independently: a router
    offering 163840 input and 65536 output hands its weakest member a
    request it must reject. The advertised input therefore leaves room
    for the advertised output inside every member total context. When no
    output floor is proven, the input floor stands alone as before.
    """
    capacities = _member_capacities(rows, tiers)
    if capacities is None:
        return None
    names, inputs, _outputs = capacities
    output_cap = context_output_cap(rows, tiers)
    if output_cap is None:
        return min(inputs[name] for name in names)
    feasible = min(inputs[name] - output_cap for name in names)
    return feasible if feasible > 0 else None


def context_drift(rows: list[dict], names=()) -> list[str]:
    """Routers advertising more input than their own configured tiers allow.

    ``--watch`` normally exits on an unchanged catalogue; this keeps a context
    ceiling that drifted from its solvers visible without waiting for one.
    """
    watched = set(names)
    drift = []
    for row in rows:
        if watched and row["model_name"] not in watched:
            continue
        config = (row.get("litellm_params") or {}).get("complexity_router_config") or {}
        tiers = config.get("tiers")
        if not isinstance(tiers, dict) or not tiers:
            continue
        info = row.get("model_info") or {}
        cap = context_cap(rows, tiers)
        out_cap = context_output_cap(rows, tiers)
        if cap is not None and info.get("max_input_tokens") != cap:
            drift.append(row["model_name"])
        elif out_cap is not None and (
            info.get("max_output_tokens") != out_cap
            or info.get("max_tokens") != out_cap
        ):
            drift.append(row["model_name"])
    return drift


def suffix_drift(rows: list[dict], names=()) -> list[str]:
    """Routers still publishing a provider-routing suffix in their tiers.

    ``tiers.build`` strips ``-openrouter``/``-nim`` on every write, but a
    registry written before that rule still names e.g. ``lfm-3-1.7b-openrouter``
    in ``tiers``/``tier_model_configs``. That is drift, not a preference: the
    live map must be rebuilt even when the catalogue fingerprint is unchanged,
    so ``--watch`` cannot sleep through it (ADR 0008).
    """
    watched = set(names)
    drift = []
    for row in rows:
        if watched and row["model_name"] not in watched:
            continue
        config = (row.get("litellm_params") or {}).get("complexity_router_config") or {}
        names_seen = [
            model
            for entries in (config.get("tiers") or {}).values()
            for model in entries or []
            if model
        ]
        names_seen += [
            str(entry.get("model_name") or "")
            for entries in (config.get("tier_model_configs") or {}).values()
            for entry in entries or []
            if isinstance(entry, dict)
        ]
        if config.get("default_model"):
            names_seen.append(str(config["default_model"]))
        if any(strip_routing_suffix(name) != name for name in names_seen):
            drift.append(row["model_name"])
    return drift


def classifier_drift(
    rows: list[dict],
    names=(),
    catalog: dict | None = None,
    *,
    unhealthy_groups=(),
    cooled_ids=(),
    min_rpm: float | None = None,
) -> list[str]:
    """Routers whose classifier is foreign to their own tiers or too impatient.

    A classifier pointing at a model the router no longer selects times out and
    silently disables tiering, so it counts as drift even when the tiers match.
    """
    watched = set(names)
    unhealthy = set(unhealthy_groups or ())
    drift = []
    for row in rows:
        if watched and row["model_name"] not in watched:
            continue
        config = (row.get("litellm_params") or {}).get("complexity_router_config") or {}
        tiers = config.get("tiers")
        if not isinstance(tiers, dict) or not tiers:
            continue
        models = {model for entries in tiers.values() for model in entries if model}
        kind, model = classifier_shape(config)
        if kind == DECISION_CLASSIFIER:
            stale = _blocked(rows, model) or model in unhealthy
        else:
            llm_cfg = config.get("classifier_llm_config") or {}
            desired_effort = classifier_reasoning_effort(rows, model)
            effort_stale = (
                (desired_effort is not None
                 and llm_cfg.get("reasoning_effort") not in ("none", "minimal"))
                or (
                    desired_effort is None
                    and "reasoning_effort" in llm_cfg
                    and _forbids_reasoning_effort_value(
                        rows, model, llm_cfg.get("reasoning_effort")
                    )
                )
            )
            stale = (
                not model
                or _blocked(rows, model)
                or model not in models
                or (llm_cfg.get("timeout_ms") or 0) < CLASSIFIER_TIMEOUT_MS
                or (llm_cfg.get("max_output_tokens") or 0)
                < CLASSIFIER_MAX_OUTPUT_TOKENS
                or (config.get("classifier_context_window_size") or 0)
                < CLASSIFIER_CONTEXT_WINDOW_SIZE
                or (config.get("classifier_context_budget_chars") or 0)
                < CLASSIFIER_CONTEXT_BUDGET_CHARS
                or effort_stale
                # A usable decision model is the cheaper, more direct classifier,
                # so staying on the chat judge is drift too.
                or (
                    decision_classifier(
                        rows, catalog,
                        cooled_ids=cooled_ids,
                        unhealthy_groups=unhealthy,
                        min_rpm=min_rpm,
                    ) not in (None, model)
                )
            )
        if stale:
            drift.append(row["model_name"])
    return drift


# Hard rows of the contract program for a retained incumbent: no live deployment
# (availability = 0) or an output family other than text. An unverified
# measurement (``output_unverified``, ``tools_*``) is a missing coefficient, not
# a violation, and keeps its existing handling.
_HARD_ROWS = ("no_deployment_evidence", "output_mismatch")
_TEXT_KINDS = ("chat", "responses")


def _tier_family(tier: str) -> tuple[str, ...]:
    """The output families a tier's members may answer."""
    if tier == T_IMAGE:
        return ("image",)
    if tier == T_VIDEO:
        return ("video",)
    return _TEXT_KINDS


def _active_kinds(rows: list[dict], name: str, catalog=None) -> set[str]:
    """API families of every deployment the runtime may choose in a group."""
    return {
        row_kind(row, catalog)
        for row in rows
        if row.get("model_name") == name
        and not (row.get("model_info") or {}).get("blocked")
    }


def incumbent_violations(rows: list[dict], inventory: dict, name: str | None,
                         unavailable=(), catalog: dict | None = None) -> list[str]:
    """Hard rows the router's current default breaks (ADR 0002: retain an incumbent
    only if it still satisfies every constraint).

    A specialised registration (audio, image, video, embedding, ...) has no chat
    operation, so it is an output mismatch even though its contract evidence is
    merely unverified; ``pool.row_kind`` reads the same registration and
    modality claims the planner uses, so a media model labelled ``chat`` is
    caught the same way. A group in cooldown or with no live deployment has
    availability 0, which is the same hard row as a block. ``catalog`` provides
    upstream modality evidence for registrations that are stale.
    """
    if not name:
        return ["no_default"]
    reasons = list(contracts.verdict(contracts.text(), inventory.get(name)) or [])
    if name in set(unavailable or ()):
        reasons.append("no_deployment_evidence")
    for row in rows:
        if row.get("model_name") != name or (row.get("model_info") or {}).get("blocked"):
            continue
        kind = row_kind(row, catalog)
        if kind not in _TEXT_KINDS:
            reasons.append(
                "output_mismatch:%s:%s" % ((row.get("model_info") or {}).get("id") or name, kind)
            )
    return [r for r in dict.fromkeys(reasons) if str(r).startswith(_HARD_ROWS)]


def plan(rows: list[dict], routers: dict, default: str | None, classifier=None,
         extras: dict | None = None, refused: list | dict | None = None,
         unavailable=(), retired=(), catalog: dict | None = None):
    """Return the routers whose tiers, contract, context floor or classifier differ.

    ``extras`` carries the classifier contract (tier definitions, examples,
    prompt, fallback) per router. It must be written in the same patch as the
    tiers: LiteLLM refuses a tier map that does not cover every defined tier, so
    writing one without the other is rejected at load time.
    """
    classifier = _classifier_spec(classifier)
    if classifier is not None and not classifier["model"]:
        # No admissible classifier was solved. Writing the empty name would send
        # every request to the default or fallback tier, so the live routers are
        # kept and the reason is reported.
        if refused is not None:
            for name in routers:
                _refuse(refused, name, "classifier_infeasible")
        return []
    supports = effort_supports(rows)
    by_name = {row["model_name"]: row for row in rows}
    inventory = contracts.inventory(rows)
    # LiteLLM picks a deployment inside a group after the router picks the
    # name, so a group mixing chat and video deployments can hand a text turn
    # to a video endpoint. Every tier member and the default is judged
    # deployment by deployment (chat + responses is a text group; one live
    # video sibling is not), and a mismatch refuses the whole plan before any
    # patch -- a group-level label such as ``mixed`` would reject the valid
    # text combination along with the real one.
    changes = []
    for name, tier_map in routers.items():
        row = by_name.get(name)
        if not row:
            continue
        # A map without a text tier is not a plan this writer can publish: the
        # router keeps its last validated text tiers. (Media tiers never reach
        # this point on a chat router -- ``routers()`` withholds them -- but a
        # caller that passes one directly is still refused when nothing else
        # is published.)
        if not publishable(name, tier_map, unavailable):
            if refused is not None:
                _refuse(refused, name, "no_text_tier")
            continue
        # A router is not a configured model the gateway accepts as a tier
        # member: one such member rejects the whole patch with HTTP 400 and
        # rolls every router in the batch back (2026-12-31, the vision fill
        # picked auto itself). Refuse this router here so the rest publish.
        router_members = sorted({
            model for entries in tier_map.values() for model, _effort in entries
            if model in ROUTERS or str(
                ((by_name.get(model) or {}).get("litellm_params") or {}).get("model") or ""
            ).startswith("auto_router/")
        })
        if router_members:
            if refused is not None:
                _refuse(refused, name, "router_tier_member", members=router_members)
            continue
        if not default:
            # The default slot has no admissible solution this run, so the live
            # value is retained -- but only while it still satisfies the hard
            # rows. A default with every deployment blocked (availability 0) or
            # of another output family is not an incumbent; no new assignment
            # is written for the router and the reason is reported.
            current = (row["litellm_params"]["complexity_router_config"]).get(
                "default_model"
            )
            broken = incumbent_violations(
                rows, inventory, current, unavailable, catalog=catalog
            )
            # A retired default is not an incumbent either: retaining it would
            # keep a model no request may reach on the unclassified path.
            broken += [
                "retired:%s" % model for model in sorted({
                    current,
                    row["litellm_params"].get("complexity_router_default_model"),
                } & set(retired or ()))
            ]
            if broken:
                if refused is not None:
                    _refuse(refused, name, "default_violates_hard_rows",
                            default=current, violations=broken)
                continue
        definitions = (extras or {}).get(name, {}).get("tier_definitions")
        if definitions is not None and len(definitions) < policy.current().min_tier_definitions:
            # The engine rejects a custom definition list shorter than this, and
            # a router whose callers all send text must not be padded with a tier
            # that cannot serve them. The live map is kept, and the gap reported.
            if refused is not None:
                _refuse(refused, name, "too_few_tier_definitions",
                        definitions=len(definitions))
            continue
        unsupported = []
        for tier, entries in tier_map.items():
            for model, effort in entries:
                public = strip_routing_suffix(model)
                allowed = supports[model] if model in supports else supports.get(public)
                if effort and allowed is not None and effort not in allowed:
                    unsupported.append({
                        "tier": tier, "model": model, "effort": effort,
                        "allowed": sorted(allowed),
                    })
        if unsupported:
            if refused is not None:
                _refuse(refused, name, "unsupported_solved_effort", members=unsupported)
            continue
        # The solver certified these exact rungs. Provider support can refuse a
        # plan, never move a member to an unmeasured nearby rung during encoding.
        native_reasoning = {
            str(item.get("model_name") or "")
            for item in rows
            if isinstance(item, dict)
            and is_anthropic_provider(item.get("litellm_params") or {})
            and item.get("model_name")
        }
        tiers, configs = build(tier_map, native_reasoning_models=native_reasoning)
        changed_rungs = [
            tier for tier, entries in tier_map.items()
            if _canonical_entries(entries)
            != [
                (item["model_name"], item["litellm_params"].get("reasoning_effort"))
                for item in configs.get(tier, [])
            ]
        ]
        if changed_rungs:
            if refused is not None:
                _refuse(refused, name, "solved_rungs_changed_on_serialization",
                        tiers=changed_rungs)
            continue
        if not publishable(name, tiers, unavailable):
            if refused is not None:
                _refuse(refused, name, "no_serialized_text_tier")
            continue
        for tier, entries in tiers.items():
            family = _tier_family(tier)
            for member in entries:
                if member not in by_name:
                    continue
                member_kinds = _active_kinds(rows, member, catalog)
                bad = sorted(k for k in member_kinds if k not in family)
                if bad:
                    raise ValueError(
                        f"incompatible routing family: {name}/{tier}/{member}/{bad[0]}"
                    )
        if default and default in by_name:
            # The same per-deployment question the retained-incumbent check
            # asks: a group mixing chat and responses deployments is still a
            # text group, while one live video sibling makes it incompatible.
            bad = sorted(k for k in _active_kinds(rows, default, catalog)
                         if k not in _TEXT_KINDS)
            if bad:
                raise ValueError(
                    f"incompatible default routing family: {name}/{default}/{bad[0]}"
                )
        config = copy.deepcopy(row["litellm_params"]["complexity_router_config"])
        # LiteLLM picks a capable tier model for context compaction when no
        # model is pinned. A pin survives tier changes and can keep pointing at
        # a retired or blocked group, so let the engine choose automatically.
        if isinstance(config.get("context_compaction"), dict):
            config["context_compaction"].pop("model", None)
        contract = (extras or {}).get(name) or {}
        if contract.get("tier_definitions"):
            contract = {**contract, **policies(
                {name: tiers}, unavailable,
                declared={name: contract.get("fallback_tier")},
            )[name]}
        if contract.get("tier_definitions"):
            # The engine refuses custom tiers together with its severity-order
            # contract: affinity ordering and the default-model fallback both
            # assume the severity taxonomy. Custom tiers therefore drop affinity
            # and fall back explicitly.
            config["session_affinity"] = False
            config.pop("classifier_fallback", None)
        else:
            # A stale fallback_tier from an older custom-tier router is rejected
            # when the same config has no tier_definitions. A router label is not
            # a built-in router; the structure of its config decides the fallback.
            config.pop("fallback_tier", None)
        context_changed = classifier is not None and (
            (config.get("classifier_context_window_size") or 0)
            < CLASSIFIER_CONTEXT_WINDOW_SIZE
            or (config.get("classifier_context_budget_chars") or 0)
            < CLASSIFIER_CONTEXT_BUDGET_CHARS
        )
        if context_changed:
            config["classifier_context_window_size"] = max(
                int(config.get("classifier_context_window_size") or 0),
                CLASSIFIER_CONTEXT_WINDOW_SIZE,
            )
            config["classifier_context_budget_chars"] = max(
                int(config.get("classifier_context_budget_chars") or 0),
                CLASSIFIER_CONTEXT_BUDGET_CHARS,
            )
        contract_changed = any(config.get(key) != value for key, value in contract.items())
        previous_config = row["litellm_params"]["complexity_router_config"]
        previous_compaction = previous_config.get("context_compaction")
        # A published vision tier only serves image requests when the
        # engine routes by modality and clients can see the declaration
        # (#276): the live row carried modality_routing from a hand edit
        # and no supports_vision at all, so nothing in the plan kept
        # either true.
        vision_published = any(
            (tier_contract(name, tier) or {}).get("vision") for tier in tiers
        )
        modality_changed = vision_published and (
            config.get("modality_routing") is not True
            or config.get("modality_pin_override") is not True
        )
        if vision_published:
            config["modality_routing"] = True
            # Without the pin, the text classifier overrides modality
            # routing and an image request lands on a text tier member
            # (2026-12-31: k-exaone_v2.5, cooldown 429) even though a
            # vision tier is published (#276).
            config["modality_pin_override"] = True
        params_changed = (
            config.get("tiers") != tiers
            or config.get("tier_model_configs") != configs
            or contract_changed
            or context_changed
            or modality_changed
            or config.get("context_compaction") != previous_compaction
            # A retired or removed default is not an incumbent: the admissible
            # default replaces it even when nothing else about the router moved.
            or bool(default) and bool({
                config.get("default_model"),
                row["litellm_params"].get("complexity_router_default_model"),
            } & (set(retired) - {default}))
            or "fallback_tier" in previous_config and "fallback_tier" not in config
        )
        classifier_changed = False
        if classifier:
            classifier_changed = classifier_shape(config) != (
                classifier["type"], classifier["model"]
            )
            if classifier["type"] == "llm" and not classifier_changed:
                current = config.get("classifier_llm_config") or {}
                desired_effort = classifier.get(
                    "effort", classifier_reasoning_effort(rows, classifier["model"])
                )
                effort_changed = (
                    (desired_effort is not None and current.get("reasoning_effort") != desired_effort)
                    or (
                        desired_effort is None
                        and "reasoning_effort" in current
                        and _forbids_reasoning_effort_value(
                            rows, classifier["model"], current.get("reasoning_effort")
                        )
                    )
                )
                classifier_changed = (
                    (current.get("timeout_ms") or 0) < CLASSIFIER_TIMEOUT_MS
                    or (current.get("max_output_tokens") or 0)
                    < CLASSIFIER_MAX_OUTPUT_TOKENS
                    or effort_changed
                    or _classifier_vision_changed(
                        rows, classifier["model"], current, vision_published
                    )
                )
        cap = context_cap(rows, tiers)
        out_cap = context_output_cap(rows, tiers)
        info = row.get("model_info") or {}
        declaration_changed = vision_published and (
            info.get("supports_vision") is not True
            or ("input_modalities" in info
                and info.get("input_modalities") != ["text", "image"])
        )
        cap_changed = (
            (cap is not None
             and info.get("max_input_tokens") != cap)
            or (out_cap is not None
                and (info.get("max_output_tokens") != out_cap
                     or info.get("max_tokens") != out_cap))
            or declaration_changed
        )
        if not params_changed and not cap_changed and not classifier_changed:
            continue
        change = {
            "model_name": name,
            "id": row["model_info"]["id"],
            "previous": copy.deepcopy(row["litellm_params"]),
            "previous_max_input_tokens": (row.get("model_info") or {}).get(
                "max_input_tokens"
            ),
            "previous_max_output_tokens": (row.get("model_info") or {}).get(
                "max_output_tokens"
            ),
            "previous_max_tokens": (row.get("model_info") or {}).get("max_tokens"),
            "previous_model_info": copy.deepcopy(row.get("model_info") or {}),
        }
        if classifier:
            change["classifier"] = classifier
        if params_changed or classifier_changed:
            config["tiers"] = tiers
            config["tier_model_configs"] = configs
            if default:
                # A missing admissible default is reported, not written as a
                # null or silently replaced by a model the contract rejected.
                config["default_model"] = default
            config.update(contract)
            if classifier:
                if classifier["type"] == DECISION_CLASSIFIER:
                    decision = dict(config.get("opensource_classifier_config") or {})
                    decision["deployment_name"] = classifier["model"]
                    decision["timeout_ms"] = max(
                        int(decision.get("timeout_ms") or 0),
                        DECISION_CLASSIFIER_TIMEOUT_MS,
                    )
                    config["classifier_type"] = DECISION_CLASSIFIER
                    config["opensource_classifier_config"] = decision
                else:
                    # The LLM config keeps its rubric, vision and circuit-breaker
                    # settings, so switching back from a decision model does not
                    # lose the tuning that was already there.
                    current = dict(config.get("classifier_llm_config") or {})
                    current["model"] = classifier["model"]
                    current["timeout_ms"] = max(
                        int(current.get("timeout_ms") or 0), CLASSIFIER_TIMEOUT_MS
                    )
                    current["max_output_tokens"] = max(
                        int(current.get("max_output_tokens") or 0),
                        CLASSIFIER_MAX_OUTPUT_TOKENS,
                    )
                    desired_effort = classifier.get(
                        "effort",
                        classifier_reasoning_effort(rows, classifier["model"]),
                    )
                    if desired_effort is not None:
                        current["reasoning_effort"] = desired_effort
                    elif "effort" in classifier:
                        current.pop("reasoning_effort", None)
                    elif (
                        "reasoning_effort" in current
                        and _forbids_reasoning_effort_value(
                            rows, classifier["model"], current.get("reasoning_effort")
                        )
                    ):
                        current.pop("reasoning_effort", None)
                    vision = _classifier_vision(
                        rows, classifier["model"], vision_published
                    )
                    if vision is not None:
                        current["vision"] = vision
                    config["classifier_type"] = "llm"
                    config["classifier_llm_config"] = current
                    # LiteLLM rejects opensource_classifier_config whenever
                    # classifier_type is not oss_classifier.
                    config.pop("opensource_classifier_config", None)
            inconsistent = contract_errors(config)
            if inconsistent:
                if refused is not None:
                    _refuse(refused, name, "contract_inconsistent", errors=inconsistent)
                continue
            change["config"] = config
            change["litellm_params"] = {
                **row["litellm_params"],
                "complexity_router_config": config,
                **(
                    {"complexity_router_default_model": default}
                    if default and "complexity_router_default_model" in row["litellm_params"]
                    else {}
                ),
            }
        if cap_changed:
            info = {}
            if cap is not None:
                info["max_input_tokens"] = cap
            if out_cap is not None:
                info["max_output_tokens"] = out_cap
                info["max_tokens"] = out_cap
            if vision_published:
                # Clients decide whether an image may be attached from
                # this declaration; a vision tier behind an undeclared
                # router is unreachable from them (#276). Only fields the
                # row already carries are written: a field absent from
                # model_info has no rollback removal, and refusing it
                # would refuse the whole batch (2026-12-31 apply_incomplete
                # on the live auto row, whose input_modalities is absent
                # while supports_vision is present as null).
                info["supports_vision"] = True
                if "input_modalities" in change["previous_model_info"]:
                    info["input_modalities"] = ["text", "image"]
            change["model_info"] = info
        changes.append(change)
    return changes


def validate(client, changes: list[dict]):
    """Submit each planned router configuration to server validation; raise on rejection."""
    for change in changes:
        if "config" not in change:
            continue
        result = {}
        for attempt in range(4):
            result = client.post(
                "/auto_router/validate_complexity_router_config",
                {"complexity_router_config": change["config"]},
            )
            status = result.get("error_status")
            # A 5xx from the validation endpoint is gateway overload, not
            # a verdict on the config: on 2026-12-29 a 502 discarded a
            # whole tick's plan after twenty minutes of probing.
            if not (isinstance(status, int) and status >= 500):
                break
            if attempt < 3:
                time.sleep(5 * (attempt + 1))
        if result.get("valid") is not True:
            detail = (
                result.get("error") or result.get("detail")
                or result.get("errors") or result.get("message")
                or json.dumps(result, ensure_ascii=False)
            )
            message = f"server rejected {change['model_name']}: {detail}"
            raise ValueError(message)


def backup(changes: list[dict], root: Path) -> Path:
    """Write timestamped pre-change router settings and context limits for rollback."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = root / f"auto-pool-before-{stamp}.json"
    path.write_text(
        json.dumps(
            [
                {"model_name": c["model_name"], "previous": c["previous"],
                 "config": c.get("config"),
                 "model_info": c.get("model_info"),
                 "previous_max_input_tokens": c.get("previous_max_input_tokens"),
                 "previous_max_output_tokens": c.get("previous_max_output_tokens"),
                 "previous_max_tokens": c.get("previous_max_tokens")}
                for c in changes
            ],
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    return path


def _patch_body(change: dict, *, rollback: bool = False) -> dict:
    """Build the forward or rollback patch from a recorded router change."""
    body = {}
    if "litellm_params" in change:
        previous = change["previous"]
        params = change["litellm_params"]
        body["litellm_params"] = {
            key: previous.get(key) if rollback else value
            for key, value in params.items()
            if key not in previous or previous[key] != value
        }
    if "model_info" in change:
        info = change["model_info"]
        if rollback:
            previous = change.get("previous_model_info")
            if previous is None:
                previous = {key: change.get(f"previous_{key}") for key in info}
            info = {key: previous.get(key) for key in info}
        body["model_info"] = info
    return body


# Multi-replica LiteLLM gateways reload DB model changes on a ~30s timer
# (PROXY_CONFIG_RELOAD_INTERVAL_SECONDS). A single GET /model/info right after
# PATCH can land on a sibling replica that has not synced yet and cause a false
# rollback; bounded retries cover one reload cycle without sleeping on fast
# single-replica or fake clients.
VERIFY_DELAYS = (0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0)


def _verify_drift(after: dict[str, dict], changes: list[dict]) -> list[str]:
    """Return router/field drift markers between ``after`` and ``changes``."""
    drift: list[str] = []
    for change in changes:
        name = change["model_name"]
        got = after.get(change["id"], {})
        if not got:
            drift.append(f"{name}:missing")
            continue
        for key, expected in _patch_body(change).get("litellm_params", {}).items():
            if (got.get("litellm_params") or {}).get(key) != expected:
                drift.append(f"{name}:{key}")
        if "config" in change:
            actual = got.get("litellm_params", {}).get("complexity_router_config", {})
            classifier = change.get("classifier")
            contract_drift = any(
                actual.get(key) != change["config"][key]
                for key in ("tier_definitions", "classification_examples",
                            "classification_prompt", "fallback_tier",
                            "classification_mode", "session_affinity",
                            "classifier_fallback")
                if key in change["config"]
            )
            if contract_drift:
                drift.append(f"{name}:contract")
            if actual.get("tiers") != change["config"]["tiers"]:
                drift.append(f"{name}:tiers")
            if classifier:
                if classifier_shape(actual) != (
                    classifier["type"], classifier["model"]
                ):
                    drift.append(f"{name}:classifier")
                elif classifier["type"] == "llm":
                    expected_llm = change["config"].get("classifier_llm_config") or {}
                    actual_llm = actual.get("classifier_llm_config") or {}
                    if (
                        ("reasoning_effort" in expected_llm) != ("reasoning_effort" in actual_llm)
                        or expected_llm.get("reasoning_effort") != actual_llm.get("reasoning_effort")
                    ):
                        drift.append(f"{name}:classifier_reasoning_effort")
                    if (actual_llm.get("max_output_tokens") or 0) < (
                        expected_llm.get("max_output_tokens") or 0
                    ):
                        drift.append(f"{name}:classifier_max_output_tokens")
        if "model_info" in change:
            actual = got.get("model_info") or {}
            for field, value in change["model_info"].items():
                if actual.get(field) != value:
                    drift.append(f"{name}:{field}")
    return drift


def _sync_directory(path: Path) -> None:
    """Persist directory entries after creating, replacing, or deleting state."""
    directory = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _atomic_record(path: Path, value: dict, *, create: bool = False) -> None:
    """Write a private JSON record, then durably publish its directory entry."""
    staged = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.",
                                         delete=False) as stream:
            staged = Path(stream.name)
            stream.write((json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        if create:
            os.link(staged, path)
        else:
            os.replace(staged, path)
        _sync_directory(path.parent)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def _receipt_write(path, changes: list[dict], *, attempted: int = 0) -> None:
    """Create the attempted boundary, then the immutable intent that names it.

    The boundary is published first so a receipt never exists without one: a
    crash between the two records leaves only a progress file, which no replay
    reads and the next write replaces. A receipt whose progress is missing
    therefore means the boundary was lost after a write may have begun, and it
    still fails closed.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        # Never replace the progress that bounds a live receipt.
        raise FileExistsError(target)
    batch = os.urandom(16).hex()
    _atomic_record(_progress_path(target), {"schema": 1, "batch": batch,
                                            "attempted": attempted, "phase": "active"})
    _atomic_record(target, {"schema": 2, "batch": batch,
                            "changes": copy.deepcopy(changes)}, create=True)


def _progress_path(receipt: Path) -> Path:
    return receipt.with_name(receipt.name + ".progress")


def _progress_write(receipt: Path, batch: str, attempted: int,
                    phase: str = "active") -> None:
    """Persist the in-flight boundary before making a gateway request."""
    _atomic_record(_progress_path(receipt), {"schema": 1, "batch": batch,
                                             "attempted": attempted, "phase": phase})


def _receipt_clear(receipt: Path) -> None:
    """Remove intent durably before its progress record to preserve replay bounds."""
    receipt.unlink(missing_ok=True)
    _sync_directory(receipt.parent)
    _progress_path(receipt).unlink(missing_ok=True)
    _sync_directory(receipt.parent)


def _receipt_load(path: Path) -> tuple[list[dict], str | None, int]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if (not isinstance(value, dict) or type(value.get("schema")) is not int
            or value["schema"] not in (1, 2) or not isinstance(value.get("changes"), list)
            or not value["changes"]):
        raise ValueError("invalid recovery receipt")
    batch = value.get("batch") if value["schema"] == 2 else None
    if value["schema"] == 2 and (
        not isinstance(batch, str) or len(batch) != 32
        or any(c not in "0123456789abcdef" for c in batch)
    ):
        raise ValueError("invalid recovery receipt")
    for change in value["changes"]:
        if (not isinstance(change, dict) or not isinstance(change.get("id"), str)
                or not change["id"].strip() or "/" in change["id"]):
            raise ValueError("invalid recovery receipt")
        info = change.get("model_info", {})
        params = change.get("litellm_params", {})
        if (not isinstance(info, dict) or not isinstance(params, dict)
                or not (info or params)
                or not set(info) <= {"max_input_tokens", "max_output_tokens", "max_tokens",
                                     "supports_vision", "input_modalities"}
                or not isinstance(change.get("previous_model_info", {}), dict)
                or ("previous_model_info" not in change and any(
                    f"previous_{key}" not in change for key in info))
                or ("litellm_params" in change and not isinstance(change.get("previous"), dict))
                or ("config" in change and "complexity_router_config" not in params)):
            raise ValueError("invalid recovery receipt")
    return value["changes"], batch, value["schema"]


def _progress_load(receipt: Path, batch: str, length: int) -> tuple[int, str]:
    path = _progress_path(receipt)
    if not path.exists():
        raise ValueError("missing recovery progress")
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if (not isinstance(value, dict) or type(value.get("schema")) is not int
            or value["schema"] != 1 or value.get("batch") != batch
            or type(value.get("attempted")) is not int
            or not 0 <= value["attempted"] <= length
            or value.get("phase") not in ("active", "done")):
        raise ValueError("invalid recovery progress")
    return value["attempted"], value["phase"]


def _matches(row: dict, body: dict, change: dict) -> bool:
    """Check just the written keys; a newly added parameter must disappear on rollback."""
    if not row:
        return False
    for section, fields in body.items():
        actual = row.get(section)
        if not isinstance(actual, dict):
            return False
        for key, value in fields.items():
            if actual.get(key) != value:
                return False
            if section == "litellm_params" and (key in actual) != (key in change["previous"]):
                return False
    return True


def _error_detail(result) -> str:
    """The gateway's own rejection reason, kept in the failure report.

    Discarding ``error_body`` left two refresh ticks reporting only
    ``error_400`` while the body named the rejected tier member.
    """
    body = result.get("error_body") if isinstance(result, dict) else None
    if isinstance(body, dict):
        error = body.get("error")
        detail = (
            error.get("message") if isinstance(error, dict) else error
        ) or body.get("detail") or body.get("message")
    else:
        detail = body
    text = " ".join(str(detail or "").split())
    return f": {text[:500]}" if text else ""


def _patch_ok(result) -> bool:
    """Treat transport and gateway error payloads as failed writes."""
    return not (isinstance(result, dict) and result.get("error_status") is not None)


def _read_deployments(client) -> dict[str, dict]:
    """Index registry rows by deployment, not the shared group label."""
    payload = client.get("/model/info")
    if payload.get("error_status") is not None or not isinstance(payload.get("data"), list):
        raise ValueError("registry unavailable")
    return {row["model_info"]["id"]: row for row in payload["data"]
            if isinstance(row, dict) and (row.get("model_info") or {}).get("id")}


def _rollback(client, changes: list[dict], *, recovery: bool = False,
              delays=(), sleep=time.sleep) -> list[str]:
    """Restore in reverse order and return the IDs without proof of restoration."""
    failed = []
    if recovery and delays:
        # The first replica may still show the pre-write state. Wait one
        # reload window before using that state to skip any compensation.
        sleep(sum(delays))
    for change in reversed(changes):
        ident = change["id"]
        restore = _patch_body(change, rollback=True)
        if recovery:
            try:
                row = _read_deployments(client).get(ident, {})
                if _matches(row, restore, change):
                    continue
                # Partial writes can leave a mix of old and planned values.
                if not row or any(
                    row[section].get(key) not in (value, restore[section][key])
                    for section, fields in _patch_body(change).items()
                    for key, value in fields.items()
                ):
                    failed.append(ident)
                    continue
            except Exception:
                failed.append(ident)
                continue
        try:
            client.patch(f"/model/{ident}/update", restore)
        except Exception:
            pass
        restored = False
        for delay in (0, *delays):
            if delay:
                sleep(delay)
            try:
                restored = _matches(_read_deployments(client).get(ident, {}), restore, change)
            except Exception:
                restored = False
            if restored:
                break
        if not restored:
            failed.append(ident)
    return failed


def apply(client, changes: list[dict], recovery_receipt=None,
          *, verify_delays: tuple[float, ...] | None = None,
          sleep=time.sleep):
    """Replay pending intent before applying a preflighted batch and verifying it by ID."""
    delays = (
        VERIFY_DELAYS
        if verify_delays is None and isinstance(getattr(client, "base", None), str)
        else tuple(verify_delays or ())
    )
    receipt = Path(recovery_receipt) if recovery_receipt is not None else None
    if receipt is not None and receipt.exists():
        pending, batch, schema = _receipt_load(receipt)
        if schema != 2 or batch is None:
            # A legacy receipt does not identify an attempted prefix; replay
            # could overwrite another writer on a never-attempted deployment.
            raise ValueError("legacy recovery receipt lacks attempted progress")
        attempted, phase = _progress_load(receipt, batch, len(pending))
        if phase == "active" and attempted:
            failed = _rollback(client, pending[:attempted], recovery=True,
                               delays=delays, sleep=sleep)
            if failed:
                raise RuntimeError(f"recovery_incomplete: {', '.join(failed)}")
        if batch is not None and phase != "done":
            _progress_write(receipt, batch, attempted, phase="done")
        _receipt_clear(receipt)
    if not changes:
        return
    # LiteLLM has no supported field-removal operation: refuse a new output
    # cap when none existed before, because a failed multi-change apply could
    # not restore the absent field truthfully.
    for change in changes:
        if (
            "model_info" in change
            and "max_output_tokens" in change["model_info"]
            and change.get("previous_max_output_tokens") is None
        ):
            raise RuntimeError(
                "cannot apply max_output_tokens without a supported rollback removal"
            )
    # Pre-validate every contract before the first PATCH: an invalid change
    # later in the list must not leave earlier ones applied and unverified.
    for change in changes:
        inconsistent = contract_errors(change["config"]) if "config" in change else []
        if inconsistent:
            raise RuntimeError(
                f"contract inconsistent for {change['model_name']}: "
                f"{', '.join(inconsistent)}"
            )
    for change in changes:
        restore = _patch_body(change, rollback=True)
        # A field the row already carries as null (the live router row's
        # supports_vision) rolls back by patching null back: that is the
        # exact previous value, not a removal. Only a field absent from
        # the previous model_info cannot be restored truthfully.
        previous_info = change.get("previous_model_info")
        missing_info = [
            key for key, value in restore.get("model_info", {}).items()
            if value is None
            and not (isinstance(previous_info, dict) and key in previous_info)
        ]
        previous = change.get("previous") or {}
        missing_params = [key for key in restore.get("litellm_params", {})
                          if key not in previous or previous[key] is None]
        if missing_info or missing_params:
            raise RuntimeError(
                f"cannot apply fields without a supported rollback removal: {change['id']}"
            )
    if receipt is not None:
        _receipt_write(receipt, changes)
        _, batch, _ = _receipt_load(receipt)
    else:
        batch = None
    attempted = 0

    for index, change in enumerate(changes):
        if receipt is not None and batch is not None:
            _progress_write(receipt, batch, index + 1)
        attempted = index + 1
        try:
            result = client.patch(f"/model/{change['id']}/update", _patch_body(change))
        except Exception as error:
            reason = f"forward patch failed for {change['model_name']}: {type(error).__name__}"
        else:
            if _patch_ok(result):
                continue
            reason = (
                f"forward patch failed: patch failed for {change['model_name']}: "
                f"error_{result['error_status']}{_error_detail(result)}"
            )
        # A lost response is not proof that the in-flight write failed.
        failed = _rollback(client, changes[:index + 1], recovery=True,
                           delays=delays, sleep=sleep)
        break
    else:
        drift = ["readback unavailable"]
        for attempt in range(len(delays) + 1):
            try:
                drift = _verify_drift(_read_deployments(client), changes)
            except Exception as error:
                drift = [f"readback: {type(error).__name__}"]
            if not drift:
                if receipt is not None and batch is not None:
                    _progress_write(receipt, batch, attempted, phase="done")
                    _receipt_clear(receipt)
                return
            if attempt < len(delays):
                sleep(delays[attempt])
        reason = f"verification failed ({', '.join(drift)})"
        failed = _rollback(client, changes, recovery=receipt is not None, delays=delays, sleep=sleep)
    if failed:
        raise RuntimeError(f"{reason}; rollback_incomplete: {', '.join(failed)}")
    if receipt is not None and batch is not None:
        _progress_write(receipt, batch, attempted, phase="done")
        _receipt_clear(receipt)
    raise RuntimeError(f"{reason}; rolled back")


def _fallback_edges(settings: dict) -> dict[str, list[str]]:
    """Convert the gateway fallback-list representation into a source-to-target map."""
    edges: dict[str, list[str]] = {}
    for entry in settings.get("fallbacks") or []:
        source, targets = next(iter(entry.items()))
        edges[source] = list(targets)
    return edges


def _reachable(edges: dict[str, list[str]], start: str) -> set[str]:
    """Every group reachable from ``start`` by one or more fallback edges."""
    seen, stack = set(), [start]
    while stack:
        node = stack.pop()
        for target in edges.get(node) or []:
            if target not in seen:
                seen.add(target)
                stack.append(target)
    return seen


def _reaches(edges: dict[str, list[str]], start: str, goal: str) -> bool:
    """Whether ``goal`` is reachable from ``start`` (a new edge would cycle)."""
    seen, stack = set(), [start]
    while stack:
        node = stack.pop()
        if node == goal:
            return True
        if node in seen:
            continue
        seen.add(node)
        stack.extend(edges.get(node) or [])
    return False


def tier_fallback_targets(rows: list[dict], catalog: dict | None = None,
                          tiers_override: dict | None = None,
                          unavailable=()) -> list[tuple[str, str]]:
    """``(source, target)`` for every tier handoff.

    A tier is only a fallback list if LiteLLM can enter it: when every
    deployment of the *selected* group is cooling down, the pre-call check
    rejects the request before the next tier entry is tried, and the router
    answers 429 instead of failing over. A group-level fallback edge makes that
    handoff explicit, and the tier order makes it go to the next-cheapest
    score-equal model rather than a premium one.

    Each member points at the later members of its own tiers: a cooling cheap
    model hands to its score-equal sibling instead of leaving the tier. Edges
    only ever go forward in the tier order, so no handoff can close a loop, and
    the last member falls through to the resort chain ``live.sanitize`` already
    appends to every group.
    """
    # The planner and this pass must agree on the edge set, including which
    # direction a pair that two tiers order differently gets: the handoff graph
    # is acyclic, and ``live.tier_handoffs`` is where that is decided.
    from .live import tier_handoffs

    if tiers_override is None:
        planned_rows = rows
    else:
        # Reuse the same acyclic, family-aware handoff compiler as live resort
        # planning. Keep deployment rows for family evidence, but replace router
        # rows so stale published maps cannot leak into the planned graph.
        planned_rows = [row for row in rows if not is_router(row)]
        planned_rows.extend(
            {
                "model_name": router,
                "litellm_params": {"complexity_router_config": {"tiers": {
                    tier: [entry[0] for entry in entries]
                    for tier, entries in tiers.items()
                }}},
            }
            for router, tiers in tiers_override.items()
        )
    handoffs = tier_handoffs(planned_rows, catalog)
    unavailable = set(unavailable or ())
    # Only the target must be able to answer. The source being unavailable
    # (cooling down, blocked, probe-timed-out) is the exact state the edge
    # exists for (#276): dropping source-unavailable handoffs removed the
    # vision fallback at the moment the first vision group cooled down.
    return [
        (source, target)
        for source, targets in handoffs.items()
        for target in targets
        if target not in unavailable
    ]


def ensure_tier_fallbacks(client, rows: list[dict], apply: bool = False,
                          catalog: dict | None = None,
                          exploration_candidates=(),
                          unavailable=(), previous_tiers=None,
                          planned_tiers=None) -> dict:
    """Add the tier handoffs that keep a cooling group from becoming a 429.

    Existing edges are preserved and only appended to, and an edge is added
    only when it cannot close a cycle, so a chain never loops and other writers
    are not overwritten. The one thing this pass removes is the reverse of a
    handoff it owns: the wrap-around implementation left ``last -> first``
    edges, and such an edge both closes the loop the forward-only handoff
    avoids and makes ``_reaches`` veto the forward edge that replaces it.
    """
    state = client.get("/router/settings")
    if state.get("error_status") is not None:
        return {"error": f"router_settings_{state['error_status']}"}
    settings = state.get("current_values") or state
    edges = _fallback_edges(settings)
    # An alias is a redirect for a retired name, not a deployment: it may not be
    # a fallback source or a target, or the graph points at a name that only
    # forwards elsewhere.
    aliases = {str(name) for name in (settings.get("model_group_alias") or {})}
    # Keep the current edge graph so a prior managed tier handoff can be removed
    # without treating unrelated operator edges as owned.
    old_owned = (
        set(tier_fallback_targets(
            rows, catalog, tiers_override=previous_tiers,
            unavailable=(),
        ))
        if previous_tiers else set()
    )
    # A tool-bearing request must never be retried on a deployment whose tool
    # round-trip is unverified. A router-level edge carries no request shape, so
    # a source that appears in a tool-required tier may only hand to a
    # tool-compatible target; every other edge keeps its family-only rule.
    from . import contracts
    from .tiers import tier_contract

    inventory = contracts.inventory(rows)
    tool_sources: set[str] = set()
    for row in rows:
        router = row.get("model_name")
        if not isinstance(router, str):
            continue
        for tier, members in _router_tiers(row).items():
            contract = tier_contract(router, tier)
            if contract and contract.get("tools") == contracts.TOOLS_REQUIRED:
                tool_sources.update(members or [])

    def tool_ready(model: str) -> bool:
        """Require the target group to satisfy the verified text-and-tools contract."""
        return contracts.admitted(
            contracts.text(tools=True), inventory.get(model)
        )

    active_unavailable: set[str] = set(unavailable or ())
    grouped_rows: dict[str, list[dict]] = {}
    for row in rows:
        name = row.get("model_name")
        if name:
            grouped_rows.setdefault(name, []).append(row)
    active_unavailable.update(
        name for name, group in grouped_rows.items()
        if group and all((row.get("model_info") or {}).get("blocked") for row in group)
    )

    intended_tiers = planned_tiers or {
        row["model_name"]: {
            tier: [(member, None) for member in members]
            for tier, members in _router_tiers(row).items()
        }
        for row in rows if is_router(row)
    }
    handoffs = [
        (source, target)
        for source, target in tier_fallback_targets(
            rows, catalog, tiers_override=intended_tiers,
            unavailable=active_unavailable,
        )
        if source not in aliases and target not in aliases
        and target not in active_unavailable
        and (source not in tool_sources or tool_ready(target))
    ]
    # A fallback only helps when the target can answer the request the source
    # failed. LiteLLM does not compare the families, so an edge from an image
    # group to the chat router is written and then tried: the retry is a 503
    # about an endpoint the target never served, and the request has nowhere
    # left to go. This pass owns the router's fallback graph, so it is where the
    # family of every edge is checked -- including edges another writer left.
    from .live import group_kinds

    kinds = group_kinds(rows, catalog)
    owned = set(handoffs)
    exploration = set(exploration_candidates or ())
    pruned = []
    wanted_handoffs = set(handoffs)
    for source, targets in list(edges.items()):
        for target in list(targets):
            edge = (source, target)
            stale_managed = edge in old_owned and edge not in wanted_handoffs
            unavailable_edge = target in active_unavailable
            # A fallback endpoint or source with no deployment at all is a dead
            # edge: LiteLLM resolves the name, finds nothing and returns a
            # routing error on every retry. Remove it like an unavailable group.
            missing_deployment = (
                not grouped_rows.get(source) or not grouped_rows.get(target)
            )
            if stale_managed or unavailable_edge or missing_deployment:
                targets.remove(target)
                pruned.append({"source": source, "target": target})
        if not targets:
            del edges[source]

    def admissible(source, target):
        """Reject reverse, redirected, exploratory, unavailable or contract-incompatible hops."""
        return (
            (target, source) not in owned
            and target not in aliases
            and target not in exploration
            and target not in active_unavailable
            and kinds.get(source, "chat") != "mixed"
            and kinds.get(target, "chat") == kinds.get(source, "chat")
            and (source not in tool_reach or tool_ready(target))
        )

    # Every group a tool-bearing request can reach, not just the tier members
    # that start the chain: LiteLLM applies the failed target's own fallbacks
    # next, so A -> B -> C is one request path. Pruning only A's edges would
    # leave C reachable from B, and B is not itself a tool source. The set is
    # grown from the surviving edges and the pass repeats until it stops
    # changing, because removing an edge can only shrink what is reachable.
    tool_reach = set(tool_sources)
    changed = True
    while changed:
        changed = False
        for source, targets in list(edges.items()):
            if source in aliases:
                pruned.extend({"source": source, "target": target} for target in targets)
                del edges[source]
                changed = True
                continue
            keep = [target for target in targets if admissible(source, target)]
            if len(keep) != len(targets):
                pruned.extend(
                    {"source": source, "target": target}
                    for target in targets if target not in keep
                )
                if keep:
                    edges[source] = keep
                else:
                    del edges[source]
                changed = True
            if source in tool_reach:
                for target in keep:
                    if target not in tool_reach:
                        tool_reach.add(target)
                        changed = True
    added = []
    for source, target in handoffs:
        if source in tool_reach and not tool_ready(target):
            continue
        if target in (edges.get(source) or []):
            continue
        if _reaches(edges, target, source):
            continue
        edges.setdefault(source, []).append(target)
        added.append({"source": source, "target": target})
    if (not added and not pruned) or not apply:
        return {"added": added, "pruned": pruned, "written": False}
    fallbacks = [{source: targets} for source, targets in sorted(edges.items()) if targets]
    result = client.post("/config/update", {"router_settings": {"fallbacks": fallbacks}})
    if result.get("error_status") is not None:
        return {"added": added, "pruned": pruned, "written": False,
                "error": f"update_{result['error_status']}"}
    delays = (
        VERIFY_DELAYS
        if isinstance(getattr(client, "base", None), str)
        else ()
    )
    missing: list[dict] = []
    lingering: list[dict] = []
    for attempt in range(len(delays) + 1):
        after = client.get("/router/settings")
        if after.get("error_status") is not None:
            if attempt < len(delays):
                time.sleep(delays[attempt])
                continue
            # A failed read is not an empty graph: the prune this pass made cannot be
            # proven, so report it rather than calling the write verified.
            return {"added": added, "pruned": pruned, "written": False,
                    "error": f"readback_{after['error_status']}"}
        actual = _fallback_edges((after.get("current_values") or after) if isinstance(after, dict) else {})
        missing = [
            item for item in added
            if item["target"] not in (actual.get(item["source"]) or [])
        ]
        lingering = [
            item for item in pruned
            if item["target"] in (actual.get(item["source"]) or [])
        ]
        if not missing and not lingering:
            break
        if attempt < len(delays):
            time.sleep(delays[attempt])
    return {"added": added, "pruned": pruned, "written": not missing and not lingering,
            "missing": missing, "lingering": lingering}


def _router_fallbacks(client, routers) -> tuple[list[dict], set[str]]:
    """Read the same verified graph for the watch check and the cleanup."""
    result = client.get("/router/settings")
    status = result.get("error_status") if isinstance(result, dict) else None
    settings = result.get("current_values") if isinstance(result, dict) else None
    if status is not None or not isinstance(settings, dict):
        raise RuntimeError(
            f"router settings unavailable ({status or 'invalid response'}); fallbacks unchanged"
        )
    edges = settings.get("fallbacks")
    if edges is None:
        edges = []
    if not isinstance(edges, list) or any(
        not isinstance(entry, dict) or len(entry) != 1
        or not isinstance(next(iter(entry.values())), list)
        for entry in edges
    ):
        raise RuntimeError("router settings unavailable (invalid fallbacks); fallbacks unchanged")
    if routers is not None:
        return edges, {str(name) for name in routers if name}
    info = client.get("/model/info")
    rows = info.get("data") if isinstance(info, dict) else None
    if (not isinstance(rows, list) or info.get("error_status") is not None
            or any(not isinstance(row, dict) for row in rows)):
        raise RuntimeError(
            "model info unavailable; cannot identify managed routers, fallbacks unchanged"
        )
    return edges, discover_router_names(rows)


def auto_fallback_edges(client, routers=None) -> list[str]:
    """Report router sources, raising if the graph cannot be verified."""
    edges, names = _router_fallbacks(client, routers)
    return sorted(names.intersection(next(iter(entry)) for entry in edges))


def clear_auto_fallback(client, routers=None) -> bool:
    """Remove every complexity-router edge, preserving leaf fallbacks.

    A complexity router's group-level fallback is a second router outside the
    LP: it ignores the tier the complexity router chose, so a SIMPLE request
    whose tier momentarily fails is redirected to a premium model. All
    complexity routers (not only ``auto``/``auto-*``) carry the same hazard;
    their tiers already carry score-equal fallbacks (``tier_model_configs``),
    and a static chain also goes stale as roles move. Leaf groups keep their
    edges. Returns whether one was removed.
    """
    edges, names = _router_fallbacks(client, routers)
    fallbacks = [entry for entry in edges if next(iter(entry)) not in names]
    if len(fallbacks) == len(edges):
        return False
    result = client.post("/config/update", {"router_settings": {"fallbacks": fallbacks}})
    if result.get("error_status") is not None:
        raise RuntimeError(f"fallback update failed ({result['error_status']})")
    return True


ROUTING_PROBE = {
    "max_tokens": 8,
    "messages": [{"role": "user", "content": "Return the word ok."}],
    # A cached answer would not prove the router dispatched anything.
    "cache": {"no-cache": True, "no-store": True},
}


def _router_tiers(row: dict) -> dict:
    """Return a deployment's configured tier map, or an empty map when absent."""
    config = (row.get("litellm_params") or {}).get("complexity_router_config") or {}
    tiers = config.get("tiers")
    return tiers if isinstance(tiers, dict) else {}


ROUTING_WORKERS = 4


def _route_one(client, row: dict, names_of: dict, routes, edges=None, families=None,
               deployment_kinds=None) -> dict:
    """Send the routing probe to one router and classify where it landed."""
    name = row.get("model_name")
    tiers = _router_tiers(row)
    config = (row.get("litellm_params") or {}).get("complexity_router_config") or {}
    membership = {}
    for tier, entries in tiers.items():
        for entry in entries or []:
            membership.setdefault(entry, tier)
    default = config.get("default_model")
    families = families or {}
    deployment_kinds = deployment_kinds or {}

    def compatible(member):
        """A served group proves this ``/v1/chat/completions`` probe only when
        it is a text group.

        The tier's own output family is a plan-validation concern (handled by
        ``plan``), not this probe's: a VIDEO tier's video member answers a
        different operation and stays unproven here, exactly like the
        non-member fallback check already rejects. ``families`` holds every
        deployment family of the group, judged as ``plan`` judges it: a group
        of chat and responses deployments is text, one live video sibling is
        not, and an unlabelled group defaults to text.
        """
        return families.get(member, set()) <= set(_TEXT_KINDS)

    def text_evidence(log_row):
        """A spend row proves text dispatch only when the deployment that
        served it answers text: a blocked video sibling's success is a video
        request, whatever the group's live family is now."""
        return deployment_kinds.get(log_row.get("model_id"), "chat") in _TEXT_KINDS
    sender = getattr(client, "post_with_headers", None)
    answer, headers = {}, {}
    for _ in range(2):
        request = (
            sender("/v1/chat/completions", {"model": name, **ROUTING_PROBE})
            if sender else client.post("/v1/chat/completions", {"model": name, **ROUTING_PROBE})
        )
        answer, headers = request if isinstance(request, tuple) else (request, {})
        if answer.get("error_status") != "unreachable":
            break
    status = answer.get("error_status")
    if status is not None:
        # A 429/5xx probe says the gateway is busy or this one call failed, not
        # that the router cannot dispatch. Real traffic can still prove it did.
        evidence = next(
            (
                row for row in (routes or [])
                if row.get("model_group") == name
                and str(row.get("status") or "").lower() in ("success", "successful")
                and text_evidence(row)
                and any(
                    candidate in membership and compatible(candidate)
                    for candidate in names_of.get(row.get("model_id"), [])
                )
            ),
            None,
        )
        if evidence:
            candidates = names_of.get(evidence.get("model_id"), [])
            served = next(
                (candidate for candidate in candidates if candidate in membership
                 and compatible(candidate)),
                candidates[0],
            )
            return {
                "router": name, "ok": True, "reason": "spend_logs",
                "served": served, "tier": membership[served],
                "observed_at": evidence.get("startTime"),
                "probe": f"unavailable_{status}",
            }
        return {"router": name, "ok": False, "reason": f"unavailable_{status}"}
    # LiteLLM sometimes echoes the router name in ``model``; the deployment id
    # header is the authoritative record of which group answered.
    candidates = names_of.get(headers.get("x-litellm-model-id"), [])
    served = (
        next((candidate for candidate in candidates if candidate in membership), None)
        or (candidates[0] if candidates else None)
        or answer.get("model")
    )
    entry = {
        "router": name,
        "served": served,
        "upstream": headers.get("x-litellm-model-name"),
        "cause": headers.get("x-litellm-complexity-router-cause"),
        "effort": headers.get("x-litellm-complexity-router-reasoning-effort"),
        "retries": headers.get("x-litellm-attempted-retries"),
        "fallbacks": headers.get("x-litellm-attempted-fallbacks"),
        "finish": (answer.get("choices") or [{}])[0].get("finish_reason"),
        "tiers": len(tiers),
        "members": len(membership),
    }
    if served and not compatible(served):
        entry.update(ok=False, reason="incompatible_output")
    elif served in membership and compatible(served):
        entry.update(ok=True, reason="tier", tier=membership[served])
    elif served and (via := next(
        (
            member for member in membership
            if served in _reachable(edges or {}, member)
            and compatible(member)
            and compatible(served)
        ),
        None,
    )):
        # The router left its tiers along a declared fallback: a member failed
        # and handed to a group the pool decided may take over. That is a routed
        # answer with a recorded path, not an untracked one, so it counts and the
        # path is named.
        entry.update(ok=True, reason="member_fallback", via=via,
                     tier=membership[via])
    elif default and served == default and compatible(served):
        entry.update(ok=True, reason="default_model")
    elif served == name:
        # The answer names the router instead of a member: routing works, but
        # the winning tier cannot be proven from this response.
        entry.update(ok=False, reason="router_name_echoed")
    else:
        entry.update(ok=False, reason="served_outside_tiers")
    if entry["cause"] == "classifier_fallback":
        entry.update(dispatch_ok=entry["ok"], classifier_ok=False,
                     ok=False, reason="classifier_fallback")
    return entry


def routing_check(client, router_names=(), routes=None, catalog=None) -> dict:
    """Send one request to each configured router and see where it lands.

    Writing a tier map proves LiteLLM accepted it, not that traffic reaches it:
    a router whose classifier or default model is broken can answer with a
    fallback outside its tiers, and a verification that only reads the catalogue
    would still look healthy. The deployment-id response header names the group
    that served the request, so membership in the router's own tiers is direct
    evidence of dispatch.

    A probe can be rate-limited even while the router is serving: when that
    happens, ``routes`` (recent spend rows) shows a real request that already
    landed on a tier member, which is stronger evidence than one test call.

    Returns ``{"ok": bool, "status": ..., "routers": [...]}`` where ``status``
    is ``ok`` only when every router passed, ``partial`` when some passed and
    some failed, and ``failed`` when none passed; ``ok`` stays the all-pass
    verdict so a partial failure is never reported as success. A router is
    ``ok`` only when the
    served group is one of its tier members (or its declared default model),
    and the gateway does not report a classifier failure. A classifier fallback
    can prove dispatch, but it cannot certify the classification path as healthy.
    """
    info = client.get("/model/info")
    status = info.get("error_status") if isinstance(info, dict) else None
    if status is not None:
        return {"ok": False, "status": "failed", "error": f"model_info_{status}",
                "routers": [], "ok_routers": [], "failed_routers": []}
    rows = info.get("data") or []
    watched = set(router_names) or discover_router_names(rows)
    if not watched:
        # A tier map is itself configured router evidence, matching
        # tier_integrity when labels are omitted or discovery cannot identify one.
        watched = {
            str(row.get("model_name") or "") for row in rows if _router_tiers(row)
        }
    # A model_group_alias lists the same deployment ids under a second name, so
    # one id can legitimately answer to several group names.
    names_of: dict[str, list[str]] = {}
    for row in rows:
        identifier = (row.get("model_info") or {}).get("id")
        name = row.get("model_name")
        if identifier and name:
            known = names_of.setdefault(identifier, [])
            if name not in known:
                known.append(name)
    watched_rows = [
        row for row in rows
        if row.get("model_name") in watched and _router_tiers(row)
    ]
    # The router's own fallback graph is what a served-but-outside-the-tiers
    # answer has to be explained by; an unreadable graph leaves it unexplained.
    settings = client.get("/router/settings")
    edges = _fallback_edges(
        (settings.get("current_values") or {}) if isinstance(settings, dict) else {}
    )
    # The same per-deployment families ``plan`` validates with. A blocked
    # sibling still names a family the group serves: a live chat deployment
    # beside a blocked video one is a mixed group, and verification must
    # not certify it as a plain text route.
    families: dict[str, set[str]] = {}
    blocked_families: dict[str, set[str]] = {}
    deployment_kinds: dict[str, str] = {}
    for item in rows:
        group = item.get("model_name")
        if not group:
            continue
        kind = row_kind(item, catalog)
        identifier = (item.get("model_info") or {}).get("id")
        if identifier:
            deployment_kinds[identifier] = kind
        target = blocked_families if (item.get("model_info") or {}).get("blocked") else families
        target.setdefault(group, set()).add(kind)
    for group, kinds in blocked_families.items():
        families.setdefault(group, set()).update(kinds)
    # One router per thread: each probe is a full request that may sit on its
    # own timeout, and four routers in sequence made a busy gateway's
    # verification the slowest phase of the run.
    if len(watched_rows) > 1:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(ROUTING_WORKERS, len(watched_rows))
        ) as pool:
            results = list(pool.map(
                lambda row: _route_one(client, row, names_of, routes, edges, families,
                                       deployment_kinds),
                watched_rows,
            ))
    else:
        results = [
            _route_one(client, row, names_of, routes, edges, families, deployment_kinds)
            for row in watched_rows
        ]
    # Each router keeps its own verdict: one router's 429 must not erase
    # another router's proven dispatch, and a partial failure must not be
    # flattened into either plain success or plain failure (#296).
    ok_routers = [item["router"] for item in results if item["ok"]]
    failed_routers = [
        {"router": item["router"], "reason": item.get("reason")}
        for item in results if not item["ok"]
    ]
    if results and not failed_routers:
        status = "ok"
    elif ok_routers:
        status = "partial"
    else:
        status = "failed"
    return {
        "ok": status == "ok",
        "status": status,
        "ok_routers": ok_routers,
        "failed_routers": failed_routers,
        "routers": results,
    }


def tier_integrity(rows: list[dict], router_names=()) -> dict:
    """Static checks that the live tier maps are routable at all.

    Missing members, fully blocked members and a missing classifier are the
    failure modes a routed request cannot report as cleanly as a static map.
    """
    from . import contracts
    from .tiers import (
        ROUTER_OPERATION, enforced_contract, reachable, serves_text,
        tier_contract,
    )

    watched = set(router_names) or discover_router_names(rows)
    if not watched:
        # No discovery source named a router. Every row carrying a tier map is
        # still a complexity router by structure, so an operator label that
        # discovery missed is examined here instead of silently skipped.
        watched = {
            str(row.get("model_name") or "") for row in rows if _router_tiers(row)
        }
    inventory = contracts.inventory(rows)
    live: set[str] = set()
    registered: set[str] = set()
    for row in rows:
        name = row.get("model_name")
        if not name:
            continue
        registered.add(name)
        if not (row.get("model_info") or {}).get("blocked"):
            live.add(name)
    issues: list[str] = []
    routers: dict[str, dict] = {}
    for row in rows:
        name = row.get("model_name")
        if not isinstance(name, str) or name not in watched:
            continue
        tiers = _router_tiers(row)
        if not tiers:
            continue
        members = sorted({entry for entries in tiers.values() for entry in entries or []})
        missing = [member for member in members if member not in registered]
        dead = [member for member in members if member not in live]
        classifier = (row.get("litellm_params") or {}).get(
            "complexity_router_config", {}
        ).get("classifier_type") or "llm"
        config = (row.get("litellm_params") or {}).get("complexity_router_config") or {}
        default = config.get("default_model")
        if missing:
            issues.append(f"{name}: unregistered tier members {missing}")
        if dead:
            issues.append(f"{name}: blocked tier members {dead}")
        if default and default not in registered:
            issues.append(f"{name}: default model {default} is not registered")
        if default and default not in live:
            issues.append(f"{name}: default model {default} is blocked")
        violations = []
        # The catch-all slot serves any request the classifier cannot place, so
        # its contract output must be text (capability-contracts.md).
        fallback = config.get("fallback_tier")
        if fallback and not serves_text(name, fallback):
            violations.append({
                "tier": "fallback_tier",
                "model": fallback,
                "contract": contracts.CONTRACT_VERSION,
                "reasons": ["output_mismatch:fallback_tier:not_text"],
            })
            issues.append(f"{name}: fallback tier {fallback} is not a text tier")
        # The default path answers without a tier, so a tool-bearing request that
        # lands there needs the same proof a tool tier does. Checking only the
        # tier members let a retained default keep serving tool calls after the
        # tier map around it had been tightened.
        if default and default in live:
            reasons = contracts.verdict(
                contracts.text(tools=True), inventory.get(default)
            )
            if reasons:
                violations.append({
                    "tier": "default",
                    "model": default,
                    "contract": contracts.text(tools=True)["version"],
                    "reasons": reasons,
                })
                issues.append(
                    f"{name}: default model {default} violates the tool contract"
                )
        unreachable = []
        for tier, entries in tiers.items():
            if not reachable(name, tier):
                # A live tier that serves another operation than the router's
                # callers use is a tier a classifier can pick and nothing can
                # answer: the request that follows is a chat or responses call.
                operation = (tier_contract(name, tier) or {}).get("operation")
                unreachable.append({
                    "tier": tier,
                    "operation": operation,
                    "router_operation": ROUTER_OPERATION.get(name),
                })
                issues.append(
                    f"{name}: tier {tier} serves {operation}, "
                    f"not {ROUTER_OPERATION.get(name)}"
                )
                continue
            contract = enforced_contract(name, tier)
            if contract is None:
                continue
            for member in entries or []:
                reasons = contracts.verdict(contract, inventory.get(member))
                if reasons:
                    violations.append({
                        "tier": tier,
                        "model": member,
                        "contract": contract["version"],
                        "reasons": reasons,
                    })
        broken = sorted({item["model"] for item in violations})
        if broken:
            issues.append(
                f"{name}: tier members violate output/tool contract {broken}"
            )
        routers[name] = {
            "tiers": len(tiers),
            "members": len(members),
            "classifier": classifier,
            "default": default,
            "missing": missing,
            "blocked": dead,
            "contract_violations": violations,
            "unreachable_tiers": unreachable,
        }
    return {"ok": not issues and bool(routers), "issues": issues, "routers": routers}


def smoke(client) -> dict:
    """Backwards-compatible alias: the old smoke test was one ``auto`` call."""
    return routing_check(client, ("auto",))
