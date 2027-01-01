"""Validity, scoring and role selection for the auto-router pool."""
from __future__ import annotations

import hashlib
import json
import math

from . import capabilities, optimize, policy
from .assign import cost, split_cost

# Version 3: the allocation objective itself changed (ADR 0034/0035,
# minimise cost and maximise performance, worst-case reset horizon).
# Version 4: the partial tier fill became cost-aware (ADR 0036). The
# catalogue and policy values did not move, so without this bump the watch
# fast path would keep serving the old objective plan until unrelated drift.
# Version 5: advertised input and output caps are jointly feasible against
# the weakest tier member total context, and an output window declared equal
# to the whole context is capped before allocation (ADR 0047). Without the
# bump the watch fast path would keep the old caps until unrelated drift.
ROUTING_POLICY_VERSION = 5


def feasible_output_cap(max_input, max_output):
    """Output window a deployment can actually serve inside its context.

    Providers enforce input plus output against one total context, so an
    output window declared at or above the whole context (DeepSeek-V3.2
    carried 163840 for both, against an Azure total of 131072) is not a
    usable cap: any positive input at that output is rejected. The true
    output ceiling is then unknown, so fall back to the conservative bound
    the LM Studio sync already uses, a quarter of the context clamped to
    [4096, 32768]. A declared output below the context is trusted as is.
    """
    if type(max_output) is not int or max_output <= 0:
        return None
    if type(max_input) is int and max_input > 0 and max_output >= max_input:
        return min(max(max_input // 4, 4096), 32768)
    return max_output


def fingerprint(rows: list[dict], names: list[str], aliases=()) -> str:
    """Watch identity for the catalogue, blocked flags and routing policy.

    The identity evidence a role fold rests on -- each group's upstream route
    and model-card base metadata -- is part of the fingerprint too: a group
    whose upstream or card changed can join or leave a family, and the watch
    fast path must re-plan on that change instead of keeping the stale role
    plan until the next full refresh. The resolved alias map is hashed as
    well: an alias added for a name that filtering already excludes changes
    variant_witnesses without touching names or blocked flags, and the watch
    tick must re-plan rather than keep the stale role plan. Policy values are
    part of the identity too: changing a structural threshold such as
    ``tier_min_members`` alone must change the digest so watch replans
    without waiting on a catalogue change. Structural values are normalized
    to primitives first so a floating-point value round-trips exactly.
    """
    blocked = sorted(
        (row["model_name"], bool((row.get("model_info") or {}).get("blocked")))
        for row in rows
    )
    identity = sorted(
        (
            str(row.get("model_name") or ""),
            str((row.get("litellm_params") or {}).get("model") or ""),
            str((row.get("model_info") or {}).get("base_model") or ""),
            str((row.get("model_info") or {}).get("aa_base_model") or ""),
            str((row.get("model_info") or {}).get("benchmark_base") or ""),
        )
        for row in rows
    )
    payload = json.dumps(
        [ROUTING_POLICY_VERSION, MIN_INPUT_TOKENS, sorted(names), blocked,
         identity, sorted(set(aliases or ())),
         list(policy.current().as_dict().items())],
        sort_keys=True,
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def score_hashes(cache: dict) -> dict[str, str]:
    """Hash only the numbers, not the fetch timestamp, so a re-read that returns
    identical values reports no change."""
    return {
        slug: hashlib.sha256(
            json.dumps(entry["variants"], sort_keys=True).encode()
        ).hexdigest()
        for slug, entry in cache.items()
    }


def changed_scores(hashes: dict[str, str], previous: dict[str, str]) -> list[str]:
    """List benchmark slugs whose current digest differs from the previously saved digest."""
    return sorted(
        slug for slug, digest in hashes.items() if previous.get(slug) != digest
    )


# Operators only route long-context traffic, so a group below this window is not
# a candidate: it would either be filtered out per request or truncate silently.
MIN_INPUT_TOKENS = 128_000


def input_window(rows: list[dict], name: str, *, include_blocked: bool = False) -> int:
    """Largest declared input window among usable deployments in a group.

    When every deployment in the group is blocked, falls back to all
    deployments. Quarantine recovery can explicitly include blocked deployments.
    """
    group = [row for row in rows if row["model_name"] == name]
    active = [row for row in group if not (row.get("model_info") or {}).get("blocked")]
    pool_rows = group if include_blocked else (active or group)
    values = [
        (row.get("model_info") or {}).get("max_input_tokens")
        for row in pool_rows
    ]
    known = [value for value in values if type(value) is int and value > 0]
    return max(known) if known else 0


def is_batch(row: dict) -> bool:
    """The deployment is a batch model, however it was registered.

    ``mode: batch`` is LiteLLM's marker, but an older registration or a guest
    may still say ``chat``. A ``-batch`` name, ``(batch)`` label or ``:batch``
    upstream is then the signal; treating it as chat would probe and route a
    model that only answers the batch API. A model that merely advertises
    ``/v1/batch`` alongside chat is still a chat model.
    """
    info = row.get("model_info") or {}
    if str(info.get("mode") or "").lower() == "batch":
        return True
    labels = (
        str(row.get("model_name") or "").lower(),
        str(info.get("display_name") or "").lower(),
        str((row.get("litellm_params") or {}).get("model") or "").lower(),
    )
    return any(
        label.endswith("-batch")
        or label.endswith(":batch")
        or "(batch)" in label
        for label in labels
    )


def group_state(rows: list[dict], name: str, minimum: int = MIN_INPUT_TOKENS):
    """``(usable, reason)`` based on registration, blocked flags and context."""
    group = [row for row in rows if row["model_name"] == name]
    if not group:
        return False, "unregistered"
    if any(is_batch(row) for row in group):
        return False, "batch_model"
    if all((row.get("model_info") or {}).get("blocked") for row in group):
        return False, "all_blocked"
    if input_window(rows, name) < minimum:
        return False, "context_below_floor"
    return True, "registered"


CHAT_MODES = frozenset({"chat", "completion", "responses"})


def chat_capable(rows: list[dict], name: str, catalog: dict | None = None) -> bool:
    """Whether a chat completion can be sent to this group at all.

    ``group_state`` answers "may the router use it this run"; this answers the
    earlier question "is it a chat model". An embedding, decision, search,
    image or video deployment has no chat turn to answer, so probing it with one
    produces a 400 on every run (and can make a local server try to load a model
    that cannot fit). The registry ``mode`` is the primary claim, the price map
    is the reference when the registration is vague, and a decision-only
    endpoint list keeps a mislabelled chat row out of the ladder.
    """
    group = [row for row in rows if row["model_name"] == name]
    if not group:
        return False
    # LiteLLM selects a deployment inside the group after the router selects
    # its name. One compatible sibling cannot make a mixed group safe for
    # text, and a deployment with an explicit non-chat endpoint in the same
    # group can still receive a tier request, so keep that group out of chat
    # tiers altogether. Blocked siblings cannot receive traffic and are
    # ignored.
    active = [row for row in group if not (row.get("model_info") or {}).get("blocked")]
    if not active:
        return False
    if any(not capabilities.chat_admitted(row.get("model_info")) for row in active):
        return False
    for row in active:
        info = row.get("model_info") or {}
        mode = str(info.get("mode") or "chat").lower()
        if mode not in CHAT_MODES or is_batch(row) or is_decision(row):
            return False
        if _specialized_kind(row, catalog):
            return False
        entry = catalog_entry(
            str((row.get("litellm_params") or {}).get("model") or ""), catalog
        )
        if isinstance(entry, dict):
            upstream = str(entry.get("mode") or "").lower()
            if upstream and upstream not in CHAT_MODES:
                return False
    return True


def flaky_deployments(samples: dict[str, list[str]]) -> list[str]:
    """Deployments that both answered and rate-limited in the sample window.

    A consistently failing deployment is not flaky: blocking it would remove a
    deployment that is merely down, and it may recover without intervention.
    """
    return sorted(
        model_id
        for model_id, states in samples.items()
        if "ok" in states and "rate_limited" in states
    )


def stable_deployments(samples: dict[str, list[str]]) -> set[str]:
    """Deployments that answered every sample; only these can absorb traffic."""
    return {
        model_id
        for model_id, states in samples.items()
        if states and all(state == "ok" for state in states)
    }


def score(variants: dict, effort: str):
    """``(index, index per blended dollar, entry)`` for one effort."""
    entry = variants.get(effort) or variants.get("max")
    if not entry or not entry.get("index") or not entry.get("in") or not entry.get("out"):
        return None
    blended = (entry["in"] + entry["out"]) / 2
    return entry["index"], entry["index"] / blended, entry


def card_declares_free(row: dict) -> bool:
    """The model card explicitly declares a free tier (never by name suffix).

    Follows ADR 0003: judge free-tier status only from explicit ``model_info``
    markers (``is_free``, ``"free"`` tag) or explicitly zero input and output
    token prices on the card, never from a ``:free`` name suffix.
    """
    info = row.get("model_info") or {}
    if info.get("is_free") is True:
        return True
    tags = {str(tag).lower() for tag in (info.get("tags") or [])}
    if "free" in tags:
        return True
    params = row.get("litellm_params") or {}
    for source in (info, params):
        pin = source.get("input_cost_per_token")
        pout = source.get("output_cost_per_token")
        if (
            isinstance(pin, (int, float))
            and not isinstance(pin, bool)
            and isinstance(pout, (int, float))
            and not isinstance(pout, bool)
            and pin == 0
            and pout == 0
        ):
            return True
    return False


def declares_free(row: dict) -> bool:
    """The deployment says it is free, in words rather than in numbers.

    OpenRouter free tiers carry a ``:free`` upstream suffix; an operator can also
    tag a deployment ``is_free`` or ``free`` in ``model_info``.
    """
    info = row.get("model_info") or {}
    upstream = str((row.get("litellm_params") or {}).get("model") or "").lower()
    tags = {str(tag).lower() for tag in (info.get("tags") or [])}
    return upstream.endswith(":free") or info.get("is_free") is True or "free" in tags


def declared_free_models(rows: list[dict]) -> set[str]:
    """Groups whose every reachable deployment *declares* itself free.

    A declaration is not proof of cost: a ``:free`` suffix or tag can remain
    while a provider configuration still bills the call. This is used for the
    ``free_gaps`` report; tier ordering uses the measured ``free_models``.
    """
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["model_name"], []).append(row)
    found = set()
    for name, deployments in groups.items():
        live = [
            row for row in deployments
            if not (row.get("model_info") or {}).get("blocked")
        ] or deployments
        if all(declares_free(row) for row in live):
            found.add(name)
    return found


def free_models(rows: list[dict], observed: dict | None = None) -> set[str]:
    """Model groups a probe actually measured as free.

    A registration marker alone is not enough: SpendLogs shows a ``:free``
    group can still be billed depending on provider configuration. Only a
    probe's ``usage.cost == 0`` -- with zero ``cost_details`` when they are
    present -- adds a group. A paid
    call vetoes it even when the marker says free. One free call proves only one
    deployment, so a multi-deployment group needs the marker to confirm that all
    of its routes are free; ``gpt-6-luna`` has both zero-cost and paid rows.
    Unknown usage is not free.
    """
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["model_name"], []).append(row)

    observed = observed or {}
    free = set()
    for name, deployments in groups.items():
        seen = observed.get(name)
        if isinstance(seen, dict):
            seen = seen.get("free")
        if seen is not True:
            continue
        live = [
            row for row in deployments
            if not (row.get("model_info") or {}).get("blocked")
        ] or deployments
        if all(declares_free(row) for row in live) or len(live) == 1:
            free.add(name)
    return free


# A decision model answers a schema of typed questions in one forward pass and
# returns calibrated probabilities. It is not a chat or streaming model, so it
# can never fill a routing tier however cheap it is.
DECISION_MODES = {"decision", "decisions", "evaluation"}
DECISION_ENDPOINTS = ("/v1/decisions", "/decisions", "/v1/systemone", "/systemone")
DECISION_WORDS = ("decision model",)


def is_decision(row: dict) -> bool:
    """The registration says this model decides rather than chats.

    A chat model can also expose a decisions endpoint (``gpt-6-luna`` lists
    ``/v1/chat/completions`` and ``/v1/decisions``), so an endpoint alone proves
    nothing: the decision endpoints have to be the model's whole surface.
    """
    info = row.get("model_info") or {}
    if str(info.get("mode") or "").lower() in DECISION_MODES:
        return True
    endpoints = [str(e).lower() for e in (info.get("supported_endpoints") or [])]
    if any(marker in " ".join(endpoints) for marker in DECISION_ENDPOINTS) and not any(
        "chat/completions" in endpoint for endpoint in endpoints
    ):
        return True
    text = f"{info.get('description') or ''} {info.get('availability') or ''}".lower()
    return any(word in text for word in DECISION_WORDS) and "not a chat" in text


def _input_price(source: dict) -> float | None:
    """Read a numeric input token price without treating missing data as free."""
    value = source.get("input_cost_per_token")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _total_price(source: dict) -> float | None:
    """Sum available numeric input and output token prices, or None when neither exists."""
    values = [
        source.get("input_cost_per_token"),
        source.get("output_cost_per_token"),
    ]
    known = [
        float(value) for value in values
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    return sum(known) if known else None


def model_price(row: dict, rows: list[dict], catalog: dict | None = None) -> float | None:
    """Original input price per token, before any free-tier discount.

    Registration is the first source, but it is not always complete: a free
    variant deliberately records zero, and a guest may never have been priced.
    The paid sibling of a free variant, the LiteLLM price map, and the provider
    route price written at registration are tried in that order, so zero never
    stands in for "unknown" and the free label never manufactures a winner.
    """
    info = row.get("model_info") or {}
    params = row.get("litellm_params") or {}
    for source in (info, params):
        original = source.get("original_input_cost_per_token")
        if isinstance(original, (int, float)) and not isinstance(original, bool):
            return float(original)
    own = _input_price(params)
    if own is None:
        own = _input_price(info)
    if own is not None and (own > 0 or not declares_free(row)):
        return own

    name = row["model_name"]
    base = name.removesuffix(":free")
    if base != name:
        siblings = [
            candidate for candidate in rows
            if candidate["model_name"] == base
            and not declares_free(candidate)
        ]
        prices = [
            price for candidate in siblings
            if (price := _input_price(candidate.get("litellm_params") or {}))
            and price > 0
        ]
        if prices:
            return min(prices)

    upstream = str(params.get("model") or "")
    for entry in (catalog_entry(upstream, catalog), (catalog or {}).get(base)):
        if not isinstance(entry, dict):
            continue
        price = _input_price(entry)
        if price is None:
            price = _total_price(entry)
        if price is not None and price > 0:
            return price
    return own if own is not None and not declares_free(row) else None


def decision_index(name: str, scores: dict | None) -> float | None:
    """Measured Decision Index for a group, including its decision base."""
    if not scores:
        return None
    base = name.removesuffix(":free")
    keys = [name, base]
    for suffix in ("-decisions", "-decision"):
        if base.endswith(suffix):
            keys.append(base[: -len(suffix)])
    for key in keys:
        value = scores.get(key)
        if isinstance(value, dict):
            value = value.get("score")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


SPECIALIZED_MODES = {
    "image_generation": "image",
    "video_generation": "video",
    "audio_generation": "audio",
    "audio_speech": "audio",
    "audio_transcription": "audio",
    "speech": "audio",
    "transcription": "audio",
    "tts": "audio",
    "ocr": "ocr",
}
SPECIALIZED_OUTPUTS = {"image": "image", "video": "video", "audio": "audio"}
SPECIALIZED_KINDS = ("image", "video", "audio", "ocr")


def _specialized_kind(row: dict, catalog: dict | None = None) -> str | None:
    """The modality a row serves, from registration and then the price map.

    Transcription models are often registered as ``chat`` guests; the price
    map still calls them ``audio_transcription``, so that row is used rather
    than letting them disappear as context-below-floor chat models.
    """
    info = row.get("model_info") or {}
    kind = SPECIALIZED_MODES.get(str(info.get("mode") or "").lower())
    if kind:
        return kind
    for output in info.get("output_modalities") or []:
        kind = SPECIALIZED_OUTPUTS.get(str(output).lower())
        if kind:
            return kind
    entry = catalog_entry(
        str((row.get("litellm_params") or {}).get("model") or ""), catalog
    )
    if isinstance(entry, dict):
        return SPECIALIZED_MODES.get(str(entry.get("mode") or "").lower())
    return None


def row_kind(row: dict, catalog: dict | None = None) -> str:
    """The API family a deployment answers, as a name two edges can compare.

    A fallback only helps when the target can answer the request the source
    failed. A chat turn, an image generation, a video render, an embedding and
    a batch, decision or search call are different families, so an edge has to
    stay inside one: sending an image request to the cheapest chat model turns
    a retry into a 400. ``chat_capable`` asks the same question as a boolean;
    this keeps the family so a fallback graph can be checked edge by edge.
    """
    kind = _specialized_kind(row, catalog)
    if kind:
        return kind
    info = row.get("model_info") or {}
    registry = str(info.get("mode") or "").strip().lower()
    # Registration is a claim; a catalogue row that names a different family is
    # the reference, the same way ``chat_capable`` treats it. Without one, the
    # registration decides.
    entry = catalog_entry(
        str((row.get("litellm_params") or {}).get("model") or ""), catalog
    )
    reference = str((entry or {}).get("mode") or "").strip().lower()
    if registry in ("", "chat") and reference not in ("", "chat"):
        mode = reference
    else:
        mode = registry
    if mode == "batch" or is_batch(row):
        return "batch"
    if mode in DECISION_MODES or is_decision(row):
        return "decision"
    endpoints = [str(endpoint).lower() for endpoint in info.get("supported_endpoints") or []]
    endpoints += [
        str(endpoint).lower()
        for endpoint in (entry or {}).get("supported_endpoints") or []
    ]
    # Like ``is_decision``: a chat model may also expose ``/v1/search``, and
    # ``chat_capable`` admits it as text. Only a search-only surface is search.
    if mode == "search" or (
        any("/search" in endpoint for endpoint in endpoints)
        and not any("chat/completions" in endpoint for endpoint in endpoints)
    ):
        return "search"
    if mode.startswith("embedding"):
        return "embedding"
    # Any remaining non-chat registration mode is its own family. Calling it chat
    # would let a reranker or a responses deployment into a tier and let a
    # fallback edge cross into it, which is the 400 this family check exists to
    # prevent.
    if mode not in ("", "chat", "completion"):
        return mode
    return "chat"


def _resolution(values) -> float:
    """Smallest gap between adjacent measured values: the family's own step.

    Two scores that differ by less than that step are not measurably different
    on this family's scale, so the step is what a floor can be relaxed by. A
    family with a single measured value has no resolution, and its floor stays
    exact.
    """
    ordered = sorted({float(value) for value in values})
    gaps = [later - earlier for earlier, later in zip(ordered, ordered[1:])]
    return min(gaps) if gaps else 0.0


# What a non-chat family bills in, most specific first. A media run is priced
# per image or per second, not per token, so the token price the chat pool uses
# is not a price for these families and must not stand in for one.
MEDIA_UNITS = {
    "image": ("input_cost_per_image", "output_cost_per_image"),
    "video": ("output_cost_per_second", "cost_per_second", "input_cost_per_second"),
    "audio": ("input_cost_per_audio_per_second", "input_cost_per_audio_token"),
    "ocr": ("ocr_cost_per_page",),
}


def media_cost(rows_for_model: list[dict], kind: str) -> tuple[str, float] | None:
    """``(unit, price)`` for one group, in the family's native unit.

    The cheapest deployment decides the group's price, and the unit is named so
    the programme never adds a per-second bill to a per-image one.
    """
    for unit in MEDIA_UNITS.get(kind, ()):
        prices = []
        for row in rows_for_model:
            for source in (row.get("litellm_params") or {}, row.get("model_info") or {}):
                value = source.get(unit)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    prices.append(float(value))
        if prices:
            return unit, min(prices)
    return None


def media_plan(rows: list[dict], catalog: dict | None = None,
               scores: dict | None = None) -> tuple[dict, dict]:
    """Solve each non-chat family with the same programme as the chat pool.

    A media tier used to be ranked by a score-per-price ratio: a weighted sum
    with one weight, trading quality for price without saying so. It is now a
    linear programme like every other roster:

        minimise   expected USD per answered run
        s.t.       score >= the family's measured floor
                   success rate, when measured, prices the run

    The floor is one measured resolution step below the family's best score, so
    a model measurably below the top is infeasible rather than "cheaper". A
    candidate the programme has no price or score for cannot be placed by it and
    is reported, not ranked by a stand-in. The tier order is read off the
    programme itself: solve, take the winner, forbid it, solve again -- each step
    is the same programme, so no ordering rule exists outside it.

    A family whose scores nothing measured has no floor to apply; the programme
    then minimises cost alone, and the plan says ``price_only`` instead of
    presenting that order as a quality ranking.
    """
    from . import optimize
    grouped: dict[str, dict[str, list[dict]]] = {}
    for row in rows:
        kind = _specialized_kind(row, catalog)
        if kind:
            grouped.setdefault(kind, {}).setdefault(row["model_name"], []).append(row)
    scores = scores or {}
    found: dict[str, list[str]] = {}
    plans: dict[str, dict] = {}
    for kind in SPECIALIZED_KINDS:
        families = grouped.get(kind) or {}
        names = [
            name for name, deployments in families.items()
            if any(not (row.get("model_info") or {}).get("blocked")
                   for row in deployments)
        ]

        measured = {}
        for name in names:
            score = (scores.get(kind) or {}).get(name)
            if isinstance(score, dict):
                score = score.get("score")
            if isinstance(score, (int, float)) and not isinstance(score, bool):
                measured[name] = float(score)
        step = _resolution(measured.values())
        floor = max(measured.values()) - step if measured else None
        # A model with no measured score cannot claim a floor when the family has
        # one; a family nothing scored has no quality claim to make for any of its
        # members, which is what ``price_only`` reports.
        admissible = [
            name for name in names
            if floor is None or measured.get(name, float("-inf")) >= floor
        ]
        native = {name: media_cost(families[name], kind) for name in admissible}
        # The comparison happens in one unit: the one most of the family's
        # admissible members bill in. A member that only bills in another unit is
        # reported instead of being added to a bill of a different unit.
        units: dict[str, int] = {}
        for priced in native.values():
            if priced:
                units[priced[0]] = units.get(priced[0], 0) + 1
        unit = max(units, key=lambda name: units[name]) if units else None
        prices: list[float] = []
        unpriced: list[str] = []
        other_unit: list[str] = []
        for name in names:
            if name not in admissible:
                prices.append(0.0)
                continue
            priced = native[name]
            if priced is None:
                # A family with no native unit at all is priced per token, which
                # is then the only unit its members share. With a native unit in
                # play, a token price is a different unit, not a price here.
                token = model_price(families[name][0], rows, catalog)
                if token is not None and unit is not None:
                    # It has a price, just not in the family's unit: that is a
                    # different bill, not a cheaper one.
                    other_unit.append(name)
                    prices.append(0.0)
                    continue
                if token is None:
                    # No price source is not a price of zero: the objective cannot
                    # value this candidate, and inventing a cost would let it win.
                    unpriced.append(name)
                    prices.append(0.0)
                    continue
                prices.append(float(token))
                continue
            if priced[0] != unit:
                other_unit.append(name)
                prices.append(0.0)
                continue
            prices.append(priced[1])

        banned = [
            name not in admissible or name in unpriced or name in other_unit
            for name in names
        ]
        dims = {"score": [measured.get(name, 0.0) for name in names]} if measured else {}
        floors = {"score": floor} if measured else {}
        order: list[str] = []
        relaxed: list[str] = []
        while len(order) < len(names):
            goal = optimize.Goal(
                names=names, in_usd=prices, dims=dims, floors=floors,
                banned=banned,
            )
            picked = optimize.choose_pool({kind: goal}, {kind: 1.0}, relaxed=relaxed)
            if not picked or kind not in picked:
                break
            order.append(picked[kind])
            banned[names.index(picked[kind])] = True

        found[kind] = order
        plans[kind] = {
            "order": order,
            "floor": floor,
            "step": step if measured else None,
            "basis": "measured" if measured else "price_only",
            "unit": unit,
            "unpriced": sorted(unpriced),
            "other_unit": sorted(other_unit),
            "unscored": (
                sorted(set(names) - set(measured) - set(unpriced))
                if measured else []
            ),
            "below_floor": sorted(
                name for name, score in measured.items()
                if score < floor and name not in unpriced
            ) if measured else [],
            "relaxed": list(relaxed),
        }
    return found, plans


def specialized_models(rows: list[dict], catalog: dict | None = None,
                       scores: dict | None = None) -> dict[str, list[str]]:
    """The media tiers' member order, for the callers that only need the lists."""
    return media_plan(rows, catalog, scores)[0]


def mode_fate(family: str) -> str:
    """What this pool does with a registration mode, in one word.

    A complexity-router tier can only name a group a chat turn may be handed to,
    and the non-chat families that answer their own endpoint (image, video).
    Everything else is registered on purpose, callable by name, and never in a
    tier: embeddings, rerankers, search and decision schemas are different
    request shapes, and a batch group is the same chat model on another API.
    """
    family = str(family or "chat")
    if family in ("chat", "completion"):
        return "tiered"
    if family in ("image", "video"):
        return "media_tier"
    if family in ("audio", "ocr"):
        # The family is discovered and benchmarked, but the complexity router has
        # no tier for it: audio and OCR are called by name.
        return "media_report_only"
    if family == "batch":
        return "named_only:batch"
    return f"named_only:{family}"


def mode_report(rows: list[dict], catalog: dict | None = None,
                exclude=()) -> dict[str, dict]:
    """Every *effective* family, its group count, and what the pool does with it.

    The family is the one ``row_kind`` discovers, not the registered mode: a
    transcription model registered as ``chat`` is still an audio group, and
    counting registration modes would file it under chat and hide the fact that
    the family has no tier. Groups the caller does not route (the routers
    themselves and their aliases) are left out, so the counts describe capacity.
    """
    skip = set(exclude)
    groups: dict[str, set] = {}
    for row in rows:
        name = row["model_name"]
        if name in skip:
            continue
        groups.setdefault(row_kind(row, catalog), set()).add(name)
    return {
        family: {"groups": len(names), "fate": mode_fate(family)}
        for family, names in sorted(groups.items())
    }


def single_unit_groups(rows: list[dict], exclude=()) -> list[dict]:
    """Groups one cooldown away from answering "no deployments available".

    A group with a single live deployment has no spare unit: the provider's next
    429 puts that deployment in a cooldown and every call to the group fails for
    the whole window. Blocked siblings are counted, and the ones without this
    pool's markers are called out, because those were blocked by someone else and
    re-enabling them is not this pool's decision.
    """
    skip = set(exclude)
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        if row["model_name"] in skip:
            continue
        grouped.setdefault(row["model_name"], []).append(row)
    found = []
    for name, deployments in sorted(grouped.items()):
        live = [
            row for row in deployments
            if not (row.get("model_info") or {}).get("blocked")
        ]
        if len(live) != 1:
            continue
        blocked = len(deployments) - len(live)
        unmarked = sum(
            1 for row in deployments
            if (row.get("model_info") or {}).get("blocked")
            and not any(
                (row.get("model_info") or {}).get(marker)
                for marker in (
                    "auto_pool_triage_blocked",
                    "auto_pool_structure_blocked",
                    "auto_pool_live_failure_blocked",
                    "auto_pool_budget_blocked",
                )
            )
        )
        found.append({
            "model": name,
            "live": 1,
            "blocked": blocked,
            "blocked_without_marker": unmarked,
        })
    return found


def batch_models(rows: list[dict]) -> list[str]:
    """Registered groups that serve the batch API rather than a chat turn."""
    return sorted(
        name for name in {row["model_name"] for row in rows}
        if any(is_batch(row) for row in rows if row["model_name"] == name)
    )


def decision_models(rows: list[dict]) -> list[str]:
    """Groups that are decision models, reported instead of looking broken.

    They are legitimate to register and cheap to run, but a chat tier can never
    use one: the request shape is a decision schema, not a conversation. Naming
    them keeps them out of the "blocked model" bucket and out of every tier.
    """
    return sorted(
        name for name in {row["model_name"] for row in rows}
        if any(is_decision(row) for row in rows if row["model_name"] == name)
    )


def _agreed_price(rank: list[dict], field: str) -> float | int | None:
    """The numeric ``field`` every row states identically, else None.

    Compared by equality, not hashing: a malformed catalogue value such as a
    list is a disagreement, not a crash.
    """
    value = rank[0].get(field)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    return value if all(entry.get(field) == value for entry in rank) else None


def _price_uncontested(rank: list[dict], field: str) -> bool:
    """Whether no row can dispute ``field``: nobody states it, or all agree."""
    values = [entry.get(field) for entry in rank]
    return all(v is None for v in values) or _agreed_price(rank, field) is not None


def catalog_entry(upstream: str, catalog: dict | None) -> dict | None:
    """The external catalogue's row for a deployment's upstream model string.

    Registration metadata is written by whoever added the deployment, so an
    optimistic ``/v1/decisions`` in it is a claim, not a fact. The catalogue is
    the reference: it carries ``mode: evaluation`` for Jev and chat for the
    OpenRouter router, and that difference is exactly what decides whether a
    deployment can classify.
    """
    if not catalog or not upstream:
        return None
    stripped = upstream.removesuffix(":free")
    for key in (upstream, stripped):
        if key in catalog:
            return catalog[key]
    # A route may be registered under a provider prefix the catalogue spells
    # differently (``openai/gpt-x`` vs ``gpt-x``): match on the model tail.
    # Provider identity still bounds the fallback: ``provider/foo`` may use a
    # bare ``foo`` row, but never ``other/foo`` -- the same tail under another
    # provider can be a different model with a different modality.
    provider, _, tail = stripped.rpartition("/")
    # The provider is the last path segment: ``openrouter/openai/gpt-x`` is
    # served by ``openai``, so it may use OpenAI's catalogue row.
    provider = provider.rsplit("/", 1)[-1]
    # Evidence ranks by how much of the identity it shares: the provider's own
    # row, then a bare key (no provider to contradict, the historical
    # single-provider catalogue shape), then -- for a bare upstream -- a single
    # provider-qualified row. Insertion order never decides between ranks.
    same_provider, bare_key, bare_upstream = [], [], []
    for key, entry in catalog.items():
        # A null or otherwise non-mapping row is no evidence about any model;
        # the catalogue is loaded from JSON without validating its entries.
        if not isinstance(entry, dict):
            continue
        key_provider, _, key_tail = key.rpartition("/")
        if key_tail != tail:
            continue
        if not key_provider:
            bare_key.append(entry)
        elif not provider:
            bare_upstream.append(entry)
        elif key_provider.rsplit("/", 1)[-1] == provider:
            same_provider.append(entry)
    for rank in (same_provider, bare_key, bare_upstream):
        if not rank:
            continue
        # Rows that disagree on mode are a genuine ambiguity: returning the
        # first would classify one model by another's row, so catalogue order
        # would decide the answer.
        modes = {str(entry.get("mode") or "").lower() for entry in rank}
        if len(modes) != 1:
            return None
        # Rows that share a mode but list different endpoints keep their mode
        # evidence (a video row must still stay out of text tiers); only the
        # endpoint list is not a single trusted verdict, so it is dropped.
        mode = modes.pop()
        endpoints = {
            frozenset(str(e).lower() for e in entry.get("supported_endpoints") or ())
            for entry in rank
        }
        price_in, price_out = (
            _agreed_price(rank, field)
            for field in ("input_cost_per_token", "output_cost_per_token")
        )
        uncontested_in = _price_uncontested(rank, "input_cost_per_token")
        uncontested_out = _price_uncontested(rank, "output_cost_per_token")
        if len(endpoints) == 1 and uncontested_in and uncontested_out:
            # Endpoints agree and no row can dispute either price, so nothing
            # is disputed and ``rank[0]`` carries no price a different row
            # order would have hidden. Returning it verbatim keeps assertIs
            # identity for single-entry ranks and leaves agreed rows alone.
            return rank[0]
        merged: dict = {"mode": mode}
        # A token price is kept only when every row states the same one. If the
        # rows disagree the price is unmeasured: taking ``rank[0]``'s would let
        # catalogue order decide it again. The output price rides on the input
        # price, because ``model_price`` reads a lone output price as the input.
        if price_in is not None:
            merged["input_cost_per_token"] = price_in
        if price_out is not None and (
            price_in is not None
            or all(entry.get("input_cost_per_token") is None for entry in rank)
        ):
            merged["output_cost_per_token"] = price_out
        return merged
    return None


def supports_decisions(row: dict, catalog: dict | None = None) -> bool:
    """The deployment can answer a decision request, chat or not.

    ``is_decision`` answers a different question: whether the model is *only* a
    decision model, which is what keeps one out of every tier. A chat model that
    also exposes ``/v1/decisions`` (``gpt-6-luna``) is a perfectly good
    classifier, so the capability has to be read separately from the exclusion.

    When the external catalogue knows the upstream model, its verdict wins: a
    ``chat`` entry is not decision-capable however many endpoints the
    registration lists, and an ``evaluation``/``decision`` entry is.
    """
    info = row.get("model_info") or {}
    entry = catalog_entry((row.get("litellm_params") or {}).get("model") or "", catalog)
    if entry is not None:
        mode = str(entry.get("mode") or "").lower()
        if mode in DECISION_MODES:
            return True
        endpoints = [str(e).lower() for e in (entry.get("supported_endpoints") or [])]
        if mode or endpoints:
            # An explicit non-decision mode or endpoint list is a verdict. A
            # price-map row with only costs is not: it must not veto what the
            # registration says, or an unpriced entry would drop the model.
            return any(marker in " ".join(endpoints) for marker in DECISION_ENDPOINTS)
    if str(info.get("mode") or "").lower() in DECISION_MODES:
        return True
    endpoints = [str(e).lower() for e in (info.get("supported_endpoints") or [])]
    if any(marker in " ".join(endpoints) for marker in DECISION_ENDPOINTS):
        return True
    text = f"{info.get('description') or ''} {info.get('availability') or ''}".lower()
    return any(word in text for word in DECISION_WORDS) and "not a chat" in text


def decision_catalog(catalog: dict | None) -> list[dict]:
    """Upstream models the catalogue itself marks as decision-capable.

    This is how a supported classifier is *found* before anything is registered:
    the catalogue's ``mode`` is the reference, so a deployment only has to exist
    for the model to be usable.
    """
    out = []
    for key, entry in sorted((catalog or {}).items()):
        mode = str((entry or {}).get("mode") or "").lower()
        if mode not in DECISION_MODES:
            continue
        out.append({
            "model": key,
            "mode": mode,
            "max_input_tokens": (entry or {}).get("max_input_tokens"),
        })
    return out


def classifier_candidates(rows: list[dict], catalog: dict | None = None,
                          scores: dict | None = None) -> list[dict]:
    """Every group that can answer a decision request, and whether it can now.

    A decision model is reported as ``exclusive``; a chat model that also serves
    ``/v1/decisions`` is reported too, because it can classify even though it
    must never fill a tier. A measured Decision Index is carried along so the
    summary shows what the ordering was based on.
    """
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["model_name"], []).append(row)
    only = set(decision_models(rows))
    out = []
    for name, group in sorted(groups.items()):
        if not any(supports_decisions(row, catalog) for row in group):
            continue
        entry = {
            "model": name,
            "exclusive": name in only,
            "usable": any(
                not (row.get("model_info") or {}).get("blocked") for row in group
            ),
        }
        measured = decision_index(name, scores)
        if measured is not None:
            entry["decision_index"] = round(measured, 1)
        out.append(entry)
    return out


def decision_candidates(rows: list[dict], catalog: dict | None = None,
                        scores: dict | None = None, *,
                        cooled_ids=(), min_rpm: float | None = None,
                        unhealthy_groups=()) -> list[str]:
    """Every decision-capable group with an unblocked deployment, in preference order.

    The router asks one question -- which tier -- and a decision endpoint answers
    that in one cheap forward pass instead of a chat completion. Models that are
    only decisions come first; a chat model that also serves decisions is the
    second choice. Inside each class, a measured Artificial Analysis Decision
    Index score beats an unmeasured model, and measured models are ordered by
    score per original input dollar. A free tier is priced at its paid base, so
    zero price cannot manufacture a winner; only an equal value lets the
    actually-free deployment break the tie. Unmeasured models fall back to
    original input price, then name. The 128k solver floor does not apply: the
    classifier reads a short prompt, not the request.
    """
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["model_name"], []).append(row)
    only = set(decision_models(rows))
    unhealthy = set(unhealthy_groups or ())
    cooled = set(cooled_ids or ())
    demand = float(min_rpm) if isinstance(min_rpm, (int, float)) and not isinstance(min_rpm, bool) and min_rpm > 0 else 0.0
    capable = []
    for name, group in groups.items():
        if name in unhealthy:
            continue
        if not any(supports_decisions(row, catalog) for row in group):
            continue
        live = [
            row for row in group
            if not (row.get("model_info") or {}).get("blocked")
            and (row.get("model_info") or {}).get("id") not in cooled
        ]
        if not live:
            continue
        if demand > 0.0:
            capacity = group_rpm_capacity(rows, name, cooled_ids=cooled)
            if capacity is not None and capacity < demand:
                continue
            # Free-tier-only decision endpoints often enforce low hourly quotas
            # (~50/hr) without declaring an RPM ceiling; do not assign them to
            # an active router unless an explicit RPM capacity proves headroom.
            if capacity is None and all(card_declares_free(row) for row in live):
                continue
        capable.append(name)

    def rank(name: str):
        """Order decision candidates by exclusivity, measured value, price evidence and stable name."""
        group = groups[name]
        exclusive = name not in only
        measured = decision_index(name, scores)
        prices = [model_price(row, rows, catalog) for row in group]
        known = [price for price in prices if price is not None]
        price = min(known) if known else None
        free = any(declares_free(row) for row in group)
        unknown_price = price is None
        if measured is not None:
            value = measured / price if price and price > 0 else measured
            return (
                exclusive, 0, -value, -measured,
                unknown_price, 0 if free else 1,
                price if price is not None else float("inf"), name,
            )
        return (
            exclusive, 1, 0.0, 0.0,
            unknown_price, 0 if free else 1,
            price if price is not None else float("inf"), name,
        )

    return sorted(capable, key=rank)


def decision_classifier(rows: list[dict], catalog: dict | None = None,
                        scores: dict | None = None, *,
                        cooled_ids=(), min_rpm: float | None = None,
                        unhealthy_groups=()) -> str | None:
    """The first decision model this gateway could use as its classifier."""
    candidates = decision_candidates(
        rows, catalog, scores,
        cooled_ids=cooled_ids, min_rpm=min_rpm, unhealthy_groups=unhealthy_groups,
    )
    return candidates[0] if candidates else None


def free_gaps(rows: list[dict], scored, observed: dict | None = None) -> list[dict]:
    """Free groups the router cannot use yet, each with the reason.

    A free group only earns its place in a chain once the router can actually
    select it, so a group that is registered but blocked, below the context
    floor, or simply unmeasured would otherwise disappear without a trace.
    This reports them instead: the model name and why it is not in the pool.
    With probe observations, only a measured free group is reported; without
    them (reporting alone), the declaration is the only available signal.
    """
    free = (
        free_models(rows, observed) if observed is not None
        else declared_free_models(rows)
    )
    if not free:
        return []
    known = set(scored or ())
    gaps = []
    for name in sorted(free):
        if name in known:
            continue
        usable, reason = group_state(rows, name)
        gaps.append({"model": name, "reason": "unmeasured" if usable else reason})
    return gaps


def declared_effort(rows: list[dict], name: str) -> str | None:
    """The effort this group runs at when a request names none.

    Only a deployment-level ``reasoning_effort`` states it. Sibling deployments
    that disagree do not describe one default, so nothing is claimed then.
    """
    values = {
        (row.get("litellm_params") or {}).get("reasoning_effort")
        for row in rows if row["model_name"] == name
    }
    values.discard(None)
    values.discard("")
    return values.pop() if len(values) == 1 else None


def effort_floor(variants: dict) -> float | None:
    """Index at the weakest measured effort.

    A request that names no effort may be served at any rung, so the lowest one
    is the quality the router can actually promise on its default path.
    """
    indexes = [
        entry.get("index") for entry in (variants or {}).values()
        if entry.get("index")
    ]
    return min(indexes) if indexes else None


def serving_rung(rows: list[dict], name: str, variants: dict) -> tuple:
    """``(rung, effort, basis)`` for the rung the default path actually runs at.

    The default path carries no ``tier_model_configs`` entry, so it runs at the
    model's own default effort. A declared deployment default is scored at that
    rung; without one the model is scored at its measured floor. The price comes
    from the same rung, so a cheap-looking higher rung cannot disguise the cost
    of the one that will really serve the request.
    """
    effort = declared_effort(rows, name)
    entry = variants.get(effort) if effort else None
    if entry and (entry.get("index") is not None or entry.get("dims")):
        return entry, effort, "declared"
    rungs = [
        (key, value) for key, value in (variants or {}).items()
        if value.get("index") is not None or value.get("dims")
    ]
    if not rungs:
        return None, None, "unmeasured"

    def weakest(item):
        # The serving promise is the weakest measured rung. An aggregate
        # index and a construct vector are different scales, so each rung is
        # keyed by its own weakest coordinate and the scales are never added.
        value = item[1]
        if value.get("index") is not None:
            return (0, float(value["index"]))
        dims = value.get("dims") or {}
        return (1, min(dims.values()) if dims else float("inf"))

    _, entry = min(rungs, key=weakest)
    return entry, None, "floor"


def unavailable_groups(rows: list[dict], cooled_ids=()) -> set[str]:
    """Groups whose availability is 0 this tick (ADR 0002: those get x = 0).

    A group is unavailable when every deployment is blocked, or every unblocked
    deployment is in a provider cooldown (LiteLLM then answers "No deployments
    available"). Cooldown is a temporary availability of zero, not a missing
    score, so it is compiled to the same bound as a block before the price
    program runs.
    """
    cooled = set(cooled_ids or ())
    grouped: dict[str, list[dict]] = {}
    for row in rows or []:
        name = row.get("model_name")
        if name:
            grouped.setdefault(name, []).append(row)
    dead = set()
    for name, group in grouped.items():
        live = [
            row for row in group
            if not (row.get("model_info") or {}).get("blocked")
            and (row.get("model_info") or {}).get("id") not in cooled
        ]
        if group and not live:
            dead.add(name)
    return dead


def live_units(rows: list[dict], cooled_ids=()) -> dict[str, int]:
    """Unblocked, not-cooled deployment counts per group.

    A group present with a count of 0 is known-empty, which is different from a
    group the roster does not describe (unknown, counted as one by
    :func:`auto_router_pool.tiers.redundant`).
    """
    cooled = set(cooled_ids or ())
    units: dict[str, int] = {}
    for row in rows or []:
        name = row.get("model_name")
        info = row.get("model_info") or {}
        if not name:
            continue
        units.setdefault(name, 0)
        if info.get("blocked") or info.get("id") in cooled:
            continue
        units[name] += 1
    return units


def _priced_rung(rung: dict) -> bool:
    """Whether both token prices of a rung were measured."""
    return all(
        isinstance(rung.get(key), (int, float))
        and not isinstance(rung.get(key), bool)
        and math.isfinite(float(rung[key]))
        for key in ("in", "out")
    )


def _solve_serving_quality(rows, candidates, unavailable, quality_floors,
                           floor=None, preferred=(), vision=(),
                           capability=False, quota=None, free_models=()):
    """Solve serving selection with cost-first, explicit MILP tie objectives.

    The programme minimises measured run cost, then applies ordered secondary
    objectives supplied by the caller. The solver pins each optimum exactly;
    no price epsilon or score-as-price substitution is used. With
    ``capability``, each quality dimension is judged at the model's best
    rung while cost stays at the serving rung: the floor is the budget
    role's best-rung index, so a model can prove it at its best rung even
    when its serving rung sits below it.

    A serving rung with no measured price is banned, not free: pricing it
    at zero made an unpriced model the cheapest classifier and default on
    2026-12-29, ahead of every priced model that proved the same floor.
    A model the caller measured as free is the exception, on the same
    terms as tier membership.
    """
    records = []
    unavailable_names = set(unavailable or ())
    # A group whose every deployment is blocked answers 403, whatever its
    # ladder says. On 2026-12-29 such a group was selected as classifier
    # and default, so every request fell back. Registry evidence bans it
    # here, in the program, not by hoping the caller listed it.
    deployments: dict[str, list[dict]] = {}
    for row in rows or ():
        if isinstance(row, dict) and row.get("model_name"):
            deployments.setdefault(row["model_name"], []).append(row)
    all_blocked = {
        name for name, group in deployments.items()
        if group and all(
            (row.get("model_info") or {}).get("blocked") for row in group)
    }
    requested = dict(quality_floors or {})
    if floor is not None:
        current = requested.get("index")
        requested["index"] = max(float(floor), float(current)) if current is not None else float(floor)
    for name, variants in (candidates or {}).items():
        rung, effort, basis = serving_rung(rows, name, variants)
        if rung is None:
            continue
        values = {}
        missing = False
        rung_dims = rung.get("dims") or {}
        for dimension in requested:
            if capability:
                measured = [
                    variant.get("index") if dimension == "index"
                    else (variant.get("dims") or {}).get(dimension)
                    for variant in (variants or {}).values()
                ]
                measured = [
                    float(item) for item in measured
                    if isinstance(item, (int, float))
                    and not isinstance(item, bool) and math.isfinite(float(item))
                ]
                value = max(measured) if measured else None
            else:
                value = rung.get("index") if dimension == "index" else rung_dims.get(dimension)
            if not isinstance(value, (int, float)) or isinstance(value, bool) \
                    or not math.isfinite(float(value)):
                missing = True
            else:
                values[dimension] = float(value)
        records.append((name, rung, effort, basis, values, missing))
    if not records:
        return None
    names = [item[0] for item in records]
    rungs = [(item[1], item[2], item[3]) for item in records]
    costs = [split_cost(item[1]) for item in records]
    free = set(free_models or ())
    banned = [
        item[5] or item[0] in unavailable_names or item[0] in all_blocked
        or (item[0] not in free and not _priced_rung(item[1]))
        for item in records
    ]
    dims = {
        dimension: [item[4].get(dimension, 0.0) for item in records]
        for dimension in requested
    }
    floors = dict(requested)
    primary = optimize.Goal(
        names=names,
        in_usd=[value[0] for value in costs],
        out_usd=[value[1] for value in costs],
        reason_usd=[value[2] for value in costs],
        dims=dims, floors=floors, banned=banned,
        quota=[(quota or {}).get(name, 1.0) if quota else 1.0 for name in names],
    )
    chosen = optimize.choose(primary)
    if chosen is None:
        return None
    objectives = []
    index_values = [item[1].get("index") or 0.0 for item in records]
    objectives.append([-value for value in index_values])
    if vision:
        vision_values = [1.0 if name in set(vision) else 0.0 for name in names]
        objectives.append([-value for value in vision_values])
    if preferred:
        order = {name: position for position, name in enumerate(preferred)}
        objectives.append([float(order.get(name, len(order))) for name in names])
    chosen = optimize.choose(primary, objectives=objectives)
    if chosen is None:
        return None
    return names[chosen], rungs[chosen]


def pick_default(rows: list[dict], candidates: dict[str, dict], preferred,
                 floor: float | None = None, unavailable=(), quality_floors=None,
                 quota=None, instruction_floor: float | None = None,
                 free_models=()) -> tuple:
    """Cheapest model that still meets the roster's quality floor.

    The programme is the same one ``roles`` solves::

        minimise   run cost of the default path
        s.t.       index[serving rung] >= floor
                   availability[model] > 0

    ``floor`` is the budget role's measured index -- the quality the pool
    already promises on its cheapest tier -- so no price or model name is
    written into the policy. Choosing by index instead turns every request the
    classifier cannot place into the most expensive call in the pool; the
    default must be good enough, not the frontier. Ties break towards the higher
    index, then towards the caller's preference order. When nothing reaches the
    floor, the programme is infeasible rather than silently relaxing it. A model in
    cooldown or with no live deployment is fixed at x = 0 and is never chosen;
    if no candidate remains, the slot is infeasible.
    """
    # ``unavailable`` may be a one-shot iterator and is read by both the
    # strict solve and the relaxed solve; freeze it once so the relaxed
    # solve cannot admit a group the strict solve barred.
    unavailable = frozenset(unavailable or ())
    hard_quality_floors = dict(quality_floors or {})
    if instruction_floor is not None:
        # The instruction coordinate is the floor. Keeping the aggregate
        # floor beside it would bar every construct-measured model for
        # lacking an index, which is the discard ADR 0026 removed.
        floor = None
        quality_floors = {
            **hard_quality_floors,
            "instruction": max(
                float(instruction_floor),
                float(hard_quality_floors.get("instruction") or float("-inf")),
            ),
        }
    solved = _solve_serving_quality(
        rows, candidates, unavailable, quality_floors, floor=floor,
        preferred=preferred, quota=quota, free_models=free_models,
    )
    if solved is None and (floor is not None or instruction_floor is not None):
        # Same unreachable-floor case as the classifier: retaining an
        # incumbent default whose deployments are all blocked refuses every
        # router, so relax deliberately to the cheapest model whose best
        # rung still proves the floor. Never the highest index.
        solved = _cheapest_sufficient(
            rows, candidates, unavailable, floor, quality_floors,
            preferred=preferred, quota=quota,
            hard_quality_floors=hard_quality_floors,
            free_models=free_models,
        )
        if solved is not None:
            name, (rung, effort, _basis) = solved
            return name, {"basis": "relaxed_quality_floor", "effort": effort,
                          "index": (round(rung["index"], 1)
                                    if rung.get("index") is not None else None),
                          "quality_floor": (
                              round(float(floor), 2) if floor is not None else None
                          ),
                          "instruction_floor": instruction_floor}
    if solved is None:
        return "", {"basis": "infeasible", "effort": None, "index": None}
    name, (rung, effort, basis) = solved
    return name, {"basis": basis, "effort": effort,
                  "index": (round(rung["index"], 1)
                            if rung.get("index") is not None else None)}


def group_rpm_capacity(rows: list[dict], name: str, cooled_ids=()) -> float | None:
    """Total bounded RPM across live deployments of ``name``, or ``None`` if unbounded.

    A deployment that is blocked or cooling down contributes no live capacity.
    If any live deployment leaves ``rpm`` unset in both ``model_info`` and
    ``litellm_params``, the group has no declared RPM ceiling and ``None`` is
    returned so demand filtering does not exclude it. Returns ``0.0`` when no
    live deployment exists.
    """
    cooled = set(cooled_ids or ())
    total = 0.0
    live = 0
    for row in rows or ():
        if row.get("model_name") != name:
            continue
        info = row.get("model_info") or {}
        if info.get("blocked") or info.get("id") in cooled:
            continue
        live += 1
        params = row.get("litellm_params") or {}
        rpm = info.get("rpm")
        if rpm is None:
            rpm = params.get("rpm")
        if not isinstance(rpm, (int, float)) or isinstance(rpm, bool) or rpm <= 0:
            return None
        total += float(rpm)
    return total if live else 0.0


def classifier_demand_rpm(measured_limits: dict | None, router_names) -> float:
    """Total observed peak RPM across managed routers from ``measured_limits``.

    LiteLLM invokes the LLM classifier on every router request with
    ``disable_fallbacks=True`` and ``num_retries=0``, so the classifier group
    must sustain the combined peak RPM of the routers it serves. Reading the
    already-measured router groups from ``measured_limits`` reuses the exact
    60/120/300 s sliding-window ceiling with no extra database query.
    """
    total = 0.0
    for name in set(router_names or ()):
        entry = (measured_limits or {}).get(name) or {}
        rpm = entry.get("rpm")
        if isinstance(rpm, (int, float)) and not isinstance(rpm, bool) and rpm > 0:
            total += float(rpm)
    return total


def _classifier_blocker(rows, candidates, unavailable, vision,
                        free_models=()) -> str:
    """Name the constraint that left the classifier program with no answer.

    Re-solves with the quality floors lifted and only availability kept: if
    that is feasible the quality floor was the blocker, otherwise nothing
    admissible remained (every candidate unavailable, unscored or
    unmeasured). Since ADR 0022 an unreachable index floor is relaxed to
    the cheapest sufficient model, so ``quality_floor`` now surfaces only
    when no index floor was given and the dimension floors alone are
    unsatisfiable.
    """
    lifted = _solve_serving_quality(
        rows, candidates, unavailable, None, vision=vision,
        free_models=free_models,
    )
    return "quality_floor" if lifted is not None else "availability"


def select_classifier(rows: list[dict], candidates: dict[str, dict],
                      floor: float | None = None, unavailable=(), quality_floors=None,
                      min_rpm: float | None = None,
                      cooled_ids=(), quota=None,
                      instruction_floor: float | None = None,
                      free_models=()) -> tuple[str | None, dict]:
    """Select the cheapest viable classifier and report capacity-constraint status.

    The classifier reads a rubric and follows it, so its quality floor is
    the instruction construct floor of the budget tier when the caller
    measured one. A model with no instruction measurement cannot prove it
    can follow the rubric, however strong its aggregate index is, and a
    construct-measured model with no aggregate index can prove it directly.
    The aggregate ``floor`` remains for callers whose roster measured only
    the composite.

    Classification runs on every request with ``disable_fallbacks=True``, so a
    model group whose bounded live RPM falls below ``min_rpm`` trips
    ``RouterRateLimitError`` and opens the classifier circuit breaker. When
    ``min_rpm`` is positive and registry rows are present, candidates whose
    bounded live RPM is below ``min_rpm`` are excluded first; if no candidate
    meets the demand floor, the solver deliberately relaxes only the RPM
    constraint and reports ``capacity_relaxed=True`` along with ``required_rpm``
    and the relaxed constraint name so callers can distinguish a demand-safe
    choice from a relaxed fallback. Vision is a tie-break, not a requirement.

    An unreachable index floor is relaxed deliberately to the cheapest
    sufficient model (ADR 0022) and reported as
    ``relaxed_constraint="quality_floor"``. When no model is chosen at all
    nothing was relaxed: the note carries ``capacity_status="infeasible"``,
    ``capacity_relaxed=False``, no ``relaxed_constraint``, and
    ``infeasible_constraint`` naming the true blocker (``quality_floor``
    or ``availability``). ``relaxed_constraint="min_rpm"`` is reported only
    when a model was actually chosen by dropping ``min_rpm``.
    """
    # ``unavailable`` may be a one-shot iterator and is read by several
    # solves (capacity-barred, relaxed, blocker); freeze it once so none
    # sees it drained and admits a barred group.
    unavailable = frozenset(unavailable or ())
    hard_quality_floors = dict(quality_floors or {})
    if instruction_floor is not None:
        # The instruction coordinate is the floor, for the same reason as
        # in pick_default: an aggregate floor beside it bars the
        # construct-measured models this selection exists to admit.
        floor = None
        quality_floors = {
            **hard_quality_floors,
            "instruction": max(
                float(instruction_floor),
                float(hard_quality_floors.get("instruction") or float("-inf")),
            ),
        }
    vision = {
        row["model_name"] for row in rows or []
        if (row.get("model_info") or {}).get("supports_vision")
    }
    demand = float(min_rpm) if (min_rpm is not None and min_rpm > 0) else 0.0
    if demand > 0 and rows:
        capacity_banned = set(unavailable or ())
        for name in candidates or ():
            cap = group_rpm_capacity(rows, name, cooled_ids=cooled_ids)
            if cap is not None and cap < demand:
                capacity_banned.add(name)
        solved = _solve_serving_quality(
            rows, candidates, capacity_banned, quality_floors, floor=floor, vision=vision, quota=quota, free_models=free_models,
        )
        if solved is not None:
            model = solved[0]
            cap = group_rpm_capacity(rows, model, cooled_ids=cooled_ids)
            return model, {
                "required_rpm": round(demand, 2),
                "capacity_rpm": None if cap is None else round(cap, 2),
                "capacity_status": "unbounded" if cap is None else "satisfied",
                "capacity_relaxed": False,
            }
        relaxed = _solve_serving_quality(
            rows, candidates, unavailable, quality_floors, floor=floor, vision=vision, quota=quota, free_models=free_models,
        )
        if relaxed is None and (floor is not None or instruction_floor is not None):
            # The budget floor itself is unreachable at serving effort (every
            # cheap group blocked, the survivors' floor rungs below it).
            # Refusing every router leaves the stale live config serving, so
            # relax the quality floor deliberately: the cheapest model
            # whose best rung still proves the floor classifies until a
            # cheap group returns. Never the highest index.
            relaxed = _cheapest_sufficient(
                rows, candidates, unavailable, floor, quality_floors,
                vision=vision, quota=quota,
                hard_quality_floors=hard_quality_floors,
                free_models=free_models,
            )
            if relaxed is not None:
                model = relaxed[0]
                cap = group_rpm_capacity(rows, model, cooled_ids=cooled_ids)
                return model, {
                    "required_rpm": round(demand, 2),
                    "capacity_rpm": None if cap is None else round(cap, 2),
                    "capacity_status": "relaxed",
                    "capacity_relaxed": True,
                    "relaxed_constraint": "quality_floor",
                    "quality_floor": (round(float(floor), 2) if floor is not None else None),
                }
        if relaxed is None:
            return None, {
                "required_rpm": round(demand, 2),
                "capacity_rpm": None,
                "capacity_status": "infeasible",
                "capacity_relaxed": False,
                "infeasible_constraint": _classifier_blocker(
                    rows, candidates, unavailable, vision,
                    free_models=free_models),
            }
        model = relaxed[0]
        cap = group_rpm_capacity(rows, model, cooled_ids=cooled_ids)
        return model, {
            "required_rpm": round(demand, 2),
            "capacity_rpm": None if cap is None else round(cap, 2),
            "capacity_status": "relaxed",
            "capacity_relaxed": True,
            "relaxed_constraint": "min_rpm",
        }
    solved = _solve_serving_quality(
        rows, candidates, unavailable, quality_floors, floor=floor, vision=vision, quota=quota, free_models=free_models,
    )
    if solved is None and (floor is not None or instruction_floor is not None):
        solved = _cheapest_sufficient(
            rows, candidates, unavailable, floor, quality_floors,
            vision=vision, quota=quota,
            hard_quality_floors=hard_quality_floors,
            free_models=free_models,
        )
        if solved is not None:
            model = solved[0]
            cap = (
                None if not rows
                else group_rpm_capacity(rows, model, cooled_ids=cooled_ids)
            )
            return model, {
                "required_rpm": round(demand, 2),
                "capacity_rpm": None if cap is None else round(cap, 2),
                "capacity_status": "relaxed",
                "capacity_relaxed": True,
                "relaxed_constraint": "quality_floor",
                "quality_floor": (round(float(floor), 2) if floor is not None else None),
            }
    model = None if solved is None else solved[0]
    cap = (
        None
        if (model is None or not rows)
        else group_rpm_capacity(rows, model, cooled_ids=cooled_ids)
    )
    blocker = (
        {"infeasible_constraint": _classifier_blocker(
            rows, candidates, unavailable, vision,
            free_models=free_models)}
        if model is None else {}
    )
    return model, {
        "required_rpm": round(demand, 2),
        "capacity_rpm": None if cap is None else round(cap, 2),
        "capacity_status": "infeasible" if model is None else "unconstrained",
        "capacity_relaxed": False,
        **blocker,
    }


def _cheapest_sufficient(rows, candidates, unavailable, floor=None,
                         quality_floors=None, preferred=(), vision=(), quota=None,
                         hard_quality_floors=None, free_models=()):
    """Cheapest available candidate whose best rung proves the floor.

    Relaxing an unreachable floor to the highest serving index put the
    frontier model on every classification and every default-path
    request. The relaxed programme instead keeps the floor as a
    capability constraint judged at each model's best rung and still
    minimises serving cost, so the cheapest sufficient model serves.
    When no available model proves the floor at any rung, the floor is
    dropped deliberately and the cheapest available model serves: the
    slot must not stay empty, and cost still comes first.
    """
    solved = _solve_serving_quality(
        rows, candidates, unavailable, quality_floors, floor=floor,
        preferred=preferred, vision=vision, capability=True, quota=quota,
        free_models=free_models,
    )
    if solved is not None:
        return solved
    return _solve_serving_quality(
        rows, candidates, unavailable, hard_quality_floors or None,
        preferred=preferred, vision=vision, quota=quota,
        free_models=free_models,
    )


def pick_classifier(rows: list[dict], candidates: dict[str, dict],
                    floor: float | None = None, unavailable=(), quality_floors=None,
                    min_rpm: float | None = None, cooled_ids=(), quota=None,
                    free_models=()) -> str | None:
    """Cheapest model that can still read the classifier rubric and sustain demand."""
    model, _ = select_classifier(
        rows, candidates, floor=floor, unavailable=unavailable,
        quality_floors=quality_floors, min_rpm=min_rpm, cooled_ids=cooled_ids,
        quota=quota, free_models=free_models,
    )
    return model


def pick_micro(candidates: dict[str, dict], taken=(), limit: int = 2, effort: str = "low", quota=None):
    """Cheapest remaining candidates, so light tiers need no supplied list.

    A light tier exists to be cheap and fast, so the small models are the ones
    the pool already proved usable and that cost least for an extraction-sized
    run. Input and output prices enter separately (``assign.cost``): a light
    tier is mostly prompt, so a low output price alone proves nothing.
    """
    skip = set(taken)
    priced = []
    for name, variants in candidates.items():
        if name in skip:
            continue
        result = score(variants, effort)
        if result:
            index, _, entry = result
        else:
            # A construct-measured model with no aggregate index is measured
            # evidence for a light tier. Its weakest construct coordinate is
            # the tie-break level; it is never averaged into a composite.
            entry = (variants or {}).get(effort) or (variants or {}).get("max")
            if not entry or not entry.get("dims"):
                continue
            if entry.get("in") is None or entry.get("out") is None:
                continue
            index = min(entry["dims"].values())
        scarcity = (quota or {}).get(name, 1.0) if quota else 1.0
        if scarcity is None or scarcity == float('inf'):
            continue
        priced.append((name, cost(entry) * scarcity, index))
    priced.sort(key=lambda item: (item[1], -item[2]))
    return [name for name, _, _ in priced[:limit]]
