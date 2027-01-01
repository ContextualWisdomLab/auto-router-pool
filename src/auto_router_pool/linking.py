"""Equipercentile linking of external benchmarks onto the AA scale.

Every benchmark measures one construct. Artificial Analysis tasks already
carry per-construct raw scores in the score cache; benchmarks AA does not
publish (SWE-bench Verified, Terminal-Bench 2.0, ...) enter through an
evidence file that records, per model, the score, who reported it (the
maker or a third party), the source, and the leaderboard distribution the
score was read against.

Linking is equipercentile and nothing else: the score percentile inside its
board distribution is mapped to the same percentile of the AA reference
distribution (model-level maximum Intelligence Index over the score cache).

The reference population is fixed. The evidence file pins the reference
distribution captured when the boards were collected
(``reference_population``), and linking uses that pinned population, not
whatever the score cache holds this tick. Adding a model to the cache or a
benchmark to the evidence file therefore cannot move an existing linked
value: a new benchmark is expressed on the fixed reference, the reference
is never re-estimated around it. The same pin carries the per-task score
distributions (``task_distributions``) captured with it, so the linked
value of an AA model measured on tasks but never given a composite index
is also derived from the fixed population, not from the live cache.
This is the fixed-reference-population principle only. It is not fixed-item parameter calibration: the raw data
are published scores, not item responses, so there are no item parameters
to fix or estimate, which is why equipercentile linking is the operation.
No score is rescaled by a fitted line and no construct is averaged with
another. A linked value is labelled linked, with its board size and
reporter, so it is never confused with a direct AA measurement. When the
dual-measured set (models present in both the board and the AA cache) is
small, that limit is recorded instead of hidden: the board percentile is
the operational link and the dual set is reported as its check.

Construct registry: a benchmark not listed here has no declared construct
and its evidence is refused, so a new benchmark enters by declaring what
it measures, not by naming a model.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

# benchmark -> construct it measures. AA task names are included so direct
# and linked evidence share one vocabulary.
CONSTRUCTS = {
    "swe-bench-verified": "coding",
    "swe-bench-multilingual": "coding",
    "swe-bench-pro-public": "coding",
    "terminal-bench-2.0": "agentic",
    "frontierCode20": "coding",
    "frontierCode": "coding",
    "livecodebench": "coding",
    "scicode": "coding",
    "terminalBench41": "agentic",
    "terminalBench40": "agentic",
    "terminalBench21": "agentic",
    "terminalbenchHard": "agentic",
    "tau2": "agentic",
    "tauBanking": "agentic",
    "gpqa": "science",
    "hle": "reasoning",
    "hleDiamond": "reasoning",
    "critpt": "reasoning",
    "aime25": "reasoning",
    "ifbench": "instruction",
    "lcr": "instruction",
    "mmmuPro": "science",
    "gdpval": "knowledge",
    # Registered 2026-12-31 from live leaderboards; every value and its board
    # distribution was verified against the cited source the day it was added.
    # - spof-bench: SPOF-Bench v0.7 Core Base-64 (arXiv:2612.46406,
    #   https://spof-bench.uairi.org/models): tool-calling agents under a
    #   matched probe budget uncover and manage hidden single points of
    #   failure -- multi-round agentic operations, the same construct family
    #   as terminal-bench and tau2. Backup Selectivity (pp) is the board metric.
    # - ifeval: instruction following, Open LLM Leaderboard v2 frozen board
    #   (https://huggingface.co/datasets/open-llm-leaderboard/contents).
    # - mmlu-pro: broad knowledge, same HF v2 board.
    # - bbh: multi-step reasoning, same HF v2 board.
    # - longbench-v2: long-context comprehension (8k-2M word documents),
    #   evidence-only -- its construct has no tier dimension, so it is recorded
    #   but never admits a rung.
    # - multi-challenge: multi-turn instruction following and context retention.
    # All except longbench-v2 map directly to an existing construct; none
    # introduces a new tier dimension or merges existing ones.
    "spof-bench": "agentic",
    "longbench-v2": "longbench-v2",
    "multi-challenge": "instruction",
    "ifeval": "instruction",
    "mmlu-pro": "knowledge",
    "bbh": "reasoning",
}

EVIDENCE_FILENAME = "auto-pool-benchmark-evidence.json"


def _percentile_rank(sorted_values: list[float], value: float) -> float:
    """Midpoint percentile rank of value inside a sorted distribution."""
    below = sum(1 for item in sorted_values if item < value)
    equal = sum(1 for item in sorted_values if item == value)
    return (below + 0.5 * equal) / len(sorted_values)


def _quantile(sorted_values: list[float], percentile: float) -> float:
    """Linear-interpolated quantile; the equipercentile map itself."""
    position = percentile * (len(sorted_values) - 1)
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (position - low)


def equipercentile_link(score: float, board: list[float],
                        reference: list[float]) -> dict:
    """Link one benchmark score onto the reference scale by percentile.

    board is the full score distribution the score was read against and
    reference the AA reference distribution. Both must be non-trivial;
    a board of one certifies nothing.
    """
    board = sorted(float(item) for item in board
                   if isinstance(item, (int, float)) and math.isfinite(item))
    reference = sorted(float(item) for item in reference
                       if isinstance(item, (int, float)) and math.isfinite(item))
    if len(board) < 5 or len(reference) < 5 or not math.isfinite(score):
        raise ValueError("linking_distribution_too_small")
    percentile = _percentile_rank(board, float(score))
    return {
        "linked_value": _quantile(reference, percentile),
        "percentile": percentile,
        "board_size": len(board),
        "reference_size": len(reference),
        "board_median": _quantile(board, 0.5),
        "reference_median": _quantile(reference, 0.5),
    }


def aa_reference(cache: dict) -> list[float]:
    """Model-level maximum AA Intelligence Index over the score cache."""
    values = []
    for entry in (cache or {}).values():
        if not isinstance(entry, dict):
            continue
        indices = [
            variant.get("index")
            for variant in (entry.get("variants") or {}).values()
            if isinstance(variant, dict)
            and isinstance(variant.get("index"), (int, float))
            and math.isfinite(variant["index"])
        ]
        if indices:
            values.append(float(max(indices)))
    return sorted(values)


def _slug(name: str) -> str:
    """AA cache slug for a gateway or benchmark model name."""
    return name.removesuffix(":free").split("/")[-1].replace(".", "-").lower()


def aa_evidence(rows: list[dict], cache: dict,
                base_models: dict | None = None,
                fixed_reference: list[float] | None = None,
                fixed_distributions: dict[str, list[float]] | None = None,
                ) -> dict[str, dict]:
    """Direct AA evidence per gateway group: index value and constructs.

    A group is measured when its AA entry carries any numeric task score or
    index. The value is the maximum variant index when one exists; a group
    measured only on tasks links its median construct percentile onto the
    index scale. That link is derived from the fixed population pinned in
    the evidence file (``fixed_reference`` and ``fixed_distributions``,
    from ``load_pinned_population``) so adding a model to the cache cannot
    move an existing linked value. With either pin present but the other
    missing or malformed there is no live fallback for the missing side:
    a composite-less group keeps a ``None`` value rather than a linked
    value rebuilt from the growing cache. Only with no pin at all does
    it fall back to the live cache, the same fallback a malformed pin
    gets in ``load_external_evidence``.
    """
    base_models = base_models or {}
    # Task-score distributions for linking a group that AA measured on
    # tasks but never gave a composite index: the pinned fixed population
    # when one is supplied, the live cache only as the no-pin fallback.
    # A pinned reference with no task pin must not mix the fixed scale
    # with live distributions, or cache growth moves the linked value.
    distributions: dict[str, list[float]] = {}
    if fixed_distributions is not None:
        distributions = {task: sorted(values)
                         for task, values in fixed_distributions.items()}
    for entry in (() if fixed_distributions is not None
                  or fixed_reference is not None
                  else (cache or {}).values()):
        if not isinstance(entry, dict):
            continue
        best: dict[str, float] = {}
        for variant in (entry.get("variants") or {}).values():
            if not isinstance(variant, dict):
                continue
            for task, score in (variant.get("tasks") or {}).items():
                if isinstance(score, (int, float)) and math.isfinite(score):
                    best[task] = max(best.get(task, float("-inf")), float(score))
        for task, score in best.items():
            distributions.setdefault(task, []).append(score)
    for values in distributions.values():
        values.sort()
    # The reference side mirrors the distribution side: a task pin with
    # no reference pin must not link against the live reference either.
    reference = (sorted(fixed_reference) if fixed_reference is not None
                 else [] if fixed_distributions is not None
                 else aa_reference(cache))
    evidence: dict[str, dict] = {}
    for row in rows:
        name = row.get("model_name")
        if not isinstance(name, str) or not name or name in evidence:
            continue
        info = row.get("model_info") or {}
        base = (base_models.get(name) or info.get("base_model")
                or info.get("aa_base_model") or info.get("benchmark_base")
                or name)
        entry = cache.get(_slug(str(base))) if isinstance(cache, dict) else None
        if not isinstance(entry, dict):
            continue
        constructs: set[str] = set()
        indices: list[float] = []
        best_tasks: dict[str, float] = {}
        for variant in (entry.get("variants") or {}).values():
            if not isinstance(variant, dict):
                continue
            index = variant.get("index")
            if isinstance(index, (int, float)) and math.isfinite(index):
                indices.append(float(index))
            for task, score in (variant.get("tasks") or {}).items():
                if isinstance(score, (int, float)) and math.isfinite(score):
                    constructs.add(CONSTRUCTS.get(task, task))
                    best_tasks[task] = max(
                        best_tasks.get(task, float("-inf")), float(score))
        if indices or constructs:
            value = max(indices) if indices else None
            linked = False
            if value is None and reference and best_tasks:
                # No composite index: link the median construct percentile
                # onto the index scale. Median, not max, so one strong
                # construct cannot certify the general resort alone.
                percentiles = sorted(
                    _percentile_rank(distributions[task], score)
                    for task, score in best_tasks.items()
                    if len(distributions.get(task, [])) >= 5
                )
                if percentiles:
                    value = _quantile(
                        reference, percentiles[len(percentiles) // 2])
                    linked = True
            evidence[name] = {
                "value": value,
                "constructs": constructs,
                "source": "artificial_analysis",
                "linked": linked,
            }
    return evidence


def pinned_reference(payload: dict) -> list[float] | None:
    """The fixed reference population pinned in the evidence file, if any.

    A pinned population is a non-trivial finite distribution. Anything else
    is not a pin and the caller falls back to the live reference, so a
    malformed pin cannot silently become the scale.
    """
    pin = payload.get("reference_population") if isinstance(payload, dict) else None
    values = pin.get("values") if isinstance(pin, dict) else None
    return _clean_distribution(values)


def _clean_distribution(values) -> list[float] | None:
    """A pinned distribution, or None when it is not a usable pin.

    Every entry must be a finite non-bool number and the distribution
    non-trivial; anything else -- including a JSON integer too large to
    convert to float -- is not a pin, so the caller falls back to the
    live reference instead of crashing or silently rescaling.
    """
    if not isinstance(values, list):
        return None
    try:
        cleaned = sorted(float(item) for item in values
                         if isinstance(item, (int, float))
                         and not isinstance(item, bool)
                         and math.isfinite(item))
    except OverflowError:
        return None
    return cleaned if len(cleaned) >= 5 and len(cleaned) == len(values) else None


def pinned_task_distributions(payload: dict) -> dict[str, list[float]] | None:
    """Per-task distributions pinned with the fixed reference population.

    Captured alongside ``reference_population.values`` so a composite-less
    AA model's linked value is derived from the same fixed population.
    Any malformed distribution invalidates the whole pin, matching
    ``pinned_reference``: a partial pin must not silently become the scale.
    """
    pin = payload.get("reference_population") if isinstance(payload, dict) else None
    distributions = pin.get("task_distributions") if isinstance(pin, dict) else None
    if not isinstance(distributions, dict) or not distributions:
        return None
    cleaned: dict[str, list[float]] = {}
    for task, values in distributions.items():
        distribution = _clean_distribution(values)
        if not isinstance(task, str) or distribution is None:
            return None
        cleaned[task] = distribution
    return cleaned


def load_pinned_population(
        path: Path) -> tuple[list[float] | None, dict[str, list[float]] | None]:
    """``(reference, task_distributions)`` pinned in the evidence file.

    Either element is None when the file or that part of the pin is
    absent or malformed. With neither pin the caller falls back to the
    live cache, as ``load_external_evidence`` does; with only one pin,
    ``aa_evidence`` makes no linked value instead of rebuilding the
    missing side from the live cache.
    """
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        return None, None
    return pinned_reference(payload), pinned_task_distributions(payload)


def load_external_evidence(path: Path, reference: list[float]) -> dict[str, list[dict]]:
    """Linked evidence per model name from the benchmark evidence file.

    File shape: {"boards": {ref: [scores...]}, "entries": [{model,
    benchmark, score, reporter, source, board_ref or board: [scores...],
    dual_measured: n}]}. Entries whose benchmark has
    no declared construct, or whose board cannot support a link, are
    refused rather than approximated.
    """
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    entries = payload.get("entries") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        return {}
    # A whole leaderboard is ingested once: boards holds each distribution
    # and entries reference it by board_ref, so collecting a board for every
    # pool model on it does not repeat the distribution per entry. An inline
    # board on the entry still works and wins over the reference.
    # Fixed reference population: the pinned distribution wins over the
    # live cache reference, so cache growth cannot move linked values.
    reference = pinned_reference(payload) or reference
    boards = payload.get("boards") if isinstance(payload, dict) else None
    boards = boards if isinstance(boards, dict) else {}
    linked: dict[str, list[dict]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        model, benchmark = entry.get("model"), entry.get("benchmark")
        score = entry.get("score")
        board = entry.get("board")
        if not isinstance(board, list):
            board = boards.get(entry.get("board_ref"))
        if not isinstance(model, str) or benchmark not in CONSTRUCTS:
            continue
        if not isinstance(score, (int, float)) or not isinstance(board, list):
            continue
        try:
            result = equipercentile_link(float(score), board, reference)
        except ValueError:
            continue
        linked.setdefault(model, []).append({
            "benchmark": benchmark,
            "construct": CONSTRUCTS[benchmark],
            "score": float(score),
            "reporter": entry.get("reporter"),
            "source": entry.get("source"),
            "dual_measured": entry.get("dual_measured"),
            "linked": True,
            **result,
        })
    return linked


def merge_evidence(direct: dict[str, dict],
                   linked: dict[str, list[dict]]) -> dict[str, dict]:
    """One evidence record per group; direct AA value wins over linked.

    Linked values fill constructs AA did not measure and supply a value
    only when no direct index exists. The record keeps every linked entry
    so maker-reported and third-party values stay distinguishable.
    """
    merged = {name: {**record, "constructs": set(record["constructs"]),
                     "linked_entries": []}
              for name, record in direct.items()}
    for model, entries in linked.items():
        record = merged.setdefault(model, {
            "value": None, "constructs": set(),
            "source": "linked_benchmark", "linked": True,
            "linked_entries": [],
        })
        record["linked_entries"].extend(entries)
        record["constructs"].update(entry["construct"] for entry in entries)
        if record["value"] is None and entries:
            # The conservative linked value: the lowest link, so a maker
            # number cannot outvote a third-party measurement.
            record["value"] = min(entry["linked_value"] for entry in entries)
            record["linked"] = True
    return merged


# Construct -> tier dimension name (tiers.TASK_DIMENSIONS). The planner's
# task ladders carry equated percentiles per dimension; a linked external
# benchmark enters the same ladder at its board percentile, which is the
# equipercentile coordinate. Constructs mapped here are admitted into tier
# ladders via attach_linked_dimensions and do compete in tier allocation;
# unmapped constructs carry evidence-only records and are never touched.
CONSTRUCT_DIMENSIONS = {
    "coding": "code",
    "agentic": "agentic",
    "science": "science",
    "reasoning": "reasoning",
    "instruction": "instruction",
    "knowledge": "knowledge",
}

# A linked rung's effort. External boards rarely state the effort behind a
# score and usually run the model hard, so the rung claims medium: it
# competes in the medium-capped coding tier, never in a low band on the
# strength of an unstated effort.
LINKED_EFFORT = "medium"


def linked_dimensions(linked: dict[str, list[dict]]) -> dict[str, dict[str, float]]:
    """Conservative linked percentile per model and tier dimension.

    The minimum percentile across every entry for the construct, maker and
    third-party alike, so a maker number cannot outvote a third-party
    measurement of the same construct.
    """
    dimensions: dict[str, dict[str, float]] = {}
    for model, entries in (linked or {}).items():
        for entry in entries:
            dimension = CONSTRUCT_DIMENSIONS.get(entry.get("construct"))
            percentile = entry.get("percentile")
            if dimension is None or not isinstance(percentile, (int, float)):
                continue
            current = dimensions.setdefault(model, {})
            if dimension not in current or percentile < current[dimension]:
                current[dimension] = float(percentile)
    return dimensions


def attach_linked_dimensions(scaled: dict, linked: dict[str, list[dict]],
                             prices: dict[str, tuple]) -> dict:
    """Task ladders with linked-evidence models admitted to compete.

    A model AA never measured has no rung in ``scaled`` and cannot enter any
    tier, however strong its external benchmarks are. This adds one rung per
    such model at LINKED_EFFORT carrying its linked dimension percentiles
    and its gateway price, labelled linked. Direct measurement wins: a
    model already in the ladder is untouched, and a model with no known
    price stays out -- an unpriced rung is banned, not free. A known price
    of (0, 0) is not unknown: the gateway reported both costs as zero, so
    the model is free and competes at zero. Unknown is an absent or None
    price, or a non-numeric, negative or non-finite one. ``prices`` maps
    model name to (input, output) USD per million tokens.
    """
    dimensions = linked_dimensions(linked)
    if not dimensions:
        return scaled
    result = dict(scaled or {})
    for model, dims in dimensions.items():
        if model in result or not dims:
            continue
        price = (prices or {}).get(model)
        if price is None:
            continue
        try:
            price_in, price_out = price
        except (TypeError, ValueError):
            continue
        if not (isinstance(price_in, (int, float))
                and not isinstance(price_in, bool)
                and isinstance(price_out, (int, float))
                and not isinstance(price_out, bool)
                and math.isfinite(price_in) and math.isfinite(price_out)
                and price_in >= 0 and price_out >= 0):
            continue
        result[model] = {LINKED_EFFORT: {
            "index": None,
            "in": float(price_in),
            "out": float(price_out),
            "dims": dict(dims),
            "linked": True,
        }}
    return result


# Constructs a general chat resort must be measured on. The resort answers
# whatever reaches it, including long-context agent reports that require
# following the submission format (instruction) and checking quantities
# such as rate-limit remaining/reset values (reasoning). Coding or agentic
# evidence alone does not certify that: on 2026-12-29 15:03 KST the resort
# laguna-xs-2.1 (coding/agentic evidence only) declared a CI failure caused
# by GitHub rate limiting while remaining was 3635, and converted reset
# epoch 1798465914 to the wrong day. See ADR 0029.
TERMINAL_CONSTRUCTS = frozenset({"instruction", "reasoning"})


def terminal_evidence(evidence: dict[str, dict]) -> dict[str, float | None]:
    """Evidence values for groups eligible as the general chat resort.

    A group qualifies only when its measured constructs cover
    TERMINAL_CONSTRUCTS, by direct AA measurement or equipercentile-linked
    external benchmarks. Other groups keep their evidence for construct
    competition but are absent here, so terminal selection cannot pick
    them on price.
    """
    return {
        name: record.get("value")
        for name, record in evidence.items()
        if TERMINAL_CONSTRUCTS <= set(record.get("constructs") or ())
    }
