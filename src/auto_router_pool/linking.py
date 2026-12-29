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
    "gdpval": "agentic",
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
                base_models: dict | None = None) -> dict[str, dict]:
    """Direct AA evidence per gateway group: index value and constructs.

    A group is measured when its AA entry carries any numeric task score or
    index. The value is the maximum variant index when one exists; a group
    measured only on tasks carries value=None and its construct set.
    """
    base_models = base_models or {}
    # Task-score distributions over the whole cache, for linking a group
    # that AA measured on tasks but never gave a composite index.
    distributions: dict[str, list[float]] = {}
    for entry in (cache or {}).values():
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
    reference = aa_reference(cache)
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


def load_external_evidence(path: Path, reference: list[float]) -> dict[str, list[dict]]:
    """Linked evidence per model name from the benchmark evidence file.

    File shape: {"entries": [{model, benchmark, score, reporter, source,
    board: [scores...], dual_measured: n}]}. Entries whose benchmark has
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
    linked: dict[str, list[dict]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        model, benchmark = entry.get("model"), entry.get("benchmark")
        score, board = entry.get("score"), entry.get("board")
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
