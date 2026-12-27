"""Frozen evaluation evidence shared by every routing quality program.

The runtime configuration pins an offline export and its dataset/rubric identity.
No prompts, responses, judge calls or fitted models are evaluated during a tick.
Every live deployment in a public group must carry the same measured constructs;
a healthy sibling cannot lend its result to an unmeasured deployment.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Mapping

from scipy.optimize import linprog

from . import lens


REQUIRED_METRICS = frozenset({"suitability", "task_completion", "instruction_adherence"})


class QualityEvidenceError(ValueError):
    """The configured evidence cannot supply trustworthy routing coefficients."""


@dataclass(frozen=True)
class Evidence:
    """Immutable evidence identity and exact deployment/rung confidence bounds."""

    metrics: Mapping[str, str]
    bounds: Mapping[tuple[str, str, str], Mapping[str, Mapping[str, float]]]
    digest: str
    dataset: Mapping[str, str]
    rubric: Mapping[str, object]


def _identity(value: object, label: str) -> dict[str, str]:
    """Require an independently configured dataset or rubric name and revision."""
    if not isinstance(value, dict):
        raise QualityEvidenceError(label + "_identity_missing")
    identity = {}
    for key in ("name", "revision"):
        item = value.get(key)
        if not isinstance(item, str) or not item.strip():
            raise QualityEvidenceError(label + "_identity_missing")
        identity[key] = item
    return identity


def load(config_path: Path) -> Evidence:
    """Read an independently pinned Lens-compatible evidence configuration.

    ``metrics`` maps suitability, completion and instruction-following dimension
    names to task IDs in the export. Task IDs are configured, never inferred from
    a model name or from production response text. ``file_hash``, ``dataset``
    and ``rubric`` are independent pins, not values copied from an untrusted
    export at load time.
    """
    try:
        config = json.loads(config_path.read_text())
    except (OSError, ValueError) as error:
        raise QualityEvidenceError("quality_config_unreadable") from error
    if not isinstance(config, dict):
        raise QualityEvidenceError("quality_config_invalid")
    path, digest = config.get("export"), config.get("file_hash")
    metrics = config.get("metrics")
    if not isinstance(path, str) or not path or not isinstance(digest, str) or not digest:
        raise QualityEvidenceError("quality_identity_unpinned")
    if (not isinstance(metrics, dict) or not REQUIRED_METRICS <= set(metrics)
            or any(not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip()
                   for k, v in metrics.items())
            or len(set(metrics.values())) != len(metrics)):
        raise QualityEvidenceError("independent_metrics_missing")
    if any(name.casefold() in {"concision", "brevity", "conciseness"} for name in metrics):
        raise QualityEvidenceError("concision_not_a_routing_metric")
    dataset = _identity(config.get("dataset"), "dataset")
    rubric = _identity(config.get("rubric"), "rubric")
    export_path = Path(path)
    if not export_path.is_absolute():
        export_path = config_path.parent / export_path
    try:
        scores = lens.load(export_path, expected_file_hash=digest,
                           expected_dataset=dataset, expected_rubric=rubric)
        bounds = lens.routing_dimensions(scores, metrics)
    except lens.LensScoreError as error:
        raise QualityEvidenceError(str(error)) from error
    return Evidence(metrics, bounds, scores.file_hash, scores.dataset, scores.rubric)


def attach(ladders: dict, rows: list[dict], evidence: Evidence) -> tuple[dict, dict]:
    """Attach conservative coefficients only when every live deployment is measured.

    A group-level public name can dispatch to any live deployment. Its coefficient
    is the lowest reported lower confidence bound among those deployments at the
    exact serving effort. Unknown deployment/rung combinations remain absent;
    the solver fixes those choices to zero instead of measuring them as zero.
    """
    deployments: dict[str, set[str]] = {}
    for row in rows:
        name, info = row.get("model_name"), row.get("model_info")
        if not isinstance(info, dict):
            info = {}
        if not isinstance(name, str) or info.get("blocked"):
            continue
        identifier = info.get("id")
        if not isinstance(identifier, str) or not identifier:
            identifier = ""
        deployments.setdefault(name, set()).add(identifier)
    output = {}
    gaps = []
    complete = 0
    for name, variants in ladders.items():
        output[name] = {}
        for effort, original in variants.items():
            entry = dict(original)
            dims = {key: value for key, value in (entry.get("dims") or {}).items()
                    if key not in evidence.metrics}
            # Independent evaluations add constraints; they do not erase the
            # aggregate benchmark axis when no linked task vector exists.
            if not dims and isinstance(entry.get("index"), (int, float)):
                dims["intel"] = entry["index"]
            ids = deployments.get(name) or set()
            cells = [evidence.bounds.get((name, identifier, effort)) for identifier in sorted(ids)]
            measured = bool(ids) and all(
                cell is not None and set(evidence.metrics) <= set(cell) for cell in cells
            )
            if measured:
                for metric in evidence.metrics:
                    values = [cell[metric]["low"] for cell in cells if cell is not None]
                    if not values or any(not math.isfinite(value) for value in values):
                        raise QualityEvidenceError("metric_bound_invalid")
                    dims[metric] = min(values)
                complete += 1
            else:
                gaps.append({"model": name, "effort": effort,
                             "reason": "deployment_quality_unmeasured"})
            entry["dims"] = dims
            output[name][effort] = entry
    return output, {"digest": evidence.digest, "metrics": sorted(evidence.metrics),
                    "measured_rungs": complete, "unmeasured": gaps,
                    "dataset": dict(evidence.dataset), "rubric": dict(evidence.rubric)}


def task_coverage(dimensions: Mapping[str, str], tier_dimensions: Mapping[str, Mapping[str, tuple[str, ...]]],
                  published_fields: tuple[str, ...]) -> dict:
    """Expose uncovered benchmarks and overlapping constructs without claiming MECE.

    A tier is a job label and a benchmark measures a construct. Multiple labels
    can require the same construct; that overlap is reported, never treated as
    evidence that the jobs or the benchmark datasets are mutually exclusive.
    """
    usage: dict[str, list[dict[str, str]]] = {name: [] for name in dimensions}
    unknown = []
    for router, tiers in tier_dimensions.items():
        for tier, required in tiers.items():
            for name in required:
                if name not in dimensions:
                    unknown.append({"router": router, "tier": tier, "dimension": name})
                else:
                    usage[name].append({"router": router, "tier": tier})
    return {
        "constructs": {name: {"benchmark": field, "jobs": usage[name]}
                       for name, field in sorted(dimensions.items())},
        "unmapped_benchmarks": sorted(set(published_fields) - set(dimensions.values())),
        "unused_constructs": sorted(name for name, jobs in usage.items() if not jobs),
        "unknown_constructs": unknown,
        "overlap": sorted(name for name, jobs in usage.items() if len(jobs) > 1),
        "mece_verified": False,
    }


def dimension_anchors(ladders: Mapping[str, Mapping[str, Mapping]]) -> tuple[dict[str, float], dict]:
    """Solve independent task anchors over every linked model and effort row.

    The caller must supply the measured population, not the routing shortlist.
    Only explicit dimension coefficients participate. Costs, aggregate indices,
    model names and reachability do not enter this measurement program.
    """
    measurements: dict[str, dict[tuple[str, str, str], float]] = {}
    for model, variants in ladders.items():
        for effort, entry in variants.items():
            for metric, value in (entry.get("dims") or {}).items():
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise QualityEvidenceError("quality_anchor_invalid:" + metric)
                measurements.setdefault(metric, {})[(model, "", effort)] = float(value)
    return _anchor_programs(measurements)


def anchor_floors(evidence: Evidence) -> tuple[dict[str, float], dict]:
    """Derive each quality floor from its own highest measured lower bound.

    Each task anchor solves ``max sum(score[i] * x[i])`` subject to
    ``sum(x) = 1`` and ``0 <= x <= 1``. Its optimal face includes every tied
    highest-scoring measurement, irrespective of reachability or price. The
    admissible score cell is one finest positive adjacent gap in the measured
    roster. Assignment then minimises dollars subject to these separate floors;
    an anchor score is never disguised as a negative dollar cost.
    """
    return _anchor_programs({
        metric: {key: float(values[metric]["low"])
                 for key, values in evidence.bounds.items() if metric in values}
        for metric in evidence.metrics
    })


def _anchor_programs(measurements: Mapping[str, Mapping[tuple[str, str, str], float]]) -> tuple[dict[str, float], dict]:
    """Solve each measurement simplex and retain its full tied optimal face."""
    floors = {}
    anchors = {}
    for metric, measured in measurements.items():
        if not measured or any(not math.isfinite(value) for value in measured.values()):
            raise QualityEvidenceError("quality_anchor_unmeasured:" + metric)
        coefficients = list(measured.values())
        try:
            result = linprog(
                c=[-value for value in coefficients],
                A_eq=[[1.0] * len(coefficients)], b_eq=[1.0],
                bounds=(0.0, 1.0), method="highs",
            )
        except (ValueError, RuntimeError) as error:
            raise QualityEvidenceError("quality_anchor_solver_failed:" + metric) from error
        if not result.success or result.fun is None or not math.isfinite(float(result.fun)):
            raise QualityEvidenceError("quality_anchor_solver_failed:" + metric)
        peak = -float(result.fun)
        values = sorted(set(coefficients))
        gaps = [right - left for left, right in zip(values, values[1:]) if right > left]
        resolution = min(gaps) if gaps else 0.0
        floors[metric] = peak - resolution
        anchors[metric] = {"score": peak, "resolution": resolution,
                           "models": [list(key) for key, value in sorted(measured.items())
                                      if value == peak]}
    return floors, anchors
