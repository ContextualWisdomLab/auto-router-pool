"""Validated offline imports of LiteLLM Lens evaluation exports.

Lens evaluates; this package consumes independently digest-pinned offline exports.
The importer deliberately accepts no response text and never fills a missing
measurement.  A validated result can be translated into the dimension columns
used by :mod:`auto_router_pool.optimize`.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping


class LensScoreError(ValueError):
    """The export cannot be used as optimization evidence."""


@dataclass(frozen=True)
class LensScores:
    """Validated offline Lens scores, retaining every deployment/effort row."""
    run_id: str
    dataset: Mapping[str, str]
    rubric: Mapping[str, object]
    scores: tuple[dict, ...]
    file_hash: str
    quality_floors: Mapping[str, float]

    def dimensions(self) -> dict[str, dict[str, float]]:
        """Return ``model -> task -> score`` without imputing absent rows."""
        result: dict[str, dict[str, float]] = {}
        for row in self.scores:
            if row.get("missing") is True:
                continue
            result.setdefault(row["model"], {})[row["task_id"]] = float(row["score"])
        return result

    def provenance(self) -> dict[str, dict[str, str]]:
        """Return the deployment and inference provenance for each model."""
        return {
            row["model"]: {
                "deployment_id": row["deployment_id"],
                "inference_effort": row["inference_effort"],
            }
            for row in self.scores
        }


def _canonical(value: object) -> str:
    """Serialize evidence deterministically for independent digest checks."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def content_hash(export: Mapping) -> str:
    """Hash an export while excluding its self-reported ``file_hash`` field."""
    body = {key: value for key, value in export.items() if key != "file_hash"}
    return "sha256:" + hashlib.sha256(_canonical(body).encode()).hexdigest()


def _finite_number(value: object) -> bool:
    """Recognize finite representable evidence numbers without conversion overflow."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _required(value: Mapping, fields: tuple[str, ...], prefix: str) -> None:
    """Raise a stable error when a pinned evidence object lacks a field."""
    missing = [name for name in fields if not value.get(name)]
    if missing:
        raise LensScoreError(prefix + ":" + ",".join(missing))


def validate(export: Mapping, *, expected_run_id: str | None = None,
             expected_dataset: Mapping[str, str] | None = None,
             expected_rubric: Mapping[str, str] | None = None,
             expected_provenance: Mapping[str, Mapping[str, str]] | None = None,
             expected_file_hash: str | None = None) -> LensScores:
    """Validate an export and all identity boundaries before it reaches MILP."""
    if not isinstance(export, Mapping):
        raise LensScoreError("export_not_an_object")
    _required(export, ("run_id", "dataset", "rubric", "scores", "file_hash"), "missing")
    floor_values = export.get("quality_floors", export.get("floors"))
    if not isinstance(floor_values, Mapping) or not floor_values:
        raise LensScoreError("quality_floors_missing")
    if export["file_hash"] != content_hash(export):
        raise LensScoreError("file_hash_mismatch")
    if expected_file_hash and export["file_hash"] != expected_file_hash:
        raise LensScoreError("file_hash_unexpected")
    if expected_run_id and export["run_id"] != expected_run_id:
        raise LensScoreError("run_id_mismatch")
    dataset = export["dataset"]
    rubric = export["rubric"]
    if not isinstance(dataset, Mapping) or not isinstance(rubric, Mapping):
        raise LensScoreError("provenance_not_an_object")
    _required(dataset, ("name", "revision"), "dataset_missing")
    _required(rubric, ("name", "revision"), "rubric_missing")
    for expected, actual, label in ((expected_dataset, dataset, "dataset"),
                                    (expected_rubric, rubric, "rubric")):
        if expected and any(actual.get(k) != v for k, v in expected.items()):
            raise LensScoreError(label + "_mismatch")
    rows = export["scores"]
    if not isinstance(rows, list) or not rows:
        raise LensScoreError("scores_missing")
    fields = ("task_id", "model", "deployment_id", "inference_effort")
    seen = set()
    clean = []
    scale = rubric.get("scale")
    low = scale.get("min") if isinstance(scale, Mapping) else None
    high = scale.get("max") if isinstance(scale, Mapping) else None
    for row in rows:
        if not isinstance(row, Mapping):
            raise LensScoreError("score_row_not_an_object")
        _required(row, fields, "score_missing")
        if any(not isinstance(row[field], str) or not row[field].strip() for field in fields):
            raise LensScoreError("metric_identity_invalid")
        key = (row["task_id"], row["model"], row["deployment_id"], row["inference_effort"])
        if key in seen:
            raise LensScoreError("duplicate_score")
        seen.add(key)
        if expected_provenance:
            expected = expected_provenance.get(row["model"])
            if not expected or any(row.get(k) != v for k, v in expected.items()):
                raise LensScoreError("provenance_mismatch:" + str(row["model"]))
        missing = row.get("missing", False)
        if missing:
            clean.append(dict(row))
            continue
        score = row.get("score")
        if not isinstance(score, (int, float)) or isinstance(score, bool):
            raise LensScoreError("score_missing_value")
        if not _finite_number(score):
            raise LensScoreError("metric_uncertainty_invalid")
        if low is not None and score < low or high is not None and score > high:
            raise LensScoreError("score_out_of_scale")
        if isinstance(row.get("sample_count"), bool):
            raise LensScoreError("metric_sample_invalid")
        if "sample_count" not in row or not isinstance(row["sample_count"], int) or row["sample_count"] <= 0:
            raise LensScoreError("sample_count_missing")
        if "uncertainty" not in row:
            raise LensScoreError("uncertainty_missing")
        uncertainty = row["uncertainty"]
        if not isinstance(uncertainty, Mapping):
            raise LensScoreError("metric_uncertainty_invalid")
        bounds = (uncertainty.get("low"), uncertainty.get("high"))
        if not all(_finite_number(value) for value in bounds):
            raise LensScoreError("metric_uncertainty_invalid")
        lower, upper = bounds
        assert isinstance(lower, (int, float)) and isinstance(upper, (int, float))
        if lower > score or upper < score:
            raise LensScoreError("metric_uncertainty_invalid")
        clean.append(dict(row))
    quality_floors = {str(k): v for k, v in floor_values.items()}
    if not all(_finite_number(value) for value in quality_floors.values()):
        raise LensScoreError("quality_floor_invalid")
    return LensScores(str(export["run_id"]), dict(dataset), dict(rubric), tuple(clean), str(export["file_hash"]), quality_floors)


def routing_dimensions(
    scores: LensScores,
    metric_tasks: Mapping[str, str],
) -> dict[tuple[str, str, str], dict[str, dict[str, float]]]:
    """Build conservative exact-rung routing dimensions from validated scores."""
    return strict_dimensions(scores, metric_tasks)


def strict_dimensions(
    scores: LensScores,
    metric_tasks: Mapping[str, str],
) -> dict[tuple[str, str, str], dict[str, dict[str, float]]]:
    """Return independent metric evidence keyed by exact deployment and effort.

    ``metric_tasks`` maps caller-defined dimensions such as suitability,
    task_completion and instruction_adherence to Lens task identifiers. Every
    configured metric must be observed for a tuple; missing metrics are refused
    rather than averaged or replaced with zero. The returned value contains the
    reported score and conservative uncertainty bounds for each metric.
    """
    if not metric_tasks or any(not name or not task for name, task in metric_tasks.items()):
        raise LensScoreError("metric_tasks_missing")
    if len(set(metric_tasks.values())) != len(metric_tasks):
        raise LensScoreError("metric_tasks_duplicate")
    required = set(metric_tasks.values())
    result: dict[tuple[str, str, str], dict[str, dict[str, float]]] = {}
    for row in scores.scores:
        if row.get("missing") is True:
            continue
        task = row.get("task_id")
        if task not in required:
            continue
        score = row.get("score")
        uncertainty = row.get("uncertainty")
        if not isinstance(score, (int, float)) or isinstance(score, bool):
            raise LensScoreError("metric_score_invalid")
        if "sample_count" not in row or not isinstance(row["sample_count"], int) or isinstance(row["sample_count"], bool) or row["sample_count"] <= 0:
            raise LensScoreError("metric_sample_invalid")
        if not isinstance(uncertainty, Mapping):
            raise LensScoreError("metric_uncertainty_invalid")
        low, high = uncertainty.get("low"), uncertainty.get("high")
        numeric_bounds = (
            isinstance(low, (int, float)) and not isinstance(low, bool)
            and isinstance(high, (int, float)) and not isinstance(high, bool)
        )
        if not numeric_bounds:
            raise LensScoreError("metric_uncertainty_invalid")
        assert isinstance(low, (int, float)) and not isinstance(low, bool)
        assert isinstance(high, (int, float)) and not isinstance(high, bool)
        low_value, high_value = float(low), float(high)
        score_value = float(score)
        if not all(math.isfinite(value) for value in (score_value, low_value, high_value)):
            raise LensScoreError("metric_uncertainty_invalid")
        if low_value > high_value or score_value < low_value or score_value > high_value:
            raise LensScoreError("metric_uncertainty_invalid")
        identity = (row["model"], row["deployment_id"], row["inference_effort"])
        if not all(isinstance(value, str) and value for value in identity):
            raise LensScoreError("metric_identity_invalid")
        key = identity
        metric = next(name for name, task_id in metric_tasks.items() if task_id == task)
        bucket = result.setdefault(key, {})
        if metric in bucket:
            raise LensScoreError("metric_duplicate")
        bucket[metric] = {"score": score_value, "low": low_value, "high": high_value}
    incomplete = [key for key, values in result.items() if set(values) != set(metric_tasks)]
    if incomplete or not result:
        raise LensScoreError("metric_unmeasured")
    return result


def load(path: str | Path, **kwargs) -> LensScores:
    """Load JSON only; no network or Lens calls are performed."""
    path = Path(path)
    try:
        export = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LensScoreError("score_file_unreadable") from exc
    return validate(export, **kwargs)


def floors(scores: LensScores, required_tasks: Mapping[str, float]) -> dict[str, float]:
    """Validate that every required task has a real floor; never use zero."""
    available = {row["task_id"] for row in scores.scores if not row.get("missing")}
    missing = sorted(set(required_tasks) - available)
    if missing:
        raise LensScoreError("quality_floor_unmeasured:" + ",".join(missing))
    return {task: float(value) for task, value in required_tasks.items()}


def apply_to_ladders(ladders: Mapping[str, Mapping[str, Mapping]], scores: LensScores) -> dict:
    """Attach validated per-task measurements to matching model/rung entries.

    Matching is exact on model, deployment and inference effort. A missing or
    incomparable row is left absent so the optimizer's existing column-shape
    checks make that candidate ineligible rather than interpreting it as zero.
    """
    measurements = {
        (row["model"], row["deployment_id"], row["inference_effort"], row["task_id"]): row["score"]
        for row in scores.scores if not row.get("missing")
    }
    result = {model: {effort: dict(entry) for effort, entry in variants.items()}
              for model, variants in ladders.items()}
    for model, variants in result.items():
        for effort, entry in variants.items():
            deployment = entry.get("deployment_id", model)
            dims = dict(entry.get("dims") or {})
            for (candidate, dep, rung, task), value in measurements.items():
                if candidate == model and dep == deployment and rung == effort:
                    dims[task] = value
            if dims:
                entry["dims"] = dims
    return result
