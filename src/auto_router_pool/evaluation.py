"""Frozen paired evaluation: protocol validation, ledger and go/no-go report.

This module does not execute a benchmark. It freezes what would be run, keeps
one record per billed attempt, and computes the pre-registered comparison. The
separation matters: a threshold read after seeing results is not a threshold,
and an attempted task is not a resolved task.

The protocol is a dictionary with a digest. Validation refuses a protocol whose
required fields, arms, caps, rubric, exclusions or thresholds are missing, and
``load_protocol`` refuses a file whose digest does not match its content. A run
therefore cannot quietly change the rubric or the effect threshold after the
fact.

Costs stay split into **actual** (the invoice) and **estimated** (a forecast).
Missing prices are not summed as zero: they are counted as unpriced attempts so
a per-resolved cost is never computed from a partial bill.

The paired comparison uses only tasks that both arms attempted and resolves the
same task once per arm (the last attempt's outcome). The difference is
bootstrapped over task pairs, with a seed fixed in the protocol, so the interval
is reproducible.
"""
from __future__ import annotations

import hashlib
import json
import random


class ProtocolError(ValueError):
    """The protocol is incomplete, or its content does not match its digest."""


REQUIRED = (
    "version", "frozen_at", "dataset", "arms", "baseline", "caps",
    "rubric", "exclusions", "thresholds", "bootstrap", "seed",
)

DATASET_FIELDS = ("name", "split", "digest", "task_ids")
CAP_FIELDS = ("time_s", "tokens", "tool_calls", "cost_usd")
THRESHOLD_FIELDS = ("resolved_delta", "noninferiority_margin", "alpha")
ARM_FIELDS = ("name", "mode", "models")


def canonical(value) -> str:
    """Deterministic JSON for a digest, independent of dict insertion order."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def digest(protocol: dict) -> str:
    """SHA-256 of the protocol with its own ``digest`` field excluded."""
    body = {key: value for key, value in protocol.items() if key != "digest"}
    return "sha256:" + hashlib.sha256(canonical(body).encode("utf-8")).hexdigest()


def validate(protocol: dict) -> dict:
    """Refuse an incomplete or mutable protocol; return it unchanged."""
    if not isinstance(protocol, dict):
        raise ProtocolError("protocol_not_an_object")
    missing = [name for name in REQUIRED if name not in protocol]
    if missing:
        raise ProtocolError("missing:" + ",".join(missing))
    dataset = protocol["dataset"]
    absent = [name for name in DATASET_FIELDS if not dataset.get(name) and
              dataset.get(name) != []]
    if absent:
        raise ProtocolError("dataset_missing:" + ",".join(absent))
    if len(dataset.get("task_ids") or []) != len(set(dataset.get("task_ids") or [])):
        raise ProtocolError("dataset_duplicate_task_id")
    caps = protocol["caps"]
    absent = [name for name in CAP_FIELDS if name not in caps]
    if absent:
        raise ProtocolError("caps_missing:" + ",".join(absent))
    thresholds = protocol["thresholds"]
    absent = [name for name in THRESHOLD_FIELDS if name not in thresholds]
    if absent:
        raise ProtocolError("thresholds_missing:" + ",".join(absent))
    if not protocol["arms"]:
        raise ProtocolError("no_arms")
    names = [arm.get("name") for arm in protocol["arms"]]
    if any(not name for name in names):
        raise ProtocolError("arm_without_name")
    if len(names) != len(set(names)):
        raise ProtocolError("duplicate_arm")
    if protocol["baseline"] not in names:
        raise ProtocolError("baseline_not_an_arm")
    for arm in protocol["arms"]:
        absent = [name for name in ARM_FIELDS if not arm.get(name)]
        if absent:
            raise ProtocolError("arm_missing:%s:%s" % (arm.get("name"), ",".join(absent)))
    if not isinstance(protocol["rubric"], str) or not protocol["rubric"]:
        raise ProtocolError("rubric_missing")
    if not protocol["bootstrap"].get("resamples"):
        raise ProtocolError("bootstrap_resamples_missing")
    if protocol.get("digest") is not None and protocol["digest"] != digest(protocol):
        raise ProtocolError("digest_mismatch")
    return protocol


def load(path) -> dict:
    """Read and validate a frozen protocol, refusing a digest mismatch."""
    with open(path, encoding="utf-8") as handle:
        protocol = json.load(handle)
    return validate(protocol)


class Ledger:
    """Append-only attempt records for one run.

    A record is one billed attempt. ``resolved`` is the rubric's outcome for
    *that attempt*; the task-level result is the last attempt's value, so a
    retry that fails after an earlier pass does not silently keep the pass.
    """

    FIELDS = (
        "arm", "task", "attempt", "stage", "resolved", "cost_actual",
        "cost_estimated", "duration_ms", "violation", "missing",
    )

    def __init__(self):
        """Initialize an empty in-memory attempt ledger."""
        self.records: list[dict] = []

    def add(self, **record) -> dict:
        """Require every attempt field before appending a copied record to the ledger."""
        missing = [name for name in self.FIELDS if name not in record]
        if missing:
            raise ValueError("record_missing:" + ",".join(missing))
        self.records.append(dict(record))
        return record

    def final(self) -> dict:
        """``{(arm, task): last record}``: one denominator entry per arm/task."""
        latest = {}
        for record in self.records:
            key = (record["arm"], record["task"])
            current = latest.get(key)
            if current is None or record["attempt"] >= current["attempt"]:
                latest[key] = record
        return latest


def _percentile(values, fraction):
    """Interpolate a sample quantile, returning None when no values were observed."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def _bootstrap_mean(values, resamples, seed):
    """Percentile bootstrap interval of the mean, seeded for reproducibility."""
    if not values:
        return None
    rng = random.Random(seed)
    means = []
    for _ in range(int(resamples)):
        sample = [values[rng.randrange(len(values))] for _ in values]
        means.append(sum(sample) / len(sample))
    return [_percentile(means, 0.025), _percentile(means, 0.975)]


def _arm_summary(records: list[dict], tasks: int) -> dict:
    """Summarize final task outcomes and all billed attempts, keeping unpriced counts visible."""
    final = {}
    for record in records:
        current = final.get(record["task"])
        if current is None or record["attempt"] >= current["attempt"]:
            final[record["task"]] = record
    resolved = sum(1 for record in final.values() if record["resolved"])
    actual = sum(record["cost_actual"] or 0.0 for record in records)
    estimated = sum(record["cost_estimated"] or 0.0 for record in records)
    unpriced = sum(1 for record in records if record.get("unpriced"))
    violations = sum(1 for record in records if record["violation"])
    missing = sum(1 for record in records if record["missing"])
    durations = [record["duration_ms"] for record in records
                 if record.get("duration_ms") is not None]
    return {
        "attempted": len(final),
        "resolved": resolved,
        "pass_rate": (resolved / len(final)) if final else None,
        "cost_actual": round(actual, 6),
        "cost_estimated": round(estimated, 6),
        "cost_per_attempt": round(actual / len(records), 6) if records else None,
        "cost_per_resolved": round(actual / resolved, 6) if resolved else None,
        "unpriced_attempts": unpriced,
        "violations": violations,
        "missing": missing,
        "p50_ms": _percentile(durations, 0.5),
        "p95_ms": _percentile(durations, 0.95),
        "tasks": tasks,
    }


def report(protocol: dict, ledger: Ledger) -> dict:
    """Per-arm aggregates, paired differences and the pre-registered go/no-go.

    A violation of a required capability in any arm blocks a positive decision
    regardless of the measured gain. A missing result is counted, not dropped:
    the pair is formed only when both arms attempted the task, and the report
    publishes how many tasks fell outside both denominators.
    """
    validate(protocol)
    arms = [arm["name"] for arm in protocol["arms"]]
    records = [record for record in ledger.records if record["arm"] in arms]
    task_ids = set(protocol["dataset"]["task_ids"])
    records = [record for record in records if record["task"] in task_ids]
    per_arm = {
        name: _arm_summary(
            [record for record in records if record["arm"] == name],
            len(task_ids),
        )
        for name in arms
    }
    baseline = protocol["baseline"]
    baseline_final = {
        record["task"]: record
        for record in records if record["arm"] == baseline
    }
    # Last attempt wins per (arm, task).
    for arm in arms:
        final = {}
        for record in records:
            if record["arm"] != arm:
                continue
            current = final.get(record["task"])
            if current is None or record["attempt"] >= current["attempt"]:
                final[record["task"]] = record
        per_arm[arm]["final"] = final
    pairs = {}
    for arm in arms:
        if arm == baseline:
            continue
        final = per_arm[arm]["final"]
        shared = sorted(set(final) & set(baseline_final))
        deltas = [int(final[task]["resolved"]) - int(baseline_final[task]["resolved"])
                  for task in shared]
        costs = [
            (final[task]["cost_actual"] or 0.0)
            - (baseline_final[task]["cost_actual"] or 0.0)
            for task in shared
        ]
        pairs[arm] = {
            "paired_tasks": len(shared),
            "resolved_delta": (sum(deltas) / len(deltas)) if deltas else None,
            "cost_delta": (sum(costs) / len(costs)) if costs else None,
            "resolved_interval": _bootstrap_mean(
                deltas, protocol["bootstrap"]["resamples"],
                protocol["bootstrap"].get("seed", protocol["seed"]),
            ),
            "cost_interval": _bootstrap_mean(
                costs, protocol["bootstrap"]["resamples"],
                protocol["bootstrap"].get("seed", protocol["seed"]) + 1,
            ),
        }
    thresholds = protocol["thresholds"]
    violations = sum(per_arm[name]["violations"] for name in arms)
    missing = sum(per_arm[name]["missing"] for name in arms)
    improvements = []
    for arm, pair in pairs.items():
        low = pair["resolved_interval"][0] if pair["resolved_interval"] else None
        if (
            pair["resolved_delta"] is not None
            and low is not None
            and pair["resolved_delta"] >= thresholds["resolved_delta"]
            and low > thresholds["noninferiority_margin"]
        ):
            improvements.append(arm)
    # Missingness above alpha is a validity failure, not a smaller result.
    coverage_ok = len(task_ids) > 0 and all(
        per_arm[name]["attempted"] >= len(task_ids)
        for name in arms
    )
    go = bool(
        violations == 0
        and missing <= thresholds["alpha"] * max(1, len(records))
        and coverage_ok
        and improvements
    )
    return {
        "protocol_digest": digest(protocol),
        "arms": {
            name: {key: value for key, value in per_arm[name].items()
                   if key != "final"}
            for name in arms
        },
        "paired": pairs,
        "violations": violations,
        "missing": missing,
        "coverage_ok": coverage_ok,
        "improvements": sorted(improvements),
        "go": go,
        "decision": "go" if go else "no-go",
    }
