"""Equipercentile equating of each AA construct onto a fixed base form.

Artificial Analysis publishes raw scores on scales that are not comparable: a
proportion correct, a dollar value delivered per hour, a net score that can go
negative. Two scores on different scales are not two measurements of the same
thing, so they are never added and never averaged. Each eval is a *dimension* of
its own, and each dimension is placed on a common metric before anything
compares two candidates.

A percentile computed over the routing shortlist is **not** equating, and this
module does not claim it is. It has two defects a psychometrician cannot accept:

* it is not anchored to a base form, so the same observation changes its linked
  value whenever an unrelated model enters or leaves the roster;
* it has no fixed reference, so a linked score certifies nothing about the
  construct's published scale.

What happens instead is the operation the data supports: **common-item
equipercentile equating to a fixed base form**.

* The base form is the first complete capture of the in-scope population (every
  model the score cache holds, open-weight and currently unroutable included).
  It is written once, with a digest and a version, and never rewritten: a later
  refresh equates *to* it instead of replacing it.
* The common items are **anchor lineages**, discovered from the data rather than
  named in code. Deployments of one model share a slug prefix -- ``gpt-6-luna``
  and ``gpt-6-luna-decision`` are two deployments of one measurement -- so a
  slug that extends another slug in the same population is its derivative. The
  longest such prefix present in the population is the lineage, and every
  member measured in both forms is an anchor. Nothing is hardcoded: a new model
  family becomes an anchor the moment its deployments appear.
* The equating transform is the measured relation between the two percentile
  scales, ``q = G_base(F_current(x))``, read off the anchor pairs and joined by
  straight lines between them (Kolen & Brennan, 2014, §§2.5). No smoothing
  constant, no assumed distribution shape, and no band: between two anchors the
  map is exactly what the two forms measured there, and outside the anchor range
  it is held at the extreme anchor rather than extrapolated.

The linked value of a rung is therefore stable: it depends on the fixed base
form and on the anchors, never on the shortlist being routed this tick. A model
missing from the base form still receives a linked score -- it is expressed on
the base scale through the transform -- but the report says it was not part of
the base capture.

When the conditions fail the module refuses to certify a scale instead of
approximating one: no base form means no linked score, and an anchor set whose
measured order disagrees between the two forms beyond one base-form resolution
step means the forms are not comparable this tick, so the linked scale is
withheld and the reason is reported.

A rung that does not report a dimension is *missing*, not zero: it carries no
key for that dimension and is therefore ineligible for a tier that requires it.
Imputing a score would be a fabricated measurement.
"""
from __future__ import annotations

import hashlib
import json
from bisect import bisect_left, bisect_right
from pathlib import Path

from . import jsonstore

BASE_FORM_VERSION = 2
LEGACY_BASE_FORM_VERSION = 1
CENSUS_FORM_VERSION = 2


def _sample_id(model: str, effort: str) -> str:
    """Return the stable identity for one model/rung measurement."""
    if any(not isinstance(value, str) or not value.strip() or "::" in value
           for value in (model, effort)):
        raise ValueError("census_identity_invalid")
    return f"{model}::{effort}"


def _census_digest(form: dict) -> str:
    """Hash census content for accidental-change detection, not authorization."""
    payload = {key: value for key, value in form.items() if key != "digest"}
    return hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()


def _field_value(entry: dict, field: str) -> float | None:
    """Read one finite field from tasks or the full source numeric inventory.

    Conflicting repeated paths are withheld rather than resolved by precedence.
    """
    values = [
        _numeric((entry.get(section) or {}).get(field))
        for section in ("tasks", "numeric")
    ]
    values.extend(
        _numeric(item.get("value"))
        for item in entry.get("numeric_fields") or []
        if isinstance(item, dict) and item.get("path") == field
    )
    measured = {value for value in values if value is not None}
    return measured.pop() if len(measured) == 1 else None


def _orientation_value(value: float, orientation: str) -> float | None:
    """Put a finite score on the increasing-is-better scale."""
    if orientation == "higher_is_better":
        return value
    if orientation == "lower_is_better":
        return -value
    return None


def capture_census(
    population,
    dimensions: dict[str, str],
    *,
    units: dict[str, str] | None = None,
    orientation: dict[str, str] | None = None,
    source: dict | None = None,
    expected_samples: set[str] | list[str] | tuple[str, ...] | None = None,
) -> dict:
    """Capture every measured model/rung observation in an immutable v2 census.

    ``population`` is the pre-filter score population, shaped as
    ``{model: {effort: entry}}``. No rung is selected over another and raw values
    remain beside the oriented value. ``units`` and ``orientation`` are recorded
    as measurement receipts; an unknown orientation is retained but withheld by
    :func:`link_census` rather than guessed. ``expected_samples`` is an optional
    source-manifest census; missing IDs are recorded instead of disappearing.
    """
    units = dict(units or {})
    orientation = dict(orientation or {})
    observations: dict[str, dict[str, dict]] = {name: {} for name in dimensions}
    samples: list[dict] = []
    for model, variants in (population or {}).items():
        for effort, entry in (variants or {}).items():
            sample = _sample_id(model, effort)
            sample_receipt = {"sample_id": sample, "model": model, "effort": effort, "dimensions": {}}
            for name, field in dimensions.items():
                numeric = _field_value(entry or {}, field)
                if numeric is None:
                    sample_receipt["dimensions"][name] = "missing"
                    continue
                sample_receipt["dimensions"][name] = "measured"
                observations[name][sample] = {
                    "sample_id": sample,
                    "model": str(model),
                    "effort": str(effort),
                    "raw": numeric,
                    "oriented": _orientation_value(
                        numeric, orientation.get(name, "")
                    ),
                    "units": units.get(name, "unknown"),
                    "source": (entry or {}).get("source") or source or {},
                }
            samples.append(sample_receipt)
    actual = {sample["sample_id"] for sample in samples}
    expected = set(expected_samples or ())
    if any(not isinstance(sample, str) or not sample for sample in expected):
        raise ValueError("census_manifest_invalid")
    form = {
        "version": CENSUS_FORM_VERSION,
        "kind": "psychometric-census",
        "fields": dict(dimensions),
        "units": units,
        "orientation": orientation,
        "source": source or {},
        "expected_samples": sorted(expected),
        "missing_samples": sorted(expected - actual),
        "unexpected_samples": sorted(actual - expected) if expected else [],
        "samples": sorted(samples, key=lambda item: item["sample_id"]),
        "observations": {
            name: dict(sorted(values.items()))
            for name, values in observations.items() if values
        },
    }
    form["digest"] = _census_digest(form)
    return form


def load_census(
    path,
    population,
    dimensions: dict[str, str],
    *,
    complete: bool = False,
    units: dict[str, str] | None = None,
    orientation: dict[str, str] | None = None,
    source: dict | None = None,
    expected_samples: set[str] | list[str] | tuple[str, ...] | None = None,
) -> tuple[dict, str]:
    """Load or create the immutable all-rung v2 census and return its status.

    Existing files are never rewritten. A missing file is created only from a
    complete, routing-independent population; mismatched schema or receipts are
    withheld instead of being silently reused.
    """
    target = Path(path) if path else None
    stored = jsonstore.read(target) if target else None
    expected_units = dict(units or {})
    expected_orientation = dict(orientation or {})
    manifest = set(expected_samples or ())
    if not complete or not manifest:
        return {}, "deferred: complete expected sample manifest is required"
    if target is not None and target.exists():
        if not isinstance(stored, dict) or stored.get("version") != CENSUS_FORM_VERSION:
            return {}, "version_mismatch: census is not an immutable v2 form"
        try:
            intact = stored.get("digest") == _census_digest(stored)
        except (ValueError, TypeError):
            intact = False
        if not intact:
            return {}, "digest_mismatch: census content changed"
        if stored.get("missing_samples") or stored.get("unexpected_samples"):
            return {}, "manifest_mismatch: stored census is incomplete"
        if stored.get("fields") != dict(dimensions):
            return {}, "fields_mismatch: census measures different constructs"
        if stored.get("units", {}) != expected_units or stored.get("orientation", {}) != expected_orientation:
            return {}, "receipt_mismatch: census units or orientation changed"
        if not isinstance(stored.get("observations"), dict) or not stored.get("observations"):
            return {}, "unreadable: census has no observations"
        return stored, "reused"
    if not population or not complete:
        return {}, "deferred: population is not a complete measured census"
    form = capture_census(
        population, dimensions, units=expected_units,
        orientation=expected_orientation, source=source,
        expected_samples=manifest,
    )
    if form["missing_samples"] or form["unexpected_samples"]:
        return {}, "manifest_mismatch: population differs from expected sample census"
    if not form["observations"]:
        return {}, "deferred: census has no finite observations"
    if target is not None:
        jsonstore.write_atomic(target, form)
    return form, "captured"


def link_census(
    ladders: dict,
    dimensions: dict[str, str],
    base: dict,
    population=None,
    *,
    units: dict[str, str] | None = None,
    orientation: dict[str, str] | None = None,
    expected_samples: set[str] | list[str] | tuple[str, ...] | None = None,
) -> tuple[dict, dict]:
    """Link every current model/rung in a v2 census, with withholding receipts.

    The returned pair is ``(linked_ladders, report)``. Each dimension is linked
    independently from all exact model/rung sample IDs shared with the immutable
    base. Missing anchors, invalid receipts, and non-finite values are reported
    in ``report["withheld"]``; they never become zero or a fabricated score.
    """
    report = {"version": CENSUS_FORM_VERSION, "linked": [], "withheld": []}
    if not isinstance(base, dict) or base.get("version") != CENSUS_FORM_VERSION:
        report["withheld"].append({"reason": "missing_v2_base"})
        return {}, report
    try:
        intact = base.get("digest") == _census_digest(base)
    except (ValueError, TypeError):
        intact = False
    if not intact:
        report["withheld"].append({"reason": "base_digest_mismatch"})
        return {}, report
    if not expected_samples:
        report["withheld"].append({"reason": "current_manifest_required"})
        return {}, report
    if units is None or orientation is None:
        report["withheld"].append({"reason": "current_measurement_receipts_required"})
        return {}, report
    if (base.get("fields") != dimensions or base.get("units") != units
            or base.get("orientation") != orientation):
        report["withheld"].append({"reason": "current_measurement_receipt_mismatch"})
        return {}, report
    current = capture_census(
        population if population is not None else ladders,
        dimensions, units=units, orientation=orientation,
        expected_samples=expected_samples,
    )
    if current["missing_samples"] or current["unexpected_samples"]:
        report["withheld"].append({"reason": "current_manifest_mismatch",
                                  "missing": current["missing_samples"],
                                  "unexpected": current["unexpected_samples"]})
        return {}, report
    base_obs = base.get("observations") or {}
    maps = {}
    base_samples = {
        item["sample_id"] for item in (base.get("samples") or [])
        if isinstance(item, dict) and isinstance(item.get("sample_id"), str)
    }
    current_samples = {
        item["sample_id"] for item in (current.get("samples") or [])
        if isinstance(item, dict) and isinstance(item.get("sample_id"), str)
    }
    report["samples"] = {"base": len(base_samples), "current": len(current_samples)}
    for name in dimensions:
        before = base_obs.get(name) or {}
        now = current["observations"].get(name) or {}
        orientation = (base.get("orientation") or {}).get(name, "")
        if orientation not in {"higher_is_better", "lower_is_better"}:
            report["withheld"].append({"dimension": name, "reason": "unknown_orientation"})
            continue
        pairs = [
            (before[sample]["oriented"], item["oriented"])
            for sample, item in now.items()
            if sample in before and isinstance(item.get("oriented"), (int, float))
            and isinstance(before[sample].get("oriented"), (int, float))
        ]
        if not (base.get("units") or {}).get(name) or (base.get("units") or {}).get(name) == "unknown":
            report["withheld"].append({"dimension": name, "reason": "unknown_units"})
            continue
        if not pairs:
            report["withheld"].append({
                "dimension": name,
                "reason": "no_common_sample_ids",
                "sample_ids": sorted(base_samples & current_samples),
            })
            continue
        transform = equate(
            [item["oriented"] for item in before.values() if isinstance(item.get("oriented"), (int, float))],
            [item["oriented"] for item in now.values() if isinstance(item.get("oriented"), (int, float))],
            pairs,
        )
        if transform is None:
            report["withheld"].append({"dimension": name, "reason": "unidentified"})
            continue
        base_values = [
            item["oriented"] for item in before.values()
            if isinstance(item.get("oriented"), (int, float))
        ]
        reversed_pairs = inversions(pairs, base_values)
        if reversed_pairs:
            report["withheld"].append({
                "dimension": name,
                "reason": "anchor_inversion",
                "count": reversed_pairs,
            })
            continue
        maps[name] = transform
        report["linked"].append({"dimension": name, "sample_ids": sorted(now)})
    out: dict[str, dict] = {}
    for model, variants in (ladders or {}).items():
        converted = {}
        for effort, entry in (variants or {}).items():
            sample = _sample_id(str(model), str(effort))
            dims = {}
            for name, transform in maps.items():
                observed = (current["observations"].get(name) or {}).get(sample)
                if observed and isinstance(observed.get("oriented"), (int, float)):
                    dims[name] = transform(observed["oriented"])
            if dims:
                converted[effort] = {**entry, "dims": dims}
        if converted:
            out[model] = converted
    return out, report


def _numeric(value) -> float | None:
    """Return a finite numeric measurement, or ``None`` when it is absent."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    numeric = float(value)
    if numeric != numeric or numeric in (float("inf"), float("-inf")):
        return None
    return numeric


def _measured(value) -> bool:
    """Return whether a value is a finite numeric measurement."""
    return _numeric(value) is not None


def percentile_rank(scores):
    """``fn(value) -> 0..100`` using the midrank CDF of ``scores``.

    Ties share their average rank, the worst measured rung sits above 0 and the
    best below 100, so a percentile never claims an unmeasured extreme.
    """
    ordered = sorted(scores)
    size = len(ordered)
    if not size:
        return lambda value: 0.0

    def rank(value: float) -> float:
        """Evaluate the empirical midrank percentile while preserving score ties."""
        low = bisect_left(ordered, value)
        high = bisect_right(ordered, value)
        return 100.0 * (low + 0.5 * (high - low)) / size

    return rank


def lineage(slug: str, population) -> str:
    """The measured model a deployment slug derives from.

    Deployment names are built by extending a model name: ``gpt-6-luna`` gains
    ``-decision`` or ``-preview`` for a derived endpoint. A slug whose
    hyphen/underscore/slash-delimited tokens strictly extend another slug's
    tokens is a derivative of that slug, and the *longest* such parent in the
    population is its lineage -- so a family gains anchors by existing, without
    a suffix vocabulary or a model name written into the code.

    A slug with no parent is its own lineage: a self-anchor, and the population
    member that a derived deployment is linked through.
    """
    parts = _tokens(slug)
    best = ""
    for candidate in population or {}:
        if candidate == slug:
            continue
        head = _tokens(candidate)
        if not head or len(head) >= len(parts):
            continue
        if parts[:len(head)] == head and len(candidate) > len(best):
            best = candidate
    return best or slug


def _tokens(slug: str) -> tuple[str, ...]:
    """Slug split into its name components, for ancestry, not for display."""
    out: list[str] = []
    current = ""
    for char in str(slug or ""):
        if char in "-_/.: ":
            if current:
                out.append(current.lower())
                current = ""
        else:
            current += char
    if current:
        out.append(current.lower())
    return tuple(out)


def anchors(population, dimension: str, field: str) -> dict[str, list[str]]:
    """``{lineage: [members measured on this construct]}``, found in the data.

    Membership requires only that the lineage was measured on this construct:
    a model with no relative is its own single-member lineage, and it is an
    anchor as soon as the base form and the current form have both observed it.
    """
    families: dict[str, list[str]] = {}
    for slug, variants in (population or {}).items():
        if not any(
            _measured((entry or {}).get("tasks", {}).get(field))
            for entry in (variants or {}).values()
        ):
            continue
        families.setdefault(lineage(slug, population), []).append(slug)
    merged: dict[str, list[str]] = {}
    for parent, members in families.items():
        if lineage(parent, population) == parent:
            merged[parent] = sorted(members)
    return merged


def capture(population, dimensions: dict) -> dict:
    """The base form: every raw observation of the in-scope population.

    ``dimensions`` maps a construct name to the AA field that measures it. The
    values are stored raw, one per model, so a later equating reads the same
    numbers the published form had -- nothing is filtered, scaled or rounded
    away at capture time.
    """
    observed: dict[str, dict[str, float]] = {name: {} for name in dimensions}
    for slug, variants in (population or {}).items():
        best: dict[str, float] = {}
        for entry in (variants or {}).values():
            reported = (entry or {}).get("tasks") or {}
            for name, field in dimensions.items():
                numeric_score = _numeric(reported.get(field))
                if numeric_score is None:
                    continue
                if name not in best or numeric_score > best[name]:
                    best[name] = numeric_score
        for name, score in best.items():
            observed[name][slug] = score
    return {
        "version": BASE_FORM_VERSION,
        "fields": dict(dimensions),
        "observed": {
            name: dict(sorted(scores.items()))
            for name, scores in observed.items()
            if scores
        },
    }


def digest(form: dict) -> str:
    """A stable identity for the base form, so a scale change is visible.

    Two refreshes that show the same linked scale must show the same digest; a
    changed base form changes the digest, which is how a moved score is traced
    to the measurement instead of being mistaken for a model's improvement.
    """
    payload = json.dumps(
        {
            "version": (form or {}).get("version"),
            "observed": {
                name: dict(sorted(scores.items()))
                for name, scores in ((form or {}).get("observed") or {}).items()
            },
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def load_base_form(path, population, dimensions: dict,
                   complete: bool = True) -> tuple[dict, str]:
    """``(base_form, status)``: the persisted form, created once from today's data.

    The base form is append-only: the first capture is the fixed form every
    later refresh equates to, and a re-capture would move the scale under
    observations that have already been certified. So an existing file wins and
    the status says so; only its absence allows a capture.

    A file written by an older version, or for a different construct mapping, is
    not silently reused: scores measured against another field are not the same
    measurement, so the status reports the mismatch and the base form is empty.
    A caller that gets ``{}`` publishes the link as unavailable instead of
    computing a percentile on whatever shortlist is present.

    ``complete`` says whether ``population`` is the pre-filter, in-scope
    population rather than the shortlist this tick could route. A form captured
    from the shortlist would permanently exclude the models that were blocked or
    unroutable today, which the first capture can never repair, so the capture is
    deferred until a population exists that was measured independently of
    routing eligibility.
    """
    target = Path(path) if path else None
    stored = jsonstore.read(target) if target else None
    if target is not None and target.exists() and (
        not isinstance(stored, dict) or not stored.get("observed")
    ):
        # The file exists but cannot be read as a form. Re-capturing here would
        # move the scale under scores that were already certified against it,
        # so the file is left exactly as it is and the run reports the problem.
        return {}, "unreadable: the base form exists but could not be parsed"
    if not isinstance(stored, dict) or not stored.get("observed"):
        if not population or not complete:
            return {}, (
                "deferred: the population is still the routing shortlist, not "
                "the measured in-scope population"
            )
        form = capture(population, dimensions)
        if target is not None and form["observed"]:
            jsonstore.write_atomic(target, form)
        return form, "captured"
    if stored.get("version") not in (LEGACY_BASE_FORM_VERSION, BASE_FORM_VERSION):
        return {}, "version_mismatch: base form was written by another version"
    stored_fields = stored.get("fields") or {}
    requested_fields = dict(dimensions)
    observed = {
        name: dict(scores)
        for name, scores in (stored.get("observed") or {}).items()
    }

    def capture_missing(names):
        """Capture only newly observed constructs, never rewrite old scores."""
        additions = capture(population, {
            name: requested_fields[name] for name in names
        }).get("observed") or {}
        return {
            name: scores for name, scores in additions.items() if scores
        }

    if stored_fields == requested_fields:
        missing = [
            name for name in requested_fields
            if not observed.get(name)
        ]
        additions = capture_missing(missing) if complete and missing else {}
        if additions:
            updated = dict(stored)
            updated["version"] = BASE_FORM_VERSION
            updated["observed"] = {**observed, **additions}
            if target is not None and not jsonstore.write_atomic(target, updated):
                return stored, "unavailable: could not persist new observations"
            return updated, "updated: captured previously unobserved dimensions"
        return stored, "reused" if not missing else (
            "deferred: requested dimensions remain unobserved"
        )
    if stored.get("version") == LEGACY_BASE_FORM_VERSION and isinstance(stored_fields, dict):
        # CalendarBench was added after version 1. Preserve every observed
        # legacy dimension and append the new field only after a complete,
        # measured population supplies the added observations. Otherwise keep
        # the legacy file untouched so a later refresh can retry safely.
        added = {
            name: field for name, field in requested_fields.items()
            if name not in stored_fields
        }
        compatible = bool(added) and all(
            name in requested_fields and requested_fields[name] == field
            for name, field in stored_fields.items()
        )
        if compatible and not complete:
            return stored, "deferred: the population is still the routing shortlist, not the measured in-scope population"
        if compatible and complete:
            additions = capture_missing(added)
            if set(additions) != set(added):
                return stored, "deferred: added dimensions are not fully observed"
            migrated = dict(stored)
            migrated["version"] = BASE_FORM_VERSION
            migrated["fields"] = requested_fields
            migrated["observed"] = {**observed, **additions}
            if target is not None and not jsonstore.write_atomic(target, migrated):
                return stored, "unavailable: could not persist migrated base form"
            return migrated, "migrated: appended new dimensions to the fixed base form"
    return {}, "fields_mismatch: base form measures different constructs"


def equate(base_scores, current_scores, pairs):
    """``fn(x_current) -> percentile on the base form``.

    ``pairs`` are the anchor observations ``[(base_score, current_score), ...]``:
    one model measured in both forms. Each pair becomes a point
    ``(F_current(current_score), G_base(base_score))`` on the two percentile
    scales, and the transform joins the points in order with straight lines --
    the empirical relation between the forms, with no smoothing. Below and above
    the anchor range the map holds its extreme anchor instead of extrapolating a
    scale nothing measured.

    Returns ``None`` when there is no anchor to relate the forms through: that
    is the case in which a percentile would be a shortlist artefact, not an
    equated score.
    """
    if not pairs:
        return None
    current = percentile_rank(list(current_scores or []))
    base = percentile_rank(list(base_scores or []))
    points = sorted((current(now), base(then)) for then, now in pairs)
    if len(points) == 1:
        shift = points[0][1] - points[0][0]

        def shifted(value: float) -> float:
            """Map a current percentile using the only observed common-item offset."""
            return _clamp(current(value) + shift)

        return shifted

    xs = [point[0] for point in points]
    ys = [point[1] for point in points]

    def mapped(value: float) -> float:
        """Interpolate common-item percentile pairs, clamping outside anchor support."""
        here = current(value)
        if here <= xs[0]:
            return _clamp(ys[0])
        if here >= xs[-1]:
            return _clamp(ys[-1])
        position = bisect_right(xs, here) - 1
        left, right = xs[position], xs[position + 1]
        if right == left:
            return _clamp(ys[position + 1])
        share = (here - left) / (right - left)
        return _clamp(ys[position] + share * (ys[position + 1] - ys[position]))

    return mapped


def _clamp(value: float) -> float:
    """Bound a linked percentile to the closed interval from zero to one hundred."""
    return 0.0 if value < 0 else 100.0 if value > 100 else value


def anchor_pairs(population, base, dimension: str, field: str) -> tuple[list, dict]:
    """``(pairs, report)`` for one construct: the common items measured in both forms.

    A pair is a model observed on the base form and observed again now. Derived
    deployments are folded into their lineage before pairing, so ``-decision``
    and its parent are not two independent anchors: they measure one model, and
    a lineage contributes the observation of its strongest measured member on
    each side.
    """
    stored = ((base or {}).get("observed") or {}).get(dimension) or {}
    families = anchors(population, dimension, field)
    pairs = []
    used: dict[str, list[str]] = {}
    for parent, members in sorted(families.items()):
        before = [stored[name] for name in members if name in stored]
        now = []
        for name in members:
            for entry in ((population or {}).get(name) or {}).values():
                numeric_score = _numeric(
                    ((entry or {}).get("tasks") or {}).get(field)
                )
                if numeric_score is not None:
                    now.append(numeric_score)
        if before and now:
            pairs.append((max(before), max(now)))
            used[parent] = sorted(members)
    report = {
        "anchors": len(pairs),
        "lineages": used,
        # A single anchor can only shift the scale, not relate its slope, and
        # that is stated rather than passed off as an equating.
        "identified": "slope" if len(pairs) > 1 else (
            "shift" if pairs else "none"
        ),
    }
    return pairs, report


def inversions(pairs, base_scores) -> int:
    """Anchor pairs that reverse an order the base form resolves.

    A common item that improved while its equated position fell means the two
    forms are not measuring the same construct this tick. Only a reversal the
    base form itself can resolve counts: two anchors one base measurement step
    apart may swap in the noise and say nothing, so the step is derived from the
    base form's own sample (``100 / N`` percentile points) rather than written
    down. The count is reported so a caller can withhold the scale instead of
    certifying a floor from it.
    """
    scores = list(base_scores or [])
    if not scores or not pairs:
        return 0
    rank = percentile_rank(scores)
    step = 100.0 / len(scores)
    ordered = sorted(pairs)
    count = 0
    for left in range(len(ordered)):
        for right in range(left + 1, len(ordered)):
            if ordered[right][1] >= ordered[left][1]:
                continue
            if abs(rank(ordered[right][0]) - rank(ordered[left][0])) > step:
                count += 1
    return count


def link(ladders: dict, dimensions: dict, base: dict, population=None) -> dict:
    """Ladders whose rungs carry ``dims = {dimension: equated percentile}``.

    ``dimensions`` maps a construct name to the AA field that measures it;
    ``base`` is the fixed base form and ``population`` is the population this
    tick measured (used for the current-form percentile and the anchors). This
    module owns the equating, not the taxonomy, so a new eval is a data change.

    The returned rung keeps its aggregate ``index``, its raw ``tasks`` and its
    prices untouched. The published index is AA's own composite and stays
    available for reporting; it is never used to decide whether a rung reaches a
    task-specific floor.

    No base form, or a construct with no anchor relating the two forms, means no
    equated scale for that construct: it is absent from ``dims`` and the caller
    reports the comparison as unavailable instead of computing a percentile on
    whatever shortlist happens to be present.
    """
    observed = ((base or {}).get("observed") or {})
    if not observed:
        return {}
    population = population if population is not None else ladders
    # Use the same model-level observation as the fixed form: the strongest
    # measured effort per model and construct. Raw effort rows still determine
    # their own linked scores below, but must not reweight the population CDF.
    current = capture(population, dimensions)["observed"]
    maps = {}
    for name, field in dimensions.items():
        if name not in observed:
            continue
        base_scores = list(observed[name].values())
        pairs, _ = anchor_pairs(population, base, name, field)
        transform = equate(base_scores, list(current.get(name, {}).values()), pairs)
        if transform is None:
            # No common item relates the two forms, so there is no equated
            # score to give: a midrank against the base distribution would be a
            # shortlist percentile wearing an equating's name. The construct is
            # left out and the caller reports it as unavailable.
            continue
        if inversions(pairs, base_scores):
            # The anchors disagree with the order the base form resolved, which
            # says the two forms do not measure the same construct this tick.
            # No floor may be certified from a scale that moved.
            continue
        maps[name] = transform
    if not maps:
        return {}
    out: dict[str, dict] = {}
    for model, variants in (ladders or {}).items():
        converted = {}
        for effort, entry in (variants or {}).items():
            reported = (entry or {}).get("tasks") or {}
            dims = {}
            for name, field in dimensions.items():
                if name not in maps:
                    continue
                numeric_score = _numeric(reported.get(field))
                if numeric_score is not None:
                    dims[name] = maps[name](numeric_score)
            if dims:
                converted[effort] = {**entry, "dims": dims}
        if converted:
            out[model] = converted
    return out


def scale_report(base: dict, population, dimensions: dict) -> dict:
    """Per-construct coverage and anchor status, for the run summary.

    ``measured`` counts the population observed on the construct now,
    ``base`` counts the fixed form's observations, and ``missing`` is what the
    population did not report -- kept as missing rather than zero.
    """
    report = {}
    for name, field in dimensions.items():
        pairs, anchor_report = anchor_pairs(population, base, name, field)
        observed = anchor_report["anchors"]
        report[name] = {
            "field": field,
            "base": len(((base or {}).get("observed") or {}).get(name) or {}),
            "population": len([
                slug for slug, variants in (population or {}).items()
                if any(
                    _measured(((entry or {}).get("tasks") or {}).get(field))
                    for entry in (variants or {}).values()
                )
            ]),
            "anchors": observed,
            "link": (
                "anchored" if anchor_report["anchors"] else "withheld"
            ),
            "identified": anchor_report["identified"],
            "inversions": inversions(
                pairs,
                list((((base or {}).get("observed") or {}).get(name) or {}).values()),
            ),
        }
    return report
