"""Anchored percentile linking of the AA task evals to a fixed reference form.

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

What is done instead is the operation the data supports: **anchored percentile
linking to a fixed reference form**. The reference form is the full in-scope
population AA published for that construct (every model the score cache holds,
including open-weight models and models that are not routable), captured once
per refresh and identified by a digest. For raw score ``x`` on construct ``d``

    link_d(x) = 100 * (#{X < x} + 0.5 * #{X = x}) / N,   X drawn from the reference form

i.e. the midrank CDF of the reference distribution. It is monotone, ties share
their average rank, the worst observed rung sits above 0 and the best below 100,
and it is *stable*: the value of an observation depends only on the fixed
reference, never on which other candidates are being routed this tick.

True equipercentile equating relates two forms ``X`` and ``Y`` observed in the
same population, through ``G^-1(F(x))`` (Kolen & Brennan, 2014). AA publishes one
form per construct, and versions of one benchmark are collapsed to a single
construct rather than treated as independent evidence, so there is no second
form to equate against. The honest statement is therefore a link, and that is
what the report calls it. When the reference form is unavailable, no linked
score is produced: rows keep their raw values, comparisons across forms are
marked unavailable, and no tier floor is certified from them.

A rung that does not report a dimension is *missing*, not zero: it carries no key
for that dimension and is therefore ineligible for a tier that requires it.
Imputing a score would be a fabricated measurement.
"""
from __future__ import annotations

import hashlib
import json
from bisect import bisect_left, bisect_right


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
        low = bisect_left(ordered, value)
        high = bisect_right(ordered, value)
        return 100.0 * (low + 0.5 * (high - low)) / size

    return rank


def reference_form(population: dict, dimensions: dict) -> dict:
    """``{dimension: sorted raw scores}`` drawn from the full population.

    ``population`` is a ladder-shaped mapping of every model the measurement
    covers -- not the routing shortlist -- so the reference is a fixed form for
    the tick. A dimension with no observation is absent rather than empty: a
    construct nothing measured has no scale to link to.
    """
    values: dict[str, list[float]] = {name: [] for name in dimensions}
    for variants in (population or {}).values():
        for entry in (variants or {}).values():
            if not isinstance(entry, dict):
                continue
            reported = entry.get("tasks") or {}
            for name, field in dimensions.items():
                score = reported.get(field)
                if _measured(score):
                    values[name].append(float(score))
    return {name: sorted(values[name]) for name in dimensions if values[name]}


def digest(reference: dict) -> str:
    """A stable identity for the reference form, so a scale change is visible.

    Two refreshes that show the same linked scale must show the same digest; a
    changed population changes the digest, which is how a moved score is traced
    to the measurement instead of being mistaken for a model's improvement.
    """
    payload = json.dumps(
        {name: scores for name, scores in sorted(reference.items())},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def link(ladders: dict, dimensions: dict, reference: dict) -> dict:
    """Ladders whose rungs carry ``dims = {dimension: linked percentile}``.

    ``dimensions`` maps a construct name to the AA field that measures it;
    ``reference`` is the fixed reference form from ``reference_form``. This
    module owns the linking, not the taxonomy, so a new eval is a data change.

    The returned rung keeps its aggregate ``index``, its raw ``tasks`` and its
    prices untouched. The published index is AA's own composite and stays
    available for reporting; it is never used to decide whether a rung reaches a
    task-specific floor.

    No reference form means no linked scale: the result is empty and the caller
    reports the comparison as unavailable instead of computing a percentile on
    whatever shortlist happens to be present.
    """
    if not reference:
        return {}
    population = reference
    ranks = {
        name: percentile_rank(population.get(name) or [])
        for name in dimensions
        if population.get(name)
    }
    out: dict[str, dict] = {}
    for model, variants in (ladders or {}).items():
        converted = {}
        for effort, entry in (variants or {}).items():
            reported = entry.get("tasks") or {}
            dims = {}
            for name, field in dimensions.items():
                if name not in ranks:
                    continue
                score = reported.get(field)
                if _measured(score):
                    dims[name] = ranks[name](float(score))
            if dims:
                converted[effort] = {**entry, "dims": dims}
        if converted:
            out[model] = converted
    return out


def _measured(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)
