"""Per-dimension equipercentile equating of the AA task evals.

Artificial Analysis publishes raw scores on scales that are not comparable: a
proportion correct, a dollar value delivered per hour, a net score that can go
negative. Two scores on different scales are not two measurements of the same
thing, so they are never added and never averaged. Each eval is a *dimension* of
its own, and each dimension is placed on a common metric by equipercentile
equating before anything compares two candidates.

The equating is the single-group design of Kolen & Brennan (2014):

* the population is the rungs this roster measured, so the equating function is
  produced by the same deployments the router chooses between;
* the raw score ``x`` is mapped to its percentile rank

      PR(x) = 100 * (#{X < x} + 0.5 * #{X = x}) / N

  i.e. the midrank cumulative distribution, which maps ties to their average
  rank instead of breaking them arbitrarily;
* the target metric is the percentile scale itself, so the equating function is
  the identity link ``G^-1(F(x))`` with ``G`` uniform -- the monotone transform
  that puts every dimension on 0-100 while preserving each dimension's order.

Two limits are stated rather than hidden. There is no smoothing and no
chaining: with sparse rungs a smoothed equipercentile curve would invent
information the roster does not have, and a chain of pairwise links would make
the result depend on the link order. A dimension whose measured values are all
equal has no resolution, so every rung ties at the 50th percentile and no tier
band can separate them -- which is the correct reading of a dimension that did
not discriminate.

A rung that does not report a dimension is *missing*, not zero: it carries no
key for that dimension and is therefore ineligible for a tier that requires it.
Imputing a score would be a fabricated measurement.
"""
from __future__ import annotations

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


def equate(ladders: dict, dimensions: dict) -> dict:
    """Ladders whose rungs carry ``dims = {dimension: equated percentile}``.

    ``dimensions`` maps a construct name to the AA field that measures it. The
    mapping is the caller's: this module owns the equating, not the taxonomy, so
    a new eval is a data change rather than a change to the psychometric code.

    The returned rung keeps its aggregate ``index`` and prices untouched. The
    aggregate index is a published AA composite and stays available for
    reporting and for price-per-index ceilings; it is never used to decide
    whether a rung reaches a task-specific floor.
    """
    population: dict[str, list[float]] = {name: [] for name in dimensions}
    for variants in (ladders or {}).values():
        for entry in (variants or {}).values():
            reported = entry.get("tasks") or {}
            for name, field in dimensions.items():
                score = reported.get(field)
                if _measured(score):
                    population[name].append(float(score))
    ranks = {name: percentile_rank(values) for name, values in population.items()}

    out: dict[str, dict] = {}
    for model, variants in (ladders or {}).items():
        converted = {}
        for effort, entry in (variants or {}).items():
            reported = entry.get("tasks") or {}
            dims = {}
            for name, field in dimensions.items():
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
