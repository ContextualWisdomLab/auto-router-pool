"""Score-equal placement and role assignment as one linear program each.

A tier's entries are fallbacks for the same request, so the router's choice
between them is only sound if they measure the same. "The same" is a vector
question: every Artificial Analysis task eval is its own construct, linked by
its midrank to a fixed reference form, and a tier's floor is a vector over the
constructs that define it. A candidate is admitted only when **every** coordinate clears
the floor; no coordinate is added to another and none is averaged away.

Each decision is one program with one objective -- money, in USD:

* ``roles`` minimises the pool's expected spend per answered request, with the
  quality vector, reliability, capacity and distinctness of every role as
  constraints on the same program;
* ``members`` takes a fixed floor vector and admits the cheapest rung of every
  model that clears every coordinate;
* ``place`` puts the frontier cell at the roster's best measured coordinate
  minus one measured resolution step, and takes the cheapest rung inside it;
* ``schedule`` covers every measured level with the fewest score-equal tiers, as
  a set-covering MILP.

There is no stage sequence and no tie-break order in which a score is traded for
a price by being asked a second time. A quality point never enters an objective,
so it can never be spent; a rule is a constraint of the program, not a filter on
the candidate list; an infeasibility is reported, never papered over.

Cost is not a blended price: a run is priced from the input and output prices
*separately*, weighted by the **measured** token mix of this pool's own traffic
(``set_token_mix``), and the three bills are summed only because they are the
same unit. They are still reported separately, so a saving on one side stays
visible after the fact. When nothing has measured the mix, no run is priced at
all: an invented token mix would be a written-down policy constant deciding
which model looks cheap, so the caller gets ``TokenMixUnmeasured`` instead.
"""
from __future__ import annotations

import math
from math import isfinite

from . import optimize
from .capabilities import EFFORT_ORDER
from .limits import capacity_measured as _capacity_measured


def _scores(rung: dict) -> dict:
    """The rung's measurement vector, never a blended score.

    A rung measured on task evals carries one entry per construct in ``dims``.
    A rung with no task score falls back to the published aggregate index as a
    one-dimensional vector: that is AA's own composite, not a number this pool
    invented, and it is compared against itself only. Nothing here averages two
    dimensions into one.
    """
    dims = rung.get("dims")
    if dims:
        return dims
    index = rung.get("index")
    return {"intel": index} if index is not None else {}


def _vector(value, fill=0.0) -> dict:
    """A scalar as the one-dimensional vector the programs are written over."""
    if isinstance(value, dict):
        return dict(value)
    return {"intel": fill if value is None else value}


def resolution(ladders: dict, dimension: str | None = None) -> float:
    """Quality difference the roster's measurements can actually resolve.

    A tier is a set of fallbacks, so its members are interchangeable only down
    to the smallest step the benchmark expresses. That step is the finest
    adjacent-rung gap in the measured ladders, so no bandwidth is written down
    as a constant and two models are never called equal merely because a loose
    band covers them. A roster with a single rung per model has no resolution
    data and therefore no admissible padding.

    ``dimension`` selects one construct of the measurement vector. Each task
    dimension is linked to its own percentile scale, so each has its own
    resolution: a step in coding percentiles says nothing about a step in hard
    reasoning, and one shared band would be a constant dressed as a measurement.
    """
    gaps = []
    for variants in (ladders or {}).values():
        values = []
        for entry in (variants or {}).values():
            dims = entry.get("dims") or {}
            if dimension is None or (dimension == "intel" and not dims):
                value = entry.get("index")
            else:
                value = dims.get(dimension)
            if value is not None:
                values.append(value)
        values.sort()
        gaps.extend(b - a for a, b in zip(values, values[1:]) if b > a)
    return min(gaps) if gaps else 0.0


def measured_dimensions(ladders: dict) -> set:
    """The task constructs this ladder actually carries.

    An empty set means the caller passed the aggregate ladder: AA's published
    index is then the one dimension in play, and asking for a task vector would
    be asking for a measurement that does not exist.
    """
    return {
        name
        for variants in (ladders or {}).values()
        for entry in (variants or {}).values()
        for name in (entry.get("dims") or {})
    }


def dimensional_resolution(ladders: dict, dimensions) -> dict:
    """``{dimension: resolution}`` for the constructs a caller cares about."""
    return {name: resolution(ladders, name) for name in dimensions}


def bands_for(ladders: dict, dimensions, band=None) -> dict:
    """Per-dimension bands, measured unless the caller pinned them.

    A caller-supplied scalar band states one admissible step for every
    dimension; otherwise each dimension contributes its own measured step.
    """
    if isinstance(band, dict):
        return dict(band)
    if band is not None:
        return {name: band for name in dimensions}
    return dimensional_resolution(ladders, dimensions)

# The token mix of one run, in thousands: how much context this pool's traffic
# actually sent in and how much text the deployment returned. Prices are quoted
# per million tokens, so a run costs
# ``in_price * in_k / 1000 + out_price * out_k / 1000``. The mix is measured from
# the gateway spend log by ``limits.log_mix`` / ``limits.measured_mix`` and
# installed once per tick;
# nothing here states a mix, because the shape of a request is a fact about the
# workload, not a policy.
TOKEN_MIX: dict | None = None


class TokenMixUnmeasured(RuntimeError):
    """The log has not measured what a run costs, so no run can be priced."""


def set_token_mix(values) -> None:
    """Install the mix the spend log measured: ``{"in": k, "out": k}`` per run.

    ``in`` and ``out`` are mean thousands of tokens per turn, so the two prices
    are weighted by what this pool actually spent rather than by a written-down
    profile. A mix with no usable measurement is refused instead of defaulted.
    """
    global TOKEN_MIX
    if isinstance(values, dict):
        inside = values.get("in")
        outside = values.get("out")
        if (
            isinstance(inside, (int, float))
            and not isinstance(inside, bool)
            and isinstance(outside, (int, float))
            and not isinstance(outside, bool)
            and inside >= 0
            and outside >= 0
            and (inside or outside)
        ):
            TOKEN_MIX = {"in": float(inside), "out": float(outside)}
            return
    TOKEN_MIX = None


def token_mix() -> dict:
    """The measured mix, or ``TokenMixUnmeasured`` when nothing measured one."""
    if TOKEN_MIX is None:
        raise TokenMixUnmeasured("token_mix_unmeasured")
    return dict(TOKEN_MIX)


# Reasoning tokens are billed as output tokens, so a rung that thinks longer
# costs more even when the per-token price is identical. The multiplier is not a
# written-down number: ``calibrate.multipliers`` measures the output tokens each
# effort rung actually produced on this gateway, relative to ``medium``. A rung
# the log has not measured is priced at its declared price with no invented
# premium -- the report says the effort cost is unmeasured instead of assuming
# 2x or 4x.
REASONING_MULTIPLIER: dict[str, float] = {}
# The mean multiplier of the effort mix this traffic actually ran. The measured
# token mix already contains that mix's reasoning, so a rung is priced relative
# to it rather than on top of it.
REASONING_BASELINE: float = 1.0


def set_reasoning_multipliers(values, baseline=None) -> None:
    """Replace the effort multipliers with the ones the spend log measured.

    A rung absent from ``values``, or carrying no measurement, is priced at 1.0:
    nothing has measured how much more output that rung produces, so charging a
    guessed premium would be a constant dressed as a measurement. ``medium``
    stays the unit the ratios were measured against.

    The ladder is not written down here either: the measured rungs are the
    vocabulary, so a provider that adds a rung needs no change in this module.
    """
    global REASONING_MULTIPLIER, REASONING_BASELINE
    updated: dict[str, float] = {}
    for effort, value in (values or {}).items():
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
            updated[str(effort)] = float(value)
    updated["medium"] = 1.0
    REASONING_MULTIPLIER = updated
    REASONING_BASELINE = (
        float(baseline)
        if isinstance(baseline, (int, float)) and not isinstance(baseline, bool)
        and baseline > 0
        else 1.0
    )


def cost(rung: dict, mix=None) -> float:
    """Price of one run at the given (or measured) token mix, priced separately.

    Output tokens carry the effort multiplier: reasoning is billed as output,
    so ``max`` can be several times the run cost of ``medium`` at the same
    advertised per-token price.
    """
    # The scalar below is only an ordering key for sorts and tie-breaks; the
    # program itself never optimises it (see ``split_cost``).
    return sum(split_cost(rung, mix))


def efficiency(entry: dict) -> tuple[float, float]:
    """``(input price / index, output price / index)`` for one rung.

    Buying quality with a cheaper token mix is a different question from buying
    it with a cheaper run, so these two ratios are separate constraints: a model
    that is cheap per token but weak per dollar is not a value just because its
    blended run is cheap. A zero index has no meaningful ratio and is capped.
    """
    index = entry.get("index") or 0
    if index <= 0 or entry.get("price_measured") is False:
        return (float("inf"), float("inf"))
    return ((entry.get("in") or 0) / index, (entry.get("out") or 0) / index)


def _rungs(
    variants: dict,
    *,
    allow_indexless: bool = False,
    dimensions: tuple | None = None,
) -> list[dict]:
    """``[{effort, index, in, out, dims}]`` sorted by measured index.

    Only an explicit role construct contract may request index-less rungs, and
    then only its dimensions are copied. Such candidates are priced and solved
    on those raw coordinates; no aggregate score is synthesized.
    """
    rungs = []
    for effort, entry in (variants or {}).items():
        index = entry.get("index")
        if index is None and not allow_indexless:
            continue
        if allow_indexless and (
            isinstance(index, bool) or not isinstance(index, (int, float))
            or not isfinite(index)
        ):
            index = None
        raw_dims = entry.get("dims") or {}
        if allow_indexless:
            if dimensions is not None:
                # Skip if any required dimension is missing entirely
                if dimensions and not all(name in raw_dims for name in dimensions):
                    continue
                if any(
                    isinstance(raw_dims.get(name), bool)
                    or not isinstance(raw_dims.get(name), (int, float))
                    or not isfinite(raw_dims[name])
                    for name in dimensions
                    if name in raw_dims
                ):
                    continue
                dims = {
                    name: float(raw_dims[name])
                    for name in dimensions
                    if name in raw_dims
                }
            else:
                dims = {
                    name: float(value)
                    for name, value in raw_dims.items()
                    if not isinstance(value, bool)
                    and isinstance(value, (int, float))
                    and isfinite(value)
                }
                if index is None and not dims:
                    continue
        else:
            dims = {name: float(value) for name, value in raw_dims.items()}
        raw_in = entry.get("in")
        raw_out = entry.get("out")
        in_measured = isinstance(raw_in, (int, float)) and not isinstance(raw_in, bool) and isfinite(raw_in)
        out_measured = isinstance(raw_out, (int, float)) and not isinstance(raw_out, bool) and isfinite(raw_out)
        price_measured = in_measured and out_measured
        rungs.append(
            {
                "effort": effort,
                "index": index,
                "in": float(raw_in) if in_measured else 0,
                "out": float(raw_out) if out_measured else 0,
                "price_measured": price_measured,
                # The linked task vector travels with the rung, so every
                # program below can constrain each construct separately. The
                # raw task scores stay on the ladder untouched.
                "dims": dims,
            }
        )
    return sorted(
        rungs,
        key=lambda rung: (
            rung["index"] is None,
            0 if rung["index"] is None else rung["index"],
        ),
    )


def _free_first(entries: list[tuple], free_models=()) -> list[tuple]:
    """Stable ordering that lets a free deployment lead its model group.

    Only the order changes: the tier's membership and rung choices are settled
    before this runs, so a free model is simply tried first. ``free_models``
    comes from registration metadata -- a model group whose deployments declare
    zero input and output cost -- never from a measured price, so a merely cheap
    model is not mistaken for a free one.
    """
    if not free_models:
        return entries
    return sorted(entries, key=lambda entry: 0 if entry[0] in free_models else 1)


def _effort_rank(effort: str) -> float:
    """How much more output this rung emits, as measured; unmeasured ranks flat.

    The ladder's order is not written down: two rungs are ordered by the output
    multiplier ``calibrate`` measured for them, so a new rung sorts where its
    measured cost puts it. A rung nothing measured ties with every other
    unmeasured rung, which is the honest reading.
    """
    return float(REASONING_MULTIPLIER.get(effort, 1.0))


def effort_ordinal(effort: str) -> float:
    """Position of a rung on the effort ladder, for equal-cost tie-breaks.

    Measured cost already prices a rung when the spend log measured its
    reasoning multiplier. When it has not, every rung of a model costs the
    same in the program, and the tie must still not resolve to max: the
    lower rung clears the same floor with less reasoning, so it is the
    cheaper buy the measurement cannot yet price. An unlisted rung (a
    provider mode such as persistent) sorts above the named ladder --
    it is never the cheap default. This ordinal only ever breaks a cost
    tie; it never trades a quality point for a price.
    """
    if effort in EFFORT_ORDER:
        return float(EFFORT_ORDER.index(effort))
    return float(len(EFFORT_ORDER))


def _cell_entries(models, rungs: dict, target, band, mix=None):
    """``(model, effort, index)`` for every model with a rung inside the cell.

    ``target`` and ``band`` are a scalar (the aggregate index) or a mapping per
    construct. The cell is the intersection of one inequality per coordinate, so
    a rung is inside only when every coordinate is; there is no blended score.
    The rung kept for a model is the cheapest inside the cell, which is the exact
    optimum of a one-variable linear program -- one row per coordinate, one
    objective (USD) -- rather than a scan with tie-break rules.
    """
    cell = _vector(target)
    steps = _vector(band)
    out = []
    for model in models:
        here = []
        for rung in rungs.get(model) or []:
            scores = _scores(rung)
            if all(
                name in scores
                and cell[name] <= scores[name] <= cell[name] + steps.get(name, 0.0)
                for name in cell
            ):
                here.append(rung)
        if not here:
            continue
        rung = min(
            here,
            key=lambda item: (
                run_cost(item, mix),
                effort_ordinal(item["effort"]),
                -min(_scores(item).values()),
            ),
        )
        out.append((model, rung["effort"], rung["index"]))
    return out


def ceiling(variants: dict) -> float | None:
    """Highest measured index of one model, or ``None`` without a ladder."""
    rungs = _rungs(variants)
    return rungs[-1]["index"] if rungs else None


def reliability(entries) -> dict[str, dict]:
    """``{model_group: {ok, bad, samples, rate}}`` from the gateway's call log.

    The spend log is the gateway's own record of what it served and what it
    failed to serve, so a rate here is a count of real requests, not a provider
    claim. Deployments are not separated: the router picks among them by its own
    strategy, and a group that fails either deployment is a group that fails.
    """
    groups: dict[str, dict] = {}
    for entry in entries or ():
        name = str(entry.get("model_group") or "")
        if not name:
            continue
        fact = groups.setdefault(name, {"ok": 0, "bad": 0})
        status = str(entry.get("status") or "").lower()
        fact["bad" if status not in ("success", "successful") else "ok"] += 1
    for fact in groups.values():
        samples = fact["ok"] + fact["bad"]
        fact["samples"] = samples
        fact["rate"] = fact["ok"] / samples if samples else None
    return groups


def _rate(rates: dict | None, name: str) -> float | None:
    """Read a group's measured success rate, leaving missing evidence as None."""
    fact = (rates or {}).get(name)
    return fact.get("rate") if isinstance(fact, dict) else None


def unreliable(rates: dict | None) -> set[str]:
    """Groups the log measured as never answering.

    Reliability is not cut at a written-down rate. A group's expected cost is
    already its run bill divided by its measured success rate, so a group that
    fails half its calls is twice as dear per answered request and loses the
    program on price -- which is the decision a floor would only approximate.
    The one case the cost column cannot express is a group that never answered:
    its expected cost is infinite, and an infinite coefficient is not a program.
    So it is excluded here on the measured fact ``rate == 0``, not on a band.
    """
    return {
        name for name, fact in (rates or {}).items()
        if isinstance(fact, dict)
        and (fact.get("samples") or 0) > 0
        and fact.get("rate") is not None
        and fact["rate"] <= 0
    }


def split_cost(rung: dict, mix=None) -> tuple[float, float, float]:
    """``(input USD, visible output USD, reasoning USD)`` for one run.

    The three bills are separate because they move independently: a model can be
    cheap to prompt, dear to answer and dearer to think, and one blended number
    would hide which one the role is paying for. Reasoning tokens are billed at
    the output rate but they are produced by the effort rung, so they are
    accounted for on their own line: the multiplier says how much more the rung
    emits, and the visible answer is the tokens that were asked for.

    The measured mix is the completion this traffic billed, and that traffic
    already contained whatever reasoning its rungs produced. Applying a rung's
    whole multiplier to it would therefore count the same thinking twice, so the
    multiplier is divided by the measured traffic's own mean (``baseline``): at
    the effort mix the log actually ran, the computed bill equals the measured
    bill, while a rung that reasons more than that mix still costs more. When
    the log cannot say which rungs ran, the baseline is 1.0 and nothing is
    rescaled.
    """
    mix = token_mix() if mix is None else mix
    effort = rung.get("effort")
    multiplier = REASONING_MULTIPLIER.get(effort, 1.0) if isinstance(effort, str) else 1.0
    if REASONING_BASELINE and REASONING_BASELINE > 0:
        multiplier = multiplier / REASONING_BASELINE
    output_usd = (rung.get("out") or 0) * mix["out"] * multiplier / 1000
    share = 0.0 if multiplier <= 1 else 1 - 1 / multiplier
    return (
        (rung.get("in") or 0) * mix["in"] / 1000,
        output_usd * (1 - share),
        output_usd * share,
    )


def run_cost(rung: dict, mix=None) -> float:
    """USD for one run: input, reasoning and visible output added up.

    One unit, so one number: a dollar spent on a prompt and a dollar spent on a
    reasoning token are the same dollar, and adding them is not a blend of
    scores. ``split_cost`` still returns the three sides, which is what the
    report publishes, so the sum never hides where the money went.
    """
    return sum(split_cost(rung, mix))


def escalation_targets(candidates: list, dimensions: tuple, resolutions=None, mix=None,
                       unavailable=(), weights=None) -> list[float]:
    """Measured bill of the band a failed request on each candidate escalates to.

    The decision layer promotes a failed (model, effort) combination one
    measured band above it and never re-serves it on the same rung, so a
    candidate's expected cost must include the retry's bill at its *target*,
    not at itself. The target is the cheapest candidate rung that measures
    strictly above the failed one: every construct coordinate at least as
    strong, and at least one coordinate stronger by that coordinate's own
    measured resolution. When no candidate measures above the rung -- it
    already holds the pool's top band -- the retry stays on the rung and
    the returned cell is ``None``: the objective reads that marker as
    "bill the retry at this rung's own quota-governed run cost", so the
    self-retry is never cheaper than its governed price and no eligibility
    marker can leak into the column as ``inf``.

    ``resolutions`` maps a construct to its measured step; a missing map or a
    missing coordinate falls back to zero, which makes "strictly above" read
    on the raw coordinates alone.

    A rung counts as strictly above only when every coordinate is at least
    as strong as the failed rung's, at least one coordinate clears the
    measured resolution step, *and* at least one coordinate is strictly
    greater than the rung's own value.  This keeps resolution=0 from
    treating equal coordinates as a promotion.

    ``unavailable`` is a set of (name, effort) tuples identifying specific
    rungs that cannot serve as escalation targets. Using (name, effort) pairs
    instead of just names ensures that excluding one bad effort of a model does
    not hide its other, well-priced and supported efforts.

    ``weights`` optionally maps a model group to its quota multiplier; the
    target rung's bill (and the top-band own-bill fallback) is priced through
    it, so a scarce target band is charged at its governed price.
    """
    resolutions = resolutions or {}
    weights = weights or {}
    costs = []
    for name, rung in candidates:
        weight = weights.get(name, 1.0)
        # A None weight (quota exhausted, bound x = 0) bars this rung from
        # being an escalation target: price it at infinity so it is never
        # chosen as a promotion band. An infinite weight has the same effect.
        if weight is None or weight == float("inf"):
            costs.append(float("inf"))
        else:
            costs.append(run_cost(rung, mix) * float(weight))
    targets: list[float] = []
    for index, (name, rung) in enumerate(candidates):
        own = _rung_vector(rung, dimensions)
        best = None
        for other_index, (other_name, other) in enumerate(candidates):
            if other_index == index:
                continue
            # Fix 7: exclude banned/unavailable/unsupported candidates by (name, effort)
            if (other_name, other.get("effort")) in unavailable:
                continue
            vector = _rung_vector(other, dimensions)
            # Fix 2: exclude candidates where all dimensions equal the failed rung
            if all(vector[d] == own[d] for d in dimensions):
                continue
            # Fix 1: only consider rungs that are priced AND available;
            # an unpriced or quota-barred rung (None/infinite cost) is not
            # a promotion band.
            if costs[other_index] is None or costs[other_index] == float("inf"):
                continue
            if any(vector[d] < own[d] for d in dimensions):
                continue
            # A promotion must rise on ONE coordinate by at least that
            # coordinate's own measured resolution step. The strict rise and
            # the measured step must come from the same coordinate: a
            # zero-resolution coordinate (no adjacent rung measured) clears
            # ``own[d] + 0.0`` with an equal score and must never satisfy
            # the predicate alone. a(40,40), b(40,41) with resolution x=0,
            # y=5 must promote to c(60,60), not to b.
            if not any(
                vector[d] > own[d]
                and vector[d] >= own[d] + float(resolutions.get(d, 0.0))
                for d in dimensions
            ):
                continue
            if best is None or costs[other_index] < best:
                best = costs[other_index]
        # Nothing measures above a rung whose ``best`` stayed None, so the
        # retry is served by the rung itself: the cell is the ``None``
        # self-retry marker, which the objective bills at the rung's own
        # quota-governed run cost. A marker, never a price: the quota-barred
        # eligibility marker can no longer leak into the column as ``inf``
        # and make the objective read ``(1 - success) * inf`` (``nan`` when
        # the rung never failed), and a self-retry is priced from the
        # multiplier the program actually carries -- including after a
        # selection-bar relaxation re-admits the rung at the ungoverned
        # multiplier.
        targets.append(best)
    return targets


def _rung_vector(rung: dict, dimensions: tuple) -> dict:
    """The rung's finite coordinates on the given constructs, missing as 0.0.

    Uses `_scores(rung)` so that rungs with only an aggregate ``index``
    (and no per-construct ``dims``) are included via the ``intel``
    coordinate.
    """
    scores = _scores(rung)
    return {d: float(scores.get(d) or 0.0) for d in dimensions}


def _mixture_over(rungs: list[dict], floor: float, mix=None) -> list[tuple] | None:
    """Cheapest effort mixture whose expected index reaches ``floor``.

    Provider effort rungs are coarse (low, medium, high, xhigh, max) and
    only measured rungs exist, so a tier floor usually falls between two
    rungs and the next rung up overshoots it at full price. Routing a
    share of requests at two rungs makes the expected index a
    continuous variable without inventing an unmeasured rung:

        minimise   sum(w[r] * run_cost[r])
        s.t.       sum(w[r] * index[r]) >= floor
                   sum(w[r]) = 1,  w[r] >= 0

    The optimum uses at most two rungs. Returns ``[(effort, weight)]``
    sorted by index, or ``None`` when no rung reaches the floor. A
    single rung at weight 1 is returned when it is already cheapest.

    ``rungs`` is the already-normalised rung list (``index``-sorted); the
    public ``effort_mixture`` accepts a model's ``variants`` mapping instead.
    """
    if not rungs or rungs[-1]["index"] < floor:
        return None
    best = None
    for rung in rungs:
        if rung["index"] >= floor:
            candidate = (run_cost(rung, mix), [(rung["effort"], 1.0)])
            if best is None or candidate[0] < best[0]:
                best = candidate
    # Every lower/upper pair, not only adjacent rungs: a cheap low rung
    # mixed with a cheap high rung can beat both adjacent pairs when the
    # middle rung is dear (index 40/50/60 at cost 10/100/12, floor 50:
    # low+high costs 11, the best adjacent or single candidate 12).
    for position, lower in enumerate(rungs):
        for upper in rungs[position + 1:]:
            if lower["index"] >= floor or upper["index"] < floor:
                continue
            span = upper["index"] - lower["index"]
            if span <= 0:
                continue
            weight_upper = (floor - lower["index"]) / span
            weight_lower = 1.0 - weight_upper
            cost = (weight_lower * run_cost(lower, mix)
                    + weight_upper * run_cost(upper, mix))
            candidate = (cost, [(lower["effort"], weight_lower),
                                (upper["effort"], weight_upper)])
            if best is None or candidate[0] < best[0]:
                best = candidate
    return None if best is None else best[1]


def effort_mixture(variants: dict, floor: float, mix=None) -> list[tuple] | None:
    """Cheapest effort mixture whose expected index reaches ``floor``.

    Provider effort rungs are coarse (low, medium, high, xhigh, max) and
    only measured rungs exist, so a tier floor usually falls between two
    rungs and the next rung up overshoots it at full price. Routing a
    share of requests at two rungs makes the expected index a
    continuous variable without inventing an unmeasured rung:

        minimise   sum(w[r] * run_cost[r])
        s.t.       sum(w[r] * index[r]) >= floor
                   sum(w[r]) = 1,  w[r] >= 0

    The optimum uses at most two rungs. Returns ``[(effort, weight)]``
    sorted by index, or ``None`` when no rung reaches the floor. A
    single rung at weight 1 is returned when it is already cheapest.
    """
    return _mixture_over(_rungs(variants or {}), floor, mix)


def _peak(rungs: list[dict]) -> dict:
    """Highest measured value of each construct one model reached."""
    out: dict[str, float] = {}
    for rung in rungs:
        for name, value in _scores(rung).items():
            if name not in out or value > out[name]:
                out[name] = value
    return out


def _anchor_rung(rungs: list[dict], peak: dict) -> dict:
    """The anchor model's own rung that represents its role floor.

    A model's per-construct peaks can come from different effort rungs. A
    role chooses one rung, so a floor assembled from unrelated peaks can be
    infeasible for the anchor model itself. The representative rung is the
    complete rung with the strongest weakest construct, then the highest
    measured index, then the cheaper effort. In the one-dimensional case this
    is the highest-index rung, which is the peak vector itself.
    """
    dimensions = set(peak)
    complete = [
        rung for rung in rungs
        if dimensions <= set(_scores(rung))
    ]
    choices = complete or list(rungs)
    return max(
        choices,
        key=lambda rung: (
            min(_scores(rung).values()),
            rung["index"] if rung.get("index") is not None else float("-inf"),
            -_effort_rank(rung["effort"]),
        ),
    )


def anchor_scores(ladders: dict, model: str, effort_cap: str | None = None) -> dict | None:
    """The anchor model's representative measurement vector, or ``None``.

    The same rung ``roles`` derives a role floor from: the complete rung
    with the strongest weakest construct. A tier floor for a role is this
    vector -- the level that role's anchor actually measured -- never the
    population peak, which is the premium level and would force every
    tier, budget included, onto the frontier model at its highest rung.

    ``effort_cap`` restricts the representative rung to that effort or
    below, so a low-effort tier's floor is what the anchor measured at low
    effort: an advanced model at ``low`` sets a floor its own low rung
    clears, instead of a peak floor only its high rung can reach.
    """
    rungs = _rungs((ladders or {}).get(model) or {}, allow_indexless=True)
    if effort_cap is not None:
        cap = effort_ordinal(effort_cap)
        in_band = [rung for rung in rungs if effort_ordinal(rung["effort"]) <= cap]
        # A model measured only above the band anchors on its sole
        # evidence rather than vanishing from the floor program.
        rungs = in_band or rungs
    if not rungs:
        return None
    return dict(_scores(_anchor_rung(rungs, _peak(rungs))))


def measured_mix(figures, keys=("in_per_turn", "out_per_turn")) -> dict | None:
    """``{"in": k, "out": k}`` per run from one group's measured traffic.

    The gateway logs what a deployment was sent and what it returned, so the mix
    is read off the traffic the role actually served. A figure measured on too
    few turns to divide is already absent from the log (``limits`` gates it), and
    an absent figure is ``None``, never a zero: zero output tokens is a claim
    about the workload that nothing measured.
    """
    if not isinstance(figures, dict):
        return None
    inside = figures.get(keys[0])
    outside = figures.get(keys[1])
    ok = [
        isinstance(value, (int, float)) and not isinstance(value, bool)
        for value in (inside, outside)
    ]
    if not all(ok) or (not inside and not outside):
        return None
    assert isinstance(inside, (int, float)) and not isinstance(inside, bool)
    assert isinstance(outside, (int, float)) and not isinstance(outside, bool)
    return {"in": float(inside) / 1000.0, "out": float(outside) / 1000.0}


def traffic_mix(figures: dict) -> dict | None:
    """The pool's measured mix, weighted by the turns each group carried.

    One pool-wide reading for the decisions that are not role-specific (tier
    membership and ordering), so a model's tier does not depend on a profile
    label. Weighting by turns keeps a group that answered twice from speaking as
    loudly as one that answered thousands of times.
    """
    inside = outside = weight = 0.0
    for fact in (figures or {}).values():
        if not isinstance(fact, dict):
            continue
        turns = fact.get("turns")
        here = measured_mix(fact)
        if not isinstance(turns, (int, float)) or isinstance(turns, bool):
            continue
        if here is None or turns <= 0:
            continue
        inside += here["in"] * turns
        outside += here["out"] * turns
        weight += turns
    if not weight:
        return None
    return {"in": inside / weight, "out": outside / weight}


def _role_mix(capacities, role, held) -> dict:
    """The measured token mix one role's traffic carries.

    The incumbent's own per-turn figures first -- a role's cost is the shape of
    its workload -- then the pool-wide measured mix, which is still a
    measurement. Nothing measured means ``TokenMixUnmeasured``: a run cannot be
    priced at a mix the log never saw.
    """
    figures = capacities or {}
    own = measured_mix(figures.get((held or {}).get(role) or ""))
    if own is not None:
        return own
    pool = traffic_mix(figures) or TOKEN_MIX
    if pool is None:
        raise TokenMixUnmeasured("token_mix_unmeasured")
    return pool


def _capacity_need(figures) -> dict:
    """The rate a role proved it used, as floors on the program.

    A role's incumbent carried real traffic, so its measured TPM/RPM is a lower
    bound of what the role needs -- not a preference and not a tie-break. A
    figure the log never measured adds no row, because an unmeasured demand is
    not a demand of zero.
    """
    if not _capacity_measured(figures):
        return {}
    return {
        name: float(figures[name])
        for name in ("tpm", "rpm")
        if isinstance(figures.get(name), (int, float)) and figures[name] > 0
    }


class RoleOptimizerUnavailable(RuntimeError):
    """The MILP solver is missing, so no role program can be solved."""


class RoleAssignmentFailed(RuntimeError):
    """A nonempty role program did not yield a valid assignment."""


def _score_source(name: str, sources: dict | None) -> str:
    """The ladder a model is scored from: its own, or the one it borrows."""
    base = (sources or {}).get(name) or name
    # The same spelling the ladder lookup uses (``cli``: ``fetch_variants``), so
    # ``provider/big-1.5`` and ``big-1-5`` are one source.
    return str(base).removesuffix(":free").rsplit("/", 1)[-1].replace(".", "-")


EFFORT_SUFFIXES = ("-high", "-low", "-medium", "-max", "-xhigh", "-minimal")


def _identity_families(names, sources: dict | None = None,
                       witnesses: dict | None = None) -> dict[str, str]:
    """One group identity per source, folding only a witnessed effort variant.

    A stem is claimed in a fixed order: the model that owns the spelling, then
    a borrower registered under that exact name, then a borrower whose slug
    merely normalizes to it. Borrowed slugs that disagree claim nothing, so the
    result never depends on the order the names were visited in.

    An effort-suffixed source folds into its stem's family only when a witness
    attests the shared identity: ``witnesses`` maps the variant to the base
    group a canonical id or model card verified, and the stem must resolve to
    that same group's source. A name stem alone is not an identity -- two
    independently measured models may differ by an effort token -- so an
    unwitnessed variant stays its own family.
    """
    present = sorted(names, key=str)
    stem_to_source: dict[str, str] = {}
    borrowed: list[tuple[str, str, str]] = []
    for candidate in present:
        slug = _score_source(candidate, None)
        resolved = _score_source(candidate, sources)
        stem_to_source[resolved] = resolved
        if slug != resolved:
            borrowed.append((candidate, slug, resolved))
    for candidate, _, resolved in borrowed:
        stem_to_source.setdefault(candidate, resolved)
    aliases: dict[str, set[str]] = {}
    for _, slug, resolved in borrowed:
        aliases.setdefault(slug, set()).add(resolved)
    for slug, claims in aliases.items():
        if len(claims) == 1:
            stem_to_source.setdefault(slug, next(iter(claims)))
    families = {}
    # The fold is decided per score source, not per group name: every group
    # sharing one ladder is one measurement, so they share one family. Two
    # witnesses folding the same source to different targets contradict each
    # other; that source then claims nothing and its groups stay separate.
    folded: dict[str, str] = {}
    conflicted: set[str] = set()
    for name in present:
        source = _score_source(name, sources)
        for suffix in EFFORT_SUFFIXES:
            stem = source[: -len(suffix)]
            if not source.endswith(suffix) or stem not in stem_to_source:
                continue
            base = (witnesses or {}).get(name)
            if base is None or stem_to_source[stem] != _score_source(base, sources):
                continue
            target = stem_to_source[stem]
            claimed = folded.setdefault(source, target)
            if claimed != target:
                conflicted.add(source)
                del folded[source]
            break
    for name in present:
        source = _score_source(name, sources)
        families[name] = source if source in conflicted else folded.get(source, source)
    return families


def variant_witnesses(rows: list[dict], aliases=()) -> dict[str, str]:
    """Verify effort-variant identities from canonical ids and model cards.

    A fold needs evidence that two groups share one upstream model, not a
    shared name stem. Two kinds count, and a name suffix alone counts for
    neither: the variant's own model-card metadata (``base_model`` /
    ``aa_base_model`` / ``benchmark_base``) naming the base group's identity,
    or a deployment whose upstream route is exactly the base group's upstream
    route -- the canonical id the provider serves. Evidence naming several
    distinct bases claims nothing. A group alias is a redirect that repeats
    its target's deployment, so alias rows carry no identity of their own and
    are kept out of the evidence.
    """
    routes: dict[str, set[str]] = {}
    cards: dict[str, set[str]] = {}
    redirected = set(aliases or ())
    for row in rows or []:
        info = row.get("model_info") or {}
        name = row.get("model_name")
        if not isinstance(name, str) or not name or name in redirected:
            continue
        route = (row.get("litellm_params") or {}).get("model")
        if isinstance(route, str) and route:
            routes.setdefault(name, set()).add(route)
        base = (
            info.get("base_model") or info.get("aa_base_model")
            or info.get("benchmark_base")
        )
        if isinstance(base, str) and base:
            cards.setdefault(name, set()).add(_score_source(base, None))
    names = sorted(set(routes) | set(cards), key=str)
    witnesses: dict[str, str] = {}
    for name in names:
        source = _score_source(name, None)
        stem = next(
            (source[: -len(suffix)] for suffix in EFFORT_SUFFIXES
             if source.endswith(suffix)),
            None,
        )
        if stem is None:
            continue
        claimed: set[str] = set()
        for other in names:
            if other == name:
                continue
            other_source = _score_source(other, None)
            if other_source not in (stem, source):
                continue
            # Evidence within one group must agree on exactly one base:
            # two deployments naming different bases cancel each other out.
            card_evidence = cards.get(name) or set()
            if len(card_evidence) > 1:
                # Conflicting card metadata cannot attest any relationship.
                continue
            if card_evidence and (
                other_source in card_evidence or other in card_evidence
            ):
                claimed.add(other)
            elif (not card_evidence or card_evidence == {source}) and (
                routes.get(name, set()) & routes.get(other, set())
            ):
                # A single self-pointing card does not block an exact shared
                # upstream route from proving the relationship.
                claimed.add(other)
        if len(claimed) == 1:
            witnesses[name] = next(iter(claimed))
    return witnesses


def _distinct_sources(ranked: list[str], sources: dict | None,
                      families: dict[str, str] | None = None) -> list[str]:
    """One entry per score source, in rank order.

    Two groups that borrow the same ladder carry the same measurement, so they
    are one point of evidence. Ranking both would let a clone set the second
    role's floor at the first role's level. The group that borrows nothing
    represents the source; otherwise the first in rank order does.

    An effort-variant group (`*-high`, `*-low`, ...) carries its base model's
    ladder and must not compete with its own base. The variant name strips the
    suffix so the lookup finds the base group's ladder, not a clone's own slug.
    ``families`` is a precomputed family map over the full roster (``roles``
    passes the one it shares with the MILP) so ranking and distinctness can
    never disagree about who is a variant of whom.
    """
    groups: dict[str, list[str]] = {}
    if families is None:
        families = _identity_families(ranked, sources)
    for name in ranked:
        groups.setdefault(families[name], []).append(name)
    kept = [
        next((name for name in names if name not in (sources or {})), names[0])
        for names in groups.values()
    ]
    return sorted(kept, key=ranked.index)


def require_role_optimizer() -> None:
    """Refuse to plan roles when the solver is not installed.

    There is no rule-based substitute. A hand-written ranking published under
    the optimizer's name is exactly the fallback this pool does not allow, so
    the refresh stops before it reads the gateway and the previous assignment
    stays live.
    """
    if not optimize.available():
        raise RoleOptimizerUnavailable("role_assignment_solver_unavailable")


def roles(ladders: dict, previous: dict | None = None,
          rates: dict | None = None, capacities: dict | None = None,
          tools: dict | None = None, require_tools: dict | None = None,
          reasoning: dict | None = None, require_reasoning: dict | None = None,
          gaps: list | None = None,
          sources: dict | None = None,
          quality_floors: dict | None = None,
          effort_support: dict | None = None,
          provider_risk: dict | None = None,
          quota: dict | None = None,
          unavailable=(),
          *, required_constructs: tuple[str, ...] | None = None,
          witnesses: dict | None = None,
          anchors_out: dict | None = None,
          anchor_ladders: dict | None = None) -> dict[str, tuple | None]:
    """The pool as one program over all four roles.

    ::

        minimise   sum over roles of calls[role] * expected USD per answered request
                   (run cost + (1 - measured success) x escalation target)
        s.t.       one rung per role
                   every role's quality vector           one row per construct
                   every role's proven capacity          TPM, RPM
                   a model holds only one role
                   the measurement slot is an unmeasured candidate
                   an incumbent keeps its role only at the same minimum cost

    The floors are the roster's own measurements, not tolerances: models are
    ordered by their *weakest* construct (a maximin order, never a mean), the
    k-th model's peak vector sets the k-th role's floor, and the floor sits one
    measured resolution step below that peak -- the smallest difference this
    roster can resolve, taken per construct from the ladders. ``budget`` is the
    pool's measured floor: the weakest model's peak, so the light tiers are
    served at the cheapest rung that still reaches what the roster measured.

    Every rung of every model is a candidate, so the effort level is decided by
    the same program instead of a per-role constant. An incumbent is offered to
    the program as a pin: it keeps its role only when it belongs to a
    minimum-cost assignment, so a tie does not churn traffic and a cheaper pool
    still wins. A group the spend log measured at a zero success rate may not be
    chosen at all: both are constraints, and both are reported.

    A rung measured on constructs but carrying no aggregate index is a
    measured rung: it enters the same program on its construct vector and is
    never discarded as unrated for lacking the composite. ``anchor_ladders``
    is the full measured population the anchor ranks are read from when the
    available roster is too thin for a rank: the floor then keeps the full
    population rank instead of clamping to the weakest available model, which
    is what collapsed every role floor onto one model on 2026-12-28. A role
    whose floor no available candidate reaches is left unfilled and reported,
    so the caller can publish a partial plan instead of relaxing every floor
    until one model holds every role.

    If ``required_constructs`` is provided, a rung is eligible only when it has
    a finite measurement for every named construct; the same construct set is
    used for anchor ranking, derived floors and resolution. An empty contract
    or the aggregate ``intel`` coordinate is invalid, and a contract with no
    complete finite vector fails explicitly as ``role_assignment_incomplete_constructs``;
    it never falls back to an aggregate score or a hand-picked model. Callers
    without a contract retain the legacy all-measured-dimensions behavior and
    continue to reject index-less rungs.

    ``provider_risk`` maps a model to its provider-risk score: 0 means a weak
    provider (thin abuse monitoring or a hard usage cap such as a 5-hour
    quota), 1 means a strong one. It is a tie-break of the same program, not a
    gate: minimised after expected USD, so a weak model is chosen only when it
    is the cheapest way to clear a role, and it never removes a model that no
    stronger alternative can replace.

    Infeasibility is settled in a fixed, reported order by ``choose_pool``:
    dominance pairs first, then the capacity floors, then distinctness. A role
    that still cannot be filled is returned as ``None`` -- the caller reports it
    rather than substituting a model the program rejected.
    """
    plans: dict[str, tuple | None] = {
        role: None for role in ("premium", "primary", "runner_up", "budget")
    }
    unavailable = set(unavailable or ())
    contract_dimensions = None
    if required_constructs is not None:
        contract_dimensions = tuple(sorted(set(required_constructs)))
        if not contract_dimensions or "intel" in contract_dimensions:
            raise RoleAssignmentFailed("role_assignment_invalid_constructs")
    rungs = {
        name: _rungs(
            variants or {},
            allow_indexless=True,
            dimensions=contract_dimensions,
        )
        for name, variants in (ladders or {}).items()
    }
    dimensions = contract_dimensions
    if contract_dimensions is not None:
        rungs = {
            name: [
                rung for rung in choices
                if all(
                    dim in _scores(rung) and isfinite(_scores(rung)[dim])
                    for dim in contract_dimensions
                )
            ]
            for name, choices in rungs.items()
        }
        # Resolution is read from the ladders, so an incomplete rung must leave
        # them too: otherwise it sets the step that every contract floor uses.
        ladders = {
            name: {rung["effort"]: rung for rung in choices}
            for name, choices in rungs.items()
        }
    peaks = {name: _peak(choices) for name, choices in rungs.items() if choices}
    if not peaks:
        if contract_dimensions is not None:
            raise RoleAssignmentFailed(
                "role_assignment_incomplete_constructs:"
                + "+".join(contract_dimensions)
            )
        return plans
    require_role_optimizer()

    # base_model also records a group's own canonical benchmark identity. Only
    # a genuinely different source is borrowed evidence; excluding every key in
    # that metadata map leaves a normal live catalogue with no selectable rung.
    sources = {
        name: source for name, source in (sources or {}).items()
        if _score_source(name, None) != _score_source(name, {name: source})
    }
    excluded = unreliable(rates)
    # Borrowed ladders are not a second quality measurement, so they must not
    # widen the quality population or shrink the measured resolution. The
    # borrower remains a selectable model group below, priced on its own route.
    selectable_ladders = {
        name: choices for name, choices in ladders.items()
        if name not in (sources or {}) and name not in unavailable
    }
    selectable_peaks = {
        name: peak for name, peak in peaks.items()
        if name not in (sources or {}) and name not in unavailable
    }
    # Borrower-only groups are not selectable evidence: exclude them from the
    # quality population as well as the resolution calculation. Otherwise a
    # borrower's peak can raise a role floor that no selectable group can meet.
    population = selectable_peaks or peaks
    if dimensions is None:
        dimensions = sorted({name for peak in population.values() for name in peak})
    steps = dimensional_resolution(selectable_ladders or ladders, dimensions)
    # A maximin order: the model whose weakest construct is strongest leads. No
    # construct is added to another, so a model cannot lead on the strength of
    # one benchmark while failing another that defines the same role.
    ranked = sorted(
        population, key=lambda name: (min(population[name].values()), name), reverse=True
    )
    # A floor derived from a model the reliability reading excluded would ask
    # the roster for quality nothing admissible can deliver. The ranking is
    # taken over the models the program may actually choose.
    ranked = [name for name in ranked if name not in excluded] or ranked
    # The full ranked roster before family de-duplication: a role with a
    # capability requirement re-derives its own representatives from the
    # members that satisfy it, so one incapable representative cannot stand
    # in for a capable family member.
    ranked_all = list(ranked)
    # A group that borrows another's ladder (``base_model``) is the same
    # measurement, so the two take one rank between them. The family map is
    # computed once over the full rung roster and shared with the MILP below,
    # so ranking and distinctness can never disagree about a variant. A
    # variant folds only when a canonical id or model card witnessed the
    # shared identity (``witnesses``); a name stem alone is not one.
    families = _identity_families(rungs, sources, witnesses=witnesses)
    ranked = _distinct_sources(ranked, sources, families=families)
    # The full measured population, when the caller supplies it, is the
    # reference the anchor ranks belong to. Availability decides who may be
    # chosen; it must not redefine what premium means. Without it the
    # available roster is its own reference, as before.
    anchor_rungs = rungs
    anchor_peaks = peaks
    anchor_ranked = ranked
    if anchor_ladders:
        anchor_rungs = {
            name: _rungs(
                variants or {},
                allow_indexless=True,
                dimensions=contract_dimensions,
            )
            for name, variants in anchor_ladders.items()
        }
        anchor_peaks = {
            name: _peak(choices)
            for name, choices in anchor_rungs.items() if choices
        }
        if anchor_peaks:
            anchor_order = sorted(
                anchor_peaks,
                key=lambda name: (min(anchor_peaks[name].values()), name),
                reverse=True,
            )
            anchor_order = [
                name for name in anchor_order if name not in excluded
            ] or anchor_order
            anchor_families = _identity_families(
                anchor_rungs, sources, witnesses=witnesses
            )
            anchor_ranked = _distinct_sources(
                anchor_order, sources, families=anchor_families
            )
    anchors = {
        "premium": 0,
        "primary": 1,
        "runner_up": 2,
        "budget": len(ranked) - 1,
    }
    held = previous if isinstance(previous, dict) else {}
    # Every quantity this program optimises is produced by traffic, so a
    # candidate nobody routed to is scored on nothing and loses the objective it
    # reaches -- and losing is what keeps it unmeasured. The budget role is the
    # measurement slot because it is the only role whose floor is the pool's
    # *measured* floor: any model the roster scored can be explored there
    # without asking the program for quality no measurement supports.
    unmeasured = {
        name
        for name, choices in rungs.items()
        if name not in excluded
        and choices
        and not _capacity_measured((capacities or {}).get(name))
    }
    goals = {}
    goal_specs: dict[str, dict] = {}
    base_bans: dict[str, list[bool]] = {}
    for role, rank in anchors.items():
        # A role that requires tools can only be held by a model the probe
        # verified, so its floor is derived from those models alone. A model
        # barred from the role -- verified incapable, or never measured -- keeps
        # its rank for every role that can take it, but its peak must not set a
        # floor no admissible model can reach: that is an infeasible program
        # whose cause is a model the role was never allowed to choose. Family
        # representatives are therefore re-chosen inside the capable subset: a
        # common representative that fails the role's capability check must not
        # stand in for a family member that passes it.
        required = {
            key for key, enabled in (
                ("tools", (require_tools or {}).get(role)),
                ("reasoning", (require_reasoning or {}).get(role)),
            ) if enabled
        }
        if required:
            evidence_rows = [
                (tools or {}) if "tools" in required else None,
                (reasoning or {}) if "reasoning" in required else None,
            ]
            capable = [
                name for name in ranked_all
                if all(
                    (row or {}).get(name) == 1
                    for row in evidence_rows if row is not None
                )
            ]
            role_ranked = _distinct_sources(capable, sources, families=families)
        else:
            role_ranked = ranked
        anchor_vector = {}
        anchor = None
        anchor_source = rungs
        anchor_peak_map = peaks
        if role == "budget" and role_ranked:
            # Budget is the weakest available measured model: the light tiers
            # must be fillable by a model that can actually answer.
            anchor = role_ranked[-1]
        elif rank < len(role_ranked):
            anchor = role_ranked[rank]
        elif anchor_ladders and rank < len(anchor_ranked):
            # The available roster is too thin for this rank. Keep the rank
            # from the full measured population instead of clamping the floor
            # to the weakest available model: clamping is the self-reference
            # that made all four floors equal to one weak model. The role may
            # then be unfilled, which the partial program below reports.
            anchor = anchor_ranked[rank]
            anchor_source = anchor_rungs
            anchor_peak_map = anchor_peaks
            if gaps is not None:
                gaps.append({
                    "program": "roles",
                    "relaxed": f"anchor_from_full_population:{role}",
                    "reason": (
                        "available roster is thinner than the anchor rank; "
                        "the floor keeps its full measured population rank"
                    ),
                    "roles": sorted(anchors),
                    "anchor": anchor,
                })
        elif role_ranked:
            # No full population was supplied, so the roster is its own
            # reference and a thin roster still fills every role.
            anchor = role_ranked[min(rank, len(role_ranked) - 1)]
        if anchor is not None:
            if anchors_out is not None:
                anchors_out[role] = anchor
            anchor_vector = _scores(
                _anchor_rung(anchor_source[anchor], anchor_peak_map[anchor])
            )
        elif gaps is not None:
            # Keep the capability constraints in the LP for explicit relaxation.
            gaps.append({"program": "roles", "relaxed": f"anchor_unavailable:{role}",
                         "reason": "no verified anchor for " + "+".join(sorted(required)),
                         "roles": sorted(anchors)})
        floors = {
            name: value - steps.get(name, 0.0)
            for name, value in anchor_vector.items()
        }
        # Offline Lens floors are additional measured constraints. Missing
        # coordinates stay absent and are rejected by Goal rather than zeroed.
        for name, floor in (quality_floors or {}).items():
            if name not in floors:
                floors[name] = float(floor)
            else:
                floors[name] = max(floors[name], float(floor))
        # Keep every measured rung: a cheaper dominator can be unavailable at
        # this provider, so dominance cannot remove a supported alternative.
        # Borrowed ladders are one rank, not a banned route: a cheaper borrower
        # remains a candidate, while family constraints keep its source distinct.
        candidates = [
            (name, rung)
            for name, choices in rungs.items()
            for rung in choices
        ]
        if not candidates:
            continue
        # Incumbency is not applied here. Filtering a role's candidates before
        # the program runs removes options the program was never given the
        # chance to price, which on a thin roster is what forces two roles to
        # share one model. The incumbent is offered to the program as a pin
        # instead, and it keeps its role only inside a minimum-cost assignment.
        exploring = role == "budget" and bool(unmeasured)
        # An incumbent's rate is a demand only when enough turns support it; a
        # three-turn reading is a sample, not what the role needs.
        incumbent = (capacities or {}).get(held.get(role) or "")
        need = {} if exploring else _capacity_need(incumbent)
        barred: set[str] = set()
        # A role whose predecessor served measured traffic needs a model whose
        # capacity was measured. A newly registered model has no rate yet, so it
        # cannot meet a floor -- but it must not silently delete that floor for
        # the whole pool either: it enters through the exploration slot, gets
        # measured, and competes on equal terms next tick. Only when no candidate
        # has any measured capacity does the role fall back, and that is
        # reported.
        if need:
            proven = [
                (name, rung)
                for name, rung in candidates
                if _capacity_measured((capacities or {}).get(name))
                and any(
                    float(((capacities or {}).get(name) or {}).get(axis) or 0)
                    for axis in need
                )
            ]
            # Only when a proven candidate actually clears the floor: narrowing
            # the role to a set the program may not pick would turn a measured
            # alternative into an infeasible program, and a measured model that
            # cannot reach the floor is not an alternative to anything.
            usable_proven = [
                name for name, rung in proven
                if name not in excluded
                and ((levels := (effort_support or {}).get(name)) is None
                     or rung["effort"] in levels)
                and all(dim in _scores(rung) and _scores(rung)[dim] >= floors[dim] for dim in floors)
                and all(
                    not required_flag or evidence_map.get(name) == 1
                    for required_flag, evidence_map in (
                        ((require_tools or {}).get(role), tools or {}),
                        ((require_reasoning or {}).get(role), reasoning or {}),
                    )
                )
            ]
            if usable_proven:
                # Only rows proved by all active constraints can represent this
                # role: bad outcomes, insufficient capacity, floor failures and
                # capability failures remain explicitly barred in the same LP.
                kept = set(usable_proven)
                barred = {name for name, _ in candidates} - kept
            elif gaps is not None:
                gaps.append({
                    "program": "roles",
                    "relaxed": "capacity_unmeasured:%s" % role,
                    "reason": "no selectable candidate has a measured rate",
                    "roles": sorted(anchors),
                })
        figures = {
            name: ((capacities or {}).get(name) or {})
            for name, _ in candidates
        }
        # The two roles that carry the pool's hardest traffic are held only by a
        # model whose capacity was measured. The bar is a ``banned`` column of
        # the same program, and it is lifted (and reported) when no measured
        # candidate reaches the floor, so it can never make the roster infeasible.
        unproven = set(barred)
        if role in ("premium", "primary") and not (require_tools or {}).get(role):
            measured_ok = {
                name for name, rung in candidates
                if name not in excluded
                and ((levels := (effort_support or {}).get(name)) is None
                     or rung["effort"] in levels)
                and _capacity_measured((capacities or {}).get(name))
                and all(dim in _scores(rung) and _scores(rung)[dim] >= floors[dim] for dim in floors)
                and all(
                    not required_flag or evidence_map.get(name) == 1
                    for required_flag, evidence_map in (
                        ((require_tools or {}).get(role), tools or {}),
                        ((require_reasoning or {}).get(role), reasoning or {}),
                    )
                )
            }
            if measured_ok:
                unproven |= {name for name, _ in candidates} - measured_ok
            elif gaps is not None:
                gaps.append({
                    "program": "roles",
                    "relaxed": "capacity_unproven:%s" % role,
                    "reason": "no measured candidate reaches the floor",
                    "roles": sorted(anchors),
                })
        # The role is priced at the token mix its own incumbent served. A role
        # that has never been measured falls back to the pool's measured mix,
        # and a pool with no measurement at all cannot price a run -- that is a
        # refusal, not a profile constant.
        mix = _role_mix(capacities, role, held)
        # A rung with no measured price is banned, not free: at zero cost
        # an unpriced model wins every role its vector can reach, which is
        # how an unpriced classifier was chosen on 2026-12-29. Tier
        # membership already bars the same rung unless the model was
        # measured free; the role program has no free set, so a free model
        # enters a role only with a measured zero price.
        base_banned = [
            name in excluded or name in unproven or name in unavailable
            or not rung.get("price_measured", True)
            or ((levels := (effort_support or {}).get(name)) is not None
                and rung["effort"] not in levels)
            for name, rung in candidates
        ]
        spec = {
            "names": [name for name, _ in candidates],
            "in_usd": [
                split_cost(rung, mix)[0] for _, rung in candidates
            ],
            "reason_usd": [
                split_cost(rung, mix)[2] for _, rung in candidates
            ],
            "out_usd": [
                split_cost(rung, mix)[1] for _, rung in candidates
            ],
            "success": [_rate(rates, name) for name, _ in candidates],
            "efforts": [effort_ordinal(rung["effort"]) for _, rung in candidates],
            "dims": {
                dimension: [_scores(rung).get(dimension, 0.0) for _, rung in candidates]
                for dimension in floors
            },
            "floors": floors,
            # A failed request is promoted one measured band above the rung
            # that failed it, so the retry's bill is charged at the target's
            # price, not this rung's. Without the column the program would
            # price the retry as a re-run on the failed rung itself, which
            # underprices an unreliable cheap model sitting below a dear
            # escalation band.
            "escalation_usd": escalation_targets(
                candidates,
                tuple(floors),
                dimensional_resolution(selectable_ladders or ladders, tuple(floors)),
                mix=mix,
                unavailable={(name, rung.get("effort")) for name, rung in candidates
                              if name in unavailable or name in excluded or name in unproven
                              or not rung.get("price_measured", True)
                              or ((levels := (effort_support or {}).get(name)) is not None
                                  and rung.get("effort") not in levels)},
                # The retry's bill is paid to the target band's model, so a
                # quota-governed target is priced at its governed cost.
                weights={name: quota_multiplier(name, quota)
                         for name, _ in candidates},
            ),
            "banned": [
                base or any(dimension not in _scores(rung) for dimension in floors)
                for base, (_, rung) in zip(base_banned, candidates)
            ],
            # An exploration slot is not held to the capacity its predecessor
            # proved: the point is to measure a candidate nothing has measured.
            "need": need,
            "evidence": {
                name: float(
                    ((capacities or {}).get(held.get(role) or "") or {}).get("turns")
                    or 0
                )
                for name in ("tpm", "rpm")
            },
            "tpm": [float(figures[name].get("tpm") or 0) for name, _ in candidates],
            "rpm": [float(figures[name].get("rpm") or 0) for name, _ in candidates],
            "in_tokens": [
                float(figures[name].get("in_tokens") or 0)
                for name, _ in candidates
            ],
            "out_tokens": [
                float(figures[name].get("out_tokens") or 0)
                for name, _ in candidates
            ],
            "tools": [
                None if (tools or {}).get(name) is None
                else float((tools or {})[name])
                for name, _ in candidates
            ],
            "require_tools": bool((require_tools or {}).get(role)),
            "risk": [
                None if (provider_risk or {}).get(name) is None
                else float((provider_risk or {})[name])
                for name, _ in candidates
            ],
            "quota": [
                quota_multiplier(name, quota) for name, _ in candidates
            ],
            "reasoning": [
                None if (reasoning or {}).get(name) is None
                else float((reasoning or {})[name])
                for name, _ in candidates
            ],
            "require_reasoning": bool((require_reasoning or {}).get(role)),
        }
        goal = optimize.Goal(**spec)
        goals[role] = (candidates, goal)
        goal_specs[role] = spec
        base_bans[role] = base_banned

    # A borrowed ladder is one measurement, so clones and their source cannot
    # both hold a role: they share one family for distinctness even though the
    # clone keeps its own name in the result. Same map as the ranking above.

    volumes = {}
    for role in goals:
        fact = (rates or {}).get(held.get(role) or "")
        samples = fact.get("samples") if isinstance(fact, dict) else None
        volumes[role] = float(samples) if samples else 1.0

    relaxed: list[str] = []
    # Diagnostics name why the original program was infeasible. The
    # relaxation sequence below drops floors one role at a time, so counting
    # against the final (possibly empty) floors would report every model as
    # admissible and hide the missing/below-floor coordinates that caused it.
    diagnostic_floors = {role: dict(goal.floors) for role, (_, goal) in goals.items()}
    programs = {role: goal for role, (_, goal) in goals.items()}
    budget_names = {name for name, _ in goals.get("budget", ([], None))[0]}
    reserve = ("budget", unmeasured & budget_names) if unmeasured & budget_names else None
    pins = {
        role: held.get(role)
        for role in goals
        if isinstance(held.get(role), str) and held.get(role) not in excluded
    }
    attempted_relaxations: list[str] = []

    def attempt(use_reserve):
        """Solve the pool once, returning the choice and its relaxation notes."""
        notes: list[str] = []
        chosen = optimize.choose_pool(
            programs, volumes, use_reserve, detail=True, relaxed=notes, pins=pins,
            families=families,
        )
        attempted_relaxations.extend(notes)
        return chosen, notes

    picked, attempt_notes = attempt(reserve)
    if picked is not None:
        relaxed.extend(attempt_notes)
    if picked is None and reserve:
        attempted_relaxations.append("exploration")
        # The exploration slot is the least important constraint: a roster whose
        # only unmeasured candidate cannot reach the floor still needs a pool.
        # Dropping it restores the budget role's measured capacity floor, which
        # the exploration goal had to leave unconstrained -- otherwise the retry
        # would quietly give up a guarantee it was never asked to give up.
        hold = (capacities or {}).get(held.get("budget") or "") or {}
        programs["budget"].need = goal_specs["budget"]["need"] = _capacity_need(hold)
        picked, attempt_notes = attempt(None)
        if picked is not None:
            relaxed.extend(attempt_notes)
            relaxed.append("exploration")
    elif unmeasured and not reserve and gaps is not None:
        gaps.append({
            "program": "roles",
            "relaxed": "exploration_unavailable",
            "reason": "no unmeasured candidate reaches the budget floor",
            "roles": sorted(goals),
        })

    # A partial assignment is a better answer than a relaxed floor. When one
    # role's floor cannot be reached by any available candidate, dropping
    # that role and solving the rest keeps every published floor honest.
    # Dropping floors instead, one role at a time, is how a single weak model
    # ended up holding every role at the same floor. Only when no role is
    # individually feasible, or every role is feasible alone but not jointly,
    # does the relaxation sequence below run.
    if picked is None:
        # Only a floor no available candidate can reach drops its role. A
        # role that is floor-feasible but capability-barred keeps the
        # relaxation sequence below, which names the capability it gave up.
        feasible_roles = []
        for role, (candidates, goal) in goals.items():
            if any(
                all(
                    dimension in _scores(rung)
                    and _scores(rung)[dimension] >= floor
                    for dimension, floor in goal.floors.items()
                )
                for _, rung in candidates
            ):
                feasible_roles.append(role)
        if feasible_roles and len(feasible_roles) < len(goals):
            notes: list[str] = []
            chosen = optimize.choose_pool(
                {role: programs[role] for role in feasible_roles},
                volumes, None, detail=True, relaxed=notes,
                pins={role: pins[role] for role in feasible_roles if role in pins},
                families=families,
            )
            attempted_relaxations.extend(notes)
            if chosen is not None:
                dropped = [role for role in goals if role not in feasible_roles]
                picked = chosen
                relaxed.extend(notes)
                relaxed.append("partial_roles:" + "+".join(sorted(dropped)))

    def rebuild(role: str, **changes) -> None:
        """Rewrite one role's program with ``changes``, keeping its bans in step."""
        spec = dict(goal_specs[role])
        spec.update(changes)
        # Reconstructing the Goal keeps its derived bans consistent with the
        # floors and tool/reasoning requirements that are still active. An
        # explicit ``banned`` change is the selection-bar relaxation itself:
        # recomputing it from ``base_bans`` would silently undo the lift and
        # retry the identical infeasible program (2026-12-31: every tick
        # reported ``selection_bar`` attempted while no ban ever moved).
        base = changes["banned"] if "banned" in changes else base_bans[role]
        spec["banned"] = [
            banned or any(dimension not in _scores(rung) for dimension in spec["floors"])
            for banned, (_, rung) in zip(base, goals[role][0])
        ]
        goal_specs[role] = spec
        programs[role] = optimize.Goal(**spec)
        goals[role] = (goals[role][0], programs[role])

    pending_relaxations: list[str] = []

    def retry_with(note: str) -> None:
        """Re-solve after naming a relaxation; record it only once it worked."""
        nonlocal picked
        pending_relaxations.append(note)
        picked, notes = attempt(None)
        if picked is not None:
            relaxed.extend(notes)
            relaxed.extend(pending_relaxations)
            pending_relaxations.clear()

    # The quality floor is the constraint most likely to be impossible after a
    # roster change (for example a floor built from a stale rung). Drop it from
    # the least important role first, one named constraint at a time, and keep
    # every other role's floor until the program becomes feasible.
    if picked is None:
        for role in ("budget", "runner_up", "primary", "premium"):
            if role not in goals or not programs[role].floors:
                continue
            rebuild(role, floors={})
            retry_with("quality_floors:%s" % role)
            if picked is not None:
                break
    # A required capability is still a constraint of the same program. Relax
    # it only when the floor relaxation was not enough, and name the role.
    if picked is None:
        for role in ("budget", "runner_up", "primary", "premium"):
            if role not in goals:
                continue
            for flag in ("require_tools", "require_reasoning"):
                if not getattr(programs[role], flag):
                    continue
                rebuild(role, **{flag: False})
                retry_with("%s:%s" % (flag, role))
                if picked is not None:
                    break
            if picked is not None:
                break
    # Last, lift the selection bar (unproven capacity, unsupported effort,
    # unmeasured quota) while keeping zero-success and unavailable models
    # barred: choosing a model that cannot serve is not a feasible pool.
    # An unmeasured quota (``None``) is an absence of evidence, so it is
    # relaxable here and charged at the ungoverned multiplier; a measured
    # zero remainder (infinite scarcity) stays barred. This one is reported
    # as ``selection_bar`` so the caller sees which guarantee was given up.
    if picked is None:
        for role in ("budget", "runner_up", "primary", "premium"):
            if role not in goals:
                continue
            safe_banned = [
                name in excluded or name in unavailable
                or not rung.get("price_measured", True)
                for name, rung in goals[role][0]
            ]
            relaxed_quota = [
                1.0 if value is None else value
                for value in goal_specs[role].get("quota") or []
            ]
            if (programs[role].banned == safe_banned
                    and relaxed_quota == list(goal_specs[role].get("quota") or [])):
                continue
            # The lift changes which rungs the program may select and at
            # which multiplier their bills are governed, so the retry column
            # is re-priced against the relaxed program: a rung whose only
            # bar was the unmeasured quota is now a promotion band, and the
            # copied pre-relaxation column would keep pricing other
            # candidates' failures against the bands that were barred when
            # it was computed. Only the permanent bars (zero-success,
            # unavailable, unpriced) stay excluded as promotion bands --
            # exactly the rungs ``safe_banned`` keeps barred. The construct
            # coordinates stay the roster's measured ``dimensions``: the
            # spec's ``floors`` may already have been emptied by the
            # quality-floor relaxation above, and the column compares rung
            # vectors, not floor values.
            relaxed_weights = {}
            for (name, _), value in zip(goals[role][0],
                                        goal_specs[role].get("quota") or []):
                relaxed_weights[name] = 1.0 if value is None else value
            rebuild(
                role, banned=safe_banned, quota=relaxed_quota,
                escalation_usd=escalation_targets(
                    goals[role][0], dimensions,
                    resolutions=dimensional_resolution(
                        selectable_ladders or ladders, dimensions),
                    mix=mix,
                    unavailable={
                        (name, rung.get("effort"))
                        for name, rung in goals[role][0]
                        if name in unavailable or name in excluded
                        or not rung.get("price_measured", True)
                    },
                    weights=relaxed_weights,
                ),
            )
            retry_with("selection_bar:%s" % role)
            if picked is not None:
                break
    for note in relaxed:
        if gaps is not None:
            gaps.append({
                "program": "roles",
                "relaxed": note,
                "roles": sorted(goals),
            })
    def _role_constraint_counts(goal, candidates, floors) -> dict[str, int]:
        """Count unique models; floors are the pre-relaxation role floors."""
        by_name: dict[str, list[int]] = {}
        for index, (name, _) in enumerate(candidates):
            by_name.setdefault(name, []).append(index)
        counts = {key: 0 for key in (
            "excluded", "unavailable", "unproven_capacity", "effort_unsupported",
            "missing_floor", "below_floor", "capability", "banned", "admissible",
        )}
        for name, indices in by_name.items():
            if name in excluded:
                counts["excluded"] += 1
            if name in unavailable:
                counts["unavailable"] += 1
            levels = (effort_support or {}).get(name)
            if levels is not None and not any(
                candidates[i][1]["effort"] in levels for i in indices
            ):
                counts["effort_unsupported"] += 1
            measured = (capacities or {}).get(name) or {}
            if not _capacity_measured(measured):
                counts["unproven_capacity"] += 1
            if any(any(
                dimension not in _scores(candidates[i][1])
                for dimension in floors
            ) for i in indices):
                counts["missing_floor"] += 1
            if any(any(
                dimension in _scores(candidates[i][1])
                and _scores(candidates[i][1])[dimension] < floor
                for dimension, floor in floors.items()
            ) for i in indices):
                counts["below_floor"] += 1
            if any(
                goal.require_tools and goal.tools[i] < 1
                or goal.require_reasoning and goal.reasoning[i] < 1
                for i in indices
            ):
                counts["capability"] += 1
            if any(goal.banned[i] for i in indices):
                counts["banned"] += 1
            qualifies = any(
                not goal.banned[i]
                and all(
                    dimension in _scores(candidates[i][1])
                    and _scores(candidates[i][1])[dimension] >= floor
                    for dimension, floor in floors.items()
                )
                and (not goal.require_tools or goal.tools[i] >= 1)
                and (not goal.require_reasoning or goal.reasoning[i] >= 1)
                for i in indices
            )
            if qualifies:
                counts["admissible"] += 1
        counts["models"] = len(by_name)
        counts["rungs"] = len(candidates)
        return counts


    if picked is None:
        if gaps is not None:
            gaps.append({
                "program": "roles",
                "relaxed": "infeasible",
                "roles": sorted(goals),
                # Every relaxation that was tried before giving up, in order;
                # a failed solve used to drop them with the notes.
                "attempted": [*attempted_relaxations, *pending_relaxations],
                "barred": {role: _role_constraint_counts(
                    goal, goals[role][0], diagnostic_floors.get(role, {})
                ) for role, goal in programs.items()},
                "quality_diagnostics": {
                    role: optimize.quality_conflict(goal)
                    for role, goal in programs.items()
                },
            })
        raise RoleAssignmentFailed(
            "role_assignment_no_solution:" + "+".join(sorted(goals))
        )
    for role, (candidates, goal) in goals.items():
        index = picked.get(role)
        if index is None:
            # A partial assignment leaves this role unfilled on purpose; the
            # gap record names it and the caller publishes what was solved.
            plans[role] = None
            continue
        if not isinstance(index, int) or not 0 <= index < len(candidates):
            raise RoleAssignmentFailed(f"role_assignment_invalid_solution:{role}")
        name, rung = candidates[index]
        if any(_scores(rung).get(dimension, float("-inf")) < floor
               for dimension, floor in goal.floors.items()):
            raise RoleAssignmentFailed(f"role_assignment_quality_floor:{role}")
        plans[role] = (name, None, rung["index"], rung)
    return plans


def risk_capped(name, risk, risk_cap) -> bool:
    """Whether a measured provider risk keeps ``name`` out of a general tier.

    A missing reading is never capped: absence of evidence is not a weak
    provider.
    """
    if risk is None or risk_cap is None:
        return False
    reading = risk.get(name)
    return reading is not None and reading <= risk_cap


def quota_multiplier(name, quota):
    """Scarcity multiplier for ``name``; 1.0 ungoverned, ``None`` unmeasured."""
    if not quota or name not in quota:
        return 1.0
    return quota[name]


def quota_banned(name, quota) -> bool:
    """Whether quota keeps ``name`` out: unmeasured, or measured zero left."""
    value = quota_multiplier(name, quota)
    return value is None or value == float("inf")


def quota_reserved(name, quota) -> bool:
    """Whether quota charges ``name`` above list price this tick.

    A governed model at scarcity 1 spends at a sustainable pace; above
    1 every run spends against a daily budget (``quota.scarcity``), so
    the model is reserved for tiers sustainable models cannot fill.
    """
    value = quota_multiplier(name, quota)
    return value is not None and value > 1.0


def _reserve_scarce(entries, quota, costs=None):
    """Drop quota-reserved entries a tier does not need for redundancy.

    Membership is allocation: a tier member shares the tier traffic, so
    a reserved model admitted to every tier it clears spends its daily
    budget in every tier, however last the fallback order puts it. The
    row is therefore a resource constraint, not only a price:

    - when at least ``tier_min_members`` sustainable models (multiplier
      1) already fill the tier, every reserved model takes ``x = 0``
      here and stays available to tiers only it can fill;
    - when no member is sustainable -- every model on the same
      subscription window carries the same scarcity multiplier, so the
      multiplier is a common factor that cancels in every relative
      price (2026-12-30: 116.78 on every governed model) -- the tier
      keeps its ``tier_min_members`` cheapest members by
      scarcity-adjusted run cost and reserves the dearer governed
      extras. Quota consumption per run is proportional to list cost,
      so the dear extra is the allocation the allowance cannot carry;
      keeping it because no sustainable alternative exists made soft
      overshoot pricing an unlimited allowance.

    Below the redundancy minimum nothing is dropped: reservation must
    not empty a tier or strip its fallback. ``entries`` are
    ``(name, ...)`` tuples and ``costs`` maps a name to its
    scarcity-adjusted run cost; without costs the second row cannot
    rank members and only the first row applies. Kept entries keep
    their order.
    """
    from . import policy

    minimum = policy.current().tier_min_members
    sustainable = sum(
        1 for entry in entries if not quota_reserved(entry[0], quota))
    if sustainable >= minimum:
        kept = [entry for entry in entries if not quota_reserved(entry[0], quota)]
        dropped = [entry for entry in entries if quota_reserved(entry[0], quota)]
        return kept, dropped
    if costs and len(entries) > minimum:
        ranked = sorted(
            entries,
            key=lambda entry: (
                float(costs.get(entry[0], float("inf"))), entry[0]))
        keep_names = {entry[0] for entry in ranked[:minimum]}
        kept = [entry for entry in entries
                if entry[0] in keep_names or not quota_reserved(entry[0], quota)]
        dropped = [entry for entry in entries if entry not in kept]
        if len(kept) >= minimum and dropped:
            return kept, dropped
    return list(entries), []

def members(ladders: dict, floor, mix=None, allow=None,
            free_models=(), caps=None, slack: float | dict = 0.0, ceiling=None,
            admit=None, excluded=None, report=None, unavailable=(),
            effort_support=None, allow_indexless: bool | None = None,
            mixtures: dict | None = None,
            risk=None, risk_cap: float = 0.0, quota=None,
            effort_cap: str | None = None) -> list[tuple]:
    """The tier's membership as the feasible set of a vector program.

    ``floor`` is the anchor rung's measurement vector: one coordinate per
    construct the tier is defined on, or a scalar for the aggregate index. A
    candidate is admitted only when **every** coordinate clears the floor minus
    that coordinate's measured resolution; the coordinates are never summed or
    averaged, so strength on one construct cannot buy a place past a weak one.

    For one model the program is::

        minimise   run cost USD
        s.t.       score[d] >= floor[d] - slack[d]     for every construct d
                   score[d] <= ceiling[d]             when the cell has a top
                   price per index <= cap             when the tier is capped

    Every measured rung remains a binary solver column with ``sum(x) = 1``.
    Unsupported efforts and missing required measurements set their column's
    upper bound to zero. Floors, ceilings and price ratios are linear rows.
    The solver minimizes split run USD, then fixes that optimum before comparing
    individual quality coordinates and effort. No dominance pruning or ranked
    fallback substitutes for a failed solve. ``effort_support`` is group-level
    provider evidence; an absent declaration is unconstrained, an empty set
    forbids every effort, and supported rungs are never clamped after selection.

    A model that does not report a required coordinate is ineligible. Missing
    evidence is not a zero and is never imputed: imputation would fabricate the
    measurement the tier is supposed to rest on.

    ``admit`` is the tier's output/tool contract. It returns ``None`` when no
    contract applies or a list of exclusion reasons; a nonempty list is the
    model-level row ``x[m] <= 0``. Each model here is its own one-variable
    program, so fixing the model's admissible rung count at zero and skipping
    it produce the same feasible set -- the difference is that the row keeps
    the candidate in play and ``excluded`` receives ``{"model", "reasons"}``,
    so the exclusion is a coefficient that can be read, relaxed and reported
    rather than a name silently removed before the program was written.

    ``report`` receives one receipt per model: the rung, the measured slack
    above every floor coordinate, and, for a rejected candidate, whether the
    cause was a missing measurement or a below-floor score. A receipt is a
    deterministic function of the ladder and the floor, so two plans can be
    compared field by field instead of inferred from their member lists.
    """
    asked = _vector(floor, fill=float("-inf"))
    room = _vector(slack)
    ceil = None if ceiling is None else _vector(ceiling)
    drawn = []
    unavailable = set(unavailable or ())
    free_set = set(free_models or ())
    # A construct-measured rung with no aggregate index is measured. It is
    # admitted on a construct floor and reported as missing the aggregate
    # coordinate on a scalar floor, never as unrated.
    indexless_ok = True if allow_indexless is None else bool(allow_indexless)
    for name, variants in (ladders or {}).items():
        if allow and not allow(name):
            continue
        if name in unavailable:
            if excluded is not None:
                excluded.append({"model": name, "reasons": ["availability_zero"]})
            if report is not None:
                report.append({
                    "model": name,
                    "admitted": False,
                    "reason": "availability_zero",
                })
            continue
        rungs = _rungs(variants or {}, allow_indexless=indexless_ok)
        if admit is not None:
            reasons = admit(name)
            if reasons:
                if excluded is not None:
                    excluded.append({"model": name, "reasons": list(reasons)})
                if report is not None:
                    report.append({
                        "model": name,
                        "admitted": False,
                        "reason": "contract",
                        "reasons": list(reasons),
                    })
                continue
        # A weak provider (thin abuse monitoring or a hard usage cap such as a
        # 5-hour quota) is kept out of this tier so it cannot crowd the general
        # pool and die on its own fallback; it still competes everywhere else,
        # including the security tier whose LP chose it deliberately.
        if risk_capped(name, risk, risk_cap):
            if excluded is not None:
                excluded.append({"model": name, "reasons": ["provider_risk_cap"]})
            if report is not None:
                report.append({
                    "model": name,
                    "admitted": False,
                    "reason": "provider_risk_cap",
                })
            continue
        if quota_banned(name, quota):
            # A governed model with no quota measurement, or measured zero
            # remaining, is not admitted on the assumption of plenty.
            reason = ("quota_unmeasured" if quota_multiplier(name, quota) is None
                      else "quota_exhausted")
            if excluded is not None:
                excluded.append({"model": name, "reasons": [reason]})
            if report is not None:
                report.append({
                    "model": name,
                    "admitted": False,
                    "reason": reason,
                })
            continue
        eligible = []
        supported = (effort_support or {}).get(name)
        unsupported = False
        over_cap = False
        # The band binds a model that measured a rung inside it: that
        # model answers at the band's effort or not at all. A model
        # measured only above the band has no lower evidence to publish,
        # so its sole rung remains its measured answer.
        band_measured = effort_cap is not None and any(
            effort_ordinal(rung["effort"]) <= effort_ordinal(effort_cap)
            and (supported is None or rung["effort"] in supported)
            for rung in rungs
        )
        missing: set[str] = set()
        below: dict[str, dict[str, float]] = {}
        capped = False
        for rung in rungs:
            if supported is not None and rung["effort"] not in supported:
                unsupported = True
                continue
            if (band_measured
                    and effort_ordinal(rung["effort"]) > effort_ordinal(effort_cap)):
                # The tier is an effort band: a rung above the band is a
                # different tier's answer, however well it measures. An
                # advanced model enters at the band's effort or not at all.
                over_cap = True
                continue
            if (
                not rung.get("price_measured", True)
                and name not in free_set
            ):
                missing.add("price")
                continue
            scores = _scores(rung)
            absent = [dimension for dimension in asked if dimension not in scores]
            if absent:
                missing.update(absent)
                continue
            short = {
                dimension: scores[dimension]
                - (asked[dimension] - room.get(dimension, 0.0))
                for dimension in asked
                if scores[dimension] < asked[dimension] - room.get(dimension, 0.0)
            }
            if short:
                effort = rung.get("effort")
                if not isinstance(effort, str):
                    effort = "unknown"
                below[effort] = {
                    dimension: round(value, 3)
                    for dimension, value in short.items()
                }
                continue
            if ceil is not None and any(
                dimension in scores and scores[dimension] > ceil[dimension]
                for dimension in ceil
            ):
                continue
            if (
                caps
                and not (name in free_set and (rung.get("index") or 0) > 0)
                and not _within_caps(rung, caps)
            ):
                capped = True
                continue
            eligible.append(rung)
        if not eligible:
            if report is not None:
                if not rungs:
                    reason = "unrated"
                elif below:
                    reason = "below_floor"
                elif missing:
                    reason = "missing_measure"
                elif over_cap:
                    reason = "effort_cap"
                elif capped:
                    reason = "price_cap"
                elif unsupported:
                    reason = "unsupported_effort"
                else:
                    reason = "ceiling"
                report.append({
                    "model": name,
                    "admitted": False,
                    "reason": reason,
                    "missing": sorted(missing),
                    "below": sorted(
                        {name for shortfall in below.values() for name in shortfall}
                    ),
                    "shortfall": below,
                })
            continue
        prices = [split_cost(rung, mix) for rung in rungs]
        dimensions = {dimension: [_scores(rung).get(dimension, 0.0) for rung in rungs]
                      for dimension in asked}
        floors = {dimension: value - room.get(dimension, 0.0)
                  for dimension, value in asked.items() if math.isfinite(value)}
        for dimension, value in (ceil or {}).items():
            key = "ceiling:" + dimension
            dimensions[key] = [-_scores(rung).get(dimension, 0.0) for rung in rungs]
            floors[key] = -value
        if caps:
            for index, axis in enumerate(("in", "out")):
                key = "cap:" + axis
                dimensions[key] = [
                    0.0
                    if (name in free_set and (rung.get("index") or 0) > 0)
                    else (
                        -efficiency(rung)[index]
                        if (rung.get("index") or 0) > 0 and rung.get("price_measured", True)
                        else 0.0
                    )
                    for rung in rungs
                ]
                floors[key] = -caps[index]
        goal = optimize.Goal(
            names=[rung["effort"] for rung in rungs],
            in_usd=[price[0] for price in prices],
            out_usd=[price[1] for price in prices],
            reason_usd=[price[2] for price in prices],
            dims=dimensions, floors=floors,
            quota=[quota_multiplier(name, quota) for _ in rungs],
            banned=[
                (supported is not None and rung["effort"] not in supported)
                or (band_measured
                    and effort_ordinal(rung["effort"]) > effort_ordinal(effort_cap))
                or (
                    not rung.get("price_measured", True)
                    and name not in free_set
                )
                or any(dimension not in _scores(rung) for dimension in asked)
                or bool(caps and (rung.get("index") or 0) <= 0)
                for rung in rungs
            ],
        )
        picked = optimize.choose(goal, objectives=[
            [effort_ordinal(rung["effort"]) for rung in rungs],
            *[[-_scores(rung).get(dimension, 0.0) for rung in rungs]
              for dimension in sorted(asked)],
        ])
        if picked is None:
            raise RuntimeError(f"membership_solver_failed:{name}")
        chosen = rungs[picked]
        # The cheapest admitted rung is what the wire format can publish
        # (tier_model_configs carries one effort per model). The effort
        # mixture is the intended per-request distribution over the model's
        # measurable rungs; it is recorded as evidence for an opt-in consumer
        # that samples discrete effort at the provider boundary. It never
        # changes which model is admitted or which single rung is published.
        mixture: list[tuple] | None = None
        if not isinstance(floor, dict) and floor is not None:
            # Include below-floor measured rungs so _mixture_over can mix
            # rungs around the floor instead of only using rungs
            # already above the floor (single-rung at weight 1).
            mixture_eligible = []
            for rung in rungs:
                if supported is not None and rung["effort"] not in supported:
                    continue
                if (band_measured
                        and effort_ordinal(rung["effort"])
                        > effort_ordinal(effort_cap)):
                    continue
                if not rung.get("price_measured", True) and name not in free_set:
                    continue
                scores = _scores(rung)
                absent = [dimension for dimension in asked if dimension not in scores]
                if absent:
                    continue
                # Below-floor shortfall: include for mixture calculation;
                # the floor constraint is enforced by _mixture_over.
                if ceil is not None and any(
                    dimension in scores and scores[dimension] > ceil[dimension]
                    for dimension in ceil
                ):
                    continue
                if caps and not (
                    name in free_set and (rung.get("index") or 0) > 0
                ) and not _within_caps(rung, caps):
                    continue
                mixture_eligible.append(rung)
            # Admission cleared floor minus slack, so the mixture is
            # measured against that same effective floor; a model admitted
            # inside the slack band otherwise records no mixture at all.
            mixture = _mixture_over(
                mixture_eligible,
                float(floor) - room.get("intel", 0.0),
                mix,
            )
            if mixtures is not None and mixture is not None:
                mixtures[name] = mixture
        if report is not None:
            scores = _scores(chosen)
            entry: dict = {
                "model": name,
                "admitted": True,
                "effort": chosen["effort"],
                "slack": {
                    dimension: round(
                        scores[dimension]
                        - (asked[dimension] - room.get(dimension, 0.0)), 3
                    )
                    for dimension in asked
                },
                "price_usd": round(run_cost(chosen, mix), 10),
            }
            if mixture is not None:
                entry["effort_mixture"] = mixture
            report.append(entry)
        drawn.append((name, chosen))
    drawn, reserved = _reserve_scarce(
        drawn, quota,
        costs={name: run_cost(rung, mix) * (quota_multiplier(name, quota) or 1.0)
               for name, rung in drawn},
    )
    for name, _chosen in reserved:
        if excluded is not None:
            excluded.append({"model": name, "reasons": ["quota_pace_reserved"]})
        if report is not None:
            for receipt in report:
                if receipt.get("model") == name and receipt.get("admitted"):
                    receipt["admitted"] = False
                    receipt["reason"] = "quota_pace_reserved"
    drawn.sort(
        key=lambda item: (
            # A quota-governed model draining faster than its reset period
            # allows is not free, however it is billed: scarcity charges it
            # in the fallback order, so traffic reaches it last.
            0 if item[0] in free_models
            and quota_multiplier(item[0], quota) == 1.0 else 1,
            run_cost(item[1], mix) * (quota_multiplier(item[0], quota) or 1.0),
            effort_ordinal(item[1]["effort"]),
            item[0],
        )
    )
    return [(name, rung["effort"]) for name, rung in drawn]


def relax_members(ladders: dict, floor, mix=None, allow=None, caps=None,
                  slack: float | dict = 0.0, ceiling=None, admit=None,
                  unavailable=(), effort_support=None, want: int = 1,
                  capacity=None, scale=None, fixed=(), limit=None,
                  hard=None, free_models=(), risk=None,
                  risk_cap: float = 0.0, quota=None,
                  mixtures: dict | None = None,
                  effort_cap: str | None = None) -> dict:
    """``members`` widened by the cheapest sufficient relaxation, when it is short.

    The columns and their bans are exactly those of ``members``: a model the
    tier's contract rejects, a group with no live deployment, an effort the
    provider does not support, a rung missing a required measurement and a
    non-free rung with no measured price are fixed at zero and never relaxed
    (they are safety rows). Index-less rungs are columns exactly when
    ``members`` would admit them (a task-vector floor), and a free model keeps
    the strict pass's exemption from the price cap. The relaxable rows,
    in the order they are given up, are the score cell's ceiling, then the
    tier's price-per-index cap (dropped as a whole, because it is cost policy),
    then the quality floor (``optimize.relax_membership``). ``fixed`` members
    keep the rung the unrelaxed program gave them. ``limit`` bounds each
    floor's slack (the caller derives it from the next-lower anchor) and
    ``hard`` names operator-declared quality floors, which are never relaxed:
    a rung below one is a banned column. Every relaxation is in ``relaxations``
    with its amount; a shortfall no relaxation can close is in ``unrelaxable``
    with the safety rule that caused it.
    """
    asked = _vector(floor, fill=float("-inf"))
    room = _vector(slack)
    top = None if ceiling is None else _vector(ceiling)
    unavailable = set(unavailable or ())
    capacity = capacity or {}
    free_set = set(free_models or ())
    indexless_ok = "intel" not in asked

    def columns(with_caps: bool) -> list:
        """Every rung as a relaxation column, banned by the safety rows."""
        out = []
        for name, variants in sorted((ladders or {}).items()):
            if allow and not allow(name):
                continue
            model_ban = None
            if name in unavailable:
                model_ban = "availability_zero"
            elif risk_capped(name, risk, risk_cap):
                # Provider risk is a safety row like availability: a weak
                # provider never re-enters through a floor relaxation.
                model_ban = "provider_risk_cap"
            elif quota_banned(name, quota):
                # Unmeasured or exhausted quota is likewise never relaxed
                # back in: widening a tier must not spend a blind quota.
                model_ban = ("quota_unmeasured"
                             if quota_multiplier(name, quota) is None
                             else "quota_exhausted")
            elif admit is not None and admit(name):
                model_ban = "contract"
            supported = (effort_support or {}).get(name)
            free = name in free_set
            model_rungs = _rungs(variants or {}, allow_indexless=indexless_ok)
            band_measured = effort_cap is not None and any(
                effort_ordinal(rung["effort"]) <= effort_ordinal(effort_cap)
                and (supported is None or rung["effort"] in supported)
                for rung in model_rungs
            )
            for rung in model_rungs:
                ban = model_ban
                index = rung.get("index") or 0
                if ban is None and supported is not None and rung["effort"] not in supported:
                    ban = "unsupported_effort"
                if ban is None and band_measured and (
                    effort_ordinal(rung["effort"]) > effort_ordinal(effort_cap)
                ):
                    # The effort band is a safety row: widening a short tier
                    # must not re-admit the over-reasoning rung the band
                    # exists to keep out.
                    ban = "effort_cap"
                if ban is None and not rung.get("price_measured", True) and not free:
                    ban = "missing_measure"
                if ban is None:
                    measured = _scores(rung)
                    for dimension, value in sorted((hard or {}).items()):
                        if dimension not in measured or measured[dimension] < value:
                            ban = f"quality_floor:{dimension}"
                            break
                if ban is None and caps and not (free and index > 0) and (
                    index <= 0 or (with_caps and not _within_caps(rung, caps))
                ):
                    ban = "price_cap"
                out.append(optimize.Rung(
                    model=name, effort=rung["effort"], scores=_scores(rung),
                    # A banned quota column keeps a finite coefficient:
                    # x = 0 makes its price irrelevant, inf breaks the solver.
                    cost=run_cost(rung, mix) * (
                        quota_multiplier(name, quota)
                        if quota_multiplier(name, quota) not in (None, float("inf"))
                        else 0.0
                    ),
                    capacity=tuple(capacity.get(name) or (0.0, 0.0)),
                    banned=ban,
                ))
        return out

    floors = {name: value for name, value in asked.items() if math.isfinite(value)}
    report = optimize.relax_membership(
        columns(True), floors, room, top, want=want, scale=scale, fixed=fixed,
        limit=limit,
    )
    if caps and (report["unrelaxable"] or _floor_relaxed(report)):
        # The price-per-index cap is a cost constraint, not a preference
        # the floor slack can outbid: it gives way only when the capped
        # program cannot fill the tier at all. Ranking the uncapped
        # program by floor slack first readmitted a model whose price
        # per index point exceeded the anchor cap whenever it was
        # stronger, which is how a $1.20/run model kept a code tier
        # beside a $0.30/run model under scarcity 116.78 (ADR 0034).
        uncapped = optimize.relax_membership(
            columns(False), floors, room, top, want=want, scale=scale, fixed=fixed,
            limit=limit,
        )

        def rank(item):
            """Shortfall only: the cap stands unless the tier stays short."""
            return sum(entry.get("short_by", 0) for entry in item["unrelaxable"])

        if uncapped["status"] != "unresolved" and rank(uncapped) < rank(report):
            uncapped["relaxations"].insert(0, {
                "constraint": "price_cap",
                "amount": None,
                "reason": (
                    "the tier's price-per-index cap admits too few models; it is "
                    "cost policy and gives way before the quality floor"
                ),
            })
            uncapped["status"] = optimize.membership_status(uncapped)
            report = uncapped
    # Record effort mixtures for models admitted by relaxation that the strict
    # members() pass did not already cover, so the tier's effort_mixtures
    # receipt is complete for every kept member. The mixture is computed
    # under the conditions the program actually applied -- the reported
    # floor/ceiling relaxation amounts and a dropped price cap -- never
    # under the original cell the member could not enter; the receipt
    # carries floor, slack and the relaxation amounts beside the mixtures,
    # so the effective basis stays derivable and relaxed evidence is never
    # presented as clearing the original floor. The never-relaxed bans
    # (hard quality floors, the floor slack limit, the effort band, the
    # free model's price-cap exemption) mirror columns() exactly.
    if mixtures is not None and not isinstance(floor, dict) and floor is not None:
        relaxed = {
            entry["constraint"]: entry.get("amount")
            for entry in report.get("relaxations", [])
        }
        bound = float(floor) - room.get("intel", 0.0)
        effective_floor = bound - (relaxed.get("floor:intel") or 0.0)
        effective_top = None if top is None else {
            dimension: value + (relaxed.get(f"ceiling:{dimension}") or 0.0)
            for dimension, value in top.items()
        }
        cap_dropped = "price_cap" in relaxed
        for name, _rung in report.get("members", []):
            if name in fixed or name in mixtures:
                continue
            variants = ladders.get(name)
            if not variants:
                continue
            supported = (effort_support or {}).get(name)
            model_rungs = _rungs(variants or {}, allow_indexless=indexless_ok)
            band_measured = effort_cap is not None and any(
                effort_ordinal(r["effort"]) <= effort_ordinal(effort_cap)
                and (supported is None or r["effort"] in supported)
                for r in model_rungs
            )
            eligible = []
            for r in model_rungs:
                if supported is not None and r["effort"] not in supported:
                    continue
                if (band_measured
                        and effort_ordinal(r["effort"])
                        > effort_ordinal(effort_cap)):
                    continue
                if not r.get("price_measured", True) and name not in free_set:
                    continue
                scores = _scores(r)
                absent = [d for d in asked if d not in scores]
                if absent:
                    continue
                if any(
                    dimension not in scores or scores[dimension] < value
                    for dimension, value in (hard or {}).items()
                ):
                    continue
                if any(
                    dimension in floors
                    and dimension in scores
                    and asked[dimension] - room.get(dimension, 0.0)
                    - scores[dimension]
                    > float(limit[dimension]) + 1e-12
                    for dimension in (limit or {})
                ):
                    continue
                if effective_top is not None and any(
                    d in scores and scores[d] > effective_top[d]
                    for d in effective_top
                ):
                    continue
                if caps and not (
                    name in free_set and (r.get("index") or 0) > 0
                ) and (
                    (r.get("index") or 0) <= 0
                    or (not cap_dropped and not _within_caps(r, caps))
                ):
                    continue
                eligible.append(r)
            mixture = _mixture_over(eligible, effective_floor, mix)
            if mixture is not None:
                mixtures[name] = mixture
    return report


def _floor_relaxed(report: dict) -> bool:
    """Whether a relaxation report gave way on a quality floor."""
    return any(
        entry["constraint"].startswith("floor:") for entry in report["relaxations"]
    )


def _within_caps(rung: dict, caps) -> bool:
    """Both price-per-index ceilings, kept separate."""
    input_ratio, output_ratio = efficiency(rung)
    return input_ratio <= caps[0] and output_ratio <= caps[1]


def place(models, ladders: dict, band=None, mix=None,
          free_models=(), dimensions=None, admit=None, excluded=None,
          effort_support=None, risk=None, risk_cap: float = 0.0,
          quality_floors=None, quota=None) -> dict:
    """Frontier placement as a vector program with the roster's own floor.

    The tier's floor is the best measured coordinate minus one measured
    resolution step::

        floor[d] = max over candidates of score[d] - band[d]

    so every member is within one resolvable step of the frontier on *every*
    construct, and the widest spread of the tier is that step -- never a
    written-down band. For each model the entry is the cheapest rung that clears
    every coordinate, the optimum of a one-variable program, which means a model
    is never throttled to a weaker rung to fit a cheaper tier: the rung it keeps
    is the cheapest one that still measures as frontier quality.

    Returns ``target`` (a vector when the rungs carry task dimensions), the
    ``entries`` in the order the models were given, the realised ``spread``, the
    models ``skipped`` for failing a coordinate, and ``unrated`` models with no
    measured ladder at all. A single member is a valid answer: a tier of one is
    a measured member with no interchangeable fallback, and inventing siblings
    would fabricate the equality the tier rests on.

    ``admit`` is the tier's output/tool contract, applied as the model-level
    row ``x[m] <= 0`` before the frontier floor is taken: an incompatible
    deployment is not allowed to set the target the compatible members are then
    measured against, and every rejected model is returned in ``excluded`` with
    the dimension that rejected it.

    ``risk``/``risk_cap`` keep a weak provider (thin abuse monitoring or a hard
    usage cap such as a 5-hour quota) out of the frontier cell: the frontier
    tier backs every hard request, so a model that dies on its own quota there
    would leave the tier a single point of failure.

    ``quality_floors`` are the operator's declared floors. Like the contract
    they are rows of this program, not a filter on its answer: a rung that
    lacks a measured coordinate or scores below one is a banned column, so it
    neither sets the frontier target nor joins the placement, and its model is
    reported in ``skipped``. Without them the placement is unchanged.
    """
    hard = dict(quality_floors or {})

    def clears(rung: dict) -> bool:
        """Whether the rung meets every operator floor on a measured score."""
        scores = _scores(rung)
        return all(
            name in scores and scores[name] >= value for name, value in hard.items()
        )

    blocked = []
    risk_skipped = []
    allowed = []
    for model in models:
        reasons = list(admit(model) or ()) if admit is not None else []
        if risk_capped(model, risk, risk_cap):
            reasons.append("provider_risk_cap")
            risk_skipped.append(model)
        if quota_banned(model, quota):
            reasons.append("quota_unmeasured"
                           if quota_multiplier(model, quota) is None
                           else "quota_exhausted")
            risk_skipped.append(model)
        if reasons:
            rejection = {"model": model, "reasons": reasons}
            blocked.append(rejection)
            if excluded is not None:
                excluded.append(rejection)
        else:
            allowed.append(model)
    models = allowed
    rungs = {
        model: _rungs(ladders.get(model) or {}, allow_indexless=True)
        for model in models
    }
    rated = [model for model in models if rungs[model]]
    unrated = [model for model in models if not rungs[model]]
    # A tier's construct set comes from its definition, not from whatever the
    # candidates happen to report: a union of subsets is not a construct any one
    # model measures. Callers without a dimension list use the aggregate index,
    # which is one published dimension.
    dimensions = (
        list(dimensions) if dimensions
        else sorted({
            name for model in rated for rung in rungs[model]
            for name in _scores(rung)
        })
    )
    steps = bands_for(ladders, dimensions, band)
    reported = steps["intel"] if dimensions == ["intel"] else steps
    empty = {
        "target": None,
        "band": reported,
        "entries": [],
        "spread": 0.0,
        "skipped": risk_skipped,
        "unrated": unrated,
        "excluded": blocked,
    }
    if not rated:
        return empty
    free_set = set(free_models or ())
    candidates = [
        rung for model in rated for rung in rungs[model]
        if all(name in _scores(rung) for name in dimensions)
        and (rung.get("price_measured", True) or model in free_set)
        # A model the tier will refuse on provider risk must not set the
        # frontier floor, or it empties a tier it was never allowed to join.
        and not risk_capped(model, risk, risk_cap)
        and not quota_banned(model, quota)
        and clears(rung)
    ]
    if not candidates:
        return {**empty, "skipped": risk_skipped + list(rated)}
    floor = {
        name: max(_scores(rung)[name] for rung in candidates)
        - steps.get(name, 0.0)
        for name in dimensions
    }
    # The membership program takes the operator floors as extra coordinates at
    # zero slack, the same rows ``derived_tiers`` gives a floored tier.
    required = {
        **floor,
        **{name: max(floor.get(name, value), value) for name, value in hard.items()},
    }
    placements = dict(members(
        {model: ladders[model] for model in rated}, required, mix,
        free_models=free_models,
        effort_support=effort_support,
        allow_indexless=dimensions != ["intel"],
        risk=risk, risk_cap=risk_cap, quota=quota,
    ))
    chosen = {
        model: next(rung for rung in rungs[model] if rung["effort"] == effort)
        for model, effort in placements.items()
    }
    if not chosen:
        return {**empty, "skipped": list(rated)}
    entries = [
        (model, chosen[model]["effort"], chosen[model]["index"])
        for model in models if model in chosen
    ]
    entries = _free_first(entries, free_models)
    target = {
        name: min(_scores(rung)[name] for rung in chosen.values())
        for name in dimensions
    }
    spread = max(
        max(_scores(rung)[name] for rung in chosen.values())
        - min(_scores(rung)[name] for rung in chosen.values())
        for name in dimensions
    )
    if dimensions == ["intel"]:
        target = target["intel"]
    return {
        "target": target,
        "band": reported,
        "entries": entries,
        "spread": spread,
        "skipped": risk_skipped + [model for model in rated if model not in chosen],
        "unrated": unrated,
        "excluded": blocked,
    }


def grow(
    tier_map: dict,
    ladders: dict,
    limit: int | None = None,
    band: float | None = None,
    windows: dict | None = None,
    mix=None,
    allow=None,
    free_models=(),
    admit=None,
    caps=None,
    risk=None,
    risk_cap: float = 0.0,
    router=None,
    constraints=None,
    unavailable=(),
    effort_support=None,
    tier_dimensions: dict | None = None,
    quality_floors: dict | None = None,
    quota=None,
    effort_caps: dict | None = None,
) -> dict:
    """Tier sizes as the solution of the same program, not a chosen number.

    Per tier the program is::

        maximise  |S|                              interchangeable fallbacks
        s.t.      index[m,e] in [target, target + band]    same score as the tier
                  window[m] >= window[tier]                 no context regression
                  modality[m] fits the tier                 no image model in a text chain

    The feasible set is monotone and every candidate is independent, so the
    optimum is every model that satisfies the constraints -- the roster decides
    how wide a tier gets. ``limit`` exists only for callers that want less.
    """
    indexed_rungs = {
        name: _rungs(variants or {})
        for name, variants in (ladders or {}).items()
    }
    all_rungs = {
        name: _rungs(variants or {}, allow_indexless=True)
        for name, variants in (ladders or {}).items()
    }
    grown = {}
    # ``admit`` is called as ``admit(tier, model)``; a contract is per tier.
    unavailable = set(unavailable or ())
    per_tier_admit = admit
    for tier, entries in tier_map.items():
        kept = [(model, effort) for model, effort in entries if model]
        tier_cap = (effort_caps or {}).get(tier)
        if tier_cap is not None:
            kept = [
                (model, effort) for model, effort in kept
                if effort is None
                or effort_ordinal(effort) <= effort_ordinal(tier_cap)
                or not any(
                    effort_ordinal(rung["effort"]) <= effort_ordinal(tier_cap)
                    for rung in all_rungs.get(model) or []
                )
            ]
        kept = [
            (model, effort) for model, effort in kept
            if not risk_capped(model, risk, risk_cap)
            and not quota_banned(model, quota)
        ]
        if per_tier_admit is not None or unavailable or effort_support:
            kept = [
                (model, effort) for model, effort in kept
                if model not in unavailable
                and (per_tier_admit is None or not per_tier_admit(tier, model))
                and ((levels := (effort_support or {}).get(model)) is None
                     or effort in levels)
            ]
        if not all_rungs or (limit is not None and len(kept) >= limit):
            grown[tier] = kept
            continue

        placed = []
        placed_any = []
        window = None
        for model, effort in kept:
            here_indexed = next(
                (r for r in (indexed_rungs.get(model) or []) if r["effort"] == effort), None
            )
            if here_indexed is not None:
                placed.append(here_indexed)
            here_any = next(
                (r for r in (all_rungs.get(model) or []) if r["effort"] == effort), None
            )
            if here_any is not None:
                placed_any.append(here_any)
            if windows and model in windows:
                window = windows[model] if window is None else min(window, windows[model])
        if not placed_any:
            grown[tier] = kept
            continue

        declared = set((tier_dimensions or {}).get(tier) or ())
        quality_keys = set((quality_floors or {}).keys())
        extra_quality = quality_keys - declared - {"intel"}
        dim_source = placed_any if declared else (placed or placed_any)
        dimensions = sorted({name for rung in dim_source for name in _scores(rung)})
        if declared:
            scoped = [name for name in dimensions if name in declared or name in quality_keys]
            non_quality = [name for name in dimensions if name not in extra_quality]
            if any(name in declared for name in scoped):
                dimensions = scoped
            elif non_quality == ["intel"]:
                dimensions = [name for name in dimensions if name == "intel" or name in quality_keys]
            elif non_quality:
                grown[tier] = kept
                continue
        steps = bands_for(ladders, dimensions, band)
        # The cell is the intersection of all kept members' own measured floors
        # (including kept indexless members), one coordinate at a time: a candidate
        # must sit inside every dimension of the tier, which is what "same score"
        # means for a vector.
        target = {
            name: min(_scores(rung)[name] for rung in placed_any if name in _scores(rung))
            for name in dimensions
            if any(name in _scores(rung) for rung in placed_any)
        }
        target = {name: value for name, value in target.items() if value is not None}
        if quality_floors:
            for metric, threshold in quality_floors.items():
                if metric in extra_quality:
                    # Independent quality floors outside declared tier axes and
                    # the aggregate "intel" axis stay at their configured
                    # threshold instead of ratcheting to a higher seed score.
                    target[metric] = threshold
                else:
                    existing = target.get(metric)
                    target[metric] = threshold if existing is None else max(existing, threshold)
        have = {model for model, _ in kept}
        # Growth is the same membership program over the same cell: the floor is
        # the tier's own vector, the band is each dimension's measured step, and
        # the ceiling is that same step above the floor. No scan, and no rung
        # admitted by a hand-written comparison.
        rest = {
            name: variants for name, variants in ladders.items()
            if name not in have
            and not (window is not None and windows and windows.get(name, 0) < window)
        }
        # Growth is the same membership program and must carry the same price
        # cap as the initial admission: without it, a candidate the cap excluded
        # could re-enter here because it meets the score cell.
        cap = caps(tier) if callable(caps) else None
        ceiling = {
            name: target[name] + steps.get(name, 0.0)
            for name in target
            if name in dimensions and name not in extra_quality
        } or None
        extra = members(
            rest, target, mix,
            allow=(lambda model: allow(tier, model)) if allow else None,
            free_models=free_models, slack=0.0,
            ceiling=ceiling,
            caps=cap,
            effort_support=effort_support,
            unavailable=unavailable,
            risk=risk, risk_cap=risk_cap, quota=quota,
            effort_cap=tier_cap,
            admit=(
                (lambda model, t=tier: per_tier_admit(t, model))
                if per_tier_admit else None
            ),
        )
        room = len(extra) if limit is None else min(limit - len(kept), len(extra))
        # Growth can make a reserved seed redundant: once the grown
        # cell holds two sustainable members, the reserved model the
        # strict pass kept for redundancy leaves this tier.
        assembled_entries = kept + extra[:room]
        assembled, _reserved = _reserve_scarce(
            assembled_entries, quota,
            costs={
                model: run_cost(
                    next((r for r in all_rungs.get(model, [])
                          if r["effort"] == effort), {"in": 0, "out": 0}),
                    mix,
                ) * (quota_multiplier(model, quota) or 1.0)
                for model, effort in assembled_entries
            },
        )
        grown[tier] = _free_first(assembled, free_models)
        if constraints is not None:
            # A grown member is a published member, so the receipt is closed
            # over the final order instead of describing only the first pass.
            for item in constraints:
                if item.get("router") != router or item.get("tier") != tier:
                    continue
                item["kept"] = [model for model, _ in grown[tier]]
                known = {member.get("model") for member in item["members"]}
                for model, effort in grown[tier]:
                    if model in known:
                        continue
                    rung = next(
                        (
                            entry for entry in all_rungs.get(model, [])
                            if entry["effort"] == effort
                        ),
                        None,
                    )
                    if rung is None:
                        continue
                    scores = _scores(rung)
                    item["members"].append({
                        "model": model,
                        "admitted": True,
                        "effort": effort,
                        "grown": True,
                        "slack": {
                            name: round(scores[name] - target[name], 3)
                            for name in target if name in scores
                        },
                    })
    return grown


def schedule(models, ladders: dict, band: float | None = None,
             mix=None):
    """Fewest score-equal tiers covering every measured quality level.

    The levels are the scores this roster actually measured. A *column* is one
    admissible tier: a target level, the entries whose cheapest rung sits inside
    ``[target, target + band]``, and the measured levels it therefore covers.
    Covering every level with the fewest columns is a set-covering MILP::

        minimise   sum of x[column]
        s.t.       sum over columns covering level l of x[column] >= 1
                   x[column] in {0, 1}

    Every column is generated from the ladder (a measured level and the entries
    inside its band), so no arrangement is written down and the tier count is
    the optimum of the program rather than the output of a sweep. A roster that
    no set of columns can cover raises instead of returning a shorter list: a
    missing level is a measurement the schedule failed to serve, not a number to
    drop.
    """
    from .optimize import _solver

    solver = _solver()
    if solver is None:
        raise RuntimeError(
            "scipy is required: the tier schedule is a set-covering program, not "
            "a sweep"
        )
    milp, Bounds, LinearConstraint = solver
    import numpy as np

    band = resolution(ladders) if band is None else band
    rungs = {model: _rungs(ladders.get(model) or {}) for model in models}
    levels = sorted({rung["index"] for model in models for rung in rungs[model]})
    if not levels:
        return []
    columns = []
    for target in levels:
        entries = _cell_entries(models, rungs, target, band, mix)
        if entries:
            columns.append((target, entries))
    if not columns:
        raise RuntimeError("no measured entry can serve any level of this roster")
    coverage = np.zeros((len(levels), len(columns)), dtype=float)
    for position, (target, _) in enumerate(columns):
        for index, level in enumerate(levels):
            if target <= level <= target + band:
                coverage[index, position] = 1.0
    result = milp(
        c=np.ones(len(columns), dtype=float),
        constraints=LinearConstraint(coverage, 1.0, np.inf),
        integrality=np.ones(len(columns), dtype=int),
        bounds=Bounds(0.0, 1.0),
    )
    if not result.success:
        raise RuntimeError("no tier schedule covers every measured level")
    return [
        {"target": target, "covered": target + band, "entries": entries}
        for position, (target, entries) in enumerate(columns)
        if result.x[position] > 0.5
    ]
