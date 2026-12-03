"""Score-equal placement, role assignment, and the tier count they imply.

A tier's entries are fallbacks for the same request, so the router's choice
between them is only sound if they measure the same. Measured on the Artificial
Analysis index they do not: at their peak efforts the three frontier models of
one roster sit at 62.19, 57.26 and 54.66, so roughly eight index points of the
tier's quality depend on which fallback the router happens to reach.

Placement therefore treats a tier as a small integer program::

    maximise  T
    s.t.      one rung per model              x[m,e] in {0,1}
              index[m,e] >= T                 every entry reaches the target
              max index - min index <= band   entries are interchangeable
    then      minimise run cost, then effort  cheapest rung that qualifies

The programme is tiny -- one binary per rung of a five-point ladder -- so it is
solved exactly by enumerating ``T`` over the measured ladder points.

Cost is not a blended price. A run is priced from the input and output prices
*separately*, weighted by the token mix of the workload (``PROFILES``): an
extraction run is input-heavy, a long reasoning run is output-heavy, and one
averaged number would rank them identically.

How many tiers a router needs is the same question asked once more: each tier can
only assume a score its members reach, and members must stay inside ``band`` of
each other, so covering the achievable range with the fewest tiers is an
interval-cover problem, which ``schedule`` solves by the greedy sweep.
"""
from __future__ import annotations

# Reasoning rungs from cheapest to dearest in tokens produced. Used only to
# break price ties: a higher rung reasons longer, so at the same per-token price
# it costs more per request.
EFFORT_ORDER = ("low", "medium", "high", "xhigh", "max")


def _scores(rung: dict) -> dict:
    """The rung's measurement vector, never a blended score.

    A rung measured on task evals carries one entry per construct in ``dims``.
    A rung with no task score falls back to the published aggregate index as a
    one-dimensional vector: that is AA's own composite, not a number this pool
    invented, and it is compared against itself only. Nothing here averages two
    dimensions into one.
    """
    return rung.get("dims") or {"intel": rung["index"]}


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
    dimension is equated to its own percentile scale, so each has its own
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

# Token mix of one run, in thousands: how much context goes in and how much text
# comes back. Prices are quoted per million tokens, so a run costs
# ``in_price * in_k / 1000 + out_price * out_k / 1000``.
PROFILES = {
    "extract": {"in": 12.0, "out": 1.0},
    "chat": {"in": 4.0, "out": 3.0},
    "context": {"in": 16.0, "out": 2.0},
    "code": {"in": 24.0, "out": 6.0},
    "ops": {"in": 40.0, "out": 12.0},
    "review": {"in": 32.0, "out": 8.0},
    "deep": {"in": 24.0, "out": 40.0},
    "media": {"in": 1.0, "out": 0.0},
}
DEFAULT_PROFILE = "code"

# Reasoning tokens are billed as output tokens, so a rung that thinks longer
# costs more even when the per-token price is identical. Multipliers are relative
# to ``medium`` and apply to the output side of a run; they make the LP prefer
# the cheapest qualifying effort instead of the highest index at the same list
# price. They are a policy parameter, not an AA measurement.
REASONING_MULTIPLIER = {
    "low": 0.5,
    "medium": 1.0,
    "high": 2.0,
    "xhigh": 3.0,
    "max": 4.0,
}

# Role floors in measured index points, not dollars. A role picks the cheapest
# run that still reaches its floor, so prices are an output of the roster.
PREMIUM_TOL = 1.0
PRIMARY_TOL = 2.0
RUNNER_TOL = 6.0

ROLE_EFFORT = {
    "premium": "xhigh",
    "primary": "high",
    "runner_up": "high",
    "budget": "medium",
}
ROLE_PROFILE = {
    "premium": "deep",
    "primary": "code",
    "runner_up": "review",
    "budget": "extract",
}
ROLE_TOL = {"premium": PREMIUM_TOL, "primary": PRIMARY_TOL, "runner_up": RUNNER_TOL}


def set_reasoning_multipliers(values) -> None:
    """Replace the effort multipliers with calibrated ones.

    Missing or non-positive entries keep the current value, and ``medium`` is
    always the unit the ratios were measured against.
    """
    global REASONING_MULTIPLIER
    updated = dict(REASONING_MULTIPLIER)
    for effort in EFFORT_ORDER:
        value = (values or {}).get(effort)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
            updated[effort] = float(value)
    updated["medium"] = 1.0
    REASONING_MULTIPLIER = updated


def cost(rung: dict, profile=DEFAULT_PROFILE) -> float:
    """Price of one run of this workload mix, in and out priced separately.

    Output tokens carry the effort multiplier: reasoning is billed as output,
    so ``max`` can be several times the run cost of ``medium`` at the same
    advertised per-token price.
    """
    # The scalar below is only an ordering key for sorts and tie-breaks; the
    # program itself never optimises it (see ``split_cost``).
    return sum(split_cost(rung, profile))


def efficiency(entry: dict) -> tuple[float, float]:
    """``(input price / index, output price / index)`` for one rung.

    Buying quality with a cheaper token mix is a different question from buying
    it with a cheaper run, so these two ratios are separate constraints: a model
    that is cheap per token but weak per dollar is not a value just because its
    blended run is cheap. A zero index has no meaningful ratio and is capped.
    """
    index = entry.get("index") or 0
    if index <= 0:
        return (float("inf"), float("inf"))
    return ((entry.get("in") or 0) / index, (entry.get("out") or 0) / index)


def _rungs(variants: dict) -> list[dict]:
    """``[{effort, index, in, out, dims}]`` sorted by measured index."""
    rungs = []
    for effort, entry in (variants or {}).items():
        index = entry.get("index")
        if index is None:
            continue
        rungs.append(
            {
                "effort": effort,
                "index": index,
                "in": entry.get("in") or 0,
                "out": entry.get("out") or 0,
                # The equated task vector travels with the rung, so every
                # program below can constrain each construct separately. The
                # raw task scores stay on the ladder untouched.
                "dims": {
                    name: float(value)
                    for name, value in (entry.get("dims") or {}).items()
                },
            }
        )
    return sorted(rungs, key=lambda rung: rung["index"])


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


def _effort_rank(effort: str) -> int:
    """Position on the reasoning ladder; unknown labels rank last."""
    return EFFORT_ORDER.index(effort) if effort in EFFORT_ORDER else len(EFFORT_ORDER)


def _cheapest(rungs: list[dict], target, band, profile=DEFAULT_PROFILE):
    """Cheapest rung inside the target cell ``[t_d, t_d + band_d]``.

    ``target`` and ``band`` are either a scalar (the aggregate index) or a
    mapping per construct. Every dimension of the target must hold at once:
    the cell is an intersection of inequalities, not a blended score. Effort is
    priced through its reasoning tokens, so a higher rung is only chosen when
    its extra quality is actually needed. A remaining cost tie goes to the
    highest measured index, then to the cheaper rung.
    """
    cell = _vector(target)
    steps = _vector(band)

    def inside(rung: dict) -> bool:
        scores = _scores(rung)
        return all(
            name in scores
            and cell[name] <= scores[name] <= cell[name] + steps.get(name, 0.0)
            for name in cell
        )

    here = [rung for rung in rungs if inside(rung)]
    if not here:
        return None
    return min(
        here,
        key=lambda rung: (
            ordered_cost(rung, profile),
            -min(_scores(rung).values()),
            _effort_rank(rung["effort"]),
        ),
    )


def ceiling(variants: dict) -> float | None:
    """Highest measured index of one model, or ``None`` without a ladder."""
    rungs = _rungs(variants)
    return rungs[-1]["index"] if rungs else None


def _options(rungs: dict, effort: str, skip=()) -> list[tuple]:
    """``(name, rung)`` for every model measured at ``effort``.

    A model whose ladder was only measured at one point still competes: it is
    scored at that rung instead of vanishing from the assignment, which is what
    the single-effort candidates in a thin catalogue need.
    """
    options = []
    for name, choices in rungs.items():
        if name in skip or not choices:
            continue
        rung = next((r for r in choices if r["effort"] == effort), None)
        options.append((name, rung or choices[-1]))
    return options


def _cheapest_above(options: list[tuple], tolerance: float, profile="code"):
    """Cheapest option within ``tolerance`` of the best index; price first."""
    if not options:
        return None
    top = max(rung["index"] for _, rung in options)
    here = [(name, rung) for name, rung in options if rung["index"] >= top - tolerance]
    return min(here, key=lambda item: (cost(item[1], profile), -item[1]["index"]))


RELIABILITY_FLOOR = 0.90
RELIABILITY_MIN_SAMPLES = 5
RELIABILITY_COST_SLACK = 1.05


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
    fact = (rates or {}).get(name)
    return fact.get("rate") if isinstance(fact, dict) else None


def unreliable(rates: dict | None) -> set[str]:
    """Groups the log measured below the floor, with enough calls to say so."""
    return {
        name for name, fact in (rates or {}).items()
        if isinstance(fact, dict)
        and (fact.get("samples") or 0) >= RELIABILITY_MIN_SAMPLES
        and fact.get("rate") is not None
        and fact["rate"] < RELIABILITY_FLOOR
    }


def split_cost(rung: dict, profile=DEFAULT_PROFILE) -> tuple[float, float, float]:
    """``(input USD, visible output USD, reasoning USD)`` for one run.

    The three bills are separate because they move independently: a model can be
    cheap to prompt, dear to answer and dearer to think, and one blended number
    would hide which one the role is paying for. Reasoning tokens are billed at
    the output rate but they are produced by the effort rung, so they are
    accounted for on their own line: the multiplier says how much more the rung
    emits, and the visible answer is the tokens that were asked for.

    ``REASONING_MULTIPLIER`` is relative to ``medium``, so the share of the
    completion that is thinking is ``1 - 1/multiplier`` -- a ratio of measured
    amounts, not a hand-set price.
    """
    mix = PROFILES[profile] if isinstance(profile, str) else profile
    multiplier = REASONING_MULTIPLIER.get(rung.get("effort"), 1.0)
    output_usd = (rung.get("out") or 0) * mix["out"] * multiplier / 1000
    share = 0.0 if multiplier <= 1 else 1 - 1 / multiplier
    return (
        (rung.get("in") or 0) * mix["in"] / 1000,
        output_usd * (1 - share),
        output_usd * share,
    )


def ordered_cost(rung: dict, profile=DEFAULT_PROFILE) -> tuple:
    """``(input, reasoning, visible output)`` USD -- the ADR's goal order.

    The three bills stay separate and this tuple only fixes their priority, so
    two offers are compared on the side of the bill that matters first instead
    of on a sum that hides which side a saving came from.
    """
    input_usd, output_usd, reason_usd = split_cost(rung, profile)
    return (input_usd, reason_usd, output_usd)


def _goal(role: str, options, rates: dict | None, capacities: dict | None):
    """One role as a lexicographic program over the six measured goals."""
    from .optimize import Goal

    profile = ROLE_PROFILE[role]
    measured = [(name, rung) for name, rung in options if isinstance(rung, dict)]
    if not measured:
        return None
    columns = {name: [] for name, _ in Goal.__dataclass_fields__.items()
               if name not in ("names", "floor_intel", "floor_success")}
    for name, rung in measured:
        input_usd, output_usd, reason_usd = split_cost(rung, profile)
        columns["in_usd"].append(input_usd)
        columns["out_usd"].append(output_usd)
        columns["reason_usd"].append(reason_usd)
        columns["intel"].append(float(rung.get("index") or 0.0))
        rate = _rate(rates, name)
        # A group with no logged calls is not excluded by the reliability floor,
        # so it enters at the floor instead of at zero.
        columns["success"].append(RELIABILITY_FLOOR if rate is None else rate)
        capacity = (capacities or {}).get(name) or {}
        columns["tpm"].append(float(capacity.get("tpm") or 0))
        columns["rpm"].append(float(capacity.get("rpm") or 0))
        # The largest turn this endpoint was measured answering. A model with
        # more proven room is the better tie-break: it is the same evidence the
        # rates come from, split into the two directions a request uses.
        columns["in_tokens"].append(float(capacity.get("in_tokens") or 0))
        columns["out_tokens"].append(float(capacity.get("out_tokens") or 0))
    goal = Goal(names=[name for name, _ in measured], **columns)
    goal.floor_intel = max(columns["intel"]) - ROLE_TOL[role]
    goal.floor_success = None
    return goal


def _stabler(options, best, rates: dict | None, profile: str):
    """A slightly dearer option that fails less, or ``best`` unchanged.

    The objective is cost, so the slack is what bounds the trade: a model that
    costs more than a few percent extra is a price decision, not a reliability
    one, and the cheapest admissible model wins again.
    """
    if best is None:
        return None
    ceiling = cost(best[1], profile) * RELIABILITY_COST_SLACK
    chosen, chosen_rate = best, _rate(rates, best[0])
    for name, rung in options:
        if name == best[0] or cost(rung, profile) > ceiling:
            continue
        rate = _rate(rates, name)
        if rate is not None and (chosen_rate is None or rate > chosen_rate):
            chosen, chosen_rate = (name, rung), rate
    return chosen


def roles(ladders: dict, previous: dict | None = None,
          rates: dict | None = None, capacities: dict | None = None
          ) -> dict[str, tuple | None]:
    """Role assignment as a linear program over the measured ladders.

    ::

        minimise   total spend: sum over roles of calls[role] * run cost[role]
        s.t.       index[role] >= best_available(role) - tolerance
                   success_rate[role] >= RELIABILITY_FLOOR (measured groups)
                   one model per role, distinct where the roster allows

    A model that fails more than it answers costs more than its token price: the
    retry, the fallback and the lost request are billed in latency and in
    duplicate input tokens. The gateway's own spend log supplies that failure
    count, so the floor is measured on this deployment rather than assumed from
    the provider. A group with too few logged calls keeps competing -- absence
    of evidence is not a failure -- and among admissible models a slightly
    pricier one that fails less wins, because the slack is smaller than the cost
    of one retried call.

    The quality roles are solved together rather than in sequence: the objective
    is the pool's total spend, weighted by the calls each role serves, so the
    cheap model goes to the role that will pay for it the most times instead of
    to the role that happens to be solved first. A pool with no solver, a thin
    roster or an infeasible floor falls back to the per-role rule below.

    Floors are index points taken from the roster itself, so no price cap is ever
    written down and a price change cannot silently demote a role: the cheapest
    model that still reaches the floor wins. ``budget`` has no quality floor --
    it maximises index per run cost, the same statement with price on the other
    side. A catalogue too thin to keep the roles apart reuses the previous role
    instead of failing the run.

    ``previous`` is the role table from the last applied run. An incumbent that
    is still admissible (within the role's tolerance of the current best index)
    keeps the role so a benchmark refresh that moves the top by less than the
    measurement can resolve cannot churn premium/primary on every tick and
    concentrate traffic on whichever model won the last tie.
    """
    rungs = {name: _rungs(variants or {}) for name, variants in (ladders or {}).items()}
    chosen: dict[str, tuple | None] = {}
    held_roles = previous or {}
    # A measured group below the floor is excluded outright: no price makes a
    # role worth routing to a model that fails one call in five. Groups without
    # enough logged calls stay eligible, and a roster where the floor excludes
    # every option is left unfiltered so one thin day cannot empty the pool.
    excluded = unreliable(rates)

    def solve(role: str, exclude=()):
        options = _options(rungs, ROLE_EFFORT[role], set(exclude))
        stable = [(name, rung) for name, rung in options if name not in excluded]
        options = stable or options
        best = _cheapest_above(options, ROLE_TOL[role], ROLE_PROFILE[role])
        # Cheapest is the objective, but a model that fails often is not cheaper
        # once the retry is billed. A proven-stabler option inside the slack
        # wins instead.
        best = _stabler(options, best, rates, ROLE_PROFILE[role])
        # Then the lexicographic program: it keeps the role's quality floor as a
        # constraint and orders the remaining ties by input USD, output USD,
        # intelligence, success, TPM and RPM -- one LP per goal, no weights.
        goal = _goal(role, options, rates, capacities)
        if goal is not None:
            from .optimize import choose_model

            winner = choose_model(goal)
            if winner is not None:
                found = next(((name, rung) for name, rung in options if name == winner), None)
                if found is not None:
                    best = found
        incumbent = held_roles.get(role) if isinstance(held_roles, dict) else None
        if best is not None and isinstance(incumbent, str):
            held = next(((name, rung) for name, rung in options if name == incumbent), None)
            top = max(rung["index"] for _, rung in options)
            if held is not None and held[1]["index"] >= top - ROLE_TOL[role]:
                return held
        return best

    def keep(role: str, best):
        chosen[role] = (
            None if best is None else (best[0], None, best[1]["index"], best[1])
        )
        return best[0] if best else None

    def volumes(plans: dict, held: dict) -> dict:
        """Measures of work per role: the calls its incumbent actually served.

        A role's demand is evidence, not a written weight: the number of calls
        the model holding it answered in the spend log is the volume the role
        will spend again. A role with no incumbent or no logged calls competes
        as one run, the smallest non-zero volume.
        """
        out = {}
        for role in plans:
            fact = (rates or {}).get((held or {}).get(role) or "")
            samples = fact.get("samples") if isinstance(fact, dict) else None
            out[role] = float(samples) if samples else 1.0
        return out

    def unmeasured(options) -> set:
        """Candidates this tick has no capacity evidence for.

        Everything the program optimises about reliability is produced by the
        traffic a model already served, so a candidate nobody routed to is
        scored on nothing and loses every tie it reaches -- and losing is what
        keeps it unmeasured. The set is what the exploration constraint is built
        from, and it empties itself as the rotation measures each candidate.
        """
        known = set()
        for name, _ in options:
            fact = (capacities or {}).get(name)
            if isinstance(fact, dict) and (fact.get("tpm") or fact.get("rpm")):
                known.add(name)
        return {name for name, _ in options} - known

    def pooled():
        """The quality roles as one program over the pool's total spend.

        ``solve`` prices one role at a time and removes the winner from the next
        role's candidates, so the cheap model goes to whichever role is solved
        first. This program keeps the same floors as constraints and minimises
        the spend over the whole pool, each role weighted by the calls it serves,
        with distinctness written into the solver instead of into the candidate
        list. It returns ``None`` whenever the per-role rule should stay in
        charge: no solver, a thin roster, or an infeasible floor.
        """
        from .optimize import choose_pool

        plans = {}
        for role in ("premium", "primary", "runner_up"):
            # Every measured rung of every model enters the program, not one rung
            # picked by a per-role constant. Fixing the effort to ``max`` made the
            # tier listing look like a decision it never took: the solver now
            # answers *which effort* as well, because the floor is an index the
            # rung must reach and the objective is what the role actually spends.
            options = [
                (name, rung)
                for name, choices in rungs.items()
                for rung in choices
                if rung.get("effort")
            ]
            stable = [(name, rung) for name, rung in options if name not in excluded]
            options = stable or options
            goal = _goal(role, options, rates, capacities)
            if goal is None or not options:
                return None
            plans[role] = (options, goal)
        # Distinctness-aware floors. An absolute floor taken from the roster's
        # top would demand the same model for premium and primary and make the
        # program infeasible whenever one model leads; the k-th strictest role
        # instead settles for the k-th best score the roster measured, which is
        # what the sequential rule reaches by excluding the earlier winner.
        ladder_indexes = sorted(
            {
                rung["index"]
                for options, _ in plans.values()
                for _, rung in options
            },
            reverse=True,
        )
        if ladder_indexes:
            for rank, role in enumerate(("premium", "primary", "runner_up")):
                anchor = ladder_indexes[min(rank, len(ladder_indexes) - 1)]
                plans[role][1].floor_intel = anchor - ROLE_TOL[role]
        picked = choose_pool(
            {role: goal for role, (_, goal) in plans.items()},
            volumes(plans, held_roles),
            # The runner-up is the exploration slot: it carries the widest index
            # tolerance and only fallback traffic, so spending it on an unproven
            # candidate cannot lower what a request is served by unless the
            # proven members have already failed.
            ("runner_up", unmeasured(plans["runner_up"][0])),
            detail=True,
        )
        if not picked:
            return None
        out = {}
        for role, (options, _) in plans.items():
            found = options[picked[role]]
            if found is None:
                return None
            out[role] = found
        return out

    def hold(role: str, best):
        """An admissible incumbent keeps its role instead of a tie.

        The incumbent is held at the cheapest of *its* rungs that still reaches
        the floor the winner set, so stability never re-fixes the effort to a
        per-role constant: the rung stays a decision of the same program.
        """
        incumbent = held_roles.get(role) if isinstance(held_roles, dict) else None
        if best is None or not isinstance(incumbent, str) or best[0] == incumbent:
            return best
        if incumbent in excluded:
            return best
        choices = rungs.get(incumbent) or []
        floor = best[1]["index"] - ROLE_TOL[role]
        inside = [rung for rung in choices if rung["index"] >= floor]
        if not inside:
            return best
        held = min(inside, key=lambda rung: (cost(rung, ROLE_PROFILE[role]),
                                             -rung["index"]))
        return (incumbent, held)

    joint = pooled()
    if joint:
        premium = keep("premium", hold("premium", joint["premium"]))
        primary = keep("primary", hold("primary", joint["primary"]))
        # Incumbency must not undo the exploration slot: holding the previous
        # runner-up is exactly how a candidate that was never measured stays
        # unmeasured, so the rotation wins over churn here.
        keep("runner_up", joint["runner_up"])
    else:
        premium = keep("premium", solve("premium"))
        primary = keep("primary", solve("primary", [premium]) or solve("primary"))
        keep(
            "runner_up",
            solve("runner_up", [premium, primary]) or solve("runner_up", [primary]),
        )

    budget_options = _options(rungs, ROLE_EFFORT["budget"])
    # The budget role is a fifth slot, not an alias of one already filled: a
    # free model would otherwise win both premium and budget, and the "two
    # models" the pool reports would be one deployment wearing two hats.
    used = {value[0] for value in chosen.values() if value}
    # Reliability is a constraint on the role, not a tie-break: excluding one
    # unused model that fails often must not leave a failing candidate as the
    # only option, so the filter comes before the distinct-preference.
    reliable = [item for item in budget_options if item[0] not in excluded]
    pool = reliable or budget_options
    distinct = [item for item in pool if item[0] not in used]

    def value_of(items):
        priced = [
            (item[1]["index"] / cost(item[1], ROLE_PROFILE["budget"]), item)
            for item in items
            if cost(item[1], ROLE_PROFILE["budget"]) > 0
        ]
        return max(priced, key=lambda pair: (pair[0], pair[1][1]["index"]))[1] \
            if priced else None

    # A zero-cost or unreliable unused candidate is not a priceable option; fall
    # back to the whole reliable pool rather than leaving budget empty.
    best_value = value_of(distinct) or value_of(pool)
    chosen["budget"] = (
        None
        if best_value is None
        else (best_value[0], None, best_value[1]["index"], best_value[1])
    )
    return chosen


def members(ladders: dict, floor, profile=DEFAULT_PROFILE, allow=None,
            free_models=(), caps=None, slack=0.0, ceiling=None) -> list[tuple]:
    """The tier's membership as the solution of a multidimensional program.

    ``floor`` is the anchor rung's measurement vector: one entry per construct
    the tier is defined on, or a scalar for the aggregate index. A candidate is
    admitted only when **every** dimension clears the floor minus that
    dimension's resolution; the floors are never summed or averaged, so a model
    that is strong on one construct cannot buy its way past a weak one.

    ::  (base form)

        maximise   1' y
        s.t.       sum_{e in m} y[m,e] + s[m]   = 1        one rung per model
                   d[m,e,k] + u[m,e,k]          = t[k]    reach the floor
                   d[m,e,k] <= M_k (1 - y[m,e])           only if selected
                   y in {0,1}, s,u >= 0

    The slacks ``s`` and ``u`` are the base-form surplus/bound variables: a
    model that is not selected carries its deficit in ``u`` instead of making
    the system infeasible, which is what lets the program drop a model rather
    than force the floor to cover everyone. Membership is monotone, so the count
    optimum is every admissible model; the stages after it choose the cheapest
    rung per member in the ADR's order (input USD, reasoning USD, visible
    output USD) instead of a rule written into this function.

    A model that does not report a required dimension is ineligible for that
    tier. Missing evidence is not a zero and is never imputed: imputation would
    fabricate the measurement the tier is supposed to rest on.
    """
    asked = _vector(floor, fill=float("-inf"))
    room = _vector(slack)
    ceil = None if ceiling is None else _vector(ceiling)
    eligible: dict[str, list[dict]] = {}
    for name, variants in (ladders or {}).items():
        if allow and not allow(name):
            continue
        keep = []
        for rung in _rungs(variants or {}):
            scores = _scores(rung)
            if any(
                name not in scores or scores[name] < asked[name] - room.get(name, 0.0)
                for name in asked
            ):
                continue
            if ceil is not None and any(
                name in scores and scores[name] > ceil[name] for name in ceil
            ):
                continue
            if caps and not _within_caps(rung, caps):
                continue
            keep.append(rung)
        if keep:
            eligible[name] = keep
    if not eligible:
        return []
    picked = _choose_rungs(eligible, profile)
    picked.sort(
        key=lambda item: (
            0 if item[0] in free_models else 1,
            ordered_cost(item[1], profile),
            -item[1]["index"],
            item[0],
        )
    )
    return [(name, rung["effort"]) for name, rung in picked]


def _within_caps(rung: dict, caps) -> bool:
    """Both price-per-index ceilings, kept separate."""
    input_ratio, output_ratio = efficiency(rung)
    return input_ratio <= caps[0] and output_ratio <= caps[1]


def _choose_rungs(eligible: dict[str, list[dict]], profile=DEFAULT_PROFILE) -> list[tuple]:
    """Cheapest admissible rung per member, solved rather than scanned.

    One binary per (model, rung). The count of distinct models is maximised,
    then the input, reasoning and visible-output bills are minimised in that
    order, then the weakest measured dimension is maximised. When no solver is
    available the identical lexicographic order is read off directly; it is the
    same objective, not a different routing rule.
    """
    pairs = [(name, rung) for name, rungs in eligible.items() for rung in rungs]
    solver = None
    try:
        from .optimize import _solver

        solver = _solver()
    except Exception:  # pragma: no cover - defensive: keep routing alive
        solver = None
    if solver is None or len(pairs) < 2:
        return _pick_by_rule(eligible, profile)

    milp, Bounds, LinearConstraint = solver
    import numpy as np

    size = len(pairs)
    rows: list[list[float]] = []
    lows: list[float] = []
    highs: list[float] = []

    def constrain(values, low=float("-inf"), high=float("inf")):
        rows.append(list(values))
        lows.append(low)
        highs.append(high)

    holders: dict[str, list[int]] = {}
    for position, (name, _) in enumerate(pairs):
        holders.setdefault(name, []).append(position)
    for positions in holders.values():
        row = [0.0] * size
        for position in positions:
            row[position] = 1.0
        # sum y + s = 1, with s >= 0 implicit in the bounds of y <= 1.
        constrain(row, high=1.0)

    integrality = np.ones(size, dtype=int)
    bounds = Bounds(np.zeros(size), np.ones(size))
    stages = [
        ("count", -1.0, [1.0] * size),
        ("input", 1.0, [ordered_cost(rung, profile)[0] for _, rung in pairs]),
        ("reasoning", 1.0, [ordered_cost(rung, profile)[1] for _, rung in pairs]),
        ("output", 1.0, [ordered_cost(rung, profile)[2] for _, rung in pairs]),
        ("quality", -1.0, [min(_scores(rung).values()) for _, rung in pairs]),
    ]
    result = _solve_stages(milp, LinearConstraint, np, rows, lows, highs,
                           integrality, bounds, stages)
    if result is None:
        return _pick_by_rule(eligible, profile)
    chosen = {}
    for position, (name, rung) in enumerate(pairs):
        if result.x[position] > 0.5:
            chosen[name] = rung
    return [(name, rung) for name, rung in chosen.items()]


def _pick_by_rule(eligible: dict[str, list[dict]], profile=DEFAULT_PROFILE) -> list[tuple]:
    """The same lexicographic order when no solver is installed."""
    return [
        (
            name,
            min(
                rungs,
                key=lambda rung: (
                    ordered_cost(rung, profile),
                    -min(_scores(rung).values()),
                    _effort_rank(rung["effort"]),
                ),
            ),
        )
        for name, rungs in eligible.items()
    ]


def _solve_stages(milp, LinearConstraint, np, rows, lows, highs, integrality,
                  bounds, stages, relax=None):
    """Run a lexicographic sequence, pinning each stage's optimum.

    This is the only place the staged program is assembled, so every caller
    (membership, placement, growth) solves the same mathematical object and the
    stages stay in one order. Each stage is added to the constraint set in base
    form: the optimum becomes a row with a slack variable of its own, which is
    what makes the later stages tie-breaks rather than new trade-offs.

    ``relax`` maps a stage label to the distance its optimum may move in later
    stages. Placement uses it for the quality stage only, and only by one
    measured step: a cheaper rung may be bought if the target falls no further
    than the roster can resolve, which is the same inequality the bands express.
    """
    room = relax or {}
    pinned_rows, pinned_lows, pinned_highs = list(rows), list(lows), list(highs)
    result = None
    for label, sign, coefficients in stages:
        top = max((abs(value) for value in coefficients), default=0.0)
        scaled = [value / top for value in coefficients] if top else [0.0] * len(coefficients)
        result = milp(
            c=np.asarray(scaled) * sign,
            constraints=LinearConstraint(
                np.array(pinned_rows), pinned_lows, pinned_highs
            ),
            integrality=integrality,
            bounds=bounds,
        )
        if not result.success:
            return None
        optimum = sign * float(result.fun)
        slack = room.get(label, 0.0)
        pinned_rows.append(list(scaled))
        if sign > 0:
            pinned_lows.append(float("-inf"))
            pinned_highs.append(optimum + slack + 1e-9)
        else:
            pinned_lows.append(optimum - slack - 1e-9)
            pinned_highs.append(float("inf"))
    return result


def _place_program(models, rungs: dict, bands, profile=DEFAULT_PROFILE,
                   dimensions=None):
    """Tier placement as one multidimensional mixed-integer program.

    The rung's quality is a *vector*: one coordinate per task construct, each
    already equated to its own percentile scale. The program chooses the rungs
    and the band together, one constraint per coordinate::

        maximise   1'y                                 fallbacks in the tier
        then       maximise z                          the weakest coordinate
        then       minimise 1' input y                 ADR goal 1
        then       minimise 1' reasoning y             ADR goal 2
        then       minimise 1' visible output y        ADR goal 3
        s.t.       sum_{e in m} y[m,e] + s[m]    = 1   one rung per model
                   score[k,d] - t[d] <= band[d] + M_d (1 - y[k])
                   t[d] - score[k,d] <= M_d (1 - y[k])
                   z + u[d]           = t[d]            maximin target
                   y in {0,1}, s,u >= 0

    This is the base form: one equation per row, non-negative slacks ``s`` and
    ``u``, binary ``y`` and continuous ``t``. The two band rows are relaxed by
    ``M_d`` when a rung is not selected, so a model is dropped instead of being
    forced into a band it cannot reach. ``z`` is the smallest coordinate of the
    target, so the quality stage maximises the weakest construct -- a maximin
    order, not a sum or an average over constructs.

    After the quality stage the target floor is pinned one measured step below
    its optimum, so the three spend stages may buy a cheaper rung only inside
    the roster's own resolution. Nothing here is a fixed effort or a pairwise
    comparison: every model and every rung enter the same program.

    Returns ``(target, [(model, effort, index), ...])`` or ``None`` when no
    solver is available or no rung can be placed.
    """
    from .optimize import _solver

    solver = _solver()
    if solver is None:
        return None
    milp, Bounds, LinearConstraint = solver
    import numpy as np

    candidates = [
        (model, rung)
        for model in models
        for rung in rungs.get(model) or []
    ]
    if not candidates:
        return None
    # A tier is defined on one construct set, and a rung that does not report a
    # coordinate has no evidence for it. It is ineligible rather than scored as
    # zero: missing is not a measurement, and imputing one would fabricate the
    # equality the tier is supposed to rest on.
    dimensions = (
        sorted(dimensions) if dimensions
        else sorted({name for _, rung in candidates for name in _scores(rung)})
    )
    if len(dimensions) > 1 or dimensions != ["intel"]:
        candidates = [
            (model, rung) for model, rung in candidates
            if all(name in _scores(rung) for name in dimensions)
        ]
        if not candidates:
            return None
    steps = bands_for({}, dimensions, bands)
    spans = {
        name: (
            max(_scores(rung).get(name, -1e9) for _, rung in candidates)
            - min(_scores(rung).get(name, 1e9) for _, rung in candidates)
            + steps.get(name, 0.0)
            + 1.0
        )
        for name in dimensions
    }
    count = len(candidates)
    offset = {name: count + position for position, name in enumerate(dimensions)}
    z_index = count + len(dimensions)
    size = z_index + 1
    rows, lows, highs = [], [], []

    def constrain(values, low=float("-inf"), high=float("inf")):
        rows.append(list(values))
        lows.append(low)
        highs.append(high)

    holders: dict[str, list[int]] = {}
    for position, (model, _) in enumerate(candidates):
        holders.setdefault(model, []).append(position)
    for positions in holders.values():
        row = [0.0] * size
        for position in positions:
            row[position] = 1.0
        constrain(row, high=1.0)
    for position, (_, rung) in enumerate(candidates):
        scores = _scores(rung)
        for name in dimensions:
            if name not in scores:
                continue
            span = spans[name]
            band = steps.get(name, 0.0)
            # score - t <= band + M(1 - y)  ->  M*y - t <= band + M - score
            row = [0.0] * size
            row[position] = span
            row[offset[name]] = -1.0
            constrain(row, high=band + span - scores[name])
            # t - score <= M(1 - y)        ->  M*y + t <= M + score
            row = [0.0] * size
            row[position] = span
            row[offset[name]] = 1.0
            constrain(row, high=span + scores[name])
    for name in dimensions:
        # z <= t[d]  ->  z - t[d] <= 0
        row = [0.0] * size
        row[z_index] = 1.0
        row[offset[name]] = -1.0
        constrain(row, high=0.0)

    lower = [0.0] * count
    upper = [1.0] * count
    for name in dimensions:
        values = [
            _scores(rung).get(name) for _, rung in candidates
            if name in _scores(rung)
        ]
        lower.append(min(values))
        upper.append(max(values))
    lower.append(min(lower[count:count + len(dimensions)] or [0.0]))
    upper.append(max(upper[count:count + len(dimensions)] or [1.0]))

    bounds = Bounds(np.array(lower), np.array(upper))
    integrality = np.array([1] * count + [0] * (size - count))
    stages = [
        ("count", -1.0, [1.0] * count + [0.0] * (size - count)),
        ("quality", -1.0, [0.0] * count + [0.0] * len(dimensions) + [1.0]),
        ("input", 1.0, [ordered_cost(rung, profile)[0] for _, rung in candidates]
         + [0.0] * (len(dimensions) + 1)),
        ("reasoning", 1.0, [ordered_cost(rung, profile)[1] for _, rung in candidates]
         + [0.0] * (len(dimensions) + 1)),
        ("output", 1.0, [ordered_cost(rung, profile)[2] for _, rung in candidates]
         + [0.0] * (len(dimensions) + 1)),
    ]
    result = _solve_stages(
        milp, LinearConstraint, np, rows, lows, highs, integrality, bounds,
        stages, relax={"quality": min(steps.values()) if steps else 0.0},
    )
    if result is None:
        return None

    chosen = {}
    for position, (model, rung) in enumerate(candidates):
        if result.x[position] > 0.5:
            chosen[model] = rung
    if not chosen:
        return None
    # The band floor is the weakest measured coordinate that made it in; the
    # solver's ``t`` is the same quantity up to a tolerance, and reporting the
    # rung keeps it exact.
    target = {
        name: min(_scores(rung)[name] for rung in chosen.values() if name in _scores(rung))
        for name in dimensions
    }
    target = {name: value for name, value in target.items() if value is not None}
    entries = [
        (model, chosen[model]["effort"], chosen[model]["index"])
        for model in models
        if model in chosen
    ]
    return target, entries


def place(models, ladders: dict, band=None, profile=DEFAULT_PROFILE,
          free_models=(), dimensions=None) -> dict:
    """Equal-score placement of ``models`` given their measured ladders.

    Returns ``target`` (the chain's assumed score, a vector when the rungs carry
    task dimensions), ``entries`` as ``(model, effort, index)`` in the order the
    models were given, the realised ``spread`` (the widest single-coordinate
    spread), the models ``skipped`` because no rung stayed inside the band, and
    ``unrated`` models that have no measured ladder at all.

    A single placed model is a valid answer: a tier of one is a measured member
    with no interchangeable fallback, and inventing siblings for it would be the
    fallback this pool does not allow. Nothing is returned through a template.
    """
    rungs = {model: _rungs(ladders.get(model) or {}) for model in models}
    rated = [model for model in models if rungs[model]]
    unrated = [model for model in models if not rungs[model]]
    # A tier's construct set comes from its definition, not from whatever the
    # candidates happen to report: a union of subsets is not a construct any one
    # model measures, and deriving it from the roster would let the roster
    # redefine the tier. Callers without a dimension list fall back to the
    # aggregate index, which is a single published dimension.
    dimensions = (
        list(dimensions) if dimensions
        else sorted({
            name for model in rated for rung in rungs[model] for name in _scores(rung)
        })
    )
    steps = bands_for(ladders, dimensions, band)
    reported_steps = steps["intel"] if dimensions == ["intel"] else steps
    empty = {
        "target": None,
        "band": reported_steps,
        "entries": [],
        "spread": 0.0,
        "skipped": [],
        "unrated": unrated,
    }
    if not rated:
        return empty

    solved = _place_program(rated, rungs, steps, profile, dimensions)
    if solved is None:
        return {**empty, "skipped": list(rated)}
    target, entries = solved
    entries = _free_first(entries, free_models)
    placed = [model for model, _, _ in entries]
    chosen = [
        next(rung for rung in rungs[model] if rung["effort"] == effort)
        for model, effort, _ in entries
    ]
    if len(dimensions) > 1:
        spread = max(
            max(_scores(rung).get(name, 0.0) for rung in chosen)
            - min(_scores(rung).get(name, 0.0) for rung in chosen)
            for name in dimensions
        )
    else:
        indexes = [index for _, _, index in entries]
        spread = max(indexes) - min(indexes)
    # A one-dimensional placement reports a scalar, so callers of the aggregate
    # path keep reading the same shape; a task-vector placement stays a vector.
    if dimensions == ["intel"]:
        target = target["intel"]
    return {
        "target": target,
        "band": reported_steps,
        "entries": entries,
        "spread": spread,
        "skipped": [model for model in rated if model not in placed],
        "unrated": unrated,
    }


def grow(
    tier_map: dict,
    ladders: dict,
    limit: int | None = None,
    band: float | None = None,
    windows: dict | None = None,
    profiles: dict | None = None,
    allow=None,
    free_models=(),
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
    rungs = {
        name: _rungs(variants or {}) for name, variants in (ladders or {}).items()
    }
    profiles = profiles or {}
    grown = {}
    for tier, entries in tier_map.items():
        kept = [(model, effort) for model, effort in entries if model]
        profile = profiles.get(tier, DEFAULT_PROFILE)
        if not rungs or (limit is not None and len(kept) >= limit):
            grown[tier] = kept
            continue

        placed = []
        window = None
        for model, effort in kept:
            here = next(
                (r for r in (rungs.get(model) or []) if r["effort"] == effort), None
            )
            if here is not None:
                placed.append(here)
            if windows and model in windows:
                window = windows[model] if window is None else min(window, windows[model])
        if not placed:
            grown[tier] = kept
            continue

        dimensions = sorted({name for rung in placed for name in _scores(rung)})
        steps = bands_for(ladders, dimensions, band)
        # The cell is the intersection of the members' own measured floors, one
        # coordinate at a time: a candidate must sit inside every dimension of
        # the tier, which is what "same score" means for a vector.
        target = {
            name: min(_scores(rung)[name] for rung in placed if name in _scores(rung))
            for name in dimensions
        }
        target = {name: value for name, value in target.items() if value is not None}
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
        extra = members(
            rest, target, profile,
            allow=(lambda model: allow(tier, model)) if allow else None,
            free_models=free_models, slack=0.0,
            ceiling={name: target[name] + steps.get(name, 0.0) for name in target},
        )
        room = len(extra) if limit is None else min(limit - len(kept), len(extra))
        grown[tier] = _free_first(kept + extra[:room], free_models)
    return grown


def schedule(models, ladders: dict, band: float | None = None, profile=DEFAULT_PROFILE):
    """Fewest score-equal tiers covering every measured quality level.

    Each tier is ``{target, covered, entries}``: the score it assumes, the
    highest score it can serve inside the band, and its interchangeable entries.
    Tiers repeat nothing, so the length of the result is the tier count the data
    supports for this band.
    """
    band = resolution(ladders) if band is None else band
    rungs = {model: _rungs(ladders.get(model) or {}) for model in models}
    levels = sorted({rung["index"] for model in models for rung in rungs[model]})
    tiers: list[dict] = []
    index = 0
    while index < len(levels):
        target = levels[index]
        entries = []
        for model in models:
            rung = _cheapest(rungs[model], target, band, profile)
            if rung is None:
                continue
            entries.append((model, rung["effort"], rung["index"]))
        if not entries:
            index += 1
            continue
        # A tier serves any score within ``band`` of the one it assumes.
        covered = target + band
        if tiers and tiers[-1]["entries"] == entries:
            tiers[-1]["covered"] = covered
        else:
            tiers.append({"target": target, "covered": covered, "entries": entries})
        while index < len(levels) and levels[index] <= covered:
            index += 1
    return tiers
