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

from bisect import bisect_left, bisect_right

# Reasoning rungs from cheapest to dearest in tokens produced. Used only to
# break price ties: a higher rung reasons longer, so at the same per-token price
# it costs more per request.
EFFORT_ORDER = ("low", "medium", "high", "xhigh", "max")


def resolution(ladders: dict) -> float:
    """Quality difference the roster's measurements can actually resolve.

    A tier is a set of fallbacks, so its members are interchangeable only down
    to the smallest step the benchmark expresses. That step is the finest
    adjacent-rung gap in the measured ladders, so no bandwidth is written down
    as a constant and two models are never called equal merely because a loose
    band covers them. A roster with a single rung per model has no resolution
    data and therefore no admissible padding.
    """
    gaps = []
    for variants in (ladders or {}).values():
        indexes = sorted(
            entry["index"]
            for entry in (variants or {}).values()
            if entry.get("index") is not None
        )
        gaps.extend(b - a for a, b in zip(indexes, indexes[1:]) if b > a)
    return min(gaps) if gaps else 0.0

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
    """``[{effort, index, in, out}]`` sorted by measured index."""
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


def _cheapest(rungs: list[dict], target: float, band: float, profile=DEFAULT_PROFILE):
    """Cheapest rung inside ``[target, target + band]``.

    Effort is priced through its reasoning tokens, so a higher rung is only
    chosen when its extra quality is actually needed. A remaining cost tie goes
    to the highest measured index, then to the cheaper rung.
    """
    inside = [rung for rung in rungs if target <= rung["index"] <= target + band]
    if not inside:
        return None
    return min(
        inside,
        key=lambda rung: (cost(rung, profile), -rung["index"], _effort_rank(rung["effort"])),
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


def equated(ladders: dict, tasks) -> dict:
    """Ladders whose index is an equipercentile composite of task scores.

    Raw scores on different benchmarks are not comparable percentages, so each
    task is linked to a common scale by its roster percentile (equipercentile
    equating, Kolen & Brennan 2014), then averaged over the tasks the rung
    actually reports. The result is on the same 0-100 scale as ``index``, so a
    task-specific floor can be compared with aggregate scores. Rungs with no
    task score are dropped rather than scored as zero.
    """
    tasks = tuple(tasks)
    values: dict[str, list[float]] = {task: [] for task in tasks}
    for variants in (ladders or {}).values():
        for entry in (variants or {}).values():
            for task in tasks:
                score = (entry.get("tasks") or {}).get(task)
                if isinstance(score, (int, float)) and not isinstance(score, bool):
                    values[task].append(score)
    values = {task: sorted(scores) for task, scores in values.items() if scores}

    def percentile(task: str, score: float) -> float:
        scores = values[task]
        low = bisect_left(scores, score)
        high = bisect_right(scores, score)
        # Midrank on a 0-1 scale: the worst score maps to 0, the best to 1.
        return (low + (high - 1)) / 2 / max(len(scores) - 1, 1)

    out = {}
    for name, variants in (ladders or {}).items():
        converted = {}
        for effort, entry in (variants or {}).items():
            reported = entry.get("tasks") or {}
            scored = [percentile(task, reported[task]) for task in tasks if task in reported]
            if not scored:
                continue
            converted[effort] = {**entry, "index": 100 * sum(scored) / len(scored)}
        if converted:
            out[name] = converted
    return out


def members(ladders: dict, floor: float, profile=DEFAULT_PROFILE, allow=None,
            free_models=(), caps=None, slack: float = 0.0) -> list[tuple]:
    """Every model that can reach ``floor``, at its cheapest qualifying rung.

    ``slack`` is the roster's own resolution, and it is what makes the floor a
    measurement instead of a constant: a model whose best rung sits within one
    adjacent-rung step of the floor is not measurably below it, so excluding it
    would be a hand-drawn line rather than a reading. Two steps below is a real
    gap and stays excluded. The caller supplies the step from
    ``assign.resolution``; nothing here invents a tolerance.

    A tier is defined by a measured quality floor taken from an LP role, not by
    a list of model names written into a template. Any deployment the roster
    scores at or above the floor competes, so membership follows the catalogue
    instead of a hand-maintained tuple. ``caps`` are the anchor's two
    price-per-index ceilings; a rung above either is not a value even when its
    run is cheap. Ties go to the higher index, then the cheaper rung; free
    groups lead.
    """
    picked = []
    for name, variants in (ladders or {}).items():
        if allow and not allow(name):
            continue
        rungs = _rungs(variants or {})
        here = [rung for rung in rungs if rung["index"] >= floor - slack]
        if caps:
            here = [
                rung for rung in here
                if efficiency(rung)[0] <= caps[0] and efficiency(rung)[1] <= caps[1]
            ]
        if not here:
            continue
        rung = min(
            here,
            key=lambda item: (cost(item, profile), -item["index"], _effort_rank(item["effort"])),
        )
        picked.append((name, rung))
    picked.sort(
        key=lambda item: (
            0 if item[0] in free_models else 1,
            cost(item[1], profile),
            -item[1]["index"],
            item[0],
        )
    )
    return [(name, rung["effort"]) for name, rung in picked]


def _place_program(models, rungs: dict, band: float, profile=DEFAULT_PROFILE):
    """One program for the whole band, not a scan over candidate targets.

    The old placement walked every measured index, priced each model inside the
    band around it, and kept the best tuple of (count, target, -spread, -price).
    That is a pairwise search dressed as an objective: it fixed the effort to
    whichever rung sat in the *highest* band that still held everyone, which is
    why a tier listing read `max` even when a cheaper rung was equal-score. Here
    the membership and the band are chosen together::

        maximise   sum_k y[k]                       models in the tier
        then       maximise t                       the highest band that wins
        then       minimise sum_k cost[k] * y[k]    what the tier spends
        s.t.       sum_{k in m} y[k] <= 1           one rung per model
                   index[k] <= t + band             rung sits in the band
                   index[k] >= t                    the band's floor
                   y[k] in {0,1},  t continuous

    The two band constraints are relaxed by ``M`` when ``y[k] = 0``, which is what
    lets the solver drop a model instead of forcing the band to cover every rung.

    Returns ``(target, [(model, effort, index), ...])`` in the order the models
    were given, or ``None`` when no solver is available or fewer than two models
    can be placed at the same score.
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
    if len(candidates) < 2:
        return None
    size = len(candidates) + 1
    t_index = size - 1
    indexes = [float(rung["index"]) for _, rung in candidates]
    prices = [cost(rung, profile) for _, rung in candidates]
    span = (max(indexes) - min(indexes)) + band + 1.0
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
    for position, index in enumerate(indexes):
        # index[k] - t <= band + M(1 - y[k])   ->   -t + M*y[k] <= band + M - index[k]
        row = [0.0] * size
        row[position] = span
        row[t_index] = -1.0
        constrain(row, high=band + span - index)
        # t - index[k] <= M(1 - y[k])   ->   t + M*y[k] <= M + index[k]
        row = [0.0] * size
        row[position] = span
        row[t_index] = 1.0
        constrain(row, high=span + index)

    bounds = Bounds(
        np.array([0.0] * len(candidates) + [min(indexes)]),
        np.array([1.0] * len(candidates) + [max(indexes)]),
    )
    integrality = np.array([1] * len(candidates) + [0])
    stages = [
        ("count", -1.0, [1.0] * len(candidates) + [0.0]),
        ("band", -1.0, [0.0] * len(candidates) + [1.0]),
        ("spend", 1.0, [price / (max(prices) or 1.0) for price in prices] + [0.0]),
    ]
    # How far the band may sit below the best one and still be the same score is
    # the roster's own resolution, not a policy: it is the smallest difference
    # the measurements can distinguish. Inside that step money decides, below it
    # the tier is measurably weaker.
    floor_t = None
    pinned_rows, pinned_lows, pinned_highs = list(rows), list(lows), list(highs)
    solution = None
    for label, sign, coefficients in stages:
        outcome = milp(
            c=np.asarray(coefficients) * sign,
            constraints=LinearConstraint(
                np.array(pinned_rows), pinned_lows, pinned_highs
            ),
            integrality=integrality,
            bounds=bounds,
        )
        if not outcome.success:
            return None
        optimum = sign * float(outcome.fun)
        if label == "count":
            pinned_rows.append(list(coefficients))
            pinned_lows.append(optimum - 1e-6)
            pinned_highs.append(float("inf"))
        elif label == "band":
            # Only the resolution floor is pinned, not the optimum itself: the
            # spend stage is allowed to buy a cheaper rung while the target stays
            # inside one measurement step of the best one.
            floor_t = optimum - band
            row = [0.0] * size
            row[t_index] = -1.0
            pinned_rows.append(row)
            pinned_lows.append(float("-inf"))
            pinned_highs.append(-floor_t)
        elif label == "spend":
            pinned_rows.append(list(coefficients))
            pinned_lows.append(float("-inf"))
            pinned_highs.append(optimum + 1e-6)
        solution = outcome
    if solution is None:
        return None

    chosen = {}
    for position, (model, rung) in enumerate(candidates):
        if solution.x[position] > 0.5:
            chosen[model] = rung
    if len(chosen) < 2:
        return None
    # The band floor is the weakest index that made it in, which is what the
    # solver's ``t`` is up to a tolerance; reporting the rung keeps it exact.
    target = min(rung["index"] for rung in chosen.values())
    entries = [
        (model, chosen[model]["effort"], chosen[model]["index"])
        for model in models
        if model in chosen
    ]
    return target, entries


def place(models, ladders: dict, band: float | None = None, profile=DEFAULT_PROFILE,
          free_models=()) -> dict:
    """Equal-score placement of ``models`` given their measured ladders.

    Returns ``target`` (the chain's assumed score), ``entries`` as
    ``(model, effort, index)`` in the order the models were given, the realised
    ``spread``, the models ``skipped`` because no rung stayed inside the band,
    and ``unrated`` models that have no measured ladder at all.
    """
    band = resolution(ladders) if band is None else band
    rungs = {model: _rungs(ladders.get(model) or {}) for model in models}
    rated = [model for model in models if rungs[model]]
    unrated = [model for model in models if not rungs[model]]
    empty = {
        "target": None,
        "band": band,
        "entries": [],
        "spread": 0.0,
        "skipped": [],
        "unrated": unrated,
    }
    if len(rated) < 2:
        return empty

    solved = _place_program(rated, rungs, band, profile)
    if solved is None:
        return {**empty, "skipped": list(rated)}
    target, entries = solved
    entries = _free_first(entries, free_models)
    placed = [model for model, _, _ in entries]
    indexes = [index for _, _, index in entries]
    return {
        "target": target,
        "band": band,
        "entries": entries,
        "spread": max(indexes) - min(indexes),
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
    band = resolution(ladders) if band is None else band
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

        indexes, window = [], None
        for model, effort in kept:
            choices = rungs.get(model) or []
            here = next((r for r in choices if r["effort"] == effort), None)
            if here is None and choices:
                here = choices[-1]
            if here:
                indexes.append(here["index"])
            if windows and model in windows:
                window = windows[model] if window is None else min(window, windows[model])
        if not indexes:
            grown[tier] = kept
            continue

        target = min(indexes)
        have = {model for model, _ in kept}
        extra = []
        for name, choices in rungs.items():
            if name in have or (allow and not allow(tier, name)):
                continue
            if window is not None and windows and windows.get(name, 0) < window:
                continue
            rung = _cheapest(choices, target, band, profile)
            if rung is None:
                continue
            extra.append((cost(rung, profile), -rung["index"], name, rung["effort"]))
        extra.sort()
        room = len(extra) if limit is None else min(limit - len(kept), len(extra))
        grown[tier] = _free_first(
            kept + [(name, effort) for _, _, name, effort in extra[:room]], free_models
        )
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
