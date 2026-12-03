"""Lexicographic linear program over the six goals of the pool.

The pool is not scored: averaging a dollar price, an index point, a success rate
and a request rate into one number invents units that mean nothing, and a
weighted sum (or a Pareto front the router cannot act on) only moves the guess
into the weights. What the router needs is one model per role, and the goals are
ordered: cost first, then what that cost buys.

So each role is a small mixed-integer program solved *lexicographically*:

1. minimise input USD, with the role's quality and reliability floors as
   constraints;
2. among the solutions already optimal on (1), minimise reasoning USD;
3. then minimise the visible output USD;
4. then maximise the measured quality column (AA's published intelligence
   index, a published measurement with no averaging by this pool);
5. then maximise the measured success rate;
6. then the proven capacity (TPM, RPM) and the largest turn the endpoint was
   measured answering (input tokens, then output tokens) -- more room wins.

TPM and RPM come last, and they describe what the endpoint proved it could
serve, solved per deployment from the spend log rather than copied from a
provider claim (ADR 0001, "TPM and RPM are solved, not assumed"). Because that
number is measured demand, it is a lower bound on supply and is inversely
related to price: the expensive models nobody calls are the ones holding spare
headroom. A capacity tie is therefore a weak preference, not a quality claim,
and it can never outrank a price or a measured score.

Every stage keeps the previous optimum as a constraint, so later goals only
break ties the earlier ones left open. That is one LP per goal, not a weight
vector, and the answer is a model, not a blend.

``choose_pool`` is the same idea over the whole pool instead of one role: the
objective it minimises is the pool's total spend, weighted by the calls each
role actually serves, so a role that is cheap per run cannot hide a roster that
is expensive per day.

Scaling: each goal is divided by its own largest value before it reaches the
solver. A per-goal positive scale cannot change which solution is optimal, and
it keeps a TPM in the millions from swamping a dollar price in the same problem.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# (field, "min" or "max") in priority order. The order is the policy: change it
# here and every role follows. TPM and RPM are last because they only break a tie
# the cost and quality stages already left open; how they are measured is the
# capacity program in ``limits`` (see ADR 0001, "TPM and RPM are solved").
GOALS = (
    ("in_usd", "min"),
    ("reason_usd", "min"),
    ("out_usd", "min"),
    ("intel", "max"),
    ("success", "max"),
    ("tpm", "max"),
    ("rpm", "max"),
    ("in_tokens", "max"),
    ("out_tokens", "max"),
)

# Two solutions within this distance of the stage optimum count as tied, so
# floating-point noise cannot make stage 2 chase a dollar nobody can measure.
_TOLERANCE = 1e-9


@dataclass
class Goal:
    """One role: the candidates, the measure per candidate, and the floors."""

    names: list = field(default_factory=list)
    in_usd: list = field(default_factory=list)
    reason_usd: list = field(default_factory=list)
    out_usd: list = field(default_factory=list)
    intel: list = field(default_factory=list)
    success: list = field(default_factory=list)
    tpm: list = field(default_factory=list)
    rpm: list = field(default_factory=list)
    in_tokens: list = field(default_factory=list)
    out_tokens: list = field(default_factory=list)
    floor_intel: float | None = None
    floor_success: float | None = None

    def __post_init__(self) -> None:
        """Pad every measure to the candidate count.

        A caller that has no TPM measurement should not have to write a zero for
        each candidate, and an unpadded column is a shape error deep inside the
        solver rather than a statement about the pool. A short column is padded
        with zeros, which is exactly "no evidence": it neither wins nor loses a
        goal on its own.
        """
        size = len(self.names)
        for name, _ in GOALS:
            values = list(getattr(self, name))
            if len(values) < size:
                values.extend([0.0] * (size - len(values)))
            setattr(self, name, values[:size])

    def column(self, name: str) -> list:
        return list(getattr(self, name))

    def __len__(self) -> int:
        return len(self.names)


def _solver():
    """The MILP entry point, or ``None`` when scipy is not installed."""
    try:
        from scipy.optimize import Bounds, LinearConstraint, milp
    except ImportError:  # pragma: no cover - exercised only without the extra
        return None
    return milp, Bounds, LinearConstraint


def _scaled(values) -> list[float]:
    top = max((abs(value) for value in values), default=0.0)
    if not top:
        return [0.0 for _ in values]
    return [value / top for value in values]


def available() -> bool:
    """Whether the lexicographic program can be solved here."""
    return _solver() is not None


def choose(goal: Goal) -> int | None:
    """Index of the candidate that wins every goal in ``GOALS`` order.

    Returns ``None`` when the program is infeasible — a roster where no model
    clears the role's floors — so the caller can fall back to its own rule
    instead of treating an empty answer as "no model".
    """
    solver = _solver()
    if solver is None or not len(goal):
        return None
    milp, Bounds, LinearConstraint = solver

    import numpy as np

    size = len(goal)
    rows: list[list[float]] = []
    lows: list[float] = []
    highs: list[float] = []

    def constrain(values, low=float("-inf"), high=float("inf")):
        rows.append(list(values))
        lows.append(low)
        highs.append(high)

    # Exactly one model takes the role.
    constrain([1.0] * size, 1.0, 1.0)
    if goal.floor_intel is not None:
        constrain(goal.column("intel"), goal.floor_intel)
    if goal.floor_success is not None:
        constrain(goal.column("success"), goal.floor_success)

    integrality = np.ones(size, dtype=int)
    bounds = Bounds(np.zeros(size), np.ones(size))

    for name, sense in GOALS:
        coefficients = _scaled(goal.column(name))
        # ``milp`` only minimises, so a "maximise" goal is its negation. The sign
        # is applied to the objective only; the constraint that pins the optimum
        # for later stages stays in the goal's own units.
        sign = -1.0 if sense == "max" else 1.0
        objective = sign * np.asarray(coefficients, dtype=float)
        result = milp(
            c=objective,
            constraints=LinearConstraint(np.array(rows), lows, highs),
            integrality=integrality,
            bounds=bounds,
        )
        if not result.success:
            return None
        optimum = sign * float(result.fun)
        # Keep this stage's optimum for every later stage: the goals after it
        # only break ties it left open.
        if sense == "min":
            constrain(coefficients, high=optimum + _TOLERANCE)
        else:
            constrain(coefficients, low=optimum - _TOLERANCE)

    weights = np.array(result.x)
    return int(np.argmax(weights))


def choose_model(goal: Goal) -> str | None:
    """``choose`` as the model name, which is what the callers route by."""
    index = choose(goal)
    return None if index is None else goal.names[index]


def choose_pool(goals: dict, volumes: dict | None = None,
                reserve: tuple[str, set] | None = None,
                detail: bool = False) -> dict | None:
    """Every role at once, minimising the pool's **total** spend.

    ``choose`` prices one role's run and asks which model is cheapest for it.
    That is a per-model decision, and it is blind to what the pool spends: a
    roster can hold four cheapest-per-run models and still spend the most,
    because the role that serves the most calls took the dearest admissible
    model and the role that serves few took the cheapest. The pool-level program
    prices volume instead::

        minimise   sum over roles of volume[r] * in_usd[r, m]    (total input)
        then       sum over roles of volume[r] * out_usd[r, m]  (total output)
        s.t.       sum_m x[r, m] = 1                    one model per role
                   sum_r x[r, m] <= 1                   a model holds one role
                   sum_m intel[r, m] x[r, m] >= floor[r]        quality floor
                   sum_m success[r, m] x[r, m] >= floor[r]      reliability floor
                   x[r, m] in {0, 1}

    The two costs are separate stages over the whole pool, never one blended
    number: an input-heavy role and an output-heavy role are paying different
    bills, and adding them would hide which side a saving came from.

    ``volume`` is the measured number of calls the role serves, so no weight is
    written down: a role with no log evidence competes as one run, which is the
    same statement at the smallest non-zero volume. Distinctness is a constraint
    of this program rather than a model removed from the next role's candidate
    list, which is what lets the solver give the cheap model to the role that
    will pay for it the most times instead of to whichever role is solved first.

    After the total-spend stage the same ``GOALS`` order breaks the remaining
    ties, each stage still weighted by volume so the later goals answer the same
    question. Returns ``None`` when the program is infeasible or scipy is absent,
    so the caller keeps its per-role rule as the fallback.

    A candidate is a **rung**, not a model: ``Goal.names`` may repeat a model
    once per effort level it was measured at, so effort is chosen by the same
    program instead of being fixed by role. A model still holds one role, which
    the distinctness rows enforce by grouping the candidates that share a name.

    With ``detail`` the return maps a role to the index of the winning candidate
    rather than to its name, so a caller that offered several rungs of one model
    can tell which rung won.

    ``reserve`` is the exploration constraint, ``(role, names)``: that role must
    be filled from ``names``. It exists because every measured quantity the
    program optimises -- success, capacity, even price where the log is the only
    source -- is produced by traffic. A candidate with no traffic is therefore
    scored on nothing, loses the tie, and stays unmeasured forever; the way out
    is an assignment that is deliberately not the cheapest, so the next tick has
    evidence it did not have this one. The constraint is dropped when ``names``
    is empty, which is what ends the rotation once every candidate has been
    measured.
    """
    solver = _solver()
    if solver is None or not goals:
        return None
    milp, Bounds, LinearConstraint = solver

    import numpy as np

    pairs = [
        (role, index)
        for role, goal in goals.items()
        for index in range(len(goal))
    ]
    if not pairs:
        return None
    size = len(pairs) + 1  # one score variable ``z`` at the end
    z = size - 1
    volume = {
        role: float((volumes or {}).get(role) or 0.0) or 1.0 for role in goals
    }

    rows: list[list[float]] = []
    lows: list[float] = []
    highs: list[float] = []

    def constrain(values, low=float("-inf"), high=float("inf")):
        rows.append(list(values))
        lows.append(low)
        highs.append(high)

    # One model per role, and a model that takes a role takes only that one.
    for role in goals:
        constrain(
            [1.0 if pair[0] == role else 0.0 for pair in pairs] + [0.0], 1.0, 1.0
        )
    holders: dict[str, list[int]] = {}
    for position, (role, index) in enumerate(pairs):
        holders.setdefault(goals[role].names[index], []).append(position)
    for positions in holders.values():
        row = [0.0] * size
        for position in positions:
            row[position] = 1.0
        constrain(row, high=1.0)

    # Every floor is a constraint on the role it belongs to, so no total-spend
    # win can be bought below a role's quality or reliability floor. The floors
    # arrive absolute because the caller owns the role order: it is the only
    # place that knows which score the next role has to settle for once a
    # stricter role has taken the model above it.
    for role, goal in goals.items():
        if goal.floor_intel is not None:
            column = goal.column("intel")
            row = [0.0] * size
            for position, (owner, index) in enumerate(pairs):
                if owner == role:
                    row[position] = column[index]
            constrain(row, low=float(goal.floor_intel))
        if goal.floor_success is not None:
            column = goal.column("success")
            row = [0.0] * size
            for position, (owner, index) in enumerate(pairs):
                if owner == role:
                    row[position] = column[index]
            constrain(row, low=float(goal.floor_success))

    # Effort dominance as a constraint of the same program. A rung that another
    # candidate beats on both price and measured index is never the answer to
    # either goal, so the two may not be chosen together: if the cheaper,
    # stronger rung is in the pool at all, the weaker one is out. It is written
    # as an inequality over the same binaries rather than as a filter on the
    # candidate list, because a filtered list cannot say *why* the rung is gone
    # and cannot express the case where the dominator was itself not selected.
    #
    #   x[r, a] + x[s, b] <= 1     for every a dominated by b
    #
    # Both sides are priced in the role's own run mix (``Goal.in_usd`` /
    # ``out_usd`` are already split by profile), so the comparison is run cost
    # for the role that would pay it, not a list price.
    # Input and output USD are compared separately and never added together: a
    # blend hides which side of the bill the saving is on, and a model that is
    # cheap to prompt but dear to think is a different offer, not a cheaper one.
    inputs = [goals[role].in_usd[index] for role, index in pairs]
    outputs = [goals[role].out_usd[index] for role, index in pairs]
    scores = [goals[role].intel[index] for role, index in pairs]
    # The exploration slot is exempt: its whole point is that the pool has no
    # evidence about it, so judging it dominated by a measured candidate is
    # the loop the slot exists to break, not a saving.
    reserved = set()
    if reserve:
        reserved_role, reserved_names = reserve
        reserved = {
            position
            for position, (owner, index) in enumerate(pairs)
            if owner == reserved_role
            and goals[reserved_role].names[index] in reserved_names
        }
    dominance_rows: set[int] = set()
    for a, (role_a, _) in enumerate(pairs):
        if a in reserved:
            continue
        for b in range(len(pairs)):
            if a == b or b in reserved:
                continue
            if not (inputs[b] <= inputs[a] and outputs[b] <= outputs[a]
                    and scores[b] >= scores[a]):
                continue
            if not (inputs[b] < inputs[a] or outputs[b] < outputs[a]
                    or scores[b] > scores[a]):
                continue
            row = [0.0] * size
            row[a] = 1.0
            row[b] = 1.0
            dominance_rows.add(len(rows))
            constrain(row, high=1.0)

    # Exploration: one role is filled from the unmeasured candidates, so the next
    # run has evidence it does not have now. Dropped when the set is empty, which
    # is how the rotation ends once every candidate has been measured.
    if reserve:
        role, names = reserve
        positions = [
            position
            for position, (owner, index) in enumerate(pairs)
            if owner == role and goals[role].names[index] in names
        ]
        if positions:
            row = [0.0] * size
            for position in positions:
                row[position] = 1.0
            constrain(row, 1.0, 1.0)

    integrality = np.ones(size, dtype=int)
    bounds = Bounds(np.zeros(size), np.ones(size))
    # Total spend is the two cost goals measured over the whole pool, in the
    # order the record fixes: input USD, then output USD, each weighted by the
    # calls its role serves. They are never summed into one number.
    stages = [(name, sense) for name, sense in GOALS]

    def solve_program(active_rows, active_lows, active_highs):
        """Run the stages against one constraint set; ``None`` if infeasible."""
        pinned_rows, pinned_lows, pinned_highs = list(active_rows), list(active_lows), list(active_highs)
        issued = None
        for label, sense in stages:
            values = _stage_values(label, sense)
            top = max((abs(value) for value in values), default=0.0)
            coefficients = values / top if top else np.zeros(size, dtype=float)
            sign = -1.0 if sense == "min" else 1.0
            issued = milp(
                c=sign * coefficients,
                constraints=LinearConstraint(
                    np.array(pinned_rows), pinned_lows, pinned_highs
                ),
                integrality=integrality,
                bounds=bounds,
            )
            if not issued.success:
                return None
            optimum = sign * float(issued.fun)
            if sense == "min":
                pinned_rows.append(list(coefficients))
                pinned_lows.append(float("-inf"))
                pinned_highs.append(optimum + _TOLERANCE)
            else:
                pinned_rows.append(list(coefficients))
                pinned_lows.append(optimum - _TOLERANCE)
                pinned_highs.append(float("inf"))
        return issued

    def _stage_values(label, sense):
        return np.asarray(
            [
                volume[role] * goals[role].column(label)[index]
                for role, index in pairs
            ] + [0.0],
            dtype=float,
        )

    result = solve_program(rows, lows, highs)
    if result is None and dominance_rows:
        # The rule can be unsatisfiable when the only strong rung is already
        # spoken for: excluding a dominated rung is not worth an empty pool, so
        # the dominance rows are dropped and the program is solved without them.
        keep = [index for index in range(len(rows)) if index not in dominance_rows]
        result = solve_program(
            [rows[index] for index in keep],
            [lows[index] for index in keep],
            [highs[index] for index in keep],
        )
    if result is None:
        return None

    picked = {}
    for position, (role, index) in enumerate(pairs):
        if result.x[position] > 0.5:
            picked[role] = index if detail else goals[role].names[index]
    return picked if len(picked) == len(goals) else None
