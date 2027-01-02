"""The pool as one mixed-integer linear program, with money as its only objective.

There is exactly one quantity the pool minimises, and it has one unit:

    minimise   sum over roles of calls[role] * expected USD per answered request

    run[r, c] = input USD[r, c] + reasoning USD[r, c] + visible output USD[r, c]
    expected USD[r, c] = run[r, c]
                         + (1 - success_rate[c]) * escalation_target[r, c]

    escalation_target[r, c] is the bill of the band a failed request on
    (r, c) is promoted to, or the rung's own bill when nothing measures
    above it. Without an escalation column the legacy form applies:
    expected USD[r, c] = run[r, c] / success_rate[c].

A dollar is a dollar: the three bills are summed because they are the same unit,
and the retry bill is charged at the band the decision layer actually
promotes a failed request to, weighted by the measured failure share.
Nothing else enters the objective, so there is no stage order, no weight vector
and no tie-break sequence in which a quality point is traded for a price by
being asked a second time.

Everything that is *not* money is a constraint, all at once:

    sum_c x[r, c] = 1                                one candidate per role
    sum_{c in m} x[r, c] <= 1                        a model holds only one role
    sum_c score[c, d] * x[r, c] >= floor[r, d]       every construct of every role
    sum_c tpm[c] * x[r, c] >= need[r, "tpm"]         capacity the role proved it used
    sum_c rpm[c] * x[r, c] >= need[r, "rpm"]
    x[r, c] = 0                                      measured-failing / unmeasured candidates
    objective coefficient *= quota scarcity[c]       remaining-quota pace dimension
    sum_{c in reserve} x[role, c] = 1                exploration slot

The quality floor is a *vector*: one row per construct, each a separate
inequality, so a model strong on coding cannot buy its way past weak reasoning,
and no row sums or averages two coordinates. A candidate that does not report a
construct has no column for it and is written ineligible, never as a zero: a
measurement the roster does not have must not become one.

A rule is written as a constraint of this program rather than as a filter on the
candidate list, because a filtered list cannot say why an option disappeared and
cannot be relaxed explicitly. The two bound-shaped rules -- a candidate the log
proved fails, and one that reports no value for a required construct -- are
upper bounds of zero: the program's own way of saying "this column may not be
chosen", reported with the pool instead of removed from it.

Dominance is *not* a row here. Two candidates of different models are not
interchangeable -- the stronger one may be needed by another role -- so a
pairwise row across roles would forbid a correct assignment. Dominance belongs
where one choice is made over interchangeable rungs of the same model, and
there it is applied (`assign._undominated`); the dominator is always available,
so nothing is lost by it.

If the program is infeasible the failure is the answer: the caller is told which
constraint set was dropped, in a fixed and reported order (capacity, then
distinctness from the weakest pair outwards), and the settled program is
reported as relaxed. Never a hand-picked model, never a stage order, never an
average.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, cast

# Role names by priority, used only to name a relaxed separation in the report.
ROLES = {0: "premium", 1: "primary", 2: "runner_up", 3: "budget"}


@dataclass
class Goal:
    """One role: candidates, their measured columns, and the floors.

    ``dims`` maps a construct to one score per candidate, ``floors`` maps the
    same construct to the level every selected candidate must reach, ``banned``
    marks a candidate the program may not choose, and ``need`` holds the
    measured capacity a role must not fall below. Every list/column is measured;
    nothing here is a weight or a preference.
    """

    names: list = field(default_factory=list)
    in_usd: list = field(default_factory=list)
    reason_usd: list = field(default_factory=list)
    out_usd: list = field(default_factory=list)
    # Expected USD of the escalation target for each candidate: the promoted
    # band the router sends a failed request to. A failed request is not
    # retried on the same rung -- the decision layer promotes one measured
    # band above it, so the retry is billed at the target's governed
    # price, not this rung's. A None cell marks the exception: a rung with
    # no stronger sibling is retried on itself, so its retry is billed at
    # this rung's own quota-governed run cost. An empty column keeps the
    # legacy semantics (the retry is charged on this rung itself).
    escalation_usd: list = field(default_factory=list)
    success: list = field(default_factory=list)
    dims: dict = field(default_factory=dict)
    floors: dict = field(default_factory=dict)
    banned: list = field(default_factory=list)
    need: dict = field(default_factory=dict)
    tpm: list = field(default_factory=list)
    rpm: list = field(default_factory=list)
    in_tokens: list = field(default_factory=list)
    out_tokens: list = field(default_factory=list)
    # How many measured turns support each capacity floor, keyed the same way as
    # ``need``. Used only to decide which floor is given up first when the pool
    # is infeasible: the floor with the least evidence is the least certain.
    evidence: dict = field(default_factory=dict)
    # 1 when a verified round-trip succeeded, 0 when it failed. ``None`` is
    # unmeasured and is ineligible for a tool role: a missing probe is not a
    # zero that a floor of zero would admit.
    tools: list = field(default_factory=list)
    require_tools: bool = False
    # Explicit reasoning-capability bit from deployment metadata; None is unknown.
    reasoning: list = field(default_factory=list)
    require_reasoning: bool = False
    # Provider-risk score per candidate rung: 0 means a weak provider (thin
    # abuse monitoring or a hard usage cap such as a 5-hour quota) and 1 means
    # a strong one. Minimising it as a final tie-break prefers strong providers
    # everywhere and weak providers only where nothing else qualifies, which is
    # how a weak model lands in the security tier instead of the general pool.
    risk: list = field(default_factory=list)
    # Remaining-quota scarcity multiplier per candidate (quota.scarcity):
    # 1.0 is a model no quota governs or one spending at a sustainable pace,
    # larger values charge a quota that is draining faster than the period
    # until reset allows, and ``None`` is a quota-governed model with no
    # measurement, which is ineligible rather than assumed unlimited.
    quota: list = field(default_factory=list)
    # Effort ordinal per candidate (minimal lowest). Only a lexicographic
    # tie-break inside the minimum-cost set: when the spend log has not
    # measured a reasoning multiplier, every rung of a model prices the same,
    # and without this column the solver returns an arbitrary rung -- in
    # production the highest one, which then sets every tier floor at the
    # peak index. A lower rung that clears the same floor at the same
    # measured cost is never the worse buy.
    efforts: list = field(default_factory=list)

    def __post_init__(self) -> None:
        """Pad every column to the candidate count.

        A caller with no capacity measurement should not have to write a zero
        for each candidate, and an unpadded column is a shape error inside the
        solver rather than a statement about the pool. Success defaults to 1.0
        for an unmeasured candidate: absence of logged calls is not evidence of
        failure, and charging an invented failure would exclude the candidate
        the exploration slot exists to measure.
        """
        size = len(self.names)
        for name in ("in_usd", "reason_usd", "out_usd", "tpm", "rpm",
                     "in_tokens", "out_tokens", "efforts"):
            values = [float(value) for value in getattr(self, name)]
            if len(values) < size:
                values.extend([0.0] * (size - len(values)))
            setattr(self, name, values[:size])
        if not self.escalation_usd:
            # An absent column is the caller's explicit choice of legacy
            # semantics; padding it to zeros would read as "a failed request
            # escalates for free".
            self.escalation_usd = []
        else:
            values = [
                None if value is None else float(value)
                for value in self.escalation_usd
            ]
            if len(values) < size:
                # A rung with no strictly stronger sibling is retried on
                # itself: the None marker tells the objective to bill that
                # retry at this rung's own quota-governed run cost. A
                # measured 0.0 target (free promoted band) stays 0.0 and
                # is never conflated with the marker.
                values = values + [None] * (size - len(values))
            self.escalation_usd = values[:size]
        # A measured 0.0 success rate is evidence of failure, not absence
        # of measurement: only a missing entry defaults to 1.0, so a
        # rung the log showed never succeeding keeps its retry cost.
        success = [1.0 if value is None else float(value) for value in self.success]
        if len(success) < size:
            success.extend([1.0] * (size - len(success)))
        self.success = success[:size]
        banned = [bool(value) for value in self.banned]
        if len(banned) < size:
            banned.extend([False] * (size - len(banned)))
        self.banned = banned[:size]
        reported = self.dims or {}
        self.dims = {}
        for name, values in reported.items():
            column, missing = self._column(values)
            self.dims[name] = column
            # A candidate that does not report a construct has no column for
            # it. It is marked ineligible instead of being read as a zero: a
            # measurement the roster does not have must not become one, and a
            # floor of zero would otherwise admit the unmeasured candidate.
            self.banned = [was or missed for was, missed in zip(self.banned, missing)]
        tools, tool_missing = self._optional(self.tools)
        self.tools = tools
        reasoning, reasoning_missing = self._optional(self.reasoning)
        self.reasoning = reasoning
        quota, quota_missing = self._optional(self.quota)
        # An explicitly supplied column governs: a missing entry inside it
        # is an unmeasured quota (ineligible), while no column at all means
        # no candidate is quota-governed. An infinite scarcity is a measured
        # zero remaining; both compile to the bound x = 0.
        if self.quota:
            self.quota = [
                None if missed else value
                for value, missed in zip(quota, quota_missing)
            ]
            self.banned = [
                was or value is None or value == float('inf')
                for was, value in zip(self.banned, self.quota)
            ]
        else:
            self.quota = [1.0] * size
        risk, risk_missing = self._optional(self.risk)
        # A missing risk reading is not a measured weak provider: keep it as
        # None so choose_pool scores it strong (penalty 0.0) instead of
        # padding it to 0.0, which would read as weak and lose every tie.
        self.risk = [
            None if missed else value for value, missed in zip(risk, risk_missing)
        ]
        for required, missing in (
            (self.require_tools, tool_missing),
            (self.require_reasoning, reasoning_missing),
        ):
            if required:
                self.banned = [
                    was or missed for was, missed in zip(self.banned, missing)
                ]

    def _column(self, values):
        """Align numeric coefficients with candidate names and mark padded cells as missing."""
        size = len(self.names)
        column = [float(value) for value in values]
        missing = [False] * min(len(column), size)
        if len(column) < size:
            missing.extend([True] * (size - len(column)))
            column.extend([0.0] * (size - len(column)))
        return column[:size], (missing + [False] * size)[:size]

    def _optional(self, values):
        """``(column, missing)`` where ``None`` stays missing, unlike ``_column``.

        A tool probe that never ran is not a measured 0. Padding with 0 would
        let a tool floor of 0 admit the unmeasured candidate.
        """
        size = len(self.names)
        column = []
        missing = []
        for index in range(size):
            if index >= len(values) or values[index] is None:
                column.append(0.0)
                missing.append(True)
            else:
                column.append(float(values[index]))
                missing.append(False)
        return column, missing

    def column(self, name: str) -> list[float]:
        """Return a copy of a named objective or constraint coefficient column."""
        return list(getattr(self, name))

    def run_usd(self) -> list[float]:
        """``input + reasoning + visible output`` USD for one run of each candidate."""
        return [
            self.in_usd[index] + self.reason_usd[index] + self.out_usd[index]
            for index in range(len(self.names))
        ]

    def objective(self) -> list[float]:
        """Quota-adjusted expected USD: the coefficient programs minimise.

        Money stays the unit; a draining quota multiplies its model's bill
        by the pace scarcity, so conservation is bought inside the same
        program instead of by removing the model from a candidate list.

        The run bill is charged at this candidate's governed cost. The
        retry bill (when an escalation column exists) already carries the
        *target* band's governed cost through ``escalation_targets`` and
        is not multiplied by this candidate's quota again: the retry is
        paid to the target model, not re-served on the failed rung. A
        ``None`` cell is the exception: it marks a rung with no stronger
        sibling, whose retry is re-served on this rung itself, so the
        retry bill is this rung's own governed run cost -- the same quota
        scarcity governs a re-run of the failed rung.
        """
        run = self.run_usd()
        if not self.escalation_usd:
            # Legacy form without an escalation column: the retry is priced
            # as a re-run on this rung itself, so quota applies to the full
            # expected cost. A measured zero success rate means the rung never
            # answers a request, so its expected cost per answered request is
            # infinite -- ineligible, never free, never a crash.
            return [
                run[index] / self.success[index] * multiplier
                if multiplier is not None and multiplier != float("inf")
                and self.success[index] > 0.0
                else math.inf
                if multiplier is not None and multiplier != float("inf")
                else 0.0
                for index, multiplier in enumerate(self.quota)
            ]
        return [
            run[index] * multiplier
            + (1.0 - self.success[index]) * (
                run[index] * multiplier
                if self.escalation_usd[index] is None
                else self.escalation_usd[index]
            )
            if multiplier is not None and multiplier != float("inf") else 0.0
            for index, multiplier in enumerate(self.quota)
        ]

    def expected(self) -> list[float]:
        """USD per answered request: run bill plus the measured retry bill.

        Without an escalation column the retry is charged on this rung
        itself (the legacy ``run / success`` form). With one, a failed
        request is promoted to the band the decision layer actually sends
        it to, so the expected cost of the rung is its own bill plus the
        failure share times the escalation target's bill. A ``None`` cell
        marks a rung retried on itself: its retry bill is its own run
        cost.
        """
        run = self.run_usd()
        if not self.escalation_usd:
            return [
                run[index] / self.success[index]
                if self.success[index] > 0.0
                else math.inf
                for index in range(len(self.names))
            ]
        return [
            run[index]
            + (1.0 - self.success[index]) * (
                run[index] if self.escalation_usd[index] is None
                else self.escalation_usd[index]
            )
            for index in range(len(self.names))
        ]

    def __len__(self) -> int:
        """Return the number of candidate decision variables."""
        return len(self.names)


def _solver():
    """The MILP entry point. ``None`` means the declared dependency is missing."""
    try:
        from scipy.optimize import Bounds, LinearConstraint, milp
    except ImportError:  # pragma: no cover - scipy is a declared dependency
        return None
    return milp, Bounds, LinearConstraint


def available() -> bool:
    """Whether the program can be solved here."""
    return _solver() is not None


def _constraints(goal: Goal, floors=None, capacity=True):
    """Rows and bounds of the single program over one role's candidates.

    Returns ``(rows, lows, highs, upper)``. ``upper`` is the per-candidate upper
    bound: 1 normally, 0 for a candidate the log measured below the reliability
    floor. A bound of zero is retained in the program (rather than the candidate
    being dropped from the list) so the report can state how many candidates the
    reliability reading removed.
    """
    size = len(goal)
    rows: list[list[float]] = []
    lows: list[float] = []
    highs: list[float] = []

    def constrain(values, low=float("-inf"), high=float("inf")):
        """Append one coefficient row and its inclusive lower and upper bounds."""
        rows.append(list(values))
        lows.append(low)
        highs.append(high)

    constrain([1.0] * size, 1.0, 1.0)
    active = goal.floors if floors is None else floors
    for name, floor in (active or {}).items():
        column = goal.dims.get(name)
        if column is None:
            continue
        constrain(column, low=float(floor))
    if capacity:
        for name, need in (goal.need or {}).items():
            column = goal.column(name)
            if not any(column):
                continue
            constrain(column, low=float(need))
    if goal.require_tools:
        # Verified tool support is a 0/1 row of this program. The objective
        # stays money; a cheap candidate that failed the round-trip is
        # infeasible rather than filtered off the list before the solve.
        constrain(goal.tools, low=1.0)
    if goal.require_reasoning:
        # Model-level reasoning evidence is independent from benchmark quality.
        constrain(goal.reasoning, low=1.0)
    upper = [0.0 if banned else 1.0 for banned in goal.banned]
    return rows, lows, highs, upper


def choose(
    goal: Goal,
    floors=None,
    *,
    objectives: list[list[float]] | None = None,
) -> int | None:
    """Index of the cheapest admissible candidate, or ``None`` if infeasible.

    One program, one objective (expected USD), all floors as constraints. No
    stage pins a score behind a stage that pins a price: a quality point never
    enters the objective, so it can never be spent.
    """
    solver = _solver()
    if solver is None or not len(goal):
        return None
    milp, Bounds, LinearConstraint = solver

    import numpy as np

    rows, lows, highs, upper = _constraints(goal, floors)
    primary = np.asarray(goal.objective(), dtype=float)
    # A measured zero success rate prices the rung's expected cost per answered
    # request at infinity: the rung never answers and cannot be selected. Bound
    # it to zero and keep a finite coefficient so the solver reads a defined,
    # finite program instead of raising on an infinite objective cell. NaN is a
    # genuine data error and still fails below.
    upper = list(upper)
    infinite = np.isinf(primary)
    if infinite.any():
        upper = [0.0 if flag else value for flag, value in zip(infinite, upper)]
        primary = np.where(infinite, 0.0, primary)
    if not any(upper):
        return None
    requested = [np.asarray(vector, dtype=float) for vector in (objectives or [])]
    if any(vector.shape != primary.shape or not np.isfinite(vector).all() for vector in requested):
        raise ValueError("objectives must be finite vectors matching the candidates")
    base_rows = [np.asarray(row, dtype=float) for row in rows]
    base_lows = list(lows)
    base_highs = list(highs)
    objective = primary
    for tie_break in [primary, *requested]:
        result = milp(
            c=tie_break,
            constraints=LinearConstraint(
                np.array(base_rows),
                cast(Any, np.asarray(base_lows, dtype=float)),
                cast(Any, np.asarray(base_highs, dtype=float)),
            ),
            integrality=np.ones(len(goal), dtype=int),
            bounds=Bounds(
                cast(Any, np.zeros(len(goal), dtype=float)),
                cast(Any, np.asarray(upper, dtype=float)),
            ),
        )
        if not result.success or result.x is None:
            return None
        optimum = float(np.dot(tie_break, result.x))
        base_rows.append(tie_break)
        base_lows.append(optimum)
        base_highs.append(optimum)
        objective = tie_break
    result = milp(
        c=objective,
        constraints=LinearConstraint(
            np.array(base_rows),
            cast(Any, np.asarray(base_lows, dtype=float)),
            cast(Any, np.asarray(base_highs, dtype=float)),
        ),
        integrality=np.ones(len(goal), dtype=int),
        bounds=Bounds(cast(Any, np.zeros(len(goal), dtype=float)),
                      cast(Any, np.asarray(upper, dtype=float))),
    )
    if not result.success or result.x is None:
        return None
    return int(np.argmax(result.x))


def choose_one(name: str, goal: Goal, *, report: dict | None = None) -> int | None:
    """Solve one candidate's rung binaries under every measured admission row.

    A tier fallback is a one-choice problem: ``x[rung]`` is one only for the
    selected effort, rung availability and capability constrain those columns,
    and each quality coordinate contributes an independent floor inequality.
    The primary objective is the exact per-run USD; callers can read the chosen
    effort and receipt, never substitute another hand-picked rung after solve.
    """
    selected = choose(goal)
    if report is not None:
        report.update({
            "model": name,
            "admitted": selected is not None,
            "reason": None if selected is not None else "infeasible",
            "selected_effort": goal.names[selected] if selected is not None else None,
            "price_usd": round(goal.expected()[selected], 10) if selected is not None else None,
            "rungs": [
                {"effort": effort, "price_usd": round(price, 10),
                 "admissible": not goal.banned[index]}
                for index, (effort, price) in enumerate(zip(goal.names, goal.expected()))
            ],
        })
    return selected


def quality_conflict(goal: Goal) -> dict:
    """Diagnose an irreducible quality conflict without returning a relaxed choice.

    Solve ``min 0`` over the same binary candidates, admission bounds and
    capability rows, omitting capacity and cross-role separation. Delete a
    quality row only when the remaining program is proven infeasible. The
    resulting subset is irreducible under these fixed bounds, not necessarily
    the smallest possible conflict. Non-infeasibility solver failures remain
    unresolved. Neither the goal nor the routing program is modified.
    """
    solver = _solver()
    if solver is None:
        return {"status": "unresolved", "constraints": []}
    if not len(goal):
        return {"status": "infeasible", "constraints": ["admission_or_capability"]}
    import numpy as np

    milp, Bounds, LinearConstraint = solver

    def status(floors):
        """Return the solver status for a diagnostic subset, not a candidate."""
        rows, lows, highs, upper = _constraints(goal, floors, capacity=False)
        result = milp(
            c=np.zeros(len(goal)), integrality=np.ones(len(goal), dtype=int),
            constraints=LinearConstraint(np.asarray(rows), cast(Any, np.asarray(lows)),
                                         cast(Any, np.asarray(highs))),
            bounds=Bounds(cast(Any, np.zeros(len(goal))), cast(Any, np.asarray(upper))),
        )
        return result.status

    active = dict(goal.floors)
    initial = status(active)
    if initial == 0:
        return {"status": "feasible", "constraints": []}
    if initial != 2:
        return {"status": "unresolved", "constraints": []}
    for dimension in sorted(active):
        trial = {name: value for name, value in active.items() if name != dimension}
        outcome = status(trial)
        if outcome == 2:
            active = trial
        elif outcome != 0:
            return {"status": "unresolved", "constraints": []}
    return {"status": "infeasible", "constraints": (
        [f"quality:{name}" for name in sorted(active)] or ["admission_or_capability"])}


def choose_model(goal: Goal, floors=None) -> str | None:
    """``choose`` as the model name, which is what the callers route by."""
    index = choose(goal, floors)
    return None if index is None else goal.names[index]


def _pool_rows(goals: dict, pairs: list):
    """Rows shared by every relaxation of the pool program."""
    rows: list[list[float]] = []
    lows: list[float] = []
    highs: list[float] = []

    def constrain(values, low=float("-inf"), high=float("inf")):
        """Append one coefficient row and its inclusive lower and upper bounds."""
        rows.append(list(values))
        lows.append(low)
        highs.append(high)

    for role in goals:
        constrain(
            [1.0 if pair[0] == role else 0.0 for pair in pairs], 1.0, 1.0
        )
    return rows, lows, highs, constrain


def choose_pool(goals: dict, volumes: dict | None = None,
                reserve: tuple[str, set] | None = None,
                detail: bool = False, relaxed: list | None = None,
                pins: dict | None = None,
                families: dict | None = None) -> dict | None:
    """Every role at once, minimising the pool's total expected spend.

        minimise   sum_{r,c} calls[r] * expected USD[r, c] * x[r, c]
        s.t.       one candidate per role
                   a model holds only one role
                   every role's quality vector
                   every role's capacity floor
                   the exploration slot is filled from unmeasured candidates

    ``calls[r]`` is the number of requests the role's incumbent actually served,
    so the weight is evidence rather than a parameter; a role with no log
    evidence competes as one run, the smallest non-zero volume. Distinctness is a
    constraint of this program instead of a model removed from the next role's
    list, which is what lets the solver give the cheap model to the role that
    will pay for it the most times.

    A candidate is a **rung**, not a model: ``Goal.names`` may repeat a model once
    per measured effort, so the effort is chosen by the program too. A model
    still holds one role, which the distinctness rows enforce by grouping the
    candidates that share a name.

    Infeasibility is settled in a fixed, reported order: the capacity floors are
    dropped first, then distinctness from the weakest role pair outwards. Anything
    dropped is appended to ``relaxed`` so the caller can publish which constraint
    the roster could not satisfy. With ``detail`` the return maps a role to the
    winning candidate index rather than to its name.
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
    volume = {
        role: float((volumes or {}).get(role) or 0.0) or 1.0 for role in goals
    }
    cost = np.asarray(
        [
            volume[role] * goals[role].objective()[index]
            for role, index in pairs
        ],
        dtype=float,
    )
    # Provider risk per candidate rung: 0 means a weak provider (thin abuse
    # monitoring or a hard usage cap such as a 5-hour quota), 1 means strong.
    # Missing reads strong (1.0) so an unmeasured provider is never punished.
    risk = np.asarray([
        0.0 if goals[role].risk[index] is None
        else (1.0 - float(goals[role].risk[index]))
        for role, index in pairs
    ], dtype=float)
    upper = [0.0 if goals[role].banned[index] else 1.0 for role, index in pairs]
    integrality = np.ones(len(pairs), dtype=int)
    # A measured zero success rate prices the rung's expected cost per answered
    # request at infinity: the rung never answers and cannot be selected. Bound
    # it to zero and keep a finite coefficient so the solver reads a defined,
    # finite program instead of raising on an infinite objective cell -- the
    # same guard ``choose`` applies to a single role's program. A role whose
    # every rung never answers is then simply infeasible (its one-candidate row
    # cannot be met) and reports ``None``. NaN is a genuine data error and
    # still fails below.
    infinite = np.isinf(cost)
    if infinite.any():
        upper = [0.0 if flag else value for flag, value in zip(infinite, upper)]
        cost = np.where(infinite, 0.0, cost)
    if np.isnan(cost).any():
        raise ValueError("cost must be finite: a NaN coefficient is a data error")

    rows, lows, highs, constrain = _pool_rows(goals, pairs)

    # Every floor is a row of its own, per role and per construct.
    for role, goal in goals.items():
        for name, floor in (goal.floors or {}).items():
            index_column = goal.dims.get(name)
            if index_column is None:
                continue
            row = [0.0] * len(pairs)
            for position, (owner, index) in enumerate(pairs):
                if owner == role:
                    row[position] = index_column[index]
            constrain(row, low=float(floor))
    capacity_rows = []
    for role, goal in goals.items():
        for name, need in (goal.need or {}).items():
            column = goal.column(name)
            if not any(column):
                continue
            row = [0.0] * len(pairs)
            for position, (owner, index) in enumerate(pairs):
                if owner == role:
                    row[position] = column[index]
            capacity_rows.append((
                len(rows), role, name,
                float((goal.evidence or {}).get(name) or 0.0),
            ))
            constrain(row, low=float(need))

    # One row per tool-required role: the selected rung's verified tool bit
    # must be 1. Money stays the objective.
    for role, goal in goals.items():
        for required, column in (
            (goal.require_tools, goal.tools),
            (goal.require_reasoning, goal.reasoning),
        ):
            if not required:
                continue
            row = [0.0] * len(pairs)
            for position, (owner, index) in enumerate(pairs):
                if owner == role:
                    row[position] = column[index]
            constrain(row, low=1.0)

    # A model holds one role. The rows are written per *pair* of roles and
    # grouped by how important that separation is, so an infeasible roster can
    # give up its weakest separation instead of all of them at once: a thin
    # roster keeps premium and primary apart for as long as it can.
    priority = {"premium": 0, "primary": 1, "runner_up": 2, "budget": 3}
    holders: dict[str, dict[str, list[int]]] = {}
    for position, (role, index) in enumerate(pairs):
        model = goals[role].names[index]
        family = (families or {}).get(model, model)
        by_role = holders.setdefault(family, {})
        by_role.setdefault(role, []).append(position)
    distinct_rows: dict[int, set[int]] = {}
    for by_role in holders.values():
        roles_here = sorted(by_role, key=lambda role: priority.get(role, len(priority)))
        for left in range(len(roles_here)):
            for right in range(left + 1, len(roles_here)):
                row = [0.0] * len(pairs)
                for position in by_role[roles_here[left]] + by_role[roles_here[right]]:
                    row[position] = 1.0
                rank = priority.get(roles_here[right], len(priority))
                distinct_rows.setdefault(rank, set()).add(len(rows))
                constrain(row, high=1.0)

    # Dominance is not a row here. Two candidates of *different* models are not
    # interchangeable: the stronger one may be needed by another role, so
    # forbidding the pair would forbid a correct assignment. Dominance is
    # enforced where a single choice is made over interchangeable rungs -- the
    # per-model rung in ``assign`` -- not across roles.

    if reserve:
        role, names = reserve
        positions = [
            position
            for position, (owner, index) in enumerate(pairs)
            if owner == role and goals[role].names[index] in names
        ]
        if positions:
            row = [0.0] * len(pairs)
            for position in positions:
                row[position] = 1.0
            constrain(row, 1.0, 1.0)

    def solve(active_rows, active_lows, active_highs,
              objective: np.ndarray | None = None):
        """Solve the active MILP constraints with the given objective."""
        result = milp(
            c=objective if objective is not None else cost,
            constraints=LinearConstraint(
                np.array(active_rows),
                cast(Any, np.asarray(active_lows, dtype=float)),
                cast(Any, np.asarray(active_highs, dtype=float)),
            ),
            integrality=integrality,
            bounds=Bounds(
                cast(Any, np.zeros(len(pairs), dtype=float).tolist()),
                cast(Any, np.asarray(upper, dtype=float).tolist()),
            ),
        )
        return result if result.success else None

    def without(drop):
        """Copy the constraint matrix and bounds while omitting the requested row indices."""
        keep = [index for index in range(len(rows)) if index not in drop]
        return (
            [rows[index] for index in keep],
            [lows[index] for index in keep],
            [highs[index] for index in keep],
        )

    dropped = set()
    attempted = []
    result = solve(rows, lows, highs)
    # A capacity floor is the rate the incumbent already served, and how much
    # that reading can be trusted is measured too: the turns behind it. When the
    # pool cannot meet every floor, the least-supported one is given up first and
    # named, instead of dropping every capacity row at once and hiding which
    # role lost its guarantee.
    if result is None and capacity_rows:
        for row_index, role, name, _ in sorted(
            capacity_rows, key=lambda item: (item[3], item[1], item[2])
        ):
            dropped.add(row_index)
            attempted.append(f"capacity:{role}:{name}")
            result = solve(*without(dropped))
            if result is not None:
                break
    # Distinctness is given up from the weakest separation to the strongest: a
    # thin roster keeps premium and primary apart for as long as it can, and the
    # role that had to share a model is named in the report.
    for rank in sorted(distinct_rows, reverse=True):
        if result is not None:
            break
        dropped |= distinct_rows[rank]
        result = solve(*without(dropped))
        attempted.append(f"distinctness:{ROLES.get(rank, rank)}")
    if result is None:
        return None
    # The capacity order gives up the least-supported floor first, but a
    # floor dropped on the way to feasibility may not have been in the
    # way: when the met floor is thinner than the unmet one, both were
    # dropped and both reported, though only the unmet one had to go.
    # Re-admit every dropped capacity row that the final feasible set
    # can still honour, best-supported first, so the report names only
    # the guarantees actually given up.
    for row_index, role, name, _ in sorted(
        capacity_rows, key=lambda item: (item[3], item[1], item[2]),
        reverse=True,
    ):
        if row_index not in dropped:
            continue
        trial = solve(*without(dropped - {row_index}))
        if trial is not None:
            dropped.discard(row_index)
            attempted.remove(f"capacity:{role}:{name}")
            result = trial
    if relaxed is not None:
        relaxed.extend(attempted)

    # Optimise risk only after the final feasible constraint set is known. The
    # cost optimum belongs to that set, including any reported relaxations, and
    # must stay fixed for both the risk pass and the incumbent-pin passes.
    cost_optimum = float(result.fun)
    if np.any(risk > 0):
        risk_rows, risk_lows, risk_highs = without(dropped)
        risk_rows.append([float(value) for value in cost])
        risk_lows.append(float("-inf"))
        risk_highs.append(cost_optimum + 1e-9)
        result = solve(risk_rows, risk_lows, risk_highs, objective=risk)
        if result is None:
            return None

    # Incumbency is a tie-break *inside* the optimal set, not a filter on the
    # candidate list. The pinned solve adds ``cost <= optimum`` and one equality
    # per role that keeps it with its incumbent, so an incumbent survives only
    # when it is part of a minimum-cost assignment; a cheaper pool wins. Applied
    # as a pre-filter instead, incumbency shrinks a role's candidate list before
    # the program runs, which can leave two roles no choice but to share a model.
    final_rows, final_lows, final_highs = without(dropped)
    if pins:
        base = without(dropped)
        pinned_rows = [list(row) for row in base[0]]
        pinned_lows = list(base[1])
        pinned_highs = list(base[2])
        pinned_rows.append([float(value) for value in cost])
        pinned_lows.append(float("-inf"))
        pinned_highs.append(cost_optimum + 1e-9)
        for role, name in pins.items():
            if role not in goals or not isinstance(name, str):
                continue
            goal = goals[role]
            positions = [
                position
                for position, (owner, index) in enumerate(pairs)
                if owner == role and goal.names[index] == name
            ]
            if not positions:
                continue
            row = [0.0] * len(pairs)
            for position in positions:
                row[position] = 1.0
            trial = solve(
                pinned_rows + [row], pinned_lows + [1.0], pinned_highs + [1.0],
                # A surviving incumbent is a tie-break, so it is honoured even
                # against the provider-risk pass: the pin keeps its role when
                # it belongs to a minimum-cost assignment, whatever the risk
                # tie-break would otherwise have picked.
                objective=risk,
            )
            if trial is None:
                # This incumbent is not part of any assignment at this cost, so
                # it loses its role. The pin is not retried; the next role's pin
                # is tested against the same optimum.
                continue
            result = trial
            pinned_rows = pinned_rows + [row]
            pinned_lows = pinned_lows + [1.0]
            pinned_highs = pinned_highs + [1.0]
        final_rows, final_lows, final_highs = pinned_rows, pinned_lows, pinned_highs

    # Lexicographic effort stage: money is fixed at its optimum (a row, not
    # an epsilon), then the pool buys the least reasoning that still clears
    # every floor. Without it, equal-priced rungs -- the normal case while
    # the effort multiplier is unmeasured -- resolve to whichever rung the
    # solver happens to return, and the live pool published max for
    # every role and tier.
    effort_cost = np.asarray(
        [
            volume[role] * float(goals[role].efforts[index] or 0.0)
            for role, index in pairs
        ],
        dtype=float,
    )
    if effort_cost.any():
        rows_at_optimum = [list(row) for row in final_rows]
        lows_at_optimum = list(final_lows)
        highs_at_optimum = list(final_highs)
        if not pins:
            rows_at_optimum.append([float(value) for value in cost])
            lows_at_optimum.append(float("-inf"))
            highs_at_optimum.append(cost_optimum + 1e-9)
        if np.any(risk > 0):
            rows_at_optimum.append([float(value) for value in risk])
            lows_at_optimum.append(float("-inf"))
            highs_at_optimum.append(float(risk @ result.x) + 1e-9)
        trial = solve(
            rows_at_optimum, lows_at_optimum, highs_at_optimum,
            objective=effort_cost,
        )
        if trial is not None:
            result = trial

    # Performance stage: cost, risk, incumbency and effort are fixed at
    # their optima above; inside that set the pool buys the strongest
    # measured vector, one construct at a time so no coordinate is
    # traded against another. Without this stage performance entered
    # only as a floor and the solver returned an arbitrary member of
    # the minimum-cost set, which is not maximising performance
    # (ADR 0034). Effort stays ahead of performance: a stronger rung
    # bought with more reasoning at the same measured price is the
    # over-reasoning ADR 0027 bans, not a performance win.
    dimensions = sorted({
        name for goal in goals.values() for name in (goal.dims or {})
    })
    perf_rows = [list(row) for row in final_rows]
    perf_lows = list(final_lows); perf_highs = list(final_highs)
    if not pins:
        perf_rows.append([float(value) for value in cost])
        perf_lows.append(float("-inf")); perf_highs.append(cost_optimum + 1e-9)
    if np.any(risk > 0):
        perf_rows.append([float(value) for value in risk])
        perf_lows.append(float("-inf"))
        perf_highs.append(float(risk @ result.x) + 1e-9)
    if effort_cost.any():
        perf_rows.append([float(value) for value in effort_cost])
        perf_lows.append(float("-inf"))
        perf_highs.append(float(effort_cost @ result.x) + 1e-9)
    for dimension in dimensions:
        column = np.asarray([
            -float(goals[role].dims.get(dimension, [0.0] * len(goals[role]))[index])
            if dimension in (goals[role].dims or {}) else 0.0
            for role, index in pairs
        ], dtype=float)
        if not np.any(column):
            continue
        trial = solve(perf_rows, perf_lows, perf_highs, objective=column)
        if trial is None:
            break
        result = trial
        optimum = float(column @ result.x)
        perf_rows.append([float(value) for value in column])
        perf_lows.append(float("-inf")); perf_highs.append(optimum + 1e-9)

    picked = {}
    for position, (role, index) in enumerate(pairs):
        if result.x[position] > 0.5:
            picked[role] = index if detail else goals[role].names[index]
    return picked if len(picked) == len(goals) else None




@dataclass
class Rung:
    """One candidate column of the membership relaxation: a model at one effort.

    ``scores`` holds the measured coordinates; ``cost`` is the run USD;
    ``capacity`` is the proven (rpm, tpm) of the model's live deployments;
    ``banned`` names the safety rule that fixes the column at zero (contract,
    availability_zero, unsupported_effort, missing_measure). A banned column is
    never relaxed.
    """

    model: str
    effort: str
    scores: dict
    cost: float = 0.0
    capacity: tuple = (0.0, 0.0)
    banned: str | None = None


def relax_membership(rungs: list[Rung], floor: dict, slack: dict | None = None,
                     ceiling: dict | None = None, want: int = 1,
                     scale: dict | None = None, fixed=(),
                     limit: dict | None = None) -> dict:
    """Smallest reported relaxation that gives a tier ``want`` members.

    The tier's membership is one elastic MILP over binary rung columns
    ``y[r]`` with non-negative slack per constraint::

        sum_{r in m} y[r] <= 1                       one rung per model
        s[d] >= (floor[d] - slack[d] - score[r, d]) * y[r]   elastic floor
        t[d] >= (score[r, d] - ceiling[d]) * y[r]            elastic ceiling
        sum_r y[r] >= want
        y[r] = 0                                     banned (safety) columns
        y[r] = 1                                     ``fixed`` (model, effort):
                                                     a member the unrelaxed
                                                     program admitted keeps its
                                                     rung, so a relaxed floor
                                                     never moves it to a
                                                     cheaper, weaker rung

    and a lexicographic objective, each stage fixed before the next. The
    pool exists to minimise cost and maximise performance (ADR 0034): the
    floor and its ``limit`` are the performance constraint -- a member may
    relax towards the tier beneath, never below it -- and inside that
    constraint money decides first, performance second. Minimising slack
    first bought the strongest members at any price: on 2026-12-30 a
    scarcity multiplier of 116.78 still published a $1.20/run model beside
    a $0.30/run model in the code tiers, because slack was minimised
    before money was ever compared and the multiplier was a common factor
    across every model on the same subscription window.

        1. minimise money + sum_d lambda[d] * s[d]
                                             cost and performance in one
                                             unit: lambda[d] is the dearest
                                             admissible rung average price
                                             per score point on d (divided
                                             by the number of coordinates,
                                             which one run buys jointly),
                                             so a slack point is charged
                                             what the roster itself pays
                                             for a point, scarcity included
        2. minimise sum_r cost[r] * y[r]     then cheapest sufficient
        3. minimise sum_d s[d] / scale[d]    then strongest members
        4. minimise sum_d t[d] / scale[d]    then the narrowest cell
        5. maximise sum_r y[r] * (1 + capacity share)   proven RPM/TPM
                                             breaks the remaining tie
        6. minimise sum_r position[r] * y[r] a unique, deterministic optimum

    Pure money first would collapse a complex tier onto the weakest
    members its relaxation limit admits; pure slack first bought the
    strongest at any price. The scalarised first stage is the
    bi-objective program: a dearer member must buy slack reduction
    worth more, at the roster own price per point, than its extra
    scarcity-adjusted run cost.

    The report carries the objective values and a Pareto improvement
    optimum (``pareto_improvement``): a second program that searches for
    a membership no dearer and no weaker in every coordinate and better
    in one. Improvement zero is the optimality proof; a positive
    improvement names the dominating membership the solver missed.

    ``scale`` is the measured resolution per coordinate, so a slack is counted
    in resolvable steps rather than raw points; a coordinate with no
    resolution counts in points. ``limit`` bounds a floor's slack
    (``s[d] <= limit[d]``): the caller derives it from the next-lower anchor,
    so a relaxed tier never admits a model weaker than the tier beneath it.
    ``want`` is lowered to the number of models with an admissible column and
    the shortfall is reported as unrelaxable, naming every safety rule that
    removed a candidate. Never raises for an infeasible instance: the report
    is the answer.
    """
    solver = _solver()
    scale = scale or {}
    slack = slack or {}
    ceiling = ceiling or {}
    limit = limit or {}
    columns = sorted(range(len(rungs)), key=lambda i: (rungs[i].model, rungs[i].effort))
    ordered = [rungs[i] for i in columns]
    upper: list[float] = []
    banned: dict[str, set] = {}
    pinned = {(model, effort) for model, effort in fixed or ()}
    pinned_banned: dict[str, list[str]] = {}
    for rung in ordered:
        reason = rung.banned
        if reason is None and any(d not in rung.scores for d in floor):
            reason = "missing_measure"
        if reason is None:
            # A column whose shortfall exceeds the floor's slack limit can
            # never be chosen: it would be weaker than the tier beneath.
            for dimension in sorted(limit):
                if dimension not in floor:
                    continue
                bound = float(floor[dimension]) - float(slack.get(dimension, 0.0))
                if bound - float(rung.scores[dimension]) > float(limit[dimension]) + 1e-12:
                    reason = f"floor_limit:{dimension}"
                    break
        upper.append(0.0 if reason else 1.0)
        if reason:
            banned.setdefault(rung.model, set()).add(reason)
            if (rung.model, rung.effort) in pinned:
                pinned_banned.setdefault(rung.model, []).append(reason)
    admissible_models = sorted({
        rung.model for rung, bound in zip(ordered, upper) if bound
    })
    excluded = {
        model: sorted(reasons) for model, reasons in sorted(banned.items())
        if model not in admissible_models
    }
    target = min(max(int(want), 0), len(admissible_models))
    unrelaxable: list[dict] = [] if target >= want else [{
        "constraint": "min_members",
        "short_by": int(want) - target,
        "reasons": sorted({
            reason for reasons in banned.values() for reason in reasons
        }) or ["no_candidate"],
        "excluded": excluded,
    }]
    if pinned_banned:
        # A fixed member that a floor_limit or hard quality ban pins at zero
        # is reported explicitly: the strict program admitted it, the
        # relaxation then removed it, and nothing replaced it. It is never
        # silently dropped from the widened tier.
        unrelaxable.append({
            "constraint": "fixed_ban",
            "short_by": 0,
            "reasons": sorted({reason for reasons in pinned_banned.values()
                               for reason in reasons}),
            "excluded": pinned_banned,
        })
    report = {
        "want": int(want),
        "target": target,
        "members": [],
        "relaxations": [],
        "unrelaxable": unrelaxable,
        "status": "feasible",
    }
    if not target:
        report["status"] = "unrelaxable" if want else "feasible"
        return report
    if solver is None:
        report["status"] = "unresolved"
        return report
    milp, Bounds, LinearConstraint = solver
    import numpy as np

    floor_dims = sorted(floor)
    ceil_dims = sorted(ceiling)
    size = len(ordered)
    offset_s = size
    offset_t = size + len(floor_dims)
    width = offset_t + len(ceil_dims)

    def constrain(values, low=-np.inf, high=np.inf):
        """Append one row of the elastic program."""
        rows.append(list(values))
        lows.append(low)
        highs.append(high)

    rows: list[list[float]] = []
    lows: list[float] = []
    highs: list[float] = []
    # One rung per model: a model may not take two effort rungs at once.
    for model in sorted(set(admissible_models) | set(banned)):
        row = [0.0] * width
        for position, rung in enumerate(ordered):
            if rung.model == model:
                row[position] = 1.0
        constrain(row, high=1.0)
    # Elastic floor: the chosen rung's score may fall below the floor by s[d].
    for slot, dimension in enumerate(floor_dims):
        bound = float(floor[dimension]) - float(slack.get(dimension, 0.0))
        for position, rung in enumerate(ordered):
            if not upper[position]:
                continue
            gap = bound - float(rung.scores.get(dimension, 0.0))
            if gap <= 0:
                continue
            row = [0.0] * width
            row[offset_s + slot] = 1.0
            row[position] = -gap
            constrain(row, low=0.0)
    # Elastic ceiling: the chosen rung's score may exceed the cell top by t[d].
    for slot, dimension in enumerate(ceil_dims):
        for position, rung in enumerate(ordered):
            if not upper[position] or dimension not in rung.scores:
                continue
            excess = float(rung.scores[dimension]) - float(ceiling[dimension])
            if excess <= 0:
                continue
            row = [0.0] * width
            row[offset_t + slot] = 1.0
            row[position] = -excess
            constrain(row, low=0.0)
    # At least ``target`` members: the tier needs a fallback list.
    count = [1.0] * size + [0.0] * (width - size)
    constrain(count, low=float(target))

    def weight(dimension):
        """Slack is counted in measured resolution steps."""
        step = float(scale.get(dimension) or 0.0)
        return 1.0 / step if step > 0 else 1.0

    floor_cost = [0.0] * width
    for slot, dimension in enumerate(floor_dims):
        floor_cost[offset_s + slot] = weight(dimension)
    ceil_cost = [0.0] * width
    for slot, dimension in enumerate(ceil_dims):
        ceil_cost[offset_t + slot] = weight(dimension)
    rpm_peak = max((rung.capacity[0] for rung in ordered), default=0.0) or 1.0
    tpm_peak = max((rung.capacity[1] for rung in ordered), default=0.0) or 1.0
    capacity = [
        -(1.0 + 0.5 * (rung.capacity[0] / rpm_peak + rung.capacity[1] / tpm_peak))
        for rung in ordered
    ] + [0.0] * (width - size)
    money = [float(rung.cost) for rung in ordered] + [0.0] * (width - size)
    # lambda[d]: dearest admissible average price per score point.
    # Cost already carries quota scarcity, so a draining window raises
    # both sides of the tradeoff and the relative list cost decides.
    point_price = {}
    for dimension in floor_dims:
        ratios = [
            float(rung.cost) / float(rung.scores[dimension])
            for position, rung in enumerate(ordered)
            if upper[position] and float(rung.scores.get(dimension) or 0.0) > 0
        ]
        point_price[dimension] = (
            max(ratios) / max(1, len(floor_dims)) if ratios else 0.0)
    scalarised = list(money)
    for slot, dimension in enumerate(floor_dims):
        scalarised[offset_s + slot] = point_price[dimension]
    position = [float(index) for index in range(size)] + [0.0] * (width - size)
    integrality = np.asarray([1] * size + [0] * (width - size), dtype=int)
    pinned = {(model, effort) for model, effort in fixed or ()}
    lower = [
        1.0 if bound and (rung.model, rung.effort) in pinned else 0.0
        for rung, bound in zip(ordered, upper)
    ]
    bounds = Bounds(
        np.asarray(lower + [0.0] * (width - size), dtype=float),
        np.asarray(upper + [np.inf] * (width - size), dtype=float),
    )
    solution = None
    # A dimension with no relaxation limit states no bound the caller
    # accepts, so its slack is minimised before any cost tradeoff:
    # trading unbounded slack for money would publish a member far
    # below the floor the tier exists to buy. Live callers always pass
    # a limit (the tier beneath); inside it the scalarised program
    # decides.
    unlimited = [d for d in floor_dims if d not in limit]
    objectives = []
    if unlimited:
        guard = [0.0] * width
        for slot, dimension in enumerate(floor_dims):
            if dimension in unlimited:
                guard[offset_s + slot] = weight(dimension)
        objectives.append(guard)
    objectives += [scalarised, money, floor_cost, ceil_cost, capacity, position]
    for objective in objectives:
        result = milp(
            c=np.asarray(objective, dtype=float),
            constraints=LinearConstraint(
                np.asarray(rows, dtype=float),
                cast(Any, np.asarray(lows, dtype=float)),
                cast(Any, np.asarray(highs, dtype=float)),
            ),
            integrality=integrality, bounds=bounds,
        )
        if not result.success or result.x is None:
            report["status"] = "unresolved"
            return report
        solution = result.x
        optimum = float(np.dot(objective, solution))
        # Fix the stage optimum with a tolerance scaled to its magnitude, so
        # the next stage cannot trade it away.
        tolerance = 1e-7 * max(1.0, abs(optimum))
        constrain(objective, high=optimum + tolerance)
    assert solution is not None
    report["members"] = [
        (rung.model, rung.effort)
        for index, rung in enumerate(ordered) if solution[index] > 0.5
    ]
    chosen = [rung for index, rung in enumerate(ordered) if solution[index] > 0.5]
    # The reported amount is the exact slack the admitted members need, not the
    # solver's slack variable, which may sit anywhere inside a fixed tolerance.
    for dimension in floor_dims:
        bound = float(floor[dimension]) - float(slack.get(dimension, 0.0))
        amount = max(
            [bound - float(rung.scores[dimension]) for rung in chosen] + [0.0]
        )
        if amount > 0:
            report["relaxations"].append({
                "constraint": f"floor:{dimension}", "amount": round(amount, 6),
                "reason": f"fewer than {target} models clear the floor",
            })
    for dimension in ceil_dims:
        amount = max(
            [float(rung.scores[dimension]) - float(ceiling[dimension])
             for rung in chosen if dimension in rung.scores] + [0.0]
        )
        if amount > 0:
            report["relaxations"].append({
                "constraint": f"ceiling:{dimension}", "amount": round(amount, 6),
                "reason": f"fewer than {target} models fit inside the score cell",
            })
    report["objective"] = {
        "scalarised": round(
            sum(float(rung.cost) for rung in chosen) + sum(
                point_price[d] * max(
                    [float(floor[d]) - float(slack.get(d, 0.0))
                     - float(rung.scores[d]) for rung in chosen] + [0.0])
                for d in floor_dims), 10),
        "point_price": {d: round(point_price[d], 10) for d in floor_dims},
        "unlimited_slack_steps": round(sum(
            max([float(floor[d]) - float(slack.get(d, 0.0))
                 - float(rung.scores[d]) for rung in chosen] + [0.0])
            * weight(d) for d in floor_dims if d not in limit), 10),
        "money": round(sum(float(rung.cost) for rung in chosen), 10),
        "floor_slack_steps": round(sum(
            max([float(floor[d]) - float(slack.get(d, 0.0))
                 - float(rung.scores[d]) for rung in chosen] + [0.0])
            * weight(d) for d in floor_dims), 10),
        "ceiling_slack_steps": round(sum(
            max([float(rung.scores[d]) - float(ceiling[d])
                 for rung in chosen if d in rung.scores] + [0.0])
            * weight(d) for d in ceil_dims), 10),
        "members": len(chosen),
    }
    report["pareto"] = pareto_improvement(
        rungs, report["members"], floor, slack=slack, ceiling=ceiling,
        want=want, scale=scale, fixed=fixed, limit=limit,
    )
    report["status"] = membership_status(report)
    return report


def pareto_improvement(rungs: list[Rung], chosen, floor: dict,
                       slack: dict | None = None, ceiling: dict | None = None,
                       want: int = 1, scale: dict | None = None,
                       fixed=(), limit: dict | None = None) -> dict:
    """Largest Pareto improvement over ``chosen``, as one MILP.

    Dominance is not checked by comparing pairs after the fact; it is the
    optimum of an improvement program over the same model-by-effort
    binaries ``y[r]`` and the same safety rows as ``relax_membership``::

        maximise   (money0 - money) / max(money0, eps)
                   + (floor_slack0 - sum_d s[d] / scale[d])
                   + (ceiling_slack0 - sum_d t[d] / scale[d])
        s.t.       money <= money0
                   sum_d s[d] / scale[d] <= floor_slack0
                   sum_d t[d] / scale[d] <= ceiling_slack0
                   one rung per model, sum y = |chosen|, fixed pinned
                   s[d] >= (floor[d] - slack[d] - score[r, d]) * y[r]
                   t[d] >= (score[r, d] - ceiling[d]) * y[r]
                   y[r] = 0 for banned / unmeasured / floor-limit columns

    ``money0`` and the slacks are the chosen memberships objective
    values. An optimum of zero proves no admissible membership is no
    dearer and no weaker in every coordinate and better in one: the
    chosen combination is Pareto-optimal for (cost, performance). A
    positive optimum is a dominating membership, returned by name, and
    the chosen solution is wrong by exactly that improvement.
    """
    slack = slack or {}
    ceiling = ceiling or {}
    scale = scale or {}
    limit = limit or {}
    by_key = {(rung.model, rung.effort): rung for rung in rungs}
    picked = [by_key[key] for key in chosen if key in by_key]
    if not picked or len(picked) != len(list(chosen)):
        return {"improvement": None, "dominating": None, "members": []}

    def weight(dimension):
        step = float(scale.get(dimension) or 0.0)
        return 1.0 / step if step > 0 else 1.0

    def values(members):
        money = sum(float(rung.cost) for rung in members)
        floor_steps = sum(
            max([float(floor[d]) - float(slack.get(d, 0.0))
                 - float(rung.scores[d]) for rung in members] + [0.0])
            * weight(d) for d in floor)
        ceil_steps = sum(
            max([float(rung.scores[d]) - float(ceiling[d])
                 for rung in members if d in rung.scores] + [0.0])
            * weight(d) for d in ceiling)
        return money, floor_steps, ceil_steps

    money0, floor0, ceil0 = values(picked)
    solver = _solver()
    if solver is None:
        return {"improvement": None, "dominating": None, "members": []}
    milp, Bounds, LinearConstraint = solver
    import numpy as np

    ordered = sorted(rungs, key=lambda rung: (rung.model, rung.effort))
    upper = []
    for rung in ordered:
        reason = rung.banned
        if reason is None and any(d not in rung.scores for d in floor):
            reason = "missing_measure"
        if reason is None:
            for dimension in sorted(limit):
                if dimension not in floor:
                    continue
                bound = float(floor[dimension]) - float(slack.get(dimension, 0.0))
                if bound - float(rung.scores[dimension]) > float(limit[dimension]) + 1e-12:
                    reason = "floor_limit"
                    break
        upper.append(0.0 if reason else 1.0)
    floor_dims = sorted(floor)
    ceil_dims = sorted(ceiling)
    size = len(ordered)
    offset_s = size
    offset_t = size + len(floor_dims)
    width = offset_t + len(ceil_dims)
    rows, lows, highs = [], [], []

    def constrain(values_row, low=-np.inf, high=np.inf):
        rows.append(list(values_row)); lows.append(low); highs.append(high)

    for model in sorted({rung.model for rung in ordered}):
        row = [0.0] * width
        for position, rung in enumerate(ordered):
            if rung.model == model:
                row[position] = 1.0
        constrain(row, high=1.0)
    for slot, dimension in enumerate(floor_dims):
        bound = float(floor[dimension]) - float(slack.get(dimension, 0.0))
        for position, rung in enumerate(ordered):
            if not upper[position]:
                continue
            gap = bound - float(rung.scores.get(dimension, 0.0))
            if gap <= 0:
                continue
            row = [0.0] * width
            row[offset_s + slot] = 1.0
            row[position] = -gap
            constrain(row, low=0.0)
    for slot, dimension in enumerate(ceil_dims):
        for position, rung in enumerate(ordered):
            if not upper[position] or dimension not in rung.scores:
                continue
            excess = float(rung.scores[dimension]) - float(ceiling[dimension])
            if excess <= 0:
                continue
            row = [0.0] * width
            row[offset_t + slot] = 1.0
            row[position] = -excess
            constrain(row, low=0.0)
    count = [1.0] * size + [0.0] * (width - size)
    constrain(count, low=float(len(picked)), high=float(len(picked)))
    money_row = [float(rung.cost) for rung in ordered] + [0.0] * (width - size)
    constrain(money_row, high=money0 + 1e-9)
    floor_row = [0.0] * width
    for slot, dimension in enumerate(floor_dims):
        floor_row[offset_s + slot] = weight(dimension)
    constrain(floor_row, high=floor0 + 1e-9)
    ceil_row = [0.0] * width
    for slot, dimension in enumerate(ceil_dims):
        ceil_row[offset_t + slot] = weight(dimension)
    constrain(ceil_row, high=ceil0 + 1e-9)
    pinned = {(model, effort) for model, effort in fixed or ()}
    lower = [
        1.0 if bound and (rung.model, rung.effort) in pinned else 0.0
        for rung, bound in zip(ordered, upper)
    ]
    money_scale = money0 if money0 > 0 else 1.0
    objective = [float(rung.cost) / money_scale for rung in ordered]
    objective += [weight(d) for d in floor_dims]
    objective += [weight(d) for d in ceil_dims]
    result = milp(
        c=np.asarray(objective, dtype=float),
        constraints=LinearConstraint(
            np.asarray(rows, dtype=float),
            cast(Any, np.asarray(lows, dtype=float)),
            cast(Any, np.asarray(highs, dtype=float)),
        ),
        integrality=np.asarray([1] * size + [0] * (width - size), dtype=int),
        bounds=Bounds(
            np.asarray(lower + [0.0] * (width - size), dtype=float),
            np.asarray(upper + [np.inf] * (width - size), dtype=float),
        ),
    )
    if not result.success or result.x is None:
        return {"improvement": None, "dominating": None, "members": []}
    members = [
        (rung.model, rung.effort)
        for index, rung in enumerate(ordered) if result.x[index] > 0.5
    ]
    money, floor_steps, ceil_steps = values([by_key[key] for key in members])
    improvement = (
        (money0 - money) / money_scale
        + (floor0 - floor_steps) + (ceil0 - ceil_steps)
    )
    if improvement < 0 and improvement > -1e-7:
        improvement = 0.0
    return {
        "improvement": round(float(improvement), 10),
        "dominating": bool(improvement > 1e-6),
        "members": members if improvement > 1e-6 else [],
        "money": round(money, 10),
        "floor_slack_steps": round(floor_steps, 10),
        "ceiling_slack_steps": round(ceil_steps, 10),
    }


def membership_status(report: dict) -> str:
    """A denied pin is a diagnostic, not necessarily a missing member."""
    if report["target"] < report["want"]:
        return "relaxed_short" if report["relaxations"] else "unrelaxable"
    return "relaxed" if report["relaxations"] else "feasible"
