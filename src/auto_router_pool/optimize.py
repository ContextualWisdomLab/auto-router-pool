"""The pool as one mixed-integer linear program, with money as its only objective.

There is exactly one quantity the pool minimises, and it has one unit:

    minimise   sum over roles of calls[role] * expected USD per answered request

    expected USD[r, c] = (input USD[r, c] + reasoning USD[r, c] + visible output USD[r, c])
                         / success_rate[c]

A dollar is a dollar: the three bills are summed because they are the same unit,
and dividing by the measured success rate is how a retried request is charged.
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
                     "in_tokens", "out_tokens"):
            values = [float(value) for value in getattr(self, name)]
            if len(values) < size:
                values.extend([0.0] * (size - len(values)))
            setattr(self, name, values[:size])
        success = [float(value) if value else 1.0 for value in self.success]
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
        risk, risk_missing = self._optional(self.risk)
        # A missing risk reading is not a measured weak provider: keep it as
        # None so choose_pool scores it strong (penalty 0.0) instead of
        # padding it to 0.0, which would read as weak and lose every tie.
        self.risk = [
            None if missed else value for value, missed in zip(risk, risk_missing)
        ]
        # Keep the candidate positions that are missing, not a collapsed set of
        # booleans: set() keeps only True/False and loses which candidates
        # had no reading.
        self.risk_missing = {i for i, missed in enumerate(risk_missing) if missed}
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

    def expected(self) -> list[float]:
        """USD per answered request: run bill divided by measured success rate."""
        return [
            self.run_usd()[index] / self.success[index]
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
    if not any(upper):
        return None
    primary = np.asarray(goal.expected(), dtype=float)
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
            volume[role] * goals[role].expected()[index]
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
    result = solve(rows, lows, highs)
    # The cheapest expected USD stays the pool's optimum even when the risk
    # tie-break runs after it: the pins below cap *cost*, so they must read the
    # cost optimum, not the tie-break's own objective value.
    cost_optimum = float(result.fun) if result is not None else None
    # Provider risk is the final tie-break, after the cheapest expected USD:
    # once the minimum cost is fixed, the cheapest-risk assignment wins, so a
    # weak provider (thin abuse monitoring or a hard usage cap such as a
    # 5-hour quota) is chosen only when nothing strong clears the floor at the
    # same price.
    if result is not None and np.any(risk > 0):
        best = float(result.fun)
        rows2, lows2, highs2 = without(dropped)
        rows2.append([float(value) for value in cost])
        lows2.append(float("-inf"))
        highs2.append(best + 1e-9)
        result = solve(rows2, lows2, highs2, objective=risk)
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
            if relaxed is not None:
                relaxed.append("capacity:%s:%s" % (role, name))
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
        if result is not None and relaxed is not None:
            relaxed.append("distinctness:%s" % ROLES.get(rank, rank))
    if result is None:
        return None

    # Incumbency is a tie-break *inside* the optimal set, not a filter on the
    # candidate list. The pinned solve adds ``cost <= optimum`` and one equality
    # per role that keeps it with its incumbent, so an incumbent survives only
    # when it is part of a minimum-cost assignment; a cheaper pool wins. Applied
    # as a pre-filter instead, incumbency shrinks a role's candidate list before
    # the program runs, which can leave two roles no choice but to share a model.
    if pins:
        best = (
            cost_optimum if cost_optimum is not None else float(result.fun)
        )
        base = without(dropped)
        pinned_rows = [list(row) for row in base[0]]
        pinned_lows = list(base[1])
        pinned_highs = list(base[2])
        pinned_rows.append([float(value) for value in cost])
        pinned_lows.append(float("-inf"))
        pinned_highs.append(best + 1e-9)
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

    picked = {}
    for position, (role, index) in enumerate(pairs):
        if result.x[position] > 0.5:
            picked[role] = index if detail else goals[role].names[index]
    return picked if len(picked) == len(goals) else None


