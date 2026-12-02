"""Lexicographic linear program over the six goals of the pool.

The pool is not scored: averaging a dollar price, an index point, a success rate
and a request rate into one number invents units that mean nothing, and a
weighted sum (or a Pareto front the router cannot act on) only moves the guess
into the weights. What the router needs is one model per role, and the goals are
ordered: cost first, then what that cost buys.

So each role is a small mixed-integer program solved *lexicographically*:

1. minimise input USD, with the role's quality and reliability floors as
   constraints;
2. among the solutions that are already optimal on (1), minimise output USD;
3. then maximise the equipercentile equated intelligence;
4. then maximise the measured success rate;
5. then maximise the proven TPM;
6. then maximise the proven RPM.

Every stage keeps the previous optimum as a constraint, so later goals only
break ties the earlier ones left open. That is one LP per goal, not a weight
vector, and the answer is a model, not a blend.

Scaling: each goal is divided by its own largest value before it reaches the
solver. A per-goal positive scale cannot change which solution is optimal, and
it keeps a TPM in the millions from swamping a dollar price in the same problem.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# (field, "min" or "max") in priority order. The order is the policy: change it
# here and every role follows.
GOALS = (
    ("in_usd", "min"),
    ("out_usd", "min"),
    ("intel", "max"),
    ("success", "max"),
    ("tpm", "max"),
    ("rpm", "max"),
)

# Two solutions within this distance of the stage optimum count as tied, so
# floating-point noise cannot make stage 2 chase a dollar nobody can measure.
_TOLERANCE = 1e-9


@dataclass
class Goal:
    """One role: the candidates, the measure per candidate, and the floors."""

    names: list = field(default_factory=list)
    in_usd: list = field(default_factory=list)
    out_usd: list = field(default_factory=list)
    intel: list = field(default_factory=list)
    success: list = field(default_factory=list)
    tpm: list = field(default_factory=list)
    rpm: list = field(default_factory=list)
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
