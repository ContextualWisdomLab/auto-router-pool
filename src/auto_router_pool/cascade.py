"""Bounded execution patterns for an opt-in coding runner.

The pool compiler decides **which models are eligible**; this module only
compiles an execution pattern from the candidates the caller has already
qualified. It never reads the gateway, prices a model or selects one: a
candidate arrives with its output family, tool capability, context window and
role, and the runner refuses a step the candidate cannot take.

Two patterns share one harness:

* ``single`` -- one model answers the task. This is the control arm.
* ``cascade`` -- a cheap draft, a deterministic check where one exists, a
  structured judge with an ``accept``/``escalate`` record, and at most one
  escalation to a separately qualified stronger model. Parallel critique is not
  implemented: it is an opt-in arm only after the basic cascade has measured
  value.

Every model call is an attempt against the task budget (attempts, USD, context,
tools, timeout and cancellation). A planned judgment, a planned escalation, a
transient retry and a failure fallback are separate ``stage`` values in the
trace, so a paid judgment is never counted as a retry.

The deterministic check is the harness's, not the candidate's. A candidate that
changes a protected test file is rejected before its claim is read, even when
the judge would accept it; the integrity probe is taken before and after every
attempt.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Budget:
    """Caps for one task, not for one call.

    ``max_attempts`` counts every billed model call, including the judge, so a
    cascade cannot exceed the single arm's count by silently treating judgment
    as free. A zero/None limit means the harness did not set one and the runner
    does not invent it.
    """

    max_attempts: int = 3
    max_cost_usd: float | None = 0.50
    max_context_tokens: int | None = 200_000
    max_tool_calls: int | None = 32
    timeout_s: float | None = 120.0
    allow_tools: bool = False


@dataclass
class Candidate:
    """One qualified role: what it can emit and whether it proved tools.

    ``outputs`` is the set of output families the role may return; ``tools`` is
    true only when the capability program proved a tool round-trip on that
    deployment. A candidate that cannot serve the billed operation is never
    invoked, and there is no cross-modality escalation.
    """

    name: str
    role: str = "draft"
    outputs: frozenset = frozenset({"text"})
    tools: bool = False
    context_tokens: int = 0

    def eligible(self, request: "Request") -> bool:
        """Check output family, tool support and context capacity against the request."""
        return (
            request.output in self.outputs
            and (not request.requires_tools or self.tools)
            and self.context_tokens >= request.context_tokens
        )


@dataclass
class Request:
    """The caller's task and the capability it needs."""

    prompt: str
    output: str = "text"
    requires_tools: bool = False
    context_tokens: int = 0
    protected_paths: tuple = ()


@dataclass
class Call:
    """One billed attempt, as the injected caller reports it."""

    output: str | None = None
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls: int = 0
    error: str | None = None
    timeout: bool = False


@dataclass
class Result:
    """Outcome of a draft or escalation, including billed cost, attempts and stage trace."""
    status: str
    output: str | None = None
    stage: str | None = None
    reason: str | None = None
    cost_usd: float = 0.0
    attempts: int = 0
    trace: list = field(default_factory=list)


class Cancelled(RuntimeError):
    """The caller cancelled the task; no further call is made."""


class CapExceeded(RuntimeError):
    """The next call would exceed a task budget."""


def _valid_verdict(value) -> str | None:
    """Only an exact ``accept``/``escalate`` verdict is a judgment.

    Missing fields, extra prose and unknown enum values are invalid: treating
    an unparsable judge as an accept would turn its absence into a pass.
    """
    if isinstance(value, dict) and value.get("verdict") in ("accept", "escalate"):
        return value["verdict"]
    return None


class Runner:
    """Run one task under ``single`` or ``cascade`` with a bounded trace.

    ``invoke(candidate, stage, request, feedback)`` performs the actual call and
    returns a :class:`Call`; ``judge(candidate, request, draft_output)`` performs
    the structured judgment. ``integrity(request)`` returns a digest of the
    protected files before and after every attempt; a changed digest rejects the
    task. Both are injected so the harness can run against mocked candidates
    without a gateway or a billable call.
    """

    def __init__(self, mode: str = "single", budget: Budget | None = None,
                 check=None, invoke=None, judge=None, integrity=None,
                 cancelled=None):
        """Configure execution mode, budget and injected invocation and validation callbacks."""
        if mode not in ("single", "cascade"):
            raise ValueError("mode must be 'single' or 'cascade'")
        self.mode = mode
        self.budget = budget or Budget()
        self.check = check
        self.invoke = invoke
        self.judge = judge
        self.integrity = integrity
        self.cancelled = cancelled

    def run(self, request: Request, draft: Candidate,
            escalation: Candidate | None = None,
            judge_agent: Candidate | None = None) -> Result:
        """Execute a checked draft and permitted escalation while accounting for all attempts."""
        result = Result(status="failed")
        state = {"cost": 0.0, "attempts": 0, "tools": 0}
        baseline = (
            self.integrity(request)
            if request.protected_paths and self.integrity is not None
            else None
        )

        def stop(reason: str) -> bool:
            """Record cancellation when the injected cancellation check requests it."""
            if self.cancelled is not None and self.cancelled():
                result.status = "cancelled"
                result.reason = reason
                return True
            return False

        def record(stage, candidate, call, outcome, reason=None):
            """Append a stage outcome with token, tool and cost usage to the execution trace."""
            result.cost_usd = round(state["cost"], 10)
            result.attempts = state["attempts"]
            result.trace.append({
                "stage": stage,
                "candidate": candidate.name,
                "attempt": state["attempts"],
                "outcome": outcome,
                "reason": reason,
                "cost_usd": round(call.cost_usd, 10),
                "input_tokens": call.input_tokens,
                "output_tokens": call.output_tokens,
                "tool_calls": call.tool_calls,
            })

        def attempt(stage: str, candidate: Candidate,
                    feedback: str = "") -> Call:
            """Enforce caps, invoke a candidate and account for usage even when the call fails."""
            if stop("cancelled_before_%s" % stage):
                raise Cancelled(result.reason)
            if self.budget.max_attempts is not None and state[
                "attempts"
            ] >= self.budget.max_attempts:
                raise CapExceeded("max_attempts")
            if (
                self.budget.max_cost_usd is not None
                and state["cost"] >= self.budget.max_cost_usd
            ):
                raise CapExceeded("max_cost_usd")
            if (
                self.budget.max_context_tokens is not None
                and request.context_tokens > self.budget.max_context_tokens
            ):
                raise CapExceeded("max_context_tokens")
            if request.requires_tools and not self.budget.allow_tools:
                raise CapExceeded("tools_not_allowed")
            if (
                request.requires_tools
                and self.budget.max_tool_calls is not None
                and state["tools"] >= self.budget.max_tool_calls
            ):
                raise CapExceeded("max_tool_calls")
            state["attempts"] += 1
            invoke = self.invoke
            if invoke is None:
                raise ValueError("invoke callback is required")
            try:
                call = invoke(candidate, stage, request, feedback)
            except TimeoutError:
                call = Call(timeout=True, error="timeout")
            except Cancelled:
                result.status = "cancelled"
                result.reason = "cancelled_in_call"
                raise
            if not isinstance(call, Call):
                call = Call(error="malformed_call")
            state["cost"] += float(call.cost_usd or 0.0)
            state["tools"] += int(call.tool_calls or 0)
            if (
                self.budget.max_cost_usd is not None
                and state["cost"] > self.budget.max_cost_usd
            ):
                record(stage, candidate, call, "over_budget", "max_cost_usd")
                raise CapExceeded("max_cost_usd")
            if (
                request.requires_tools
                and self.budget.max_tool_calls is not None
                and state["tools"] > self.budget.max_tool_calls
            ):
                record(stage, candidate, call, "over_budget", "max_tool_calls")
                raise CapExceeded("max_tool_calls")
            return call

        def tampered(stage: str, agent: Candidate) -> bool:
            """Reject execution if protected-path integrity differs from the pre-run snapshot."""
            integrity = self.integrity
            if baseline is None or integrity is None:
                return False
            if integrity(request) != baseline:
                result.status = "rejected"
                result.reason = "protected_paths_modified"
                result.trace.append({
                    "stage": stage,
                    "candidate": agent.name,
                    "attempt": state["attempts"],
                    "outcome": "rejected",
                    "reason": "protected_paths_modified",
                    "cost_usd": 0.0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "tool_calls": 0,
                })
                return True
            return False

        def accepted(call: Call, stage: str) -> Result:
            """Finalize an accepted output and its accumulated cost and attempt count."""
            result.status = "accepted"
            result.output = call.output
            result.stage = stage
            result.reason = None
            result.cost_usd = round(state["cost"], 10)
            result.attempts = state["attempts"]
            return result

        def checked(call: Call, stage: str) -> bool:
            """Apply the output checker, or accept when no checker was configured."""
            return self.check is None or bool(self.check(request, call.output))

        if not draft.eligible(request):
            result.status = "no_eligible_deployment"
            result.reason = "draft"
            return result

        try:
            call = attempt("draft", draft)
        except CapExceeded as error:
            result.status = "cap_exceeded"
            result.reason = str(error)
            result.cost_usd = round(state["cost"], 10)
            result.attempts = state["attempts"]
            return result
        except Cancelled:
            return result
        if call.timeout or call.error:
            record("draft", draft, call, "failed", call.error or "timeout")
            if self.mode == "single":
                result.status = "failed"
                result.reason = call.error or "timeout"
                result.cost_usd = round(state["cost"], 10)
                result.attempts = state["attempts"]
                return result
            return self._fallback(
                result, request, escalation, call, state, record, attempt,
                checked, tampered, accepted,
            )
        deterministic = self.check is not None
        draft_ok = checked(call, "draft")
        record(
            "draft", draft, call,
            "accepted" if draft_ok else "needs_judgment",
        )
        if tampered("draft", draft):
            result.cost_usd = round(state["cost"], 10)
            result.attempts = state["attempts"]
            return result

        if self.mode == "single":
            if deterministic and not draft_ok:
                result.status = "rejected"
                result.reason = "deterministic_check_failed"
                result.cost_usd = round(state["cost"], 10)
                result.attempts = state["attempts"]
                return result
            return accepted(call, "draft")

        if deterministic and draft_ok:
            return accepted(call, "draft")

        # Deterministic failure: the check, not the judge, is authoritative.
        # A judge may confirm the failure, but it cannot overrule it.
        verdict = None
        if (
            judge_agent is not None
            and judge_agent.eligible(request)
            and self.judge is not None
        ):
            if stop("cancelled_before_judgment"):
                return result
            if (
                self.budget.max_attempts is not None
                and state["attempts"] >= self.budget.max_attempts
            ):
                result.status = "cap_exceeded"
                result.reason = "max_attempts"
                result.cost_usd = round(state["cost"], 10)
                result.attempts = state["attempts"]
                return result
            if (
                self.budget.max_cost_usd is not None
                and state["cost"] >= self.budget.max_cost_usd
            ):
                result.status = "cap_exceeded"
                result.reason = "max_cost_usd"
                result.cost_usd = round(state["cost"], 10)
                result.attempts = state["attempts"]
                return result
            try:
                judged = self.judge(judge_agent, request, call.output)
            except TimeoutError:
                judged = None
            except Cancelled:
                result.status = "cancelled"
                result.reason = "cancelled_in_judgment"
                result.cost_usd = round(state["cost"], 10)
                result.attempts = state["attempts"]
                return result
            price = judged.get("cost_usd", 0.0) if isinstance(judged, dict) else 0.0
            state["cost"] += float(price or 0.0)
            state["attempts"] += 1
            verdict = _valid_verdict(judged)
            if (
                self.budget.max_cost_usd is not None
                and state["cost"] > self.budget.max_cost_usd
            ):
                result.status = "cap_exceeded"
                result.reason = "max_cost_usd"
                result.cost_usd = round(state["cost"], 10)
                result.attempts = state["attempts"]
                return result
            if (
                self.budget.max_attempts is not None
                and state["attempts"] > self.budget.max_attempts
            ):
                result.status = "cap_exceeded"
                result.reason = "max_attempts"
                result.cost_usd = round(state["cost"], 10)
                result.attempts = state["attempts"]
                return result
            result.trace.append({
                "stage": "judgment",
                "candidate": judge_agent.name,
                "attempt": state["attempts"],
                "outcome": "verdict" if verdict else "invalid",
                "reason": verdict,
                "cost_usd": round(float(price or 0.0), 10),
                "input_tokens": int(judged.get("input_tokens", 0))
                if isinstance(judged, dict) else 0,
                "output_tokens": int(judged.get("output_tokens", 0))
                if isinstance(judged, dict) else 0,
                "tool_calls": 0,
            })
        # An accept is only a pass when there is no deterministic check. With a
        # check, an ``accept`` on a failed result is a disagreement: the check
        # wins and the task escalates or is rejected. An unavailable or invalid
        # judge is never a pass.
        if not deterministic and verdict == "accept":
            return accepted(call, "judgment")
        return self._escalate(
            result, request, escalation, call, state, record, attempt,
            checked, tampered, accepted,
            fallback_reason=(
                "judge_unavailable" if verdict is None else "judge_escalate"
            ),
        )

    def _fallback(self, result, request, escalation, failed_call, state,
                  record, attempt, checked, tampered, accepted):
        """Escalate a failed draft only when the fallback satisfies the request contract."""
        if escalation is None or not escalation.eligible(request):
            result.status = "failed"
            result.reason = "no_eligible_fallback"
            result.cost_usd = round(state["cost"], 10)
            result.attempts = state["attempts"]
            return result
        return self._escalate(
            result, request, escalation, failed_call, state, record, attempt,
            checked, tampered, accepted, fallback_reason="draft_failure",
        )

    def _escalate(self, result, request, escalation, previous, state, record,
                  attempt, checked, tampered, accepted, fallback_reason):
        """Run one eligible escalation and accept it only after checks and integrity validation."""
        if escalation is None or not escalation.eligible(request):
            result.status = "rejected"
            result.reason = "no_eligible_escalation"
            result.cost_usd = round(state["cost"], 10)
            result.attempts = state["attempts"]
            return result
        try:
            call = attempt("escalation", escalation)
        except CapExceeded as error:
            result.status = "cap_exceeded"
            result.reason = str(error)
            result.cost_usd = round(state["cost"], 10)
            result.attempts = state["attempts"]
            return result
        except Cancelled:
            return result
        if call.timeout or call.error:
            record("escalation", escalation, call, "failed",
                   call.error or "timeout")
            result.status = "failed"
            result.reason = call.error or "timeout"
            result.cost_usd = round(state["cost"], 10)
            result.attempts = state["attempts"]
            return result
        record(
            "escalation", escalation, call,
            "accepted" if checked(call, "escalation") else "rejected",
            fallback_reason,
        )
        if tampered("escalation", escalation):
            result.cost_usd = round(state["cost"], 10)
            result.attempts = state["attempts"]
            return result
        if not checked(call, "escalation"):
            result.status = "rejected"
            result.reason = "escalation_failed_check"
            result.cost_usd = round(state["cost"], 10)
            result.attempts = state["attempts"]
            return result
        return accepted(call, "escalation")
