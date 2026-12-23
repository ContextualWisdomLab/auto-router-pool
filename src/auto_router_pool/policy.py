"""Every structural threshold the planner uses, loaded and validated in one place.

The tier builder, the capacity measurement and the membership relaxation need a
handful of counts that are not measurements: how many independent units make a
fallback list, how many seconds a capacity window spans, how many turns a rate
needs before it may be written. Scattered as literals they were invisible and
could not be changed without editing code; here each one has a documented
default, can be overridden by a JSON file named in ``AUTO_POOL_POLICY``, and is
validated when it is loaded. A value that fails validation raises
``PolicyError`` with the field name instead of being clamped.

Score bands and tier cut-points are *not* in this file: they are derived from
the measured roster (``assign.resolution`` and the anchor floors), never
written down. ``tests/test_policy.py`` greps the planner modules so a numeric
threshold cannot return as a literal.

Defaults and why:

``capacity_windows_seconds`` (60, 120, 300)
    Sliding windows the capacity integer program is solved over. One minute is
    the billing unit; two and five minutes are the windows providers enforce
    when they count tokens per minute over a longer horizon.
``capacity_bucket_seconds`` 60
    The bucket the ``capacity_min_minutes`` evidence gate counts in.
``capacity_min_minutes`` 3
    Distinct buckets of successful traffic before a rate is measured at all.
``capacity_min_turns`` 20
    Turns behind a rate before it may be written as a deployment limit.
``capacity_headroom`` 1.0
    Fraction of a deployment's proven capacity the router may plan on. The
    measured rate is already a served rate, so the default spends no headroom;
    an operator who wants burst room lowers it (0 < value <= 1).
``tier_min_units`` 2
    Independent units (members or deployments) a tier needs to be a fallback
    list rather than a single point of failure.
``tier_min_members`` 2
    Members the membership relaxation aims for before it stops widening a tier.
``min_tiers`` 2 / ``max_tiers`` 8 / ``min_tier_definitions`` 2
    LiteLLM's custom tier contract: it rejects fewer than two definitions and
    more than eight tiers. An operator may tighten these bounds, never loosen
    them past what the engine accepts (``ENGINE_*`` below).
``exploration_report_candidates`` 2
    Unmeasured candidates listed per router in the discovery receipt.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

ENV = "AUTO_POOL_POLICY"
# What the gateway engine itself accepts; a policy may only tighten these.
ENGINE_MIN_TIERS = 2
ENGINE_MAX_TIERS = 8


class PolicyError(ValueError):
    """A policy file or override that fails validation."""


@dataclass(frozen=True)
class Policy:
    """Validated structural thresholds; see the module docstring for each default."""

    capacity_windows_seconds: tuple[int, ...] = (60, 120, 300)
    capacity_bucket_seconds: int = 60
    capacity_min_minutes: int = 3
    capacity_min_turns: int = 20
    capacity_headroom: float = 1.0
    tier_min_units: int = 2
    tier_min_members: int = 2
    min_tiers: int = 2
    max_tiers: int = 8
    min_tier_definitions: int = 2
    exploration_report_candidates: int = 2

    def __post_init__(self) -> None:
        """Reject a value that would make the program meaningless, naming the field."""
        windows = tuple(self.capacity_windows_seconds)
        if not windows or any(
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
            for value in windows
        ):
            raise PolicyError("capacity_windows_seconds must be positive integers")
        if list(windows) != sorted(set(windows)):
            raise PolicyError("capacity_windows_seconds must be strictly increasing")
        object.__setattr__(self, "capacity_windows_seconds", windows)
        for name in (
            "capacity_bucket_seconds", "tier_min_units", "tier_min_members",
            "min_tiers", "max_tiers", "min_tier_definitions",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise PolicyError(f"{name} must be an integer >= 1")
        for name in ("capacity_min_minutes", "capacity_min_turns",
                     "exploration_report_candidates"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise PolicyError(f"{name} must be an integer >= 0")
        headroom = self.capacity_headroom
        if (not isinstance(headroom, (int, float)) or isinstance(headroom, bool)
                or not 0 < float(headroom) <= 1):
            raise PolicyError("capacity_headroom must be in (0, 1]")
        object.__setattr__(self, "capacity_headroom", float(headroom))
        for name in ("min_tiers", "min_tier_definitions"):
            if getattr(self, name) < ENGINE_MIN_TIERS:
                raise PolicyError(f"{name} must be >= {ENGINE_MIN_TIERS} (engine minimum)")
        if self.max_tiers > ENGINE_MAX_TIERS:
            raise PolicyError(f"max_tiers must be <= {ENGINE_MAX_TIERS} (engine maximum)")
        if self.max_tiers < self.min_tiers:
            raise PolicyError("max_tiers must be >= min_tiers")

    def as_dict(self) -> dict:
        """The effective values, for the plan report."""
        out = asdict(self)
        out["capacity_windows_seconds"] = list(self.capacity_windows_seconds)
        return out


def from_mapping(values: dict | None) -> Policy:
    """Build a policy from a mapping, refusing unknown keys."""
    values = dict(values or {})
    known = {item.name for item in fields(Policy)}
    unknown = sorted(set(values) - known)
    if unknown:
        raise PolicyError("unknown policy keys: " + ",".join(unknown))
    if "capacity_windows_seconds" in values:
        raw = values["capacity_windows_seconds"]
        if not isinstance(raw, (list, tuple)):
            raise PolicyError("capacity_windows_seconds must be a list")
        values["capacity_windows_seconds"] = tuple(raw)
    return replace(Policy(), **values)


def load(path: str | os.PathLike | None = None) -> Policy:
    """The policy named by ``path`` or ``$AUTO_POOL_POLICY``, else the defaults."""
    source = path if path is not None else os.environ.get(ENV)
    if not source:
        return Policy()
    try:
        values = json.loads(Path(source).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise PolicyError(f"policy file unreadable: {source}") from error
    if not isinstance(values, dict):
        raise PolicyError("policy file must hold a JSON object")
    return from_mapping(values)


# The file the import-time policy came from (``None``: the defaults).
SOURCE: str | None = os.environ.get(ENV) or None
CURRENT = load()


def check_environment() -> None:
    """Refuse a policy that was named only after the planner was imported.

    The thresholds are read once, when ``policy`` is imported, and copied into
    module constants (``limits.MIN_TURNS``, ``tiers.MIN_TIERS``). A variable
    that first appears later -- for example from ``--env-file`` -- would be
    silently ignored and the plan would run on the defaults, so the CLI calls
    this after loading its environment and stops with ``PolicyError``.
    """
    named = os.environ.get(ENV) or None
    if named != SOURCE:
        raise PolicyError(
            f"{ENV} changed after import ({SOURCE!r} -> {named!r}); "
            "set it in the process environment, not only in --env-file"
        )
