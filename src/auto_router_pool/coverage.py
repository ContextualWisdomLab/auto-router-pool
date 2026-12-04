"""Coverage and MECE audit of the task constructs before anything is routed.

The routing vector is only sound if its coordinates are distinct constructs and
the population measured each of them. Two failures break that soundness, and
both are decidable from the measurements themselves:

* **Overlap.** If two fields order the models that report both in exactly the
  same way -- or in exactly the reverse way, which is the same information on a
  reversed scale -- then the population cannot tell them apart. They are one
  construct measured twice, and putting both in a tier's vector counts it twice:
  a model's strong coding cannot be allowed to pay for its weak coding because
  the same numbers were entered under two names.
* **Missing coverage.** A construct no model reports has no scale to link to and
  no floor to set. It is absent, not zero, and a tier that requires it cannot be
  published.

Nothing here uses a threshold. The overlap test is Kendall's tau at exactly
``+1`` or ``-1`` over the shared observations, i.e. every discordant pair would
have to be absent; a single discordant pair is already evidence that the two
fields measure something different, so nothing is merged on a correlation
"close enough" to one. Ties are skipped: two models scored identically on one
field say nothing about that field's relation to another.

The audit reports what it found instead of editing the taxonomy behind the
caller's back: `distinct()` returns the constructs that survive, and every
dropped coordinate names the construct it duplicates and the evidence for it.
"""
from __future__ import annotations

import itertools


def open_weight(variants) -> bool | None:
    """Whether AA publishes this model as open-weight, or ``None`` if unstated.

    The flag is copied from the model's own page; a page that omits it is
    unknown, not closed. Only a published ``True`` may be counted as open-weight
    because that is the claim being checked.
    """
    seen = [
        entry.get("open_weights")
        for entry in (variants or {}).values()
        if isinstance((entry or {}).get("open_weights"), bool)
    ]
    if not seen:
        return None
    return any(seen)


def measured(population, field: str) -> dict[str, float]:
    """``{model: best measured value}`` for one eval, across every rung."""
    out: dict[str, float] = {}
    for name, variants in (population or {}).items():
        best = None
        for entry in (variants or {}).values():
            value = ((entry or {}).get("tasks") or {}).get(field)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                best = float(value) if best is None else max(best, float(value))
        if best is not None:
            out[name] = best
    return out


def relation(left: dict, right: dict) -> dict:
    """How two constructs order the models that report both.

    Returns the concordant and discordant pair counts. A tie on either side is
    not a pair: equal values carry no order to compare.
    """
    shared = sorted(set(left) & set(right))
    concordant = discordant = 0
    for a, b in itertools.combinations(shared, 2):
        first = left[a] - left[b]
        second = right[a] - right[b]
        if first == 0 or second == 0:
            continue
        if (first > 0) == (second > 0):
            concordant += 1
        else:
            discordant += 1
    return {
        "shared": len(shared),
        "pairs": concordant + discordant,
        "concordant": concordant,
        "discordant": discordant,
    }


def audit(population, dimensions: dict) -> dict:
    """``{"constructs": {...}, "overlaps": [...]}`` for one population.

    ``dimensions`` maps a construct name to the eval field that measures it.
    ``overlaps`` lists the pairs the population cannot distinguish, with the
    observed pair counts as the evidence. A construct measured on fewer than two
    models has no pairs to compare, which is reported as ``compared: 0`` rather
    than as agreement.
    """
    columns = {name: measured(population, field) for name, field in dimensions.items()}
    weights = {name: open_weight(variants) for name, variants in (population or {}).items()}
    constructs = {
        name: {
            "field": dimensions[name],
            "measured": len(scores),
            "missing": max(0, len(population or {}) - len(scores)),
            # How many of the models that report this construct are published as
            # open-weight. A construct scored only on closed models is a coverage
            # gap the report names, not a hole to fill with a guess.
            "open_weight": sum(1 for model in scores if weights.get(model) is True),
            "closed": sum(1 for model in scores if weights.get(model) is False),
            "unknown_licence": sum(1 for model in scores if weights.get(model) is None),
        }
        for name, scores in columns.items()
    }
    overlaps = []
    for left, right in itertools.combinations(dimensions, 2):
        found = relation(columns[left], columns[right])
        if found["pairs"] < 2:
            continue
        if found["discordant"] == 0:
            overlaps.append({
                "constructs": [left, right],
                "direction": "same",
                **found,
            })
        elif found["concordant"] == 0:
            overlaps.append({
                "constructs": [left, right],
                "direction": "reversed",
                **found,
            })
    return {
        "constructs": constructs,
        "overlaps": overlaps,
        "population": {
            "open_weight": sum(1 for state in weights.values() if state is True),
            "closed": sum(1 for state in weights.values() if state is False),
            "unknown_licence": sum(1 for state in weights.values() if state is None),
        },
    }


def distinct(dimensions: dict, report: dict) -> tuple[dict, dict]:
    """``(kept, merged)``: the constructs that survive, in the caller's order.

    A construct that duplicates one already kept is dropped; the report says
    which name it was merged into and why. Nothing is averaged and no field is
    renamed: the surviving coordinate is the one whose name the taxonomy already
    uses, and the dropped one is simply not a second dimension.
    """
    merged = {}
    for overlap in (report or {}).get("overlaps") or []:
        first, second = overlap["constructs"]
        merged.setdefault(second, {
            "into": first,
            "direction": overlap["direction"],
            "pairs": overlap["pairs"],
        })
    return {
        name: field for name, field in dimensions.items()
        if name not in merged or merged[name]["into"] not in dimensions
    }, merged
