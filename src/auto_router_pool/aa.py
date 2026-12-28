"""Artificial Analysis Intelligence Index, parsed from the model page payload.

The page embeds a ``initialModels`` JSON array with one entry per effort variant
(``name``, ``name-high``, ...), each carrying ``intelligenceIndex`` and per-million
prices.  Parsing is deliberately strict about *structural*
failure: a renamed field or a client-side render must surface as an error, never
as an empty result, otherwise a newly registered model would be dropped silently.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
import urllib.error
import urllib.request
from functools import cache as memoize
from xml.etree import ElementTree as ET

DEFAULT_BASE = "https://artificialanalysis.ai/models/"
DECISION_BASE = "https://artificialanalysis.ai/decision-models/"
DEFAULT_TTL = 7 * 24 * 3600
# A model AA does not score yet can gain a page later; keep a 404 for a day so a
# transient miss or a new release is picked up without refetching every run.
NEGATIVE_TTL = 24 * 3600
MARKERS = ('"initialModels":[', '"models":[')
# Bumped when the parsed shape gains a fact a cached entry may be missing, so an
# old cache entry is refetched instead of being read as "the fact is absent".
# 4: reject nonfinite aggregate and task measurements on the routing path.
# 5: retain task-scored rows that omit aggregate intelligenceIndex.
# 6: match TASK_FIELDS case-insensitively (AA now publishes ``frontiercode20``).
# 7: retain CalendarBench, including effort rows with no other scores.
CACHE_SCHEMA = 7
# An upgraded entry owes one refetch for rows an older parser dropped. The debt is
# paid a few pages per tick, oldest first, so an upgrade never becomes the AA
# fetch storm that refetching the whole cache would be.
UPGRADE_REFETCH_PER_TICK = 4

# Per-task evals AA publishes alongside the aggregate index. They are the raw
# material for a task-specific tier floor: the same eval is already on one scale
# across models, so linking several evals is a percentile-scale problem, not
# a comparison of unlike percentages.
TASK_FIELDS = (
    "aime25", "gpqa", "hle", "hleDiamond", "livecodebench", "scicode",
    "tau2", "tauBanking", "terminalBench21", "terminalBench40",
    "terminalBench41", "terminalBenchScience", "terminalbenchHard",
    "gdpval", "ifbench", "mmmuPro", "critpt", "critptAgenticHard",
    "healthbench", "healthbenchProfessional", "itBenchSre", "multiTurn",
    "lcr", "omniscience", "frontierCode", "frontierCode20",
    "frontierphysics", "apexAgents", "analystAgent", "vials",
    "mkaClimbWsr", "calendarBench", "automationBenchPartialScore",
)
STRUCTURAL = ("missing_array", "fetch_error")


def _task_key(row: dict, field: str) -> str | None:
    """The row key that carries ``field``: exact spelling first, then any case.

    AA renames a field's case without changing the eval (``frontierCode20`` ->
    ``frontiercode20``), and an exact lookup turned that into "not measured".
    """
    if _finite(row.get(field)):
        return field
    folded = field.lower()
    for key, value in row.items():
        if isinstance(key, str) and key.lower() == folded and _finite(value):
            return key
    return field if field in row else None


def _task_scores(row: dict) -> dict:
    """Finite TASK_FIELDS scores stored under their canonical names."""
    tasks = {}
    for field in TASK_FIELDS:
        key = _task_key(row, field)
        if key is not None and _finite(row.get(key)):
            tasks[field] = row[key]
    return tasks


_CANONICAL_TASKS = {field.lower(): field for field in TASK_FIELDS}


def _canonical_path(path: object) -> object:
    """A top-level task field's canonical name in any published case."""
    return _CANONICAL_TASKS.get(path.lower(), path) if isinstance(path, str) else path


def _canonical_inventory(items: list, tasks: dict) -> list[dict]:
    """Inventory items with task paths folded onto their canonical names.

    A task leaf is recorded once: the exact-case leaf wins over another spelling
    whatever the key order, and a canonical name ``tasks`` measured is dropped.
    """
    kept: dict = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        path = _canonical_path(item.get("path"))
        if path in tasks or (path in kept and item.get("path") != path):
            continue
        kept[path] = {**item, "path": path}
    return list(kept.values())


def _task_inventory(row: dict, tasks: dict) -> list[dict]:
    """``_field_inventory`` reconciled with the canonical task scores.

    A task field's null or nonnumeric leaf is recorded once, under its canonical
    name, whatever case AA published it in. A canonical name that some spelling
    measured is not inventoried, and one with no leaf at all is absent.
    """
    items = _canonical_inventory(_field_inventory(row), tasks)
    recorded = {item["path"] for item in items}
    return items + [
        {"path": field, "status": "absent"}
        for field in TASK_FIELDS if field not in recorded and field not in tasks
    ]


def _undecidable(variant: dict, tasks: dict) -> bool:
    """Whether a cached rung cannot say what a fresh parse would record.

    Two finite spellings of one task field leave the winning row unknown, and a
    leaf stored under another spelling sits beside an ``absent`` schema 5 may
    have synthesised, so its status cannot be recovered either.
    """
    spellings: dict = {}
    for key, value in (variant.get("numeric") or {}).items():
        path = _canonical_path(key)
        if path in TASK_FIELDS and _finite(value):
            spellings.setdefault(path, set()).add(key)
    if any(len(keys) > 1 for keys in spellings.values()):
        return True
    return any(
        isinstance(item, dict) and _canonical_path(item.get("path")) in TASK_FIELDS
        and item.get("path") != _canonical_path(item.get("path"))
        and _canonical_path(item.get("path")) not in tasks
        for item in variant.get("field_inventory") or ()
    )


def _upgrade(entry: dict) -> bool:
    """Recover task scores from schema 5/6 numeric inventories.

    Retained rungs can answer immediately, but each page owes one bounded
    refetch for rows scored only on a previously unrecognized task.
    """
    previous = entry.get("schema", 1)
    if previous not in (5, 6):
        return False
    variants = [v for v in (entry.get("variants") or {}).values() if isinstance(v, dict)]
    recovered = [
        {**_task_scores(v.get("numeric") or {}), **(v.get("tasks") or {})} for v in variants
    ]
    if any(_undecidable(v, tasks) for v, tasks in zip(variants, recovered)):
        return False
    for variant, tasks in zip(variants, recovered):
        if tasks:
            variant["tasks"] = tasks
            if isinstance(variant.get("source"), dict):
                variant["source"]["task_fields"] = sorted(tasks)
        if isinstance(variant.get("field_inventory"), list):
            variant["field_inventory"] = _canonical_inventory(variant["field_inventory"], tasks)
    entry["schema"] = CACHE_SCHEMA
    entry.setdefault("upgraded_from", previous)
    return True


def upgrade_cache(cache: dict) -> int:
    """Upgrade every cache entry that ``_upgrade`` can answer; count them.

    The count is reported apart from ``refresh_stale``'s, which counts fetches:
    an entry upgraded here cost no AA traffic.
    """
    return sum(
        1 for entry in (cache or {}).values()
        if isinstance(entry, dict) and "variants" in entry and _upgrade(entry)
    )


class LayoutError(ValueError):
    """The page no longer contains a readable model array."""


def parse_variants(html: str, slug: str) -> dict[str, dict]:
    """Extract ``{effort: {index, in, out, tasks}}`` for one model slug."""
    return parse_page(html, slug)[0]


def _finite(value: object) -> bool:
    """Return whether ``value`` is a finite numeric scalar, excluding booleans."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _numeric_fields(value: object, path: str = "") -> list[dict]:
    """Collect finite numeric leaves with their source paths, without coercion."""
    if isinstance(value, dict):
        rows: list[dict] = []
        for key, child in value.items():
            child_path = f"{path}.{key}" if path else str(key)
            rows.extend(_numeric_fields(child, child_path))
        return rows
    if isinstance(value, list):
        rows = []
        for index, child in enumerate(value):
            rows.extend(_numeric_fields(child, f"{path}[{index}]"))
        return rows
    if _finite(value):
        return [{"path": path, "value": value}]
    return []


def _field_inventory(value: object, path: str = "") -> list[dict]:
    """Record null and nonnumeric leaves separately from measured numbers."""
    if isinstance(value, dict):
        rows: list[dict] = []
        for key, child in value.items():
            child_path = f"{path}.{key}" if path else str(key)
            rows.extend(_field_inventory(child, child_path))
        return rows
    if isinstance(value, list):
        rows = []
        for index, child in enumerate(value):
            rows.extend(_field_inventory(child, f"{path}[{index}]"))
        return rows
    if value is None:
        return [{"path": path, "status": "absent"}]
    if not _finite(value):
        return [{"path": path, "status": "unknown"}]
    return []


def _model_rows(html: str) -> list[dict]:
    """Decode the published comparison population without score eligibility filters."""
    text = html.replace("\\", "")
    for marker in MARKERS:
        pos = text.find(marker)
        if pos >= 0:
            break
    else:
        raise LayoutError("missing_array")

    start = pos + text[pos:].index(":[") + 1  # land on '['
    models, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(models, list) or any(not isinstance(row, dict) for row in models):
        raise LayoutError("missing_array")
    return models


def numerical_population(html: str, *, source_url: str | None = None,
                         fetched_at: float | None = None) -> dict:
    """Inventory every published numerical row, including unindexed models.

    This is a source-snapshot census, not proof that the publisher's entire
    catalogue appeared on one page. Every row retains its numerical observations
    in ``measurements`` even without a model/rung identity. Only explicit
    identities enter ``population``. No effort, eligibility or units are inferred.
    """
    rows = _model_rows(html)
    population: dict[str, dict] = {}
    measurements = []
    unresolved = []
    digest = hashlib.sha256(html.encode()).hexdigest()
    for position, row in enumerate(rows):
        slug = row.get("slug")
        effort_info = row.get("effort")
        effort = effort_info.get("slug") if isinstance(effort_info, dict) else None
        source_id = row.get("id")
        source_id = source_id if isinstance(source_id, str) and source_id.strip() else None
        tasks = _task_scores(row)
        entry = {
            "source_id": source_id,
            "numeric": {key: value for key, value in row.items() if _finite(value)},
            "numeric_fields": _numeric_fields(row),
            "tasks": tasks,
            # Raw spellings stay in ``numeric``; a task leaf is reported under
            # the canonical name ``tasks`` uses, so one record never calls a
            # field both measured and absent.
            "field_inventory": _canonical_inventory(_field_inventory(row), tasks),
            "source": {"slug": slug, "url": source_url, "fetched_at": fetched_at,
                       "payload_sha256": digest},
        }
        measurements.append({**entry, "row": position, "slug": slug, "effort": effort})
        if not isinstance(slug, str) or not slug.strip() or not isinstance(effort, str) or not effort.strip():
            unresolved.append({"row": position, "source_id": source_id,
                               "reason": "measurement_identity_incomplete"})
            continue
        if effort in population.get(slug, {}):
            raise LayoutError("duplicate_measurement_identity")
        population.setdefault(slug, {})[effort] = entry
    return {"population": population, "measurements": measurements, "unresolved": unresolved,
            "rows_total": len(rows),
            "rows_identified": sum(len(variants) for variants in population.values()),
            "scope": "published_comparison_snapshot", "catalogue_complete": False,
            "payload_sha256": digest}


def parse_page(html: str, slug: str, *, source_url: str | None = None,
               fetched_at: float | None = None) -> tuple[dict[str, dict], int]:
    """Return scored routing variants and the count of listed unscored rows.

    Use ``numerical_population`` for evidence collection without the aggregate
    index requirement; this adapter retains the existing routing contract.
    """
    models = _model_rows(html)
    variants: dict[str, dict] = {}
    listed = 0
    for model in models:
        name = model.get("slug") or ""
        # AA publishes one entry per comparison name, and the creator is part of
        # that name when it disambiguates (``nvidia-nemotron-3-ultra-...`` for a
        # page we asked for as ``nemotron-3-ultra-...``). Both shapes are the
        # same model page, so both are read.
        if name == slug:
            suffix = ""
        elif name.startswith(slug + "-"):
            suffix = name[len(slug) + 1 :]
        elif name.endswith("-" + slug):
            suffix = ""
        else:
            continue
        index = model.get("intelligenceIndex")
        has_index = _finite(index)
        effort = (model.get("effort") or {}).get("slug") or (suffix or "max")
        tasks = _task_scores(model)
        if not has_index and not tasks:
            listed += 1
            continue
        def _merge_by_path(base_items: list[dict], override_items: list[dict]) -> list[dict]:
            merged: dict[str, dict] = {}
            for item in base_items:
                path = item.get("path")
                if isinstance(path, str):
                    merged[path] = item
            for item in override_items:
                path = item.get("path")
                if isinstance(path, str):
                    merged[path] = item
            return list(merged.values())

        row_numeric = {
            field: value for field, value in model.items()
            if _finite(value)
        }
        row_numeric_fields = _numeric_fields(model)
        row_field_inventory = _task_inventory(model, tasks)
        existing = variants.get(effort)
        if not has_index and existing is not None and _finite(existing.get("index")):
            merged_numeric = {**row_numeric, **(existing.get("numeric") or {})}
            # Recomputed from the merged numbers so the exact spelling wins
            # whichever row published it, as it does inside one row.
            merged_tasks = _task_scores(merged_numeric)
            if merged_tasks:
                existing["tasks"] = merged_tasks
                existing["source"]["task_fields"] = sorted(merged_tasks)
            existing["numeric"] = merged_numeric
            merged_numeric_fields = _merge_by_path(
                row_numeric_fields, existing.get("numeric_fields") or []
            )
            measured_paths = {item["path"] for item in merged_numeric_fields}
            existing["numeric_fields"] = merged_numeric_fields
            # A canonical task the merged rows measured is not absent, whichever
            # spelling measured it.
            existing["field_inventory"] = [
                item for item in _merge_by_path(
                    row_field_inventory, existing.get("field_inventory") or []
                )
                if item.get("path") not in measured_paths
                and _canonical_path(item.get("path")) not in merged_tasks
            ]
            if existing.get("in") is None and model.get("price1mInputTokens") is not None:
                existing["in"] = model["price1mInputTokens"]
            if existing.get("out") is None and model.get("price1mOutputTokens") is not None:
                existing["out"] = model["price1mOutputTokens"]
            if "open_weights" not in existing and isinstance(model.get("isOpenWeights"), bool):
                existing["open_weights"] = model["isOpenWeights"]
            licence = model.get("licenseName")
            if "license" not in existing and isinstance(licence, str) and licence.strip():
                existing["license"] = licence.strip()
            continue
        numeric = row_numeric
        numeric_fields = row_numeric_fields
        field_inventory = row_field_inventory
        prior_in = None
        prior_out = None
        prior_meta: dict[str, object] = {}
        if existing is not None and not _finite(existing.get("index")):
            numeric = {**(existing.get("numeric") or {}), **numeric}
            tasks = _task_scores(numeric)
            numeric_fields = _merge_by_path(
                existing.get("numeric_fields") or [], numeric_fields
            )
            measured_paths = {item["path"] for item in numeric_fields}
            field_inventory = [
                item for item in _merge_by_path(
                    existing.get("field_inventory") or [], field_inventory
                )
                if item.get("path") not in measured_paths
                and _canonical_path(item.get("path")) not in tasks
            ]
            prior_in = existing.get("in")
            prior_out = existing.get("out")
            for key in ("license", "open_weights"):
                if key in existing:
                    prior_meta[key] = existing[key]
        variants[effort] = {
            **prior_meta,
            "index": index if has_index else None,
            "in": model.get("price1mInputTokens") if model.get("price1mInputTokens") is not None else prior_in,
            "out": model.get("price1mOutputTokens") if model.get("price1mOutputTokens") is not None else prior_out,
            "numeric": numeric,
            "numeric_fields": numeric_fields,
            "field_inventory": field_inventory,
            "source": {
                "slug": name,
                "url": source_url,
                "fetched_at": fetched_at,
                "payload_sha256": hashlib.sha256(html.encode()).hexdigest(),
                "task_fields": sorted(tasks),
            },
        }
        if tasks:
            variants[effort]["tasks"] = tasks
        # AA publishes the licence of every model it scores. It is copied
        # verbatim and never inferred: a model whose page leaves the field out
        # is reported as unknown rather than being filed under either side of
        # the open-weight split.
        if isinstance(model.get("isOpenWeights"), bool):
            variants[effort]["open_weights"] = model["isOpenWeights"]
        licence = model.get("licenseName")
        if isinstance(licence, str) and licence.strip():
            variants[effort]["license"] = licence.strip()
    return variants, listed


# The Decision Index uses its own model pages and slugs, and a gateway name is not
# always the AA slug (a free tier is the same model as its base, and a few names
# differ outright). Nothing is written down here: ``aliases`` is the caller's map,
# so a correction is data an operator can edit rather than a code change. An
# unknown name is looked up under its own slug, which is what AA does.
_DECISION_SCORE = re.compile(
    r"scores ([\d.]+) on the Artificial Analysis Decision Index"
)
_DECISION_COST = re.compile(r"costs \$([\d,.]+) per 1M tasks")
_DECISION_TIME = re.compile(r"At ([\d.]+) ms per task")
_DECISION_PRICE = re.compile(
    r"Pricing for .*? is \$([\d.]+) per 1M input tokens"
)


def decision_slug(name: str, aliases: dict | None = None) -> str:
    """AA's Decision Index slug for a gateway model name.

    ``aliases`` maps a gateway model to the base model whose AA page should be
    borrowed when the model has none of its own. It is the only source of
    mapping: the code names no model.
    """
    base = str(name).removesuffix(":free")
    if aliases:
        base = str(aliases.get(base, base)).removesuffix(":free")
    return base


def _number(pattern, text: str) -> float | None:
    """Parse one finite decimal from an AA prose pattern."""
    match = pattern.search(text)
    if not match:
        return None
    try:
        return float(match.group(1).replace(",", ""))
    except ValueError:
        return None


def parse_decision_page(html: str) -> dict:
    """Decision Index score, cost and time from one AA model page.

    AA renders these as prose (``scores 60 on ...``), not inside the comparison
    array, so the prose is the stable part to read. A page that renders only on
    the client raises ``missing_score`` instead of silently scoring zero.
    """
    score = _number(_DECISION_SCORE, html)
    if score is None:
        raise LayoutError("missing_score")
    return {
        "score": score,
        "cost_per_million_tasks": _number(_DECISION_COST, html),
        "time_per_task_ms": _number(_DECISION_TIME, html),
        "input_price_per_million": _number(_DECISION_PRICE, html),
    }


def get_decision_scores(
    names,
    cache: dict,
    *,
    base: str = DECISION_BASE,
    ttl: float = DEFAULT_TTL,
    force: bool = False,
    fetch=None,
    aliases: dict | None = None,
) -> tuple[dict[str, dict], dict[str, str]]:
    """``({gateway name: entry}, {name: reason})`` from AA's Decision Index.

    Scores are cached by AA slug for the same week as the Intelligence Index. A
    404 is a model AA does not score; a layout break keeps any stale score
    rather than demoting the model to unmeasured on a transient page change.
    """
    fetch = fetch or fetch_page
    found: dict[str, dict] = {}
    errors: dict[str, str] = {}
    now = time.time()
    for name in dict.fromkeys(names):
        slug = decision_slug(name, aliases)
        entry = cache.get(slug)
        entry_ttl = NEGATIVE_TTL if entry and entry.get("score") is None else ttl
        if not force and entry and now - entry.get("fetched", 0) < entry_ttl:
            if entry.get("score") is not None:
                found[name] = entry
            elif entry.get("error"):
                errors[name] = entry["error"]
            continue
        try:
            parsed = parse_decision_page(fetch(base + slug))
        except LayoutError as error:
            if entry and entry.get("score") is not None:
                found[name] = entry
            errors[name] = str(error)
            continue
        except urllib.error.HTTPError as error:
            code = error.code
            error.close()
            if code == 404:
                cache[slug] = {
                    "fetched": now, "score": None, "error": "no_aa_entry",
                }
                errors[name] = "no_aa_entry"
            else:
                errors[name] = "fetch_error"
            continue
        except Exception:
            errors[name] = "fetch_error"
            continue
        cache[slug] = {"fetched": now, **parsed}
        found[name] = cache[slug]
    return found, errors


def fetch_page(url: str, timeout: float = 20) -> str:
    """Fetch one AA page with a bounded timeout."""
    req = urllib.request.Request(url, headers={"User-Agent": "auto-router-pool/1"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read().decode("utf-8", "replace")


def cache_complete(cache: dict) -> bool:
    """Whether every cached population entry is settled under the current schema.

    An entry is settled when it was parsed at the current schema, or when a
    refetch at this schema confirmed AA no longer publishes the page (a 404 with
    no single renamed page in a sitemap read during that refetch). A withdrawn
    page can never reach the current schema, so without the second clause one
    retired model would defer the base form forever. A transient failure (5xx,
    429, network) or a sitemap that could not be read then sets no mark and
    keeps blocking.
    """
    entries = list((cache or {}).values())
    return bool(entries) and all(
        isinstance(entry, dict)
        and "unscored_at" not in entry
        and "upgraded_from" not in entry
        and (
            entry.get("absent_schema", 0) >= CACHE_SCHEMA
            or (
                entry.get("schema", 1) >= CACHE_SCHEMA
                and isinstance(entry.get("variants"), dict)
                and bool(entry.get("variants"))
            )
        )
        for entry in entries
    )


def refresh_stale(cache: dict, *, base: str = DEFAULT_BASE, fetch=fetch_page,
                  ttl: float = DEFAULT_TTL) -> int:
    """Refetch cached entries whose shape predates the current parser.

    A model that is blocked, retired or unroutable is never handed to
    ``get_variants`` during a tick, so its old entry would keep answering for it
    forever: the coverage audit would call its licence unknown when the page has
    published one all along. The schema bump is what says "this entry cannot
    answer", and this is where that is acted on. Only entries that cannot answer
    are fetched, so a cache at the current schema costs no traffic.

    An entry whose absence was confirmed at this schema (``absent_schema``) is
    settled too, so this background migration does not repeatedly refetch it.
    A normal lookup retries after the negative-cache TTL; a forced lookup always
    retries. A successful fetch replaces the entry and drops the mark.
    """
    # An upgraded entry answers at once but still owes its refetch: the rows an
    # older parser dropped are not in the cache to upgrade. That debt is paid
    # ``UPGRADE_REFETCH_PER_TICK`` pages at a time, oldest first.
    upgrade_cache(cache)
    stale = [
        slug for slug, entry in (cache or {}).items()
        if isinstance(entry, dict)
        and "variants" in entry
        and entry.get("schema", 1) < CACHE_SCHEMA
        and entry.get("absent_schema", 0) < CACHE_SCHEMA
    ]
    entries = [(slug, entry) for slug, entry in (cache or {}).items()
               if isinstance(entry, dict) and "variants" in entry]
    owing = sorted(
        (item for item in entries
         if item[1].get("schema", 1) >= CACHE_SCHEMA and "upgraded_from" in item[1]),
        key=lambda item: (item[1].get("refetch_tried") or 0, item[1].get("fetched") or 0),
    )
    due = [slug for slug, _ in owing[:UPGRADE_REFETCH_PER_TICK]]
    for slug in due:
        cache[slug]["refetch_tried"] = time.time()
    stale += due
    # One sitemap read per refresh, and only when some page answers 404: it is
    # the evidence that a 404 is a withdrawal, so it is read now, not recalled.
    @memoize
    def current_index() -> set[str]:
        """Share one fresh result, even on failure, across every stale page."""
        return current_model_index(fetch, site_root(base))

    for slug in stale:
        get_variants(
            slug, cache, base=base, ttl=ttl, force=True, fetch=fetch,
            current_index=current_index,
        )
    # Count what actually moved to the current schema: a fetch that failed leaves
    # the entry stale and is retried next tick, and reporting it as refetched
    # would hide that. In-place upgrades are ``upgrade_cache``'s count.
    return sum(
        1 for slug in stale
        if (cache.get(slug) or {}).get("schema", 1) >= CACHE_SCHEMA
        and "upgraded_from" not in (cache.get(slug) or {})
    )


def get_variants(
    slug: str,
    cache: dict,
    *,
    base: str = DEFAULT_BASE,
    ttl: float = DEFAULT_TTL,
    force: bool = False,
    fetch=fetch_page,
    current_index=None,
    _retry=False,
):
    """Return ``(variants, error)``; cached numbers are reused inside ``ttl``.

    ``current_index`` is a zero-argument callable returning a sitemap slug set
    read now (empty when the read failed); it defaults to one read through
    ``fetch``. Only that read can certify a 404 as a withdrawal. A confirmed
    withdrawal returns no routing variants for at most ``NEGATIVE_TTL``, then
    retries; a forced lookup always retries. Historical variants remain in the
    cache as measurement evidence. A renamed page is tried once (``_retry``),
    never followed recursively through aliases.
    """
    entry = cache.get(slug)
    unscored = isinstance(entry, dict) and "unscored_at" in entry
    if unscored and not force and isinstance(entry, dict):
        checked = entry.get("unscored_at")
        if (entry.get("unscored_base") == site_root(base)
                and isinstance(checked, (int, float)) and _finite(checked)
                and 0 <= time.time() - checked < min(ttl, NEGATIVE_TTL)):
            return {}, "aa_unscored"
    absent = isinstance(entry, dict) and entry.get("absent_schema", 0) >= CACHE_SCHEMA
    if absent and not force and isinstance(entry, dict):
        checked = entry.get("absent_fetched")
        if (entry.get("absent_base") == site_root(base)
                and isinstance(checked, (int, float)) and _finite(checked)
                and 0 <= time.time() - checked < min(ttl, NEGATIVE_TTL)):
            return {}, "no_aa_entry"
    if isinstance(entry, dict) and "variants" in entry and not absent and not unscored:
        _upgrade(entry)
    # A redirect's own variants are a copy from when it was resolved; the
    # published entry is the one later fetches keep current, so a fresh one is
    # read through. Once that goes stale the registered URL is tried again, so a
    # name that starts serving its own page is noticed.
    target = (entry.get("resolved_slug") or entry.get("resolved_to")) if isinstance(entry, dict) else None
    followed = cache.get(target) if isinstance(target, str) else None
    target_absent = (
        isinstance(followed, dict)
        and followed.get("absent_schema", 0) >= CACHE_SCHEMA
        and followed.get("absent_base") == site_root(base)
    )
    if (
        not force
        and not absent
        and not unscored
        and isinstance(target, str)
        and isinstance(followed, dict)
        and not target_absent
        and "variants" in followed
        and followed.get("schema", 1) >= CACHE_SCHEMA
        and time.time() - followed.get("fetched", 0) < ttl
    ):
        _resolved.setdefault(slug, target)
        return followed["variants"], None
    if (
        not force
        and not absent
        and not unscored
        and not target_absent
        and entry
        and entry.get("schema", 1) >= CACHE_SCHEMA
        and time.time() - entry["fetched"] < ttl
    ):
        if isinstance(target, str) and target and target != slug:
            _resolved[slug] = target
        return entry["variants"], None

    try:
        source_url = base + slug
        fetched_at = time.time()
        page = fetch(source_url)
        variants, listed = parse_page(
            page, slug, source_url=source_url, fetched_at=fetched_at
        )
    except LayoutError:
        return (entry["variants"] if entry and not absent and not unscored else {}), "missing_array"
    except urllib.error.HTTPError as error:
        code = error.code
        error.close()
        prior = entry["variants"] if entry and not absent and not unscored else {}
        if code != 404:
            return prior, "fetch_error"

        root = site_root(base)
        if current_index is None:
            current_index = memoize(lambda: current_model_index(fetch, root))
        if isinstance(entry, dict) and entry.get("absent_base") != root:
            # A cached negative from another host cannot describe this provider.
            entry.pop("absent_schema", None)
            entry.pop("absent_fetched", None)
            entry.pop("absent_base", None)

        def follow(target):
            """Pin one rename and share the fresh sitemap with its retry."""
            found, failure = get_variants(
                target, cache, base=base, ttl=ttl, force=True, fetch=fetch,
                current_index=current_index, _retry=True,
            )
            if failure is None and target in cache:
                _resolved[slug] = target
                cache[slug] = {**cache[target], "resolved_slug": target}
            if failure == "aa_unscored":
                if isinstance(entry, dict):
                    entry.pop("upgraded_from", None)
                target_entry = cache.get(target)
                if isinstance(target_entry, dict):
                    if not target_entry.get("variants") and isinstance(entry, dict):
                        cache[slug] = {**entry, "resolved_slug": target,
                                       "unscored_at": time.time(), "unscored_base": root}
                    else:
                        alias_entry = {**target_entry, "resolved_slug": target,
                                       "unscored_at": target_entry.get("unscored_at", time.time()),
                                       "unscored_base": target_entry.get("unscored_base", root)}
                        alias_entry.pop("upgraded_from", None)
                        cache[slug] = alias_entry
                return {}, failure
            if failure == "no_aa_entry":
                return {}, failure
            return found or prior, failure

        # A cached rename is a hint, never evidence of withdrawal. A retry
        # cannot follow another cached rename back to the original slug.
        attempted = None
        note = None
        if not _retry:
            index = model_index(base=root, current_index=current_index)
            attempted, note = resolve_slug(slug, index)
            if attempted and attempted != slug:
                found, failure = follow(attempted)
                if failure != "no_aa_entry":
                    return found, failure

        current = current_index()
        if not current:
            return prior, "aa_ambiguous" if note == "ambiguous" else "fetch_error"
        published, note = resolve_slug(slug, current)
        if published == slug:
            # The page and this host's current sitemap disagree. Retry later.
            return prior, "fetch_error"
        if published and not _retry:
            if published != attempted:
                return follow(published)
            return {}, "no_aa_entry"
        if not published:
            # No unique replacement. Preserve the old scores but settle the
            # schema debt and do not resurrect a withdrawn alias on restart.
            _resolved.pop(slug, None)
            if isinstance(entry, dict):
                entry["absent_schema"] = CACHE_SCHEMA
                entry["absent_fetched"] = time.time()
                entry["absent_base"] = root
                entry.pop("upgraded_from", None)
                entry.pop("unscored_at", None)
                entry.pop("unscored_base", None)
                entry.pop("resolved_slug", None)
                entry.pop("resolved_to", None)
        return {}, "aa_ambiguous" if note == "ambiguous" else "no_aa_entry"
    except Exception:
        return (entry["variants"] if entry and not absent and not unscored else {}), "fetch_error"

    if not variants:
        # Two different facts share the empty result: AA lists the model but has
        # not scored it, or the page carries no entry for this name at all. Only
        # the first is a published-but-unscored model.
        if listed:
            if not isinstance(entry, dict):
                entry = {"fetched": time.time(), "schema": CACHE_SCHEMA, "variants": {}}
                cache[slug] = entry
            entry["unscored_at"] = time.time()
            entry["unscored_base"] = site_root(base)
            entry.pop("upgraded_from", None)
        return {}, ("aa_unscored" if listed else "no_aa_entry")
    refreshed = {
        "fetched": time.time(), "schema": CACHE_SCHEMA, "variants": variants,
    }
    # The name now serves its own page, so an earlier redirect no longer holds.
    _resolved.pop(slug, None)
    cache[slug] = refreshed
    return variants, None

# AA's own URL space, used only to *resolve* a name to a page. The gateway
# registers a provider's identifier (``nemotron-3.5-super-vl-120b-a12b``) while
# AA publishes a page per comparison entry (``nemotron-3-5-super-vl``); requiring
# the two to be equal made a registered model look unmeasured.
INDEX_TTL = 24 * 3600
_index_cache: dict[str, tuple[float, set[str]]] = {}


def _cached_slugs(base: str) -> tuple[float, set[str]]:
    """Read the timestamp and validated model-page slugs from one host snapshot."""
    fetched, slugs = _index_cache.get(base, (0.0, set()))
    if not isinstance(slugs, set) or not all(isinstance(x, str) for x in slugs):
        return 0.0, set()
    return fetched, {slug for slug in slugs if _is_model_page(slug)}


# ``registered -> published`` for the slugs this process had to look up, so the
# tick can report "the page is under another name" instead of leaving the reader
# to conclude AA never scored the model.
_resolved: dict[str, str] = {}


def remember_resolutions(cache: dict) -> None:
    """Restore ``registered -> published`` from redirect entries a past tick cached."""
    for slug, entry in (cache or {}).items():
        target = (entry.get("resolved_slug") or entry.get("resolved_to")) if isinstance(entry, dict) else None
        if isinstance(target, str) and target and target != slug:
            _resolved.setdefault(slug, target)


def resolved_slugs() -> dict[str, str]:
    """Registered names that AA publishes under a different slug."""
    return dict(_resolved)


def resolved_slug(slug: str) -> str:
    """Canonical AA slug for a lookup, including resolved provider names."""
    return _resolved.get(slug, slug)


def _is_model_page(slug: str) -> bool:
    """Whether a ``/models/<slug>`` entry is a model page and not a creator one.

    The sitemap lists ``/models/nvidia`` alongside ``/models/nvidia-...``, and the
    prefix rule below would read a registered ``nvidia-nemotron-nano-3-30b`` as an
    extension of the creator overview. The existing creator-disambiguation rule
    requires a hyphenated slug. Nested provider/benchmark URLs are not model
    identity pages and cannot enter resolution or its cached index.
    """
    return "-" in slug and "/" not in slug


def model_index(fetch=fetch_page, ttl: float = INDEX_TTL,
                base: str = "https://artificialanalysis.ai", *, current_index=None) -> set[str]:
    """Every ``/models/<slug>`` AA publishes, cached for ``ttl``.

    The sitemap is the one listing that is complete: the models page ships a
    partial, paginated payload. An unreadable sitemap yields the previous index
    rather than an empty one, because "no slugs" would turn every model into
    ``no_aa_entry``.
    """
    base = site_root(base)
    fetched, cached = _cached_slugs(base)
    if isinstance(fetched, (int, float)) and time.time() - float(fetched) < ttl and cached:
        return cached
    fresh = current_index() if current_index is not None else current_model_index(fetch, base)
    return fresh or cached


def site_root(base: str) -> str:
    """The host root a ``/models/`` page base belongs to, where its sitemap is.

    ``AA_BASE`` can point at a mirror, with or without a path prefix; a 404
    from that host is judged against that host's sitemap, never the public one.
    """
    return "/".join(str(base).rstrip("/").split("/")[:3])


def current_model_index(fetch=fetch_page,
                        base: str = "https://artificialanalysis.ai") -> set[str]:
    """AA's model slugs from a sitemap read made now; empty when it failed.

    ``model_index`` may answer from a cached or fallback index, which is right
    for following a rename but cannot prove that a page is gone. This one never
    recalls: an empty result means "not verified this time". A successful read
    also refreshes the cached index.
    """
    base = site_root(base)
    try:
        xml = fetch(base + "/sitemap.xml")
    except urllib.error.HTTPError as error:
        error.close()
        return set()
    except Exception:
        return set()
    if not isinstance(xml, str):
        return set()
    # A truncated or interleaved response lists models but is not the full
    # sitemap; treating it as current could mark a live model withdrawn. Only
    # a document that parses as XML counts as read, which also admits a
    # trailing comment, and only a sitemap whose root is ``urlset`` counts.
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return set()
    if root.tag.rsplit("}", 1)[-1] != "urlset":
        return set()
    # The document may prefix its tags with a namespace (``<sm:loc>``), which
    # the literal-tag extraction would miss and leave the index empty. Only a
    # page location counts: ``<image:loc>`` shares the local tag name but
    # names a picture in the image extension's namespace, and a picture path
    # carrying ``/models/`` must not enter the index, or a 404 lookup would
    # follow it as if it were a renamed model page. Deriving the expected tag
    # from the root's own name accepts a prefixed or bare ``loc`` and never
    # the image extension's.
    loc_tag = root.tag[:-len("urlset")] + "loc"
    slugs = {elem.text.split("/models/", 1)[1] for url in root
             for elem in url if elem.tag == loc_tag and elem.text
             and "/models/" in elem.text}
    slugs = {slug.strip("/") for slug in slugs if slug.strip("/")}
    slugs = {slug for slug in slugs if _is_model_page(slug)}
    if slugs:
        _index_cache[base] = (time.time(), slugs)
    return slugs


def resolve_slug(name: str, index: set[str]) -> tuple[str | None, str | None]:
    """``(slug, note)`` for a registered name against AA's published pages.

    ``note`` is ``None`` for an exact hit, ``"resolved"`` when one published
    slug is an extension of the other, and ``"ambiguous"`` when several are --
    a quantised pair (``-4gb`` / ``-q4km``) is not the same model, so the caller
    reports the ambiguity instead of picking one.
    """
    # A creator overview page is not a score page even when it is in the index.
    index = {slug for slug in index if _is_model_page(slug)}
    if name in index:
        return name, None
    # Two shapes are the same page: AA may append qualifiers (a size, a
    # quantisation) to the name the gateway registered, or prefix the creator
    # (``nvidia-``) because the bare name is what the registry carries.
    candidates = {
        slug for slug in index
        if slug.startswith(name + "-")
        or name.startswith(slug + "-")
        or slug.endswith("-" + name)
    }
    if len(candidates) == 1:
        return candidates.pop(), "resolved"
    if len(candidates) > 1:
        return None, "ambiguous"
    return None, None
