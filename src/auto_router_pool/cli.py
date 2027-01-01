"""Command line entry point.

Nothing environment-specific is baked in: ports, model family, micro models and
the state directory all come from flags or environment variables, so this file
is safe to publish and reusable against any OpenAI-compatible catalogue. A
separate catalogue proxy (CLIProxyAPI) is optional: without one, candidate ids
come from LiteLLM's own catalogue.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import json
import os
import sys
import time
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import (
    aa,
    contracts,
    coverage,
    jsonstore,
    linking,
    operator_bans,
    parameter_sources,
    quality_evidence,
    rate_limit,
    refusal,
    response_guard,
    retirements,
    tool_sources,
    tool_verify,
    tuning,
)
from .psychometrics import link, load_base_form, scale_report
from .plandiff import price_source, role_feasibility, tier_diff
from .calibrate import calibrate as calibrate_effort, measure_limits
from .limits import MIN_MINUTES, MIN_TURNS, WINDOW_SECONDS, apply_limits
from .limits import usable_capacity
from . import policy
from .limits import is_router
from .limits import is_router as limits_is_router
from .apply import apply as apply_changes
from .apply import (
    DECISION_CLASSIFIER,
    auto_fallback_edges,
    backup,
    classifier_drift,
    classifier_reasoning_effort,
    clear_auto_fallback,
    context_drift,
    effort_supports,
    ensure_tier_fallbacks,
    plan,
    routing_check,
    smoke,
    suffix_drift,
    tier_integrity,
    validate,
)
from .assign import (
    anchor_scores,
    cost as rung_cost,
    efficiency,
    place,
    require_role_optimizer,
    resolution,
    roles,
    schedule,
    set_reasoning_multipliers,
    quota_multiplier,
    set_token_mix,
    traffic_mix,
    unreliable,
    variant_witnesses,
)
from .catalog import sync as sync_catalog
from .catalog import sync_batch
from .client import (
    Client,
    RegistryReader,
    deployment_health,
    deployment_health_detail,
    models,
    probe,
    probe_classifier_rubric,
    probe_decision_choice,
    probe_with_usage,
    verify_deployment,
)
from .catalog import reconcile_pending_removals
from .dedupe import run as dedupe_run
from .extra_catalogs import sync_all as sync_provider_catalogs
from .limits import router_names as discover_router_names
from .maintenance import (
    case_normalize_pass,
    chat_only_transport_pass,
    context_sync_pass,
    cooldown_lookup,
    effort_suffix_pass,
    exempt_router_cooldowns,
    health_report,
    output_cap_pass,
    price_sync_pass,
    prompt_cache_drop_pass,
    provider_prefix_pass,
    rename_numeric_suffix_groups,
    repair_cooldowns,
    router_metadata_pass,
    routing_suffix_pass,
)
from .modality_benchmarks import load as load_modality_benchmarks
from .pool import (
    MIN_INPUT_TOKENS,
    batch_models,
    changed_scores,
    chat_capable,
    classifier_candidates,
    classifier_demand_rpm,
    decision_candidates,
    decision_catalog,
    decision_models,
    declared_free_models,
    fingerprint,
    flaky_deployments,
    free_gaps,
    free_models,
    group_rpm_capacity,
    group_state,
    input_window,
    live_units,
    media_plan,
    mode_report,
    pick_default,
    pick_micro,
    score_hashes,
    select_classifier,
    single_unit_groups,
    stable_deployments,
    unavailable_groups,
)
from .quarantine import (
    CLIPROXY_CREDENTIAL,
    TRIAGE_MARKER,
    blocked_recovery_sweep,
    budget_sweep,
    cliproxy_model_owners,
    CLIPROXY_PAUSE_DELAYS,
    cliproxy_recovery_sweep,
    decision_failure_stats_from_report,
    failure_stats_from_report,
    heal_stuck_cliproxy_cooldowns,
    health_many,
    in_use_models,
    live_failure_sweep,
    oauth_exhausted_deployment_ids,
    probe_cliproxy_oauth_quotas,
    recent_routes,
    recent_traffic,
    spend_failure_report,
    unhealthy_classifier_groups,
    unhealthy_decision_groups,
    verify_deployments,
)
from .quarantine import sweep as quarantine_sweep
from .registry import ensure_guests, load_guests, registered
from .tiers import (
    FRONTIER, FRONTIER_LOW, ROUTERS, TASK_DIMENSIONS, TIER_CONTRACTS,
    T_CODE, T_CODE_LOW, T_OPS, TIER_DIMENSIONS, TIER_FLOORS, dimension_map,
    enforced_contract, fill_missing_tiers, member_name, policies, publishable,
    redundant, routers,
    survivor,
    task_anchor_gaps as missing_task_anchor_dimensions,
)


def default_home() -> Path:
    """Resolve the configured state directory or the user-local default."""
    override = os.environ.get("AUTO_POOL_HOME")
    if override:
        return Path(override)
    return Path.home() / ".local" / "state" / "auto-router-pool"


@dataclass
class Settings:
    """Runtime endpoints, evidence paths and credentials loaded after the env file."""
    litellm_base: str = "http://127.0.0.1:4000"
    cliproxy_base: str = "http://127.0.0.1:8317"
    aa_base: str = aa.DEFAULT_BASE
    aa_ttl: float = aa.DEFAULT_TTL
    micro: tuple[str, ...] = ()
    home: Path = field(default_factory=default_home)
    key: str = ""
    cpkey: str = ""
    quality_config: Path | None = None

    @classmethod
    def from_env(cls, env_file: Path | None = None):
        """Load runtime configuration without overriding existing process variables."""
        load_env(env_file)
        return cls(
            litellm_base=os.environ.get("LITELLM_BASE", cls.litellm_base),
            cliproxy_base=os.environ.get("CLIPROXY_BASE", cls.cliproxy_base),
            aa_base=os.environ.get("AA_BASE", cls.aa_base),
            aa_ttl=float(os.environ.get("AA_TTL", cls.aa_ttl)),
            key=os.environ.get("LITELLM_MASTER_KEY", ""),
            cpkey=os.environ.get("CPAPI_API_KEY", ""),
            quality_config=(Path(path) if (path := os.environ.get("AUTO_POOL_QUALITY_CONFIG")) else None),
        )


def load_env(path: Path | None = None):
    """Read KEY=VALUE pairs without overwriting the real environment."""
    source = path or os.environ.get("AUTO_POOL_ENV_FILE")
    if not source:
        return
    path = Path(source)
    if not path.exists():
        raise SystemExit(f"env file not found: {path}")
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        os.environ.setdefault(name.strip(), value.strip())


def filtered(names, prefix: str = "", suffixes=(), exclude=()) -> list[str]:
    """Direct model ids, optionally narrowed by name prefix and suffix.

    Managed routers and internal advisory groups are never candidates, whichever
    catalogue they came from.
    """
    from .tiers import ROUTERS

    allowed = tuple(suffixes)
    excluded = set(exclude or ())
    found = []
    for name in names:
        if not name or name in ROUTERS or name in excluded or "/" in name or name.startswith("__"):
            continue
        if prefix and not name.startswith(prefix):
            continue
        if allowed and not name.endswith(allowed):
            continue
        found.append(name)
    return sorted(set(found))


# Catalogue-sync failures that mean a withdrawal could not be settled durably:
# the run stops and keeps its retry marker rather than planning around them.
REMOVAL_STOP_ERRORS = frozenset({
    "removal_ledger_unconfirmed", "removal_reconciliation_failed",
    "removal_journal_unreadable",
})


def discover(
    client: RegistryReader,
    prefix: str = "",
    suffixes=(),
    aliases=None,
    router_names=None,
) -> list[str]:
    """Catalogue model ids from an optional catalogue proxy."""
    from .tiers import ROUTERS

    payload = client.get("/v1/models")
    redirected = set(aliases or ())
    excluded = set(ROUTERS) if router_names is None else set(router_names)
    entries = payload.get("data")
    if not isinstance(entries, list):
        return []
    return filtered(
        [name for item in entries if isinstance(item, dict)
         if isinstance(name := item.get("id"), str) and name not in redirected],
        prefix, suffixes, exclude=excluded,
    )


def active_excluded_models(rows, retired=(), removed=()) -> set[str]:
    """Exclude retired groups and removed groups absent from live deployments."""
    live_groups = {
        str(row.get("model_name")) for row in rows if row.get("model_name")
    }
    return set(retired) | (set(removed) - live_groups)


def exploration_groups(names, candidates, reachable, stealth, free, rows,
                       catalog=None) -> list[str]:
    """Discover bounded unmeasured routes that answered this run's chat probe.

    Reachability, rather than catalogue presence, keeps withdrawn stealth
    listings and exhausted free credentials out of the exploration report. The
    result is never published into production tier maps.
    """
    return sorted(
        name for name in names
        if name not in candidates
        and name in reachable
        and (name in stealth or name in free)
        and chat_capable(rows, name, catalog)
    )


def _aa_slug(name: str, base_models: dict | None = None) -> str:
    """Resolve a registered group's configured benchmark identity to its slug."""
    base = (base_models or {}).get(name, name)
    return str(base).removesuffix(":free").split("/")[-1].replace(".", "-")


def reference_population(cache, candidates, aliases=None, base_models=None) -> dict:
    """Model-level union of cached and measured ladders, excluding redirects."""
    redirected = set(aliases or ())
    alias_slugs = {
        _aa_slug(name): _aa_slug(str(target))
        for name, target in (aliases or {}).items() if target
    }
    redirected_slugs = {_aa_slug(name) for name in redirected}
    population = {}
    for slug, entry in (cache or {}).items():
        if not isinstance(entry, dict) or slug in redirected_slugs:
            continue
        # An AA redirect copies its target's variants at resolution time; the
        # target's own entry is the current one. Redirects may carry the legacy
        # ``resolved_to`` mark or the current ``resolved_slug`` mark.
        if (isinstance(cache.get(entry.get("resolved_to")), dict)
                or isinstance(cache.get(entry.get("resolved_slug")), dict)):
            continue
        canonical = alias_slugs.get(slug) or slug
        population.setdefault(aa.resolved_slug(canonical), entry.get("variants") or {})
    for name, variants in (candidates or {}).items():
        if name in redirected:
            continue
        population.setdefault(
            aa.resolved_slug(_aa_slug(name, base_models)), variants
        )
    return population


def catalogue(rows: list[dict], prefix: str = "", suffixes=(),
              aliases=None) -> list[str]:
    """Candidate ids from LiteLLM's own catalogue, used when no proxy is set.

    A row carrying a complexity router config is a router rather than a model,
    so it is never a candidate however it is named. A name in
    ``model_group_alias`` is a redirect, not a deployment: LiteLLM serves it
    from the target group, so probing it would only measure the target a second
    time and could put a retired name back into a router tier.
    """
    redirected = set(aliases or ())
    names = [
        row["model_name"]
        for row in rows
        if not is_router(row)
        and row["model_name"] not in redirected
    ]
    return filtered(names, prefix, suffixes)


def probed_classifier(litellm, rows, candidates, floor, *, unavailable, status, **kwargs):
    """Select an LLM classifier that a live rubric probe proves can classify.

    The quality solve ranks groups by measured index and price; it cannot see
    that the winning group is blocked, rate limited, or too slow, and the
    router then falls back on every request while the plan looks applied.
    Each selected group is therefore asked a real rubric question at its
    published effort. A group that fails is banned for this run and the
    solve runs again, so classification degrades to the next cheapest
    sufficient group instead of to no classification at all.
    """
    banned = set(unavailable or ())
    attempts = []
    note = {}
    for _ in range(8):
        model, note = select_classifier(
            rows, candidates, floor, unavailable=banned, **kwargs
        )
        if not model:
            return None, {**note, "probe_attempts": attempts}
        ok, reason, effort = probe_classifier_rubric(
            litellm, model, classifier_reasoning_effort(rows, model)
        )
        attempts.append(
            {"model": model, "ok": ok, "reason": reason, "effort": effort}
        )
        if ok:
            return model, {**note, "effort": effort, "probe_attempts": attempts}
        status[model] = f"classifier_{reason}"
        banned.add(model)
    return None, {
        **note,
        "capacity_status": "infeasible",
        "capacity_relaxed": False,
        "infeasible_constraint": "classifier_probe",
        "probe_attempts": attempts,
    }

def unavailable_chat(litellm, names, in_use: AbstractSet[str] | None = frozenset()):
    """Chat solvers that failed a probe for a reason a re-plan can fix.

    A model whose provider says it is not a chat model is not down, and no
    re-plan will make it answer a chat turn, so it must not make the watcher
    look like it saw a catalogue change on every tick. A model serving real
    traffic right now is not down either: the probe lost a race, and re-planning
    away from it would move live traffic for no reason. ``in_use=None`` means
    the traffic log was unreadable, which is treated the same way.
    """
    failed = []
    for name in names:
        ok, reason = probe(litellm, name)
        if ok or reason == "not_chat":
            continue
        if in_use is None or name in in_use:
            continue
        failed.append(name)
    return failed


def chat_solvers(rows: list[dict], aliases=None, catalog: dict | None = None) -> list[str]:
    """Selected models a chat probe can actually judge.

    A media tier is answered by its own modality, and an embedding or decision
    group has no chat turn at all; probing either one can only fail and would
    make the watcher look like it saw a catalogue change on every tick.
    """
    return [
        name for name in selected_models(rows, aliases)
        if chat_capable(rows, name, catalog)
    ]


def selected_models(rows: list[dict], aliases=None) -> list[str]:
    """Models the managed routers currently hand requests to."""
    redirected = set(aliases or ())
    names: set[str] = set()
    for row in rows:
        if not is_router(row):
            continue
        config = (row.get("litellm_params") or {}).get("complexity_router_config") or {}
        for tier_names in (config.get("tiers") or {}).values():
            names.update(name for name in tier_names if name not in redirected)
    return sorted(names)


def router_defaults(rows: list[dict]) -> set[str]:
    """Default models of the managed routers: the path an unclassified request takes."""
    names: set[str] = set()
    for row in rows:
        if not is_router(row):
            continue
        params = row.get("litellm_params") or {}
        config = params.get("complexity_router_config") or {}
        for value in (config.get("default_model"),
                      params.get("complexity_router_default_model")):
            if value:
                names.add(str(value))
    return names


def role_reasoning_evidence(rows: list[dict]) -> dict[str, float | None]:
    """Map explicit reasoning capability metadata to 1/0/unknown."""
    inventory = contracts.inventory(rows)
    return {
        name: contracts.group_reasoning_evidence(inventory.get(name))
        for name in {row["model_name"] for row in rows if row.get("model_name")}
    }


def role_tool_evidence(rows: list[dict]) -> dict[str, float | None]:
    """Map verified tool evidence to the role LP's 1/0/unknown coefficient."""
    inventory = contracts.inventory(rows)
    tools: dict[str, float | None] = {}
    for name in {row["model_name"] for row in rows if row.get("model_name")}:
        state = contracts.group_tool_evidence(inventory.get(name))
        if state == contracts.SUPPORTED:
            tools[name] = 1.0
        elif state == contracts.UNSUPPORTED:
            tools[name] = 0.0
        else:
            tools[name] = None
    return tools


def role_tool_requirements() -> dict[str, bool]:
    """Derive role tool rows from the contracts of the tiers they serve."""
    role_tiers = {
        "premium": (FRONTIER, "REASONING"),
        "primary": (T_CODE, T_OPS, "MEDIUM", "COMPLEX", "REASONING"),
        "runner_up": (T_CODE, T_OPS, "MEDIUM", "COMPLEX", "REASONING"),
        "budget": (),
    }
    return {
        role: any(
            (contract := enforced_contract(router, tier)) is not None
            and contract.get("tools") == contracts.TOOLS_REQUIRED
            for router in ROUTERS
            for tier in tiers
        )
        for role, tiers in role_tiers.items()
    }


def apply_preview_tool_evidence(rows: list[dict], report: dict) -> None:
    """Overlay this run's verified probe answers onto in-memory rows only.

    Preview must solve against the evidence it just measured without writing to
    the gateway. Unknown answers remain unresolved, while card claims are never
    promoted unless the probe produced a verified supported/unsupported result.
    """
    by_deployment: dict[str, list[dict]] = {}
    for row in rows:
        dep_id = (row.get("model_info") or {}).get("id")
        if dep_id:
            by_deployment.setdefault(str(dep_id), []).append(row)
    for patch in report.get("patches") or ():
        if patch.get("status") not in (contracts.SUPPORTED, contracts.UNSUPPORTED):
            continue
        matched_rows = by_deployment.get(str(patch.get("deployment")))
        if not matched_rows:
            continue
        record = dict(patch.get("model_info", {}).get("tool_calling") or {})
        if record.get("verified") is True:
            for row in matched_rows:
                row.setdefault("model_info", {})["tool_calling"] = dict(record)


def filter_excluded_models(names, excluded, rows, retired=()) -> list[str]:
    """Remove retired groups even when their deployment row remains registered.

    Entries in ``excluded`` are removed only when the registry has no surviving
    deployment for that group (the 404 removal ledger is deployment-scoped).
    Entries in ``retired`` are removed unconditionally because the catalogue
    lifecycle says retirement withdraws the public group, not just one row.
    """
    live_groups = {row.get("model_name") for row in rows if row.get("model_name")}
    removed_groups = set(excluded) - live_groups
    retired_groups = set(retired)
    return [name for name in names if name not in removed_groups and name not in retired_groups]


def blocked_tier_members(rows: list[dict], aliases=None) -> list[str]:
    """Tier members whose every deployment is blocked right now.

    The gateway rejects a request that lands on a blocked deployment, so a tier
    that still names one is a routing error waiting for the request that picks
    it. Blocks are written by several jobs -- the quarantine sweeps, the
    maintenance and cooldown repairs, the live-fallback pass -- and a block is
    live the moment it is written while the tiers only change when a tick
    re-plans. This is the condition that makes the next tick re-plan instead of
    waiting for an unrelated catalogue change to hide it behind a fingerprint
    match.
    """
    states: dict[str, bool] = {}
    for row in rows:
        name = row["model_name"]
        alive = not (row.get("model_info") or {}).get("blocked")
        states[name] = states.get(name, False) or alive
    return sorted(
        name for name in selected_models(rows, aliases)
        if name in states and not states[name]
    )


def routing_result(routing: dict) -> tuple[str | None, list, list]:
    """Judge a routing check per router (#296).

    Returns ``(result, failed_routers, ok_routers)``. ``result`` is None when
    every router passed, ``routing_partial_failed`` when some passed and some
    failed, and ``routing_failed`` when none passed. Partial still fails the
    tick: it names the failed routers without erasing the proven ones, and
    it is never reported as success.
    """
    if "ok" not in routing or routing["ok"]:
        return None, [], list(routing.get("ok_routers") or [])
    entries = routing.get("routers") or []
    failed = routing.get("failed_routers") or [
        {"router": item.get("router"), "reason": item.get("reason")}
        for item in entries if not item.get("ok")
    ]
    proven = routing.get("ok_routers") or [
        item.get("router") for item in entries if item.get("ok")
    ]
    partial = routing.get("status") == "partial" or bool(proven and failed)
    return ("routing_partial_failed" if partial else "routing_failed"), failed, proven


def verification(litellm, rows: list[dict], catalog: dict | None = None) -> dict:
    """Live checks a plan cannot make: dispatch, tier integrity and settings."""
    routing = routing_check(litellm, routes=recent_routes(litellm), catalog=catalog)
    tiers = tier_integrity(rows)
    settings_report = tuning.tune(litellm)
    ok = bool(
        routing["ok"] and tiers["ok"] and "error" not in settings_report
    )
    return {
        "ok": ok,
        "routing": routing,
        "tier_integrity": tiers,
        "tuning": settings_report,
    }


def measured_pricing(rows, observed_usage, base_models) -> dict:
    """What the probes and the deployment metadata say about price.

    Three answers in one place, because the tier ordering needs all of them and
    they must agree on ``free``:

    * ``free``  -- groups that cost nothing. A measured zero-cost probe decides
      it; a positive measured cost vetoes it; a declaration fills the gap when
      the gateway had nothing to bill and sent no cost field.
    * ``measured`` -- the per-token cost the gateway actually billed.
    * ``scored_via`` -- groups whose benchmark ladder belongs to another model,
      so that ladder may score them but must not price them.
    """
    free = free_models(rows, observed_usage)
    for name in declared_free_models(rows):
        seen = observed_usage.get(name)
        if isinstance(seen, dict) and seen.get("free") is False:
            continue
        free.add(name)
    measured = {
        name: seen["price"] for name, seen in observed_usage.items()
        if isinstance(seen, dict) and isinstance(seen.get("price"), (int, float))
    }
    scored_via = {name for name, base in base_models.items() if base != name}
    return {"free": free, "measured": measured, "scored_via": scored_via}


def _rounded(value):
    """Round the report's numbers, keeping a measurement vector a vector."""
    if isinstance(value, dict):
        return {name: round(item, 2) for name, item in value.items()}
    return None if value is None else round(value, 2)


def load_json(path: Path) -> dict:
    """Read a JSON object, returning an empty object for absent or invalid data."""
    data = jsonstore.read(path, {})
    return data if isinstance(data, dict) else {}


def cliproxy_rate_limit_report(litellm, rows, settings, apply: bool) -> dict:
    """Track CLIProxyAPI rate-limit episodes and use upstream quota reset evidence."""
    credential = os.environ.get("CLIPROXY_CREDENTIAL", CLIPROXY_CREDENTIAL).strip()
    has_cliproxy = any(
        isinstance(row, dict)
        and (row.get("litellm_params") or {}).get("litellm_credential_name") == credential
        for row in rows
    )
    cooled = cooldown_lookup(rows)[0] if has_cliproxy else frozenset()
    return rate_limit.cliproxy_rate_limit_watch(
        rows,
        lambda model_id: deployment_health_detail(litellm, model_id),
        lambda upstream: rate_limit.probe_cliproxy(
            settings.cliproxy_base, settings.cpkey, upstream
        ),
        home=settings.home,
        apply=apply,
        cooled=cooled,
        quota_probe=lambda: probe_cliproxy_oauth_quotas(settings.home),
        model_owners=lambda: cliproxy_model_owners(
            settings.cliproxy_base, settings.cpkey
        ),
    )


def effective_router_map(rows: list[dict], changes: list[dict]) -> dict:
    """Combine accepted serialized plans with the actual tiers of refused routers.

    Ownership and fallback reconciliation must describe configuration that can
    really be served, never a proposed map the writer refused to publish.
    """
    configs = {
        row["model_name"]: (row.get("litellm_params") or {}).get("complexity_router_config") or {}
        for row in rows if is_router(row)
    }
    for change in changes:
        if "config" in change and change.get("model_name") in configs:
            configs[change["model_name"]] = change["config"]
    effective = {}
    for router, config in configs.items():
        configured = config.get("tier_model_configs") or {}
        effective[router] = {}
        for tier, names in (config.get("tiers") or {}).items():
            efforts = {
                entry.get("model_name"): (entry.get("litellm_params") or {}).get("reasoning_effort")
                for entry in configured.get(tier) or [] if isinstance(entry, dict)
            }
            effective[router][tier] = [(name, efforts.get(name)) for name in names or []]
    return effective


def router_members(tier_maps: dict) -> dict[str, set]:
    """``{router: member groups}`` across every tier of each router map."""
    return {
        router: {
            name for entries in (tier_map or {}).values()
            for name in (member_name(entry) for entry in entries or ()) if name
        }
        for router, tier_map in (tier_maps or {}).items()
    }


def group_capacity(
    rows: list[dict], names, measured_limits: dict | None = None,
    deployment_limits: dict | None = None,
) -> dict[str, tuple[float, float]]:
    """``{group: (rpm, tpm)}`` each group can plan on, for relaxation ranking.

    The rows are indexed by group once, so the cost is one pass over the
    registry however many candidates the roster carries. Spend-log measurements
    fill missing stated limits and raise stale ones without capping unmeasured
    routes at a quiet-hour lower bound.
    """
    wanted = set(names or ())
    by_group: dict[str, list[dict]] = {}
    for row in rows or ():
        if isinstance(row, dict) and row.get("model_name") in wanted:
            by_group.setdefault(row["model_name"], []).append(row)
    out = {}
    for name in sorted(wanted):
        figure = usable_capacity(
            by_group.get(name, ()), [name],
            measured=measured_limits, deployments=deployment_limits,
        )
        out[name] = (float(figure["rpm"]), float(figure["tpm"]))
    return out


def unavailable_rows(rows: list[dict], cooled_ids) -> list[dict]:
    """``rows`` with every cooled or quota-exhausted deployment marked blocked.

    A deployment in Redis cooldown or behind an exhausted OAuth quota cannot
    serve this tick even though its registry row is unblocked, so its stated
    rate must not count as usable capacity. Rows are copied, never mutated.
    """
    cooled = {str(item) for item in cooled_ids or ()}
    if not cooled:
        return list(rows or ())
    out = []
    for row in rows or ():
        ident = str(((row or {}).get("model_info") or {}).get("id") or "")
        if ident and ident in cooled:
            row = {**row, "model_info": {**(row.get("model_info") or {}), "blocked": True}}
        out.append(row)
    return out


def capacity_report(
    rows: list[dict], before: dict, after: dict, measured_limits: dict | None = None,
    deployment_limits: dict | None = None,
) -> dict:
    """Usable RPM/TPM per router over the live and the planned tier members.

    ``before`` is the tier map the registry serves now and ``after`` the map
    this plan would publish. Both figures include the same spend-log evidence
    and blocked state, so only the membership differs.
    """
    old = router_members(before)
    new = router_members(after)
    report = {}
    for router in sorted(set(old) | set(new)):
        report[router] = {
            "before": usable_capacity(
                rows, old.get(router, ()),
                measured=measured_limits, deployments=deployment_limits,
            ),
            "after": usable_capacity(
                rows, new.get(router, ()),
                measured=measured_limits, deployments=deployment_limits,
            ),
        }
    return report


def cliproxy_oauth_exhausted_ids(
    rows: list[dict],
    settings: Settings,
    *,
    previous_ids=(),
    probe_status: dict | None = None,
) -> set[str]:
    """Return CLIProxyAPI deployment ids whose native OAuth provider is 100% exhausted."""
    credential = os.environ.get("CLIPROXY_CREDENTIAL", CLIPROXY_CREDENTIAL).strip()
    all_cp_ids = {
        str((row.get("model_info") or {}).get("id") or "")
        for row in rows
        if isinstance(row, dict)
        and (row.get("litellm_params") or {}).get("litellm_credential_name") == credential
        and (row.get("model_info") or {}).get("id")
    }
    live_cp_ids = {
        str((row.get("model_info") or {}).get("id") or "")
        for row in rows
        if isinstance(row, dict)
        and (row.get("litellm_params") or {}).get("litellm_credential_name") == credential
        and not (row.get("model_info") or {}).get("blocked")
        and (row.get("model_info") or {}).get("id")
    }
    blocked_retained = {
        str(dep_id)
        for dep_id in (previous_ids or ())
        if str(dep_id) in (all_cp_ids - live_cp_ids)
    }
    if not live_cp_ids:
        if probe_status is not None:
            # Only treat an empty result as observed when no CLIProxy deployments exist at all;
            # when all CLIProxy deployments are temporarily blocked, the live OAuth probe did not run.
            probe_status["observed"] = not all_cp_ids
        return blocked_retained
    retained = {str(dep_id) for dep_id in (previous_ids or ()) if str(dep_id) in live_cp_ids}
    try:
        quotas = probe_cliproxy_oauth_quotas(settings.home)
        owners = cliproxy_model_owners(settings.cliproxy_base, settings.cpkey)
    except Exception:  # noqa: BLE001 - any probe failure means "not observed"
        if probe_status is not None:
            probe_status["observed"] = False
        return retained | blocked_retained
    if probe_status is not None:
        probe_status["quotas"] = quotas
        probe_status["owners"] = owners
        codex_checked = int(((quotas or {}).get("codex") or {}).get("checked") or 0) if isinstance(quotas, dict) else 0
        claude_checked = int(((quotas or {}).get("claude") or {}).get("checked") or 0) if isinstance(quotas, dict) else 0
        probe_status["observed"] = bool(owners) and (codex_checked > 0 or claude_checked > 0)
    return (
        oauth_exhausted_deployment_ids(
            rows, quotas, owners, credential=credential, previous_ids=retained
        )
        | blocked_retained
    )



def quota_scarcity(rows: list[dict], quotas, owners, aliases=None, now=None,
                   free=(), demand_rpm=None, demand_model="auto",
                   reset_outlook="auto") -> dict:
    """``{group: scarcity | None}`` for quota-governed CLIProxy groups.

    The reading is the live OAuth probe's remaining share and reset clock
    (``quota.QuotaReading``), compiled by ``quota.scarcity_map`` into the
    pace multiplier every allocation program charges. A group is governed
    when a live CLIProxy deployment's upstream owner is a subscription
    provider (OpenAI/Anthropic OAuth). The best account governs -- the
    proxy can serve from any credential -- and within an account the
    tightest window governs. A provider with accounts the probe could not
    read yields ``None`` (unmeasured, never unlimited); a provider with no
    account at all governs nothing. Free-tier groups in ``free`` are governed
    by their unmeasured free quota on the same terms, raised to the measured
    demand-to-capacity ratio when ``demand_rpm`` and a bounded deployment
    capacity are both known.
    """
    from .limits import is_router
    from .quota import QuotaReading, compile_scarcity, scarcity
    from .quarantine import _claude_window_applies

    # Elastic demand forecast and the composite public reset outlook
    # are fetched once per tick, only when a Codex group is governed.
    # Either failing leaves the fixed profile / account horizon in
    # place; neither failure is treated as plentiful quota.
    _elastic = {}

    def elastic(owner):
        if owner not in ("openai", "anthropic"):
            return None, None
        if "model" not in _elastic:
            model = None
            if demand_model == "auto":
                try:
                    from .demand import fit_demand
                    from .spend_logs import hourly_tokens
                    model = fit_demand(hourly_tokens(days=35))
                except Exception:
                    model = None
            else:
                model = demand_model
            _elastic["model"] = model
            _elastic["outlook"] = {}
            try:
                from .spend_logs import fallback_shares
                _elastic["fallback"] = fallback_shares(days=7) or {}
            except Exception:
                _elastic["fallback"] = {}
        if owner not in _elastic["outlook"]:
            outlook = None
            if reset_outlook == "auto":
                try:
                    import time as _time
                    moment = now if now is not None else _time.time()
                    if owner == "openai":
                        from .codex_resets import fetch_outlook
                    else:
                        from .claude_resets import fetch_outlook
                    outlook = fetch_outlook(moment)
                except Exception:
                    outlook = None
            elif isinstance(reset_outlook, dict):
                outlook = reset_outlook.get(owner, reset_outlook)
            _elastic["outlook"][owner] = outlook
        return _elastic["model"], _elastic["outlook"][owner]

    if not isinstance(quotas, dict) or not isinstance(owners, dict):
        quotas = quotas if isinstance(quotas, dict) else {}
        owners = owners if isinstance(owners, dict) else {}
    credential = os.environ.get("CLIPROXY_CREDENTIAL", CLIPROXY_CREDENTIAL).strip()
    alias_names = set(aliases or ())
    routers = {str(row.get("model_name")) for row in rows if is_router(row)}
    governed: dict[str, tuple[str, str]] = {}
    for row in rows:
        group = str(row.get("model_name") or "")
        params = row.get("litellm_params") or {}
        if (not group or group in routers or group in alias_names
                or params.get("litellm_credential_name") != credential):
            continue
        upstream = str(params.get("model") or "").split("/", 1)[-1]
        owner = owners.get(upstream)
        if upstream and "/" not in upstream and owner in ("openai", "anthropic"):
            governed[group] = (owner, upstream)
    measured: dict[str, float] = {}
    governed_names = []
    for group, (owner, upstream) in governed.items():
        section = quotas.get("codex" if owner == "openai" else "claude") or {}
        accounts = [a for a in section.get("accounts") or () if isinstance(a, dict)]
        if owner == "openai" and (section.get("paid_present")
                                  or int(section.get("unverified_paid") or 0) > 0):
            accounts = [a for a in accounts
                        if str(a.get("plan_type") or "").lower() not in ("", "free")]
        if not accounts:
            if int(section.get("checked") or 0) or int(section.get("unverified") or 0):
                governed_names.append(group)
            continue
        governed_names.append(group)
        best = None
        for account in accounts:
            windows = account.get("windows") or {}
            values = []
            for key, window in windows.items():
                if not isinstance(window, dict):
                    continue
                if owner == "anthropic":
                    if not _claude_window_applies(key, upstream):
                        continue
                    used = window.get("utilization")
                    reset = _parse_iso_timestamp(window.get("resets_at"))
                    length = 5 * 3600 if "five_hour" in key else 7 * 86400
                    model, outlook = elastic(owner)
                    outlook = outlook or {}
                    reading = QuotaReading(
                        remaining=1.0 - float(used) / 100.0,
                        reset_at=reset.timestamp() if reset else None,
                        window=float(length),
                        demand=model,
                        scheduled_reset_at=outlook.get("scheduled_for"),
                        reset_probability_24h=outlook.get(
                            "probability_24h"),
                        reset_probability_48h=outlook.get(
                            "probability_48h"),
                        fallback_share=(_elastic.get("fallback") or {}).get(
                            upstream, 0.0),
                    ) if isinstance(used, (int, float)) else None
                else:
                    used = window.get("used_percent")
                    model, outlook = elastic(owner)
                    outlook = outlook or {}
                    reading = QuotaReading(
                        remaining=1.0 - float(used) / 100.0,
                        reset_at=window.get("reset_at"),
                        window=window.get("limit_window_seconds"),
                        demand=model,
                        scheduled_reset_at=outlook.get("scheduled_for"),
                        reset_probability_24h=outlook.get(
                            "probability_24h"),
                        reset_probability_48h=outlook.get(
                            "probability_48h"),
                        fallback_share=(_elastic.get("fallback") or {}).get(
                            upstream, 0.0),
                    ) if isinstance(used, (int, float)) else None
                value = scarcity(reading, now=now)
                if value is not None:
                    values.append(value)
            if values:
                tightest = max(values)
                best = tightest if best is None else min(best, tightest)
        if best is not None:
            measured[group] = best
    demand_ratios = {}
    if isinstance(demand_rpm, (int, float)) and demand_rpm > 0:
        for name in free or ():
            capacity = group_rpm_capacity(rows, name)
            if capacity is None:
                # No declared RPM ceiling on any live deployment: measured
                # demand cannot exceed an unbounded capacity, so the free
                # quota paces at the sustainable multiplier instead of
                # staying unmeasured. Leaving it unmeasured banned every
                # free group exactly when subscription quota was exhausted
                # and no measured scarcity existed to inherit (#276): the
                # classifier and default programs then had no admissible
                # candidate and every router was refused.
                demand_ratios[name] = 1.0
            elif capacity > 0:
                demand_ratios[name] = max(
                    1.0, float(demand_rpm) / float(capacity)
                )
    return compile_scarcity(
        measured, governed_names, free=free, demand_ratios=demand_ratios
    )



def subscription_deployment_ids(rows: list[dict], owners) -> dict[str, list[str]]:
    """Native subscription deployment ids per quota provider.

    The same governed set ``quota_scarcity`` prices: live CLIProxy
    deployments whose upstream owner is a subscription provider and whose
    upstream is native (no ``/`` -- a ``devin/...`` upstream is another
    subscription's route, not this provider's OAuth quota). Spend-log
    worth is attributed over exactly these ids.
    """
    credential = os.environ.get("CLIPROXY_CREDENTIAL", CLIPROXY_CREDENTIAL).strip()
    out: dict[str, list[str]] = {"codex": [], "claude": []}
    if not isinstance(owners, dict):
        return out
    for row in rows or ():
        if not isinstance(row, dict):
            continue
        params = row.get("litellm_params") or {}
        if params.get("litellm_credential_name") != credential:
            continue
        upstream = str(params.get("model") or "").split("/", 1)[-1]
        if not upstream or "/" in upstream:
            continue
        owner = owners.get(upstream)
        dep_id = str((row.get("model_info") or {}).get("id") or "")
        if dep_id and owner in ("openai", "anthropic"):
            out["codex" if owner == "openai" else "claude"].append(dep_id)
    return {name: sorted(set(ids)) for name, ids in out.items()}


def record_quota_history(rows: list[dict], quotas, owners, home) -> dict:
    """Append quota observations/resets with closing-window worth (USD)."""
    from . import quota_history
    from .spend_logs import spend_between

    ids = subscription_deployment_ids(rows, owners)
    return quota_history.record(
        home, quotas,
        worth_fn=lambda provider, start, end: spend_between(
            ids.get(provider) or (), start, end),
    )


OAUTH_QUOTA_STATE_FILE = "oauth-quota-state.json"


def _parse_iso_timestamp(value) -> datetime | None:
    """An aware ``datetime`` from ISO text (UTC when naive), else ``None``."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def provider_risk_from_quota(calibration: dict, rows: list[dict], aliases=None,
                             unmapped_out: dict | None = None) -> dict[str, float]:
    """``{public group: 0.0}`` for every group a spend-log quota failure names.

    The caller's ``calibration`` is read, never mutated: deployments that map
    to no public group are reported through ``unmapped_out`` when the caller
    supplies one, so recording them in the run report is the caller's choice.

    A failure is attributed to the deployment that ran out (``model_id``) and
    mapped to that deployment's public group through the registry, because a
    request sent through a complexity router logs the router, not the provider,
    as its ``model_group``. A router is never a candidate, so it never carries a
    risk reading; a group with no quota failure carries none either.
    """
    from .limits import is_router

    alias_names = set(aliases or ())
    routers = {str(row.get("model_name")) for row in rows if is_router(row)}
    by_deployment = calibration.get("quota_exhausted_deployments") or {}
    groups_by_id: dict[str, set[str]] = {}
    for row in rows:
        group = str(row.get("model_name") or "")
        identifier = str((row.get("model_info") or {}).get("id") or "")
        if group and identifier and group not in routers and group not in alias_names:
            groups_by_id.setdefault(identifier, set()).add(group)
    risk = {
        str(group): 0.0
        for group, count in (calibration.get("quota_exhausted") or {}).items()
        if count and str(group) not in routers and str(group) not in alias_names
    }
    unmapped = {}
    for identifier, count in by_deployment.items():
        if not count:
            continue
        groups = groups_by_id.get(str(identifier), set())
        if not groups:
            unmapped[str(identifier)] = count
        for group in groups:
            risk[group] = 0.0
    if unmapped_out is not None:
        unmapped_out.update(unmapped)
    return risk


def record_provider_risk_shadow(rows, binary_risk, aliases, home) -> dict:
    """Append one graded provider-risk shadow record; never an allocation input.

    The binary ``provider_risk`` reading remains the only provider-risk value
    the role and tier programs see.  This reads the deployment aggregate,
    evaluates the candidate score beside the binary rule, and appends the
    record to ``provider-risk-shadow.jsonl`` in the state directory.  A failed
    read is reported as unrecorded, never as a zero score.
    """
    from . import provider_risk_shadow, spend_logs

    evaluated_at = datetime.now(timezone.utc)
    fetched = spend_logs.fetch(
        days=provider_risk_shadow.WINDOW_DAYS,
        mode="provider_risk_shadow",
        words=tuning.QUOTA_WORDS,
        end_epoch=evaluated_at.timestamp(),
    )
    if fetched is None:
        return {"recorded": 0, "error": "spend_logs_unreadable"}
    deployments = [row for row in fetched if row.get("kind") == "deployment"]
    if binary_risk is None:
        # Manual shadow run: derive the live binary reading from the same
        # aggregate (any quota failure in the window names the group), the
        # same rule provider_risk_from_quota applies to calibration counts.
        groups_by_id = provider_risk_shadow.groups_by_deployment(rows, aliases)
        binary_risk = {}
        for deployment in deployments:
            if int(deployment.get("k_raw") or 0) > 0:
                for group in groups_by_id.get(str(deployment.get("model_id") or ""), []):
                    binary_risk[group] = 0.0
    audit = next(
        ({key: value for key, value in row.items() if key != "kind"}
         for row in fetched if row.get("kind") == "audit"),
        {},
    )
    record = provider_risk_shadow.evaluate(
        deployments, rows, binary_risk, aliases=aliases, audit=audit,
        now=evaluated_at,
    )
    return provider_risk_shadow.append_record(home, record)



# Indicator naming rule: ``<task_type>_<benchmark>`` in snake_case, version
# spelled out.  The name carries both effects the CTC(M-1) model separates:
# the task-type (trait) factor and the benchmark type whose procedure
# bundle (task format, scoring, harness, reporter) is the method.  The
# previous ``<trait>__aa`` / ``<trait>__other`` names hid the benchmark and
# pooled two different benchmarks into one ``__other`` column (SciCode with
# SWE-bench Verified, LCR with external IFBench); each benchmark now gets
# its own indicator, and an external board for a benchmark already in the
# cache (GPQA, HLE, IFBench) fills that benchmark's indicator instead of a
# generic other column.
#
# CTC(M-1) indicator set, redefined 2026-12-31 after the 12-indicator
# set produced boundary solutions.  The cache carries 32 benchmark
# fields; the previous set used one reference and one other benchmark
# per trait for five traits and pooled the rest away.  Traits and
# benchmark methods do not fully cross in these data: each benchmark
# measures one task type, so a benchmark method factor is only
# estimable as the shared deviation of the non-reference benchmarks.
# The structure that is identified without a residual-variance
# boundary is three traits (coding, agentic, reasoning) with every
# usable cache benchmark for those traits: 13 indicators.  Science,
# knowledge, multimodal, operations, and calendar traits were dropped
# from CTC(M-1) because adding any of them drives a trait correlation
# to 1 and singularises the information matrix; instruction and
# long_context have one cache indicator each (ifbench, lcr), so their
# trait variance is not separated from residual variance.  lcr is the
# AA long-context benchmark, not an instruction benchmark; the previous
# instruction_lcr indicator misassigned it.  All 32 cache fields, their
# observed counts, and the exclusion reason for each unused field are
# recorded in the shadow record inventory.
#
# (source field, task_type, benchmark snake name, is_reference)
CTC_BENCHMARKS = (
    ("frontierCode20", "coding", "frontier_code_2_0", True),
    ("scicode", "coding", "scicode", False),
    ("frontierCode", "coding", "frontier_code", False),
    ("terminalBench41", "agentic", "terminal_bench_4_1", True),
    ("terminalBench40", "agentic", "terminal_bench_4_0", False),
    ("terminalBench21", "agentic", "terminal_bench_2_1", False),
    ("terminalbenchHard", "agentic", "terminal_bench_hard", False),
    ("critptAgenticHard", "agentic", "critpt_hard", False),
    ("tauBanking", "agentic", "tau_banking", False),
    ("tau2", "agentic", "tau_2", False),
    ("hleDiamond", "reasoning", "hle_diamond", True),
    ("hle", "reasoning", "hle", False),
    ("critpt", "reasoning", "critpt", False),
)
CTC_TRAITS = ("coding", "agentic", "reasoning")
CTC_TASK_TYPES = CTC_TRAITS
CTC_INDICATORS = tuple(f"{t}_{b}" for _, t, b, _ in CTC_BENCHMARKS)
CTC_REFERENCE_INDICATORS = frozenset(
    f"{t}_{b}" for _, t, b, ref in CTC_BENCHMARKS if ref)
# External board benchmark -> indicator it fills for overlapping models.
# External-only rows are a different population (models with no cache
# row) and are not pooled into the CTC rows; their counts are recorded
# in the inventory instead.
CTC_EXTERNAL_BENCHMARK = {
    "swe-bench-verified": ("coding", "coding_swe_bench_verified"),
    "terminal-bench-2.0": ("agentic", "agentic_terminal_bench_2_0"),
    "hle": ("reasoning", "reasoning_hle"),
}
# Cache fields not in the CTC set, with the reason each is excluded.
CTC_EXCLUDED_FIELDS = {
    "terminalBenchScience": "science trait dropped: trait correlation boundary",
    "gpqa": "science trait dropped: trait correlation boundary",
    "frontierphysics": "science trait dropped: trait correlation boundary",
    "gdpval": "knowledge trait dropped: trait correlation boundary",
    "omniscience": "knowledge trait dropped: trait correlation boundary",
    "healthbench": "knowledge trait dropped: trait correlation boundary",
    "healthbenchProfessional": "knowledge trait dropped: boundary",
    "mmmuPro": "multimodal trait dropped: trait correlation boundary",
    "vials": "multimodal trait dropped: trait correlation boundary",
    "itBenchSre": "operations trait dropped: trait correlation boundary",
    "automationBenchPartialScore": "operations trait dropped: boundary",
    "analystAgent": "operations trait dropped: trait correlation boundary",
    "calendarBench": "calendar trait dropped: trait correlation boundary",
    "mkaClimbWsr": "calendar trait dropped: trait correlation boundary",
    "ifbench": "instruction trait: single cache indicator, trait variance "
               "not separated from residual variance",
    "lcr": "long_context trait: single cache indicator; AA-LCR is a "
           "long-context benchmark, not instruction",
    "aime25": "sparse: fewer than 10 observed rows in the cache",
    "livecodebench": "sparse: fewer than 10 observed rows in the cache",
    "apexAgents": "sparse: 10 observed rows, agentic trait already has 7",
    "multiTurn": "no observed values in the cache",
}


def _ctc_naming_record():
    rows = []
    for field, task_type, benchmark, is_ref in CTC_BENCHMARKS:
        rows.append({
            "indicator": f"{task_type}_{benchmark}",
            "task_type": task_type, "benchmark": benchmark,
            "source_field": field,
            "method": "reference_benchmark" if is_ref else "other_benchmark",
            "legacy_name": None,
        })
    return rows


FACTOR_SHADOW_RECORD_VERSION = 4

# General-model dimension indicators under the same naming rule:
# dimension -> <task_type>_<benchmark>.
DIMENSION_INDICATORS = {
    "code": "coding_frontier_code_2_0",
    "agentic": "agentic_terminal_bench_4_1",
    "science": "science_terminal_bench_science",
    "reasoning": "reasoning_hle_diamond",
    "knowledge": "knowledge_gdpval",
    "broad": "broad_knowledge_omniscience",
    "instruction": "instruction_ifbench",
    "multimodal": "multimodal_mmmu_pro",
    "operations": "operations_it_bench_sre",
    "calendar": "calendar_calendar_bench",
}

# ESEM residual-correlation pairs: correlated uniquenesses for indicators
# sharing a benchmark procedure bundle beyond the task-type factors.
# Pairs are disjoint so each Psi block stays positive definite.  The
# Terminal-Bench science indicator is not paired with the agentic
# Terminal-Bench indicators: that would overlap pairs and confound the
# science/agentic cross-loadings the ESEM rotation is estimating, so the
# shared Terminal-Bench procedure across task types is left to the
# cross-loadings and factor correlations instead.
ESEM_RESIDUAL_PAIRS = (
    ("agentic_terminal_bench_4_1", "agentic_terminal_bench_4_0"),
    ("reasoning_hle_diamond", "reasoning_hle"),
)
ESEM_RESIDUAL_RATIONALE = {
    "agentic_terminal_bench_4_1|agentic_terminal_bench_4_0": (
        "adjacent versions of the same Terminal-Bench task family, "
        "harness, and scoring procedure"),
    "reasoning_hle_diamond|reasoning_hle": (
        "HLE-Diamond is a subset of the HLE item pool, so the two "
        "indicators share items beyond the reasoning factor"),
}


def _model_slug(name) -> str:
    """One normalisation for population and external model names alike."""
    return str(name).replace(".", "-").lower()


def _percentile_normal_score(value, observed_sorted, norm) -> float:
    """Midrank percentile of value in observed, as a clipped normal score."""
    below = sum(1 for other in observed_sorted if other < value)
    equal = sum(1 for other in observed_sorted if other == value)
    percentile = (below + 0.5 * equal) / len(observed_sorted)
    return float(norm.ppf(min(max(percentile, 0.001), 0.999)))


def _link_normal_scores(rows, raw_rows, keys, norm) -> None:
    """Equipercentile-link each key's raw scores to normal scores in place.

    A key observed fewer than ten times is nulled rather than linked on a
    handful of points.
    """
    for key in keys:
        observed = sorted(r[key] for r in raw_rows if r[key] is not None)
        if len(observed) < 10:
            for row in rows:
                row[key] = None
            continue
        for row in rows:
            if row[key] is not None:
                row[key] = _percentile_normal_score(row[key], observed, norm)


def _last_line_bytes(path) -> bytes:
    """Last line of a file, read backwards from the end in chunks.

    The shadow file grows every tick; reading it whole to compare one
    digest makes each tick cost the file's whole history.
    """
    with Path(path).open("rb") as handle:
        handle.seek(0, 2)
        position = handle.tell()
        chunks = []
        while position > 0:
            step = min(65536, position)
            position -= step
            handle.seek(position)
            chunks.append(handle.read(step))
            joined = b"".join(reversed(chunks)).rstrip(b"\r\n")
            if b"\n" in joined:
                return joined.splitlines()[-1]
        joined = b"".join(reversed(chunks)).rstrip(b"\r\n")
        return joined.splitlines()[-1] if joined else b""


def _ctc_shadow_input(population, home, norm):
    """Trait-by-method rows for the CTC(M-1) shadow model.

    Every usable cache benchmark for the three CTC traits is its own
    ``<task_type>_<benchmark>`` indicator, rank-normalised by its
    within-benchmark percentile.  The diagnostics carry the full cache
    field inventory: every benchmark field, its observed count, and
    whether it is in the CTC set or excluded and why, so an indicator
    set that silently drops benchmarks cannot recur unnoticed.
    External evidence boards fill only overlapping cache models;
    external-only rows are a different population and are counted, not
    pooled.  Returns (rows, labels, diagnostics).
    """
    raw_rows, labels = [], []
    field_counts = {}
    for name in sorted(population or {}):
        for effort in sorted(population[name] or {}):
            entry = population[name][effort] or {}
            tasks = entry.get("tasks") or {}
            for field, value in tasks.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    field_counts[field] = field_counts.get(field, 0) + 1
            row = {indicator: None for indicator in CTC_INDICATORS}
            for field, task_type, benchmark, _ in CTC_BENCHMARKS:
                value = tasks.get(field)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    row[f"{task_type}_{benchmark}"] = float(value)
            if sum(v is not None for v in row.values()) >= 2:
                raw_rows.append(row)
                labels.append(f"{name}|{effort}")
    rows = [dict(row) for row in raw_rows]
    _link_normal_scores(rows, raw_rows, CTC_INDICATORS, norm)
    diagnostics = {"external_entries": 0, "external_models": 0,
                   "overlap_models": 0, "external_file_present": False}
    evidence_path = Path(home) / linking.EVIDENCE_FILENAME
    external = {}
    if evidence_path.exists():
        try:
            evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
            boards = evidence.get("boards") or {}
            for entry in evidence.get("entries") or []:
                target = CTC_EXTERNAL_BENCHMARK.get(entry.get("benchmark"))
                board = sorted(
                    float(v) for v in boards.get(entry.get("board_ref")) or []
                    if isinstance(v, (int, float)))
                score = entry.get("score")
                if target is None or len(board) < 5 or not isinstance(
                        score, (int, float)):
                    continue
                external.setdefault(
                    _model_slug(entry.get("model")), {}).setdefault(
                    target[1],
                    _percentile_normal_score(score, board, norm))
                diagnostics["external_entries"] += 1
            diagnostics["external_file_present"] = True
        except Exception:  # noqa: BLE001 - shadow evidence, never blocks
            external = {}
    diagnostics["external_models"] = len(external)
    population_models = {_model_slug(label.split("|")[0]) for label in labels}
    for slug, values in sorted(external.items()):
        if slug in population_models:
            diagnostics["overlap_models"] += 1
            for label, row in zip(labels, rows):
                if _model_slug(label.split("|")[0]) == slug:
                    for key, value in values.items():
                        if key in row and row.get(key) is None:
                            row[key] = value
    diagnostics["overlap"] = {}
    naming = _ctc_naming_record()
    for task_type in CTC_TASK_TYPES:
        reference = next(n["indicator"] for n in naming
                         if n["task_type"] == task_type
                         and n["method"] == "reference_benchmark")
        others = [n["indicator"] for n in naming
                  if n["task_type"] == task_type
                  and n["indicator"] != reference]
        diagnostics["overlap"][task_type] = {
            "reference_indicator": reference,
            "other_indicators": others,
            "reference_observed": sum(
                1 for r in rows if r[reference] is not None),
            "other_observed": sum(
                1 for r in rows
                if any(r[o] is not None for o in others)),
            "both_observed": sum(
                1 for r in rows
                if r[reference] is not None
                and any(r[o] is not None for o in others)),
        }
    in_set = {field for field, _, _, _ in CTC_BENCHMARKS}
    diagnostics["benchmark_inventory"] = {
        field: {
            "observed": field_counts.get(field, 0),
            "in_ctc_set": field in in_set,
            "excluded_reason": None if field in in_set
            else CTC_EXCLUDED_FIELDS.get(field, "not mapped to a CTC trait"),
        }
        for field in sorted(set(field_counts) | in_set
                            | set(CTC_EXCLUDED_FIELDS))
    }
    diagnostics["cross_table"] = {
        task_type: [n["benchmark"] for n in naming
                    if n["task_type"] == task_type]
        for task_type in CTC_TASK_TYPES
    }
    return rows, labels, diagnostics


def record_factor_model_shadow(population, home) -> dict:
    """Append one factor-model shadow record; never an allocation input.

    The reference population's raw benchmark scores are equated to normal
    scores by their within-dimension percentile (equipercentile linking to
    the normal form), then fit with a one-factor model and a
    general-plus-instruction model (factor_model.py, ADR 0040).  Eta, its
    posterior standard deviation, coefficients, fit indices, and the Vuong
    comparison are recorded beside the operating dimension floors, which
    remain the only admission rule.  An unchanged input hash skips the refit
    so a five-minute tick does not re-estimate an identical model.

    The tick's linked candidate dims cannot serve here: equating against the
    fixed base form currently certifies only a subset of dimensions, so most
    indicators would be never-observed and the model would not fit at all.
    """
    import hashlib as _hashlib
    import json as _json

    from scipy.stats import norm as _norm

    from . import factor_model

    dimensions = tuple(TASK_DIMENSIONS)
    raw_rows, labels = [], []
    for name in sorted(population or {}):
        for effort in sorted(population[name] or {}):
            entry = population[name][effort] or {}
            tasks = entry.get("tasks") or {}
            row = {}
            for dimension in dimensions:
                value = tasks.get(TASK_DIMENSIONS[dimension])
                row[DIMENSION_INDICATORS[dimension]] = (
                    float(value)
                    if isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    else None
                )
            if sum(v is not None for v in row.values()) >= 2:
                raw_rows.append(row)
                labels.append(f"{name}|{effort}")
    if len(raw_rows) < 30:
        return {"recorded": 0, "error": "too_few_rungs", "rows": len(raw_rows)}
    # Equipercentile link each dimension to normal scores by midrank.
    rows = [dict(row) for row in raw_rows]
    _link_normal_scores(
        rows, raw_rows,
        [DIMENSION_INDICATORS[dimension] for dimension in dimensions], _norm)
    usable = [
        DIMENSION_INDICATORS[dimension] for dimension in dimensions
        if sum(row[DIMENSION_INDICATORS[dimension]] is not None
               for row in rows) >= 10
    ]
    if len(usable) < 4:
        return {"recorded": 0, "error": "too_few_dimensions", "rows": len(rows)}
    rows = [{dimension: row[dimension] for dimension in usable} for row in rows]
    ctc_rows, ctc_labels, ctc_diagnostics = _ctc_shadow_input(
        population, home, _norm)
    naming = _ctc_naming_record()
    # The record version is part of the digest: a fitting-code change must
    # refit even when the input rows are unchanged, or a corrected fit
    # never replaces a record written by the old code.
    # Labels are part of the digest: renaming a model changes the recorded
    # factor scores' keys even when every score is unchanged.
    digest = _hashlib.sha256(
        _json.dumps([rows, labels, ctc_rows, ctc_labels, naming,
                     FACTOR_SHADOW_RECORD_VERSION],
                    sort_keys=True).encode()
    ).hexdigest()
    path = Path(home) / factor_model.SHADOW_FILENAME
    if path.exists():
        try:
            last = _last_line_bytes(path)
            if _json.loads(last).get("input_sha256") == digest:
                return {"recorded": 0, "skipped": "input_unchanged", "rows": len(rows)}
        except Exception:  # noqa: BLE001 - a torn last line refits, never blocks
            pass
    models = {"general": {"general": list(usable)}}
    if DIMENSION_INDICATORS["instruction"] in usable:
        models["general_plus_instruction"] = {
            "general": [d for d in usable
                        if d != DIMENSION_INDICATORS["instruction"]],
            "instruction": [DIMENSION_INDICATORS["instruction"]],
        }
    record = factor_model.shadow_record(rows, labels, models)
    record["input_sha256"] = digest
    record["dimensions"] = usable
    record["record_version"] = FACTOR_SHADOW_RECORD_VERSION
    record["indicator_naming"] = {
        "rule": "<task_type>_<benchmark> snake_case",
        "legacy_dimension_names": {
            DIMENSION_INDICATORS[d]: d for d in dimensions},
        "ctc_indicators": naming,
    }
    # A missing secondary benchmark (an indicator never observed) skips
    # the CTC/ESEM section only; the base shadow record is still kept.
    try:
        # CTC(M-1): task types crossed with benchmark types.  The reference
        # benchmark per task type defines the task-type factor; every other
        # benchmark indicator cross-loads on the benchmark-type method factor,
        # whose loadings are the benchmark-type effect separated from the
        # task-type effect.  A method is a procedure bundle (task format,
        # scoring, harness, reporter), not only an explicit source.
        indicators = {
            entry["indicator"]: (entry["task_type"], entry["method"])
            for entry in naming
        }
        spec = factor_model.ctc_m1_spec(
            indicators, reference_method="reference_benchmark", rows=ctc_rows)
        by_task_type = {}
        for entry in naming:
            by_task_type.setdefault(entry["task_type"], []).append(
                entry["indicator"])
        esem_target = {
            entry["indicator"]: entry["task_type"] for entry in naming}
        ctc_models = {
            "trait_only": by_task_type,
            "ctc_m1": {
                "model": spec.model,
                "cross_loadings": spec.cross_loadings,
                "fixed_correlations": spec.fixed_correlations,
            },
            # ESEM: every indicator loads on every task-type factor, target
            # rotation drives non-target loadings toward zero, factor
            # correlations are free, and declared indicator pairs carry
            # residual correlations (correlated uniquenesses).  Same rows as
            # CTC(M-1), so the Vuong comparison is on identical observations.
            "esem_target_residual": {
                "esem_target": esem_target,
                "factors": list(spec.traits),
                "residual_correlations": list(ESEM_RESIDUAL_PAIRS),
            },
        }
        ctc_record = factor_model.shadow_record(ctc_rows, ctc_labels, ctc_models)
        record["ctc_m1"] = {
            "reference_method": spec.reference_method,
            "traits": list(spec.traits),
            "task_types": list(spec.traits),
            "methods": list(spec.methods),
            "identified": spec.identified,
            "identification_note": spec.identification_note,
            "rows": len(ctc_rows),
            "diagnostics": ctc_diagnostics,
            "indicator_naming": naming,
            "effects": factor_model.separate_effects(
                ctc_record["models"]["ctc_m1"], spec.traits),
            "eid": factor_model.eid_ctc_m1_reparameterization(
                ctc_record["models"]["ctc_m1"], indicators),
            "eid_apa_table": factor_model.eid_apa_table(
                factor_model.eid_ctc_m1_reparameterization(
                    ctc_record["models"]["ctc_m1"], indicators),
                title="CTC(M-1), Eid (2000) parameterization"),
            "boundary": {
                "residual_variance_below_1e_6": sorted({
                    coef["indicator"]
                    for coef in ctc_record["models"]["ctc_m1"]["coefficients"]
                    if coef["residual_variance"] < 1e-6}),
                "factor_correlation_abs_above_0_99": sorted(
                    pair for pair, value in
                    ctc_record["models"]["ctc_m1"]["factor_correlations"].items()
                    if abs(value) > 0.99),
            },
            "models": ctc_record["models"],
            "comparisons": ctc_record["comparisons"],
            "apa_tables": ctc_record["apa_tables"],
        }
        esem_fit = ctc_record["models"]["esem_target_residual"]
        record["esem"] = {
            "target": esem_target,
            "factors": list(spec.traits),
            "residual_pairs": [list(pair) for pair in ESEM_RESIDUAL_PAIRS],
            "residual_rationale": ESEM_RESIDUAL_RATIONALE,
            "rows": len(ctc_rows),
            "rotation": esem_fit["rotation"],
            "factor_correlations": esem_fit["factor_correlations"],
            "estimated_residual_correlations": (
                esem_fit["estimated_residual_correlations"]),
            "estimated_residual_correlation_ses": (
                esem_fit["estimated_residual_correlation_ses"]),
            "cross_loadings": {
                coef["indicator"]: {
                    c["factor"]: c["standardized_loading"]
                    for c in esem_fit["coefficients"]
                    if c["indicator"] == coef["indicator"]
                }
                for coef in esem_fit["coefficients"]
            },
            "fit": esem_fit["fit"],
            "comparison_vs_ctc_m1": ctc_record["comparisons"].get(
                "ctc_m1 vs esem_target_residual"),
            "apa_table": ctc_record["apa_tables"]["esem_target_residual"],
            "converged": esem_fit["converged"],
            "boundary": {
                "residual_variance_below_1e_6": sorted({
                    coef["indicator"] for coef in esem_fit["coefficients"]
                    if coef["residual_variance"] < 1e-6}),
                "residual_correlation_abs_above_0_99": sorted(
                    pair for pair, value in
                    esem_fit["estimated_residual_correlations"].items()
                    if abs(value) > 0.99),
                "note": (
                    "boundary estimates mean the ESEM cross-loadings and "
                    "residual correlations are empirically weakly identified "
                    "on these rows; coefficients are shadow evidence, not "
                    "an allocation input"),
            },
            "shadow_only": True,
        }
    except Exception as exc:  # noqa: BLE001 - shadow evidence, never blocks
        skipped = {"skipped": "ctc_esem_unavailable",
                   "error": f"{type(exc).__name__}:{exc}"}
        record["ctc_m1"] = skipped
        record["esem"] = dict(skipped)
    result = factor_model.append_shadow_record(Path(home), record)
    result["comparisons"] = {
        name: comparison["verdict"]
        for name, comparison in record["comparisons"].items()
    }
    return result


def _load_oauth_quota_ids(home: Path, state: dict | None = None) -> list[str]:
    """Read the freshest persisted OAuth exhaustion observation across quota file and state.json."""
    obs = load_json(Path(home) / OAUTH_QUOTA_STATE_FILE)
    state_dict = state if isinstance(state, dict) else {}
    has_obs = isinstance(obs, dict) and isinstance(obs.get("oauth_exhausted_deployments"), list)
    state_raw = state_dict.get("oauth_exhausted_deployments") or ()
    if not has_obs:
        return sorted({str(dep) for dep in state_raw if dep})
    obs_ts = _parse_iso_timestamp(obs.get("checked_at"))
    state_ts = _parse_iso_timestamp(state_dict.get("checked_at"))
    if state_ts is not None and (obs_ts is None or state_ts > obs_ts):
        # A newer state.json supersedes an older quota observation file (for example
        # if writing oauth-quota-state.json failed before save_state() succeeded).
        return sorted({str(dep) for dep in state_raw if dep})
    return sorted({str(dep) for dep in obs["oauth_exhausted_deployments"] if dep})


def _save_oauth_quota_ids(home: Path, deployments) -> bool:
    """Persist live OAuth exhaustion separately from state.json; return write success."""
    return bool(jsonstore.write_atomic(
        Path(home) / OAUTH_QUOTA_STATE_FILE,
        {
            "oauth_exhausted_deployments": sorted({str(dep) for dep in deployments if dep}),
            "checked_at": datetime.now(timezone.utc).isoformat(),
        },
    ))


def save_state(
    path: Path, fingerprint_value: str, hashes: dict[str, str],
    pool: dict | None = None, tiers: dict | None = None,
    *, classifier_demand_rpm: float | None = None,
    oauth_exhausted=None,
    oauth_exhausted_deployments=None,
) -> bool:
    """Atomically persist the validated fingerprint, scores and compiled role/tier map."""
    state = {
        "fingerprint": fingerprint_value,
        "scores": hashes,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    if (
        isinstance(classifier_demand_rpm, (int, float))
        and not isinstance(classifier_demand_rpm, bool)
        and classifier_demand_rpm > 0
    ):
        state["classifier_demand_rpm"] = float(classifier_demand_rpm)
    if pool:
        state["pool"] = pool
    if tiers:
        # The compiled tier map is kept so the next run can publish a field-by-
        # field diff instead of inferring what moved from its own member lists.
        state["tiers"] = {
            router: {
                tier: [[model, effort] for model, effort in entries]
                for tier, entries in tier_map.items()
            }
            for router, tier_map in tiers.items()
        }
    if oauth_exhausted:
        state["oauth_exhausted"] = sorted(set(oauth_exhausted))
    if oauth_exhausted_deployments:
        state["oauth_exhausted_deployments"] = sorted(set(oauth_exhausted_deployments))
    # A half-written state file reads as "no previous run", which would re-plan
    # from scratch and churn the roles it was keeping stable.
    return jsonstore.write_atomic(path, state)


def merge_survivors(merged_constructs: dict) -> dict:
    """``{merged: final survivor}`` for same-direction merges only.

    A *reversed* overlap is the same information on an inverted scale, so
    replacing the merged name with the survivor would turn a lower bound into
    the opposite inequality. Those names are not substituted: the tier keeps
    its original coordinate and is withheld if nothing measured it. A chain of
    same-direction merges is followed to its final survivor, because an
    intermediate name is already retired.
    """
    raw = {
        name: fact["into"]
        for name, fact in (merged_constructs or {}).items()
        if isinstance(fact, dict)
        and fact.get("into")
        and fact.get("direction") == "same"
    }
    return {name: survivor(name, raw) for name in raw}


def linked_dimensions(router_name: str, distinct, survivors: dict) -> dict:
    """One router's constructs, normalized to survivors before linking.

    A tier can require a survivor its own ``dimension_map`` never listed (for
    example ``broad`` merged into ``agentic`` for ``auto-advisor``). Building
    the per-router ladder from the original names would leave that requirement
    unlinked and withhold the tier even though the population measured it, so
    the requirement is normalized to the survivor first and then checked
    against the audit's distinct set.
    """
    names = {
        (survivors or {}).get(name, name) for name in dimension_map(router_name)
    }
    return {
        name: TASK_DIMENSIONS[name]
        for name in sorted(names)
        if name in distinct
    }


def csv(value) -> tuple[str, ...]:
    """Parse nonempty comma-separated values while preserving their order."""
    return tuple(part.strip() for part in (value or "").split(",") if part.strip())


def required_env(settings: Settings) -> list[str]:
    """Only the LiteLLM admin key is mandatory; a catalogue proxy is optional."""
    return [name for name, value in (("LITELLM_MASTER_KEY", settings.key),) if not value]


# A single health call can catch a deployment just after a token bucket refilled,
# so flakiness is only reported when the same deployment both passes and 429s.
DEPLOYMENT_SAMPLES = 3

# Independent one-token probes run in this many threads. Serial probing of a
# full catalogue took longer than the cron slot, so the next tick found the lock
# held and skipped. The pool stays small: the point of the probe is to observe
# rate limits, not to create them.
PROBE_WORKERS = 16


class _Clock:
    """Wall-clock seconds per phase, so a slow tick names the phase it lost in.

    A refresh that overruns the cron slot makes the next tick skip on the lock,
    and the ordinary report of what changed says nothing about why.
    """

    def __init__(self):
        """Start phase timing from the current monotonic clock."""
        self._last = time.monotonic()
        self.spans: dict[str, float] = {}

    def mark(self, phase: str) -> None:
        """Record elapsed seconds since the preceding phase and advance the clock."""
        now = time.monotonic()
        self.spans[phase] = round(now - self._last, 1)
        self._last = now


def triage_deployments(
    litellm, rows, name, *, apply=False, in_use: AbstractSet[str] | None = frozenset(),
):
    """Disable only deployments that are intermittently rate-limiting.

    Returns ``(blocked_ids, note)``. Blocking is skipped when the group has no
    other deployment (the model itself would disappear) or when no sibling was
    stable across every sample (the whole group is down, not one bad endpoint).
    A group serving real requests is never narrowed by a probe's opinion.
    """
    if in_use is None or name in in_use:
        return [], "in_use_unknown" if in_use is None else "in_use"
    group = [
        row
        for row in rows
        if row["model_name"] == name
        and not (row.get("model_info") or {}).get("blocked")
    ]
    ids = []
    for row in group:
        model_id = (row.get("model_info") or {}).get("id")
        if model_id:
            ids.append(model_id)
    if len(ids) < 2:
        return [], "single_deployment"

    # Repeated samples are independent calls; asking for them one at a time made
    # triage of a rate-limited gateway the largest cost of a refresh tick.
    jobs = [model_id for model_id in ids for _ in range(DEPLOYMENT_SAMPLES)]
    samples = {model_id: [] for model_id in ids}
    for model_id, state in zip(
        jobs, health_many(lambda identifier: deployment_health(litellm, identifier), jobs)
    ):
        samples[model_id].append(state)
    flaky = flaky_deployments(samples)
    if not flaky:
        return [], "none_flaky"
    if not stable_deployments(samples):
        return [], "no_stable_sibling"
    if not apply:
        return flaky, "would_block"

    blocked = []
    for model_id in flaky:
        result = litellm.post("/model/block", {"model_id": model_id})
        if result.get("error_status") is not None:
            continue
        if hasattr(litellm, "patch"):
            litellm.patch(
                f"/model/{model_id}/update",
                {"model_info": {TRIAGE_MARKER: True}},
            )
        for row in rows:
            info = row.get("model_info") or {}
            if info.get("id") == model_id:
                info["blocked"] = True
                info[TRIAGE_MARKER] = True
        blocked.append(model_id)
    return blocked, "blocked"


def usable_micro(litellm, rows, candidates, requested, *, probe_failures=None,
                 retired=()):
    """Micro models that can serve this run.

    Reuse failed candidate probes and skip probing scored candidates again.
    Other requested models are checked against registration and blocked flags,
    then probed to see whether they can serve a light tier. A retirement date
    outranks a successful probe: the model may still answer today, but naming it
    in a light tier only to remove it later is churn the ledger already ruled
    out.
    """
    chosen = []
    reasons = {}
    for name in requested:
        if name in retired:
            reasons[name] = "retired"
            continue
        if probe_failures and name in probe_failures:
            reasons[name] = probe_failures[name]
            continue
        usable, reason = group_state(rows, name)
        if not usable:
            reasons[name] = reason
        elif name in candidates:
            chosen.append(name)
        else:
            ok, reason = probe(litellm, name)
            if ok:
                chosen.append(name)
            else:
                reasons[name] = reason
    return chosen, reasons


def parse_args(argv=None):
    """Parse preview, maintenance and apply modes for the controller CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="write changes (default: preview)")
    parser.add_argument("--watch", action="store_true", help="skip refresh when catalogue and policy match")
    parser.add_argument("--refresh-scores", action="store_true", help="re-read every AA page")
    parser.add_argument("--smoke", action="store_true", help="one tiny auto completion after applying")
    parser.add_argument(
        "--verify", action="store_true",
        help="check routing, tiers and retry settings without writing anything",
    )
    parser.add_argument(
        "--register", action="store_true",
        help="register declared guest models that the catalogue does not carry",
    )
    parser.add_argument(
        "--guests", type=Path, default=None,
        help="guest declarations (default: <home>/auto-pool-guests.json)",
    )
    parser.add_argument(
        "--sync-client-catalog", action="store_true",
        help="refresh Codex, Claude, Grok and opencode model choices from the gateway and exit",
    )
    parser.add_argument(
        "--live-fallbacks", action="store_true",
        help="keep every fallback chain ending on a live model (own run, no tier write)",
    )
    parser.add_argument(
        "--quarantine", action="store_true",
        help="probe the routers' models and align their block flags with the answer",
    )
    parser.add_argument(
        "--sync-catalog", action="store_true",
        help="register upstream catalogue models the gateway does not carry yet",
    )
    parser.add_argument(
        "--sync-catalogs", action="store_true",
        help="sync the Cursor, Anthropic and CLIProxy catalogues and exit",
    )
    parser.add_argument(
        "--sync-cliproxy", action="store_true",
        help="sync only the saved CLIProxyAPI credential catalogue and exit",
    )
    parser.add_argument(
        "--cliproxy-model", action="append", default=None,
        help="limit CLIProxyAPI sync to this advertised upstream ID (repeatable)",
    )
    parser.add_argument(
        "--dedupe", action="store_true",
        help=(
            "collapse deployments that describe one route; "
            "--apply deletes the extra owned rows"
        ),
    )
    parser.add_argument(
        "--tool-calling", action="store_true",
        help="fill missing tool-calling flags from public and provider catalogues, then exit",
    )
    parser.add_argument(
        "--refresh-tool-sources", action="store_true",
        help="ignore the cached public tool-calling catalogues",
    )
    parser.add_argument(
        "--verify-tool-calling", action="store_true",
        help=(
            "probe every chat deployment with no tool information and exit; "
            "--apply removes a confirmed 404 deployment"
        ),
    )
    parser.add_argument(
        "--tool-probe-limit", type=int, default=None,
        help="probe at most this many deployments this run",
    )
    parser.add_argument(
        "--tool-probe-workers", type=int, default=4,
        help="concurrent tool round-trips (default 4)",
    )
    parser.add_argument(
        "--sync-batch", action="store_true",
        help="register public batch models as mode=batch and exit",
    )
    parser.add_argument(
        "--sync-tool-claims", action="store_true",
        help=("refresh tool-calling claims from public model directories and "
              "record them on unverified deployments, then exit"),
    )
    parser.add_argument(
        "--maintenance", action="store_true",
        help="apply missing prompt_cache_key drops and exit",
    )
    parser.add_argument(
        "--supported-parameters", action="store_true",
        help="backfill provider-scoped parameter metadata from public catalogues",
    )
    parser.add_argument(
        "--supported-parameters-url", default=None,
        help="read-only supported-parameters catalogue URL",
    )
    parser.add_argument(
        "--repair-cooldowns", action="store_true",
        help="cap pooled cooldowns, clear only proven recoveries, and exit",
    )
    parser.add_argument(
        "--cooldown-cap-only", action="store_true",
        help="with --repair-cooldowns, only cap cooldown TTLs; skip recovery probes",
    )
    parser.add_argument(
        "--provider-risk-shadow", action="store_true",
        help="append one graded provider-risk shadow record and exit; "
             "records evidence only and changes no allocation",
    )
    parser.add_argument(
        "--health-report", action="store_true",
        help="write a bounded health report for every deployment and exit",
    )
    parser.add_argument(
        "--retirements", action="store_true",
        help="report dated model retirements and remove expired auto-registered deployments",
    )
    parser.add_argument(
        "--tune", action="store_true",
        help="tune retries, cooldowns, timeouts and routing from recent spend logs",
    )
    parser.add_argument(
        "--audit", action="store_true",
        help="inventory and probe every registered deployment endpoint, then exit",
    )
    parser.add_argument(
        "--audit-receipt", type=Path, default=None,
        help="read verified tool evidence from this audit receipt before solving",
    )
    parser.add_argument(
        "--prices", type=Path, default=None,
        help="pinned LiteLLM price map for --live-fallbacks",
    )
    parser.add_argument(
        "--seed-file", type=Path, default=None,
        help='JSON {"group": "deployment-id"} to unblock for --live-fallbacks',
    )
    parser.add_argument(
        "--headroom-check", action="store_true",
        help="health of every Headroom instance in the Traefik service, the entrypoint and the traffic split",
    )
    parser.add_argument(
        "--headroom-servers", default=None,
        help="comma separated server URLs for the Headroom service; --apply writes them (rollback: the "
             "check's rollback_servers)",
    )
    parser.add_argument(
        "--traefik-dynamic", default=None,
        help="Traefik dynamic file that lists the Headroom servers (env HEADROOM_TRAEFIK_DYNAMIC)",
    )
    parser.add_argument("--headroom-service", default="headroom", help="Traefik service and entrypoint name")
    parser.add_argument(
        "--headroom-entrypoint", default=None,
        help="balancer URL (env HEADROOM_ENTRYPOINT; default: the entrypoint in the sibling traefik.yml)",
    )
    parser.add_argument(
        "--headroom-access-log", default=None,
        help="Traefik access log ('-' for stdin) to measure the per-instance split",
    )
    parser.add_argument(
        "--headroom-settle", type=float, default=5.0,
        help="seconds to wait for Traefik to reload after --headroom-servers --apply",
    )
    parser.add_argument("--env-file", type=Path, default=None, help="file with KEY=VALUE secrets")
    parser.add_argument("--home", type=Path, default=None, help="state, cache and backup directory")
    parser.add_argument("--prefix", default="", help="only models whose id starts with this")
    parser.add_argument("--suffixes", default="", help="comma separated id suffixes, e.g. sol,astra")
    parser.add_argument("--micro", default=None, help="comma separated small models for light tiers")
    parser.add_argument(
        "--catalogue-proxy", action="store_true",
        help="read candidate ids from CLIProxyAPI instead of LiteLLM's registered models",
    )
    return parser.parse_args(argv)


def _format_refused_tier(tier, value) -> str:
    """Render task evidence gaps as stable tier/role/construct fields."""
    if isinstance(value, dict):
        role = value.get("role")
        missing = value.get("missing") or []
        fields = [f"tier={tier}"]
        if role:
            fields.append(f"role={role}")
        if missing:
            fields.append("missing=" + "+".join(str(item) for item in missing))
        return ":".join(fields)
    return f"tier={tier}:{value}"


def infeasible_constraints(refused: dict | None = None, role_gaps=None, error=None) -> list[str]:
    """Name every constraint behind a ``routing_plan_infeasible`` record.

    The record used to carry only the refusal map (or a bare solver error), so a
    reader of the log could not say which row of the program had failed. Each
    entry is ``<scope>:<constraint>[:<detail>]`` so it can be grepped and counted.
    """
    names: list[str] = []
    if error:
        names.append(f"solver:{error}")
    for gap in role_gaps or ():
        if not isinstance(gap, dict):
            continue
        if gap.get("relaxed") == "infeasible":
            for role, why in sorted((gap.get("barred") or {}).items()):
                admissible = why.get("admissible", 0)
                models = why.get("models", why.get("candidates", 0))
                causes = ",".join(
                    f"{key}={value}" for key, value in sorted(why.items())
                    if key not in ("models", "candidates", "admissible") and value
                ) or "none_barred"
                if admissible == 0:
                    names.append(
                        f"role:{role}:no_admissible_candidate"
                        f"({admissible}/{models} models admissible;{causes})"
                    )
                else:
                    names.append(
                        f"role:{role}:no_feasible_assignment"
                        f"({admissible}/{models} models admissible;{causes})"
                    )
            for note in gap.get("attempted") or ():
                names.append(f"relaxation_failed:{note}")
        elif gap.get("relaxed"):
            names.append(f"relaxed:{gap['relaxed']}")
    for router, why in sorted((refused or {}).items()):
        detail_items = list(why.get("violations") or []) if isinstance(why, dict) else []
        if isinstance(why, dict):
            tiers = why.get("tiers")
            if isinstance(tiers, dict):
                detail_items.extend(
                    _format_refused_tier(tier, value)
                    for tier, value in sorted(tiers.items())
                )
            elif isinstance(tiers, (list, tuple)):
                for item in tiers:
                    if isinstance(item, dict) and item.get("tier"):
                        detail_items.append(_format_refused_tier(item["tier"], item))
                    else:
                        detail_items.append(f"tier={item}")
        detail = ",".join(str(item) for item in detail_items)
        reason = why.get("reason") if isinstance(why, dict) else str(why)
        names.append(f"router:{router}:{reason}" + (f":{detail}" if detail else ""))
    return names


def run(args) -> int:
    """Execute a locked controller tick, refusing unverified or infeasible router writes."""
    settings = Settings.from_env(args.env_file)
    try:
        configured = policy.load()
    except policy.PolicyError as error:
        print(json.dumps({"error": "policy_unloaded", "detail": str(error)}, ensure_ascii=False))
        return 2
    token = policy.active.set(configured)
    try:
        return _run_configured(args, settings)
    finally:
        policy.active.reset(token)


def _run_configured(args, settings: Settings) -> int:
    """Dispatch a command only after its environment and policy are valid."""
    if args.home:
        settings.home = args.home
    if args.cooldown_cap_only and not args.repair_cooldowns:
        # --cooldown-cap-only only modifies --repair-cooldowns (see its
        # help text). Alone it used to fall through to a full refresh, so
        # name the mistake instead of silently doing a different job.
        print(json.dumps({"error": "cooldown_cap_only_requires_repair_cooldowns"}))
        return 1
    if args.micro is not None:
        settings.micro = csv(args.micro)

    if args.headroom_check or args.headroom_servers is not None:
        # Headroom runs in its own branch below and returns, so any other job
        # flag on the same command line would be dropped without a word. Name it
        # and refuse instead; ``--apply`` is the only flag that belongs to both.
        other_jobs = sorted(
            name for name, value in vars(args).items()
            if value is True and name not in ("apply", "headroom_check")
        )
        if other_jobs:
            print(json.dumps({"error": "headroom_cannot_combine_with_other_jobs", "flags": other_jobs}))
            return 1

    if args.sync_client_catalog:
        # The client catalogue sync ships in this package
        # (``client_catalog.py``). It used to be a loose script under
        # ~/.config/agent-gateway run by its own systemd timer, outside
        # version control; routing it through this flag means it runs from
        # the production checkout like every other gateway task. ``--home``
        # is the agent-gateway state directory, as for the other tasks.
        from .client_catalog import main as client_catalog_main

        argv = ["--apply"] if args.apply else []
        if args.home:
            argv += ["--home", str(args.home)]
        return client_catalog_main(argv)

    if args.headroom_check or args.headroom_servers is not None:
        # Headroom needs neither the LiteLLM master key nor the solver: the
        # balance lives in Traefik. Read-only check/preview stay non-blocking;
        # --apply holds auto-pool-refresh.lock so two runs cannot rewrite the
        # Traefik config at the same time.
        from . import headroom

        if args.headroom_servers is not None and args.apply:
            # Match the refresh path: hold auto-pool-refresh.lock so two runs
            # cannot rewrite the Traefik config at the same time, non-blocking
            # so an apply in flight simply skips this tick instead of hanging.
            settings.home.mkdir(parents=True, exist_ok=True)
            lock_path = settings.home / "auto-pool-refresh.lock"
            lock_path.touch()
            with lock_path.open("r") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    print(json.dumps({"skipped": "locked", "job": "headroom_servers"}))
                    return 0
                return headroom.run(args)
        return headroom.run(args)
    if args.live_fallbacks:
        # The fallback sanitizer ships in this package (``live.py``). Running it
        # through this flag leaves the host nothing to schedule but one script,
        # instead of a wrapper that re-declares the same paths and flags.
        from .live import main as live_main

        argv = ["--apply"] if args.apply else []
        if args.env_file:
            argv += ["--env-file", str(args.env_file)]
        argv += ["--base-url", settings.litellm_base]
        if args.prices:
            argv += ["--prices", str(args.prices)]
        if args.seed_file:
            argv += ["--seed-file", str(args.seed_file)]
        argv += ["--home", str(settings.home)]
        return live_main(argv)
    missing = required_env(settings)
    if missing:
        print(json.dumps({"error": "missing environment", "names": missing}))
        return 1

    settings.home.mkdir(parents=True, exist_ok=True)
    # The cap-only cooldown pass only shortens Redis TTLs; it must not
    # queue behind a 27-minute watch tick on the refresh lock, or the
    # five-minute cadence never runs (every run skipped locked on
    # 2026-12-29). It takes its own lock; the compare-and-set in the cap
    # makes a concurrent watch tick safe.
    lock_path = settings.home / (
        "auto-pool-cooldown-cap.lock"
        if args.repair_cooldowns and args.cooldown_cap_only
        else "auto-pool-refresh.lock"
    )
    lock_path.touch()
    with lock_path.open("r") as handle:
        # The five-minute watch tick skips when locked; the next tick is
        # minutes away. The hourly catalogue sync is the only credential
        # discovery pass, and a watch tick now runs longer than its
        # cadence, so a single non-blocking attempt usually lands inside a
        # tick and discovery silently skips the hour. It queues behind the
        # tick instead, bounded so a wedged holder cannot pile up waiters.
        wait = SYNC_CATALOGS_LOCK_WAIT_SECONDS if args.sync_catalogs else 0
        if not acquire_refresh_lock(handle, wait):
            print(json.dumps({"skipped": "locked"}))
            return 0
        return _run_locked(args, settings)


SYNC_CATALOGS_LOCK_WAIT_SECONDS = 1800


def acquire_refresh_lock(handle, wait_seconds: float) -> bool:
    """Take the refresh lock, polling until the wait budget runs out."""
    deadline = time.monotonic() + max(0.0, wait_seconds)
    while True:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(0.5, remaining))


def _run_locked(args, settings: Settings) -> int:
    """Execute one refresh or maintenance command while holding the lock."""
    litellm = Client(settings.litellm_base, settings.key)
    # The provider-specific syncs and upkeep jobs keep their own cadence but no
    # longer need a script of their own: one cron entry now calls this program.
    upkeep_dispatch = (
        args.sync_catalogs or args.sync_cliproxy or args.sync_batch or args.maintenance
        or args.supported_parameters or args.repair_cooldowns or args.health_report
        or args.retirements or args.tune or args.sync_tool_claims or args.tool_calling
        or args.verify_tool_calling or args.dedupe
    )
    if args.audit and upkeep_dispatch:
        # Both are terminal modes ("... and exit"): running the upkeep pass
        # first would silently drop the audit and still exit 0, and probing
        # every endpoint as a side effect of a maintenance tick is not what
        # either flag asked for. Refuse the combination before any write --
        # in particular before the recovery replay and the response-guard
        # registration below, which an --apply run would otherwise perform
        # on its way to being rejected.
        print(json.dumps({
            "error": "audit_conflicts_with_upkeep",
            "detail": "--audit cannot be combined with a sync/maintenance flag; "
                      "run them separately",
        }))
        return 1
    if args.provider_risk_shadow:
        # Evidence only: no recovery replay, no response-guard write, no
        # allocation.  The record lands beside the binary rule it shadows.
        rows = models(litellm)
        try:
            report = record_provider_risk_shadow(rows, None, None, settings.home)
        except Exception as error:  # noqa: BLE001 - report, do not allocate
            print(json.dumps({
                "result": "provider_risk_shadow_failed",
                "error": type(error).__name__,
            }))
            return 1
        print(json.dumps(
            {"result": "provider_risk_shadow", "provider_risk_shadow": report},
            ensure_ascii=False,
        ))
        return 0 if report.get("recorded") else 1
    pending_path = settings.home / "auto-pool-fallback-pending"
    recovery_receipt = settings.home / "auto-pool-apply-recovery.json"
    if args.apply and recovery_receipt.exists():
        # Recover before planning or any other writes, including empty-plan ticks.
        try:
            pending_path.touch()
            apply_changes(litellm, [], recovery_receipt=recovery_receipt)
        except (OSError, ValueError, RuntimeError) as error:
            print(json.dumps({"result": "rejected", "error": str(error)}))
            return 1
    response_guard_report = None
    if args.apply:
        # A refusal or empty answer returned as HTTP 200 never reaches the
        # router's error fallback walk.  Keep the deployment guard copied
        # into the mounted callback module and registered; fail closed if
        # either half cannot be proven.
        response_guard_report = response_guard.ensure_response_guard(
            litellm, settings.home, apply=True
        )
        if response_guard_report.get("error"):
            print(json.dumps({
                "result": "response_guard_failed",
                "response_guard": response_guard_report,
            }))
            return 1
    clock = _Clock()

    if upkeep_dispatch:
        rows = models(litellm)
        try:
            banned_models = operator_bans.load(
                settings.home / operator_bans.DEFAULT_FILENAME
            )
        except (OSError, ValueError) as error:
            print(json.dumps({"error": "operator_bans_unreadable", "detail": str(error)[:200]}))
            return 1
        catalog_path = args.prices or (settings.home / "litellm-model-prices-main.json")
        prices = {}
        try:
            if catalog_path and Path(catalog_path).exists():
                prices = json.loads(Path(catalog_path).read_text())
        except (OSError, ValueError):
            prices = {}
        output = {"response_guard": response_guard_report}
        rate_limit_unreadable = False
        if args.sync_catalogs or args.sync_tool_claims:
            # Public directories describe the model, not the deployment, and
            # their positive tool-calling claims are the only evidence many
            # routes ever get. The fetch keeps its own cadence: the frequent
            # refresh consumes this cache instead of calling the directories.
            from . import tool_claims

            output["tool_claims"] = tool_claims.sync(
                litellm, rows, settings.home, prices=prices,
                apply=args.apply, force=args.sync_tool_claims,
            )
        if args.sync_cliproxy:
            from . import cliproxy_catalog

            output["cliproxy_catalog"] = cliproxy_catalog.sync(
                litellm, settings.home, rows, apply=args.apply,
                targets=args.cliproxy_model,
            )
        if args.sync_catalogs:
            output["catalogs"] = sync_provider_catalogs(
                litellm, settings.home, rows, prices, apply=args.apply,
                banned=banned_models,
            )
            output["cliproxy_recovery"] = cliproxy_recovery_sweep(
                litellm, rows,
                lambda model_id: deployment_health_detail(litellm, model_id),
                home=settings.home,
                cliproxy_base=settings.cliproxy_base,
                cliproxy_key=settings.cpkey,
                management_key=os.environ.get("CLIPROXY_MANAGEMENT_KEY", ""),
                direct_verify=lambda model_id: verify_deployment(litellm, model_id),
                pause_delays=CLIPROXY_PAUSE_DELAYS,
                apply=args.apply,
            )
        if args.sync_batch:
            output["batch_sync"] = sync_batch(
                litellm, rows, settings.home, prices=prices, apply=args.apply,
                banned=banned_models,
            )
        if args.supported_parameters:
            output["supported_parameters"] = parameter_sources.enrich(
                litellm, rows, settings.home, apply=args.apply,
                refresh_source=True, url=args.supported_parameters_url
            )
        if args.dedupe:
            # Two rows on one route are one route written twice. They are cheap
            # to remove and expensive to leave: every count, including the
            # catalogue ceilings, is measured against them.
            output["dedupe"] = dedupe_run(litellm, rows, apply_write=args.apply)
        if args.maintenance:
            output["prompt_cache_drop"] = prompt_cache_drop_pass(
                litellm, rows, apply=args.apply
            )
            output["provider_prefix"] = provider_prefix_pass(
                litellm, rows, apply=args.apply
            )
            output["routing_suffix"] = routing_suffix_pass(
                litellm, rows, apply=args.apply
            )
            output["case_normalize"] = case_normalize_pass(
                litellm, rows, apply=args.apply
            )
            output["router_metadata"] = router_metadata_pass(
                litellm, rows, apply=args.apply
            )
            if args.apply and any(
                change["action"] == "updated"
                for change in output["routing_suffix"] + output["case_normalize"]
            ):
                rows = models(litellm)
            output["numeric_suffix"] = rename_numeric_suffix_groups(
                litellm, rows, apply=args.apply
            )
            if args.apply and any(
                change["action"] == "updated"
                for change in output["numeric_suffix"]
            ):
                rows = models(litellm)
            output["context_sync"] = context_sync_pass(
                litellm, rows, prices, apply=args.apply
            )
            output["output_cap"] = output_cap_pass(
                litellm, rows, apply=args.apply
            )
            output["effort_suffix"] = effort_suffix_pass(
                litellm, rows, prices, apply=args.apply
            )
            output["chat_only_transport"] = chat_only_transport_pass(
                litellm, rows, apply=args.apply
            )
            if args.apply and any(
                change["action"] == "updated" for change in output["effort_suffix"]
            ):
                rows = models(litellm)
            output["price_sync"] = price_sync_pass(
                litellm, rows, prices, apply=args.apply
            )
            output["cliproxy_rate_limit"] = cliproxy_rate_limit_report(
                litellm, rows, settings, args.apply
            )
            # A failed episode write is as unsafe as an unreadable file: the
            # next tick would not know this tick's probes. Fail closed, as the
            # quarantine path of a refresh does, and keep the replan marker so
            # the unsaved observation is never taken for durable state.
            rate_limit_unsaved = (
                output["cliproxy_rate_limit"].get("state_readable") is False
                or output["cliproxy_rate_limit"].get("state_saved") is False
            )
            rate_limit_unreadable = rate_limit_unreadable or rate_limit_unsaved
            if args.apply and rate_limit_unsaved:
                (settings.home / "auto-pool-replan-pending").touch()
            output["cliproxy_rate_limit_heal"] = heal_stuck_cliproxy_cooldowns(
                output["cliproxy_rate_limit"],
                home=settings.home,
                cliproxy_base=settings.cliproxy_base,
                management_key=os.environ.get("CLIPROXY_MANAGEMENT_KEY", ""),
                apply=args.apply,
            )
            if args.apply and output["cliproxy_rate_limit_heal"].get("action") == "reset":
                (settings.home / "auto-pool-replan-pending").touch()
        if args.repair_cooldowns:
            output["cooldowns"] = repair_cooldowns(
                litellm, rows, settings.home, apply=args.apply,
                cap_only=args.cooldown_cap_only,
            )
            if args.cooldown_cap_only:
                # The five-minute cap-only pass caps cooldown TTLs.
                # Pinning routers open is a separate model_info patch (with
                # its own verification); it belongs to the full repair
                # pass, not this one.
                output["router_cooldowns"] = {"skipped": "cooldown_cap_only"}
            else:
                # A cooled router is not a cooled upstream: it is the name the
                # client asks for, so its cooldown takes the whole pool out
                # of service.
                output["router_cooldowns"] = exempt_router_cooldowns(
                    litellm, rows, settings.home, apply=args.apply
                )
        if args.health_report:
            output["health"] = health_report(
                litellm, rows, settings.home, redact=settings.key
            )
            # The stored rate-limit episodes, read without probing anything. A
            # maintenance pass in the same run already measured them this
            # tick; its report (with the probes and clears) is kept.
            stored_rate_limit = rate_limit.snapshot(settings.home)
            rate_limit_unreadable = rate_limit_unreadable or (
                stored_rate_limit.get("state_readable") is False
            )
            output.setdefault("cliproxy_rate_limit", stored_rate_limit)
        if args.retirements:
            try:
                output["retirements"] = retirements.sync(
                    litellm, rows, settings.home, apply=args.apply
                )
            except (OSError, ValueError) as error:
                print(json.dumps({
                    "retirements": {"error": str(error)[:200]},
                }))
                return 1
        if args.tune:
            output["tuning"] = tuning.tune(litellm, apply=args.apply)
        if args.sync_catalogs or args.tool_calling:
            # A catalogue sync is already a network maintenance pass; filling
            # the blank tool flags here keeps the hourly job the only schedule
            # an operator needs. A failed source is reported, never raised.
            if args.apply:
                # The provider syncs above may have registered deployments
                # after ``rows`` was read; enrich the registry they produced.
                fresh = litellm.get("/model/info")
                fresh_rows = fresh.get("data")
                if fresh.get("error_status") is None and isinstance(fresh_rows, list):
                    rows = [row for row in fresh_rows if isinstance(row, dict)]
            output["tool_calling"] = tool_sources.enrich(
                litellm, rows, settings.home, apply=args.apply,
                refresh=args.refresh_tool_sources,
            )
        if args.verify_tool_calling:
            # Every chat deployment is probed, not only the ones a catalogue
            # happened to name. The report keeps the unresolved ones on a
            # worklist with the probe's own reason instead of counting silence
            # as coverage.
            verify_aliases = retirements.current_aliases(litellm)
            if verify_aliases is None:
                verify_aliases = retirements.derived_aliases(rows)
            output["tool_verification"] = tool_verify.verify(
                litellm, rows, settings.home,
                aliases=set(verify_aliases or ()), apply=args.apply,
                limit=args.tool_probe_limit,
                workers=args.tool_probe_workers,
            )
        print(json.dumps(output, ensure_ascii=False))
        # The report is printed first, then the exit code is decided: an
        # unreadable episode file or a failing catalogue sync must not hide
        # the health data the run already collected.
        if rate_limit_unreadable:
            return 1
        if any(
            item.get("error") == "removal_ledger_unconfirmed"
            for item in (output.get("tool_verification") or {}).get("remove_errors", [])
        ):
            return 1
        proxy_result = output.get("cliproxy_catalog")
        if isinstance(proxy_result, dict) and (
            proxy_result.get("errors") or proxy_result.get("error") or proxy_result.get("skipped")
        ):
            return 1
        return 0

    if args.audit:
        # The audit is a receipt over every row, not a candidate shortlist. It
        # exits before any planning so an inspection run never writes a tier.
        # It reads its own rows and aliases here: the refresh path below only
        # assigns them after the solver check, which an inspection run must
        # not depend on.
        from .audit import run as audit_run

        rows = models(litellm)
        group_aliases = retirements.current_aliases(litellm)
        if group_aliases is None:
            group_aliases = retirements.derived_aliases(rows)
        receipt = audit_run(rows, litellm, aliases=set(group_aliases or ()))
        print(json.dumps({"audit": receipt}, ensure_ascii=False))
        return 0 if receipt["totals"]["accounted"] else 1

    # The pool is the solution of a program. Without the solver there is no
    # assignment, and the previous one stays live: refusing here -- before the
    # gateway is read -- is what keeps a rule-based answer from being published
    # under the optimizer's name. Maintenance commands (catalog syncs, health
    # reports, retirements, ...) do not assign roles, so this check only guards
    # the normal refresh path below.
    try:
        require_role_optimizer()
    except RuntimeError as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False))
        return 1

    rows = models(litellm)
    try:
        banned_models = operator_bans.load(settings.home / operator_bans.DEFAULT_FILENAME)
    except (OSError, ValueError) as error:
        print(json.dumps({"error": "operator_bans_unreadable", "detail": str(error)[:200]}))
        return 1
    # Enforce before discovery or any registration write; preview only reports.
    try:
        if banned_models:
            # Applied rows are the readback; preview rows are the planning
            # view with banned deployments marked blocked. Either way the
            # plan below must not select a banned model.
            rows = operator_bans.enforce(litellm, rows, banned_models, apply=args.apply)
            clock.mark("operator_bans")
    except ValueError as error:
        print(json.dumps({"error": "operator_bans_failed", "detail": str(error)[:200]}))
        return 1
    clock.mark("models")

    # An alias is a redirect that LiteLLM serves from its target, so it is not a
    # second model: read the map once here and keep it out of probes and tiers.
    # ``None`` is an unreadable map, not an empty one. Treating it as empty lets
    # every alias row through as a real candidate and into a probe. The registry
    # still names the redirects -- LiteLLM repeats the target's deployment under
    # each alias name -- so use that instead of giving up on the tick.
    group_aliases = retirements.current_aliases(litellm)
    aliases_source = "router_settings"
    if group_aliases is None:
        group_aliases = retirements.derived_aliases(rows)
        aliases_source = "registry"
    clock.mark("aliases")

    pending_removal_errors = (
        reconcile_pending_removals(litellm, settings.home) if args.apply else []
    )
    if pending_removal_errors:
        print(json.dumps({"result": "removal_reconciliation_failed",
                          "removal_errors": pending_removal_errors}, ensure_ascii=False))
        return 1

    audit_applied = 0
    audit_tool_records: dict[str, dict] = {}
    if args.audit_receipt:
        # A receipt is only evidence for the deployments it measured; applying
        # it writes verified tool records into these rows, which is what the
        # contract program compiles. Declared metadata is never promoted.
        from .audit import apply as audit_apply
        from .audit import load as audit_load

        receipt = audit_load(args.audit_receipt)
        rows, audit_applied = audit_apply(rows, receipt)
        audit_tool_records = {
            str(identifier): info["tool_calling"]
            for row in rows
            if (identifier := (row.get("model_info") or {}).get("id"))
            and isinstance((info := row.get("model_info")), dict)
            and isinstance(info.get("tool_calling"), dict)
            and info["tool_calling"].get("verified") is True
            and info["tool_calling"].get("method") == "deployment_audit"
        }

    # A retirement notice is a date, not a probe: a model past its date must not
    # be re-planned or routed, while one still before its date keeps serving.
    try:
        retired_models = retirements.retired_now(settings.home)
        retirement_report = retirements.report(settings.home)
        retirements.attach_replacements(retirement_report, rows, retired_models)
        replacements = retirements.retirement_replacements(retirement_report)
    except (OSError, ValueError) as error:
        # Reading the ledger failed, which is not the same as "nothing is
        # retired": the undated legacy list may name models that must stay
        # unroutable. Stop instead of re-admitting them for one run.
        print(json.dumps({"error": "retirements_unreadable", "detail": str(error)[:200]}))
        return 1

    # A model the upstream answered 404 for is recorded in the removal ledger.
    # It may still be registered in the pool (a prior run added it before the
    # 404), so detect it here and keep it out of discovery and routing, the
    # same way a retired model is handled.
    from . import catalog as _catalog
    try:
        removed_models = _catalog.active_removed(_catalog.load_removed(settings.home))
    except (OSError, ValueError):
        removed_models = set()

    # SOUL item 3: a ledgered model that is still registered in the pool keeps
    # being routed even though the upstream already withdrew it. Delete those
    # rows before discovery and planning so they can never be selected again.
    purge_report = None
    confirmed_purge_ids: set[str] = set()

    def live_rows() -> list[dict]:
        rows = models(litellm)
        rows = [
            row for row in rows
            if str((row.get("model_info") or {}).get("id") or "")
            not in confirmed_purge_ids
        ] if confirmed_purge_ids else rows
        for row in rows:
            identifier = str((row.get("model_info") or {}).get("id") or "")
            tool_record = audit_tool_records.get(identifier)
            if tool_record:
                info = dict(row.get("model_info") or {})
                info["tool_calling"] = dict(tool_record)
                row["model_info"] = info
        return rows

    if removed_models:
        purge_report = _catalog.purge_removed(
            litellm, rows, settings.home, apply=args.apply,
        )
        if args.apply and purge_report.get("removed"):
            # Re-read after deletions so the rest of this run plans against the
            # registry as it now is. A confirmed deletion stays excluded from the
            # rest of this run whether /model/info re-reads or not: a replica
            # can still list the deleted row right after its own readback, and
            # that row must not be planned or routed again this tick.
            deleted_ids = {
                str(item.get("deployment"))
                for item in purge_report.get("removed") or []
                if item.get("deployment")
            }
            confirmed_purge_ids.update(deleted_ids)
            try:
                fresh = litellm.get("/model/info")
            except (OSError, ValueError, TypeError):
                # A malformed-JSON or transport failure on the re-read must
                # not abort the refresh: the fallback below plans from the
                # pre-delete snapshot minus the confirmed deletions.
                fresh = None
            fresh_rows = fresh.get("data") if isinstance(fresh, dict) else None
            if (
                isinstance(fresh, dict)
                and fresh.get("error_status") is None
                and isinstance(fresh_rows, list)
            ):
                fresh = [
                    row for row in fresh_rows
                    if isinstance(row, dict)
                    and str((row.get("model_info") or {}).get("id") or "") not in deleted_ids
                ]
                # Overlay only receipt-proven tool records on fresh registry
                # rows; the snapshot must not replace concurrently changed data.
                for row in fresh:
                    identifier = str((row.get("model_info") or {}).get("id") or "")
                    tool_record = audit_tool_records.get(identifier)
                    if tool_record:
                        info = dict(row.get("model_info") or {})
                        info["tool_calling"] = dict(tool_record)
                        row["model_info"] = info
                rows = fresh
            else:
                rows = [
                    row for row in rows
                    if str((row.get("model_info") or {}).get("id") or "") not in deleted_ids
                ]
            try:
                removed_models = _catalog.active_removed(
                    _catalog.load_removed(settings.home))
            except (OSError, ValueError):
                removed_models = set()

    # Routers and their aliases are configuration, not capacity: they hold no
    # deployment of their own, so a coverage or availability count that includes
    # them measures the config rather than the pool.
    managed_routers = discover_router_names(rows)
    not_routed = managed_routers | set(group_aliases or ())

    # Registration metadata is a claim; the external price catalogue is the
    # reference for which upstream models can actually answer a decision request.
    catalog_path = args.prices or (settings.home / "litellm-model-prices-main.json")
    catalog = {}
    try:
        if catalog_path and Path(catalog_path).exists():
            catalog = json.loads(Path(catalog_path).read_text())
    except (OSError, ValueError):
        catalog = {}
    modality_scores = load_modality_benchmarks(settings.home)
    clock.mark("prices")

    # A model missing from the registry is invisible to the router, and the
    # upstream catalogue is the only place a new one exists. Registration is
    # separate from the block sweep: only a probe can prove a deployment dead,
    # while an account's credit cannot be proven from one deployment.
    # Discovery is part of an applied refresh, not an opt-in extra: a model the
    # upstream catalogue carries but the gateway does not is invisible to every
    # later stage. A preview stays read-only unless the flag asks for the plan.
    catalog_sync = None
    case_changes: list[dict] = []
    router_changes: list[dict] = []
    output_cap_changes: list[dict] = []
    if args.sync_catalog or args.apply:
        # A group alias repeats its target's deployment row under the alias
        # name; counting it inflates the registry ceiling and replans redirects.
        alias_names = set(group_aliases or ())
        case_changes = case_normalize_pass(
            litellm, rows, apply=args.apply, aliases=alias_names,
        )
        if args.apply and any(change.get("action") == "updated" for change in case_changes):
            rows = live_rows()
        router_changes = router_metadata_pass(litellm, rows, apply=args.apply)
        if args.apply and any(change.get("action") == "updated" for change in router_changes):
            rows = live_rows()
        # An output window declared at or above the whole context must be
        # corrected before allocation and client catalogues read it, or the
        # pool keeps handing the deployment requests it must reject.
        output_cap_changes = output_cap_pass(litellm, rows, apply=args.apply)
        if args.apply and any(
            change.get("action") == "updated" for change in output_cap_changes
        ):
            rows = live_rows()
        catalog_rows = [
            row for row in rows
            if row.get("model_name") not in alias_names
        ]
        catalog_sync = sync_catalog(
            litellm, catalog_rows, settings.home, prices=catalog, apply=args.apply,
            banned=banned_models
        )
        if catalog_sync.get("error") in REMOVAL_STOP_ERRORS:
            (settings.home / "auto-pool-replan-pending").touch()
            print(json.dumps({"result": catalog_sync["error"],
                              "catalog_sync": catalog_sync}, ensure_ascii=False))
            return 1
        if args.apply and catalog_sync.get("actions"):
            rows = live_rows()  # the new groups are routable from here on

    # Guests are models the operator can use that no catalogue sync carries: a
    # free upstream router, a decision endpoint, a preview alias. They are
    # declared in a file and registered here, because a model the router does
    # not know about cannot be routed to at all.
    clock.mark("catalog_sync")
    guests = load_guests(args.guests or (settings.home / "auto-pool-guests.json"))
    guest_results: list[dict] = []
    if guests and args.register:
        guests = [guest for guest in guests if guest.get("model_name") not in banned_models]
        if args.apply:
            guest_results = ensure_guests(litellm, guests, rows)
            rows = live_rows()  # the new groups are routable from here on
        else:
            guest_results = [
                {
                    "model": guest["model_name"],
                    "action": (
                        "present" if registered(rows, guest["model_name"])
                        else "would_register"
                    ),
                }
                for guest in guests
            ]

    # A model whose tool support no probe has measured can still enter a tool
    # tier when a public directory describes it. The directory fetch runs on
    # the slow catalogue cadence; here the cache is recorded on the deployment,
    # so every later stage -- including the applied-config integrity re-check --
    # reads the same weaker evidence. A verified record is never rewritten.
    from . import tool_claims

    tool_claim_report = tool_claims.record(
        litellm, rows, settings.home, apply=args.apply
    )
    if args.apply and tool_claim_report.get("patched"):
        rows = models(litellm)
    # Missing cost metadata is repaired on every applied refresh, not only on
    # the separate maintenance tick: a deployment without prices cannot be
    # priced by the role/tier LP and stays unpriced until the next maintenance
    # slot. The pass only fills deployments that carry no cost at all.
    price_sync = price_sync_pass(
        litellm, rows, catalog, apply=args.apply
    )
    if args.apply and any(
        change.get("action") == "updated" for change in price_sync
    ):
        rows = models(litellm)
    clock.mark("tool_claims")

    # A one-token probe is a sample, not the truth about a busy model. Read the
    # real traffic log once per run so a model that is answering requests right
    # now is never taken out of the pool by this run's probes. ``None`` means the
    # log could not be read, which is treated as "possibly in use" so an outage
    # cannot silently empty the router.
    clock.mark("register")
    in_use = in_use_models(recent_traffic(litellm, use_db=True))
    clock.mark("traffic")

    # Blocks are capacity, so the same probe that chooses a model keeps the flags
    # honest: a group that answers is unblocked, one that cannot is narrowed.
    budget_quarantine: list[dict] = []
    cliproxy_recovery: list[dict] = []
    cliproxy_rate_limit: dict = rate_limit.snapshot(settings.home)
    cliproxy_rate_limit_heal: dict = {}
    settings.home.mkdir(parents=True, exist_ok=True)
    pending_marker = settings.home / "auto-pool-replan-pending"
    quarantine: list[dict] = []
    structure_quarantine: list[dict] = []
    live_failure_quarantine: list[dict] = []
    blocked_recovery: list[dict] = []
    managed: set[str] = set()
    failure_report = spend_failure_report() if args.quarantine else {"available": False, "rows": []}
    if args.quarantine:
        # Budget is per key: one budget-exceeded answer blocks every deployment
        # sharing that credential, even when a sibling key still answers.
        budget_quarantine = budget_sweep(
            litellm, rows,
            lambda model_id: deployment_health(litellm, model_id),
            apply=args.apply,
        )
        if budget_quarantine and args.apply:
            rows = models(litellm)
        clock.mark("budget_quarantine")

        # Detect stuck CLIProxyAPI cooldowns (overdue timer, frozen countdown,
        # or upstream OAuth quota already reset) before recovery sweeps so a
        # cleared stale cooldown unblocks the recovered deployments this tick.
        cliproxy_rate_limit = cliproxy_rate_limit_report(
            litellm, rows, settings, args.apply
        )
        if cliproxy_rate_limit.get("state_saved") is False:
            if args.apply:
                pending_marker.touch()
            print(json.dumps({"result": "rate_limit_state_write_failed",
                              "cliproxy_rate_limit": rate_limit.summary(cliproxy_rate_limit)}))
            return 1
        cliproxy_rate_limit_heal = heal_stuck_cliproxy_cooldowns(
            cliproxy_rate_limit,
            home=settings.home,
            cliproxy_base=settings.cliproxy_base,
            management_key=os.environ.get("CLIPROXY_MANAGEMENT_KEY", ""),
            apply=args.apply,
        )
        clock.mark("cliproxy_rate_limit")

        # A recovered account or provider must not stay dark behind a stale
        # credit/plain block. Only a direct ok health answer clears it.
        blocked_recovery = blocked_recovery_sweep(
            litellm, rows,
            lambda model_id: deployment_health(litellm, model_id),
            apply=args.apply, operator_bans=banned_models,
        )
        if blocked_recovery and args.apply:
            rows = models(litellm)
        clock.mark("blocked_recovery")

        # CLIProxyAPI multiplexes OAuth accounts behind one shared credential:
        # unblock deployments once new credentials or quota resets restore them.
        cliproxy_recovery = cliproxy_recovery_sweep(
            litellm, rows,
            lambda model_id: deployment_health_detail(litellm, model_id),
            home=settings.home,
            cliproxy_base=settings.cliproxy_base,
            cliproxy_key=settings.cpkey,
            management_key=os.environ.get("CLIPROXY_MANAGEMENT_KEY", ""),
            direct_verify=lambda model_id: verify_deployment(litellm, model_id),
            pause_delays=CLIPROXY_PAUSE_DELAYS,
            apply=args.apply,
        )
        if cliproxy_recovery and args.apply:
            rows = models(litellm)
        clock.mark("cliproxy_recovery")

        managed: set[str] = set()
        for row in rows:
            if not is_router(row):
                continue
            config = (row.get("litellm_params") or {}).get(
                "complexity_router_config"
            ) or {}
            for entries in (config.get("tiers") or {}).values():
                managed.update(entries)
        # Only chat solvers: a media tier is judged by its own modality, and a
        # decision model is handled by the classifier probe, not a chat probe.
        managed = {name for name in managed if chat_capable(rows, name, catalog)}
        # An alias is served by its target, so probing it would judge the target
        # twice; the redirect belongs in the alias map, not in the probe set.
        # The map read at the top of this run is the only alias source: a second
        # failed read must not quietly re-admit the redirects it excluded.
        managed -= set(group_aliases)
        quarantine = quarantine_sweep(
            litellm, rows, managed,
            lambda name: probe(litellm, name), apply=args.apply,
            health=lambda model_id: deployment_health(litellm, model_id),
            in_use=in_use,
            recovery_path=settings.home / "auto-pool-quarantine-recovery.json",
        )
        if quarantine and args.apply:
            rows = models(litellm)
        clock.mark("quarantine")

        # The traffic log judges every pooled group, not only the ones a tier
        # routes right now: a deployment a client calls by name is still one the
        # gateway forwards to, and one answering 500 on every call is capacity
        # that never comes back on its own.
        pooled = set(managed) | set(
            catalogue(rows, args.prefix, csv(args.suffixes), aliases=group_aliases)
        )
        decision_only = set(decision_models(rows))
        decision_ids = {
            str((row.get("model_info") or {}).get("id") or "")
            for row in rows if row.get("model_name") in decision_only
        }
        chat_failure_stats = [
            entry for entry in failure_stats_from_report(failure_report)
            if entry.get("model_id") not in decision_ids
        ]
        live_failure_quarantine = live_failure_sweep(
            litellm, rows, pooled | decision_only,
            chat_failure_stats + decision_failure_stats_from_report(rows, failure_report),
            apply=args.apply,
        )
        if live_failure_quarantine and args.apply:
            rows = models(litellm)
        clock.mark("live_failure")

        # A group answer hides the deployment that gave it: one healthy sibling
        # makes the group probe pass while a deployment behind it 400s every time
        # the router picks it. Judge each deployment on its own answer.
        structure_quarantine = verify_deployments(
            litellm, rows, managed,
            lambda model_id: deployment_health_detail(litellm, model_id),
            apply=args.apply, in_use=in_use, operator_bans=banned_models,
        )
        if structure_quarantine and args.apply:
            rows = models(litellm)
        clock.mark("structure_quarantine")

        # The sweeps above unblocked these deployments with their own probe and
        # registry readback, after the watcher had already held them out of the
        # plan. Drop the stale verdict now, so the same tick's availability and
        # drift checks compile the recovery instead of the earlier exclusion.
        recovered_ids = {
            action["deployment"]
            for sweep in (blocked_recovery, cliproxy_recovery, live_failure_quarantine)
            for action in sweep
            if isinstance(action, dict)
            and action.get("action") == "unblocked"
            and action.get("reason") != "live_failure_cooldown_elapsed"
            and isinstance(action.get("deployment"), str)
        }
        if recovered_ids:
            rate_limit.reconcile_recovered(cliproxy_rate_limit, recovered_ids)

    tier_fallbacks: dict | None = None
    router_cooldowns: dict | None = None

    # LiteLLM's registrations are the routing truth: a model the proxy lists but
    # LiteLLM does not register can never serve a request. The proxy stays an
    # explicit opt-in for setups that treat its /v1/models as authoritative.
    if args.catalogue_proxy and settings.cpkey:
        cliproxy = Client(settings.cliproxy_base, settings.cpkey, timeout=30)
        from .tiers import ROUTERS

        names = discover(
            cliproxy,
            args.prefix,
            csv(args.suffixes),
            aliases=group_aliases,
            router_names=discover_router_names(rows) | set(ROUTERS),
        )
        source = "cliproxy"
    else:
        names = catalogue(rows, args.prefix, csv(args.suffixes), aliases=group_aliases)
        source = "litellm"
    clock.mark("names")
    # A removal ledger entry names one deployment's group. Keep the group when
    # the registry still carries a sibling deployment; only an absent group is
    # a stale selected member that must force a re-plan.
    excluded_models = active_excluded_models(
        rows, retired=retired_models, removed=removed_models,
    )
    if excluded_models:
        # A removed deployment is not enough to remove its whole group: another
        # registered deployment may still serve the same model name. Keep the
        # ledger for preventing re-registration, but only exclude groups with no
        # surviving row in the current registry.
        kept = filter_excluded_models(
            names, removed_models, rows, retired=retired_models,
        )
        if len(kept) != len(names):
            retirement_report["excluded_from_pool"] = sorted(
                set(names) - set(kept)
            )
        names = kept
    if not names:
        print(json.dumps({"error": "no models discovered"}))
        return 1
    current_fp = fingerprint(rows, names, aliases=group_aliases or ())
    quarantined: list[str] = []

    router_names = discover_router_names(rows)

    state_path = settings.home / "auto-pool-state.json"
    cache_path = settings.home / "auto-pool-aa-cache.json"
    pending_path = settings.home / "auto-pool-fallback-pending"
    replan_path = pending_marker
    fallback_pending = pending_path.exists()
    # A leftover auto/auto-* edge is drift the fingerprint cannot see: it retries
    # a failed request outside the tier the router chose, so an applied tick
    # must remove it even when no model changed.
    try:
        auto_fallbacks = auto_fallback_edges(litellm, routers=router_names) if args.apply else []
    except (ValueError, RuntimeError) as error:
        pending_path.touch()
        print(json.dumps({
            "result": "fallbacks_failed" if args.watch else "rejected",
            "error": str(error),
        }))
        return 1
    frozen_quality = None
    quality_floors = {}
    quality_report: dict = {"configured": False, "reason": "offline_evaluation_not_configured"}
    if settings.quality_config is not None:
        try:
            frozen_quality = quality_evidence.load(settings.quality_config)
            quality_floors, quality_anchors = quality_evidence.anchor_floors(frozen_quality)
            quality_report = {"configured": True, "anchors": quality_anchors,
                              "floors": quality_floors, "digest": frozen_quality.digest}
        except quality_evidence.QualityEvidenceError as error:
            print(json.dumps({"error": str(error), "result": "quality_evidence_refused"}))
            return 1
    state = load_json(state_path)
    previous_oauth_exhausted = sorted(
        str(name) for name in (state.get("oauth_exhausted") or ()) if name
    )
    previous_oauth_deployments = sorted(
        str(dep) for dep in (state.get("oauth_exhausted_deployments") or ()) if dep
    )
    previous_oauth_probe_ids = _load_oauth_quota_ids(settings.home, state)
    oauth_probe_status: dict = {}
    oauth_exhausted_ids = cliproxy_oauth_exhausted_ids(
        rows, settings, previous_ids=previous_oauth_probe_ids,
        probe_status=oauth_probe_status,
    )
    oauth_exhausted_deployments = sorted(oauth_exhausted_ids)
    oauth_quota_saved = True
    quota_history_report: dict = {"recorded": 0, "resets": []}
    if args.apply and oauth_probe_status.get("observed"):
        oauth_quota_saved = _save_oauth_quota_ids(settings.home, oauth_exhausted_deployments)
        # Append-only quota history: the exhausted-id file above is
        # overwritten each tick, so a window that reset early left no
        # record of when, or of the USD worth it delivered. Recorded
        # here, before any fingerprint skip, so every applied tick
        # observes the windows it priced.
        quota_history_report = record_quota_history(
            rows, oauth_probe_status.get("quotas"),
            oauth_probe_status.get("owners"), settings.home)
    oauth_exhausted_groups = sorted(
        unavailable_groups(rows, oauth_exhausted_ids) - unavailable_groups(rows, ())
    )
    oauth_drift = (
        oauth_exhausted_groups != previous_oauth_exhausted
        or oauth_exhausted_deployments != previous_oauth_deployments
    )
    # A retired default is drift too: it sits outside the tiers and the
    # fingerprint, so only the full plan replaces it.
    retirement_drift = bool(
        excluded_models & (set(selected_models(rows)) | router_defaults(rows))
    )
    stored_rate_limit = rate_limit.snapshot(settings.home)
    if stored_rate_limit.get("state_readable") is False:
        cliproxy_rate_limit["state_saved"] = False
        cliproxy_rate_limit["state_error"] = "state_read_failed"
        if args.apply:
            # Fail closed, as the watcher's own read failure does above: a
            # plan published from an unreadable episode file would clear the
            # replan and recovery markers on a guess.
            pending_marker.touch()
            rate_limit.overlay_stored(cliproxy_rate_limit, stored_rate_limit)
            print(json.dumps({"result": "rate_limit_state_read_failed",
                              "cliproxy_rate_limit": rate_limit.summary(cliproxy_rate_limit)}))
            return 1
    # A healthy run's exclusion lists are this tick's own measurements; only a
    # failed save (or an unreadable file above) falls back to the persisted
    # lists, so an unsaved observation cannot masquerade as durable state.
    rate_limit.overlay_stored(cliproxy_rate_limit, stored_rate_limit)
    # A tier still naming a redirect has to be rebuilt from real groups, even
    # when nothing about the catalogue changed.
    alias_drift = bool(set(group_aliases) & set(selected_models(rows)))
    # A tier still naming ``lfm-3-1.7b-openrouter`` is drift the fingerprint
    # cannot see either: rebuild it under the canonical name (ADR 0008).
    case_drift = any(
        isinstance(row, dict)
        and not is_router(row)
        and str(row.get("model_name") or "") not in set(group_aliases or ())
        and str(row.get("model_name") or "").lower() != str(row.get("model_name") or "")
        for row in rows
    )
    routing_suffix_drift = bool(suffix_drift(rows, router_names))
    unhealthy_decisions = unhealthy_decision_groups(rows, failure_report)
    live_cooled_ids, cooldown_evidence = cooldown_lookup(rows)
    rate_limit_drift = rate_limit.plan_drift(
        cliproxy_rate_limit, rows, selected_models(rows, group_aliases), live_cooled_ids
    )
    if replan_path.exists() or rate_limit.recovery_pending(settings.home):
        rate_limit_drift.append("pending_rate_limit_replan")
    # A CLIProxyAPI limit that outlived its announced reset stays unavailable
    # after LiteLLM's own cooldown key expires, until one probe answers.
    cooled_ids = live_cooled_ids | rate_limit.unavailable_ids(cliproxy_rate_limit)
    if (
        args.watch
        and frozen_quality is None
        and not fallback_pending
        and not replan_path.exists()
        and cliproxy_rate_limit_heal.get("action") != "reset"
        and not auto_fallbacks
        and state.get("fingerprint") == current_fp
        and not context_drift(rows, router_names)
        and not classifier_drift(
            rows, router_names, catalog,
            unhealthy_groups=unhealthy_decisions,
            cooled_ids=set(cooled_ids) | set(oauth_exhausted_ids),
            min_rpm=state.get("classifier_demand_rpm"),
        )
        and not oauth_drift
        and not retirement_drift
        and not alias_drift
        and not routing_suffix_drift
        and not case_drift
        and not rate_limit_drift
    ):
        # Cooldowns and recoveries never touch the catalogue, so a fingerprint
        # match alone would keep a model that can no longer answer. Re-plan only
        # when a selected model is actually unavailable. Observed router RPM
        # demand is intentionally not scanned on this fast path to avoid a
        # full spend-log query every watch tick; gradual demand shifts are
        # re-evaluated on scheduled full --refresh-scores --apply runs (or any
        # replan triggered by drift, catalogue changes, or classifier failure).
        # A media tier is judged by its own modality; a chat probe of an image
        # or video group can only fail, and would make the watcher re-plan on
        # every tick.
        solvers = chat_solvers(rows, group_aliases, catalog)
        unavailable = unavailable_chat(litellm, solvers, in_use=in_use)
        clock.mark("fast_check")
        if unavailable and args.apply:
            for name in unavailable:
                blocked, _ = triage_deployments(
                    litellm, rows, name, apply=True, in_use=in_use
                )
                quarantined.extend(blocked)
            if quarantined:
                # The block flags live in the catalogue, and the fingerprint is
                # what decides whether a later tick re-plans: computing it from
                # rows read before the block records a catalogue that no longer
                # exists, and the tier keeps naming the blocked group.
                rows = models(litellm)
                current_fp = fingerprint(rows, names, aliases=group_aliases or ())
                cooled_ids, cooldown_evidence = cooldown_lookup(rows)
                unavailable = unavailable_chat(litellm, solvers, in_use=in_use)
        if (
            not unavailable and not quarantined
            and not blocked_tier_members(rows, group_aliases)
        ):
            fast_result = "unchanged"
            if args.apply:
                # Tier fallback edges are derived configuration too. The model
                # fingerprint cannot see a stale leaf edge, so reconcile the
                # saved plan against the tiers actually published before taking
                # the no-change exit.
                try:
                    tier_fallbacks = ensure_tier_fallbacks(
                        litellm,
                        models(litellm),
                        catalog=catalog,
                        apply=True,
                        previous_tiers=state.get("tiers") or {},
                        unavailable=unavailable,
                    )
                    if tier_fallbacks.get("error") or (
                        (tier_fallbacks.get("added") or tier_fallbacks.get("pruned"))
                        and not tier_fallbacks.get("written")
                    ):
                        pending_path.touch()
                        print(json.dumps({
                            "result": "fallbacks_failed",
                            "tier_fallbacks": tier_fallbacks,
                            "fingerprint": current_fp[:12],
                            "timings": clock.spans,
                        }))
                        return 1
                    if tier_fallbacks.get("added") or tier_fallbacks.get("pruned"):
                        fast_result = "fallbacks_reconciled"
                except (ValueError, RuntimeError) as error:
                    pending_path.touch()
                    print(json.dumps({
                        "result": "fallbacks_failed",
                        "tier_fallbacks": {"error": str(error)},
                        "fingerprint": current_fp[:12],
                        "timings": clock.spans,
                    }))
                    return 1
            print(json.dumps({
                "skipped": "no catalogue change",
                "result": fast_result,
                "fingerprint": current_fp[:12],
                "tier_fallbacks": tier_fallbacks,
                "response_guard": response_guard_report,
                "cliproxy_rate_limit": rate_limit.summary(cliproxy_rate_limit),
                "timings": clock.spans,
            }))
            return 0

    cache = load_json(cache_path)
    # A redirect a past tick resolved is one model under two names; without this
    # a new process would count the registered and published entries twice.
    aa.remember_resolutions(cache)
    # An entry written by an older parser cannot answer the questions the current
    # one asks. Refetch those once, here, so a blocked or unroutable model does
    # not carry a stale fact into the coverage audit just because it was never
    # probed this tick.
    # A schema the cached numbers can already answer is upgraded without a fetch,
    # and counted apart from the refetches.
    upgraded_in_place = aa.upgrade_cache(cache)
    stale_refetched = aa.refresh_stale(cache, base=settings.aa_base)
    previous_scores = state.get("scores", {})
    # Keeping an admissible incumbent in its role stops a benchmark refresh that
    # moves the top by less than the roster can resolve from re-shuffling the
    # pool (and concentrating traffic on the model that won the last tie).
    previous_pool = state.get("pool") or {}
    previous_tiers = state.get("tiers") or {}

    status: dict[str, str] = {}
    probe_failures: dict[str, str] = {}
    observed_usage: dict[str, dict] = {}

    # A model can borrow another model's Artificial Analysis ladder and price
    # when it has no page of its own. Corrections come from model_info.base_model
    # (or aa_base_model / benchmark_base) on any deployment, or from
    # <home>/auto-pool-base-models.json: {"gateway-model": "base-model"}.
    base_models: dict[str, str] = {}
    override_path = settings.home / "auto-pool-base-models.json"
    if override_path.exists():
        try:
            loaded = json.loads(override_path.read_text())
        except (OSError, ValueError):
            loaded = None
        if isinstance(loaded, dict):
            base_models.update(
                {str(key): str(value) for key, value in loaded.items()}
            )
    for row in rows:
        info = row.get("model_info") or {}
        base = (
            info.get("base_model")
            or info.get("aa_base_model")
            or info.get("benchmark_base")
        )
        if base:
            base_models.setdefault(row["model_name"], str(base))
    candidates: dict[str, dict] = {}
    structural: list[str] = []

    # The probes are independent one-token calls, so they run in a small pool.
    # Verdicts are consumed in catalogue order below, so the report keeps its
    # ordering and the first failure still stops nothing that came before it.
    def probe_group(name: str):
        """Probe one public model group and return its availability and usage evidence."""
        return name, probe_with_usage(litellm, name)

    eligible: list[str] = []
    for name in names:
        usable, reason = group_state(rows, name)
        # A model with no chat turn to answer (embedding, decision, search,
        # image, video) is not a failed candidate: probing it would only record a
        # 400 every run, and a local inference server would try to load it.
        if not chat_capable(rows, name, catalog):
            status[name] = "batch_model" if reason == "batch_model" else "not_chat"
            continue
        if not usable:
            status[name] = reason
            continue
        eligible.append(name)

    probes: dict[str, tuple] = {}
    if eligible:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(PROBE_WORKERS, len(eligible))
        ) as pool:
            probes.update(pool.map(probe_group, eligible))

    def fetch_variants(name: str):
        """Fetch one group’s configured AA identity with the current cache policy."""
        base = base_models.get(name, name)
        slug = base.removesuffix(":free").split("/")[-1].replace(".", "-")
        variants, error = aa.get_variants(
            slug,
            cache,
            base=settings.aa_base,
            ttl=settings.aa_ttl,
            force=args.refresh_scores,
        )
        return name, variants, error

    scored: list[str] = []
    for name in eligible:
        ok, reason, observation = probes.get(name, (False, "unreachable", None))
        # Keep a probe's usage verdict without changing availability.
        if isinstance(observation, dict):
            observed_usage[name] = observation
        if not ok:
            # The provider rejected the chat shape itself: the registration is in
            # the wrong mode, so there is no failing deployment to triage.
            if reason == "not_chat":
                status[name] = "not_chat"
                continue
            if in_use is not None and name in in_use:
                # Real traffic proves the model serves; a failed probe while it
                # is busy must not move its role or narrow its deployments.
                # Unknown traffic (unreadable log) is not evidence of life: a
                # failed probe still removes the model from this run's pool.
                status[name] = f"in_use;{reason}"
                ok = True
            else:
                blocked, note = triage_deployments(
                    litellm, rows, name, apply=args.apply, in_use=in_use
                )
                if blocked and args.apply:
                    quarantined.extend(blocked)
                    ok, reason, observation = probe_with_usage(litellm, name)
                    if isinstance(observation, dict):
                        observed_usage[name] = observation
                elif blocked:
                    reason = f"{reason};would_block={','.join(blocked)}"
                elif note in ("single_deployment", "no_stable_sibling"):
                    reason = f"{reason};{note}"
        status[name] = reason
        if not ok:
            probe_failures[name] = reason
            continue
        scored.append(name)

    clock.mark("probes")

    # The benchmark pages are independent fetches too, and a cold cache means
    # one HTTP round trip per model.
    variants_by_name: dict[str, tuple] = {}
    if scored:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(PROBE_WORKERS, len(scored))
        ) as pool:
            for name, variants, error in pool.map(fetch_variants, scored):
                variants_by_name[name] = (variants, error)

    for name in scored:
        variants, error = variants_by_name[name]
        if error in aa.STRUCTURAL and not variants:
            structural.append(name)
            status[name] = error
        elif not variants:
            status[name] = error or "no_aa_entry"
        else:
            candidates[name] = variants

    if quarantined and args.apply:
        # The block flags are part of the fingerprint, so the state must record
        # the catalogue as it stands after quarantine. Reading it again is what
        # makes that true: the rows in hand were read before the probes triaged
        # anything.
        rows = models(litellm)
        current_fp = fingerprint(rows, names, aliases=group_aliases or ())

    # Tool evidence is a coefficient of the membership program: a group reaches
    # a tool-bearing tier only when every live deployment proves a round-trip,
    # and a card flag is not proof. So one unverified deployment drops the whole
    # group -- which is exactly how a reachable free model disappears from every
    # tool tier. Probe the groups this run can route, here, before the contract
    # inventory is compiled, so a missing cell is measured instead of planned
    # around. This is the tick-level invocation of the same pass that
    # ``--verify-tool-calling`` runs over the whole registry.
    tool_evidence = None
    if scored:
        tool_evidence = tool_verify.verify(
            litellm, rows, settings.home,
            aliases=set(group_aliases or ()),
            apply=args.apply,
            limit=args.tool_probe_limit,
            workers=args.tool_probe_workers,
            groups=set(scored),
            include_claims=True,
            # The plan carries the summary; the whole-registry coverage receipt
            # written by ``--verify-tool-calling`` must not be narrowed to this
            # tick's routed groups.
            write_report=False,
        )
        if any(
            item.get("error") == "removal_ledger_unconfirmed"
            for item in tool_evidence.get("remove_errors", [])
        ):
            pending_marker.touch()
            print(json.dumps({"result": "removal_ledger_unconfirmed",
                              "tool_evidence": tool_evidence}, ensure_ascii=False))
            return 1
        if args.apply and (tool_evidence["written"] or tool_evidence["removed"]):
            # The contract below reads these rows; a written record the rows do
            # not carry yet would keep the group excluded for one more tick.
            rows = models(litellm)
            current_fp = fingerprint(rows, names, aliases=group_aliases or ())
        elif not args.apply:
            # Preview is read-only, but its role solve must still see this run's
            # verified probe results. Overlay only supported/unsupported records
            # in memory; unknown and advertised-only remain unmeasured.
            apply_preview_tool_evidence(rows, tool_evidence)

    if structural:
        # Deliberately no state write: the watcher keeps retrying instead of
        # pinning a fingerprint that would hide the broken model forever. The
        # AA cache is still saved: it holds only pages that parsed, and the
        # upgrade-refetch cursor in it must advance, or the same oldest pages
        # are retried on every failing tick. The write is atomic: a save cut
        # short must leave the previous cache, not an unreadable file.
        jsonstore.write_atomic(cache_path, cache)
        print(
            json.dumps(
                {"result": "aa_unparseable", "models": structural, "status": status},
                ensure_ascii=False,
            )
        )
        return 1

    hashes = score_hashes(cache)
    updates = changed_scores(hashes, previous_scores)
    jsonstore.write_atomic(cache_path, cache)

    # Effort cost is measured, not guessed: the gateway's own spend log records
    # the rung each routed request ran at and the output tokens it produced.
    # Scope the query to the models this run can route to; the route's row cap
    # otherwise hides everything that ran earlier in the week.
    upstream = sorted({
        str(model)
        for row in rows
        if row.get("model_name") in candidates
        and (model := (row.get("litellm_params") or {}).get("model"))
    })
    clock.mark("aa")
    effort_calibration = calibrate_effort(
        litellm, models=upstream, db=True,
        router_names=discover_router_names(rows), aliases=group_aliases,
    )
    set_reasoning_multipliers(
        effort_calibration["multipliers"],
        effort_calibration.get("effort_baseline"),
    )
    # Kept aside for the write below, not repeated in the report twice. The
    # per-deployment reading is the one a deployment row may be given: a group
    # total is the sum over its members.
    # A limit belongs to a deployment, not to the scored shortlist: measuring it
    # through ``candidates`` left every ``:free`` and unbanked model with empty
    # rows, which the pool then read as "no ceiling". The registry itself is the
    # scope, so an endpoint is estimated even when it never earned a score.
    limit_upstream = sorted({
        str(model)
        for row in rows
        if (model := (row.get("litellm_params") or {}).get("model"))
        and not is_router(row)
    })
    limit_measurement = measure_limits(litellm, limit_upstream, db=True)
    measured_limits = limit_measurement["limits"]
    deployment_limits = limit_measurement["deployment_limits"]
    # Every price in this run is weighted by what the log measured, not by a
    # written-down token mix. No measurement means no priced decision, and the
    # role program reports that instead of inventing a profile.
    token_mix = traffic_mix(measured_limits) or effort_calibration.get("token_mix")
    set_token_mix(token_mix)
    # Preview and unchanged runs report the plan too: a promised
    # ``limits.would_write`` that only appears in applied runs is not visible to
    # the operator who is deciding whether to apply.
    # The measurement replaces a stated key policy instead of only filling the
    # deployments that state nothing: the pool routes on what an endpoint proved,
    # and a policy number that disagrees with the log is a stale ceiling.
    limit_plan = apply_limits(
        litellm, rows, measured_limits,
        deployments=deployment_limits, measured_wins=True,
    )
    # Availability is a constraint of the role program too, not only of tier
    # membership. A blocked or cooled group must not set a role floor or win a
    # role on price; it is compiled to x=0 before any solve.
    # The fast path may have re-read the cooldowns after a quarantine; the
    # not-recovering CLIProxyAPI episodes stay unavailable either way, and
    # confirmed OAuth exhaustion is the same transient x = 0 constraint.
    cooled_ids = cooled_ids | rate_limit.unavailable_ids(cliproxy_rate_limit)
    effective_cooled = set(cooled_ids) | set(oauth_exhausted_ids)
    units = live_units(rows, effective_cooled)
    live_groups = {str(row.get("model_name")) for row in rows if row.get("model_name")}
    # P9: exclude actively removed groups from unavailable only when no
    # surviving registry deployment remains for that group.
    removed_unavailable = set(removed_models) - live_groups
    unavailable = (
        unavailable_groups(rows, effective_cooled)
        | (set(retired_models) - set(replacements))
        | removed_unavailable
    )
    clock.mark("effort")

    # Link the measured population before any role is solved. Routing eligibility
    # never defines a benchmark's reference population or its task winner.
    population = reference_population(
        cache, candidates, aliases=group_aliases, base_models=base_models
    )
    coverage_report = coverage.audit(population, dict(TASK_DIMENSIONS))
    distinct_dimensions, merged_constructs = coverage.distinct(
        dict(TASK_DIMENSIONS), coverage_report
    )
    base_form, base_status = load_base_form(
        settings.home / "auto-pool-score-base-form.json", population,
        dict(TASK_DIMENSIONS), complete=False,
    )
    # External benchmark evidence, equipercentile-linked (linking.py, ADR
    # 0029): a probe-healthy group AA never measured still competes in the
    # task tiers on its linked dimension percentiles. Direct AA measurement
    # wins -- attach_linked_dimensions never touches a model already in the
    # ladder -- and an unpriced group stays out.
    linked_evidence = linking.load_external_evidence(
        settings.home / linking.EVIDENCE_FILENAME,
        linking.aa_reference(cache),
    )
    linked_evidence = {
        name: entries for name, entries in linked_evidence.items()
        if name in scored and name not in candidates
    }
    linked_prices: dict[str, tuple] = {}
    if linked_evidence:
        for row in rows:
            name = row.get("model_name")
            if name not in linked_evidence:
                continue
            info = row.get("model_info") or {}
            pin, pout = (info.get("input_cost_per_token"),
                         info.get("output_cost_per_token"))
            if not (isinstance(pin, (int, float))
                    and isinstance(pout, (int, float))):
                continue
            price = (float(pin) * 1e6, float(pout) * 1e6)
            if name not in linked_prices or sum(price) < sum(linked_prices[name]):
                linked_prices[name] = price
    merged_survivors = merge_survivors(merged_constructs)
    role_dimensions = {name: field for name, field in TASK_DIMENSIONS.items()
                       if name in distinct_dimensions}
    linked_roles = link(candidates, role_dimensions, base_form, population)
    for name, variants in linked_roles.items():
        for effort, entry in variants.items():
            candidates[name][effort] = entry
    # Task anchors are measured over the groups available this tick, not over
    # cached models that are blocked, cooled down or depleted. The benchmark
    # reference population above still drives the equating transform; the
    # floor may not be set by a model no request can reach.
    available_roles = {
        name: variants for name, variants in linked_roles.items()
        if name not in unavailable
    }
    _, measured_task_anchors = quality_evidence.dimension_anchors(available_roles)

    # Roles are one program, not four rankings: the pool's expected spend per
    # answered request is minimised with each role's measured quality vector,
    # its capacity floor, distinctness and the reliability reading as
    # constraints of that same program. No price is written into the policy and
    # no quality point is traded for a price by being optimised afterwards.
    rates = effort_calibration.get("groups") or {}
    log_error = effort_calibration.get("error")
    # Provider risk is measured, not written down: a group whose spend-log
    # failures name a hard usage cap (a 5-hour quota) is the weak provider the
    # role program buys only inside a cost tie, and the membership program
    # keeps off the general routers entirely. A group with no such failure has
    # no reading and is never punished for it.
    quota_unmapped: dict = {}
    provider_risk = provider_risk_from_quota(
        effort_calibration, rows, aliases=group_aliases, unmapped_out=quota_unmapped,
    )
    effort_calibration["quota_exhausted_unmapped"] = quota_unmapped
    # Shadow evaluation of a graded provider-risk score (ADR 0037): measured
    # and recorded beside the binary rule, never passed to the role, tier, or
    # fallback programs.  A recording failure is reported, not fatal, because
    # evidence gathering must not break the allocation it observes.
    try:
        provider_risk_shadow_report = record_provider_risk_shadow(
            rows, provider_risk, group_aliases, settings.home,
        )
    except Exception as error:  # noqa: BLE001 - shadow evidence, not allocation
        provider_risk_shadow_report = {
            "recorded": 0, "error": type(error).__name__,
        }
    # Shadow factor model over equated dimension indices (ADR 0040):
    # recorded beside the dimension floors, never passed to allocation.
    try:
        factor_model_shadow_report = record_factor_model_shadow(
            population, settings.home,
        )
    except Exception as error:  # noqa: BLE001 - shadow evidence, not allocation
        factor_model_shadow_report = {
            "recorded": 0, "error": type(error).__name__,
        }
    # Free deployments are governed by their unmeasured free quota. The free
    # set is read before the role program, not after it, so an unmeasured
    # free model cannot win every role at multiplier 1 and only then be
    # reported as free. Demand is the measured router peak the classifier
    # and the tiers must sustain.
    early_free = measured_pricing(rows, observed_usage, base_models)["free"]
    quota = quota_scarcity(
        rows, oauth_probe_status.get('quotas'),
        oauth_probe_status.get('owners'), aliases=group_aliases,
        free=early_free,
        demand_rpm=classifier_demand_rpm(measured_limits, router_names),
    )
    # The full measured population the anchor ranks belong to: every model
    # the benchmark cache measured, linked on the same construct scale as
    # the candidates, whether or not it can answer this tick. Availability
    # decides who may be chosen. It must not redefine the floors.
    linked_population = link(population, role_dimensions, base_form, population)
    anchor_ladders = {
        name: {
            effort: {
                **entry,
                **(
                    {"dims": linked_population[name][effort]["dims"]}
                    if effort in linked_population.get(name, {})
                    and linked_population[name][effort].get("dims")
                    else {}
                ),
            }
            for effort, entry in variants.items()
        }
        for name, variants in population.items()
    }
    # Verified tool support is a 0/1 row of the role program, not a pre-filter:
    # a cheaper model that failed (or never ran) the round-trip cannot take a
    # tool-required role. ``None`` marks an unmeasured group so it is banned
    # only when the role requires tools, preserving the exploration slot.
    tools = role_tool_evidence(rows)
    reasoning = role_reasoning_evidence(rows)
    # A constraint the roster could not satisfy is reported here instead of
    # being silently dropped: the summary names what the program relaxed.
    role_gaps: list[dict] = []
    if frozen_quality is not None:
        try:
            candidates, attached_quality = quality_evidence.attach(candidates, rows, frozen_quality)
            quality_report.update(attached_quality)
        except quality_evidence.QualityEvidenceError as error:
            print(json.dumps({"error": str(error), "result": "quality_evidence_refused"}))
            return 1
    try:
        role_anchors: dict = {}
        assigned = roles(
            candidates, previous=previous_pool, rates=rates,
            # A proven TPM/RPM is a floor of the role program: the endpoint must
            # not fall below the rate its incumbent has already served.
            capacities=measured_limits,
            tools=tools,
            require_tools=role_tool_requirements(),
            reasoning=reasoning,
            require_reasoning={"premium": True},
            gaps=role_gaps,
            # A group scored from another's ladder is the same evidence.
            sources=base_models,
            # A name stem alone is not a shared identity: fold effort
            # variants only when a canonical id or model card witnessed it.
            # Alias rows repeat their target's deployment and carry no
            # identity of their own, so they witness nothing.
            witnesses=variant_witnesses(rows, aliases=group_aliases or ()),
            quality_floors=quality_floors,
            effort_support=effort_supports(rows),
            provider_risk=provider_risk,
            quota=quota,
            unavailable=unavailable,
            anchors_out=role_anchors,
            anchor_ladders=anchor_ladders,
        )
    except RuntimeError as error:
        # An infeasible program is a result, not a reason to hand-pick: the
        # previous assignment stays live and the constraint is reported.
        replan_path.touch()
        print(json.dumps({
            "result": "routing_plan_infeasible",
            "error": str(error), "status": status, "role_gaps": role_gaps,
            "constraints": infeasible_constraints(None, role_gaps, str(error)),
        }, ensure_ascii=False))
        return 1
    pool = {
        role: (value[0] if value else None) for role, value in assigned.items()
    }
    previous_tiers = state.get("tiers") or {}
    # A partial assignment publishes a partial plan. Refusing the whole tick
    # because one role could not be filled kept the previous live map in
    # place, and on 2026-12-28 that map was one model on every tier. Seed
    # names for a missing role come from the nearest filled role so tier
    # construction can run; the floors and the partial fill below use only
    # the roles the program actually solved, and the gap record names the
    # missing roles.
    filled_roles = {role: value for role, value in assigned.items() if value}
    if not filled_roles:
        report = {"error": "insufficient valid candidates", "status": status,
                  "role_gaps": role_gaps}
        if args.verify:
            report["verification"] = verification(litellm, rows, catalog=catalog)
        print(json.dumps(report, ensure_ascii=False))
        return 1
    role_order = ("budget", "runner_up", "primary", "premium")

    def seed_role(role):
        if assigned.get(role):
            return assigned[role]
        start = role_order.index(role)
        for candidate in list(role_order[start:]) + list(reversed(role_order[:start])):
            if assigned.get(candidate):
                return assigned[candidate]
        return None

    premium = seed_role("premium")
    primary = seed_role("primary")
    budget = seed_role("budget")
    runner_up = seed_role("runner_up")[0]
    budget_index_floor = budget[2] if assigned.get("budget") else None
    budget_anchor_vector = (
        anchor_scores(candidates, role_anchors["budget"])
        if role_anchors.get("budget") else None
    ) or {}
    instruction_floor = budget_anchor_vector.get("instruction")


    # Router writes wait until defaults, classifier and tier evidence are also
    # feasible, rather than treating a role assignment as a complete plan.
    clock.mark("tier_fallbacks")

    # Light tiers need small models; by default they come from the pool itself,
    # so nothing has to be named on the command line. ``--micro`` stays as an
    # explicit override, and a model that cannot serve this run is dropped from
    # the light tiers instead of being written back because its declared window
    # is large enough.
    if settings.micro:
        micro, micro_status = usable_micro(
            litellm, rows, candidates, settings.micro, probe_failures=probe_failures,
            retired=excluded_models,
        )
        status.update(micro_status)
    else:
        micro = pick_micro(
            candidates, [premium[0], primary[0], budget[0], runner_up],
            quota=quota,
        )
    # A group whose deployments cost nothing leads its model group, so the
    # router tries it before any paid sibling of the same score. The probe's
    # usage object is direct evidence: a stale :free marker does not outrank a
    # positive measured cost, and a measured zero-cost call can add a group the
    # marker missed.
    pricing = measured_pricing(rows, observed_usage, base_models)
    free, measured_prices = pricing["free"], pricing["measured"]
    scored_via = pricing["scored_via"]
    try:
        frontier = place(
            [premium[0], primary[0], runner_up], candidates, free_models=free,
            effort_support=effort_supports(rows),
        )
    except RuntimeError as error:
        if not str(error).startswith("membership_solver_failed:"):
            raise
        replan_path.touch()
        print(json.dumps({
            "result": "routing_plan_infeasible", "error": str(error),
            "constraints": infeasible_constraints(None, role_gaps, str(error)),
        }, ensure_ascii=False))
        return 1
    # Fewest score-equal tiers that cover every measured level of this roster.
    # This scalar schedule is descriptive only. Its published AA index must
    # not be compared to the linked task coordinates used by actual tiers.
    aggregate_ladders = {
        name: {effort: {key: value for key, value in entry.items() if key != "dims"}
               for effort, entry in variants.items()}
        for name, variants in candidates.items()
    }
    tier_plan = schedule(
        [premium[0], primary[0], budget[0], runner_up], aggregate_ladders
    )
    specialized, media_plans = media_plan(rows, catalog, modality_scores)
    # The complexity router has image and video tiers only; audio and OCR are
    # ranked in the summary but must not be handed to a text/media tier. A
    # redirect is served by its target, and a retired group answers no more, so
    # neither may be written into a media tier as if it were the deployment.
    media_specialized = {
        kind: [
            name for name in specialized.get(kind, [])
            if name not in group_aliases and name not in excluded_models
        ]
        for kind in ("image", "video")
    }
    # Task benchmarks remain separate dimensions, not an averaged score. The
    # coverage report records overlaps and unmapped benchmarks; the present
    # taxonomy is not certified MECE. Each task's anchor is its own measured
    # peak, so different coordinates can have different winning model/rungs.
    #
    # The legacy fixed-form link was computed before roles over cached evidence,
    # including unroutable models. That cache is not a certified source census
    # and cannot create a new base. The all-rung v2 census remains an offline
    # API until an independent population manifest and units are available.
    task_ladders, task_floors, task_caps = {}, {}, {}
    task_anchors: dict = {}
    task_anchor_gaps: dict[str, list[dict]] = {}
    score_link: dict = {}
    task_anchors: dict = {}
    task_anchor_gaps: dict[str, list[dict]] = {}
    score_link: dict = {}
    merged_survivors = merge_survivors(merged_constructs)
    for router_name in TIER_DIMENSIONS:
        # A merged construct is linked under its survivor, before the ladder is
        # built: otherwise a tier requiring the survivor is withheld even when
        # the population measured it.
        dimensions = linked_dimensions(
            router_name, distinct_dimensions, merged_survivors
        )
        scale = scale_report(base_form, population, dimensions)
        # A construct whose anchors reverse an order the base form resolves is
        # not comparable this tick; it is withheld from the equating instead of
        # being certified as a floor.
        # ``link`` itself withholds a construct with no anchor or with an
        # inversion the base form resolves; this list is only the coverage the
        # report can talk about.
        usable = {
            name: field for name, field in dimensions.items()
            if (scale.get(name, {}).get("base", 0) > 0
                and scale.get(name, {}).get("anchors", 0) > 0
                and not scale.get(name, {}).get("inversions"))
        }
        scaled = link(candidates, usable, base_form, population) if usable else {}
        if scaled and frozen_quality is not None:
            scaled, _ = quality_evidence.attach(scaled, rows, frozen_quality)
        if scaled and linked_evidence:
            scaled = linking.attach_linked_dimensions(
                scaled, linked_evidence, linked_prices)
        score_link[router_name] = {
            "dimensions": sorted(dimensions),
            "comparable": sorted(usable),
            "base_form": base_status,
            "anchors": {
                name: {
                    "identified": fact["identified"],
                    "lineages": fact["anchors"],
                    "inversions": fact["inversions"],
                    "reason": ("anchor_order_inversion" if fact["inversions"]
                               else "no_common_anchors" if not fact["anchors"]
                               else "anchored"),
                }
                for name, fact in sorted(scale.items())
            },
            "population": {
                name: fact["population"] for name, fact in sorted(scale.items())
            },
        }
        if not scaled:
            continue
        # A tier's floor is its role anchor's measured vector at the
        # tier's effort band: budget is the weakest measured model,
        # primary the next, so their tiers buy the cheapest rung near
        # that level. Premium anchors at its high rung, not at the
        # population peak: the peak vector is assembled from different
        # models' best coordinates and only a max-effort rung could
        # clear it, which made every premium tier an over-reasoning
        # tier. The frontier tier itself is placed at the best measured
        # coordinate by ``place`` and is never relaxed.
        anchors = {}
        anchor_models = {}
        for role in ("budget", "primary", "premium"):
            model = role_anchors.get(role) or (
                premium[0] if role == "premium" else None)
            vector = anchor_scores(
                scaled, model,
                effort_cap="high" if role == "premium" else "medium",
            ) if model else None
            if vector:
                anchors[role] = {
                    name: vector[name] for name in dimensions if name in vector
                }
                anchor_models[role] = model
            elif role == "premium":
                anchors[role] = {
                    name: measured_task_anchors[name]["score"]
                    for name in dimensions if name in measured_task_anchors
                }
        # Subdivided low-effort tiers anchor on the same role model
        # measured at low effort, so an advanced model at ``low`` sets a
        # floor its own low rung clears.
        if router_name == "auto":
            for tier, role in ((T_CODE_LOW, "primary"),
                               (FRONTIER_LOW, "premium")):
                model = anchor_models.get(role)
                vector = anchor_scores(
                    scaled, model, effort_cap="low") if model else None
                if vector:
                    anchors[tier] = {
                        name: vector[name] for name in dimensions
                        if name in vector
                    }
                    anchor_models[tier] = model
        caps = {}
        missing_anchors = missing_task_anchor_dimensions(
            router_name, anchors, merged_survivors
        )
        if missing_anchors:
            task_anchor_gaps[router_name] = missing_anchors
        complete_text_tiers = set(TIER_FLOORS[router_name]) - {
            item["tier"] for item in missing_anchors
        }
        if not anchors or not complete_text_tiers:
            # Linked task evidence exists, but no complete text tier can be
            # certified from it. Do not replace that evidence with aggregate
            # scores. The router is refused below and keeps its live map.
            task_ladders[router_name] = {}
            continue
        # Keep this router's linked measurements even when one role anchor is
        # incomplete. derived_tiers checks each tier against its own construct
        # vector and withholds only the tiers whose anchor lacks a required
        # dimension; it must not silently switch those tiers to aggregate AA.
        # Refusal coordinates are local measurements, not AA evals: attach
        # them to the security routers' ladders so the membership program
        # constrains attack and defense tiers on the measured direction.
        # Unmeasured models gain no coordinate and stay ineligible there.
        if router_name.startswith("auto-strix"):
            scaled = refusal.attach(scaled)
        task_ladders[router_name] = scaled
        task_floors[router_name] = anchors
        task_caps[router_name] = caps
        task_anchors[router_name] = anchor_models
    # The aggregate path is the default when task coverage is incomplete. Its
    # floors and caps are still LP-derived: the role's serving index and its two
    # price-per-index ratios, never a template effort.
    anchor_floors, anchor_caps = {}, {}
    for role in ("budget", "primary", "premium"):
        chosen = assigned.get(role)
        # Only a solved role sets an aggregate floor, and only when it has
        # an aggregate index. A construct-measured role sets its floor on
        # the construct scale above; inventing an index for it here is what
        # discarded those models as unrated.
        if chosen and chosen[3] and chosen[2] is not None:
            anchor_floors[role] = chosen[2]
            anchor_caps[role] = efficiency(chosen[3])
    # Pinned token prices per model group, used only to order score-equal tier
    # fallbacks: the measured AA price is missing for most of the catalogue, and
    # an unranked expensive model would otherwise sit in front of a cheap one.
    group_prices: dict[str, tuple[float, float]] = {}
    for row in rows:
        name = row.get("model_name")
        if not name or name in group_prices:
            continue
        params = row.get("litellm_params") or {}
        entry = catalog.get(str(params.get("model") or "")) or catalog.get(name)
        if not isinstance(entry, dict):
            continue
        pin, pout = entry.get("input_cost_per_token"), entry.get("output_cost_per_token")
        if isinstance(pin, (int, float)) and isinstance(pout, (int, float)):
            group_prices[name] = (float(pin), float(pout))

    # Tiers the measurements could not fill are withheld; collect the reasons so
    # an absent tier is explained instead of a template quietly standing in.
    tier_gaps: list[dict] = []
    # One receipt per tier: the floor, the measured resolution (slack), every
    # candidate's admission or the reason it lost, and the absence of a
    # required measurement. It is deterministic, so two runs can be diffed.
    tier_constraints: list[dict] = []
    # The output/tool contract is a hard coefficient of the membership program:
    # a deployment with no proof for the tier's operation and output family is
    # compiled out before the price program sees it, and every rejection keeps
    # its reason for the report.
    contract_excluded: list[dict] = []
    capability_evidence = contracts.inventory(rows)
    # Availability is a coefficient of the membership program, so the cooldown
    # and block state is compiled before ``routers`` runs. A later lookup
    # would only be able to withhold an already-empty text tier and leave the
    # last dead map live.
    stealth = {
        row.get("model_name") for row in rows
        if (row.get("model_info") or {}).get("openrouter_stealth_id")
    }
    exploration = exploration_groups(
        names, candidates, set(scored), stealth, free, rows, catalog,
    )
    task_tier_gaps: list[dict] = []
    # Every relaxation a short tier needed to keep a fallback list, with its
    # amount, and the proven capacity the relaxation ranks candidates by.
    tier_relaxations: list[dict] = []
    fallback_relaxations: list[dict] = []
    capacity_rows = unavailable_rows(rows, effective_cooled)
    try:
        member_capacity = group_capacity(
            capacity_rows, candidates, measured_limits, deployment_limits,
        )
    except RuntimeError as error:
        if not str(error).startswith("capacity_solver_failed:"):
            raise
        replan_path.touch()
        print(json.dumps({"result": "routing_plan_infeasible", "error": str(error)}))
        return 1
    try:
        router_map = routers(
            primary[0], premium[0], budget[0], runner_up, micro,
            ladders=candidates,
            windows={name: input_window(rows, name) for name in candidates},
            specialized=media_specialized,
            free_models=free,
            floors=anchor_floors,
            caps=anchor_caps,
            task_ladders=task_ladders,
            task_floors=task_floors,
            task_caps=task_caps,
            anchors=task_anchors,
            prices=group_prices,
            measured=measured_prices,
            scored_via=scored_via,
            gaps=task_tier_gaps,
            mix=token_mix,
            evidence=capability_evidence,
            excluded=contract_excluded,
            constraints=tier_constraints,
            merged=merged_survivors,
            exploration=exploration,
            unavailable=unavailable,
            quality_floors=quality_floors,
            effort_support=effort_supports(rows),
            provider_risk=provider_risk,
            risk_cap=0.0,
            quota=quota,
            retired_models=retired_models,
            replacements=replacements,
            previous_tiers=previous_tiers,
            capacity=member_capacity,
            relaxations=tier_relaxations,
        )
        # A partial task-scale link can certify some dimensions but leave a
        # required construct unmeasured (for example an anchor inversion).
        # Withholding every text tier then preserves an old live map that may
        # contain blocked, depleted and score-unequal models. When task evidence
        # exists but cannot fill the router's text tiers, relax explicitly to
        # the measured aggregate dimension and report the withheld tiers; never
        # keep a dead stale tier map silently.
        task_relaxed = {}
        if task_ladders:
            for router_name in TIER_FLOORS:
                if router_name not in task_ladders:
                    continue
                expected = set(TIER_FLOORS[router_name])
                missing = sorted(expected - set(router_map.get(router_name, {})))
                if missing:
                    task_relaxed[router_name] = missing
        if task_relaxed:
            # The aggregate solve fills tiers the construct scale could not
            # certify. It does not replace the tiers the construct scale did
            # certify: discarding those was how a roster of construct-only
            # models collapsed onto the one model with an aggregate index.
            task_router_map = router_map
            fallback_gaps: list[dict] = []
            aggregate_router_map = routers(
                primary[0], premium[0], budget[0], runner_up, micro,
                ladders=aggregate_ladders,
                windows={name: input_window(rows, name) for name in aggregate_ladders},
                specialized=media_specialized,
                free_models=free,
                floors=anchor_floors,
                caps=anchor_caps,
                # A router with an explicitly empty task ladder refused the
                # task scale. The aggregate fill must not substitute scores
                # for it; score_map withholds it on the empty ladder.
                task_ladders={
                    name: {} for name, ladder in task_ladders.items()
                    if not ladder
                },
                task_floors={},
                task_caps={},
                anchors={},
                prices=group_prices,
                measured=measured_prices,
                scored_via=scored_via,
                gaps=fallback_gaps,
                mix=token_mix,
                evidence=capability_evidence,
                excluded=contract_excluded,
                constraints=tier_constraints,
                merged=merged_survivors,
                exploration=exploration,
                unavailable=unavailable,
                quality_floors=quality_floors,
                effort_support=effort_supports(rows),
                provider_risk=provider_risk,
                risk_cap=0.0,
                quota=quota,
                retired_models=retired_models,
                replacements=replacements,
                previous_tiers=previous_tiers,
                capacity=member_capacity,
                relaxations=fallback_relaxations,
            )
            router_map = {
                router: {
                    **(
                        {}
                        if router in task_ladders and not task_ladders[router]
                        else aggregate_router_map.get(router, {})
                    ),
                    **task_router_map.get(router, {}),
                }
                for router in set(aggregate_router_map) | set(task_router_map)
            }
            for scale_name, gaps, relaxations in (
                ("task", task_tier_gaps, tier_relaxations),
                ("aggregate", fallback_gaps, fallback_relaxations),
            ):
                for item in gaps + relaxations:
                    # The first solve can mix linked task ladders and aggregate
                    # ladders. Keep its actual per-router scale even when the
                    # entire attempt was superseded by the aggregate solve. A
                    # router present in task_ladders is solved on that scale
                    # even if its ladder is empty (tiers.score_map never
                    # substitutes aggregate scores for it).
                    router = item.get("router")
                    item["scale"] = (
                        "task" if (
                            scale_name == "task"
                            and (router is None or router in task_ladders)
                        ) or (
                            router in task_ladders and not task_ladders[router]
                        )
                        else "aggregate"
                    )
                    item["discarded"] = False
                tier_gaps.extend(gaps)
            tier_relaxations.extend(fallback_relaxations)
            for router_name, missing in task_relaxed.items():
                tier_gaps.append({
                    "router": router_name,
                    "tier": None,
                    "kept": sorted(router_map.get(router_name, {})),
                    "relaxed": "task_scale_incomplete",
                    "missing_tiers": missing,
                    "reason": (
                        "linked task scale could not fill every text tier; "
                        "the aggregate dimension fills only the missing tiers "
                        "and the construct tiers are kept"
                    ),
                })
            task_anchor_gaps = {
                name: gaps for name, gaps in task_anchor_gaps.items()
                if name not in task_relaxed
            }
        else:
            for item in tier_relaxations:
                # Only routers with a task ladder solve on that scale. Other
                # routers in the same call continue on the aggregate ladder.
                item["scale"] = (
                    "task" if item.get("router") in task_ladders else "aggregate"
                )
                item["discarded"] = False
            tier_gaps.extend(task_tier_gaps)
    except RuntimeError as error:
        if not str(error).startswith("membership_solver_failed:"):
            raise
        replan_path.touch()
        print(json.dumps({
            "result": "routing_plan_infeasible", "error": str(error),
            "constraints": infeasible_constraints(None, role_gaps, str(error)),
        }, ensure_ascii=False))
        return 1
    # Successor replacement is solved inside tiers.routers before its capability
    # and availability membership compiler, using the enriched report above.
    retirement_replacement_receipts = [
        row for item in tier_constraints
        if item.get("program") == "retirement_replacement"
        for row in item.get("receipts") or ()
    ]
    # A tier is only a fallback list when something can answer after its first
    # choice: a member, or another deployment of that member. One model on one
    # deployment is a single point of failure, and `auto` has no separate
    # fallback group by design, so such a tier is withheld and its requests land
    # on the router's declared fallback tier.
    redundancy_withheld = set()
    redundant_map = {}
    for router, tier_map in router_map.items():
        router_gaps: list[dict] = []
        redundant_map[router] = redundant(
            tier_map, units, router_gaps,
            min_tiers=(
                policy.current().min_tiers
                if any(tier in TIER_CONTRACTS.get("auto", {}) for tier in tier_map)
                else 1
            ),
            router=router,
        )
        for gap in router_gaps:
            if gap.get("withheld") and gap.get("tier") not in (None, "*"):
                redundancy_withheld.add((router, gap["tier"]))
        tier_gaps.extend(router_gaps)
    router_map = redundant_map
    # Publish a partial plan for every tier neither scale could fill, from
    # the solved role assignment, instead of keeping the previous live map
    # for that tier. Gating the fill on the router publishing fewer than
    # min_tiers measured tiers left a router with enough tiers to
    # publish but a missing defined tier: on 2026-12-29 auto published
    # four tiers with the code and complex-coding tiers absent, and
    # auto-classify published three with COMPLEX absent, while the
    # routers below the gate filled every tier. ADR 0026 fills a text tier
    # neither scale could fill; the fill still requires two admissible
    # role models, and a tier a scale did fill but the redundancy rule
    # withheld as a single point of failure stays withheld. The fill is
    # reported per tier in tier_gaps.
    # The partial fill is an allocation too: it takes the cheapest
    # admissible measured pair at scarcity-adjusted run cost, so a tick
    # whose construct floors cannot be certified cannot publish the
    # premium role pair on every tier (2026-12-30, ADR 0036). Exhausted
    # or unmeasured-quota models are not candidates at any price.
    fill_candidates = {}
    for name, variants in aggregate_ladders.items():
        if name in unavailable:
            continue
        multiplier = quota_multiplier(name, quota)
        if not isinstance(multiplier, (int, float)) or multiplier != multiplier \
                or multiplier in (float("inf"), float("-inf")):
            continue
        rungs = {
            effort: (rung_cost(entry, token_mix) * multiplier,
                     float(entry["index"]))
            for effort, entry in variants.items()
            if entry.get("index") is not None
        }
        if rungs:
            fill_candidates[name] = rungs
    router_map = fill_missing_tiers(
        router_map, assigned, unavailable=unavailable,
        evidence=capability_evidence, gaps=tier_gaps,
        withheld=redundancy_withheld,
        effort_support=effort_supports(rows),
        candidates=fill_candidates, quota=quota, aliases=group_aliases,
    )
    # Every configured router must retain a live text tier, even if its task
    # taxonomy also carries media tiers. A media-only map would send chat
    # requests to a generator; report that refusal before the writer runs.
    for router_name, tier_map in router_map.items():
        if not publishable(router_name, tier_map, unavailable):
            tier_gaps.append({
                "router": router_name,
                "tier": None,
                "kept": [],
                "reason": (
                    "no text tier measured; a media-only router map would send every "
                    "text request to a generator, so the last validated text tiers "
                    "stay live"
                ),
            })
    # A deterministic comparison against the plan the previous tick compiled:
    # membership, rung and fallback-order changes, with no inference from the
    # candidate list. The first run has no predecessor and reports no change.
    plan_diff = tier_diff(
        {
            router: {
                tier: [(model, effort) for model, effort in entries]
                for tier, entries in tier_map.items()
            }
            for router, tier_map in previous_tiers.items()
        },
        router_map,
    )
    # The price authority behind every placed member, so a plan differing only
    # in provenance (billed vs pinned vs ladder) is visible as such.
    price_sources = {
        model: price_source(
            model, effort, candidates, group_prices,
            measured_prices, scored_via,
        )
        for tier_map in router_map.values()
        for entries in tier_map.values()
        for model, effort in entries
    }
    # The role program is solved against the aggregate AA ladder. Keep its
    # feasibility receipt on those same scalar floors; task vectors are applied
    # later, per tier, and reported in tier_constraints rather than mislabelled as
    # role constraints that the role LP never solved.
    role_report = role_feasibility(
        assigned, anchor_floors, capacities=measured_limits, rates=rates,
        # The role program priced its rungs from the benchmark ladder, not
        # from the gateway probe or the pinned list; the receipt names that
        # source. Tier ordering keeps its own measured > pinned > ladder order.
        ladders=candidates,
    )
    # The classifier contract travels with the tiers: LiteLLM rejects a tier map
    # that does not cover every defined tier, so both are written in one patch.
    # The default path has no tier config, so it answers at the model's own
    # default effort; rank by what each candidate can promise there.
    # Cheapest model that still meets the budget tier's measured index. The
    # default path must be good enough, not the frontier: ranking by index here
    # made every classifier miss a premium call.
    # The default path answers without a tier, so a tool-bearing request can
    # land on it: its candidates must prove text output and a tool round-trip
    # before the cheapest one is chosen. An incompatible group is omitted at
    # compilation time, exactly as in the tier program.
    # The classifier and default instruction floor is the budget tier's
    # measured instruction coordinate. When the budget anchor carries only
    # an aggregate index, that coordinate comes from the weakest available
    # instruction measurement instead: a model with no instruction
    # measurement still cannot prove it can follow the classifier rubric.
    task_instruction = (
        (task_floors.get("auto") or {}).get("budget") or {}
    ).get("instruction")
    if isinstance(task_instruction, (int, float)):
        instruction_floor = max(
            float(task_instruction),
            float(instruction_floor) if instruction_floor is not None
            else float("-inf"),
        )
    elif instruction_floor is None:
        measured_instruction = [
            float(rung["dims"]["instruction"])
            for name, variants in candidates.items()
            if name not in unavailable
            for rung in (variants or {}).values()
            if isinstance((rung.get("dims") or {}).get("instruction"),
                          (int, float))
        ]
        if measured_instruction:
            instruction_floor = min(measured_instruction)
    default_contract = contracts.text(tools=True)
    # The whole registered chat population, not only the routed shortlist: a
    # group the tier program did not place can still be the cheapest model that
    # proves a tool round-trip, and leaving a stale tool-unverified default in
    # place would be the degraded path the contract exists to prevent.
    # A retired group is fixed at x = 0 here as in the tiers: it can neither be
    # chosen nor replace itself.
    def default_population(contract: dict) -> dict[str, dict]:
        population: dict[str, dict] = {}
        for row in rows:
            name = row.get("model_name")
            info = row.get("model_info") or {}
            if (not name or info.get("blocked") or name in population
                    or name in excluded_models):
                continue
            if info.get("mode") not in (None, "chat"):
                continue
            if not contracts.admitted(contract, capability_evidence.get(name)):
                continue
            population[name] = candidates.get(name) or {}
        return population

    default_preference = [primary[0], premium[0], runner_up, budget[0]]
    default_candidates = default_population(default_contract)
    if default_candidates:
        default, default_note = pick_default(
            rows, default_candidates, default_preference,
            floor=budget_index_floor, unavailable=unavailable,
            quality_floors=quality_floors,
            quota=quota, instruction_floor=instruction_floor,
            free_models=free,
        )
        if not default:
            default = None
            default_note = {
                "basis": default_note.get("basis") or "unavailable",
                "effort": None, "index": None,
            }
    else:
        # Nothing proved text output and a tool round-trip, so there is no
        # admissible default. Leave the live value untouched and report it;
        # selecting the old one anyway would be the degraded no-tool path the
        # contract exists to prevent.
        default = None
        default_note = {
            "basis": "capability_contract_unavailable",
            "effort": None,
            "index": None,
            # Explicit exception: the live default is retained, because no
            # registered group can prove a tool round-trip. Every tool-bearing
            # tier is empty for the same reason (see ``_enforce_contracts``), so
            # no tier claims a capability the registry cannot evidence; the
            # retained value is reported here instead of being switched to a
            # model the contract rejects.
            "retained": "previous_default",
            "constraint": "text+tools",
        }
    # Retaining the live default is the answer to an infeasible slot only while
    # that default is itself admissible. A retired one is not (x = 0), so the
    # slot's own program is relaxed in the role order -- the per-construct
    # quality floors, then the budget tier's index floor, then the tool
    # requirement -- and every dropped constraint is reported. Frozen quality
    # evidence forbids dropping a floor, so that mode stays infeasible.
    retired_defaults = sorted(router_defaults(rows) & excluded_models)
    if not default and retired_defaults and frozen_quality is None:
        relaxed: list[str] = []
        for constraint, contract, index_floor in (
            ("quality_floors", default_contract, budget_index_floor),
            ("index_floor", default_contract, None),
            ("require_tools", contracts.text(), None),
        ):
            relaxed.append(constraint)
            population = default_population(contract)
            name, note = (pick_default(rows, population, default_preference,
                                       floor=index_floor, unavailable=unavailable,
                                       quota=quota, free_models=free)
                          if population else ("", {}))
            if name:
                default = name
                default_note = {**note, "relaxed": list(relaxed),
                                "replaces": retired_defaults}
                break
        else:
            default_note = {**default_note, "relaxed": relaxed,
                            "retired_default": retired_defaults}
    # A decision model answers "which tier" in one forward pass, so it is the
    # classifier whenever the gateway can actually call one; the LLM judge is the
    # fallback, not the default.
    # Metadata only says a model should answer; the router only works if it
    # actually does, so each candidate is tried until one returns a real choice.
    # A decision model that fails its probe must not take the whole classifier
    # down when a sibling can still answer.
    # AA's Decision Index is the performance source: it scores decision-only
    # models on the same task shape the classifier asks, which the chat model
    # pages cannot. Missing scores are not fatal; price still orders those.
    decision_cache_path = settings.home / "auto-pool-decision-cache.json"
    decision_cache = load_json(decision_cache_path)
    capable = [
        item["model"] for item in classifier_candidates(rows, catalog)
        if item["usable"]
    ]
    decision_scores: dict[str, float] = {}
    if capable:
        benchmark, benchmark_errors = aa.get_decision_scores(
            capable, decision_cache,
            ttl=settings.aa_ttl, force=args.refresh_scores,
            aliases=base_models,
        )
        decision_scores = {
            name: entry["score"] for name, entry in benchmark.items()
            if entry.get("score") is not None
        }
        decision_cache_path.write_text(json.dumps(decision_cache))
        for name, reason in benchmark_errors.items():
            status.setdefault(name, f"benchmark_{reason}")

    classifier_routers = classifier_target_routers(
        rows,
        router_map,
        task_anchor_gaps=task_anchor_gaps,
        task_ladders=task_ladders,
        unavailable=unavailable,
    )
    min_classifier_rpm = classifier_demand_rpm(measured_limits, classifier_routers)
    unhealthy_decisions = unhealthy_decision_groups(rows, failure_report)
    for name in sorted(unhealthy_decisions):
        status.setdefault(name, "classifier_live_rate_limited")
    # The LLM classifier is judged by the same live evidence: a group
    # rejecting traffic for context or rate limits must not classify.
    unhealthy_classifiers = unhealthy_classifier_groups(rows, failure_report)
    for name in sorted(unhealthy_classifiers):
        status.setdefault(name, "classifier_live_failure")

    decision = None
    # Decision-only benchmarks do not prove the configured chat-quality vector.
    # Keep those distinct task contracts out of this solve until measured.
    for candidate in (
        [] if frozen_quality is not None else decision_candidates(
            rows, catalog, decision_scores,
            cooled_ids=effective_cooled,
            min_rpm=min_classifier_rpm,
            unhealthy_groups=unhealthy_decisions,
        )
    ):
        ok, reason = probe_decision_choice(litellm, candidate)
        if ok:
            decision = candidate
            break
        status[candidate] = f"classifier_{reason}"
    if decision:
        classifier = {"type": DECISION_CLASSIFIER, "model": decision}
    else:
        # Classification runs on every request. The cheapest model above the
        # same floor beats the runner-up: an Opus judge on each turn costs more
        # than the tiering it saves.
        classifier_model, classifier_note = probed_classifier(
            litellm, rows, candidates, budget_index_floor,
            unavailable=set(unavailable) | unhealthy_classifiers, status=status,
            quality_floors=quality_floors,
            instruction_floor=instruction_floor,
            min_rpm=min_classifier_rpm,
            cooled_ids=effective_cooled,
            quota=quota, free_models=free,
        )
        classifier = {
            "type": "llm",
            "model": classifier_model,
            **classifier_note,
        }
    if frozen_quality is not None and (not default or not classifier.get("model")):
        print(json.dumps({"result": "quality_assignment_infeasible",
                          "quality_evidence": quality_report,
                          "default_model": default_note, "classifier": classifier}))
        return 1
    if frozen_quality is not None:
        quality_violations = []
        for router_name, tier_map in router_map.items():
            for tier, entries in tier_map.items():
                if tier not in TIER_DIMENSIONS.get(router_name, {}):
                    continue
                for name, effort in entries:
                    dims = (candidates.get(name, {}).get(effort, {}).get("dims") or {})
                    missing_or_low = [metric for metric, floor in quality_floors.items()
                                      if metric not in dims or dims[metric] < floor]
                    if missing_or_low:
                        quality_violations.append({"router": router_name, "tier": tier,
                                                   "model": name, "effort": effort,
                                                   "dimensions": missing_or_low})
        if quality_violations:
            print(json.dumps({"result": "quality_assignment_infeasible",
                              "quality_evidence": quality_report,
                              "violations": quality_violations}))
            return 1
    refused_routers: dict[str, dict] = {}
    deployed_routers = discover_router_names(rows)
    for router_name, gaps in task_anchor_gaps.items():
        if (router_name in deployed_routers and router_name in task_ladders
                and not task_ladders[router_name]
                and not publishable(router_name, router_map.get(router_name, {}),
                                    unavailable)):
            refused_routers[router_name] = {
                "reason": "incomplete_task_evidence",
                "tiers": gaps,
            }
            router_map.pop(router_name, None)
    changes = plan(
        rows, router_map, default, classifier,
        extras=policies(router_map, unavailable=unavailable),
        refused=refused_routers, unavailable=unavailable,
        retired=excluded_models, catalog=catalog,
    )
    effective_tiers = effective_router_map(rows, changes)
    clock.mark("plan")
    try:
        capacity = capacity_report(
            capacity_rows, effective_router_map(rows, []), effective_tiers,
            measured_limits=measured_limits, deployment_limits=deployment_limits,
        )
    except RuntimeError as error:
        if not str(error).startswith("capacity_solver_failed:"):
            raise
        replan_path.touch()
        print(json.dumps({"result": "routing_plan_infeasible", "error": str(error)}))
        return 1
    summary = {
        "catalogue": source,
        "quality_evidence": quality_report,
        "task_coverage": quality_evidence.task_coverage(TASK_DIMENSIONS, TIER_DIMENSIONS, aa.TASK_FIELDS),
        # False when Redis answered; True when the lookup failed open
        # and cooldown was not compiled as availability 0 this tick.
        "no_cooldown_evidence": not cooldown_evidence,
        "oauth_exhausted": oauth_exhausted_groups,
        **({} if oauth_quota_saved else {"oauth_quota_persist_failed": True}),
        # Measured reliability of the pool, and what it removed from the solve:
        # a role is only worth its token price if the model answers.
        # No reliability floor is written down: a group's expected cost already
        # divides its run bill by its measured success rate, so failing calls
        # are paid for twice and the program prices them correctly. The only
        # group excluded outright is one the log measured as never answering.
        "reliability": {
            "measured": {
                name: {
                    "rate": round(fact["rate"], 3),
                    "samples": fact.get("samples"),
                }
                for name, fact in sorted(rates.items())
                if fact.get("rate") is not None
            },
            "excluded": sorted(unreliable(rates)),
            "error": log_error,
        },
        # What a run of this pool's own traffic costs, measured per turn: the
        # weight every price in this run was multiplied by.
        "token_mix": token_mix or {"measured": False},
        "pool": {
            role: (assigned[role][0] if assigned.get(role) else None)
            for role in ("premium", "primary", "budget", "runner_up")
        },
        "index": {
            role: (
                round(assigned[role][2], 1)
                if assigned.get(role) and assigned[role][2] is not None
                else None
            )
            for role in ("premium", "primary", "budget")
        },
        "partial_plan": {
            "missing_roles": sorted(
                role for role, value in assigned.items() if not value
            ),
            "partial_tier_fills": [
                item for item in tier_gaps
                if item.get("relaxed") == "partial_tier_fill"
            ],
            "refused_routers": sorted(refused_routers),
        },
        "frontier": {
            "target": _rounded(frontier["target"]),
            "band": _rounded(frontier["band"]),
            "spread": round(frontier["spread"], 2),
            "efforts": {
                router: dict(tier_map[FRONTIER])
                for router, tier_map in router_map.items() if FRONTIER in tier_map
            },
        },
        "specialized": specialized,
        # The tool evidence the tiers were compiled from: how many of the routed
        # groups' deployments were measured this tick and what the probe could
        # not answer. A group dropped for ``tools_unknown`` is explained here
        # rather than looking like a model the roster does not carry.
        "tool_evidence": (
            {
                key: tool_evidence[key]
                for key in (
                    "probed", "probe_supported", "probe_unsupported",
                    "probe_unknown", "written", "removed", "remove_errors",
                    "unresolved", "coverage",
                )
            } if tool_evidence is not None else None
        ),
        # Free groups the pool cannot route yet, so a registered-but-blocked or
        # still-unmeasured free model is visible instead of silently absent.
        "free_gaps": free_gaps(rows, candidates, observed_usage),
        "free_usage": {
            "free": sorted(
                name for name, observation in observed_usage.items()
                if observation.get("free") is True
            ),
            "paid": sorted(
                name for name, observation in observed_usage.items()
                if observation.get("free") is False
            ),
            "unknown": sum(
                1 for observation in observed_usage.values()
                if observation.get("free") is None
            ),
        },
        # Decision models answer a schema, not a chat turn: never tier members.
        "decision_models": decision_models(rows),
        # Gateway models whose AA ladder/price was borrowed from a base model.
        "base_models": base_models,
        # Batch models are registered for /v1/batches and never chat tiers.
        "batch_models": batch_models(rows),
        "guests": guest_results,
        "catalog_sync": catalog_sync,
        "case_normalize": case_changes,
        "router_metadata": router_changes,
        "output_cap": output_cap_changes,
        "tool_claims": tool_claim_report,
        "retirements": retirement_report,
        "retirement_replacements": retirement_replacement_receipts,
        "tiers": {
            router: {
                tier: [{"model": model, "effort": effort} for model, effort in entries]
                for tier, entries in tier_map.items()
            }
            for router, tier_map in router_map.items()
        },
        "purge_removed": purge_report,
        "default_model": {"model": default, **default_note},
        "classifier": classifier,
        # How each media tier was decided: the measured quality floor it applied
        # and the models it excluded, or ``price_only`` when the family has no
        # measured score and therefore no quality claim to make.
        "media": media_plans,
        # What each family is for, and which groups a single cooldown would
        # empty: both answer questions the tier list cannot. The routers and
        # their aliases are not capacity, so they are not counted.
        "modes": mode_report(rows, catalog, exclude=not_routed),
        "single_unit_groups": single_unit_groups(rows, exclude=not_routed),
        "quarantine": quarantine,
        "structure_quarantine": structure_quarantine,
        "router_cooldowns": router_cooldowns,
        "budget_quarantine": budget_quarantine,
        "blocked_recovery": blocked_recovery,
        "cliproxy_recovery": cliproxy_recovery,
        "cliproxy_rate_limit": cliproxy_rate_limit,
        "cliproxy_rate_limit_heal": cliproxy_rate_limit_heal,
        "live_failure_quarantine": live_failure_quarantine,
        "spend_failure_evidence": {
            "available": failure_report.get("available") is True,
            "models": len(failure_report.get("rows") or []),
        },
        # Every group that could classify if it answered: a decision-only model,
        # or a chat model that also serves /v1/decisions.
        "classifier_candidates": classifier_candidates(
            rows, catalog, decision_scores
        ),
        # The catalogue's own decision models: what to look for (and register)
        # when no deployed deployment can classify yet.
        "decision_catalog": decision_catalog(catalog),
        # The reference form each linked scale was anchored to: sample size per
        # construct and a digest, so a moved score is traced to the measurement.
        "score_link": score_link,
        "task_anchor_gaps": task_anchor_gaps,
        "task_quality_anchors": measured_task_anchors,
        # Measured coverage of every task construct and any pair the population
        # cannot distinguish. A merged construct is not a routing dimension this
        # tick, and the reason is published instead of being double-counted.
        "coverage": {
            "constructs": coverage_report["constructs"],
            "overlaps": coverage_report["overlaps"],
            "population": coverage_report["population"],
            "merged": merged_constructs,
            "dimensions": sorted(distinct_dimensions),
        },
        "tier_plan": {
            "tiers": len(tier_plan),
            "band": round(resolution(candidates), 2),
            "dimensions": {
                name: sorted(dimension_map(name)) for name in TIER_DIMENSIONS
            },
            "task_scale": {
                name: len(task_ladders.get(name, {})) for name in TIER_DIMENSIONS
            },
            "candidates": len(candidates),
            "assignments": [
                {
                    "score": round(tier["target"], 2),
                    "until": round(tier["covered"], 2),
                    "entries": {
                        model: effort for model, effort, _ in tier["entries"]
                    },
                }
                for tier in tier_plan
            ],
        },
        "effort_calibration": effort_calibration,
        "price_sync": price_sync,
        # A model measured under a different AA slug is named here, so "the
        # registry name and the benchmark page differ" is visible instead of
        # looking like a model AA never scored.
        "aa_slugs": aa.resolved_slugs(),
        # Cache entries an older parser wrote and this tick refetched or upgraded
        # in place, so a model that is not probed still contributes facts the
        # current parser reads.
        "aa_refresh": {"stale_refetched": stale_refetched,
                       "upgraded_in_place": upgraded_in_place},
        "score_updates": updates,
        "quarantined": sorted(set(quarantined)),
        "tier_fallbacks": tier_fallbacks,
        "response_guard": response_guard_report,
        "limits": limit_plan,
        # The sample gates a capacity reading has to clear before it may be
        # written. They are measurement conditions, not score bands, and they
        # are published rather than left as hidden constants.
        "limits_measurement": {
            "min_turns": policy.current().capacity_min_turns,
            "min_minutes": policy.current().capacity_min_minutes,
            "window_seconds": policy.current().capacity_bucket_seconds,
            "groups": len(measured_limits),
        },
        "aliases": {"source": aliases_source, "count": len(group_aliases)},
        # Tiers that could not be derived from the roster and still carry their
        # template list, with the floor nothing met.
        "tier_gaps": tier_gaps,
        # The smallest relaxation each short tier took instead of being
        # withheld, and the usable RPM/TPM before and after this plan.
        "tier_relaxations": tier_relaxations,
        # ``after`` is the map that would actually be served: the serialized
        # plan plus every router the plan leaves untouched.
        "capacity": capacity,
        "policy": policy.current().as_dict(),
        "capability_contracts": {
            "version": contracts.CONTRACT_VERSION,
            "excluded": contract_excluded,
            "audit_receipt": {"applied": audit_applied},
        },
        # Constraints the role program had to relax: the roster could not meet
        # every separation or capacity floor it asked for.
        "role_gaps": role_gaps,
        # Remaining-quota scarcity charged to each governed group this tick:
        # 1.0 is list price (a surplus near reset, or a sub-day window),
        # larger conserves -- a full weekly window charges 7, its daily
        # budgets -- "exhausted" is the x = 0 bound (measured zero
        # remaining, or the daily allowance already spent), and null is
        # unmeasured and was charged the pool maximum (or barred).
        "quota_scarcity": {
            name: (None if value is None else round(value, 4)
                   if value != float("inf") else "exhausted")
            for name, value in sorted(quota.items())
        },
        # Quota windows observed/reset this tick, appended to
        # oauth-quota-history.jsonl with closing-window worth in USD.
        "quota_history": quota_history_report,
        # Graded provider-risk shadow record appended this tick; the binary
        # reading above remains the only allocation input (ADR 0037).
        "provider_risk_shadow": provider_risk_shadow_report,
        "factor_model_shadow": factor_model_shadow_report,
        # Deterministic receipts: the plan diff against the previous compiled
        # tick, per-role slack and feasibility, each tier's admission reasons,
        # and the authority behind every price in the plan.
        "plan_diff": plan_diff,
        "role_feasibility": role_report,
        "tier_constraints": tier_constraints,
        "price_sources": price_sources,
        "traffic_in_use": (
            "unknown" if in_use is None else sorted(in_use)
        ),
        "status": status,
        "refused_routers": refused_routers,
        "minimum_input_tokens": MIN_INPUT_TOKENS,
        "timings": clock.spans,
        "changed": len(changes),
        "max_input_tokens": {
            change["model_name"]: change["model_info"]["max_input_tokens"]
            for change in changes
            if change.get("model_info") and "max_input_tokens" in change["model_info"]
        },
        "max_output_tokens": {
            change["model_name"]: change["model_info"]["max_output_tokens"]
            for change in changes
            if change.get("model_info") and "max_output_tokens" in change["model_info"]
        },
    }

    if refused_routers and not changes:
        # Nothing new publishes and a router was refused, so its live map
        # would be retained silently. That is the infeasible case, and the
        # replan marker keeps the next tick retrying. When other routers do
        # publish, the partial plan applies and the marker stays below.
        replan_path.touch()
        print(json.dumps({
            **summary, "result": "routing_plan_infeasible",
            "constraints": infeasible_constraints(refused_routers, role_gaps),
        }, ensure_ascii=False))
        return 1

    if args.verify:
        # The preview above already computed the LP plan (roles, floors, tiers),
        # so this adds the checks a plan cannot make about the live gateway:
        # where a routed request actually lands, whether the tier map is intact,
        # and whether the retry/cooldown/timeout settings still match the logs.
        live = verification(litellm, rows, catalog=catalog)
        print(json.dumps({
            **summary,
            "result": "verified" if live["ok"] else "verification_failed",
            **live,
        }, ensure_ascii=False))
        return 0 if live["ok"] else 1

    # A limit write is an apply action of its own: when the routers already
    # match, a deployment that still states no rate would otherwise never be
    # patched, and every run would report the same plan as unchanged.
    limits_pending = bool(limit_plan.get("would_write"))
    router_limits_pending = bool(
        router_metadata_pass(litellm, rows, apply=False, limits=measured_limits)
    )
    # A changed model fingerprint does not necessarily produce a router patch:
    # leaf-group fallbacks are separate registry state. Ask the same planner
    # whether the live graph disagrees with the just-solved tier map before the
    # unchanged exit can hide that drift.
    fallback_preview = {}
    if args.apply:
        fallback_preview = ensure_tier_fallbacks(
            litellm,
            rows,
            catalog=catalog,
            apply=False,
            previous_tiers=previous_tiers,
            planned_tiers=effective_tiers,
            exploration_candidates=exploration,
            unavailable=unavailable,
        )
    fallback_drift = bool(
        fallback_preview.get("error")
        or fallback_preview.get("added")
        or fallback_preview.get("pruned")
    )
    recovery_pending = rate_limit.recovery_pending(settings.home)
    pending = (
        fallback_pending or limits_pending or router_limits_pending
        or bool(auto_fallbacks) or recovery_pending
        or (args.apply and fallback_drift)
    )
    if not changes and not (args.apply and pending):
        if not fallback_pending:
            saved = save_state(
                state_path, current_fp, hashes, pool=pool, tiers=effective_tiers,
                classifier_demand_rpm=min_classifier_rpm,
                oauth_exhausted=oauth_exhausted_groups,
                oauth_exhausted_deployments=oauth_exhausted_deployments,
            )
            if not saved:
                if args.apply:
                    pending_path.touch()
                print(json.dumps({**summary, "result": "state_write_failed"}, ensure_ascii=False))
                return 1
            replan_path.unlink(missing_ok=True)
        if args.apply:
            rate_limit.clear_recovery_pending(settings.home)
        print(json.dumps({**summary, "result": "unchanged"}, ensure_ascii=False))
        return 0

    output = {**summary, "result": "applied"}
    writes_started = False
    try:
        # A marker left by an earlier tick means that tick patched the config and
        # could not verify the route. It is read before this tick writes one.
        retry_pending = pending_path.exists()
        if changes:
            validate(litellm, changes)
            output["backup"] = str(backup(changes, settings.home))
            if not args.apply:
                print(json.dumps({**output, "result": "preview"}, ensure_ascii=False))
                return 0

        effective_rows = rows
        if args.apply and (changes or limits_pending):
            # Mark pending before any deployment limit PATCH so --watch never
            # skips recovery if a partial limit write fails or re-plan
            # validation rejects after limits have already been written.
            pending_path.touch()
            writes_started = True
            # Apply deployment limit updates before publishing router configs so
            # LLM classifier selection sees the exact RPM limits that actually
            # succeeded in this run (failed PATCHes never count as live capacity).
            output["limits"] = apply_limits(
                litellm, rows, measured_limits,
                apply=True, deployments=deployment_limits, measured_wins=True,
            )
            written_limits = output["limits"].get("written") or []
            if (
                classifier.get("type") == "llm"
                and any("rpm" in (item.get("fields") or {}) for item in written_limits)
            ):
                effective_rows = rows_with_written_limits(rows, written_limits)
                classifier_model, classifier_note = probed_classifier(
                    litellm, effective_rows, candidates, budget_index_floor,
                    unavailable=unavailable, status=status,
                    quality_floors=quality_floors,
                    instruction_floor=instruction_floor,
                    min_rpm=min_classifier_rpm,
                    cooled_ids=effective_cooled,
                    quota=quota, free_models=free,
                )
                classifier = {
                    "type": "llm",
                    "model": classifier_model,
                    **classifier_note,
                }
                output["classifier"] = classifier
                changes = plan(
                    effective_rows, router_map, default, classifier,
                    extras=policies(router_map, unavailable=unavailable),
                    refused=refused_routers, unavailable=unavailable,
                    retired=excluded_models, catalog=catalog,
                )
                if refused_routers and not changes:
                    # The limits are written but no router can publish: keep
                    # the live routers and leave both markers for the next tick.
                    replan_path.touch()
                    print(json.dumps({
                        **output, "changed": 0, "result": "routing_plan_infeasible",
                        "constraints": infeasible_constraints(refused_routers, role_gaps),
                    }, ensure_ascii=False))
                    return 1
                effective_tiers = effective_router_map(effective_rows, changes)
                output["changed"] = len(changes)
                if changes:
                    validate(litellm, changes)
                    output["backup"] = str(backup(changes, settings.home))

        if changes:
            # Only a validated complete plan may change router settings.
            router_cooldowns = exempt_router_cooldowns(
                litellm, effective_rows, settings.home, apply=True
            )
            output["router_cooldowns"] = router_cooldowns
            # Model writes may persist without the fallback update. Mark the
            # refresh pending before patching so watch cannot skip recovery.
            pending_path.touch()
            writes_started = True
            apply_changes(litellm, changes, recovery_receipt=recovery_receipt)
            clock.mark("apply")
            # The tier map just changed, so the router's own rpm/tpm must be
            # recomputed over the members now published, not the old map the
            # pre-plan metadata pass measured.
            post_router = router_metadata_pass(litellm, models(litellm), apply=True, limits=measured_limits)
            if post_router:
                router_changes.extend(post_router)
                output["router_metadata"] = router_changes
            if any("config" in change for change in changes):
                # Accepted config is not the same as working routing: send one
                # tiny request per router and confirm it lands on a tier member.
                output["routing"] = routing_check(
                    litellm, routes=recent_routes(litellm), catalog=catalog
                )
        if args.apply and router_limits_pending and not changes:
            post_router = router_metadata_pass(
                litellm, effective_rows, apply=True, limits=measured_limits
            )
            if post_router:
                router_changes.extend(post_router)
                output["router_metadata"] = router_changes
        if args.apply and retry_pending and not changes:
            # The retry sees no config change to apply, so the check has to run
            # outside the ``changes`` branch too, or the marker would be cleared
            # unverified by a recovery tick that wrote nothing.
            output["routing"] = routing_check(
                litellm, routes=recent_routes(litellm), catalog=catalog
            )
        if args.apply and (output.get("limits") or {}).get("failed"):
            # A refused PATCH is not an applied tick: keep the pending marker
            # so the next run retries the deployments that still lack a rate.
            output["result"] = "limits_failed"
        clear_auto_fallback(litellm, routers=router_names)
    except (OSError, ValueError, RuntimeError) as error:
        # Once a write was attempted, "rejected" would claim the gateway is untouched.
        result = "apply_incomplete" if writes_started else "rejected"
        print(json.dumps({**output, "result": result, "error": str(error)}, ensure_ascii=False))
        return 1

    clock.mark("routing")
    # A route that was accepted but does not dispatch is not an applied tick:
    # the marker stays so the next run retries, and the exit code says so.
    routing = output.get("routing") or {}
    routing_verdict, failed_routers, ok_routers = routing_result(routing)
    if routing_verdict:
        # The pending marker and failing exit code below still apply:
        # partial is not success, and the next tick re-checks every router.
        output["routing_failed_routers"] = failed_routers
        output["routing_ok_routers"] = ok_routers
        output["result"] = routing_verdict
    if args.apply:
        try:
            tier_fallbacks = ensure_tier_fallbacks(
                litellm,
                models(litellm),
                catalog=catalog,
                apply=True,
                previous_tiers=previous_tiers,
                planned_tiers=effective_tiers,
                exploration_candidates=exploration,
                unavailable=unavailable,
            )
            output["tier_fallbacks"] = tier_fallbacks
            if tier_fallbacks.get("error") or (
                (tier_fallbacks.get("added") or tier_fallbacks.get("pruned"))
                and not tier_fallbacks.get("written")
            ):
                output["result"] = "fallbacks_failed"
        except (ValueError, RuntimeError) as error:
            output["tier_fallbacks"] = {"error": str(error)}
            output["result"] = "fallbacks_failed"
    if output.get("result") in (
        "limits_failed", "routing_failed", "routing_partial_failed", "fallbacks_failed",
    ):
        pending_path.touch()
    else:
        saved = save_state(
            state_path, current_fp, hashes, pool=pool, tiers=effective_tiers,
            classifier_demand_rpm=min_classifier_rpm,
            oauth_exhausted=oauth_exhausted_groups,
            oauth_exhausted_deployments=oauth_exhausted_deployments,
        )
        if saved:
            pending_path.unlink(missing_ok=True)
            if refused_routers:
                # A partial plan published, but a refused router still holds
                # its previous map. Keep the replan marker so the next tick
                # retries it instead of treating the partial plan as final.
                replan_path.touch()
            else:
                replan_path.unlink(missing_ok=True)
            rate_limit.clear_recovery_pending(settings.home)
        else:
            pending_path.touch()
            output["result"] = "state_write_failed"
    if args.smoke:
        output["smoke"] = smoke(litellm)
    print(json.dumps(output, ensure_ascii=False))
    return 1 if output.get("result") in (
        "limits_failed", "routing_failed", "routing_partial_failed",
        "fallbacks_failed", "state_write_failed",
    ) else 0



def classifier_target_routers(
    rows: list[dict],
    router_map: dict,
    *,
    task_anchor_gaps: dict | None = None,
    task_ladders: dict | None = None,
    unavailable=(),
) -> list[str]:
    """Return routers in ``router_map`` that ``plan()`` will actually update.

    Unmanaged routers in the registry (such as an independent ``smart-pool``
    with its own classifier) and routers refused or unpublishable in this tick
    do not receive this classifier, so their RPM must not inflate its demand.
    """
    deployed = discover_router_names(rows)
    gaps = task_anchor_gaps or {}
    ladders = task_ladders or {}
    return [
        name
        for name, tier_map in (router_map or {}).items()
        if name in deployed
        and not (name in gaps and name in ladders and not ladders[name])
        and publishable(name, tier_map, unavailable)
    ]


def rows_with_written_limits(
    rows: list[dict],
    written: list[dict] | None,
) -> list[dict]:
    """Return shallow-copied registry rows reflecting only succeeded limit writes.

    Failed PATCH attempts are absent from ``written`` and therefore never
    treated as live capacity when re-selecting the LLM classifier.
    """
    updates = {
        item["id"]: dict(item.get("fields") or {})
        for item in (written or ())
        if isinstance(item, dict) and item.get("id") and item.get("fields")
    }
    if not updates:
        return list(rows or ())
    merged = []
    for row in rows or ():
        info = row.get("model_info")
        identifier = info.get("id") if isinstance(info, dict) else None
        patch = updates.get(identifier)
        if patch:
            merged.append({**row, "model_info": {**info, **patch}})
        else:
            merged.append(row)
    return merged

def main(argv=None) -> int:
    """Return the controller exit status after parsing command-line arguments."""
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
