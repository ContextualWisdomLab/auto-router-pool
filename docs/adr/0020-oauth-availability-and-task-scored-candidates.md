# ADR 0020 — Compile OAuth quota exhaustion into LP availability and retain task-scored candidates

- Status: accepted
- Date: 2026-12-21

## Context

Three operational gaps surfaced when solving and publishing complexity routers on
the live gateway:

1. **Exhausted native OAuth providers stayed at `x = 1` in the LP.**
   CLIProxyAPI multiplexes native Claude and Codex OAuth accounts behind a
   single `cliproxyapi-shared` credential. When every valid account for a
   provider hits 100% quota utilization (for example, a 5-hour Claude window or
   all Codex accounts reporting `limit_reached: true`) before LiteLLM records a
   Redis cooldown, `cooldown_lookup()` reports the deployments as available.
   The solver then continues placing exhausted frontier models into active
   tiers, and `--watch` has no signal to re-solve when quotas deplete or when
   the upstream window resets. Writing `blocked: true` into LiteLLM's database
   for transient OAuth exhaustion is unsafe because it mutates persistent
   registry state for a time-bounded quota window.

2. **Task-scored models without an aggregate `intelligenceIndex` were dropped
   as `aa_unscored`.**
   `aa.parse_page()` discarded any model row whose `intelligenceIndex` was
   missing or non-finite, even when Artificial Analysis published finite
   per-task benchmark scores (`TASK_FIELDS`, such as `ifbench`, `gpqa`,
   `livecodebench`, `gdpval`, `terminalBench21`, `hleDiamond`, `omniscience`)
   for models such as `k-exaone`, `k-exaone-2-0`, and `exaone-4-5-33b`.
   Meanwhile `assign.members()` filtered out rungs with `index is None` even
   when evaluating a multi-dimensional task tier whose floor contains only task
   constructs (`"intel" not in asked`).

3. **Reasoning-capable LLM classifiers could exhaust `max_tokens` inside
   reasoning tokens.**
   When `apply.plan()` writes `classifier_llm_config` for a reasoning-capable
   model without disabling reasoning effort, LiteLLM's short classification
   call can spend its entire completion budget in reasoning tokens and emit an
   empty answer, triggering `ValidationError` and falling back to
   `default_model` on every request.

## Decision

1. **Compile upstream native OAuth exhaustion into LP availability (`x = 0`)
   without DB-blocking.**
   - `quarantine.oauth_exhausted_deployment_ids(rows, quotas, model_owners)`
     reuses the live OAuth quota readers (`probe_cliproxy_oauth_quotas`,
     `_claude_upstream_available`, `_codex_upstream_available`) to identify
     unblocked `cliproxyapi-shared` deployments whose native OAuth provider
     (`anthropic` or `openai`) has `checked >= 1` and zero open accounts.
   - If the quota probe or CLIProxy model-owner lookup fails or checks zero
     accounts for a provider, zero exhaustion is invented (`set()`).
   - `cli.main()` merges `oauth_exhausted_ids` into the run's `effective_cooled`
     set before computing `live_units`, `unavailable_groups`, LP roles/tiers,
     and classifier RPM capacity. Deployments in a group that still has another
     live non-exhausted deployment remain available.
   - `save_state()` persists sorted `oauth_exhausted` group names in
     `auto-pool-state.json` when non-empty. `--watch` compares the live
     `oauth_exhausted` group list against `state.json` so exhaustion triggers
     an immediate LP re-solve away from depleted providers and an upstream
     reset automatically triggers a re-solve back to the frontier.

2. **Retain task-scored AA rows when `intelligenceIndex` is absent.**
   - `aa.parse_page()` parses finite `TASK_FIELDS` before checking
     `intelligenceIndex`. Rows with finite task scores and no aggregate index
     are kept with `"index": None`; rows with neither aggregate index nor
     finite task scores remain `aa_unscored` (`listed += 1`). `CACHE_SCHEMA`
     is bumped to `5` so cached entries refresh cleanly.
   - `assign._scores()` omits `"intel"` when `index is None`, and
     `assign.members()` enables `allow_indexless=True` whenever the tier's
     floor does not ask for `"intel"`, while guarding `caps` price-per-index
     checks against `index is None`. Scalar aggregate paths (`roles()` without
     `required_constructs`, `pick_default()`, `pick_classifier()`,
     `schedule()`, `place()`) continue requiring a finite aggregate index and
     never synthesize one.

3. **Keep `reasoning_effort` disabled on reasoning-capable LLM classifiers.**
   - `apply.classifier_reasoning_effort(rows, model)` inspects live deployments
     of an LLM classifier model. When the group declares reasoning support
     (`supports_reasoning is True` or non-empty `reasoning_effort_levels`) and
     no live deployment explicitly rejects `reasoning_effort`, it selects
     `"none"` unless a deployment declares
     `supports_none_reasoning_effort is False` (falling back to `"minimal"`
     only when `"minimal"` is supported, otherwise `None`).
   - `apply.plan()` writes that `reasoning_effort` into `classifier_llm_config`
     (and removes a stale `reasoning_effort` when switching to a deployment
     that explicitly rejects it), and `apply.classifier_drift()` flags missing
     or mismatched `reasoning_effort` as drift.

## Consequences

- Exhausted native OAuth providers are removed from active tiers on the next
  `--watch` tick without mutating LiteLLM DB block flags, and are restored
  automatically as soon as their quota window resets.
- Models with published task evals but no AA aggregate index (such as
  `k-exaone` and `k-exaone-2-0`) enter `reference_population`, psychometric
  linking, and multi-dimensional task tiers without fabricating an aggregate
  score.
- Reasoning-capable LLM classifiers consistently carry `reasoning_effort:
  "none"` (when supported), preventing empty-content classification fallbacks.

## Alternatives considered

- **Write `blocked: true` into LiteLLM DB on OAuth exhaustion**: rejected
  because OAuth windows are short-lived and transient; DB blocks risk leaving
  models stranded if a recovery sweep is delayed and conflate permanent
  credential/budget failures with temporary quota windows.
- **Synthesize a composite `intelligenceIndex` from task evals**: rejected
  because it violates the repository's measurement discipline (never average
  separate constructs or fabricate an aggregate index).
- **Hardcode `reasoning_effort: "none"` for every LLM classifier**: rejected
  because some non-reasoning deployments reject `reasoning_effort` and some
  reasoning deployments explicitly set `supports_none_reasoning_effort: false`.

## Addendum (2026-12-23): task fields are matched case-insensitively

AA began publishing `frontiercode20`, `frontiercode` and
`automationbenchPartialScore`. The exact-key lookup left `tasks` without the
code benchmark, so `code` was measured 0/73 and every tier that needs it was
withheld. `aa._task_scores` now resolves each `TASK_FIELDS` name exact spelling
first, then case-insensitively, and stores it under the canonical name;
`numeric` keeps the published spelling, and a field published under another
case is not inventoried as `absent`. `CACHE_SCHEMA` is `6`. A schema-5 entry
already holds every published top-level number in `numeric`, so `aa._upgrade`
rebuilds its `tasks` in place, so the entry answers at once. Schema 5 also
dropped whole effort rows that only a case-renamed task scored, which `numeric`
cannot show, so an upgraded entry is marked `upgraded_from` and refetched once,
`aa.UPGRADE_REFETCH_PER_TICK` pages per tick (oldest first) rather than all 76
live pages in one tick; older schemas still refetch immediately.
