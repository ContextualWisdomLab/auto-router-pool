# ADR 0029 — Equipercentile linking of external benchmarks; terminal evidence floor

Date: 2026-12-29. Approved by the operator: equipercentile linking may be
applied to every existing benchmark and every model in the pool, not only
to one model.

## Incident

The chat fallback terminal was `laguna-xs-2.1` (poolside/laguna-xs-2.1),
chosen by price and availability alone. It answered 2,123 successful
requests from one client key after 11:00 KST on 2026-12-29, including two
false completion claims on long-context (>90k input tokens) agent work:
Trade_IQ_DEV #376 and hyosung-llm-gateway-ops #3167, where old worker
records were reported as current merged state.

Laguna XS 2.1 is not an unbenchmarked model. It has no AA score, but it has
public coding and agentic benchmarks. "Unmeasured" in this ADR means only
"absent from the AA cache".

| Benchmark | Score | Reporter | Source |
| --- | --- | --- | --- |
| SWE-bench Verified | 70.9% (BF16 70.85 ± 0.85, INT4 71.70 ± 0.88) | maker | huggingface.co/poolside/Laguna-XS-2.1-INT4 |
| SWE-bench Multilingual | 63.1% | maker | same |
| SWE-Bench Pro (Public) | 47.6% | maker | same |
| Terminal-Bench 2.0 | 37.5% (BF16 37.53 ± 2.81) | maker | same |
| Terminal-Bench 2.0 | 26.7% completion | third party (Kilo Code) | kilo.ai/models/poolside-laguna-xs-2-1 |

33B total / 3B active MoE coding model, 262,144-token context, reasoning
mode, released 2026-07-02. FrontierCode-AA 2.0 and GPQA Diamond are not
provided for it. Instruction, reasoning and science constructs therefore
have no measurement for this model; coding and agentic constructs do.

## Decision

1. Every benchmark declares the construct it measures
   (`linking.CONSTRUCTS`): SWE-bench family = coding, Terminal-Bench =
   agentic, GPQA = science, IFBench = instruction, and so on. Evidence
   for a benchmark with no declared construct is refused.
2. External scores are equipercentile-linked onto the AA scale: score
   percentile inside its board distribution maps to the same percentile
   of the AA reference distribution (model-level maximum Intelligence
   Index over the score cache, n=38, median 43.16 on 2026-12-29). No
   fitted line, no construct averaging, no arbitrary percentile
   conversion. Linked values are labelled linked with board size,
   reporter and source; direct AA values stay direct.
3. Maker-reported and third-party values are separate entries. When both
   exist the conservative (lowest) link is the operational value, so a
   maker number cannot outvote a third-party measurement. Terminal-Bench
   37.5% (maker) links to 38.46 and 26.7% (Kilo Code) to 27.56; the
   10.8-point spread is itself agentic-reliability evidence.
4. Laguna linked values, 2026-12-29: SWE-bench Verified 70.9% is the
   23.8th percentile of the 42-model board (median 75.5%, a frontier-heavy
   board) and links to AA index 27.88. Terminal-Bench links to 38.46
   (maker) / 27.56 (third party). Conservative operational value 27.56,
   below the AA reference median 43.16 and below its first quartile 27.88.
5. Dual-measured check and its limit: models present in both a board and
   the AA cache with a composite index number only 2 for SWE-bench
   (claude-opus-5, claude-sonnet-5) and 2 for Terminal-Bench (gpt-5-5,
   gpt-5-2, neither with a composite index). That set is too small to
   anchor a link by itself, so the board percentile is the operational
   link and the dual set size is recorded with every entry.
6. Terminal eligibility: a chat terminal or non-member chat hop must
   carry concept evidence (direct AA or linked). A model with no concept
   evidence at all is blocked. The terminal must also clear a quality
   floor at the first quartile of the AA reference distribution (27.88
   on 2026-12-29), judged on its direct or linked value. The median
   (43.16) was tried first and left no healthy candidate once cooling
   groups were excluded. Laguna at 27.56 does not clear 27.88, so it is
   not the general
   resort; its coding and agentic linked values remain available where
   those constructs are the requirement. A group AA measured only on
   tasks links its median construct percentile onto the index scale.
7. No measured candidate above the floor means no write, fail-closed,
   matching the existing sanitize contract. Media families are exempt:
   AA constructs are text constructs.

## Consequences

New models and benchmarks enter through the evidence file
(`<home>/auto-pool-benchmark-evidence.json`, template in
`docs/benchmark-evidence.json`) and the construct registry, with the
same linking method. Applied so far: AA direct evidence for every cached
slug and its task benchmarks, plus the three Laguna external entries
above. Remaining: external entries for other pool models without AA
scores, and planner ingestion of linked coding values into tier
competition (tiers.py), which is separate from terminal eligibility.

## Addendum 2026-12-29 15:03 KST incident

The same resort produced another false submission after this ADR was
written. Infradoctor's final report at 15:03:07 KST declared PR #3205 CI
failure caused by GitHub API rate limiting while the quoted response had
`remaining: 3635`, and converted reset epoch 1798465914 to
2026-12-29 05:58:34 KST instead of 2026-12-28 22:51:54 KST. The Hermes
session record (MacBook Air state.db, assistant message at 15:03:06 KST,
API call #175, 124,405 input tokens) and the LiteLLM spend log row for
that call id agree: the responding model was
`hosted_vllm/poolside/laguna-xs-2.1` in group `laguna-xs-2.1`, reached
through `auto`. The failure is instruction and reasoning at long context,
constructs this model has no measurement for; its coding and agentic
linked value (27.56) also sat only 0.32 below the quartile floor (27.88),
so the floor alone is a fragile guard.

Terminal eligibility therefore also requires measured instruction and
reasoning constructs (`linking.TERMINAL_CONSTRUCTS`), direct or linked.
Coding/agentic-only models remain eligible where those constructs are the
requirement, never as the general chat resort or a non-member chat hop.

## Addendum 2026-12-29: whole-board ingestion and planner competition

The remaining scope above is applied. Whole leaderboards are ingested at
once: `boards` holds each distribution once and entries reference it by
`board_ref`. Boards read 2026-12-29 KST: SWE-bench Verified Vals AI run
(76 models, third-party), Terminal-Bench 2.0 main run (36, third-party)
plus maker-reported rows read against the main distribution, GPQA Diamond
Vals AI run (98, third-party) plus maker-reported rows read against the
maker-reported distribution (57), HLE maker-reported (43), IFBench core
lane (58, per-row reporter) and the Artificial Analysis IFBench lane
(150, third-party). The evidence file carries 230 entries for 100 pool
groups with no AA score; the other no-AA chat groups had no row on these
boards and remain unmeasured, not estimated.

Planner ingestion: a probe-healthy group with no AA ladder now enters the
task ladders at medium effort with its conservative (minimum across
reporters) linked percentile per construct dimension and its gateway
price, labelled linked. Medium is claimed because boards rarely state the
effort behind a score; a linked rung never enters a low band on an
unstated effort. Direct AA measurement wins: a model already in the
ladder is untouched. An unpriced group stays out. Coding-tier admission
of a linked rung is proven in `tests/test_linking.py` through the same
membership program (`assign.members`) that admits direct rungs.
