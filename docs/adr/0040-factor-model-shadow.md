# ADR 0040: Factor model over equated dimensions is shadow evidence

## Context

Dimension indices are equated percentiles, one Artificial Analysis indicator
per construct. Correlations among the core dimensions are high, coverage is
uneven (instruction, operations, and calendar are measured for a minority of
variants), and an unmeasured dimension currently excludes a rung from tiers
that require it. Correlation alone does not settle whether the constructs
are one factor, and missingness is not Missing Completely At Random.

## Decision

`factor_model.py` fits confirmatory factor models to rank-normalised equated
indices by full-information maximum likelihood and records, per tick whose
input changed, coefficients with standard errors, CFI, TLI, RMSEA with its
90% confidence interval, SRMR, chi-square, AIC, BIC, posterior factor scores
eta with posterior standard deviations, and a Vuong model comparison
(Merkle, You, & Preacher, 2016) between a one-factor model and a
general-plus-instruction model. The record lands in
`factor-model-shadow.jsonl` beside the operating rules.

The shadow record is never an allocation input. Dimension floors remain the
only admission rule until the shadow evidence is reviewed and a separate
decision promotes eta. The missing-data mechanism is declared Missing At
Random and recorded with its basis; Missing At Random versus Missing Not At
Random is not distinguishable from the data alone.

A CTC(M-1) specification builder (Eid, 2000) is included for the
trait-by-method structure. With one method (Artificial Analysis) there are
M-1 = 0 method factors and method specificity is not identified; estimating
method factors needs a second method for at least three traits. The shadow
record states this verdict each tick.

## Verification

Python arithmetic is asserted against reference values generated once with R
lavaan and nonnest2, stored under `tests/fixtures/factor_model/` with R and
package versions, the input hash, and the generating command. Operating code
and CI do not depend on R.

## Correction (2026-12-31 KST)

The CTC(M-1) paragraph above was wrong. A method is a measurement
procedure, not necessarily an explicit reporting source: task format,
scoring rule, harness, and reporter can each define the procedure bundle
(Eid, 2000; Saris & Gallhofer, 2014). Other benchmarks already existed
beside the reference indicators, both as other Artificial Analysis tasks
and as the external evidence boards (230 entries, 100 models). The shadow
record now fits a CTC(M-1) model over five traits (code, agentic, science,
reasoning, instruction) crossed with two methods: the Artificial Analysis
dimension task as reference, and another benchmark task per trait
(scicode, terminalBench40, gpqa, hle, lcr), filled from the external
evidence boards (SWE-bench Verified, Terminal-Bench 2.0, GPQA, HLE,
IFBench) for models with no cache row. The record carries the
identification verdict, per-trait reference/other/both-observed counts, and
a Vuong comparison against the trait-only model. External entries were
collected for models without an Artificial Analysis score, so the external
block overlaps the cache in only a few models; identification of the
method factor rests mainly on the other-benchmark tasks observed inside
the cache, and the overlap counts in the record show that basis each tick.

## Naming correction (2026-12-31 KST)

Indicator names follow `<task_type>_<benchmark>` in snake_case with the
benchmark version spelled out: `coding_frontier_code_2_0`,
`coding_scicode`, `agentic_terminal_bench_4_1`,
`agentic_terminal_bench_4_0`, `science_terminal_bench_science`,
`science_gpqa`, `reasoning_hle_diamond`, `reasoning_hle`,
`instruction_ifbench`, `instruction_lcr`. The previous
`<trait>__aa` / `<trait>__other` names hid the benchmark and pooled two
different benchmarks into one `__other` column (SciCode with SWE-bench
Verified, LCR with external IFBench). Each benchmark now has its own
indicator (`coding_swe_bench_verified`, `agentic_terminal_bench_2_0`
added), and an external board for a benchmark already in the cache
(GPQA, HLE, IFBench) fills that benchmark's indicator. The name carries
both effects the model separates, and the shadow record now records them
apart: task-type effects are the trait loadings, benchmark-type effects
are the method-factor cross-loadings of the non-reference benchmarks.
The legacy-to-new naming table is recorded with each shadow fit.

## ESEM target rotation with residual correlations (2026-12-31 KST)

The shadow record also fits an exploratory structural equation model
(Marsh et al., 2010, 2014) on the same trait-by-benchmark rows as
CTC(M-1).  Every indicator loads on every task-type factor; oblique
target rotation drives non-target loadings toward zero without fixing
them, and factor correlations are free.  Estimation identification is
orthogonal factors with triangular anchor constraints, then target
rotation with factor variances fixed to 1; the parameter count is the
EFA count, not the rotated display count.  Declared indicator pairs
carry residual correlations (correlated uniquenesses) for shared
benchmark procedure beyond the factors: adjacent Terminal-Bench
versions, HLE-Diamond with HLE (subset items), and the two instruction
indicators.  Pairs are disjoint so each residual block stays positive
definite.  ESEM and CTC(M-1) are compared by Vuong test on identical
rows.  This remains shadow evidence: allocation and dimension floors
do not read it.

## Eid parameterization and indicator-set correction (2026-12-31 KST)

The reported CTC(M-1) solution was explained wrongly. In Eid (2000)
the trait factor is the true score of the reference-method indicator:
the reference trait loading is fixed to 1, the reference intercept is
0, and the trait mean and variance are free. A standardized reference
loading near 1 is therefore near-zero residual variance, not a
definitional consequence of being the reference. The std.lv fit is
the same model under rescaling; the record now also carries the Eid
reparameterization and its APA table, asserted against a lavaan
marker model on the fixture data.

The 12-indicator set was also indefensible: the cache carries 32
benchmark fields and most were silently unused, and lcr (AA-LCR, a
long-context benchmark) was misassigned as an instruction indicator.
Traits and benchmark methods do not fully cross, because each
benchmark measures one task type. Variants fitted on the live cache
(213 rows) eliminated as follows: five traits with 12 indicators hit
residual-variance and trait-correlation boundaries with no standard
errors; dropping the science trait or the sparse external benchmarks
still hit a boundary; expanding to eight traits and 27 indicators
removed the residual boundary but drove trait correlations to 1; a
two-tier general-plus-specific model and a general-plus-specific-plus
-method model both hit residual boundaries. The retained structure is
three traits (coding, agentic, reasoning) with every usable cache
benchmark for those traits, 13 indicators, no residual boundary, and
standard errors present; its log-likelihood matches the lavaan Eid
marker model on the same rows. Science, knowledge, multimodal,
operations, and calendar traits are dropped from CTC(M-1) for the
trait-correlation boundary, and instruction and long_context have one
cache indicator each, so their trait variance is not separated from
residual variance. The shadow record inventory lists every cache
benchmark field, its observed count, and its exclusion reason.
External-only rows are counted, not pooled into the CTC rows.
