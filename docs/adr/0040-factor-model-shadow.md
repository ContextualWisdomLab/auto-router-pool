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
