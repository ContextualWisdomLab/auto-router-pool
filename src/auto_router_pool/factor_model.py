"""Confirmatory factor model with FIML, fit indices, and model comparison.

Shadow evidence only.  Nothing in this module decides routing, tier floors, or
allocation; it records what a measurement model says about equated dimension
indices so the operating rules can be judged against it later.

Model: y = nu + Lambda eta + epsilon, eta ~ N(0, Phi), epsilon ~ N(0, Psi)
with Psi diagonal.  Identification is std.lv (factor variances fixed to 1,
factor means fixed to 0, all loadings free) except a single-indicator factor,
whose loading is fixed to 1 and whose residual variance is fixed to the
caller-supplied value (0 by default): with one indicator the loading and the
residual variance are not separately identified, so the fixed values are an
assumption the caller owns, recorded in the result.

Estimation is full-information maximum likelihood: each row contributes the
multivariate normal log-likelihood of its observed indicators only.  FIML is
consistent under Missing Completely At Random and Missing At Random; under
Missing Not At Random the missingness mechanism itself must be modelled.
The mechanism cannot be distinguished between MAR and MNAR from the data
alone, so the caller declares it and the declaration is recorded verbatim.

Model comparison follows Vuong (1989) as implemented for structural equation
models by Merkle, You, and Preacher (2016) in the R package nonnest2:
a distinguishability test on the variance of the per-observation
log-likelihood ratio, then a likelihood-ratio test, plus confidence intervals
for AIC and BIC differences.  This module re-implements that arithmetic in
Python because the operating code cannot depend on R; the test suite asserts
against reference values generated once with R lavaan and nonnest2 and stored
as a fixture with versions, input hash, and generating command.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import platform
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from scipy import __version__ as _scipy_version
from scipy.optimize import minimize
from scipy.stats import chi2 as _chi2
from scipy.stats import ncx2 as _ncx2
from scipy.stats import norm as _norm

ESTIMATOR = "FIML (full-information maximum likelihood, multivariate normal)"
MISSING_MECHANISMS = ("MCAR", "MAR", "MNAR")

# Indicator naming rule: ``<task_type>_<benchmark>`` in snake_case, with the
# benchmark version spelled out (``coding_frontier_code_2_0``,
# ``agentic_terminal_bench_4_1``).  The name carries both effects the model
# separates: the task-type (trait) factor the indicator loads on, and the
# benchmark type whose procedure bundle is the method.  A name that hides
# the benchmark (``code__other``) also hides that two different benchmarks
# were pooled into one column.
_SNAKE = re.compile(r"^[a-z][a-z0-9]*(_[a-z0-9]+)*$")


def indicator_name(task_type: str, benchmark: str) -> str:
    """``<task_type>_<benchmark>`` snake_case indicator name, validated."""
    name = f"{task_type}_{benchmark}"
    if not _SNAKE.match(name):
        raise FactorModelError(f"indicator_name_not_snake_case:{name}")
    return name


def separate_effects(fit, trait_factors: Sequence[str]) -> dict:
    """Split a CTC(M-1) fit into task-type and benchmark-type effects.

    Task-type effects are the trait loadings: how strongly each benchmark
    indicator measures its task type.  Benchmark-type effects are the
    method-factor cross-loadings: the shared deviation of the
    non-reference benchmarks from the reference benchmark, per indicator.
    Recording them apart keeps a benchmark-procedure effect from being
    read as a task-ability effect.
    """
    traits = set(trait_factors)
    task_type: dict[str, dict] = {}
    benchmark_type: dict[str, dict] = {}
    coefficients = fit["coefficients"] if isinstance(fit, Mapping) \
        else fit.coefficients
    for c in coefficients:
        get = c.get if isinstance(c, Mapping) else (
            lambda key, c=c: getattr(c, key))
        entry = {
            "loading": get("loading"),
            "standardized_loading": get("standardized_loading"),
            "observed": get("observed"),
        }
        if get("factor") in traits:
            task_type.setdefault(get("factor"), {})[get("indicator")] = entry
        elif get("factor").startswith("method:"):
            benchmark_type[get("indicator")] = {
                "method_factor": get("factor"), **entry}
    return {"task_type": task_type, "benchmark_type": benchmark_type}


class FactorModelError(ValueError):
    """Raised when the model is not identified or cannot be fit."""


@dataclass(frozen=True)
class Coefficient:
    indicator: str
    factor: str
    loading: float
    loading_se: float | None
    standardized_loading: float
    intercept: float
    intercept_se: float | None
    residual_variance: float
    residual_variance_se: float | None
    observed: int
    missing: int
    fixed: str | None = None


@dataclass(frozen=True)
class FitIndices:
    chi_square: float | None
    df: int | None
    p_value: float | None
    cfi: float | None
    tli: float | None
    rmsea: float | None
    rmsea_ci90: tuple[float, float] | None
    srmr: float | None
    aic: float
    bic: float
    log_likelihood: float
    free_parameters: int
    baseline_chi_square: float | None
    baseline_df: int | None
    unavailable_reason: str | None


@dataclass(frozen=True)
class FactorFit:
    factors: tuple[str, ...]
    indicators: tuple[str, ...]
    coefficients: tuple[Coefficient, ...]
    factor_correlations: dict[str, float]
    fit: FitIndices
    n: int
    missing_mechanism: str
    missing_mechanism_basis: str
    identification: str
    estimator: str
    software: str
    converged: bool
    # Per-observation log-likelihoods, kept for Vuong comparisons.
    observation_log_likelihoods: tuple[float, ...] = field(repr=False)
    # Posterior factor scores per row: factor -> (mean, sd).
    factor_scores: tuple[dict[str, tuple[float, float]], ...] = field(repr=False)
    residual_correlations: dict[str, float] = field(default_factory=dict)
    # Per-observation scores and expected information, for Vuong's variance
    # test (Merkle, You, & Preacher, 2016).
    observation_scores: tuple[tuple[float, ...], ...] = field(default=(), repr=False)
    information: tuple[tuple[float, ...], ...] = field(default=(), repr=False)

    def as_dict(self) -> dict:
        return {
            "factors": list(self.factors),
            "indicators": list(self.indicators),
            "coefficients": [
                {
                    "indicator": c.indicator,
                    "factor": c.factor,
                    "loading": c.loading,
                    "loading_se": c.loading_se,
                    "standardized_loading": c.standardized_loading,
                    "intercept": c.intercept,
                    "intercept_se": c.intercept_se,
                    "residual_variance": c.residual_variance,
                    "residual_variance_se": c.residual_variance_se,
                    "observed": c.observed,
                    "missing": c.missing,
                    "fixed": c.fixed,
                }
                for c in self.coefficients
            ],
            "factor_correlations": self.factor_correlations,
            "fit": {
                "chi_square": self.fit.chi_square,
                "df": self.fit.df,
                "p_value": self.fit.p_value,
                "cfi": self.fit.cfi,
                "tli": self.fit.tli,
                "rmsea": self.fit.rmsea,
                "rmsea_ci90": list(self.fit.rmsea_ci90) if self.fit.rmsea_ci90 else None,
                "srmr": self.fit.srmr,
                "aic": self.fit.aic,
                "bic": self.fit.bic,
                "log_likelihood": self.fit.log_likelihood,
                "free_parameters": self.fit.free_parameters,
                "baseline_chi_square": self.fit.baseline_chi_square,
                "baseline_df": self.fit.baseline_df,
                "unavailable_reason": self.fit.unavailable_reason,
            },
            "n": self.n,
            "missing_mechanism": self.missing_mechanism,
            "missing_mechanism_basis": self.missing_mechanism_basis,
            "identification": self.identification,
            "estimator": self.estimator,
            "software": self.software,
            "converged": self.converged,
            "residual_correlations": self.residual_correlations,
        }


def _matrix(rows: Sequence[Mapping[str, object]], indicators: Sequence[str]) -> np.ndarray:
    data = np.full((len(rows), len(indicators)), np.nan)
    for i, row in enumerate(rows):
        for j, name in enumerate(indicators):
            value = row.get(name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise FactorModelError(f"non_numeric:{name}")
            if math.isfinite(float(value)):
                data[i, j] = float(value)
    return data


def _patterns(data: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Group rows by observed-indicator pattern: (row indices, column indices)."""
    groups: dict[bytes, list[int]] = {}
    observed = ~np.isnan(data)
    for i in range(data.shape[0]):
        groups.setdefault(observed[i].tobytes(), []).append(i)
    out = []
    for key, rows_idx in groups.items():
        cols = np.flatnonzero(np.frombuffer(key, dtype=bool))
        if len(cols):
            out.append((np.asarray(rows_idx), cols))
    return out


def _row_log_likelihoods(data, mu, sigma, patterns) -> np.ndarray:
    out = np.zeros(data.shape[0])
    for rows_idx, cols in patterns:
        block = data[np.ix_(rows_idx, cols)] - mu[cols]
        sub = sigma[np.ix_(cols, cols)]
        sign, logdet = np.linalg.slogdet(sub)
        if sign <= 0:
            return np.full(data.shape[0], -np.inf)
        solved = np.linalg.solve(sub, block.T).T
        quad = np.einsum("ij,ij->i", block, solved)
        out[rows_idx] = -0.5 * (len(cols) * math.log(2 * math.pi) + logdet + quad)
    return out


class _Spec:
    """Parameter packing for one confirmatory model."""

    def __init__(self, model: Mapping[str, Sequence[str]], single_residual: float,
                 cross_loadings: Mapping[str, Sequence[str]] | None = None,
                 fixed_correlations: Mapping[tuple[str, str], float] | None = None):
        self.factors = tuple(model)
        self.indicator_factor: dict[str, str] = {}
        for factor, indicators in model.items():
            if not indicators and not any(
                    factor in extra for extra in (cross_loadings or {}).values()):
                raise FactorModelError(f"factor_without_indicators:{factor}")
            for name in indicators:
                if name in self.indicator_factor:
                    raise FactorModelError(f"indicator_on_two_factors:{name}")
                self.indicator_factor[name] = factor
        self.indicators = tuple(self.indicator_factor)
        # Cross-loadings: indicator -> additional factors it also loads on.
        # This is how a CTC(M-1) method factor enters: each non-reference
        # indicator loads on its trait factor and on its method factor.
        self.cross: dict[str, tuple[str, ...]] = {}
        for name, extra in (cross_loadings or {}).items():
            if name not in self.indicator_factor:
                raise FactorModelError(f"cross_loading_unknown_indicator:{name}")
            for factor in extra:
                if factor not in self.factors:
                    raise FactorModelError(f"cross_loading_unknown_factor:{factor}")
                if factor == self.indicator_factor[name]:
                    raise FactorModelError(f"cross_loading_on_own_factor:{name}")
            self.cross[name] = tuple(extra)
        self.fixed_correlations = {
            tuple(sorted(pair)): float(value)
            for pair, value in (fixed_correlations or {}).items()
        }
        indicated = {factor: 0 for factor in self.factors}
        for name, factor in self.indicator_factor.items():
            indicated[factor] += 1
            for extra in self.cross.get(name, ()):
                indicated[extra] += 1
        self.single = {f for f, count in indicated.items() if count == 1}
        self.single_residual = float(single_residual)
        # Free parameters: loadings (non-single), intercepts, log residual
        # variances (non-single), factor correlations (atanh).
        self.names: list[str] = []
        for name in self.indicators:
            if self.indicator_factor[name] not in self.single:
                self.names.append(f"loading:{name}")
            for extra in self.cross.get(name, ()):
                if extra not in self.single:
                    self.names.append(f"cross_loading:{name}|{extra}")
        for name in self.indicators:
            self.names.append(f"intercept:{name}")
        for name in self.indicators:
            if self.indicator_factor[name] not in self.single:
                self.names.append(f"log_residual:{name}")
        for a in range(len(self.factors)):
            for b in range(a + 1, len(self.factors)):
                if tuple(sorted((self.factors[a], self.factors[b]))) in self.fixed_correlations:
                    continue
                self.names.append(f"factor_correlation:{self.factors[a]}|{self.factors[b]}")

    def unpack(self, theta: np.ndarray):
        p, q = len(self.indicators), len(self.factors)
        lam = np.zeros((p, q))
        nu = np.zeros(p)
        psi = np.zeros(p)
        phi = np.eye(q)
        pos = {name: i for i, name in enumerate(self.names)}
        for j, name in enumerate(self.indicators):
            factor = self.indicator_factor[name]
            k = self.factors.index(factor)
            if factor in self.single:
                lam[j, k] = 1.0
                psi[j] = self.single_residual
            else:
                lam[j, k] = theta[pos[f"loading:{name}"]]
                psi[j] = math.exp(theta[pos[f"log_residual:{name}"]])
            for extra in self.cross.get(name, ()):
                if extra in self.single:
                    lam[j, self.factors.index(extra)] = 1.0
                else:
                    lam[j, self.factors.index(extra)] = theta[
                        pos[f"cross_loading:{name}|{extra}"]]
            nu[j] = theta[pos[f"intercept:{name}"]]
        for a in range(q):
            for b in range(a + 1, q):
                key = tuple(sorted((self.factors[a], self.factors[b])))
                if key in self.fixed_correlations:
                    rho = self.fixed_correlations[key]
                else:
                    rho = math.tanh(theta[pos[f"factor_correlation:{self.factors[a]}|{self.factors[b]}"]])
                phi[a, b] = phi[b, a] = rho
        return lam, nu, psi, phi

    def implied(self, theta: np.ndarray):
        lam, nu, psi, phi = self.unpack(theta)
        return nu, lam @ phi @ lam.T + np.diag(psi)


def _jacobian(spec: "_Spec", theta: np.ndarray):
    """Numeric Jacobian of (mu, Sigma) w.r.t. theta; unpacking is cheap."""
    mu0, sigma0 = spec.implied(theta)
    k = len(theta)
    dmu = np.zeros((len(mu0), k))
    dsigma = np.zeros(sigma0.shape + (k,))
    for a in range(k):
        step = 1e-6 * max(1.0, abs(theta[a]))
        plus = theta.copy(); plus[a] += step
        minus = theta.copy(); minus[a] -= step
        mu_p, sigma_p = spec.implied(plus)
        mu_m, sigma_m = spec.implied(minus)
        dmu[:, a] = (mu_p - mu_m) / (2 * step)
        dsigma[:, :, a] = (sigma_p - sigma_m) / (2 * step)
    return mu0, sigma0, dmu, dsigma


def _score_and_information(spec, theta, data, patterns, *, information_needed=True):
    """Log-likelihood, score, and expected Fisher information at theta."""
    mu, sigma, dmu, dsigma = _jacobian(spec, theta)
    k = len(theta)
    ll = float(_row_log_likelihoods(data, mu, sigma, patterns).sum())
    score = np.zeros(k)
    information = np.zeros((k, k))
    for rows_idx, cols in patterns:
        block = data[np.ix_(rows_idx, cols)] - mu[cols]
        sub = sigma[np.ix_(cols, cols)]
        inv = np.linalg.inv(sub)
        n_o = len(rows_idx)
        grad_mu = inv @ block.sum(axis=0)
        scatter = block.T @ block
        grad_sigma = 0.5 * inv @ (scatter - n_o * sub) @ inv
        dmu_o = dmu[cols]
        dsigma_o = dsigma[np.ix_(cols, cols)]
        score += dmu_o.T @ grad_mu + np.einsum("ij,ija->a", grad_sigma, dsigma_o)
        if information_needed:
            # Expected information for (mu, Sigma) under normality.
            info_mu = dmu_o.T @ inv @ dmu_o
            flat = dsigma_o.reshape(len(cols) ** 2, k)
            kron = np.kron(inv, inv)
            info_sigma = 0.5 * flat.T @ kron @ flat
            information += n_o * (info_mu + info_sigma)
    return ll, score, information


def _fit_spec(spec, data, patterns, theta0):
    def objective(theta):
        ll, score, _ = _score_and_information(spec, theta, data, patterns, information_needed=False)
        if not math.isfinite(ll):
            return 1e100, np.zeros_like(theta)
        return -ll, -score

    result = minimize(objective, theta0, jac=True, method="BFGS",
                      options={"maxiter": 500, "gtol": 1e-7})
    return result.x, -float(result.fun), bool(result.success)


def _fit_gaussian(data, patterns, mu_sigma, theta0) -> tuple[np.ndarray, float, bool]:
    def nll(theta):
        mu, sigma = mu_sigma(theta)
        total = float(_row_log_likelihoods(data, mu, sigma, patterns).sum())
        return -total if math.isfinite(total) else 1e100

    result = minimize(nll, theta0, method="BFGS",
                      options={"maxiter": 2000, "gtol": 1e-8})
    return result.x, -float(result.fun), bool(result.success)


def _saturated(data, patterns):
    """Unrestricted mean/covariance FIML by EM; None if a pair is never
    co-observed (the saturated covariance is then not identified)."""
    p = data.shape[1]
    observed = ~np.isnan(data)
    for a in range(p):
        for b in range(a + 1, p):
            if not np.any(observed[:, a] & observed[:, b]):
                return None
    mu = np.nanmean(data, axis=0)
    sigma = np.diag(np.maximum(np.nanvar(data, axis=0), 1e-6))
    n = data.shape[0]
    previous = -np.inf
    for _ in range(300):
        ll = float(_row_log_likelihoods(data, mu, sigma, patterns).sum())
        if 0 <= ll - previous < 1e-8:
            break
        previous = ll
        sum_x = np.zeros(p)
        sum_xx = np.zeros((p, p))
        for rows_idx, cols in patterns:
            mask = np.ones(p, bool); mask[cols] = False
            missing = np.flatnonzero(mask)
            block = data[np.ix_(rows_idx, cols)]
            filled = np.tile(mu, (len(rows_idx), 1))
            filled[:, cols] = block
            conditional_cov = np.zeros((p, p))
            if len(missing):
                soo = sigma[np.ix_(cols, cols)]
                smo = sigma[np.ix_(missing, cols)]
                gain = smo @ np.linalg.inv(soo)
                filled[:, missing] = mu[missing] + (block - mu[cols]) @ gain.T
                conditional_cov[np.ix_(missing, missing)] = (
                    sigma[np.ix_(missing, missing)] - gain @ sigma[np.ix_(cols, missing)])
            sum_x += filled.sum(axis=0)
            sum_xx += filled.T @ filled + len(rows_idx) * conditional_cov
        mu = sum_x / n
        sigma = sum_xx / n - np.outer(mu, mu)
        sigma = 0.5 * (sigma + sigma.T)
    ll = float(_row_log_likelihoods(data, mu, sigma, patterns).sum())
    return ll, p + p * (p + 1) // 2, True, mu, sigma


def _independence(data, patterns):
    """Independence model FIML is the product of marginal normals."""
    p = data.shape[1]
    mu = np.nanmean(data, axis=0)
    var = np.maximum(np.nanvar(data, axis=0), 1e-12)
    ll = float(_row_log_likelihoods(data, mu, np.diag(var), patterns).sum())
    return ll, 2 * p, True


def _rmsea_ci(chi_square: float, df: int, n: int) -> tuple[float, float]:
    def bound(prob: float) -> float:
        # Invert the noncentral chi-square CDF for the noncentrality.
        if _ncx2.cdf(chi_square, df, 0.0) <= prob:
            return 0.0
        lo, hi = 0.0, max(chi_square, 1.0)
        while _ncx2.cdf(chi_square, df, hi) > prob:
            hi *= 2
            if hi > 1e7:
                break
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if _ncx2.cdf(chi_square, df, mid) > prob:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    denom = df * (n - 1)
    return (math.sqrt(bound(0.95) / denom), math.sqrt(bound(0.05) / denom))


def missing_mechanism_evidence(data: np.ndarray, indicators: Sequence[str]) -> dict:
    """Evidence against MCAR: missingness vs. observed values elsewhere.

    This can reject Missing Completely At Random.  It cannot distinguish
    Missing At Random from Missing Not At Random; that distinction is a
    statement about the unobserved values and must be declared, not tested.
    """
    tests = {}
    observed = ~np.isnan(data)
    for j, name in enumerate(indicators):
        others = [k for k in range(len(indicators)) if k != j]
        row_mean = np.array([
            np.nanmean(data[i, others]) if observed[i, others].any() else np.nan
            for i in range(data.shape[0])
        ])
        miss = ~observed[:, j] & ~np.isnan(row_mean)
        seen = observed[:, j] & ~np.isnan(row_mean)
        if miss.sum() < 3 or seen.sum() < 3:
            continue
        a, b = row_mean[miss], row_mean[seen]
        pooled = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        if pooled == 0:
            continue
        t_stat = float((a.mean() - b.mean()) / pooled)
        tests[name] = {
            "missing_rows": int(miss.sum()),
            "observed_rows": int(seen.sum()),
            "mean_when_missing": float(a.mean()),
            "mean_when_observed": float(b.mean()),
            "t": t_stat,
            "p": float(2 * _norm.sf(abs(t_stat))),
        }
    return tests


def _observation_scores(spec, theta, data, patterns) -> np.ndarray:
    mu, sigma, dmu, dsigma = _jacobian(spec, theta)
    scores = np.zeros((data.shape[0], len(theta)))
    for rows_idx, cols in patterns:
        block = data[np.ix_(rows_idx, cols)] - mu[cols]
        sub = sigma[np.ix_(cols, cols)]
        inv = np.linalg.inv(sub)
        grad_mu = block @ inv.T
        # Per-row grad wrt Sigma: 0.5 * inv (r r' - Sigma) inv
        solved = block @ inv.T
        dmu_o = dmu[cols]
        dsigma_o = dsigma[np.ix_(cols, cols)]
        base = -0.5 * np.einsum("ij,ija->a", inv, dsigma_o)
        quad = 0.5 * np.einsum("ri,ija,rj->ra", solved, dsigma_o, solved)
        scores[rows_idx] = grad_mu @ dmu_o + quad + base
    return scores


def fit_factor_model(
    rows: Sequence[Mapping[str, object]],
    model: Mapping[str, Sequence[str]],
    *,
    missing_mechanism: str = "MAR",
    single_indicator_residual: float = 0.0,
    cross_loadings: Mapping[str, Sequence[str]] | None = None,
    fixed_correlations: Mapping[tuple[str, str], float] | None = None,
) -> FactorFit:
    """Fit a confirmatory factor model by FIML and return coefficients + fit."""
    if missing_mechanism not in MISSING_MECHANISMS:
        raise FactorModelError(f"unknown_missing_mechanism:{missing_mechanism}")
    if not rows:
        raise FactorModelError("no_rows")
    spec = _Spec(model, single_indicator_residual, cross_loadings, fixed_correlations)
    data = _matrix(rows, spec.indicators)
    if np.isnan(data).all(axis=0).any():
        empty = spec.indicators[int(np.argmax(np.isnan(data).all(axis=0)))]
        raise FactorModelError(f"indicator_never_observed:{empty}")
    patterns = _patterns(data)
    n = data.shape[0]

    means = np.nanmean(data, axis=0)
    variances = np.maximum(np.nanvar(data, axis=0), 1e-6)
    theta0 = []
    for name in spec.names:
        kind, _, rest = name.partition(":")
        j = spec.indicators.index(rest) if rest in spec.indicators else None
        if kind in ("loading", "cross_loading"):
            base = rest.split("|")[0]
            theta0.append(0.8 * math.sqrt(variances[spec.indicators.index(base)]))
        elif kind == "intercept":
            theta0.append(float(means[j]))
        elif kind == "log_residual":
            theta0.append(math.log(0.36 * variances[j]))
        else:
            theta0.append(math.atanh(0.5))
    # Multi-start over the cross-loading scale: with a method factor the
    # likelihood has local optima where the method factor absorbs a trait
    # (a nested CTC(M-1) fit then reports a worse log-likelihood than the
    # trait-only model it contains, which is arithmetically impossible at
    # the optimum).  Starting cross-loadings at 0, 0.3, and 0.8 of the
    # indicator SD and keeping the best log-likelihood removes that
    # artefact; the trait-only start is the nested model itself.
    starts = []
    for cross_scale in (0.0, 0.3, 0.8):
        start = []
        for name, value in zip(spec.names, theta0):
            if name.startswith("cross_loading:"):
                base = name.partition(":")[2].split("|")[0]
                start.append(cross_scale * math.sqrt(
                    variances[spec.indicators.index(base)]))
            else:
                start.append(value)
        starts.append(np.asarray(start, float))
    theta, ll, converged = max(
        (_fit_spec(spec, data, patterns, start) for start in starts),
        key=lambda fitted: fitted[1])
    lam, nu, psi, phi = spec.unpack(theta)
    mu, sigma = spec.implied(theta)
    row_ll = _row_log_likelihoods(data, mu, sigma, patterns)

    k = len(theta)
    # Standard errors from the expected Fisher information at the estimate.
    try:
        _, _, information = _score_and_information(spec, theta, data, patterns)
        covariance = np.linalg.inv(information)
        ses = np.sqrt(np.maximum(np.diag(covariance), 0.0))
        se_by_name = {name: float(ses[i]) for i, name in enumerate(spec.names)}
    except np.linalg.LinAlgError:
        se_by_name = {}

    coefficients = []
    for j, name in enumerate(spec.indicators):
        factor = spec.indicator_factor[name]
        loading = float(lam[j, spec.factors.index(factor)])
        residual = float(psi[j])
        total_var = float(sigma[j, j])
        fixed = None
        if factor in spec.single:
            fixed = (
                f"single indicator: loading fixed to 1, residual variance "
                f"fixed to {spec.single_residual:g} (assumption, not estimated)"
            )
        coefficients.append(Coefficient(
            indicator=name,
            factor=factor,
            loading=loading,
            loading_se=se_by_name.get(f"loading:{name}"),
            standardized_loading=loading / math.sqrt(total_var) if total_var > 0 else 0.0,
            intercept=float(nu[j]),
            intercept_se=se_by_name.get(f"intercept:{name}"),
            residual_variance=residual,
            residual_variance_se=(
                residual * se_by_name[f"log_residual:{name}"]
                if f"log_residual:{name}" in se_by_name else None
            ),
            observed=int(np.sum(~np.isnan(data[:, j]))),
            missing=int(np.sum(np.isnan(data[:, j]))),
            fixed=fixed,
        ))
        # Cross-loadings (the CTC(M-1) method factor) are coefficients too;
        # leaving them out of the table hides the method specificity the
        # model was fit to estimate.
        for extra in spec.cross.get(name, ()):
            cross_loading = float(lam[j, spec.factors.index(extra)])
            coefficients.append(Coefficient(
                indicator=name,
                factor=extra,
                loading=cross_loading,
                loading_se=se_by_name.get(f"cross_loading:{name}|{extra}"),
                standardized_loading=(
                    cross_loading / math.sqrt(sigma[j, j])
                    if sigma[j, j] > 0 else 0.0),
                intercept=float(nu[j]),
                intercept_se=se_by_name.get(f"intercept:{name}"),
                residual_variance=residual,
                residual_variance_se=None,
                observed=int(np.sum(~np.isnan(data[:, j]))),
                missing=int(np.sum(np.isnan(data[:, j]))),
                fixed="cross-loading (method factor)" if extra not in spec.single
                else "single cross-loading: fixed to 1 (assumption, not estimated)",
            ))

    # Fit indices against the saturated and independence models, both FIML.
    saturated = _saturated(data, patterns)
    baseline_ll, baseline_params, _ = _independence(data, patterns)
    free = k
    aic = -2 * ll + 2 * free
    bic = -2 * ll + free * math.log(n)
    if saturated is None:
        fit = FitIndices(
            chi_square=None, df=None, p_value=None, cfi=None, tli=None,
            rmsea=None, rmsea_ci90=None, srmr=_srmr(data, sigma),
            aic=aic, bic=bic, log_likelihood=ll, free_parameters=free,
            baseline_chi_square=None, baseline_df=None,
            unavailable_reason=(
                "saturated model not identified: at least one indicator pair "
                "is never co-observed, so chi-square-based indices are undefined"
            ),
        )
    else:
        saturated_ll, saturated_params, _, saturated_mu, saturated_sigma = saturated
        chi_square = max(2 * (saturated_ll - ll), 0.0)
        df = saturated_params - free
        baseline_chi = max(2 * (saturated_ll - baseline_ll), 0.0)
        baseline_df = saturated_params - baseline_params
        cfi = 1 - max(chi_square - df, 0.0) / max(baseline_chi - baseline_df, chi_square - df, 1e-12)
        tli = ((baseline_chi / baseline_df) - (chi_square / df)) / ((baseline_chi / baseline_df) - 1) if df > 0 else None
        rmsea = math.sqrt(max(chi_square - df, 0.0) / (df * (n - 1))) if df > 0 else None
        fit = FitIndices(
            chi_square=chi_square, df=df,
            p_value=float(_chi2.sf(chi_square, df)) if df > 0 else None,
            cfi=float(cfi), tli=float(tli) if tli is not None else None,
            rmsea=rmsea,
            rmsea_ci90=_rmsea_ci(chi_square, df, n) if df > 0 else None,
            srmr=_srmr_saturated(saturated_mu, saturated_sigma, mu, sigma),
            aic=aic, bic=bic, log_likelihood=ll, free_parameters=free,
            baseline_chi_square=baseline_chi, baseline_df=baseline_df,
            unavailable_reason=None,
        )

    # Posterior factor scores: eta | y_obs.
    scores = []
    for rows_idx, cols in patterns:
        lam_o = lam[cols]
        sigma_o = sigma[np.ix_(cols, cols)]
        # Woodbury form: also valid when a single-indicator residual is 0.
        gain = phi @ lam_o.T @ np.linalg.inv(sigma_o)
        post_var = phi - gain @ lam_o @ phi
        weights = gain
        centred = data[np.ix_(rows_idx, cols)] - nu[cols]
        post_mean = centred @ weights.T
        for offset, row_idx in enumerate(rows_idx):
            while len(scores) <= row_idx:
                scores.append(None)
            scores[row_idx] = {
                factor: (float(post_mean[offset, q]), float(math.sqrt(max(post_var[q, q], 0.0))))
                for q, factor in enumerate(spec.factors)
            }
    for i in range(n):
        if i >= len(scores) or scores[i] is None:
            while len(scores) <= i:
                scores.append(None)
            scores[i] = {factor: (0.0, 1.0) for factor in spec.factors}

    evidence = missing_mechanism_evidence(data, spec.indicators)
    rejects_mcar = any(t["p"] < 0.05 for t in evidence.values())
    if missing_mechanism == "MCAR" and rejects_mcar:
        basis = ("declared MCAR, but missingness is associated with observed "
                 "values (see evidence); declaration contradicted by the data")
    elif missing_mechanism == "MCAR":
        basis = "declared MCAR; no association with observed values detected"
    else:
        basis = (
            f"declared {missing_mechanism}; MCAR "
            + ("rejected by association with observed values" if rejects_mcar
               else "not rejected")
            + "; MAR vs. MNAR is not distinguishable from the data alone"
        )

    return FactorFit(
        factors=spec.factors,
        indicators=spec.indicators,
        coefficients=tuple(coefficients),
        factor_correlations={
            f"{spec.factors[a]}|{spec.factors[b]}": float(phi[a, b])
            for a in range(len(spec.factors)) for b in range(a + 1, len(spec.factors))
        },
        fit=fit,
        n=n,
        missing_mechanism=missing_mechanism,
        missing_mechanism_basis=basis,
        identification=(
            "std.lv: factor variances fixed to 1, factor means fixed to 0, "
            "all loadings free"
            + ("; single-indicator factors have loading fixed to 1 and "
               f"residual variance fixed to {spec.single_residual:g}"
               if spec.single else "")
        ),
        estimator=ESTIMATOR,
        software=f"Python {platform.python_version()}, SciPy {_scipy_version}, NumPy {np.__version__}",
        converged=converged,
        observation_log_likelihoods=tuple(float(v) for v in row_ll),
        factor_scores=tuple(scores),
        residual_correlations=_residual_correlations(data, sigma, spec.indicators),
        observation_scores=tuple(
            tuple(float(v) for v in row)
            for row in _observation_scores(spec, theta, data, patterns)),
        information=tuple(
            tuple(float(v) for v in row)
            for row in _score_and_information(spec, theta, data, patterns)[2]),
    )


def _srmr(data: np.ndarray, sigma: np.ndarray) -> float | None:
    p = data.shape[1]
    implied_sd = np.sqrt(np.diag(sigma))
    terms = []
    for a in range(p):
        for b in range(a + 1):
            both = ~np.isnan(data[:, a]) & ~np.isnan(data[:, b])
            if both.sum() < 3:
                continue
            if np.var(data[both, a], ddof=1) <= 0 or (
                    a != b and np.var(data[both, b], ddof=1) <= 0):
                continue
            if a == b:
                residual = (np.var(data[both, a], ddof=1) - sigma[a, a]) / sigma[a, a]
            else:
                observed_cov = np.cov(data[both, a], data[both, b], ddof=1)[0, 1]
                observed_corr = observed_cov / math.sqrt(
                    np.var(data[both, a], ddof=1) * np.var(data[both, b], ddof=1))
                implied_corr = sigma[a, b] / (implied_sd[a] * implied_sd[b])
                residual = observed_corr - implied_corr
            terms.append(residual ** 2)
    if not terms:
        return None
    return float(math.sqrt(sum(terms) / len(terms)))


def _residual_correlations(data, sigma, indicators) -> dict[str, float]:
    p = data.shape[1]
    implied_sd = np.sqrt(np.diag(sigma))
    out = {}
    for a in range(p):
        for b in range(a + 1, p):
            both = ~np.isnan(data[:, a]) & ~np.isnan(data[:, b])
            if both.sum() < 3:
                continue
            observed_corr = np.corrcoef(data[both, a], data[both, b])[0, 1]
            implied_corr = sigma[a, b] / (implied_sd[a] * implied_sd[b])
            out[f"{indicators[a]}|{indicators[b]}"] = float(observed_corr - implied_corr)
    return out


@dataclass(frozen=True)
class ModelComparison:
    nested: bool
    distinguishability_statistic: float | None
    distinguishability_p: float | None
    vuong_z: float | None
    vuong_p: float | None
    aic_difference: float
    aic_difference_ci95: tuple[float, float]
    bic_difference: float
    bic_difference_ci95: tuple[float, float]
    lrt_statistic: float | None
    lrt_df: int | None
    lrt_p: float | None
    verdict: str

    def as_dict(self) -> dict:
        return {
            "nested": self.nested,
            "distinguishability_statistic": self.distinguishability_statistic,
            "distinguishability_p": self.distinguishability_p,
            "vuong_z": self.vuong_z,
            "vuong_p": self.vuong_p,
            "aic_difference": self.aic_difference,
            "aic_difference_ci95": list(self.aic_difference_ci95),
            "bic_difference": self.bic_difference,
            "bic_difference_ci95": list(self.bic_difference_ci95),
            "lrt_statistic": self.lrt_statistic,
            "lrt_df": self.lrt_df,
            "lrt_p": self.lrt_p,
            "verdict": self.verdict,
        }


def _imhof_sf(x: float, weights: np.ndarray) -> float:
    """P(sum_i w_i * chi2_1 > x) by Imhof's (1961) numerical inversion."""
    weights = np.asarray([w for w in weights if abs(w) > 1e-12], float)
    if len(weights) == 0:
        return 1.0 if x <= 0 else 0.0

    def integrand(u: float) -> float:
        theta = 0.5 * float(np.sum(np.arctan(2 * weights * u))) - x * u
        rho = float(np.prod((1 + 4 * weights ** 2 * u ** 2) ** 0.25))
        return math.sin(theta) / (u * rho) if u != 0 else 0.0

    from scipy.integrate import quad

    value, _ = quad(integrand, 0, np.inf, limit=1000, epsabs=1e-13, epsrel=1e-10)
    return float(min(max(0.5 + value / math.pi, 0.0), 1.0))


def _variance_test_p(fit_a: FactorFit, fit_b: FactorFit, n: int, omega2: float):
    """Vuong distinguishability p-value, Merkle et al. (2016) / nonnest2.

    Weights are eigenvalues of the block matrix built from each model's
    information (A) and score outer products (B and cross-B); the statistic
    n * omega2 is compared with sum(lambda_i^2 * chi2_1) by Imhof inversion.
    """
    if not fit_a.observation_scores or not fit_b.observation_scores:
        return None
    sc_a = np.asarray(fit_a.observation_scores, float)
    sc_b = np.asarray(fit_b.observation_scores, float)
    a_mat = np.asarray(fit_a.information, float) / n
    b_mat = np.asarray(fit_b.information, float) / n
    big_b_a = sc_a.T @ sc_a / n
    big_b_b = sc_b.T @ sc_b / n
    cross = sc_a.T @ sc_b / n
    try:
        inv_a = np.linalg.inv(a_mat)
        inv_b = np.linalg.inv(b_mat)
    except np.linalg.LinAlgError:
        return None
    w = np.block([
        [-big_b_a @ inv_a, -cross @ inv_b],
        [cross.T @ inv_a, big_b_b @ inv_b],
    ])
    lamstar = np.linalg.eigvals(w).real
    return _imhof_sf(n * omega2, lamstar ** 2)


def compare_models(fit_a: FactorFit, fit_b: FactorFit, *, nested: bool = False) -> ModelComparison:
    """Vuong comparison of two fits on the same rows (nonnest2 arithmetic).

    Differences are A minus B, so a negative AIC difference favours A.
    For nested models the likelihood-ratio test is also reported; the caller
    states nesting because it is a property of the specifications, not of
    the fitted values.
    """
    ll_a = np.asarray(fit_a.observation_log_likelihoods, float)
    ll_b = np.asarray(fit_b.observation_log_likelihoods, float)
    if ll_a.shape != ll_b.shape:
        raise FactorModelError("comparison_requires_same_rows")
    n = len(ll_a)
    m = ll_a - ll_b
    k_a, k_b = fit_a.fit.free_parameters, fit_b.fit.free_parameters
    # Distinguishability: variance of m_i against its null distribution.
    # Vuong (1989) / Merkle et al. (2016): n * var(m) is asymptotically a
    # weighted sum of chi-squares; nonnest2 reports the variance test with
    # the conservative reference used here when weights are unavailable.
    omega2 = float((n - 1) / n * np.var(m, ddof=1)) if n > 1 else 0.0
    if omega2 <= 0:
        distinguishability = None
        distinguishability_p = None
        vuong_z = None
        vuong_p = None
    else:
        distinguishability = omega2
        distinguishability_p = _variance_test_p(fit_a, fit_b, n, omega2)
        vuong_z = float(m.sum() / (math.sqrt(n) * math.sqrt(omega2)))
        vuong_p = float(2 * _norm.sf(abs(vuong_z)))
    se_sum = math.sqrt(n * omega2) if omega2 > 0 else 0.0
    aic_diff = fit_a.fit.aic - fit_b.fit.aic
    bic_diff = fit_a.fit.bic - fit_b.fit.bic
    half = 1.96 * 2 * se_sum
    lrt = lrt_df = lrt_p = None
    if nested:
        lrt = float(2 * abs(fit_a.fit.log_likelihood - fit_b.fit.log_likelihood))
        lrt_df = int(abs(k_a - k_b))
        lrt_p = float(_chi2.sf(lrt, lrt_df)) if lrt_df > 0 else None
    if vuong_p is None:
        verdict = "models are indistinguishable: per-observation log-likelihoods do not vary"
    elif distinguishability_p is not None and distinguishability_p > 0.05:
        verdict = "models are not distinguishable on these data; the Vuong test does not apply"
    elif vuong_p < 0.05:
        verdict = "model A fits better" if vuong_z > 0 else "model B fits better"
    else:
        verdict = "distinguishable, but neither model fits significantly better"
    return ModelComparison(
        nested=nested,
        distinguishability_statistic=distinguishability,
        distinguishability_p=distinguishability_p,
        vuong_z=vuong_z,
        vuong_p=vuong_p,
        aic_difference=float(aic_diff),
        aic_difference_ci95=(float(aic_diff - half), float(aic_diff + half)),
        bic_difference=float(bic_diff),
        bic_difference_ci95=(float(bic_diff - half), float(bic_diff + half)),
        lrt_statistic=lrt,
        lrt_df=lrt_df,
        lrt_p=lrt_p,
        verdict=verdict,
    )


def _apa_number(value: float | None, digits: int = 2, *, leading_zero: bool = True) -> str:
    if value is None:
        return "—"
    text = f"{value:.{digits}f}"
    if not leading_zero and text.startswith("0."):
        text = text[1:]
    elif not leading_zero and text.startswith("-0."):
        text = "-" + text[2:]
    return text


def apa_table(fit: FactorFit, *, table_number: int = 1, title: str | None = None) -> str:
    """APA-style table of loadings with a fit-index note (Markdown)."""
    lines = [
        f"Table {table_number}",
        "",
        f"*{title or 'Confirmatory Factor Model Estimates'}*",
        "",
        "| Indicator | Factor | *B* | *SE* | β | Intercept | Residual variance | *n* observed |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for c in fit.coefficients:
        lines.append(
            f"| {c.indicator} | {c.factor} | {_apa_number(c.loading)} | "
            f"{_apa_number(c.loading_se)} | {_apa_number(c.standardized_loading, leading_zero=False)} | "
            f"{_apa_number(c.intercept)} | {_apa_number(c.residual_variance)} | {c.observed} |"
        )
    f = fit.fit
    if f.chi_square is not None:
        rmsea_ci = (
            f" [{_apa_number(f.rmsea_ci90[0], 3, leading_zero=False)}, "
            f"{_apa_number(f.rmsea_ci90[1], 3, leading_zero=False)}]"
            if f.rmsea_ci90 else ""
        )
        fit_text = (
            f"χ²({f.df}, *N* = {fit.n}) = {_apa_number(f.chi_square)}, "
            f"*p* = {_apa_number(f.p_value, 3, leading_zero=False)}, "
            f"CFI = {_apa_number(f.cfi, 3, leading_zero=False)}, "
            f"TLI = {_apa_number(f.tli, 3, leading_zero=False)}, "
            f"RMSEA = {_apa_number(f.rmsea, 3, leading_zero=False)}{rmsea_ci}, "
            f"SRMR = {_apa_number(f.srmr, 3, leading_zero=False)}, "
            f"AIC = {_apa_number(f.aic, 1)}, BIC = {_apa_number(f.bic, 1)}."
        )
    else:
        fit_text = (
            f"Chi-square-based indices unavailable: {f.unavailable_reason}. "
            f"SRMR = {_apa_number(f.srmr, 3, leading_zero=False)}, "
            f"AIC = {_apa_number(f.aic, 1)}, BIC = {_apa_number(f.bic, 1)}."
        )
    lines += [
        "",
        f"*Note.* {fit_text} Estimator: {fit.estimator}. "
        f"Identification: {fit.identification}. "
        f"Missing data: {fit.missing_mechanism} ({fit.missing_mechanism_basis}). "
        f"Software: {fit.software}.",
    ]
    fixed = [c for c in fit.coefficients if c.fixed]
    for c in fixed:
        lines.append(f"{c.indicator}: {c.fixed}.")
    return "\n".join(lines)


def apa_comparison_text(comparison: ModelComparison, *, name_a: str, name_b: str) -> str:
    """APA-style sentence reporting a model comparison."""
    parts = []
    if comparison.lrt_statistic is not None:
        parts.append(
            f"the likelihood-ratio test gave χ²({comparison.lrt_df}) = "
            f"{_apa_number(comparison.lrt_statistic)}, "
            f"*p* = {_apa_number(comparison.lrt_p, 3, leading_zero=False)}"
        )
    if comparison.vuong_z is not None:
        parts.append(
            f"the Vuong test gave *z* = {_apa_number(comparison.vuong_z)}, "
            f"*p* = {_apa_number(comparison.vuong_p, 3, leading_zero=False)}"
        )
    parts.append(
        f"ΔAIC ({name_a} − {name_b}) = {_apa_number(comparison.aic_difference, 1)}, "
        f"95% CI [{_apa_number(comparison.aic_difference_ci95[0], 1)}, "
        f"{_apa_number(comparison.aic_difference_ci95[1], 1)}]; "
        f"ΔBIC = {_apa_number(comparison.bic_difference, 1)}, "
        f"95% CI [{_apa_number(comparison.bic_difference_ci95[0], 1)}, "
        f"{_apa_number(comparison.bic_difference_ci95[1], 1)}]"
    )
    return (
        f"Comparing {name_a} with {name_b}, " + "; ".join(parts)
        + f". Verdict: {comparison.verdict}."
    )


SHADOW_FILENAME = "factor-model-shadow.jsonl"


def shadow_record(
    rows: Sequence[Mapping[str, object]],
    labels: Sequence[str],
    models: Mapping[str, object],
    *,
    missing_mechanism: str = "MAR",
) -> dict:
    """Fit each candidate model, compare them, and build a shadow record.

    A model value is either a plain factor -> indicators mapping or a dict
    with ``model`` plus optional ``cross_loadings`` and
    ``fixed_correlations`` (the CTC(M-1) method factor enters that way).

    Evidence only: the record is appended beside the operating rules and is
    never passed to allocation or tier floors.
    """
    fits = {}
    for name, spec in models.items():
        if isinstance(spec, Mapping) and "model" in spec:
            fits[name] = fit_factor_model(
                rows, spec["model"], missing_mechanism=missing_mechanism,
                cross_loadings=spec.get("cross_loadings"),
                fixed_correlations=spec.get("fixed_correlations"))
        else:
            fits[name] = fit_factor_model(
                rows, spec, missing_mechanism=missing_mechanism)
    names = list(fits)
    comparisons = {}
    for i, name_a in enumerate(names):
        for name_b in names[i + 1:]:
            comparisons[f"{name_a} vs {name_b}"] = compare_models(
                fits[name_a], fits[name_b]).as_dict()
    primary = fits[names[0]]
    return {
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "kind": "factor_model_shadow",
        "rows": len(rows),
        "input_sha256": hashlib.sha256(
            json.dumps([dict(r) for r in rows], sort_keys=True, default=str).encode()
        ).hexdigest(),
        "models": {name: fit.as_dict() for name, fit in fits.items()},
        "comparisons": comparisons,
        "factor_scores": {
            label: {
                factor: {"eta": mean, "eta_sd": sd}
                for factor, (mean, sd) in primary.factor_scores[i].items()
            }
            for i, label in enumerate(labels)
        },
        "apa_tables": {
            name: apa_table(fit, table_number=i + 1, title=f"Model {name}")
            for i, (name, fit) in enumerate(fits.items())
        },
    }


def append_shadow_record(home: Path, record: dict) -> dict:
    path = Path(home) / SHADOW_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"recorded": 1, "path": str(path), "rows": record.get("rows")}


@dataclass(frozen=True)
class CtcM1Spec:
    """Eid (2000) CTC(M-1) specification and its identification verdict.

    Traits are the constructs.  A method is a measurement procedure, not
    necessarily an explicit reporting source: task format, item wording,
    response scale, scoring rule, harness, and reporter can each define the
    procedure bundle whose shared deviation from the reference procedure is
    the method factor (Eid, 2000; Saris & Gallhofer, 2014).  One method is
    the reference (comparison standard): its indicators define the trait
    factors, and each remaining method gets one method factor indicated by
    that method's indicators across traits, uncorrelated with the trait
    factors.  With a single method in the input there are M-1 = 0 method
    factors and method specificity is not identified; that is a property of
    the input assembled, not of the benchmark structure, which carries other
    benchmark tasks and external boards beside the reference indicators.
    Identification needs the trait-by-method cells to cross: at least three
    traits with two methods (or two traits with three methods), and rows in
    which both methods are observed, or the method covariance is never
    observed and identification rests on a population-equivalence assumption
    instead of the data.
    """

    reference_method: str
    traits: tuple[str, ...]
    methods: tuple[str, ...]
    model: dict
    cross_loadings: dict
    fixed_correlations: dict
    identified: bool
    identification_note: str


def ctc_m1_spec(
    indicators: Mapping[str, tuple[str, str]],
    *,
    reference_method: str,
) -> CtcM1Spec:
    """Build a CTC(M-1) specification from indicator -> (trait, method).

    Indicator names are the caller's column names.  The returned model,
    cross_loadings, and fixed_correlations pass straight to fit_factor_model.
    """
    traits = tuple(dict.fromkeys(trait for trait, _ in indicators.values()))
    methods = tuple(dict.fromkeys(method for _, method in indicators.values()))
    if reference_method not in methods:
        raise FactorModelError(f"reference_method_absent:{reference_method}")
    model: dict[str, list[str]] = {trait: [] for trait in traits}
    method_factors = {
        method: f"method:{method}" for method in methods if method != reference_method
    }
    for factor in method_factors.values():
        model[factor] = []
    cross: dict[str, list[str]] = {}
    for name, (trait, method) in indicators.items():
        model[trait].append(name)
        if method != reference_method:
            # The method factor is indicated by this method's indicators;
            # list the first on the factor itself is wrong, so every
            # non-reference indicator cross-loads and the factor's own
            # indicator list stays the cross-loaded set.
            cross.setdefault(name, []).append(method_factors[method])
            model[method_factors[method]].append(name)
    # An indicator may sit in exactly one primary list in fit_factor_model;
    # method-factor membership is expressed only through cross-loadings, so
    # remove the duplicates from the primary lists and keep one placeholder
    # removed entirely: a factor with no primary indicator is declared by
    # its cross-loadings alone.
    for method, factor in method_factors.items():
        model[factor] = []
    model = {factor: names for factor, names in model.items() if names or factor in method_factors.values()}
    fixed = {}
    for trait in traits:
        for factor in method_factors.values():
            fixed[(trait, factor)] = 0.0
    # Identification verdict.
    per_trait_methods = {
        trait: {method for t, method in indicators.values() if t == trait}
        for trait in traits
    }
    per_method_traits = {
        method: {trait for trait, m in indicators.values() if m == method}
        for method in methods
    }
    if len(methods) < 2:
        identified = False
        note = (
            "single method in the input: M-1 = 0 method factors; trait "
            "variance and method specificity are not separately identified. "
            "Assemble a second method (another benchmark task, an external "
            "board, a different harness or reporter) for at least three "
            "traits before estimating method factors."
        )
    elif any(len(per_method_traits[m]) < 2 for m in methods if m != reference_method):
        identified = False
        note = (
            "a non-reference method is indicated by fewer than two traits; its "
            "method factor variance is not separated from residual variance. "
            "Add that method for at least one more trait."
        )
    elif any(len(per_trait_methods[t]) < 2 for t in traits):
        identified = False
        note = (
            "a trait is measured by the reference method only; its consistency "
            "and method-specificity coefficients are undefined for other methods."
        )
    elif _ctc_degrees_of_freedom(indicators, traits, reference_method) < 0:
        identified = False
        note = (
            "parameter count exceeds the saturated model: with two traits and "
            "two methods the CTC(M-1) model has negative degrees of freedom. "
            "Add a third trait measured by both methods."
        )
    else:
        identified = True
        note = (
            f"reference method {reference_method}; {len(methods) - 1} method "
            "factor(s), each indicated across traits and uncorrelated with "
            "trait factors (Eid, 2000)."
        )
    return CtcM1Spec(
        reference_method=reference_method,
        traits=traits,
        methods=methods,
        model=model,
        cross_loadings=cross,
        fixed_correlations=fixed,
        identified=identified,
        identification_note=note,
    )


def _ctc_degrees_of_freedom(indicators, traits, reference_method) -> int:
    p = len(indicators)
    saturated = p + p * (p + 1) // 2
    non_reference = sum(1 for _, m in indicators.values() if m != reference_method)
    # loadings + cross-loadings + intercepts + residuals + trait correlations
    free = p + non_reference + p + p + len(traits) * (len(traits) - 1) // 2
    return saturated - free


def _srmr_saturated(sat_mu, sat_sigma, mu, sigma) -> float:
    """SRMR against the saturated FIML moments, lavaan definition.

    Standardized covariance residuals over the lower triangle plus
    standardized mean residuals, averaged over p(p+1)/2 + p terms.
    """
    p = len(mu)
    terms = []
    for a in range(p):
        for b in range(a + 1):
            terms.append(((sat_sigma[a, b] - sigma[a, b])
                          / math.sqrt(sat_sigma[a, a] * sat_sigma[b, b])) ** 2)
    for a in range(p):
        terms.append(((sat_mu[a] - mu[a]) / math.sqrt(sat_sigma[a, a])) ** 2)
    return float(math.sqrt(sum(terms) / len(terms)))
