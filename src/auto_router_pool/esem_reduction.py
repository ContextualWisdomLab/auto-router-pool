"""Exploratory ESEM with sequential covariance-driven indicator reduction.

Shadow evidence only.  Nothing here decides routing, tier floors, or
allocation.

The procedure that produced the 2026-12-31 solution, made explicit:

1. Scores are midrank percentile normal scores within each indicator.
2. While indicator pairs exist that were never co-observed, remove the
   indicator in the most such pairs (ties: fewest observations).  A
   never-co-observed pair leaves the saturated covariance unidentified,
   so no chi-square family fit index exists until they are gone.
3. Then, while the saturated unstructured mean/covariance FIML does not
   converge to an interior solution, remove the indicator with the
   smallest mean pairwise co-observation count (ties: fewest
   observations).  Convergence means three starts agree on the
   log-likelihood, the maximum gradient is below 1e-3, and the minimum
   eigenvalue is above 1e-6, i.e. off the zero boundary.
4. Fit exploratory factor models with q = 1..6 factors by regularised
   MAP FIML (uniform loading prior precision 0.1, residual-variance
   inverse-gamma a=2, b=0.1), orthogonal estimation with triangular
   identification, then Geomin oblique rotation (eps=0.01).
5. A solution whose largest absolute standardised coefficient is at
   least 1 is improper: it is neither adopted nor interpreted and is
   excluded from information-criterion optimum selection.
6. RMSEA/CFI/TLI are computed against the saturated ML log-likelihood
   and the independence baseline at the MAP point.  They are reference
   values only: MAP is not ML, and rows may be clustered.

On the 2026-12-31 cache (216 rows, 81 model clusters) this removed
5 indicators to clear 53 never-co-observed pairs (32 -> 27), then 11
more until the saturated model converged at 16 indicators, where the
admissible optimum was q=3 (RMSEA .129, CFI .936, TLI .898).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2 as _chi2
from scipy.stats import norm as _norm

from .factor_model import FactorModelError, _patterns, _rmsea_ci, _row_log_likelihoods

LOADING_PRIOR_PRECISION = 0.1
RESIDUAL_IG_A = 2.0
RESIDUAL_IG_B = 0.1
GEOMIN_EPS = 0.01


def rank_normal_scores(rows: Sequence[Mapping[str, object]],
                       indicators: Sequence[str]) -> np.ndarray:
    """Midrank percentile normal score of each observed value, per indicator."""
    data = np.full((len(rows), len(indicators)), np.nan)
    for j, name in enumerate(indicators):
        values = np.array([float(r[name]) if r.get(name) is not None else np.nan
                           for r in rows], dtype=float)
        seen = ~np.isnan(values)
        if seen.sum() < 2:
            raise FactorModelError(f"indicator_needs_two_observations:{name}")
        order = np.argsort(values[seen], kind="stable")
        ranks = np.empty(seen.sum(), dtype=float)
        sorted_values = values[seen][order]
        i = 0
        while i < len(sorted_values):  # midranks for ties
            k = i
            while k + 1 < len(sorted_values) and sorted_values[k + 1] == sorted_values[i]:
                k += 1
            ranks[order[i:k + 1]] = 0.5 * (i + k) + 1.0
            i = k + 1
        data[seen, j] = _norm.ppf(ranks / (seen.sum() + 1.0))
    return data


def pair_counts(data: np.ndarray) -> np.ndarray:
    observed = (~np.isnan(data)).astype(float)
    return observed.T @ observed


def _never_pairs(counts: np.ndarray) -> int:
    p = counts.shape[0]
    return int(sum(1 for a in range(p) for b in range(a + 1, p)
                   if counts[a, b] == 0))


@dataclass(frozen=True)
class SaturatedFit:
    log_likelihood: float
    free_parameters: int
    converged: bool
    max_gradient: float
    min_eigenvalue: float
    condition_number: float
    start_log_likelihoods: tuple[float, ...]
    mu: tuple[float, ...] = field(repr=False)
    sigma: tuple[tuple[float, ...], ...] = field(repr=False)


def saturated_fit(data: np.ndarray, *, starts: int = 3) -> SaturatedFit:
    """Unstructured mean/covariance FIML from several starts.

    Parameterised by mu and the Cholesky factor of Sigma (log diagonal),
    so Sigma stays positive definite and a boundary solution shows up as
    a minimum eigenvalue collapsing toward zero rather than a crash.
    """
    p = data.shape[1]
    patterns = _patterns(data)
    counts = pair_counts(data)
    if _never_pairs(counts):
        return SaturatedFit(-math.inf, p + p * (p + 1) // 2, False,
                            math.inf, 0.0, math.inf, (), (), ())
    mu0 = np.nanmean(data, axis=0)
    var0 = np.maximum(np.nanvar(data, axis=0), 1e-6)
    # Pairwise covariance, shrunk toward its diagonal, as one start.
    pairwise = np.diag(var0)
    for a in range(p):
        for b in range(a + 1, p):
            both = ~np.isnan(data[:, a]) & ~np.isnan(data[:, b])
            if both.sum() > 2:
                pairwise[a, b] = pairwise[b, a] = np.cov(
                    data[both, a], data[both, b], ddof=1)[0, 1]
    starts_sigma = [np.diag(var0),
                    0.5 * pairwise + 0.5 * np.diag(np.diag(pairwise)),
                    np.eye(p)]
    tril = np.tril_indices(p)

    def unpack(theta):
        mu = theta[:p]
        chol = np.zeros((p, p))
        chol[tril] = theta[p:]
        chol[np.diag_indices(p)] = np.exp(np.diag(chol))
        return mu, chol @ chol.T

    def nll(theta):
        mu, sigma = unpack(theta)
        total = float(_row_log_likelihoods(data, mu, sigma, patterns).sum())
        if not math.isfinite(total):
            return 1e100, np.zeros_like(theta)
        # Analytic gradient: d ll/d mu and d ll/d Sigma per missingness
        # pattern, chained through Sigma = L L' (log diagonal).
        g_mu = np.zeros(p)
        g_sigma = np.zeros((p, p))
        for rows_idx, cols in patterns:
            resid = data[np.ix_(rows_idx, cols)] - mu[cols]
            inv = np.linalg.inv(sigma[np.ix_(cols, cols)])
            g_mu[cols] += resid.sum(axis=0) @ inv.T
            g_sigma[np.ix_(cols, cols)] += 0.5 * (
                inv @ (resid.T @ resid) @ inv - len(rows_idx) * inv)
        chol = np.zeros((p, p))
        chol[tril] = theta[p:]
        chol[np.diag_indices(p)] = np.exp(np.diag(chol))
        g_chol = 2.0 * g_sigma @ chol
        g_theta_chol = g_chol[tril].copy()
        diag_pos = np.where(tril[0] == tril[1])[0]
        g_theta_chol[diag_pos] *= np.diag(chol)
        return -total, -np.concatenate([g_mu, g_theta_chol])

    # EM for the unstructured mean/covariance (monotone, and fast enough
    # to run at every reduction stage), from each start in turn.
    def em(mu, sigma):
        n = data.shape[0]
        previous = -math.inf
        for _ in range(100):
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
                        sigma[np.ix_(missing, missing)]
                        - gain @ sigma[np.ix_(cols, missing)])
                sum_x += filled.sum(axis=0)
                sum_xx += filled.T @ filled + len(rows_idx) * conditional_cov
            mu = sum_x / n
            sigma = sum_xx / n - np.outer(mu, mu)
            sigma = 0.5 * (sigma + sigma.T)
            eigval, eigvec = np.linalg.eigh(sigma)
            sigma = eigvec @ np.diag(np.maximum(eigval, 1e-12)) @ eigvec.T
            if eigval[0] < 1e-8 and 0 <= ll - previous < 1e-4:
                # Crawling along the zero boundary: the verdict is
                # already non-convergence, further EM only burns time.
                break
        ll = float(_row_log_likelihoods(data, mu, sigma, patterns).sum())
        return mu, sigma, ll

    fitted = []
    for sigma0 in starts_sigma[:starts]:
        sigma0 = 0.5 * (sigma0 + sigma0.T)
        eigval, eigvec = np.linalg.eigh(sigma0)
        sigma0 = eigvec @ np.diag(np.maximum(eigval, 1e-6)) @ eigvec.T
        fitted.append(em(mu0.copy(), sigma0))
    mu, sigma, best_ll = max(fitted, key=lambda item: item[2])
    # Gradient at the optimum, in mu/Cholesky coordinates, via nll.
    chol = np.linalg.cholesky(sigma + 1e-12 * np.eye(p))
    theta = np.concatenate([mu, chol[tril]])
    theta[p:][np.where(tril[0] == tril[1])[0]] = np.log(np.diag(chol))
    grad = nll(theta)[1]
    eigenvalues = np.linalg.eigvalsh(sigma)
    lls = tuple(float(item[2]) for item in fitted)
    converged = (max(lls) - min(lls) < 1e-4
                 and float(np.max(np.abs(grad))) < 1e-3
                 and float(eigenvalues[0]) > 1e-6)
    return SaturatedFit(
        log_likelihood=float(best_ll),
        free_parameters=p + p * (p + 1) // 2,
        converged=bool(converged),
        max_gradient=float(np.max(np.abs(grad))),
        min_eigenvalue=float(eigenvalues[0]),
        condition_number=float(eigenvalues[-1] / eigenvalues[0])
        if eigenvalues[0] > 0 else math.inf,
        start_log_likelihoods=lls,
        mu=tuple(float(v) for v in mu),
        sigma=tuple(tuple(float(v) for v in row) for row in sigma),
    )


@dataclass(frozen=True)
class ReductionStage:
    stage: int
    indicators: tuple[str, ...]
    never_pairs: int
    total_pairs: int
    saturated: SaturatedFit
    removed_next: str | None
    removed_mean_pair_n: float | None
    removed_n_observed: int | None
    phase: str  # "never_co_observed" | "saturated_convergence" | "done"


def reduce_indicators(data: np.ndarray, indicators: Sequence[str], *,
                      min_indicators: int = 4) -> tuple[np.ndarray, tuple[str, ...], tuple[ReductionStage, ...]]:
    """Remove the worst-covariance indicator one at a time until the
    saturated model is identified and converges interior.

    Phase 1 clears never-co-observed pairs; phase 2 shrinks until the
    saturated FIML converges.  Every stage is recorded, including the
    final one, so the iteration itself is the evidence.
    """
    names = list(indicators)
    current = data.copy()
    stages: list[ReductionStage] = []
    stage = 0
    while True:
        counts = pair_counts(current)
        never = _never_pairs(counts)
        saturated = saturated_fit(current)
        p = len(names)
        if never == 0 and saturated.converged:
            stages.append(ReductionStage(stage, tuple(names), never,
                                         p * (p - 1) // 2, saturated,
                                         None, None, None, "done"))
            return current, tuple(names), tuple(stages)
        if p <= min_indicators:
            stages.append(ReductionStage(stage, tuple(names), never,
                                         p * (p - 1) // 2, saturated,
                                         None, None, None, "done"))
            return current, tuple(names), tuple(stages)
        n_observed = np.diag(counts)
        mean_pair = np.array([
            (counts[j].sum() - counts[j, j]) / max(p - 1, 1)
            for j in range(p)])
        if never > 0:
            never_per = np.array([
                sum(1 for b in range(p) if b != j and counts[j, b] == 0)
                for j in range(p)])
            # Most never-co-observed pairs, then fewest observations.
            drop = int(np.lexsort((n_observed, -never_per))[0])
            phase = "never_co_observed"
        else:
            # Smallest mean pairwise co-observation, then fewest observed.
            drop = int(np.lexsort((n_observed, mean_pair))[0])
            phase = "saturated_convergence"
        stages.append(ReductionStage(
            stage, tuple(names), never, p * (p - 1) // 2, saturated,
            names[drop], float(mean_pair[drop]), int(n_observed[drop]), phase))
        current = np.delete(current, drop, axis=1)
        del names[drop]
        stage += 1


def _geomin_rotate(lam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Geomin oblique rotation; pattern = Lambda T^-1, Phi = T T' with
    unit diagonal.  Criterion: sum_i prod_k (p_ik^2 + eps)^(1/q)."""
    p, q = lam.shape
    if q == 1:
        sign = 1.0 if lam.sum() >= 0 else -1.0
        return lam * sign, np.ones((1, 1))

    def pattern(flat):
        t = flat.reshape(q, q)
        norms = np.linalg.norm(t, axis=1, keepdims=True)
        if np.any(norms == 0):
            return None, None
        t = t / norms
        try:
            return lam @ np.linalg.inv(t), t
        except np.linalg.LinAlgError:
            return None, None

    def criterion(flat):
        pat, _ = pattern(flat)
        if pat is None or not np.all(np.isfinite(pat)):
            return 1e100
        return float(np.sum(np.prod(pat ** 2 + GEOMIN_EPS, axis=1) ** (1.0 / q)))

    rng = np.random.default_rng(20261231)
    starts = [np.eye(q)] + [np.eye(q) + 0.5 * rng.normal(size=(q, q))
                            for _ in range(8)]
    best = None
    for start in starts:
        result = minimize(criterion, start.ravel(), method="BFGS",
                          options={"maxiter": 1000, "gtol": 1e-10})
        if best is None or result.fun < best.fun:
            best = result
    pat, t = pattern(best.x)
    if pat is None:
        raise FactorModelError("geomin_rotation_failed")
    phi = t @ t.T
    for k in range(q):  # reflect so each factor's loadings sum positive
        if pat[:, k].sum() < 0:
            pat[:, k] *= -1
            phi[k, :] *= -1
            phi[:, k] *= -1
    return pat, phi


@dataclass(frozen=True)
class EsemSolution:
    n_factors: int
    indicators: tuple[str, ...]
    pattern_standardized: tuple[tuple[float, ...], ...]
    factor_correlations: tuple[tuple[float, ...], ...]
    communality: tuple[float, ...]
    uniqueness: tuple[float, ...]
    log_likelihood: float
    free_parameters: int
    aic: float
    bic_rows: float
    bic_clusters: float | None
    srmr: float | None
    chi_square: float | None
    df: int | None
    rmsea: float | None
    rmsea_ci90: tuple[float, float] | None
    cfi: float | None
    tli: float | None
    max_abs_standardized: float
    admissible: bool
    converged: bool


def fit_esem_efa(data: np.ndarray, indicators: Sequence[str], n_factors: int,
                 *, clusters: Sequence[object] | None = None,
                 saturated: SaturatedFit | None = None) -> EsemSolution:
    """Regularised MAP exploratory ESEM at one factor count."""
    p, q, n = data.shape[1], n_factors, data.shape[0]
    if q < 1 or p <= q:
        raise FactorModelError(f"esem_efa_bad_shape:p={p},q={q}")
    patterns = _patterns(data)
    free = [(j, k) for j in range(p) for k in range(q) if not (j < q and k > j)]
    n_free = len(free) + 2 * p

    def unpack(theta):
        lam = np.zeros((p, q))
        for idx, (j, k) in enumerate(free):
            lam[j, k] = theta[idx]
        nu = theta[len(free):len(free) + p]
        psi = np.exp(theta[len(free) + p:])
        return lam, nu, psi

    def objective(theta):
        lam, nu, psi = unpack(theta)
        sigma = lam @ lam.T + np.diag(psi)
        ll = float(_row_log_likelihoods(data, nu, sigma, patterns).sum())
        if not math.isfinite(ll):
            return 1e100, np.zeros_like(theta)
        penalty = (0.5 * LOADING_PRIOR_PRECISION * float(np.sum(lam ** 2))
                   + (RESIDUAL_IG_A + 1.0) * float(np.sum(np.log(psi)))
                   + RESIDUAL_IG_B * float(np.sum(1.0 / psi)))
        g_nu = np.zeros(p)
        g_sigma = np.zeros((p, p))
        for rows_idx, cols in patterns:
            resid = data[np.ix_(rows_idx, cols)] - nu[cols]
            inv = np.linalg.inv(sigma[np.ix_(cols, cols)])
            g_nu[cols] += resid.sum(axis=0) @ inv.T
            g_sigma[np.ix_(cols, cols)] += 0.5 * (
                inv @ (resid.T @ resid) @ inv - len(rows_idx) * inv)
        g_lam = 2.0 * g_sigma @ lam - LOADING_PRIOR_PRECISION * lam
        g_log_psi = (np.diag(g_sigma) * psi
                     - (RESIDUAL_IG_A + 1.0) + RESIDUAL_IG_B / psi)
        grad = -np.concatenate([[g_lam[j, k] for j, k in free], g_nu, g_log_psi])
        return -ll + penalty, grad

    rng = np.random.default_rng(20261231)
    best = None
    for trial in range(4):
        lam0 = np.zeros((p, q))
        lam0[:, 0] = 0.8
        if q > 1:
            lam0[:, 1:] = 0.1 * rng.normal(size=(p, q - 1))
        if trial:
            lam0 = lam0 + 0.2 * rng.normal(size=(p, q))
        theta0 = np.concatenate([
            [lam0[j, k] for j, k in free],
            np.nanmean(data, axis=0),
            np.log(np.maximum(np.nanvar(data, axis=0) * 0.3, 1e-3)),
        ])
        result = minimize(objective, theta0, jac=True, method="L-BFGS-B",
                          options={"maxiter": 2000, "ftol": 1e-15})
        if best is None or result.fun < best.fun:
            best = result
    lam, nu, psi = unpack(best.x)
    sigma = lam @ lam.T + np.diag(psi)
    ll = float(_row_log_likelihoods(data, nu, sigma, patterns).sum())
    pat, phi = _geomin_rotate(lam)
    implied_var = np.diag(sigma)
    pat_std = pat / np.sqrt(implied_var)[:, None]
    communality = np.einsum("jk,kl,jl->j", pat, phi, pat) / implied_var
    uniqueness = psi / implied_var
    max_abs = float(np.max(np.abs(pat_std)))

    # Pairwise SRMR against co-observed correlations.
    terms = []
    sd = np.sqrt(implied_var)
    for a in range(p):
        for b in range(a + 1, p):
            both = ~np.isnan(data[:, a]) & ~np.isnan(data[:, b])
            if both.sum() > 2 and np.var(data[both, a]) > 0 and np.var(data[both, b]) > 0:
                observed = np.corrcoef(data[both, a], data[both, b])[0, 1]
                terms.append((observed - sigma[a, b] / (sd[a] * sd[b])) ** 2)
    srmr = float(math.sqrt(np.mean(terms))) if terms else None

    chi_square = df = rmsea = cfi = tli = None
    rmsea_ci = None
    if saturated is not None and saturated.converged:
        df = saturated.free_parameters - n_free
        chi_square = max(2.0 * (saturated.log_likelihood - ll), 0.0)
        # Independence baseline: marginal normals.
        mu_i = np.nanmean(data, axis=0)
        var_i = np.maximum(np.nanvar(data, axis=0), 1e-12)
        ll_i = float(_row_log_likelihoods(
            data, mu_i, np.diag(var_i), patterns).sum())
        df_i = saturated.free_parameters - 2 * p
        chi_i = max(2.0 * (saturated.log_likelihood - ll_i), 0.0)
        if df > 0:
            rmsea = float(math.sqrt(max(chi_square - df, 0.0) / (df * (n - 1))))
            rmsea_ci = _rmsea_ci(chi_square, df, n)
            denom = max(chi_i - df_i, chi_square - df, 0.0)
            cfi = float(1.0 - max(chi_square - df, 0.0) / denom) if denom > 0 else 1.0
            tli = float((chi_i / df_i - chi_square / df) / (chi_i / df_i - 1.0)) \
                if df_i > 0 and chi_i / df_i != 1.0 else None
    n_clusters = len(set(clusters)) if clusters is not None else None
    return EsemSolution(
        n_factors=q, indicators=tuple(indicators),
        pattern_standardized=tuple(tuple(float(v) for v in row) for row in pat_std),
        factor_correlations=tuple(tuple(float(v) for v in row) for row in phi),
        communality=tuple(float(v) for v in communality),
        uniqueness=tuple(float(v) for v in uniqueness),
        log_likelihood=ll, free_parameters=n_free,
        aic=-2.0 * ll + 2.0 * n_free,
        bic_rows=-2.0 * ll + n_free * math.log(n),
        bic_clusters=(-2.0 * ll + n_free * math.log(n_clusters)
                      if n_clusters else None),
        srmr=srmr, chi_square=chi_square, df=df, rmsea=rmsea,
        rmsea_ci90=rmsea_ci, cfi=cfi, tli=tli,
        max_abs_standardized=max_abs, admissible=max_abs < 1.0,
        converged=bool(best.success),
    )


def select_optimum(solutions: Sequence[EsemSolution]) -> EsemSolution | None:
    """Information-criterion optimum among admissible solutions only.

    Improper solutions (largest absolute standardised coefficient at
    least 1) are excluded before any criterion is compared.  AIC and
    BIC (cluster basis when available) must agree; on disagreement the
    BIC choice is returned and the disagreement is the caller's to
    report, because BIC is the more conservative count here.
    """
    admissible = [s for s in solutions if s.admissible]
    if not admissible:
        return None
    by_aic = min(admissible, key=lambda s: s.aic)
    by_bic = min(admissible, key=lambda s: (
        s.bic_clusters if s.bic_clusters is not None else s.bic_rows))
    return by_aic if by_aic is by_bic else by_bic


@dataclass(frozen=True)
class ReductionResult:
    stages: tuple[ReductionStage, ...]
    final_indicators: tuple[str, ...]
    solutions: tuple[EsemSolution, ...]
    optimum: EsemSolution | None


def reduce_and_fit(rows: Sequence[Mapping[str, object]],
                   indicators: Sequence[str], *,
                   clusters: Sequence[object] | None = None,
                   max_factors: int = 6) -> ReductionResult:
    """Full pipeline: rank-normal scores, sequential reduction until the
    saturated model converges, then q=1..max_factors exploratory ESEM."""
    data = rank_normal_scores(rows, indicators)
    reduced, names, stages = reduce_indicators(data, indicators)
    saturated = stages[-1].saturated
    solutions = tuple(
        fit_esem_efa(reduced, names, q, clusters=clusters, saturated=saturated)
        for q in range(1, max_factors + 1)
        if len(names) > q)
    return ReductionResult(stages, names, solutions, select_optimum(solutions))
