"""Small identified Gaussian SEM/FIML estimator for offline routing evidence.

The module deliberately estimates a measurement model, not a routing score.  Its
output keeps observed values, conditional estimates, uncertainty and provenance
separate.  Callers must pass an identified model with fixed loadings; there is no
implicit zero imputation or automatic eligibility for a router.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np
from scipy.optimize import minimize


class SEMError(ValueError):
    """Raised when the requested measurement model is not identified or fit."""


@dataclass(frozen=True)
class FIMLResult:
    """Fitted fixed-loading Gaussian measurement model and gated evidence."""

    factors: tuple[str, ...]
    indicators: tuple[str, ...]
    loadings: dict[str, dict[str, float]]
    means: dict[str, float]
    factor_variances: dict[str, float]
    residual_variances: dict[str, float]
    log_likelihood: float
    converged: bool
    iterations: int
    information_positive_definite: bool
    heldout_rmse: float | None
    factor_scores: tuple[dict[str, float | None], ...]
    factor_score_variances: tuple[dict[str, float | None], ...]
    estimates: tuple[dict[str, dict[str, float | str]], ...]
    routing_admissible: bool
    routing_reasons: tuple[str, ...]
    raw_observed: tuple[dict[str, float | None], ...]

    def as_dict(self) -> dict:
        """Return a JSON-compatible evidence receipt without discarding raw data."""
        return {
            "factors": list(self.factors),
            "indicators": list(self.indicators),
            "loadings": self.loadings,
            "means": self.means,
            "factor_variances": self.factor_variances,
            "residual_variances": self.residual_variances,
            "log_likelihood": self.log_likelihood,
            "converged": self.converged,
            "iterations": self.iterations,
            "information_positive_definite": self.information_positive_definite,
            "heldout_rmse": self.heldout_rmse,
            "factor_scores": list(self.factor_scores),
            "factor_score_variances": list(self.factor_score_variances),
            "estimates": list(self.estimates),
            "routing_admissible": self.routing_admissible,
            "routing_reasons": list(self.routing_reasons),
            "raw_observed": list(self.raw_observed),
        }


def _finite(value: object) -> bool:
    """Whether a value is a finite real number, excluding booleans."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _number(value: object, label: str) -> float:
    """Validate and convert one required finite numeric value."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise SEMError(f"nonfinite:{label}")
    return float(value)


def _observed(value: float | None, label: str) -> float:
    """Return an observed value, rejecting an unexpected missing cell."""
    if value is None:
        raise SEMError(f"missing_observation:{label}")
    return value


def _prepare(
    rows: Sequence[Mapping[str, object]],
    model: Mapping[str, Mapping[str, object]],
) -> tuple[list[dict[str, float | None]], tuple[str, ...], tuple[str, ...], dict[str, dict[str, float]]]:
    """Validate rows and fixed loadings, returning a rectangular missing matrix."""
    if not isinstance(rows, Sequence) or not rows:
        raise SEMError("no_rows")
    if not isinstance(model, Mapping) or not model:
        raise SEMError("no_measurement_model")
    factors = tuple(str(name) for name in model)
    loadings: dict[str, dict[str, float]] = {}
    assigned: dict[str, str] = {}
    for factor in factors:
        indicators = model[factor]
        if not isinstance(indicators, Mapping) or len(indicators) < 3:
            raise SEMError(f"identified_model_requires_three_indicators:{factor}")
        loadings[factor] = {}
        for indicator, loading in indicators.items():
            name = str(indicator)
            if not _finite(loading):
                raise SEMError(f"invalid_loading:{factor}:{name}")
            loading_value = _number(loading, f"loading:{factor}:{name}")
            if loading_value == 0:
                raise SEMError(f"invalid_loading:{factor}:{name}")
            if name in assigned:
                raise SEMError(f"indicator_shared_by_factors:{name}")
            assigned[name] = factor
            loadings[factor][name] = loading_value
    indicators = tuple(assigned)
    prepared: list[dict[str, float | None]] = []
    for row in rows:
        current: dict[str, float | None] = {}
        for indicator in indicators:
            value = row.get(indicator)
            if value is None or (isinstance(value, float) and math.isnan(value)):
                current[indicator] = None
            elif _finite(value):
                current[indicator] = _number(value, f"observation:{indicator}")
            else:
                raise SEMError(f"nonfinite_observation:{indicator}")
        prepared.append(current)
    minimum = max(3, len(indicators) + 1)
    if len(prepared) < minimum:
        raise SEMError("insufficient_rows")
    for indicator in indicators:
        observed = sum(row[indicator] is not None for row in prepared)
        if observed < minimum:
            raise SEMError(f"insufficient_indicator_observations:{indicator}")
    for left, indicator in enumerate(indicators):
        for other in indicators[left + 1 :]:
            overlap = sum(row[indicator] is not None and row[other] is not None for row in prepared)
            if overlap < 3:
                raise SEMError(f"insufficient_indicator_overlap:{indicator}:{other}")
    return prepared, factors, indicators, loadings


def _covariance(
    factors: tuple[str, ...], indicators: tuple[str, ...], loadings: dict[str, dict[str, float]],
    phi: dict[str, float], theta: dict[str, float], selected: Sequence[str],
) -> np.ndarray:
    """Build the observed covariance for one missingness pattern."""
    matrix = np.diag([theta[name] for name in selected]).astype(float)
    for factor in factors:
        values = np.array([loadings[factor].get(name, 0.0) for name in selected], dtype=float)
        matrix += phi[factor] * np.outer(values, values)
    return matrix


def _nll(
    vector: np.ndarray, rows: Sequence[Mapping[str, float | None]], factors: tuple[str, ...],
    indicators: tuple[str, ...], loadings: dict[str, dict[str, float]],
) -> float:
    """Observed-data negative log likelihood with means estimated jointly."""
    nf = len(factors)
    ni = len(indicators)
    phi = {factor: math.exp(float(vector[index])) for index, factor in enumerate(factors)}
    theta = {
        indicator: math.exp(float(vector[nf + index]))
        for index, indicator in enumerate(indicators)
    }
    means = {
        indicator: float(vector[nf + ni + index])
        for index, indicator in enumerate(indicators)
    }
    total = 0.0
    for row in rows:
        selected = [name for name in indicators if row[name] is not None]
        if not selected:
            continue
        covariance = _covariance(factors, indicators, loadings, phi, theta, selected)
        sign, logdet = np.linalg.slogdet(covariance)
        if sign <= 0 or not math.isfinite(float(logdet)):
            return 1e100
        centered = np.array([
            _observed(row[name], f"{name}") - means[name] for name in selected
        ])
        try:
            solved = np.linalg.solve(covariance, centered)
        except np.linalg.LinAlgError:
            return 1e100
        total += 0.5 * (logdet + float(centered @ solved) + len(selected) * math.log(2 * math.pi))
    return total if math.isfinite(total) else 1e100


def _hessian(function, point: np.ndarray, step: float = 1e-4) -> np.ndarray:
    """Compute a symmetric central finite-difference observed information matrix."""
    size = len(point)
    result = np.zeros((size, size), dtype=float)
    base = float(function(point))
    for i in range(size):
        ei = np.zeros(size)
        ei[i] = step
        result[i, i] = (function(point + ei) - 2 * base + function(point - ei)) / step**2
        for j in range(i):
            ej = np.zeros(size)
            ej[j] = step
            result[i, j] = result[j, i] = (
                function(point + ei + ej) - function(point + ei - ej)
                - function(point - ei + ej) + function(point - ei - ej)
            ) / (4 * step**2)
    return result


def _conditional(
    row: Mapping[str, float | None], factors: tuple[str, ...], indicators: tuple[str, ...],
    loadings: dict[str, dict[str, float]], means: dict[str, float], phi: dict[str, float],
    theta: dict[str, float],
) -> tuple[dict[str, float | None], dict[str, float | None], dict[str, dict[str, float | str]]]:
    """Compute conditional factor scores and missing-indicator estimates."""
    scores: dict[str, float | None] = {}
    variances: dict[str, float | None] = {}
    estimates: dict[str, dict[str, float | str]] = {}
    for factor in factors:
        observed = [name for name in indicators if name in loadings[factor] and row[name] is not None]
        if not observed:
            scores[factor] = None
            variances[factor] = None
            continue
        precision = 1.0 / phi[factor]
        numerator = 0.0
        for name in observed:
            coefficient = loadings[factor][name]
            precision += coefficient * coefficient / theta[name]
            numerator += coefficient * (
                _observed(row[name], name) - means[name]
            ) / theta[name]
        posterior_variance = 1.0 / precision
        posterior_mean = posterior_variance * numerator
        scores[factor] = posterior_mean
        variances[factor] = posterior_variance
        for name in indicators:
            if name in loadings[factor] and row[name] is None:
                coefficient = loadings[factor][name]
                estimates[name] = {
                    "value": means[name] + coefficient * posterior_mean,
                    "variance": theta[name] + coefficient * coefficient * posterior_variance,
                    "status": "estimated",
                }
    for name in indicators:
        if row[name] is not None:
            estimates[name] = {
                "value": _observed(row[name], name), "status": "observed"
            }
        elif name not in estimates:
            estimates[name] = {"status": "unmeasured"}
    return scores, variances, estimates


def fit_fiml(
    rows: Sequence[Mapping[str, object]],
    model: Mapping[str, Mapping[str, object]],
    *,
    min_rows: int | None = None,
    heldout_fraction: float = 0.0,
    seed: int = 0,
    mnar_sensitivity: Mapping[str, float] | None = None,
    routing_gate: Mapping[str, float] | None = None,
    max_iter: int = 1000,
) -> FIMLResult:
    """Fit an identified independent-factor Gaussian model by observed-data FIML.

    ``model`` fixes each indicator loading and therefore fixes factor sign/scale.
    Missing entries are integrated out by each row's observed covariance pattern.
    Optional held-out RMSE and prespecified MNAR shifts are evidence gates; a
    failed gate returns ``routing_admissible=False`` rather than an imputed route.
    """
    prepared, factors, indicators, loadings = _prepare(rows, model)
    if min_rows is not None and len(prepared) < min_rows:
        raise SEMError("insufficient_rows")
    if not 0 <= heldout_fraction < 0.5:
        raise SEMError("invalid_heldout_fraction")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(prepared))
    heldout_count = int(len(prepared) * heldout_fraction)
    heldout = [prepared[int(index)] for index in order[:heldout_count]]
    training = [prepared[int(index)] for index in order[heldout_count:]] if heldout_count else prepared
    if len(training) < max(3, len(indicators) + 1):
        raise SEMError("heldout_leaves_insufficient_training_rows")
    initial_means = np.array([
        float(np.mean([
            _observed(row[indicator], indicator)
            for row in training if row[indicator] is not None
        ]))
        for indicator in indicators
    ])
    initial = np.concatenate([
        np.zeros(len(factors) + len(indicators), dtype=float), initial_means
    ])

    def objective(point: np.ndarray) -> float:
        """Evaluate the observed-data negative log likelihood."""
        return _nll(point, training, factors, indicators, loadings)

    result = minimize(
        objective, initial, method="L-BFGS-B", options={"maxiter": max_iter}
    )
    if not result.success or not np.all(np.isfinite(result.x)):
        raise SEMError("fit_did_not_converge")
    information = _hessian(objective, np.asarray(result.x, dtype=float))
    eigenvalues = np.linalg.eigvalsh(information)
    if not np.all(np.isfinite(eigenvalues)) or float(np.min(eigenvalues)) <= 0:
        raise SEMError("information_not_positive_definite")
    nf = len(factors)
    ni = len(indicators)
    phi = {factor: math.exp(float(result.x[index])) for index, factor in enumerate(factors)}
    theta = {
        indicator: math.exp(float(result.x[nf + index]))
        for index, indicator in enumerate(indicators)
    }
    means = {
        indicator: float(result.x[nf + ni + index])
        for index, indicator in enumerate(indicators)
    }
    heldout_rmse = None
    if heldout:
        residuals: list[float] = []
        for row in heldout:
            observed = [name for name in indicators if row[name] is not None]
            for name in observed:
                context = dict(row)
                context[name] = None
                conditional_scores, _, _ = _conditional(
                    context, factors, indicators, loadings, means, phi, theta
                )
                prediction = means[name]
                for factor in factors:
                    score = conditional_scores[factor]
                    if score is not None and name in loadings[factor]:
                        prediction += loadings[factor][name] * score
                residuals.append(_observed(row[name], name) - prediction)
        heldout_rmse = float(math.sqrt(np.mean(np.square(residuals)))) if residuals else None
    scores: list[dict[str, float | None]] = []
    score_variances: list[dict[str, float | None]] = []
    estimates: list[dict[str, dict[str, float | str]]] = []
    for row in prepared:
        score, variance, estimate = _conditional(row, factors, indicators, loadings, means, phi, theta)
        scores.append(score)
        score_variances.append(variance)
        estimates.append(estimate)
    gate = dict(routing_gate or {})
    # Caller-supplied booleans are not empirical invariance or MNAR validation.
    # This estimator remains an offline diagnostic until those analyses and
    # parameter-uncertainty propagation have independently been implemented.
    reasons: list[str] = ["validation_not_certified"]
    if heldout_rmse is None:
        reasons.append("heldout_validation_missing")
    elif "max_heldout_rmse" not in gate:
        reasons.append("heldout_gate_missing")
    elif heldout_rmse > float(gate["max_heldout_rmse"]):
        reasons.append("heldout_error_exceeds_gate")
    if not mnar_sensitivity:
        reasons.append("mnar_sensitivity_missing")
    elif "mnar_eligibility_stable" not in gate:
        reasons.append("mnar_eligibility_validation_missing")
    elif not bool(gate["mnar_eligibility_stable"]):
        reasons.append("mnar_sensitivity_changes_eligibility")
    if not bool(gate.get("measurement_invariance_validated", False)):
        reasons.append("measurement_invariance_missing")
    if "floor" in gate:
        lower_bounds = [
            score - math.sqrt(variance)
            for item, variances in zip(scores, score_variances)
            for factor, score in item.items()
            if score is not None and (variance := variances[factor]) is not None
        ]
        if not lower_bounds or min(lower_bounds) < float(gate["floor"]):
            reasons.append("factor_score_below_floor")
    return FIMLResult(
        factors=factors, indicators=indicators, loadings=loadings, means=means,
        factor_variances=phi, residual_variances=theta,
        log_likelihood=-float(result.fun), converged=True, iterations=int(result.nit),
        information_positive_definite=True, heldout_rmse=heldout_rmse,
        factor_scores=tuple(scores), factor_score_variances=tuple(score_variances),
        estimates=tuple(estimates), routing_admissible=not reasons,
        routing_reasons=tuple(reasons), raw_observed=tuple(prepared),
    )
