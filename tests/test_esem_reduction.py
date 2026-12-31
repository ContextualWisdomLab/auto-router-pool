"""Sequential covariance-reduction ESEM: the iteration is the evidence."""
import numpy as np
import pytest

from auto_router_pool.esem_reduction import (
    EsemSolution,
    fit_esem_efa,
    pair_counts,
    rank_normal_scores,
    reduce_and_fit,
    reduce_indicators,
    saturated_fit,
    select_optimum,
)


def _rows(data, names):
    return [{name: (None if np.isnan(v) else float(v))
             for name, v in zip(names, row)} for row in data]


def _factor_data(n=300, p=8, seed=7):
    rng = np.random.default_rng(seed)
    eta = rng.normal(size=n)
    lam = np.linspace(0.95, 0.6, p)
    return eta[:, None] * lam + rng.normal(scale=0.45, size=(n, p))


def test_rank_normal_scores_are_midrank_and_keep_missing():
    rows = [{"a": 1.0, "b": None}, {"a": 1.0, "b": 2.0},
            {"a": 3.0, "b": 4.0}, {"a": 4.0, "b": 5.0}]
    data = rank_normal_scores(rows, ["a", "b"])
    assert data[0, 0] == data[1, 0]  # tied values share the midrank
    assert np.isnan(data[0, 1])
    assert data[3, 0] > data[2, 0] > data[0, 0]


def test_complete_data_needs_no_reduction_and_saturated_converges():
    names = [f"ind_{j}" for j in range(8)]
    data = _factor_data()
    reduced, kept, stages = reduce_indicators(data, names)
    assert kept == tuple(names)
    assert len(stages) == 1 and stages[0].phase == "done"
    assert stages[0].saturated.converged
    assert stages[0].saturated.min_eigenvalue > 1e-6


def test_never_co_observed_indicator_is_removed_first():
    names = [f"ind_{j}" for j in range(8)] + ["sparse_one"]
    data = _factor_data()
    sparse = np.full((data.shape[0], 1), np.nan)
    sparse[:6, 0] = data[:6, 0]
    data = np.hstack([data, sparse])
    # The sparse indicator is never co-observed with nothing here, so
    # instead blank out a block to create never-co-observed pairs.
    data[:6, 0] = np.nan
    counts = pair_counts(data)
    assert counts[0, 8] == 0
    _, kept, stages = reduce_indicators(data, names)
    assert stages[0].phase == "never_co_observed"
    assert stages[0].removed_next in {"ind_0", "sparse_one"}
    assert stages[-1].never_pairs == 0


def test_reduction_shrinks_until_saturated_converges():
    # Many indicators, few rows: the saturated model starts on the
    # boundary and the iteration must shrink the set.
    rng = np.random.default_rng(11)
    n, p = 50, 12
    eta = rng.normal(size=n)
    data = eta[:, None] * 0.9 + rng.normal(scale=0.4, size=(n, p))
    data[rng.random((n, p)) < 0.3] = np.nan
    names = [f"ind_{j}" for j in range(p)]
    _, kept, stages = reduce_indicators(data, names, min_indicators=5)
    assert len(kept) < p
    assert stages[-1].phase == "done"
    removed = [s.removed_next for s in stages if s.removed_next]
    assert len(removed) == p - len(kept)
    assert len(set(removed)) == len(removed)


def test_fit_esem_efa_reports_fit_indices_when_saturated_converges():
    names = [f"ind_{j}" for j in range(8)]
    data = _factor_data()
    saturated = saturated_fit(data)
    assert saturated.converged
    sol = fit_esem_efa(data, names, 2, clusters=[i % 50 for i in range(300)],
                       saturated=saturated)
    assert sol.rmsea is not None and sol.cfi is not None and sol.tli is not None
    assert sol.df is not None and sol.df > 0
    assert len(sol.pattern_standardized) == 8
    assert all(0.0 <= h <= 1.0 + 1e-9 for h in sol.communality)
    assert sol.bic_clusters is not None and sol.bic_clusters < sol.bic_rows


def test_improper_solution_is_excluded_from_optimum():
    def sol(q, aic, max_abs):
        return EsemSolution(
            n_factors=q, indicators=("a", "b"), pattern_standardized=((0.5,),),
            factor_correlations=((1.0,),), communality=(0.5,),
            uniqueness=(0.5,), log_likelihood=-100.0, free_parameters=10,
            aic=aic, bic_rows=aic + 10, bic_clusters=None, srmr=0.1,
            chi_square=None, df=None, rmsea=None, rmsea_ci90=None,
            cfi=None, tli=None, max_abs_standardized=max_abs,
            admissible=max_abs < 1.0, converged=True)
    # The improper 4-factor solution wins AIC outright and must not win.
    optimum = select_optimum([sol(2, 300.0, 0.9), sol(3, 280.0, 0.95),
                              sol(4, 200.0, 1.01)])
    assert optimum is not None and optimum.n_factors == 3
    assert select_optimum([sol(4, 200.0, 1.01)]) is None


def test_reduce_and_fit_end_to_end():
    names = [f"ind_{j}" for j in range(8)]
    rows = _rows(_factor_data(), names)
    result = reduce_and_fit(rows, names,
                            clusters=[i % 60 for i in range(300)],
                            max_factors=3)
    assert result.final_indicators == tuple(names)
    assert [s.n_factors for s in result.solutions] == [1, 2, 3]
    assert result.optimum is not None and result.optimum.admissible
