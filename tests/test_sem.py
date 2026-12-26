"""Synthetic tests for identified observed-data FIML evidence."""
import unittest
from unittest import TestCase

from auto_router_pool.sem import SEMError, fit_fiml


MODEL = {"quality": {"a": 0.8, "b": 1.0, "c": 1.2}}


def rows():
    """Return a reproducible MAR sample with distinct missingness patterns."""
    return [
        {"a": 1.0, "b": 1.2, "c": 1.4},
        {"a": 2.0, "b": 2.2, "c": 2.4},
        {"a": 3.0, "b": 3.2, "c": 3.4},
        {"a": 4.0, "b": 4.2, "c": None},
        {"a": 5.0, "b": None, "c": 5.4},
        {"a": None, "b": 6.2, "c": 6.4},
        {"a": 7.0, "b": 7.2, "c": 7.4},
        {"a": 8.0, "b": 8.2, "c": 8.4},
    ]


def noisy_rows() -> list[dict[str, float | None]]:
    """Independent residuals keep the training split identifiable after holdout."""
    import numpy as np

    rng = np.random.default_rng(103)
    return [
        {name: float(loading * value + rng.normal(scale=0.6))
         for name, loading in MODEL["quality"].items()}
        for value in rng.normal(size=40)
    ]


class FIMLTest(TestCase):
    """FIML preserves observations and gates uncertain estimates."""

    def test_mar_fiml_estimates_missing_cells_and_preserves_observed(self):
        result = fit_fiml(rows(), MODEL, seed=7)
        self.assertTrue(result.converged)
        self.assertTrue(result.information_positive_definite)
        self.assertEqual(result.estimates[0]["a"]["status"], "observed")
        self.assertEqual(result.estimates[3]["c"]["status"], "estimated")
        self.assertIsNotNone(result.factor_scores[3]["quality"])
        variance = result.estimates[3]["c"]["variance"]
        assert isinstance(variance, float)
        self.assertGreater(variance, 0)

    def test_mar_sample_recovers_population_parameters_with_uncertainty(self):
        """Observed-data fitting handles missingness driven by an observed indicator."""
        import numpy as np

        rng = np.random.default_rng(2048)
        latent = rng.normal(size=180)
        observations = {
            name: mean + loading * latent + rng.normal(scale=0.6, size=len(latent))
            for name, loading, mean in (("a", 0.8, 2.0), ("b", 1.0, -1.0), ("c", 1.2, 0.5))
        }
        sample = []
        for index in range(len(latent)):
            entry: dict[str, float | None] = {name: float(value[index]) for name, value in observations.items()}
            observed_a = entry["a"]
            assert observed_a is not None
            if rng.random() < (0.65 if observed_a > 2.0 else 0.15):
                entry["c"] = None
            sample.append(entry)
        result = fit_fiml(sample, MODEL)
        for name, expected in (("a", 2.0), ("b", -1.0), ("c", 0.5)):
            self.assertAlmostEqual(result.means[name], expected, delta=0.3)
        self.assertAlmostEqual(result.factor_variances["quality"], 1.0, delta=0.35)
        self.assertTrue(all(estimate["a"]["status"] == "observed" for estimate in result.estimates))
        self.assertTrue(any(estimate["c"]["status"] == "estimated" for estimate in result.estimates))
        self.assertFalse(result.routing_admissible)

    def test_observed_information_reports_parameter_uncertainty(self):
        """Likelihood curvature, not optimizer history, defines parameter SEs."""
        import math
        import numpy as np

        result = fit_fiml(rows(), MODEL)
        self.assertEqual(result.identification_rank, len(result.parameter_names))
        covariance = np.asarray(result.parameter_covariance)
        self.assertEqual(covariance.shape, (7, 7))
        self.assertTrue(np.all(np.linalg.eigvalsh(covariance) > 0))
        self.assertTrue(all(math.isfinite(value) and value > 0
                            for value in result.parameter_standard_errors.values()))
        parameter = result.factor_parameter_variances[3]["quality"]
        total = result.factor_score_variances[3]["quality"]
        conditional = result.factor_conditional_variances[3]["quality"]
        assert parameter is not None and total is not None and conditional is not None
        self.assertGreater(parameter, 0)
        self.assertGreater(total, conditional)
        estimate = result.estimates[3]["c"]
        prediction_variance = estimate["variance"]
        residual_variance = estimate["conditional_variance"]
        parameter_variance = estimate["parameter_variance"]
        assert isinstance(prediction_variance, float)
        assert isinstance(residual_variance, float)
        assert isinstance(parameter_variance, float)
        self.assertGreater(parameter_variance, 0)
        self.assertAlmostEqual(prediction_variance, residual_variance + parameter_variance)
        self.assertFalse(result.routing_admissible)
        self.assertIn("parameter_covariance", result.as_dict())

    def test_delta_correction_matches_single_observation_derivatives(self):
        """Conditional-mean propagation agrees with the closed-form Gaussian gradient."""
        import math
        import numpy as np
        from auto_router_pool.sem import _parameter_uncertainty

        factors, indicators = ("quality",), ("a", "b", "c")
        phi, theta, loading, value = 2.0, 0.5, 0.8, 3.0
        point = np.array([math.log(phi), *([math.log(theta)] * 3), 0.0, 0.0, 0.0])
        factor, prediction = _parameter_uncertainty(
            {"a": value, "b": None, "c": None}, point, np.eye(7),
            factors, indicators, MODEL,
        )
        denominator = theta + phi * loading**2
        gain = phi * loading / denominator
        derivative_log_phi = gain * value * theta / denominator
        expected = 2 * derivative_log_phi**2 + gain**2
        variance = factor["quality"]
        assert variance is not None
        self.assertAlmostEqual(variance, expected, places=8)
        self.assertAlmostEqual(prediction["c"], 1 + 1.2**2 * expected, places=8)

    def test_all_missing_row_has_no_factor_or_prediction_uncertainty(self):
        """Parameter covariance cannot fabricate evidence for an unobserved model."""
        result = fit_fiml([*rows(), {"a": None, "b": None, "c": None}], MODEL)
        self.assertIsNone(result.factor_scores[-1]["quality"])
        self.assertIsNone(result.factor_conditional_variances[-1]["quality"])
        self.assertIsNone(result.factor_parameter_variances[-1]["quality"])
        self.assertIsNone(result.factor_score_variances[-1]["quality"])
        self.assertTrue(all(item["status"] == "unmeasured" for item in result.estimates[-1].values()))

    def test_asserted_validation_flags_cannot_certify_routing(self):
        result = fit_fiml(
            noisy_rows(), MODEL, heldout_fraction=0.25,
            mnar_sensitivity={"quality": 0.0},
            routing_gate={"max_heldout_rmse": 100.0,
                          "mnar_eligibility_stable": True,
                          "measurement_invariance_validated": True},
        )
        self.assertFalse(result.routing_admissible)
        self.assertEqual(result.routing_reasons, ("validation_not_certified",))

    def test_all_missing_indicator_is_rejected_by_overlap_gate(self):
        with self.assertRaisesRegex(SEMError, "insufficient_indicator_observations"):
            fit_fiml([{**row, "c": None} for row in rows()], MODEL)

    def test_unidentified_model_is_rejected(self):
        with self.assertRaisesRegex(SEMError, "three_indicators"):
            fit_fiml(rows(), {"quality": {"a": 1.0, "b": 1.0}})

    def test_nonfinite_observation_is_rejected(self):
        bad = rows()
        bad[0]["a"] = float("inf")
        with self.assertRaisesRegex(SEMError, "nonfinite"):
            fit_fiml(bad, MODEL)

    def test_mnar_gate_withholds_routing_evidence(self):
        result = fit_fiml(
            rows(), MODEL, mnar_sensitivity={"quality": 10.0},
            routing_gate={"mnar_eligibility_stable": False},
        )
        self.assertFalse(result.routing_admissible)
        self.assertIn("mnar_sensitivity_changes_eligibility", result.routing_reasons)

    def test_heldout_gate_withholds_bad_fit(self):
        result = fit_fiml(
            rows(), MODEL, heldout_fraction=0.25, seed=11,
            routing_gate={"max_heldout_rmse": 0.01},
        )
        self.assertFalse(result.routing_admissible)
        self.assertIn("heldout_error_exceeds_gate", result.routing_reasons)

    def test_measurement_model_and_sample_boundaries_are_rejected(self):
        """Fitting cannot certify empty, under-observed or unidentified input."""
        cases = [
            ([], MODEL, {}, "no_rows"),
            (rows(), {}, {}, "no_measurement_model"),
            (rows()[:3], MODEL, {}, "insufficient_rows"),
            (rows(), MODEL, {"min_rows": 100}, "insufficient_rows"),
            (rows()[:4], MODEL, {"heldout_fraction": 0.25}, "insufficient_indicator_observations"),
            (rows(), {"quality": {"a": 0, "b": 1, "c": 1}}, {}, "invalid_loading"),
            (rows(), {"quality": {"a": float("inf"), "b": 1, "c": 1}}, {}, "invalid_loading"),
            (rows(), {**MODEL, "other": {"a": 1, "d": 1, "e": 1}}, {}, "indicator_shared"),
        ]
        for sample, model, options, reason in cases:
            with self.subTest(reason=reason), self.assertRaisesRegex(SEMError, reason):
                fit_fiml(sample, model, **options)

    def test_nonoverlapping_indicators_do_not_identify_a_measurement_model(self):
        """Enough marginal observations do not replace covariance overlap."""
        sample = [{"a": float(i), "b": float(i), "c": None} for i in range(4)]
        sample += [{"a": None, "b": None, "c": float(i)} for i in range(4)]
        with self.assertRaisesRegex(SEMError, "insufficient_indicator_overlap"):
            fit_fiml(sample, MODEL)

    def test_observed_information_hessian_matches_quadratic_curvature(self):
        """Off-diagonal likelihood curvature is retained before covariance inversion."""
        import numpy as np
        from auto_router_pool.sem import _hessian

        information = np.array([[3.0, 0.75], [0.75, 2.0]])
        observed = _hessian(lambda point: 0.5 * point @ information @ point,
                            np.array([0.25, -0.5]))
        np.testing.assert_allclose(observed, information, rtol=1e-6, atol=1e-6)

    def test_independent_factors_withhold_only_the_unobserved_factor(self):
        """Measurements of one factor cannot fabricate another independent factor."""
        from auto_router_pool.sem import _conditional

        factors = ("quality", "operations")
        indicators = ("a", "b", "c", "d", "e", "f")
        model = {"quality": {"a": 1.0, "b": 1.0, "c": 1.0},
                 "operations": {"d": 1.0, "e": 1.0, "f": 1.0}}
        score, variance, estimates = _conditional(
            {"a": 2.0, "b": None, "c": None, "d": None, "e": None, "f": None},
            factors, indicators, model, dict.fromkeys(indicators, 0.0),
            dict.fromkeys(factors, 1.0), dict.fromkeys(indicators, 1.0),
        )
        self.assertEqual(score["quality"], 1.0)
        self.assertEqual(variance["quality"], 0.5)
        self.assertEqual(estimates["b"], {"value": 1.0, "variance": 1.5, "status": "estimated"})
        self.assertIsNone(score["operations"])
        self.assertIsNone(variance["operations"])
        self.assertEqual(estimates["d"], {"status": "unmeasured"})

    def test_delta_propagation_rejects_invalid_parameter_covariance(self):
        """Negative or nonfinite propagated uncertainty is not reported as confidence."""
        import numpy as np
        from auto_router_pool.sem import _parameter_uncertainty

        point = np.zeros(7)
        for covariance in (-np.eye(7), np.full((7, 7), float("nan"))):
            with self.subTest(covariance=covariance), self.assertRaisesRegex(
                SEMError, "parameter_uncertainty_invalid",
            ):
                _parameter_uncertainty({"a": 1.0, "b": None, "c": None}, point,
                                       covariance, ("quality",), ("a", "b", "c"), MODEL)

    def test_failed_optimizer_and_information_cannot_produce_estimates(self):
        """Numerical failures stop before any conditional evidence is published."""
        from types import SimpleNamespace
        from unittest import mock
        import numpy as np
        from auto_router_pool import sem

        failure = SimpleNamespace(success=False, x=np.zeros(7))
        with mock.patch.object(sem, "minimize", return_value=failure), \
                self.assertRaisesRegex(SEMError, "fit_did_not_converge"):
            fit_fiml(rows(), MODEL)
        with mock.patch.object(sem, "_hessian", return_value=-np.eye(7)), \
                self.assertRaisesRegex(SEMError, "information_not_positive_definite"):
            fit_fiml(rows(), MODEL)
        with mock.patch.object(sem.np.linalg, "matrix_rank", return_value=6), \
                self.assertRaisesRegex(SEMError, "information_rank_deficient"):
            fit_fiml(rows(), MODEL)

    def test_finite_parameter_covariance_is_required(self):
        """Nonfinite inverse information is a fit failure, not zero uncertainty."""
        from unittest import mock
        import numpy as np
        from auto_router_pool import sem

        with mock.patch.object(sem.np.linalg, "inv", return_value=np.full((7, 7), float("nan"))), \
                self.assertRaisesRegex(SEMError, "parameter_covariance_nonfinite"):
            fit_fiml(rows(), MODEL)

    def test_heldout_and_mnar_omissions_stay_explicit_even_after_a_fit(self):
        """Diagnostic gates remain separate and cannot remove certification refusal."""
        result = fit_fiml(rows(), MODEL, heldout_fraction=0.25, seed=11,
                          mnar_sensitivity={"quality": 1.0}, routing_gate={"floor": 1e9})
        self.assertFalse(result.routing_admissible)
        for reason in ("heldout_gate_missing", "mnar_eligibility_validation_missing",
                       "factor_score_below_floor", "validation_not_certified"):
            self.assertIn(reason, result.routing_reasons)

    def test_numeric_helpers_refuse_missing_or_nonfinite_required_values(self):
        """Internal conditional calculations cannot reinterpret missing cells as zero."""
        from auto_router_pool.sem import _number, _observed

        for value in (None, True, float("inf"), "1"):
            with self.subTest(value=value), self.assertRaisesRegex(SEMError, "nonfinite"):
                _number(value, "required")
        with self.assertRaisesRegex(SEMError, "missing_observation"):
            _observed(None, "required")

    def test_holdout_cannot_leave_an_unidentified_training_sample(self):
        """A sufficient full sample does not authorize an undersized training split."""
        sample = [{"a": float(i), "b": float(i), "c": float(i)} for i in range(4)]
        with self.assertRaisesRegex(SEMError, "heldout_leaves_insufficient_training_rows"):
            fit_fiml(sample, MODEL, heldout_fraction=0.25)

    def test_invalid_likelihood_covariance_receives_a_finite_penalty(self):
        """Optimizer exploration of singular or indefinite matrices cannot create evidence."""
        from unittest import mock
        import numpy as np
        from auto_router_pool import sem

        for matrix in (np.diag([-1.0, 1.0, 1.0]), np.zeros((3, 3))):
            with self.subTest(matrix=matrix), mock.patch.object(sem, "_covariance", return_value=matrix):
                value = sem._nll(np.zeros(7), [{"a": 1.0, "b": 1.0, "c": 1.0}],
                                 ("quality",), ("a", "b", "c"), MODEL)
            self.assertEqual(value, 1e100)
        with mock.patch.object(sem.np.linalg, "solve", side_effect=np.linalg.LinAlgError):
            self.assertEqual(sem._nll(np.zeros(7), [{"a": 1.0, "b": 1.0, "c": 1.0}],
                                      ("quality",), ("a", "b", "c"), MODEL), 1e100)

    def test_empty_heldout_rows_remain_missing_and_permissive_floor_does_not_certify(self):
        """No residual is invented for an all-missing holdout; a low floor is insufficient."""
        import numpy as np

        sample = noisy_rows()
        sample.append({"a": None, "b": None, "c": None})
        seed = next(seed for seed in range(1000) if np.random.default_rng(seed).permutation(41)[0] == 40)
        heldout = fit_fiml(sample, MODEL, seed=seed, heldout_fraction=1 / 41)
        self.assertIsNone(heldout.heldout_rmse)
        self.assertIn("heldout_validation_missing", heldout.routing_reasons)
        sample[-1] = {"a": 1.0, "b": None, "c": None}
        singleton = fit_fiml(sample, MODEL, seed=seed, heldout_fraction=1 / 41)
        self.assertIsNotNone(singleton.heldout_rmse)
        self.assertFalse(singleton.routing_admissible)
        permissive = fit_fiml(rows(), MODEL, routing_gate={"floor": -1e9})
        self.assertNotIn("factor_score_below_floor", permissive.routing_reasons)
        self.assertFalse(permissive.routing_admissible)

    def test_invalid_heldout_fraction_is_rejected(self):
        with self.assertRaisesRegex(SEMError, "heldout"):
            fit_fiml(rows(), MODEL, heldout_fraction=0.5)


if __name__ == "__main__":
    unittest.main()
