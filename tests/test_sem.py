"""Synthetic tests for identified observed-data FIML evidence."""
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

    def test_asserted_validation_flags_cannot_certify_routing(self):
        result = fit_fiml(
            rows(), MODEL, heldout_fraction=0.25,
            mnar_sensitivity={"quality": 0.0},
            routing_gate={"max_heldout_rmse": 100.0,
                          "mnar_eligibility_stable": True,
                          "measurement_invariance_validated": True},
        )
        self.assertFalse(result.routing_admissible)
        self.assertIn("validation_not_certified", result.routing_reasons)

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

    def test_invalid_heldout_fraction_is_rejected(self):
        with self.assertRaisesRegex(SEMError, "heldout"):
            fit_fiml(rows(), MODEL, heldout_fraction=0.5)
