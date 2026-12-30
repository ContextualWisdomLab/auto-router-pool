"""Factor model module: FIML coefficients, fit, Vuong comparison, CTC(M-1).

Reference values in tests/fixtures/factor_model/reference_values.json were
generated once with R lavaan and nonnest2 (versions, input hash, and command
recorded in the fixture).  These tests assert against that fixture; neither
the operating code nor CI depends on R.
"""
import csv
import hashlib
import json
import math
import unittest
from pathlib import Path

import numpy as np

from auto_router_pool import factor_model as fm

FIXTURES = Path(__file__).parent / "fixtures" / "factor_model"
MODELS = {
    "m1": {"g": list("abcdef")},
    "m2": {"g": list("abc"), "h": list("def")},
    "m3": {"g": ["a", "b", "d"], "h": ["c", "e", "f"]},
}


def reference_rows():
    with (FIXTURES / "reference_data.csv").open(newline="") as handle:
        return [
            {k: (float(v) if v else None) for k, v in row.items()}
            for row in csv.DictReader(handle)
        ]


class ReferenceFixtureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads((FIXTURES / "reference_values.json").read_text())
        cls.rows = reference_rows()
        cls.fits = {name: fm.fit_factor_model(cls.rows, spec)
                    for name, spec in MODELS.items()}

    def test_fixture_input_hash_matches(self):
        digest = hashlib.sha256(
            (FIXTURES / "reference_data.csv").read_bytes()).hexdigest()
        self.assertEqual(digest, self.fixture["provenance"]["input_sha256"])

    def test_coefficients_match_lavaan(self):
        for model, fit in self.fits.items():
            by_indicator = {c.indicator: c for c in fit.coefficients}
            for ref in self.fixture["coefficients"][model]:
                if ref["op"] == "=~":
                    coef = by_indicator[ref["rhs"]]
                    self.assertAlmostEqual(coef.loading, ref["est"], delta=2e-3)
                    self.assertAlmostEqual(
                        coef.standardized_loading, ref["std_all"], delta=2e-3)
                    # Expected-information SEs vs lavaan observed-information
                    # SEs: same magnitude, not identical.
                    self.assertAlmostEqual(coef.loading_se, ref["se"], delta=1.5e-2)
                elif ref["op"] == "~~" and ref["lhs"] == ref["rhs"] and ref["lhs"] in by_indicator:
                    self.assertAlmostEqual(
                        by_indicator[ref["lhs"]].residual_variance,
                        ref["est"], delta=2e-3)
                elif ref["op"] == "~1":
                    self.assertAlmostEqual(
                        by_indicator[ref["lhs"]].intercept, ref["est"], delta=2e-3)

    def test_fit_indices_match_lavaan(self):
        for model, fit in self.fits.items():
            ref = self.fixture["fit"][model]
            self.assertAlmostEqual(fit.fit.chi_square, ref["chisq"], delta=0.05)
            self.assertEqual(fit.fit.df, int(ref["df"]))
            self.assertAlmostEqual(fit.fit.cfi, ref["cfi"], delta=2e-3)
            self.assertAlmostEqual(fit.fit.tli, ref["tli"], delta=2e-3)
            self.assertAlmostEqual(fit.fit.rmsea, ref["rmsea"], delta=2e-3)
            self.assertAlmostEqual(fit.fit.rmsea_ci90[0], ref["rmsea.ci.lower"], delta=5e-3)
            self.assertAlmostEqual(fit.fit.rmsea_ci90[1], ref["rmsea.ci.upper"], delta=5e-3)
            self.assertAlmostEqual(fit.fit.srmr, ref["srmr"], delta=2e-3)
            self.assertAlmostEqual(fit.fit.aic, ref["aic"], delta=0.05)
            self.assertAlmostEqual(fit.fit.bic, ref["bic"], delta=0.05)
            self.assertAlmostEqual(fit.fit.log_likelihood, ref["logl"], delta=0.05)

    def test_vuong_matches_nonnest2(self):
        ref = self.fixture["vuong_m2_vs_m3"]
        comparison = fm.compare_models(self.fits["m2"], self.fits["m3"])
        self.assertAlmostEqual(
            comparison.distinguishability_statistic, ref["omega2"], delta=2e-3)
        # Both reject indistinguishability decisively; the exact tail
        # probability depends on the information matrix used for the weights.
        self.assertLess(comparison.distinguishability_p, 1e-4)
        self.assertAlmostEqual(comparison.vuong_z, ref["z"], delta=2e-3)
        self.assertAlmostEqual(comparison.aic_difference, ref["aic_difference"], delta=0.05)
        self.assertAlmostEqual(
            comparison.aic_difference_ci95[0], ref["aic_difference_ci95"][0], delta=0.05)
        self.assertAlmostEqual(
            comparison.aic_difference_ci95[1], ref["aic_difference_ci95"][1], delta=0.05)
        self.assertEqual(comparison.verdict, "model A fits better")


class RecoveryTest(unittest.TestCase):
    def test_loading_recovery_with_missing_patterns(self):
        rng = np.random.default_rng(7)
        eta = rng.normal(size=400)
        loadings = {"a": 0.9, "b": 0.8, "c": 0.7, "d": 0.6}
        rows = []
        for i in range(400):
            row = {k: float(v * eta[i] + rng.normal(scale=math.sqrt(1 - v * v)))
                   for k, v in loadings.items()}
            if i % 5 == 0:
                row["d"] = None
            if i % 3 == 0:
                row["c"] = None
            rows.append(row)
        fit = fm.fit_factor_model(rows, {"g": list(loadings)})
        for coef in fit.coefficients:
            self.assertAlmostEqual(
                coef.standardized_loading, loadings[coef.indicator], delta=0.06)
        self.assertEqual(fit.missing_mechanism, "MAR")
        # Factor score posterior sd grows when indicators are missing.
        full = [fit.factor_scores[i]["g"][1] for i in range(400) if i % 15 == 1]
        sparse = [fit.factor_scores[i]["g"][1] for i in range(400) if i % 15 == 0]
        self.assertLess(np.mean(full), np.mean(sparse))

    def test_single_indicator_factor_is_fixed_and_recorded(self):
        rng = np.random.default_rng(11)
        eta = rng.normal(size=300)
        rows = [{
            "a": float(0.9 * eta[i] + rng.normal(scale=0.44)),
            "b": float(0.8 * eta[i] + rng.normal(scale=0.6)),
            "c": float(0.7 * eta[i] + rng.normal(scale=0.71)),
            "solo": float(rng.normal()),
        } for i in range(300)]
        fit = fm.fit_factor_model(rows, {"g": ["a", "b", "c"], "solo": ["solo"]})
        solo = {c.indicator: c for c in fit.coefficients}["solo"]
        self.assertEqual(solo.loading, 1.0)
        self.assertEqual(solo.residual_variance, 0.0)
        self.assertIn("single indicator", solo.fixed)
        self.assertIn("single-indicator", fit.identification)

    def test_mcar_declaration_contradicted_by_data_is_recorded(self):
        rng = np.random.default_rng(5)
        rows = []
        for i in range(300):
            level = rng.normal()
            rows.append({
                "a": float(level + rng.normal(scale=0.3)),
                "b": float(level + rng.normal(scale=0.3)),
                "c": None if level < 0 else float(level + rng.normal(scale=0.3)),
                "d": float(level + rng.normal(scale=0.3)),
            })
        fit = fm.fit_factor_model(rows, {"g": list("abcd")}, missing_mechanism="MCAR")
        self.assertIn("contradicted", fit.missing_mechanism_basis)

    def test_nested_lrt(self):
        rows = reference_rows()
        restricted = fm.fit_factor_model(rows, MODELS["m1"])
        fuller = fm.fit_factor_model(rows, MODELS["m2"])
        comparison = fm.compare_models(fuller, restricted, nested=True)
        self.assertEqual(comparison.lrt_df, 1)
        self.assertGreater(comparison.lrt_statistic, 100)
        self.assertLess(comparison.lrt_p, 1e-10)


class CtcM1Test(unittest.TestCase):
    def test_single_method_not_identified(self):
        spec = fm.ctc_m1_spec(
            {"code_aa": ("code", "aa"), "reasoning_aa": ("reasoning", "aa")},
            reference_method="aa")
        self.assertFalse(spec.identified)
        self.assertIn("M-1 = 0", spec.identification_note)

    def test_two_traits_two_methods_negative_df(self):
        indicators = {}
        for trait in ("code", "reasoning"):
            indicators[f"{trait}_aa"] = (trait, "aa")
            indicators[f"{trait}_ext"] = (trait, "ext")
        spec = fm.ctc_m1_spec(indicators, reference_method="aa")
        self.assertFalse(spec.identified)
        self.assertIn("degrees of freedom", spec.identification_note)

    def test_three_traits_two_methods_identified_and_fits(self):
        rng = np.random.default_rng(2)
        n = 400
        traits = {t: rng.normal(size=n) for t in ("code", "reasoning", "knowledge")}
        method = rng.normal(size=n)
        rows = []
        for i in range(n):
            row = {}
            for trait, values in traits.items():
                row[f"{trait}_aa"] = float(0.9 * values[i] + rng.normal(scale=0.44))
                row[f"{trait}_ext"] = float(
                    0.8 * values[i] + 0.5 * method[i] + rng.normal(scale=0.33))
            rows.append(row)
        indicators = {}
        for trait in traits:
            indicators[f"{trait}_aa"] = (trait, "aa")
            indicators[f"{trait}_ext"] = (trait, "ext")
        spec = fm.ctc_m1_spec(indicators, reference_method="aa")
        self.assertTrue(spec.identified)
        fit = fm.fit_factor_model(
            rows, spec.model, cross_loadings=spec.cross_loadings,
            fixed_correlations=spec.fixed_correlations)
        self.assertEqual(fit.factor_correlations["code|method:ext"], 0.0)
        self.assertGreaterEqual(fit.fit.df, 0)


class ApaTableTest(unittest.TestCase):
    def test_apa_table_carries_fit_and_note(self):
        fit = fm.fit_factor_model(reference_rows(), MODELS["m2"])
        table = fm.apa_table(fit, table_number=2, title="Two-Factor Model")
        self.assertIn("Table 2", table)
        self.assertIn("CFI = 1.000", table)
        self.assertIn("RMSEA = .000", table)
        self.assertIn("*Note.*", table)
        self.assertIn("FIML", table)


if __name__ == "__main__":
    unittest.main()
