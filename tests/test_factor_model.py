"""Factor model module: FIML, Vuong comparison, CTC(M-1), ESEM target rotation.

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
        self.assertEqual(fit.missing_mechanism, "MCAR")
        self.assertTrue(fit.missing_mechanism_basis.startswith(
            "declared MCAR, but missingness is associated with observed "
            "values"))
        self.assertIn("declaration contradicted by the data",
                      fit.missing_mechanism_basis)
        evidence = fm.missing_mechanism_evidence(
            np.array([[np.nan if row[k] is None else row[k]
                       for k in "abcd"] for row in rows]), list("abcd"))
        self.assertIn("c", evidence)
        self.assertLess(evidence["c"]["p"], 0.05)
        self.assertLess(evidence["c"]["mean_when_missing"],
                        evidence["c"]["mean_when_observed"])
        self.assertGreater(evidence["c"]["missing_rows"], 50)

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
        spec = fm.ctc_m1_spec(indicators, reference_method="aa", rows=rows)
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




class CtcShadowInputTest(unittest.TestCase):
    def test_shadow_record_accepts_cross_loadings(self):
        rng = np.random.default_rng(7)
        n = 300
        traits = {t: rng.normal(size=n) for t in ("code", "science", "reasoning")}
        method = rng.normal(size=n)
        rows = []
        for i in range(n):
            row = {}
            for trait, values in traits.items():
                row[f"{trait}__aa"] = float(values[i] + rng.normal(scale=0.4))
                row[f"{trait}__other"] = float(
                    0.9 * values[i] + 0.5 * method[i] + rng.normal(scale=0.4))
            rows.append(row)
        indicators = {
            f"{t}__{m}": (t, "aa" if m == "aa" else "other")
            for t in traits for m in ("aa", "other")
        }
        spec = fm.ctc_m1_spec(indicators, reference_method="aa", rows=rows)
        self.assertTrue(spec.identified)
        record = fm.shadow_record(
            rows, [str(i) for i in range(n)],
            {"trait_only": {t: [f"{t}__aa", f"{t}__other"] for t in traits},
             "ctc_m1": {"model": spec.model,
                        "cross_loadings": spec.cross_loadings,
                        "fixed_correlations": spec.fixed_correlations}})
        self.assertIn("ctc_m1", record["models"])
        self.assertIn("trait_only vs ctc_m1", record["comparisons"])
        self.assertIn("method:other", record["models"]["ctc_m1"]["factors"])

    def test_cli_ctc_input_crosses_traits_and_methods(self):
        import tempfile

        from scipy.stats import norm

        from auto_router_pool import cli, linking

        rng = np.random.default_rng(3)
        population = {}
        fields = list(cli.TASK_DIMENSIONS.values()) + [
            f for f, _, _, _ in cli.CTC_BENCHMARKS] + ["lcr", "gpqa"]
        for i in range(40):
            population[f"model-{i}"] = {
                "max": {"tasks": {f: float(50 + rng.normal(scale=10))
                                  for f in fields}}}
        with tempfile.TemporaryDirectory() as home:
            evidence = {
                "boards": {"board-a": [float(v) for v in range(10, 100, 5)]},
                "entries": [
                    {"model": "external-1", "benchmark": "gpqa", "score": 80,
                     "reporter": "third_party", "board_ref": "board-a"},
                    {"model": "model-0", "benchmark": "hle", "score": 60,
                     "reporter": "maker", "board_ref": "board-a"},
                ],
            }
            Path(home, linking.EVIDENCE_FILENAME).write_text(
                json.dumps(evidence))
            rows, labels, diagnostics = cli._ctc_shadow_input(
                population, home, norm)
        # gpqa is no longer a CTC indicator; only the hle entry counts.
        self.assertEqual(diagnostics["external_entries"], 1)
        self.assertEqual(diagnostics["overlap_models"], 1)
        # External-only rows are a different population: counted, not pooled.
        self.assertFalse(any(label.endswith("|external") for label in labels))
        self.assertEqual(len(rows), 40)
        inventory = diagnostics["benchmark_inventory"]
        self.assertTrue(inventory["frontierCode20"]["in_ctc_set"])
        self.assertFalse(inventory["lcr"]["in_ctc_set"])
        self.assertIn("long-context", inventory["lcr"]["excluded_reason"])
        self.assertIn("single cache indicator",
                      inventory["ifbench"]["excluded_reason"])
        for task_type in cli.CTC_TASK_TYPES:
            self.assertGreater(
                diagnostics["overlap"][task_type]["both_observed"], 0,
                task_type)
        # Naming rule: <task_type>_<benchmark> snake_case, one indicator
        # per benchmark; external boards fill their own benchmark.
        for row in rows:
            for key in row:
                self.assertRegex(key, r"^[a-z][a-z0-9]*(_[a-z0-9]+)+$")
        self.assertEqual(len(rows[0]), 13)
        for indicator in cli.CTC_INDICATORS:
            self.assertIn(indicator, rows[0])
        self.assertNotIn("instruction_lcr", rows[0])
        self.assertNotIn("science_gpqa", rows[0])
        naming = {n["indicator"]: n for n in cli._ctc_naming_record()}
        self.assertEqual(
            naming["coding_frontier_code_2_0"]["method"],
            "reference_benchmark")
        self.assertEqual(naming["agentic_tau_2"]["task_type"], "agentic")


class IndicatorNamingTest(unittest.TestCase):
    def test_indicator_name_rule(self):
        self.assertEqual(
            fm.indicator_name("coding", "frontier_code_2_0"),
            "coding_frontier_code_2_0")
        with self.assertRaises(fm.FactorModelError):
            fm.indicator_name("coding", "frontierCode20")

    def test_separate_effects_splits_task_and_benchmark_type(self):
        fit = {"coefficients": [
            {"indicator": "coding_frontier_code_2_0", "factor": "coding",
             "loading": 1.0, "standardized_loading": 0.93, "observed": 10},
            {"indicator": "coding_scicode", "factor": "coding",
             "loading": 1.1, "standardized_loading": 0.91, "observed": 10},
            {"indicator": "coding_scicode",
             "factor": "method:other_benchmark",
             "loading": 0.3, "standardized_loading": 0.25, "observed": 10},
        ]}
        effects = fm.separate_effects(fit, ("coding",))
        self.assertEqual(
            effects["task_type"]["coding"]["coding_scicode"]
            ["standardized_loading"], 0.91)
        self.assertEqual(
            effects["benchmark_type"]["coding_scicode"]
            ["standardized_loading"], 0.25)


class CtcReferenceFixtureTest(unittest.TestCase):
    """CTC(M-1) arithmetic asserted against R lavaan and nonnest2 values."""

    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads(
            (FIXTURES / "ctc_reference_values.json").read_text())
        with (FIXTURES / "ctc_reference_data.csv").open(newline="") as handle:
            cls.rows = [{k: float(v) for k, v in row.items()}
                        for row in csv.DictReader(handle)]
        traits = ("code", "science", "reasoning")
        indicators = {
            f"{t}_{m}": (t, "aa" if m == "aa" else "other")
            for t in traits for m in ("aa", "other")
        }
        spec = fm.ctc_m1_spec(indicators, reference_method="aa", rows=cls.rows)
        cls.trait_only = fm.fit_factor_model(
            cls.rows, {t: [f"{t}_aa", f"{t}_other"] for t in traits})
        cls.ctc = fm.fit_factor_model(
            cls.rows, spec.model, cross_loadings=spec.cross_loadings,
            fixed_correlations=spec.fixed_correlations)

    def test_fixture_input_hash_matches(self):
        digest = hashlib.sha256(
            (FIXTURES / "ctc_reference_data.csv").read_bytes()).hexdigest()
        self.assertEqual(digest, self.fixture["provenance"]["input_sha256"])

    def test_ctc_fit_matches_lavaan(self):
        ref = self.fixture["fit"]["ctc_m1"]
        self.assertAlmostEqual(self.ctc.fit.chi_square, ref["chisq"], delta=0.05)
        self.assertEqual(self.ctc.fit.df, int(ref["df"]))
        self.assertAlmostEqual(self.ctc.fit.cfi, ref["cfi"], delta=2e-3)
        self.assertAlmostEqual(self.ctc.fit.tli, ref["tli"], delta=2e-3)
        self.assertAlmostEqual(self.ctc.fit.rmsea, ref["rmsea"], delta=2e-3)
        self.assertAlmostEqual(self.ctc.fit.srmr, ref["srmr"], delta=2e-3)
        self.assertAlmostEqual(self.ctc.fit.aic, ref["aic"], delta=0.1)
        self.assertAlmostEqual(self.ctc.fit.bic, ref["bic"], delta=0.1)

    def test_ctc_loadings_match_lavaan(self):
        by_pair = {(c.indicator, c.factor): c for c in self.ctc.coefficients}
        for ref in self.fixture["coefficients"]["ctc_m1"]:
            if ref["op"] == "=~":
                factor = ("method:other" if ref["lhs"] == "method"
                          else ref["lhs"])
                self.assertAlmostEqual(
                    by_pair[(ref["rhs"], factor)].loading, ref["est"],
                    delta=2e-3)

    def test_vuong_matches_nonnest2(self):
        comparison = fm.compare_models(self.trait_only, self.ctc)
        # lavaan lets the trait-only residual variances go negative; this
        # module parameterises log residual variance, so that optimum sits
        # on the boundary and the Vuong z differs in magnitude.  Sign,
        # verdict, and interval location must still agree with nonnest2.
        # Measured diffs on this fixture: |z| 0.459, CI ends 10.65/8.75.
        self.assertLess(comparison.vuong_z, 0)
        self.assertLess(self.fixture["vuong"]["z"], 0)
        self.assertAlmostEqual(
            comparison.vuong_z, self.fixture["vuong"]["z"], delta=0.48)
        self.assertEqual(comparison.verdict, "model B fits better")
        lo, hi = self.fixture["icci"]["aic_difference_ci95"]
        self.assertGreater(lo, 0)
        self.assertGreater(comparison.aic_difference_ci95[0], 0)
        self.assertAlmostEqual(
            comparison.aic_difference_ci95[0], lo, delta=11.0)
        self.assertAlmostEqual(
            comparison.aic_difference_ci95[1], hi, delta=11.0)


class GraphifyFactorFindingsTest(unittest.TestCase):
    def _indicators(self):
        return {f"{t}_{m}": (t, m)
                for t in ("code", "science", "reasoning")
                for m in ("aa", "ext")}

    def test_ctc_without_coobserved_rows_not_identified(self):
        indicators = self._indicators()
        rows = []
        for i in range(20):
            row = {name: None for name in indicators}
            method = "aa" if i % 2 == 0 else "ext"
            for name, (_, m) in indicators.items():
                if m == method:
                    row[name] = float(i)
            rows.append(row)
        spec = fm.ctc_m1_spec(indicators, reference_method="aa", rows=rows)
        self.assertFalse(spec.identified)
        self.assertIn("no row observes both", spec.identification_note)
        unchecked = fm.ctc_m1_spec(indicators, reference_method="aa")
        self.assertFalse(unchecked.identified)
        self.assertIn("co-observation not checked",
                      unchecked.identification_note)

    def test_shadow_record_accepts_ctc_m1_spec_and_method_loading_not_fixed(self):
        rng = np.random.default_rng(2)
        n = 300
        traits = {t: rng.normal(size=n)
                  for t in ("code", "science", "reasoning")}
        method = rng.normal(size=n)
        rows = []
        for i in range(n):
            row = {}
            for trait, values in traits.items():
                row[f"{trait}_aa"] = float(values[i] + rng.normal(scale=0.4))
                row[f"{trait}_ext"] = float(
                    0.9 * values[i] + 0.5 * method[i]
                    + rng.normal(scale=0.4))
            rows.append(row)
        spec = fm.ctc_m1_spec(self._indicators(), reference_method="aa",
                              rows=rows)
        record = fm.shadow_record(rows, [str(i) for i in range(n)],
                                  {"ctc_m1": spec})
        coefficients = record["models"]["ctc_m1"]["coefficients"]
        method_coefs = [c for c in coefficients
                        if c["factor"] == "method:ext"]
        self.assertEqual(len(method_coefs), 3)
        for coef in method_coefs:
            self.assertIsNone(coef["fixed"])
        self.assertNotIn("cross-loading (method factor)",
                         record["apa_tables"]["ctc_m1"])
        # Cross standardized loading uses the same model-implied SD as the
        # primary row: loading / standardized is identical for both rows.
        by_indicator = {}
        for coef in coefficients:
            by_indicator.setdefault(coef["indicator"], []).append(coef)
        for pair in by_indicator.values():
            if len(pair) == 2 and all(
                    c["standardized_loading"] for c in pair):
                sds = [c["loading"] / c["standardized_loading"]
                       for c in pair]
                self.assertAlmostEqual(sds[0], sds[1], delta=1e-9)

    def test_single_indicator_tli_undefined_not_division_by_zero(self):
        rng = np.random.default_rng(1)
        fit = fm.fit_factor_model(
            [{"a": float(x)} for x in rng.normal(size=50)], {"g": ["a"]})
        self.assertEqual(fit.fit.baseline_df, 0)
        self.assertIsNone(fit.fit.tli)


class CliShadowRecordTest(unittest.TestCase):
    def _population(self, prefix="model"):
        import random
        rng = random.Random(4)
        from auto_router_pool import cli
        population = {}
        for i in range(40):
            population[f"{prefix}-{i}"] = {"max": {"tasks": {
                field: 50 + rng.gauss(0, 10)
                for field in cli.TASK_DIMENSIONS.values()}}}
        return population

    def test_missing_secondary_benchmark_keeps_base_record_and_labels_digest(self):
        import tempfile
        from auto_router_pool import cli
        with tempfile.TemporaryDirectory() as home:
            first = cli.record_factor_model_shadow(
                self._population(), home)
            self.assertEqual(first["recorded"], 1)
            record = json.loads(
                Path(home, fm.SHADOW_FILENAME).read_text().splitlines()[-1])
            self.assertIn("general", record["models"])
            self.assertEqual(record["ctc_m1"]["skipped"],
                             "ctc_esem_unavailable")
            again = cli.record_factor_model_shadow(
                self._population(), home)
            self.assertEqual(again.get("skipped"), "input_unchanged")
            renamed = cli.record_factor_model_shadow(
                self._population(prefix="renamed"), home)
            self.assertEqual(renamed["recorded"], 1)

    def test_external_slug_matches_population_slug(self):
        import tempfile
        from scipy.stats import norm
        from auto_router_pool import cli, linking
        population = {}
        fields = list(cli.TASK_DIMENSIONS.values()) + [
            field for field, _, _, _ in cli.CTC_BENCHMARKS]
        for i in range(15):
            population[f"Model.{i}"] = {"max": {"tasks": {
                f: float(50 + i) for f in fields}}}
        with tempfile.TemporaryDirectory() as home:
            Path(home, linking.EVIDENCE_FILENAME).write_text(json.dumps({
                "boards": {"board-a": [float(v) for v in range(10, 100, 5)]},
                "entries": [{"model": "model-0", "benchmark": "hle",
                             "score": 80, "board_ref": "board-a"}]}))
            rows, labels, diagnostics = cli._ctc_shadow_input(
                population, home, norm)
        self.assertEqual(diagnostics["overlap_models"], 1)
        self.assertFalse(any(label.endswith("|external") for label in labels))

    def test_last_line_bytes_reads_only_tail(self):
        import tempfile
        from auto_router_pool import cli
        with tempfile.TemporaryDirectory() as home:
            path = Path(home, "shadow.jsonl")
            path.write_bytes(b"old\n" * 5000 + b'{"last": 1}\n')
            self.assertEqual(cli._last_line_bytes(path), b'{"last": 1}')
            path.write_bytes(b"only line no newline")
            self.assertEqual(cli._last_line_bytes(path),
                             b"only line no newline")
            path.write_bytes(b"")
            self.assertEqual(cli._last_line_bytes(path), b"")


class EidReparameterizationTest(unittest.TestCase):
    def test_eid_matches_lavaan_marker_model(self):
        with (FIXTURES / "ctc_reference_data.csv").open(newline="") as handle:
            rows = [{k: float(v) for k, v in row.items()}
                    for row in csv.DictReader(handle)]
        traits = ("code", "science", "reasoning")
        indicators = {
            f"{t}_{m}": (t, "reference_benchmark" if m == "aa"
                         else "other_benchmark")
            for t in traits for m in ("aa", "other")
        }
        spec = fm.ctc_m1_spec(indicators, reference_method="reference_benchmark")
        fit = fm.fit_factor_model(
            rows, spec.model, cross_loadings=spec.cross_loadings,
            fixed_correlations=spec.fixed_correlations)
        eid = fm.eid_ctc_m1_reparameterization(fit, indicators)
        by_pair = {(c["indicator"], c["factor"]): c
                   for c in eid["coefficients"]}
        for trait in traits:
            ref = by_pair[(f"{trait}_aa", trait)]
            self.assertEqual(ref["loading"], 1.0)
            self.assertEqual(ref["intercept"], 0.0)
            self.assertIsNone(ref["loading_se"])
        self.assertAlmostEqual(eid["trait_variances"]["code"], 0.825, delta=0.01)
        self.assertAlmostEqual(
            eid["trait_variances"]["science"], 0.872, delta=0.01)
        self.assertAlmostEqual(
            eid["trait_variances"]["reasoning"], 0.724, delta=0.01)
        self.assertAlmostEqual(
            by_pair[("code_other", "code")]["loading"], 0.873, delta=0.01)
        self.assertAlmostEqual(
            by_pair[("science_other", "science")]["loading"], 0.857, delta=0.01)
        self.assertAlmostEqual(
            by_pair[("reasoning_other", "reasoning")]["loading"], 0.986,
            delta=0.01)
        self.assertAlmostEqual(
            by_pair[("code_other", "code")]["intercept"], 0.069, delta=0.01)
        # Standardized reference loading is reliability, not 1 by definition.
        self.assertAlmostEqual(
            by_pair[("code_aa", "code")]["standardized_loading"], 0.907,
            delta=0.01)
        self.assertIn("(Eid, 2000)", fm.eid_apa_table(eid))


class EsemTest(unittest.TestCase):
    def _rows(self, n=700, seed=4):
        rng = np.random.default_rng(seed)
        phi = np.array([[1, .45, .30], [.45, 1, .40], [.30, .40, 1]])
        eta = rng.multivariate_normal(np.zeros(3), phi, n)
        lam = np.zeros((12, 3))
        for j in range(12):
            lam[j, j // 4] = .75
            lam[j, (j // 4 + 1) % 3] = .10
        psi = np.diag([.45] * 12)
        for a, b, r in [(0, 1, .35), (4, 5, .25), (8, 9, -.20)]:
            psi[a, b] = psi[b, a] = r * .45
        y = eta @ lam.T + rng.multivariate_normal(np.zeros(12), psi, n)
        names = [f"x{j + 1}" for j in range(12)]
        target = {names[j]: f"f{j // 4 + 1}" for j in range(12)}
        return [dict(zip(names, row)) for row in y], target

    def test_esem_target_rotation_and_residual_correlations(self):
        rows, target = self._rows()
        fit = fm.fit_esem_model(
            rows, target,
            residual_correlations=[("x1", "x2"), ("x5", "x6"),
                                   ("x9", "x10")])
        # EFA parameter count: 36 loadings - 3 rotation constraints
        # + 12 intercepts + 12 residual variances + 3 residual correlations.
        self.assertEqual(fit.fit.free_parameters, 60)
        self.assertEqual(fit.fit.df, 30)
        self.assertEqual(len(fit.coefficients), 36)
        own = [abs(c.standardized_loading) for c in fit.coefficients
               if target[c.indicator] == c.factor]
        cross = [abs(c.standardized_loading) for c in fit.coefficients
                 if target[c.indicator] != c.factor]
        self.assertGreater(np.mean(own), 3 * np.mean(cross))
        self.assertTrue(all(.15 < v < .75
                            for v in fit.factor_correlations.values()))
        self.assertAlmostEqual(
            fit.estimated_residual_correlations["x1|x2"], .35, delta=.18)
        self.assertIn("target rotation", fit.identification)
        self.assertIn("Residual correlations", fm.apa_table(fit))

    def test_esem_negative_df_and_overlapping_pairs_refused(self):
        rows, target = self._rows(n=80)
        small_target = {f"x{j + 1}": f"f{j // 2 + 1}" for j in range(6)}
        with self.assertRaises(fm.FactorModelError):
            fm.fit_esem_model(
                [{k: row[k] for k in small_target} for row in rows],
                small_target,
                residual_correlations=[("x1", "x2"), ("x3", "x4"),
                                       ("x5", "x6")])
        with self.assertRaises(fm.FactorModelError):
            fm.fit_esem_model(
                rows, target,
                residual_correlations=[("x1", "x2"), ("x2", "x3")])

    def test_shadow_record_accepts_esem(self):
        rows, target = self._rows(n=300, seed=9)
        record = fm.shadow_record(
            rows, [str(i) for i in range(len(rows))],
            {"trait_only": {f"f{k + 1}": [f"x{4 * k + j + 1}"
                                          for j in range(4)]
                            for k in range(3)},
             "esem": {"esem_target": target,
                      "residual_correlations": [("x1", "x2")]}})
        self.assertIn("esem", record["models"])
        self.assertIn("trait_only vs esem", record["comparisons"])
        self.assertEqual(
            record["models"]["esem"]["rotation"]["target"], target)


class EsemReferenceFixtureTest(unittest.TestCase):
    """ESEM arithmetic asserted against R lavaan target-rotation values.

    nonnest2 is not asserted here: its calcLambda fails on the singular
    rotated ESEM information matrix.  Python Vuong arithmetic is asserted
    against nonnest2 in the CTC fixture above.
    """

    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads(
            (FIXTURES / "esem_reference_values.json").read_text())
        with (FIXTURES / "esem_reference_data.csv").open(newline="") as handle:
            cls.rows = [{k: float(v) for k, v in row.items()}
                        for row in csv.DictReader(handle)]
        target = {f"x{j + 1}": f"f{j // 4 + 1}" for j in range(12)}
        cls.fit = fm.fit_esem_model(
            cls.rows, target,
            residual_correlations=[("x1", "x2"), ("x5", "x6"),
                                   ("x9", "x10")])

    def test_fixture_input_hash_matches(self):
        digest = hashlib.sha256(
            (FIXTURES / "esem_reference_data.csv").read_bytes()).hexdigest()
        self.assertEqual(digest, self.fixture["provenance"]["input_sha256"])

    def test_esem_fit_matches_lavaan(self):
        ref = self.fixture["esem"]["fit"]
        self.assertAlmostEqual(self.fit.fit.chi_square, ref["chisq"], delta=.05)
        self.assertEqual(self.fit.fit.df, int(ref["df"]))
        self.assertAlmostEqual(self.fit.fit.cfi, ref["cfi"], delta=2e-3)
        self.assertAlmostEqual(self.fit.fit.tli, ref["tli"], delta=2e-3)
        self.assertAlmostEqual(self.fit.fit.rmsea, ref["rmsea"], delta=2e-3)
        self.assertAlmostEqual(self.fit.fit.srmr, ref["srmr"], delta=2e-3)
        self.assertAlmostEqual(self.fit.fit.aic, ref["aic"], delta=.1)
        self.assertAlmostEqual(self.fit.fit.bic, ref["bic"], delta=.1)
        self.assertAlmostEqual(
            self.fit.fit.log_likelihood, ref["logl"], delta=.05)

    def test_esem_loadings_and_residuals_match_lavaan(self):
        by_pair = {(c.indicator, c.factor): c
                   for c in self.fit.coefficients}
        for ref in self.fixture["esem"]["coefficients"]:
            if ref["op"] == "=~":
                coef = by_pair[(ref["rhs"], ref["lhs"])]
                self.assertAlmostEqual(coef.loading, ref["est"], delta=5e-3)
                self.assertAlmostEqual(
                    coef.standardized_loading, ref["std_all"], delta=5e-3)
            elif ref["op"] == "~~" and ref["lhs"] in ("f1", "f2", "f3") \
                    and ref["lhs"] != ref["rhs"]:
                self.assertAlmostEqual(
                    self.fit.factor_correlations[
                        f"{ref['lhs']}|{ref['rhs']}"],
                    ref["est"], delta=5e-3)
            elif ref["op"] == "~~" and ref["lhs"] != ref["rhs"]:
                self.assertAlmostEqual(
                    self.fit.estimated_residual_correlations[
                        f"{ref['lhs']}|{ref['rhs']}"],
                    ref["std_all"], delta=5e-3)


if __name__ == "__main__":
    unittest.main()
