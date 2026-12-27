"""Regression tests for immutable all-rung psychometric census linking."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from auto_router_pool import psychometrics


POPULATION = {
    "a": {
        "low": {"tasks": {"eval": 10}},
        "high": {"tasks": {"eval": 20}},
    },
    "b": {"max": {"tasks": {"eval": 30}}},
}
SAMPLES = {"a::low", "a::high", "b::max"}
DIMENSIONS = {"quality": "eval"}
UNITS = {"quality": "percent"}
ORIENTATION = {"quality": "higher_is_better"}


class CensusTest(unittest.TestCase):
    """Keep all-rung census identity and evidence receipts explicit."""

    def test_capture_preserves_every_rung_and_receipts(self):
        form = psychometrics.capture_census(
            POPULATION, DIMENSIONS, units=UNITS, orientation=ORIENTATION,
            source={"dataset": "fixture", "revision": "1"},
            expected_samples=SAMPLES,
        )
        self.assertEqual(form["version"], psychometrics.CENSUS_FORM_VERSION)
        self.assertEqual(len(form["samples"]), 3)
        self.assertEqual(set(form["observations"]["quality"]), SAMPLES)
        self.assertEqual(form["observations"]["quality"]["a::low"]["units"], "percent")
        self.assertEqual(form["expected_samples"], sorted(SAMPLES))

    def test_load_requires_explicit_complete_manifest(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "census.json"
            form, status = psychometrics.load_census(
                path, POPULATION, DIMENSIONS, units=UNITS, orientation=ORIENTATION
            )
            self.assertEqual(form, {})
            self.assertIn("manifest", status)
            form, status = psychometrics.load_census(
                path, POPULATION, DIMENSIONS, complete=True,
                expected_samples=SAMPLES, units=UNITS, orientation=ORIENTATION,
            )
            self.assertEqual(status, "captured")
            self.assertEqual(len(form["samples"]), 3)

    def test_existing_census_is_immutable_and_receipt_mismatch_withholds(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "census.json"
            first, status = psychometrics.load_census(
                path, POPULATION, DIMENSIONS, complete=True,
                expected_samples=SAMPLES, units=UNITS, orientation=ORIENTATION,
            )
            self.assertEqual(status, "captured")
            changed, status = psychometrics.load_census(
                path, {"new": {"max": {"tasks": {"eval": 99}}}}, DIMENSIONS,
                complete=True, expected_samples={"new::max"}, units=UNITS,
                orientation=ORIENTATION,
            )
            self.assertEqual(status, "reused")
            self.assertEqual(changed["samples"], first["samples"])
            _, status = psychometrics.load_census(
                path, POPULATION, DIMENSIONS, complete=True,
                expected_samples=SAMPLES, units={"quality": "seconds"},
                orientation=ORIENTATION,
            )
            self.assertIn("receipt_mismatch", status)

    def test_link_uses_base_values_and_exact_rungs(self):
        form = psychometrics.capture_census(
            POPULATION, DIMENSIONS, units=UNITS, orientation=ORIENTATION,
            expected_samples=SAMPLES,
        )
        changed = {
            "a": {
                "low": {"tasks": {"eval": 15}},
                "high": {"tasks": {"eval": 25}},
            },
            "b": {"max": {"tasks": {"eval": 35}}},
        }
        linked, report = psychometrics.link_census(
            changed, DIMENSIONS, form, changed,
            units=UNITS, orientation=ORIENTATION, expected_samples=SAMPLES,
        )
        self.assertEqual(set(linked["a"]), {"low", "high"})
        self.assertEqual(set(linked["b"]), {"max"})
        self.assertEqual(report["withheld"], [])
        self.assertLess(
            linked["a"]["low"]["dims"]["quality"],
            linked["b"]["max"]["dims"]["quality"],
        )

    def test_unknown_units_and_orientation_are_withheld(self):
        form = psychometrics.capture_census(
            POPULATION, DIMENSIONS, orientation=ORIENTATION,
            expected_samples=SAMPLES,
        )
        linked, report = psychometrics.link_census(
            POPULATION, DIMENSIONS, form, POPULATION,
            units={}, orientation=ORIENTATION, expected_samples=SAMPLES,
        )
        self.assertEqual(linked, {})
        self.assertIn("unknown_units", {item["reason"] for item in report["withheld"]})
        form = psychometrics.capture_census(
            POPULATION, DIMENSIONS, units=UNITS, expected_samples=SAMPLES
        )
        _, report = psychometrics.link_census(
            POPULATION, DIMENSIONS, form, POPULATION,
            units=UNITS, orientation={}, expected_samples=SAMPLES,
        )
        self.assertIn("unknown_orientation", {item["reason"] for item in report["withheld"]})

    def test_incomplete_manifest_cannot_be_captured_as_complete(self):
        """A caller's complete flag cannot hide absent or unexpected samples."""
        for manifest in (SAMPLES | {"missing::max"}, {"a::low"}):
            with self.subTest(manifest=manifest), TemporaryDirectory() as folder:
                path = Path(folder) / "census.json"
                form, status = psychometrics.load_census(
                    path, POPULATION, DIMENSIONS, complete=True,
                    expected_samples=manifest, units=UNITS, orientation=ORIENTATION,
                )
                self.assertEqual(form, {})
                self.assertIn("manifest_mismatch", status)
                self.assertFalse(path.exists())

    def test_numeric_inventory_is_not_limited_to_task_shortlist(self):
        """Unselected and nested finite fields remain in the all-field census."""
        population = {"a": {"low": {
            "tasks": {"eval": 10},
            "numeric": {"other": 12},
            "numeric_fields": [{"path": "nested.seconds", "value": 3.5}],
        }}}
        form = psychometrics.capture_census(
            population, {"raw": "other", "latency": "nested.seconds"},
            units={"raw": "points", "latency": "seconds"},
            orientation={"raw": "higher_is_better", "latency": "lower_is_better"},
            expected_samples={"a::low"},
        )
        self.assertEqual(form["observations"]["raw"]["a::low"]["raw"], 12)
        self.assertEqual(form["observations"]["latency"]["a::low"]["oriented"], -3.5)

    def test_tampered_stored_census_is_not_reused(self):
        """The census digest covers samples, raw values and measurement receipts."""
        import json

        with TemporaryDirectory() as folder:
            path = Path(folder) / "census.json"
            form, _ = psychometrics.load_census(
                path, POPULATION, DIMENSIONS, complete=True,
                expected_samples=SAMPLES, units=UNITS, orientation=ORIENTATION,
            )
            form["observations"]["quality"]["a::low"]["raw"] = 999
            path.write_text(json.dumps(form))
            value, status = psychometrics.load_census(
                path, POPULATION, DIMENSIONS, complete=True,
                expected_samples=SAMPLES, units=UNITS, orientation=ORIENTATION,
            )
            self.assertEqual(value, {})
            self.assertIn("digest_mismatch", status)

    def test_current_receipts_and_manifest_cannot_be_borrowed_from_base(self):
        """A current scale needs its own manifest, units and orientation."""
        form = psychometrics.capture_census(
            POPULATION, DIMENSIONS, units=UNITS, orientation=ORIENTATION,
            expected_samples=SAMPLES,
        )
        cases = [
            ({}, "current_manifest_required"),
            ({"expected_samples": SAMPLES}, "current_measurement_receipts_required"),
            ({"expected_samples": SAMPLES, "units": {"quality": "seconds"},
              "orientation": ORIENTATION}, "current_measurement_receipt_mismatch"),
            ({"expected_samples": SAMPLES | {"absent::max"}, "units": UNITS,
              "orientation": ORIENTATION}, "current_manifest_mismatch"),
        ]
        for options, reason in cases:
            with self.subTest(reason=reason):
                linked, report = psychometrics.link_census(
                    POPULATION, DIMENSIONS, form, POPULATION, **options,
                )
                self.assertEqual(linked, {})
                self.assertEqual(report["withheld"][0]["reason"], reason)

    def test_anchor_inversion_is_withheld(self):
        form = psychometrics.capture_census(
            POPULATION, DIMENSIONS, units=UNITS, orientation=ORIENTATION,
            expected_samples=SAMPLES,
        )
        inverted = {
            "a": {
                "low": {"tasks": {"eval": 30}},
                "high": {"tasks": {"eval": 10}},
            },
            "b": {"max": {"tasks": {"eval": 20}}},
        }
        _, report = psychometrics.link_census(
            inverted, DIMENSIONS, form, inverted,
            units=UNITS, orientation=ORIENTATION, expected_samples=SAMPLES,
        )
        self.assertIn("anchor_inversion", {item["reason"] for item in report["withheld"]})


if __name__ == "__main__":
    unittest.main()
