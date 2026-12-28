"""Exercise independent evidence pins, sibling coverage and task anchor programs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from auto_router_pool import lens, quality_evidence as quality


METRICS = {name: name + "-task" for name in quality.REQUIRED_METRICS}


def evidence(values):
    """Build exact deployment/rung measurements without a model-name shortcut."""
    return quality.Evidence(
        METRICS,
        {key: {metric: {"low": score, "score": score, "high": score}
               for metric, score in scores.items()} for key, scores in values.items()},
        "sha256:pinned", {"name": "holdout", "revision": "d1"},
        {"name": "outcome", "revision": "r1"},
    )


class QualityEvidenceTest(unittest.TestCase):
    """Keep missing evidence and conflicting deployments visible to the solver."""

    def test_anchors_include_unroutable_population_and_ties(self):
        data = evidence({
            ("cheap", "a", "low"): {metric: 70 for metric in METRICS},
            ("offline", "b", "high"): {metric: 90 for metric in METRICS},
            ("tied", "c", "max"): {metric: 90 for metric in METRICS},
            ("near", "d", "high"): {metric: 87 for metric in METRICS},
        })
        floors, anchors = quality.anchor_floors(data)
        self.assertEqual(floors, dict.fromkeys(METRICS, 87))
        for receipt in anchors.values():
            self.assertEqual(receipt["resolution"], 3)
            self.assertEqual(receipt["models"], [["offline", "b", "high"], ["tied", "c", "max"]])

    def test_task_matrix_reports_uncovered_and_overlapping_constructs(self):
        report = quality.task_coverage(
            {"code": "coding", "unused": "extra"},
            {"auto": {"CODE": ("code",), "OPS": ("code", "unknown")}},
            ("coding", "automation"),
        )
        self.assertEqual(report["unmapped_benchmarks"], ["automation"])
        self.assertEqual(report["unused_constructs"], ["unused"])
        self.assertEqual(report["overlap"], ["code"])
        self.assertEqual(report["unknown_constructs"][0]["dimension"], "unknown")
        self.assertFalse(report["mece_verified"])

    def test_task_anchors_preserve_all_rungs_and_independent_winners(self):
        ladders = {
            "a": {"low": {"dims": {"code": 70, "instruction": 95}},
                  "high": {"dims": {"code": 90, "instruction": 85}}},
            "offline": {"max": {"dims": {"code": 98, "instruction": 90}}},
        }
        floors, anchors = quality.dimension_anchors(ladders)
        self.assertEqual(anchors["code"]["models"], [["offline", "", "max"]])
        self.assertEqual(anchors["instruction"]["models"], [["a", "", "low"]])
        self.assertEqual(floors, {"code": 90, "instruction": 90})
        with self.assertRaisesRegex(quality.QualityEvidenceError, "invalid"):
            quality.dimension_anchors({"a": {"low": {"dims": {"code": True}}}})

    def test_constant_roster_has_no_fabricated_resolution(self):
        floors, _ = quality.anchor_floors(evidence({("m", "d", "high"): dict.fromkeys(METRICS, 80)}))
        self.assertEqual(floors, dict.fromkeys(METRICS, 80))

    def test_anchor_refuses_missing_nonfinite_or_failed_program(self):
        for data in (evidence({}), evidence({("m", "d", "high"): dict.fromkeys(METRICS, float("nan"))})):
            with self.subTest(data=data), self.assertRaisesRegex(quality.QualityEvidenceError, "unmeasured"):
                quality.anchor_floors(data)
        data = evidence({("m", "d", "high"): dict.fromkeys(METRICS, 80)})
        with patch.object(quality, "linprog", return_value=SimpleNamespace(success=False)):
            with self.assertRaisesRegex(quality.QualityEvidenceError, "solver_failed"):
                quality.anchor_floors(data)
        with patch.object(quality, "linprog", side_effect=ValueError("invalid")):
            with self.assertRaisesRegex(quality.QualityEvidenceError, "solver_failed"):
                quality.anchor_floors(data)

    def test_independent_attachment_preserves_aggregate_axis(self):
        """New evaluation dimensions supplement, rather than replace, AA quality."""
        data = evidence({("m", "a", "high"): dict.fromkeys(METRICS, 80)})
        attached, _ = quality.attach(
            {"m": {"high": {"index": 50}}},
            [{"model_name": "m", "model_info": {"id": "a"}}], data,
        )
        self.assertEqual(attached["m"]["high"]["dims"]["intel"], 50)
        self.assertTrue(set(METRICS) <= set(attached["m"]["high"]["dims"]))

    def test_every_live_sibling_must_be_measured_at_exact_effort(self):
        original = {"m": {"high": {"index": 50, "dims": {"code": 42, "suitability": 999}},
                          "low": {"index": 40}}}
        rows = [{"model_name": "m", "model_info": {"id": dep}} for dep in ("a", "b")]
        data = evidence({("m", "a", "high"): dict.fromkeys(METRICS, 80)})
        attached, report = quality.attach(original, rows, data)
        self.assertEqual(attached["m"]["high"]["dims"], {"code": 42})
        self.assertEqual(report["measured_rungs"], 0)
        self.assertEqual(original["m"]["high"]["dims"]["suitability"], 999)
        data = evidence({("m", dep, "high"): dict.fromkeys(METRICS, score) for dep, score in (("a", 80), ("b", 73))})
        attached, report = quality.attach(original, rows, data)
        self.assertEqual(attached["m"]["high"]["dims"]["suitability"], 73)
        self.assertNotIn("suitability", attached["m"]["low"]["dims"])
        self.assertEqual(report["measured_rungs"], 1)

    def test_blocked_sibling_excluded_but_missing_identity_not_borrowed(self):
        data = evidence({("m", "a", "high"): dict.fromkeys(METRICS, 80)})
        rows = [{"model_name": "m", "model_info": {"id": "a"}},
                {"model_name": "m", "model_info": {"id": "b", "blocked": True}}]
        ladders = {"m": {"high": {}}}
        self.assertEqual(quality.attach(ladders, rows, data)[1]["measured_rungs"], 1)
        rows.append({"model_name": "m", "model_info": None})
        self.assertEqual(quality.attach(ladders, rows, data)[1]["measured_rungs"], 0)
        with self.assertRaisesRegex(quality.QualityEvidenceError, "bound_invalid"):
            quality.attach(ladders, rows[:1], evidence({("m", "a", "high"): dict.fromkeys(METRICS, float("inf"))}))

    def test_config_requires_independent_digest_and_semantic_dimensions(self):
        with TemporaryDirectory() as directory:
            home = Path(directory)
            payload = {
                "run_id": "r", "dataset": {"name": "holdout", "revision": "d1"},
                "rubric": {"name": "outcome", "revision": "r1"},
                "quality_floors": {"unused": 1},
                "scores": [{"task_id": task, "model": "m", "deployment_id": "a",
                            "inference_effort": "high", "score": 80, "sample_count": 10,
                            "uncertainty": {"low": 75, "high": 85}} for task in METRICS.values()],
            }
            payload["file_hash"] = lens.content_hash(payload)
            (home / "scores.json").write_text(json.dumps(payload))
            config = {"export": "scores.json", "file_hash": payload["file_hash"], "metrics": METRICS,
                      "dataset": payload["dataset"], "rubric": payload["rubric"]}
            path = home / "config.json"
            path.write_text(json.dumps(config))
            self.assertEqual(quality.load(path).digest, payload["file_hash"])
            path.write_text(json.dumps({**config, "export": str(home / "scores.json")}))
            self.assertEqual(quality.load(path).digest, payload["file_hash"])
            for changes, error in (({"file_hash": "sha256:other"}, "file_hash_unexpected"),
                                   ({"file_hash": ""}, "quality_identity_unpinned"),
                                   ({"export": None}, "quality_identity_unpinned"),
                                   ({"dataset": []}, "dataset_identity_missing"),
                                   ({"rubric": None}, "rubric_identity_missing"),
                                   ({"metrics": {"a": "a", "b": "b", "c": "c"}}, "independent_metrics_missing"),
                                   ({"dataset": {}}, "dataset_identity_missing"),
                                   ({"metrics": dict(METRICS, concision="brief")}, "concision")):
                with self.subTest(changes=changes):
                    path.write_text(json.dumps(dict(config, **changes)))
                    with self.assertRaisesRegex(quality.QualityEvidenceError, error):
                        quality.load(path)
            path.write_text("[]")
            with self.assertRaisesRegex(quality.QualityEvidenceError, "quality_config_invalid"):
                quality.load(path)
            path.write_text("{")
            with self.assertRaisesRegex(quality.QualityEvidenceError, "unreadable"):
                quality.load(path)


if __name__ == "__main__":
    unittest.main()
