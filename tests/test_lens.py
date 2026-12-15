import unittest

from auto_router_pool import lens


def export():
    value = {
        "run_id": "run-1",
        "dataset": {"name": "holdout", "revision": "d1"},
        "rubric": {"name": "quality", "revision": "r1", "scale": {"min": 0, "max": 100}},
        "quality_floors": {"code": 70},
        "scores": [{"task_id": "code", "model": "m", "deployment_id": "dep-1",
                    "inference_effort": "high", "score": 80, "sample_count": 5,
                    "uncertainty": {"low": 75, "high": 85}, "missing": False}],
    }
    value["file_hash"] = lens.content_hash(value)
    return value


class LensTest(unittest.TestCase):
    def test_validates_hash_and_provenance(self):
        result = lens.validate(export(), expected_run_id="run-1",
                               expected_dataset={"revision": "d1"},
                               expected_provenance={"m": {"deployment_id": "dep-1", "inference_effort": "high"}})
        self.assertEqual(result.dimensions(), {"m": {"code": 80.0}})
        self.assertEqual(result.quality_floors, {"code": 70})

    def test_tampering_is_refused(self):
        value = export()
        value["scores"][0]["score"] = 1
        with self.assertRaisesRegex(lens.LensScoreError, "file_hash_mismatch"):
            lens.validate(value)

    def test_missing_or_incomparable_scores_fail_closed(self):
        value = export()
        value["scores"][0]["missing"] = True
        value["file_hash"] = lens.content_hash(value)
        with self.assertRaisesRegex(lens.LensScoreError, "quality_floor_unmeasured"):
            lens.floors(lens.validate(value), {"code": 70})

    def test_wrong_deployment_and_missing_solver_inputs_are_refused(self):
        with self.assertRaisesRegex(lens.LensScoreError, "provenance_mismatch"):
            lens.validate(export(), expected_provenance={"m": {"deployment_id": "other"}})
        value = export()
        value.pop("quality_floors")
        value["file_hash"] = lens.content_hash(value)
        with self.assertRaisesRegex(lens.LensScoreError, "quality_floors_missing"):
            lens.validate(value)

    def test_strict_dimensions_keep_each_metric_and_rung_separate(self):
        value = export()
        value["scores"] = [
            {"task_id": task, "model": "m", "deployment_id": dep,
             "inference_effort": effort, "score": score, "sample_count": 5,
             "uncertainty": {"low": score - 2, "high": score + 2}}
            for task, dep, effort, score in (
                ("suit", "dep-1", "high", 80),
                ("done", "dep-1", "high", 70),
                ("follow", "dep-1", "high", 90),
                ("suit", "dep-2", "low", 60),
                ("done", "dep-2", "low", 55),
                ("follow", "dep-2", "low", 65),
            )
        ]
        value["file_hash"] = lens.content_hash(value)
        result = lens.strict_dimensions(
            lens.validate(value),
            {"suitability": "suit", "task_completion": "done", "instruction_adherence": "follow"},
        )
        self.assertEqual(result[("m", "dep-1", "high")]["suitability"]["low"], 78)
        self.assertEqual(result[("m", "dep-2", "low")]["instruction_adherence"]["score"], 65)

    def test_strict_dimensions_refuse_missing_duplicate_and_bad_uncertainty(self):
        value = export()
        value["scores"] = [dict(value["scores"][0], task_id="suit")]
        value["file_hash"] = lens.content_hash(value)
        with self.assertRaisesRegex(lens.LensScoreError, "metric_unmeasured"):
            lens.strict_dimensions(lens.validate(value), {"suitability": "suit", "task_completion": "done"})
        value["scores"] = [dict(value["scores"][0], task_id="suit", uncertainty={"low": 90, "high": 80})]
        value["file_hash"] = lens.content_hash(value)
        with self.assertRaisesRegex(lens.LensScoreError, "metric_uncertainty_invalid"):
            lens.strict_dimensions(lens.validate(value), {"suitability": "suit"})

    def test_independent_file_digest_is_required_when_supplied(self):
        with self.assertRaisesRegex(lens.LensScoreError, "file_hash_unexpected"):
            lens.validate(export(), expected_file_hash="sha256:not-the-export")

    def test_strict_dimensions_refuse_nonfinite_inputs_and_bad_identity(self):
        for field, bad_value, error in (
            ("score", float("nan"), "metric_uncertainty_invalid"),
            ("uncertainty", {"low": 75, "high": float("inf")}, "metric_uncertainty_invalid"),
            ("model", 7, "metric_identity_invalid"),
            ("sample_count", True, "metric_sample_invalid"),
        ):
            value = export()
            value["scores"] = [dict(value["scores"][0], task_id="suit", **{field: bad_value})]
            value["file_hash"] = lens.content_hash(value)
            with self.assertRaisesRegex(lens.LensScoreError, error):
                lens.strict_dimensions(lens.validate(value), {"suitability": "suit"})

    def test_all_ingestion_paths_reject_nonfinite_measurements_and_floors(self):
        """The general loader must be as strict as the routing-dimension adapter."""
        for field, bad, reason in (
            ("score", float("nan"), "metric_uncertainty_invalid"),
            ("score", float("inf"), "metric_uncertainty_invalid"),
            ("score", 10**400, "metric_uncertainty_invalid"),
            ("uncertainty", {"low": 75, "high": 10**400}, "metric_uncertainty_invalid"),
            ("sample_count", True, "metric_sample_invalid"),
            ("uncertainty", {"low": 90, "high": 80}, "metric_uncertainty_invalid"),
            ("deployment_id", ["invalid"], "metric_identity_invalid"),
        ):
            value = export()
            value["scores"][0][field] = bad
            value["file_hash"] = lens.content_hash(value)
            with self.subTest(field=field, bad=bad), self.assertRaisesRegex(lens.LensScoreError, reason):
                lens.validate(value)
        for floor in (float("nan"), float("inf"), True, 10**400):
            value = export()
            value["quality_floors"] = {"code": floor}
            value["file_hash"] = lens.content_hash(value)
            with self.subTest(floor=floor), self.assertRaisesRegex(lens.LensScoreError, "quality_floor_invalid"):
                lens.validate(value)

    def test_ladder_attachment_never_adds_missing_scores(self):
        result = lens.apply_to_ladders({"m": {"high": {"index": 50, "deployment_id": "dep-1"}}}, lens.validate(export()))
        self.assertEqual(result["m"]["high"]["dims"], {"code": 80})


if __name__ == "__main__":
    unittest.main()
