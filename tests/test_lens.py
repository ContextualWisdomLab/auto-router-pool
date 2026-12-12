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

    def test_ladder_attachment_never_adds_missing_scores(self):
        result = lens.apply_to_ladders({"m": {"high": {"index": 50, "deployment_id": "dep-1"}}}, lens.validate(export()))
        self.assertEqual(result["m"]["high"]["dims"], {"code": 80})


if __name__ == "__main__":
    unittest.main()
