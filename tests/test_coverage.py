import unittest

from auto_router_pool import coverage


def population(**scores):
    """``{model: {task: value}}`` from ``model=dict(task=value)``."""
    return {
        model: {"max": {"index": 50.0, "tasks": dict(tasks)}}
        for model, tasks in scores.items()
    }


def licenced(state, **scores):
    """The same population with AA's open-weight flag on each model."""
    built = population(**scores)
    for model, flag in state.items():
        if flag is not None:
            built[model]["max"]["open_weights"] = flag
    return built


class AuditTest(unittest.TestCase):
    def test_two_fields_that_order_the_models_the_same_are_one_construct(self):
        # ``code`` and ``codeCopy`` are the same numbers under two names: the
        # population cannot tell them apart, so counting both in a tier's vector
        # would count one construct twice.
        population_ = population(
            a={"code": 0.9, "codeCopy": 0.9},
            b={"code": 0.7, "codeCopy": 0.7},
            c={"code": 0.4, "codeCopy": 0.4},
        )
        report = coverage.audit(population_, {"code": "code", "copy": "codeCopy"})
        self.assertEqual(len(report["overlaps"]), 1)
        overlap = report["overlaps"][0]
        self.assertEqual(overlap["constructs"], ["code", "copy"])
        self.assertEqual(overlap["direction"], "same")
        self.assertEqual(overlap["discordant"], 0)
        kept, merged = coverage.distinct({"code": "code", "copy": "codeCopy"}, report)
        self.assertEqual(list(kept), ["code"])
        self.assertEqual(merged["copy"]["into"], "code")

    def test_a_reversed_field_is_the_same_construct_on_the_other_scale(self):
        # A proportion correct and its complement carry identical information.
        population_ = population(
            a={"pass": 0.9, "fail": 0.1},
            b={"pass": 0.7, "fail": 0.3},
            c={"pass": 0.4, "fail": 0.6},
        )
        report = coverage.audit(population_, {"pass": "pass", "fail": "fail"})
        self.assertEqual(report["overlaps"][0]["direction"], "reversed")
        kept, _ = coverage.distinct({"pass": "pass", "fail": "fail"}, report)
        self.assertEqual(list(kept), ["pass"])

    def test_one_discordant_pair_is_enough_to_keep_both(self):
        population_ = population(
            a={"code": 0.9, "other": 0.5},
            b={"code": 0.7, "other": 0.8},
            c={"code": 0.4, "other": 0.3},
        )
        report = coverage.audit(population_, {"code": "code", "other": "other"})
        self.assertEqual(report["overlaps"], [])
        kept, merged = coverage.distinct({"code": "code", "other": "other"}, report)
        self.assertEqual(list(kept), ["code", "other"])
        self.assertEqual(merged, {})

    def test_a_construct_nothing_reported_is_reported_as_missing(self):
        population_ = population(
            a={"code": 0.9}, b={"code": 0.7}, c={"code": 0.4},
        )
        report = coverage.audit(population_, {"code": "code", "agents": "agents"})
        self.assertEqual(report["constructs"]["agents"]["measured"], 0)
        self.assertEqual(report["constructs"]["agents"]["missing"], 3)
        self.assertEqual(report["constructs"]["code"]["measured"], 3)
        # No shared observations means no pair was compared, which is not
        # agreement.
        self.assertEqual(report["overlaps"], [])

    def test_the_audit_splits_every_construct_by_licence(self):
        # A construct scored only on closed models is a coverage gap: the
        # open-weight side of the roster says nothing about it.
        roster = licenced(
            {"a": True, "b": False, "c": None},
            a={"code": 0.9, "ops": 0.2},
            b={"code": 0.7, "ops": 0.5},
            c={"code": 0.4},
        )
        report = coverage.audit(roster, {"code": "code", "ops": "ops"})
        self.assertEqual(report["constructs"]["code"]["open_weight"], 1)
        self.assertEqual(report["constructs"]["code"]["closed"], 1)
        self.assertEqual(report["constructs"]["code"]["unknown_licence"], 1)
        self.assertEqual(report["constructs"]["ops"]["open_weight"], 1)
        self.assertEqual(report["population"], {
            "open_weight": 1, "closed": 1, "unknown_licence": 1,
        })

    def test_a_page_without_the_flag_is_unknown_not_closed(self):
        self.assertIsNone(coverage.open_weight({"max": {"index": 1.0}}))
        self.assertTrue(coverage.open_weight(
            {"max": {"open_weights": True}, "low": {"open_weights": False}}
        ))

    def test_the_best_rung_of_a_model_is_the_observation(self):
        # A model measured twice is one observation: the audit must not read the
        # weaker rung and conclude the two fields disagree.
        population_ = {
            "a": {
                "max": {"index": 60.0, "tasks": {"code": 0.9, "copy": 0.9}},
                "low": {"index": 40.0, "tasks": {"code": 0.2, "copy": 0.9}},
            },
            "b": {
                "max": {"index": 50.0, "tasks": {"code": 0.5, "copy": 0.5}},
            },
            "c": {
                "max": {"index": 40.0, "tasks": {"code": 0.1, "copy": 0.1}},
            },
        }
        report = coverage.audit(population_, {"code": "code", "copy": "copy"})
        self.assertEqual(report["constructs"]["code"]["measured"], 3)
        self.assertEqual(len(report["overlaps"]), 1)


if __name__ == "__main__":
    unittest.main()
