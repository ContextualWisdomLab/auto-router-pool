import subprocess
import tempfile
import unittest
from pathlib import Path

from auto_router_pool import promotion


def plan(**overrides):
    value = {
        "revision": "b" * 40,
        "plan_digest": "sha256:plan",
        "config_digest": "sha256:new",
        "incumbent_revision": "a" * 40,
        "incumbent_config_digest": "sha256:old",
        "promoted_at": "2026-12-06T10:00:00Z",
        "cohort": {"name": "canary", "share": 0.1},
        "stop": {
            "capability_violations": 0,
            "reliability_drop": 0.02,
            "latency_p95_ratio": 1.2,
            "cost_ratio": 1.1,
            "unknown_configured_state": True,
        },
    }
    value.update(overrides)
    return value


def git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True, text=True, check=False,
    )


class PlanTest(unittest.TestCase):
    def test_a_complete_plan_validates(self):
        self.assertEqual(
            promotion.validate_plan(plan())["cohort"]["name"], "canary"
        )

    def test_a_missing_stop_threshold_is_refused(self):
        broken = plan()
        broken["stop"].pop("cost_ratio")
        with self.assertRaisesRegex(promotion.PromotionError, "stop_missing"):
            promotion.validate_plan(broken)

    def test_an_unchanged_digest_cannot_be_promoted(self):
        broken = plan(config_digest="sha256:old")
        with self.assertRaisesRegex(
            promotion.PromotionError, "config_digest_unchanged"
        ):
            promotion.validate_plan(broken)


class CheckoutTest(unittest.TestCase):
    def make_repo(self):
        root = tempfile.mkdtemp()
        git(root, "init", "-q")
        git(root, "config", "user.email", "t@example.com")
        git(root, "config", "user.name", "t")
        Path(root, "a.txt").write_text("one")
        git(root, "add", ".")
        git(root, "commit", "-q", "-m", "one")
        first = git(root, "rev-parse", "HEAD").stdout.strip()
        Path(root, "a.txt").write_text("two")
        git(root, "add", ".")
        git(root, "commit", "-q", "-m", "two")
        second = git(root, "rev-parse", "HEAD").stdout.strip()
        self.addCleanup(lambda: __import__("shutil").rmtree(root, ignore_errors=True))
        return root, first, second

    def test_the_reviewed_revision_and_clean_tree_are_required(self):
        root, first, second = self.make_repo()
        receipt = promotion.checkout_receipt(root, second, first)
        self.assertEqual(receipt["revision"], second)
        self.assertTrue(receipt["fast_forward"])
        with self.assertRaisesRegex(promotion.PromotionError, "revision_mismatch"):
            promotion.checkout_receipt(root, first)
        Path(root, "dirty.txt").write_text("x")
        with self.assertRaisesRegex(promotion.PromotionError, "dirty_checkout"):
            promotion.checkout_receipt(root, second, first)

    def test_a_non_fast_forward_revision_is_refused(self):
        root, first, second = self.make_repo()
        git(root, "checkout", "-q", first)
        with self.assertRaisesRegex(promotion.PromotionError, "not_fast_forward"):
            promotion.checkout_receipt(root, first, second)


class PromoteTest(unittest.TestCase):
    def test_a_changed_incumbent_aborts_before_writing(self):
        calls = []
        result = promotion.promote(
            None, plan(),
            read=lambda client: "someone-else",
            write=lambda client, p: calls.append("write"),
            restore=lambda client, p: calls.append("restore"),
        )
        self.assertFalse(result["applied"])
        self.assertEqual(result["reason"], "incumbent_changed")
        self.assertEqual(calls, [])

    def test_a_readback_mismatch_restores_the_incumbent(self):
        state = {"value": "old", "calls": []}

        def read(client):
            return state["value"]

        def write(client, p):
            state["calls"].append("write")
            state["value"] = "new-but-wrong"

        def restore(client, p):
            state["calls"].append("restore")
            state["value"] = "old"

        reviewed = plan(
            incumbent_config_digest=promotion.config_digest("old"),
            config_digest=promotion.config_digest("new"),
        )
        result = promotion.promote(None, reviewed, read, write, restore)
        self.assertFalse(result["applied"])
        self.assertEqual(result["reason"], "readback_mismatch")
        self.assertTrue(result["restored"])
        self.assertEqual(state["calls"], ["write", "restore"])

    def test_a_matching_readback_is_applied(self):
        state = {"value": "old"}

        def read(client):
            return state["value"]

        def write(client, p):
            state["value"] = "new"

        reviewed = plan(
            incumbent_config_digest=promotion.config_digest("old"),
            config_digest=promotion.config_digest("new"),
        )
        result = promotion.promote(None, reviewed, read, write,
                                   lambda client, p: None)
        self.assertTrue(result["applied"])
        self.assertEqual(result["config_digest"], promotion.config_digest("new"))


class ScheduledReceiptTest(unittest.TestCase):
    def receipt(self, **overrides):
        value = {
            "trigger": "schedule",
            "started_at": "2026-12-06T10:05:00Z",
            "exit_status": 0,
            "revision": plan()["revision"],
            "applied_digest": plan()["config_digest"],
            "readback_digest": plan()["config_digest"],
        }
        value.update(overrides)
        return value

    def test_a_manual_run_is_not_a_scheduled_receipt(self):
        result = promotion.scheduled_receipt(
            [self.receipt(trigger="workflow_dispatch")], plan()
        )
        self.assertFalse(result["verified"])
        self.assertEqual(result["reason"], "no_scheduled_run")

    def test_a_run_before_the_promotion_does_not_count(self):
        result = promotion.scheduled_receipt(
            [self.receipt(started_at="2026-12-06T09:59:00Z")], plan()
        )
        self.assertFalse(result["verified"])

    def test_a_failed_or_stale_scheduled_run_is_not_verified(self):
        for broken in (
            self.receipt(exit_status=1),
            self.receipt(revision="c" * 40),
            self.receipt(applied_digest="sha256:other"),
            self.receipt(readback_digest="sha256:other"),
        ):
            result = promotion.scheduled_receipt([broken], plan())
            self.assertFalse(result["verified"])
            self.assertNotEqual(result["reason"], "ok")

    def test_the_first_scheduled_run_after_promotion_verifies(self):
        result = promotion.scheduled_receipt(
            [
                self.receipt(started_at="2026-12-06T10:01:00Z"),
                self.receipt(started_at="2026-12-06T10:06:00Z"),
            ],
            plan(),
        )
        self.assertTrue(result["verified"])
        self.assertEqual(result["receipt"]["started_at"], "2026-12-06T10:01:00Z")


    def test_first_scheduled_run_uses_instant_not_timestamp_text(self):
        result = promotion.scheduled_receipt(
            [
                self.receipt(started_at="2026-12-06T10:01:00.100Z"),
                self.receipt(started_at="2026-12-06T10:01:00Z", exit_status=1),
            ],
            plan(),
        )
        self.assertFalse(result["verified"])
        self.assertEqual(result["reason"], "exit_status")

    def test_aware_offset_is_ordered_by_same_utc_instant(self):
        result = promotion.scheduled_receipt(
            [
                self.receipt(started_at="2026-12-06T10:01:00Z", exit_status=1),
                self.receipt(started_at="2026-12-06T19:00:30+09:00"),
            ],
            plan(),
        )
        self.assertTrue(result["verified"])

    def test_equal_earliest_receipts_that_conflict_fail_closed(self):
        # 10:01Z and 19:01+09:00 are the same UTC instant.
        receipts = [
            self.receipt(started_at="2026-12-06T10:01:00Z", exit_status=1),
            self.receipt(started_at="2026-12-06T19:01:00+09:00"),
        ]
        result = promotion.scheduled_receipt(receipts, plan())
        self.assertFalse(result["verified"])
        self.assertEqual(result["reason"], "equal_earliest_conflict")

    def test_equal_earliest_conflict_is_order_independent(self):
        # Swapping the two receipts must not change the outcome: the same
        # earliest scheduled-run candidate cannot verify both true and false.
        first = promotion.scheduled_receipt(
            [
                self.receipt(started_at="2026-12-06T10:01:00Z", exit_status=1),
                self.receipt(started_at="2026-12-06T19:01:00+09:00"),
            ],
            plan(),
        )
        second = promotion.scheduled_receipt(
            [
                self.receipt(started_at="2026-12-06T19:01:00+09:00"),
                self.receipt(started_at="2026-12-06T10:01:00Z", exit_status=1),
            ],
            plan(),
        )
        self.assertEqual(first["verified"], second["verified"])
        self.assertEqual(first["reason"], second["reason"])
        self.assertFalse(first["verified"])
        self.assertEqual(first["reason"], "equal_earliest_conflict")

    def test_equal_earliest_receipts_that_agree_verify(self):
        # Both receipts at the same earliest instant read the plan cleanly.
        result = promotion.scheduled_receipt(
            [
                self.receipt(started_at="2026-12-06T10:01:00Z"),
                self.receipt(started_at="2026-12-06T19:01:00+09:00"),
            ],
            plan(),
        )
        self.assertTrue(result["verified"])
        self.assertEqual(result["reason"], "ok")

    def test_equal_earliest_receipts_that_both_fail_report_the_failure(self):
        # Both receipts at the same earliest instant fail; the shared failure
        # reason is reported rather than an order-dependent pick.
        result = promotion.scheduled_receipt(
            [
                self.receipt(started_at="2026-12-06T10:01:00Z", exit_status=1),
                self.receipt(started_at="2026-12-06T19:01:00+09:00", exit_status=1),
            ],
            plan(),
        )
        self.assertFalse(result["verified"])
        self.assertEqual(result["reason"], "exit_status")

    def test_undated_scheduled_row_cannot_be_hidden_by_later_success(self):
        for bad in (None, "invalid", "2026-12-06T10:01:00"):
            with self.subTest(started_at=bad):
                result = promotion.scheduled_receipt(
                    [self.receipt(started_at=bad), self.receipt()], plan()
                )
                self.assertFalse(result["verified"])
                self.assertEqual(result["reason"], "scheduled_start_invalid")

    def test_promotion_time_requires_a_timezone(self):
        with self.assertRaisesRegex(promotion.PromotionError, "promotion_start_invalid"):
            promotion.scheduled_receipt(
                [self.receipt()], plan(promoted_at="2026-12-06T10:00:00")
            )


class CohortTest(unittest.TestCase):
    def metrics(self, **overrides):
        value = {
            "capability_violations": 0,
            "reliability_drop": 0.0,
            "latency_p95_ratio": 1.0,
            "cost_ratio": 1.0,
            "configured": True,
        }
        value.update(overrides)
        return value

    def test_a_clean_cohort_expands(self):
        self.assertEqual(
            promotion.cohort_decision(self.metrics(), plan()["stop"]),
            {"decision": "expand", "breaches": []},
        )

    def test_an_unknown_state_stops_even_without_an_observed_regression(self):
        decision = promotion.cohort_decision(
            self.metrics(configured=False), plan()["stop"]
        )
        self.assertEqual(decision["decision"], "restore")
        self.assertIn("unknown_configured_state", decision["breaches"])

    def test_a_capability_violation_stops_before_expansion(self):
        decision = promotion.cohort_decision(
            self.metrics(capability_violations=1), plan()["stop"]
        )
        self.assertEqual(decision["decision"], "restore")
        self.assertEqual(decision["breaches"], ["capability_violations"])


if __name__ == "__main__":
    unittest.main()
