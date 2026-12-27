import itertools
import random
import subprocess
import tempfile
import unittest
from datetime import datetime
from fractions import Fraction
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

    def test_an_unreadable_promotion_time_is_refused(self):
        for bad in ("2026-12-06T10:00:00", "invalid", "2026-12-06",
                    "2026-12-06T10:00:00.5", 1796551200, ["2026-12-06T10:00:00Z"]):
            with self.subTest(promoted_at=bad):
                with self.assertRaisesRegex(
                    promotion.PromotionError, "promotion_start_invalid"
                ):
                    promotion.validate_plan(plan(promoted_at=bad))

    def test_a_promotion_time_with_an_offset_validates(self):
        for good in ("2026-12-06T10:00:00Z", "2026-12-06T19:00:00+09:00",
                     "2026-12-06T10:00:00.0000001Z"):
            with self.subTest(promoted_at=good):
                self.assertEqual(
                    promotion.validate_plan(plan(promoted_at=good))["promoted_at"],
                    good,
                )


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

    def test_an_unreadable_promotion_time_aborts_before_any_side_effect(self):
        for bad in ("2026-12-06T10:00:00", "invalid"):
            with self.subTest(promoted_at=bad):
                calls = []
                with self.assertRaisesRegex(
                    promotion.PromotionError, "promotion_start_invalid"
                ):
                    promotion.promote(
                        None,
                        plan(
                            promoted_at=bad,
                            incumbent_config_digest=promotion.config_digest("old"),
                            config_digest=promotion.config_digest("new"),
                        ),
                        read=lambda client: calls.append("read") or "old",
                        write=lambda client, p: calls.append("write"),
                        restore=lambda client, p: calls.append("restore"),
                    )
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
        self.assertEqual(first, second)
        self.assertIsNone(first["receipt"])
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

    def test_sub_microsecond_starts_keep_their_exact_order(self):
        # .0000001Z is earlier than .0000009Z; truncating to microseconds (as
        # datetime.fromisoformat does on 3.11+) would make them one instant, and
        # 3.10 refuses them. The earlier failure must win in either input order.
        early = self.receipt(started_at="2026-12-06T10:01:00.0000001Z",
                             exit_status=1)
        late = self.receipt(started_at="2026-12-06T10:01:00.0000009Z")
        for order in ((early, late), (late, early)):
            with self.subTest(first=order[0]["started_at"]):
                result = promotion.scheduled_receipt(list(order), plan())
                self.assertFalse(result["verified"])
                self.assertEqual(result["reason"], "exit_status")
                self.assertEqual(result["receipt"], early)

    def test_an_earlier_success_is_not_overridden_by_a_later_failure(self):
        early = self.receipt(started_at="2026-12-06T10:01:00.0000001Z")
        late = self.receipt(started_at="2026-12-06T10:01:00.0000009Z",
                            exit_status=1)
        for order in ((early, late), (late, early)):
            result = promotion.scheduled_receipt(list(order), plan())
            self.assertTrue(result["verified"])
            self.assertEqual(result["receipt"], early)

    def test_sub_microsecond_fractions_are_exact_across_notations(self):
        # 0.1 s written three ways is one instant; they agree, so they verify.
        result = promotion.scheduled_receipt(
            [
                self.receipt(started_at="2026-12-06T10:01:00.1Z"),
                self.receipt(started_at="2026-12-06T10:01:00,100000000Z"),
                self.receipt(started_at="2026-12-06T19:01:00.1000000+09:00"),
            ],
            plan(),
        )
        self.assertTrue(result["verified"])

    def test_the_promotion_boundary_is_exact_below_a_microsecond(self):
        promoted = "2026-12-06T10:00:00.0000009Z"
        before = self.receipt(started_at="2026-12-06T10:00:00.0000001Z")
        at = self.receipt(started_at="2026-12-06T10:00:00.0000009Z")
        after = self.receipt(started_at="2026-12-06T10:00:01Z")
        self.assertEqual(
            promotion.scheduled_receipt([before], plan(promoted_at=promoted))["reason"],
            "no_scheduled_run",
        )
        self.assertEqual(
            promotion.scheduled_receipt([at], plan(promoted_at=promoted))["receipt"],
            at,
        )
        # A run that began before the promotion is ignored, not a failure.
        self.assertEqual(
            promotion.scheduled_receipt(
                [before, after], plan(promoted_at=promoted)
            )["receipt"],
            after,
        )
        self.assertEqual(
            promotion.scheduled_receipt(
                [self.receipt(started_at="2026-12-06T10:00:00.0000009Z")],
                plan(promoted_at="2026-12-06T10:00:00.0000001Z"),
            )["receipt"]["started_at"],
            "2026-12-06T10:00:00.0000009Z",
        )

    def test_an_unsupported_fraction_notation_is_an_invalid_start(self):
        for bad in ("20261206T100100.5Z", "2026-12-06T10:01.5Z",
                    "2026-12-06T10:01:00.Z", "2026-12-06T10:01:00.5.5Z",
                    "2026-12-06T10:01:00.٥Z"):
            with self.subTest(started_at=bad):
                result = promotion.scheduled_receipt(
                    [self.receipt(started_at=bad), self.receipt()], plan()
                )
                self.assertFalse(result["verified"])
                self.assertEqual(result["reason"], "scheduled_start_invalid")

    def test_a_fraction_inside_the_utc_offset_is_an_invalid_start(self):
        # 10:01:00+01:00:00.5 is 09:00:59.5Z. Reading ".5" as a fraction of the
        # time of day and "+01:00:00" as the offset gave 09:01:00.5Z, one second
        # late, which moved a run across the promotion boundary.
        promoted = "2026-12-06T09:01:00Z"
        for bad in ("2026-12-06T10:01:00+01:00:00.5",
                    "2026-12-06T10:01:00-01:00:00,5",
                    "2026-12-06T10:01:00.5+01:00:00.5",
                    "2026-12-06T10:01:00Z.5"):
            with self.subTest(started_at=bad):
                result = promotion.scheduled_receipt(
                    [self.receipt(started_at=bad), self.receipt()],
                    plan(promoted_at=promoted),
                )
                self.assertFalse(result["verified"])
                self.assertEqual(result["reason"], "scheduled_start_invalid")
                self.assertIsNone(result["receipt"])
                with self.assertRaisesRegex(
                    promotion.PromotionError, "promotion_start_invalid"
                ):
                    promotion.validate_plan(plan(promoted_at=bad))

    def test_an_offset_with_whole_seconds_is_read_exactly(self):
        # Offset seconds are part of the grammar: 10:01:00+01:00:30 is 09:00:30Z.
        early = self.receipt(started_at="2026-12-06T10:01:00+01:00:30",
                             exit_status=1)
        late = self.receipt(started_at="2026-12-06T09:00:31Z")
        for order in ((early, late), (late, early)):
            result = promotion.scheduled_receipt(
                list(order), plan(promoted_at="2026-12-06T09:00:30Z")
            )
            self.assertFalse(result["verified"])
            self.assertEqual(result["reason"], "exit_status")
            self.assertEqual(result["receipt"], early)

    def test_the_instant_matches_an_independent_calculation(self):
        # The oracle is integer arithmetic on the fields that built the text, not
        # a second parse of it: whole UTC seconds plus the fraction as a ratio.
        rng = random.Random(1028)
        for _ in range(300):
            wall = datetime(2026, rng.randint(1, 12), rng.randint(1, 28),
                            rng.randint(0, 23), rng.randint(0, 59),
                            rng.randint(0, 59))
            digits = "".join(rng.choice("0123456789")
                             for _ in range(rng.randint(0, 12)))
            text = wall.isoformat()
            if digits:
                text += rng.choice(".,") + digits
            if rng.random() < 0.2:
                text += "Z"
                offset = 0
            else:
                sign = rng.choice((1, -1))
                hours, minutes, seconds = (rng.randint(0, 23), rng.randint(0, 59),
                                           rng.randint(0, 59))
                text += "%s%02d:%02d" % ("+" if sign > 0 else "-", hours, minutes)
                if rng.random() < 0.5:
                    text += ":%02d" % seconds
                else:
                    seconds = 0
                offset = sign * (hours * 3600 + minutes * 60 + seconds)
            local = int((wall - datetime(1970, 1, 1)).total_seconds())
            expected = Fraction(local - offset)
            if digits:
                expected += Fraction(int(digits), 10 ** len(digits))
            with self.subTest(text=text):
                self.assertEqual(promotion._instant(text), expected)

    def test_a_malformed_receipt_row_fails_closed_in_any_position(self):
        good = self.receipt()
        for bad in (None, "row", 1, [], ()):
            for rows in ([bad, good], [good, bad], [bad]):
                with self.subTest(rows=repr(rows)):
                    result = promotion.scheduled_receipt(rows, plan())
                    self.assertFalse(result["verified"])
                    self.assertEqual(result["reason"], "scheduled_receipt_invalid")
                    self.assertIsNone(result["receipt"])

    def test_a_receipt_collection_that_is_not_iterable_fails_closed(self):
        for bad in (5, object()):
            result = promotion.scheduled_receipt(bad, plan())
            self.assertFalse(result["verified"])
            self.assertEqual(result["reason"], "scheduled_receipt_invalid")

    def test_no_receipts_is_no_scheduled_run(self):
        for empty in (None, [], ()):
            self.assertEqual(
                promotion.scheduled_receipt(empty, plan())["reason"],
                "no_scheduled_run",
            )

    def test_a_non_scheduled_row_may_be_a_different_shape_of_dict(self):
        result = promotion.scheduled_receipt(
            [{"trigger": "workflow_dispatch"}, self.receipt()], plan()
        )
        self.assertTrue(result["verified"])

    def test_equal_earliest_failures_with_different_causes_lose_none(self):
        exit_failed = self.receipt(started_at="2026-12-06T10:01:00Z", exit_status=1)
        stale = self.receipt(started_at="2026-12-06T19:01:00+09:00",
                             revision="c" * 40,
                             readback_digest="sha256:other")
        results = [
            promotion.scheduled_receipt(list(order), plan())
            for order in itertools.permutations([exit_failed, stale])
        ]
        self.assertEqual(results[0], results[1])
        self.assertFalse(results[0]["verified"])
        self.assertEqual(results[0]["reason"],
                         "exit_status+revision+readback_digest")
        self.assertIsNone(results[0]["receipt"])

    def test_equal_earliest_ties_ignore_input_order_in_every_permutation(self):
        ok_utc = self.receipt(started_at="2026-12-06T10:01:00Z")
        ok_offset = self.receipt(started_at="2026-12-06T19:01:00+09:00")
        failed = self.receipt(started_at="2026-12-06T10:01:00.0Z", exit_status=2)
        stale = self.receipt(started_at="2026-12-06T05:01:00-05:00",
                             applied_digest="sha256:other")
        for name, group in {
            "all ok": [ok_utc, ok_offset],
            "ok and failed": [ok_utc, failed],
            "ok failed stale": [ok_offset, failed, stale],
            "failed and stale": [failed, stale],
        }.items():
            with self.subTest(group=name):
                results = [
                    promotion.scheduled_receipt(list(order), plan())
                    for order in itertools.permutations(group)
                ]
                self.assertTrue(all(result == results[0] for result in results))

    def test_the_result_is_a_function_of_the_receipt_set_not_its_order(self):
        # Property check against an oracle: the verdict is "verified" exactly
        # when every receipt at the earliest eligible exact instant proves the
        # plan, whatever order, offset spelling or extra later rows are supplied.
        rng = random.Random(102)
        spellings = {
            0: ("2026-12-06T10:01:00Z", "2026-12-06T19:01:00+09:00",
                "2026-12-06T05:01:00.0000000-05:00"),
            1: ("2026-12-06T10:01:00.0000001Z", "2026-12-06T19:01:00.0000001+09:00"),
            2: ("2026-12-06T10:01:00.0000009Z",),
            3: ("2026-12-06T10:02:00Z", "2026-12-06T19:02:00+09:00"),
            4: ("2026-12-06T09:59:59.9999999Z",),  # before the promotion
        }
        defects = ({}, {"exit_status": 1}, {"revision": "c" * 40},
                   {"applied_digest": "sha256:x"}, {"readback_digest": "sha256:x"})
        for _ in range(300):
            rows = []
            for _ in range(rng.randint(1, 6)):
                slot = rng.choice(list(spellings))
                rows.append((slot, self.receipt(
                    started_at=rng.choice(spellings[slot]),
                    **rng.choice(defects))))
            eligible = [slot for slot, _ in rows if slot != 4]
            if eligible:
                first = min(eligible)
                tied = [r for s, r in rows if s == first]
                expected = all(
                    r["exit_status"] == 0 and r["revision"] == plan()["revision"]
                    and r["applied_digest"] == plan()["config_digest"]
                    and r["readback_digest"] == plan()["config_digest"]
                    for r in tied)
            else:
                expected = False
            receipts = [r for _, r in rows]
            baseline = promotion.scheduled_receipt(receipts, plan())
            self.assertEqual(baseline["verified"], expected, rows)
            for _ in range(5):
                rng.shuffle(receipts)
                self.assertEqual(
                    promotion.scheduled_receipt(receipts, plan()), baseline)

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
