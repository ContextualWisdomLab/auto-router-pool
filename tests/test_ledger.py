"""Acceptance tests for per-attempt traces and task cost reconciliation (#50).

Fixtures are synthetic spend rows and a fake paginated gateway. The checks are
about exact-once accounting: a cached token is billed once, a missing price is
not free, a repeated page row is not a second attempt, and a partial export says
so instead of reporting its own sum as the total.
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from auto_router_pool import ledger


def row(request="req-1", task="task-1", *, status="success", value: float | None = 0.10,
        stage="draft", started="2026-12-06T10:00:00Z", duration=1000,
        parent=None, model_id="dep-1", prompt=1000, completion=50,
        usage=None, cost_source=None, reason=None, ordinal=None):
    metadata = {"task_id": task}
    if stage is not None:
        metadata["stage"] = stage
    if parent is not None:
        metadata["parent_request_id"] = parent
    if reason is not None:
        metadata["retry_reason"] = reason
    if ordinal is not None:
        metadata["attempt"] = ordinal
    item = {
        "request_id": request,
        "model_id": model_id,
        "status": status,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "request_duration_ms": duration,
        "startTime": started,
        "metadata": metadata,
    }
    if value is not None:
        item["spend"] = value
    if cost_source is not None:
        item["cost_source"] = cost_source
    if usage is not None:
        item["usage"] = usage
    return item


def records(rows):
    return [ledger.record(item) for item in rows]


class FakeGateway:
    """Pages of spend rows, keyed by the page number in the query string."""

    def __init__(self, pages, total_pages=None, headers=None):
        self.pages = pages
        self.total_pages = total_pages if total_pages is not None else max(pages, default=0)
        self.headers = headers or {}
        self.calls = []

    def request_with_headers(self, path, body=None, method=None, timeout=None):
        self.calls.append(path)
        query = parse_qs(urlparse(path).query)
        page = int(query["page"][0])
        return {
            "data": list(self.pages.get(page, [])),
            "total_pages": self.total_pages,
        }, self.headers


class UsageTest(unittest.TestCase):
    def test_openai_cached_tokens_are_not_added_twice(self):
        usage = {"prompt_tokens_details": {"cached_tokens": 400, "cache_write_tokens": 100}}
        buckets = ledger.normalize_usage({"prompt_tokens": 1000,
                                          "completion_tokens": 50, "usage": usage})
        self.assertTrue(buckets["inclusive_input"])
        self.assertEqual(buckets["input"], 500)
        self.assertEqual(buckets["cache_read"], 400)
        self.assertEqual(buckets["cache_write"], 100)
        # 500 + 400 + 100 + 50: the input total was 1000, not 1500.
        self.assertEqual(buckets["billed_tokens"], 1050)

    def test_anthropic_cache_fields_are_separate_from_input(self):
        usage = {"cache_read_input_tokens": 4000, "cache_creation_input_tokens": 2000}
        buckets = ledger.normalize_usage({"prompt_tokens": 300,
                                          "completion_tokens": 50, "usage": usage})
        self.assertFalse(buckets["inclusive_input"])
        self.assertEqual(buckets["input"], 300)
        self.assertEqual(buckets["cache_read"], 4000)
        self.assertEqual(buckets["cache_write"], 2000)
        self.assertEqual(buckets["billed_tokens"], 6350)

    def test_reasoning_is_a_subset_of_output(self):
        usage = {"completion_tokens_details": {"reasoning_tokens": 80}}
        buckets = ledger.normalize_usage({"prompt_tokens": 10,
                                          "completion_tokens": 50, "usage": usage})
        self.assertEqual(buckets["output"], 50)
        self.assertEqual(buckets["reasoning"], 50)
        self.assertEqual(buckets["billed_tokens"], 60)


class RecordTest(unittest.TestCase):
    def test_record_keeps_no_raw_identity_or_error_text(self):
        item = ledger.record(
            row(task="private-task", reason="invalid request: private prompt text"),
            reason=None,
        )
        dumped = json.dumps(item)
        self.assertNotIn("private-task", dumped)
        self.assertNotIn("private prompt text", dumped)
        self.assertNotIn("req-1", dumped)
        self.assertNotIn("dep-1", dumped)
        self.assertEqual(item["task"], ledger.fingerprint("private-task"))
        self.assertEqual(item["reason"], "invalid_request")
        self.assertEqual(set(item), set(ledger.PUBLIC_FIELDS))

    def test_missing_cost_is_unpriced_not_zero(self):
        item = ledger.record(row(status="failure", value=None))
        self.assertIsNone(item["cost"])
        self.assertIsNone(item["cost_source"])
        report = ledger.reconcile([item])
        self.assertEqual(report["totals"]["price_estimate"], 0.0)
        self.assertEqual(report["totals"]["unpriced_attempts"], 1)
        self.assertEqual(report["totals"]["unbilled_failures"], 1)
        self.assertEqual(report["totals"]["paid_failures"], 0)

    def test_invoice_and_estimate_are_summed_separately(self):
        estimate = ledger.record(row("req-a", value=0.20))
        invoice = ledger.record(row("req-b", value=0.30, cost_source="invoice"))
        report = ledger.reconcile([estimate, invoice])
        self.assertAlmostEqual(report["totals"]["price_estimate"], 0.20)
        self.assertAlmostEqual(report["totals"]["invoice"], 0.30)

    def test_failed_paid_attempt_stays_in_cost(self):
        failed = ledger.record(row("req-a", status="failure", value=0.05,
                                   stage="draft"))
        ok = ledger.record(row("req-b", status="success", value=0.15, stage="judge"))
        report = ledger.reconcile([failed, ok])
        self.assertEqual(report["tasks"][0]["paid_failures"], 1)
        self.assertAlmostEqual(report["totals"]["price_estimate"], 0.20)


class ExportTest(unittest.TestCase):
    def test_export_reads_more_than_five_hundred_events(self):
        rows = [row(f"req-{index}", value=0.001, duration=0) for index in range(1200)]
        gateway = FakeGateway({1: rows[:500], 2: rows[500:1000], 3: rows[1000:]})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ledger.jsonl"
            exported = ledger.export(gateway, path, page_size=500,
                                     now=datetime(2026, 12, 6, tzinfo=timezone.utc))
            report = ledger.reconcile(ledger.read(path), export=exported)
        self.assertTrue(exported["complete"])
        self.assertEqual(exported["fetched_rows"], 1200)
        self.assertEqual(report["totals"]["events"], 1200)
        self.assertEqual(report["totals"]["tasks"], 1)
        self.assertEqual(report["coverage"]["duplicates"], 0)
        self.assertTrue(report["coverage"]["complete"])

    def test_duplicate_page_rows_count_once(self):
        first = row("req-a", value=0.10, duration=0)
        shared = row("req-b", value=0.20, duration=0)
        gateway = FakeGateway(
            {1: [first, shared], 2: [shared, row("req-c", value=0.30, duration=0)]},
            total_pages=2,
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ledger.jsonl"
            exported = ledger.export(gateway, path, page_size=2,
                                     now=datetime(2026, 12, 6, tzinfo=timezone.utc))
            report = ledger.reconcile(ledger.read(path), export=exported)
        self.assertEqual(exported["duplicates"], 1)
        self.assertEqual(report["totals"]["events"], 3)
        self.assertAlmostEqual(report["totals"]["price_estimate"], 0.60)
        self.assertTrue(report["coverage"]["complete"])

    def test_truncation_leaves_a_resumable_cursor(self):
        gateway = FakeGateway(
            {1: [row("req-a", duration=0), row("req-b", duration=0)],
             2: [row("req-c", duration=0)]},
            total_pages=2, headers={"x-litellm-spend-logs-truncated": "true"},
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ledger.jsonl"
            cursor = Path(folder) / "cursor.json"
            now = datetime(2026, 12, 6, tzinfo=timezone.utc)
            first = ledger.export(gateway, path, page_size=2, cursor_path=cursor, now=now)
            self.assertFalse(first["complete"])
            self.assertTrue(first["truncated"])
            self.assertEqual(first["next_page"], 2)
            self.assertEqual(json.loads(cursor.read_text())["next_page"], 2)

            gateway.headers = {}
            second = ledger.export(gateway, path, page_size=2, cursor_path=cursor, now=now)
            report = ledger.reconcile(ledger.read(path), export=second)
        self.assertTrue(second["complete"])
        self.assertEqual(second["pages"], 1)
        self.assertEqual(report["totals"]["events"], 3)
        self.assertTrue(report["coverage"]["complete"])

    def test_page_budget_is_a_partial_export(self):
        pages = {page: [row(f"req-{page}-{index}", duration=0) for index in range(2)]
                 for page in (1, 2, 3)}
        gateway = FakeGateway(pages, total_pages=3)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ledger.jsonl"
            exported = ledger.export(gateway, path, page_size=2, max_pages=1,
                                     now=datetime(2026, 12, 6, tzinfo=timezone.utc))
            report = ledger.reconcile(ledger.read(path), export=exported)
        self.assertFalse(exported["complete"])
        self.assertEqual(exported["next_page"], 2)
        self.assertFalse(report["coverage"]["complete"])

    def test_gateway_error_keeps_the_failed_page_as_cursor(self):
        class Broken:
            def request_with_headers(self, path, body=None, method=None, timeout=None):
                return {"error_status": 503}, {}

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ledger.jsonl"
            exported = ledger.export(Broken(), path,
                                     now=datetime(2026, 12, 6, tzinfo=timezone.utc))
        self.assertFalse(exported["complete"])
        self.assertEqual(exported["next_page"], 1)
        self.assertEqual(exported["error"], "503")


class JoinTest(unittest.TestCase):
    def test_concurrent_attempts_are_flagged(self):
        first = ledger.record(row("req-a", duration=5000))
        second = ledger.record(row("req-b", duration=5000))
        report = ledger.reconcile([first, second])
        self.assertTrue(report["tasks"][0]["concurrent"])
        # Overlapping stages are a cost shape, not a missing attempt: both are
        # in the total, so the reconciliation is still complete.
        self.assertEqual(report["tasks"][0]["attempts"], 2)
        self.assertTrue(report["coverage"]["complete"])

    def test_dangling_parent_breaks_task_coverage(self):
        child = ledger.record(row("req-b", parent="missing-request"))
        report = ledger.reconcile([child])
        self.assertEqual(report["coverage"]["dangling_parents"], 1)
        self.assertFalse(report["tasks"][0]["complete"])
        self.assertFalse(report["coverage"]["complete"])

    def test_unjoined_attempts_are_reported(self):
        orphan = ledger.record({**row("req-a"), "metadata": {}})
        report = ledger.reconcile([orphan])
        self.assertEqual(report["totals"]["tasks"], 0)
        self.assertEqual(report["coverage"]["unjoined_attempts"], 1)
        self.assertFalse(report["coverage"]["complete"])

    def test_last_success_after_incompatible_intermediate(self):
        draft = row("req-a", status="failure", value=0.04, stage="draft",
                    started="2026-12-06T10:00:00Z", reason="incompatible output")
        judge = row("req-b", status="success", value=0.12, stage="judge",
                    started="2026-12-06T10:01:00Z", parent="req-a")
        report = ledger.reconcile(records([draft, judge]))
        task = report["tasks"][0]
        self.assertEqual([item["stage"] for item in task["chain"]], ["draft", "judge"])
        self.assertEqual(task["successes"], 1)
        self.assertEqual(task["failures"], 1)
        self.assertEqual(task["outcome"], "success")
        self.assertAlmostEqual(task["cost"]["price_estimate"], 0.16)
        self.assertTrue(task["complete"])

    def test_golden_ledger_totals_are_exact_once(self):
        golden = records([
            row("req-a", status="failure", value=0.04, stage="draft"),
            row("req-b", status="success", value=0.12, stage="judge",
                parent="req-a", prompt=2000, completion=200),
            row("req-c", task="task-2", status="success", value=0.30,
                stage="answer", cost_source="invoice"),
            row("req-d", task="task-2", status="failure", value=None,
                stage="revision"),
        ])
        report = ledger.reconcile(golden)
        totals = report["totals"]
        self.assertEqual(totals["events"], 4)
        self.assertEqual(totals["tasks"], 2)
        self.assertAlmostEqual(totals["price_estimate"], 0.16)
        self.assertAlmostEqual(totals["invoice"], 0.30)
        self.assertEqual(totals["unpriced_attempts"], 1)
        self.assertEqual(totals["unbilled_failures"], 1)
        self.assertEqual(totals["paid_failures"], 1)
        # task-1 has two attempts, task-2 has two, and no row is counted twice.
        self.assertEqual(sorted(task["attempts"] for task in report["tasks"]), [2, 2])


class CliTest(unittest.TestCase):
    def test_reconcile_writes_a_report(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ledger.jsonl"
            report_path = Path(folder) / "report.json"
            ledger.write(records([row("req-a"), row("req-b")]), path)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = ledger.main(["--ledger", str(path), "--report", str(report_path)])
            report = json.loads(report_path.read_text())
        self.assertEqual(code, 0)
        self.assertEqual(report["totals"]["events"], 2)
        self.assertEqual(json.loads(output.getvalue())["report"], str(report_path))


if __name__ == "__main__":
    unittest.main()
