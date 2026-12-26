import tempfile
import unittest
from pathlib import Path

from auto_router_pool import jsonstore


class ReadTest(unittest.TestCase):
    def test_a_missing_file_reads_as_the_default(self):
        with tempfile.TemporaryDirectory() as home:
            self.assertEqual(jsonstore.read(Path(home) / "nope.json", {"a": 1}), {"a": 1})

    def test_a_truncated_file_reads_as_the_default(self):
        # The reason the writer is atomic: a half-written document must not
        # surface as a parse error to the next tick.
        with tempfile.TemporaryDirectory() as home:
            path = Path(home) / "state.json"
            path.write_text('{"fingerprint": "abc"')
            self.assertEqual(jsonstore.read(path, {}), {})


class WriteTest(unittest.TestCase):
    def test_a_write_replaces_the_previous_document(self):
        with tempfile.TemporaryDirectory() as home:
            path = Path(home) / "state.json"
            self.assertTrue(jsonstore.write_atomic(path, {"a": 1}))
            self.assertTrue(jsonstore.write_atomic(path, {"a": 2}))
            self.assertEqual(jsonstore.read(path), {"a": 2})

    def test_overlapping_writers_each_publish_a_complete_document(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        from unittest.mock import patch

        ready = Barrier(2)
        replace = jsonstore.os.replace

        def replace_together(source, target):
            ready.wait(timeout=5)
            replace(source, target)

        with tempfile.TemporaryDirectory() as home:
            path = Path(home) / "state.json"
            documents = [{"writer": 1}, {"writer": 2}]
            with patch.object(jsonstore.os, "replace", replace_together), ThreadPoolExecutor(2) as pool:
                results = list(pool.map(jsonstore.write_atomic, [path, path], documents))
            self.assertEqual(results, [True, True])
            self.assertIn(jsonstore.read(path), documents)
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_no_temporary_file_is_left_behind(self):
        with tempfile.TemporaryDirectory() as home:
            path = Path(home) / "state.json"
            jsonstore.write_atomic(path, {"a": 1})
            self.assertEqual(sorted(p.name for p in Path(home).iterdir()), ["state.json"])

    def test_an_unwritable_target_reports_instead_of_raising(self):
        with tempfile.TemporaryDirectory() as home:
            self.assertFalse(jsonstore.write_atomic(Path(home) / "missing" / "s.json", {}))


if __name__ == "__main__":
    unittest.main()
