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

    def test_complete_json_is_flushed_and_synced_before_replacement(self):
        import os
        from unittest.mock import patch

        if os.name != "posix":
            self.skipTest("directory sync is only attempted on POSIX")
        with tempfile.TemporaryDirectory() as home:
            path = Path(home) / "state.json"
            path.write_bytes(b"{}\n")
            expected = b'{\n "a": 1\n}\n'

            events = []
            real_sync, real_replace = os.fsync, os.replace

            def sync(fd):
                descriptor = os.fstat(fd)
                if os.path.samestat(descriptor, path.parent.stat()):
                    self.assertEqual(path.read_bytes(), expected)
                    self.assertEqual(events, ["file_sync", "replace"])
                    events.append("directory_sync")
                else:
                    [temporary] = path.parent.glob("*.tmp")
                    self.assertTrue(os.path.samestat(descriptor, temporary.stat()))
                    self.assertEqual(temporary.read_bytes(), expected)
                    self.assertEqual(path.read_bytes(), b"{}\n")
                    self.assertEqual(events, [])
                    events.append("file_sync")
                real_sync(fd)

            def publish(source, target):
                self.assertEqual(events, ["file_sync"])
                real_replace(source, target)
                events.append("replace")

            with (
                patch.object(jsonstore.os, "fsync", side_effect=sync),
                patch.object(jsonstore.os, "replace", side_effect=publish),
            ):
                self.assertTrue(jsonstore.write_atomic(path, {"a": 1}))
            self.assertEqual(events, ["file_sync", "replace", "directory_sync"])
            self.assertEqual(path.read_bytes(), expected)

    def test_sync_failure_closes_and_discards_only_the_temporary_file(self):
        import errno
        import os
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as home:
            path = Path(home) / "state.json"
            before = b'{"previous": true}\n'
            path.write_bytes(before)
            failure = OSError(errno.EIO, "sync failed")
            with (
                patch.object(jsonstore.os, "fsync", side_effect=failure) as sync,
                patch.object(jsonstore.os, "replace") as replace,
            ):
                self.assertIs(jsonstore.write_atomic(path, {"a": 1}), False)
            replace.assert_not_called()
            sync.assert_called_once()
            with self.assertRaises(OSError) as closed:
                os.fstat(sync.call_args.args[0])
            self.assertEqual(closed.exception.errno, errno.EBADF)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_directory_sync_failure_returns_false_after_publication(self):
        import errno
        import os
        from unittest.mock import patch

        if os.name != "posix":
            self.skipTest("directory sync is only attempted on POSIX")
        with tempfile.TemporaryDirectory() as home:
            path = Path(home) / "state.json"
            path.write_text('{"previous": true}\n')
            real_sync = os.fsync
            directory_fds = []

            def sync(fd):
                if os.path.samestat(os.fstat(fd), path.parent.stat()):
                    directory_fds.append(fd)
                    self.assertEqual(path.read_text(), '{\n "a": 1\n}\n')
                    raise OSError(errno.EIO, "directory sync failed")
                real_sync(fd)

            with patch.object(jsonstore.os, "fsync", side_effect=sync):
                self.assertIs(jsonstore.write_atomic(path, {"a": 1}), False)
            [fd] = directory_fds
            with self.assertRaises(OSError) as closed:
                os.fstat(fd)
            self.assertEqual(closed.exception.errno, errno.EBADF)
            self.assertEqual(path.read_text(), '{\n "a": 1\n}\n')
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_directory_open_failure_returns_false_after_publication(self):
        import errno
        import os
        from unittest.mock import patch

        if os.name != "posix":
            self.skipTest("directory sync is only attempted on POSIX")
        with tempfile.TemporaryDirectory() as home:
            path = Path(home) / "state.json"
            path.write_text('{"previous": true}\n')
            real_open = os.open

            def open_file(name, flags, *args, **kwargs):
                if Path(name) == path.parent:
                    self.assertEqual(path.read_text(), '{\n "a": 1\n}\n')
                    raise OSError(errno.EIO, "directory open failed")
                return real_open(name, flags, *args, **kwargs)

            with patch.object(jsonstore.os, "open", side_effect=open_file):
                self.assertIs(jsonstore.write_atomic(path, {"a": 1}), False)
            self.assertEqual(path.read_text(), '{\n "a": 1\n}\n')
            self.assertEqual(list(path.parent.iterdir()), [path])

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

    def test_replacement_preserves_existing_state_permissions(self):
        import os
        import stat

        if os.name == "nt":
            self.skipTest("POSIX permission bits")
        with tempfile.TemporaryDirectory() as home:
            path = Path(home) / "state.json"
            path.write_text("{}\n")
            path.chmod(0o640)
            self.assertTrue(jsonstore.write_atomic(path, {"a": 1}))
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o640)

    def test_mode_preservation_failure_closes_the_temporary_file(self):
        import os
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as home:
            path = Path(home) / "state.json"
            path.write_text("{}\n")
            fd, handle = None, None
            original_fdopen = os.fdopen

            def track_fdopen(open_fd, *args, **kwargs):
                nonlocal fd, handle
                fd = open_fd
                handle = original_fdopen(open_fd, *args, **kwargs)
                return handle

            with patch.object(jsonstore.os, "fdopen", side_effect=track_fdopen), \
                    patch.object(jsonstore.os, "chmod", side_effect=OSError("read-only fs")):
                self.assertFalse(jsonstore.write_atomic(path, {"a": 1}))
            self.assertIsNotNone(handle)
            self.assertTrue(handle.closed)
            self.assertFalse(os.path.exists(path.with_name(path.name + ".tmp")))

    def test_new_state_file_obeys_the_process_umask(self):
        import os
        import stat

        if os.name == "nt":
            self.skipTest("POSIX permission bits")
        with tempfile.TemporaryDirectory() as home:
            path = Path(home) / "state.json"
            old_mask = os.umask(0o027)
            try:
                self.assertTrue(jsonstore.write_atomic(path, {"a": 1}))
            finally:
                os.umask(old_mask)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o640)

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
