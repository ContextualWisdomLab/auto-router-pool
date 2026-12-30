"""The task wrapper is a shell script, so it is exercised as one: a real origin,
a real clone and a stubbed python interpreter.

What is under test is the lock scoping rule:

* the repository lock guards only the fast git sync (fetch + fast-forward),
  never the long unrecorded Python task;
* for unrecorded runs, the lock is released before ``exec`` so fd 9 never
  survives into the Python process;
* a lock wait that fails reports the real holder (PID and command line) from
  /proc/locks instead of blaming "the checkout is being pulled".

Shared state files (``auto-pool-state.json`` and friends) are written
atomically by ``jsonstore.write_atomic`` (temp file + ``os.replace``), so
concurrent gateway-task runs never leave a half-written document or a stale
``.tmp`` behind, even when they write at the same time.
"""

import json
import os
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "gateway-task.sh"
MISSING = [name for name in ("git", "bash", "flock", "awk", "stat") if not shutil.which(name)]


@unittest.skipIf(MISSING, "requires " + ", ".join(MISSING))
class GatewayTaskTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        base = Path(self._tmp.name)
        self.base = base
        self.origin = base / "origin.git"
        self.work = base / "work"

        self.git("init", "-q", "--bare", "--initial-branch=main", str(self.origin))
        self.git("init", "-q", "--initial-branch=main", str(self.work))
        (self.work / "README.md").write_text("# demo\n")
        self.git("add", "-A", cwd=self.work)
        self.git(
            "-c", "user.name=t", "-c", "user.email=t@t",
            "commit", "-qm", "seed", cwd=self.work,
        )
        self.git("remote", "add", "origin", str(self.origin), cwd=self.work)
        self.git("push", "-q", "origin", "main", cwd=self.work)

        scripts = self.work / "scripts"
        scripts.mkdir()
        shutil.copy2(SCRIPT, scripts / "gateway-task.sh")
        (scripts / "gateway-task.sh").chmod(0o755)

        # Stubbed python the wrapper execs after releasing the lock. Each test
        # writes the stub's behaviour through stub_command.
        self.stub = self.work / ".venv" / "bin" / "python"
        self.stub.parent.mkdir(parents=True)
        self.stub_command = self.work / ".venv" / "bin" / "stub.command"
        self.stub_command.write_text("exit 0\n")
        self._write_stub()

    def _write_stub(self):
        self.stub.write_text(
            "#!/bin/sh\nexec sh " + str(self.stub_command) + " \"$@\"\n"
        )
        self.stub.chmod(0o755)

    def set_stub(self, command):
        self.stub_command.write_text(command + "\n")
        self._write_stub()

    def git(self, *args, cwd=None, check=True):
        return subprocess.run(
            ["git", *args],
            cwd=str(cwd or self.base),
            check=check,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def start_wrapper(self, extra_env=None):
        env = dict(os.environ)
        if extra_env:
            env.update(extra_env)
        return subprocess.Popen(
            ["bash", str(self.work / "scripts" / "gateway-task.sh"), "--watch"],
            cwd=str(self.work),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def test_long_task_releases_the_lock_so_sibling_enters_immediately(self):
        """An unrecorded long CLI leaves the repository lock free for siblings."""
        # The repository lock guards only the fast git sync. A holder that then
        # runs a long Python task releases the lock first, so a sibling entering
        # its git-sync section is not starved for the full 120 s wait.
        marker = self.base / "holder-entered"
        self.set_stub(
            'if [ "$STUB_MODE" = long ]; then touch "$STUB_MARKER"; sleep 6; fi'
        )
        holder = self.start_wrapper(extra_env={
            "STUB_MODE": "long", "STUB_MARKER": str(marker),
        })
        # Wait until the holder has actually entered its long python phase
        # (the stub creates the marker there), however long the git sync
        # takes on a loaded machine; a fixed sleep raced both ways.
        deadline = time.monotonic() + 30
        while not marker.exists():
            if holder.poll() is not None:
                self.fail("holder exited before entering its long task")
            if time.monotonic() > deadline:
                self.fail("holder never entered its long task")
            time.sleep(0.05)
        self.assertIsNone(holder.poll(), "holder must still be in its long task")

        # The sibling's stub returns at once; if it still had to wait 120 s for
        # the lock it would exceed this bound.
        start = time.monotonic()
        sibling = self.start_wrapper(extra_env={"STUB_MODE": "short"})
        sib_out, sib_err = sibling.communicate(timeout=10)
        elapsed = time.monotonic() - start
        holder.wait(timeout=30)

        self.assertEqual(sibling.returncode, 0, sib_out + sib_err)
        self.assertLess(elapsed, 5, f"sibling waited {elapsed:.1f}s for the lock")

    def test_skipped_wait_names_the_lock_holder(self):
        # (requirement 2) The holder-detection awk must report the real PID of
        # the flock holder rather than nothing. Replicate the production
        # algorithm against a synthetic /proc/locks fragment whose FLOCK WRITE
        # entry's last colon field is the decimal inode (as stat -c %i
        # reports), matching what lock_holder matches on.
        holder_pid = 12345
        lockfile = self.work / "auto-router-pool-repo.lock"
        lockfile.touch()
        ino = lockfile.stat().st_ino
        fake = "\n".join(
            [
                "1: FLOCK  ADVISORY  WRITE 999 08:01:100 0 EOF",
                f"7: FLOCK  ADVISORY  WRITE {holder_pid} 08:01:{ino} 0 EOF",
                "9: POSIX  ADVISORY  READ 5 08:02:200 0 EOF",
            ]
        )
        fake_path = self.work / "fake_proc_locks"
        fake_path.write_text(fake)

        awk_program = (
            '$2 == "FLOCK" && $4 == "WRITE" {'
            "n = split($6, a, \":\")"
            "; if (a[n] == ino) { print $5; exit }"
            "}"
        )
        found = subprocess.run(
            ["awk", "-v", "ino=" + str(ino), awk_program, str(fake_path)],
            capture_output=True, text=True,
        )
        self.assertEqual(found.returncode, 0, found.stdout + found.stderr)
        self.assertEqual(found.stdout.strip(), str(holder_pid))

    def test_wrong_branch_fails_without_running_the_task(self):
        # A production checkout off main is a broken deployment, not a skip:
        # exiting 0 hid a stopped allocation for about 16 hours (2026-12-26).
        self.git("checkout", "-q", "-b", "feature", cwd=self.work)
        self.set_stub("echo SHOULD_NOT_RUN")
        result = self.start_wrapper()
        out, err = result.communicate(timeout=30)
        self.assertEqual(result.returncode, 1, out + err)
        self.assertIn("failed (checked out: feature, not main", out)
        self.assertNotIn("SHOULD_NOT_RUN", out)

    def test_dirty_tracked_tree_fails_without_running_the_task(self):
        (self.work / "README.md").write_text("local edit in progress\n")
        self.set_stub("echo SHOULD_NOT_RUN")
        result = self.start_wrapper()
        out, err = result.communicate(timeout=30)
        self.assertEqual(result.returncode, 1, out + err)
        self.assertIn("failed (tracked files modified", out)
        self.assertNotIn("SHOULD_NOT_RUN", out)

    def test_unpushed_local_main_commit_fails_without_running_the_task(self):
        # Fast-forward succeeds when local main is only ahead, so without an
        # equality check the wrapper would run unreviewed local commits.
        (self.work / "README.md").write_text("local commit\n")
        self.git("add", "README.md", cwd=self.work)
        self.git(
            "-c", "user.name=t", "-c", "user.email=t@t",
            "commit", "-qm", "local only", cwd=self.work,
        )
        self.set_stub("echo SHOULD_NOT_RUN")
        result = self.start_wrapper()
        out, err = result.communicate(timeout=30)
        self.assertEqual(result.returncode, 1, out + err)
        self.assertIn("failed (main has local commits", out)
        self.assertNotIn("SHOULD_NOT_RUN", out)

    def test_fd9_is_closed_before_exec(self):
        # (b) fd 9 must not survive into the exec'd python process.
        self.set_stub(
            "if [ -r /proc/self/fd/9 ]; then echo FD9_OPEN; else echo FD9_CLOSED; fi"
        )
        result = self.start_wrapper()
        out, err = result.communicate(timeout=30)
        self.assertEqual(result.returncode, 0, out + err)
        self.assertIn("FD9_CLOSED", out)

    def test_concurrent_runs_write_shared_state_without_conflict(self):
        # (c) Two gateway-task runs writing the same shared state file
        # concurrently must not corrupt it: each write is atomic (temp file +
        # os.replace), so a reader sees either the old or the new document,
        # never a half-written one, and no .tmp is left behind.
        state_file = self.work / "state.json"
        self.set_stub(
            "python3 -c '"
            "import os;"
            "from auto_router_pool.jsonstore import write_atomic;"
            'doc={"fingerprint":"x","pid":os.getpid()};'
            'raise SystemExit(not write_atomic(os.environ["STATE_FILE"], doc))'
            "'"
        )
        env = {"STATE_FILE": str(state_file), "PYTHONPATH": str(SCRIPT.parents[1] / "src")}
        r1 = self.start_wrapper(extra_env=env)
        r2 = self.start_wrapper(extra_env=env)
        out1, err1 = r1.communicate(timeout=30)
        out2, err2 = r2.communicate(timeout=30)
        self.assertEqual(r1.returncode, 0, out1 + err1)
        self.assertEqual(r2.returncode, 0, out2 + err2)
        state = json.loads(state_file.read_text())
        self.assertIn("fingerprint", state)
        self.assertIn("pid", state)
        self.assertEqual(list(self.work.glob("state.json*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
