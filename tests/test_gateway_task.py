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
import re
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
        # Behaviour comes from per-process environment, never from rewriting
        # the shared stub command: overwriting it after starting the holder
        # could replace the holder's long task with ``exit 0`` before it ever
        # exec'd, and the sibling would then enter quickly even if the lock
        # were held for the whole task. The started marker proves the holder
        # is inside its long Python phase before the sibling starts.
        self.set_stub('touch "$STUB_STARTED"; sleep "$STUB_SLEEP"')
        holder_started = self.base / "holder-started"
        holder = self.start_wrapper(extra_env={
            "STUB_STARTED": str(holder_started), "STUB_SLEEP": "6",
        })
        try:
            deadline = time.monotonic() + 30
            while not holder_started.exists() and time.monotonic() < deadline:
                self.assertIsNone(
                    holder.poll(), "holder exited before its long task started")
                time.sleep(0.05)
            self.assertTrue(holder_started.exists(),
                            "holder never entered its long task")
            self.assertIsNone(holder.poll())

            sibling_started = self.base / "sibling-started"
            start = time.monotonic()
            sibling = self.start_wrapper(extra_env={
                "STUB_STARTED": str(sibling_started), "STUB_SLEEP": "0",
            })
            sib_out, sib_err = sibling.communicate(timeout=10)
            elapsed = time.monotonic() - start

            self.assertEqual(sibling.returncode, 0, sib_out + sib_err)
            self.assertTrue(sibling_started.exists())
            self.assertLess(elapsed, 4, f"sibling waited {elapsed:.1f}s for the lock")
            # The sibling finished while the holder's long task was still
            # running, so it cannot have waited for that task to release
            # the repository lock.
            self.assertIsNone(
                holder.poll(),
                "holder finished before the sibling entered; lock release "
                "during the long task was not proven")
        finally:
            # A failed assertion must not leave the holder running with
            # the lock; terminate first, then reap.
            if holder.poll() is None:
                holder.terminate()
            try:
                holder.wait(timeout=30)
            except subprocess.TimeoutExpired:
                holder.kill()
                holder.wait(timeout=30)

    def test_skipped_wait_names_the_lock_holder(self):
        # Exercise the production lock_holder() itself, extracted verbatim
        # from gateway-task.sh, against a synthetic /proc/locks fragment
        # whose FLOCK WRITE entry's last colon field is the decimal inode
        # (as stat -c %i reports). A copied awk program would keep passing
        # even if the production function broke. The holder PID is a real
        # process so the command-line half of the report is checked too.
        script = SCRIPT.read_text()
        match = re.search(r"^lock_holder\(\) \{.*?^\}", script, re.M | re.S)
        self.assertIsNotNone(match, "lock_holder() not found in gateway-task.sh")
        runner = self.base / "lock-holder-runner.sh"
        runner.write_text(match.group(0) + '\nlock_holder "$1"\n')

        lockfile = self.work / "auto-router-pool-repo.lock"
        lockfile.touch()
        ino = lockfile.stat().st_ino
        holder = subprocess.Popen(["sleep", "30"])
        try:
            fake_path = self.work / "fake_proc_locks"
            fake_path.write_text("\n".join([
                "1: FLOCK  ADVISORY  WRITE 999 08:01:100 0 EOF",
                f"7: FLOCK  ADVISORY  WRITE {holder.pid} 08:01:{ino} 0 EOF",
                "9: POSIX  ADVISORY  READ 5 08:02:200 0 EOF",
            ]))
            env = dict(os.environ, PROC_LOCKS=str(fake_path))
            found = subprocess.run(
                ["bash", str(runner), str(lockfile)],
                capture_output=True, text=True, env=env,
            )
            self.assertEqual(found.returncode, 0, found.stdout + found.stderr)
            self.assertTrue(
                found.stdout.strip().startswith(f"{holder.pid} ("),
                found.stdout)
            self.assertIn("sleep", found.stdout)

            # No FLOCK WRITE entry for this inode: the holder is unknown,
            # not some other lock's PID.
            fake_path.write_text(
                "1: FLOCK  ADVISORY  WRITE 999 08:01:100 0 EOF\n")
            found = subprocess.run(
                ["bash", str(runner), str(lockfile)],
                capture_output=True, text=True, env=env,
            )
            self.assertEqual(found.returncode, 0, found.stdout + found.stderr)
            self.assertEqual(found.stdout.strip(), "unknown")
        finally:
            holder.terminate()
            holder.wait(timeout=10)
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
        # (b) fd 9 must not survive into the exec'd python process. The
        # check is existence of /proc/self/fd/9, which is true exactly when
        # the descriptor is open; ``-r`` would instead test readability of
        # the lock file it points at. The positive control then opens fd 9
        # deliberately, proving the same check reports OPEN when it is.
        self.set_stub(
            "if [ -e /proc/self/fd/9 ]; then echo FD9_OPEN; "
            "else echo FD9_CLOSED; fi; "
            "exec 9</dev/null; "
            "if [ -e /proc/self/fd/9 ]; then echo FD9_CONTROL_OPEN; "
            "else echo FD9_CONTROL_CLOSED; fi"
        )
        result = self.start_wrapper()
        out, err = result.communicate(timeout=30)
        self.assertEqual(result.returncode, 0, out + err)
        lines = out.splitlines()
        self.assertIn("FD9_CLOSED", lines)
        self.assertNotIn("FD9_OPEN", lines)
        self.assertIn("FD9_CONTROL_OPEN", lines)

    def test_concurrent_runs_write_shared_state_without_conflict(self):
        # (c) Two gateway-task runs writing the same shared state file at
        # the same time must not corrupt it. A barrier makes both writers
        # enter write_atomic together (instead of merely hoping their tiny
        # writes overlap), each writes a large document repeatedly, and a
        # reader parses the file throughout: every read must be one whole
        # document, never a torn mix. The per-run done markers, written
        # only after that run's write_atomic calls all returned True,
        # prove both runs actually executed it.
        state_file = self.work / "state.json"
        ready_dir = self.base / "ready"
        ready_dir.mkdir()
        writer = self.base / "state_writer.py"
        writer.write_text(
            "import os, time\n"
            "from pathlib import Path\n"
            "from auto_router_pool.jsonstore import write_atomic\n"
            "ready = Path(os.environ['READY_DIR'])\n"
            "tag = os.environ['RUN_TAG']\n"
            "(ready / tag).touch()\n"
            "deadline = time.monotonic() + 20\n"
            "while len(list(ready.iterdir())) < 2:\n"
            "    if time.monotonic() > deadline:\n"
            "        raise SystemExit('barrier timeout')\n"
            "    time.sleep(0.01)\n"
            "doc = {'fingerprint': 'x' * 100000, 'pid': os.getpid(), 'tag': tag}\n"
            "for _ in range(20):\n"
            "    if not write_atomic(os.environ['STATE_FILE'], doc):\n"
            "        raise SystemExit(1)\n"
            "(ready / (tag + '.done')).touch()\n"
        )
        self.set_stub(f'python3 "{writer}"')
        env = {
            "STATE_FILE": str(state_file),
            "READY_DIR": str(ready_dir),
            "PYTHONPATH": str(SCRIPT.parents[1] / "src"),
        }
        r1 = self.start_wrapper(extra_env={**env, "RUN_TAG": "r1"})
        r2 = self.start_wrapper(extra_env={**env, "RUN_TAG": "r2"})
        reads = 0
        deadline = time.monotonic() + 40
        while r1.poll() is None or r2.poll() is None:
            if time.monotonic() > deadline:
                r1.kill()
                r2.kill()
                self.fail("concurrent writers did not finish")
            try:
                raw = state_file.read_text()
            except FileNotFoundError:
                time.sleep(0.01)
                continue
            doc = json.loads(raw)
            self.assertEqual(len(doc["fingerprint"]), 100000)
            self.assertIn(doc["tag"], {"r1", "r2"})
            reads += 1
        out1, err1 = r1.communicate(timeout=30)
        out2, err2 = r2.communicate(timeout=30)
        self.assertEqual(r1.returncode, 0, out1 + err1)
        self.assertEqual(r2.returncode, 0, out2 + err2)
        self.assertGreater(reads, 0, "reader never observed the shared state")
        self.assertTrue((ready_dir / "r1.done").exists())
        self.assertTrue((ready_dir / "r2.done").exists())
        state = json.loads(state_file.read_text())
        self.assertEqual(len(state["fingerprint"]), 100000)
        self.assertIn("pid", state)
        self.assertEqual(list(self.work.glob("state.json*.tmp")), [])

if __name__ == "__main__":
    unittest.main()
