"""The pull wrapper is a shell script, so it is exercised as one: a real origin,
a real clone and a stubbed installer.

What is under test is the rule that a pull reinstalls the editable package only
when the commits it brought in touched pyproject.toml. Moving code through the
``.pth`` needs no install, but a new dependency or entry point does, and the rule
has to hold in both directions: never reinstall for a docs commit, always
reinstall for a manifest commit, and say so when the install fails.
"""

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "git-pull.sh"
MISSING = [name for name in ("git", "bash", "flock") if not shutil.which(name)]


@unittest.skipIf(MISSING, "requires " + ", ".join(MISSING))
class GitPullWrapperTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        base = Path(self._tmp.name)
        self.base = base
        self.origin = base / "origin.git"
        self.upstream = base / "upstream"
        self.work = base / "work"
        self.installer_log = base / "installer.log"
        self.bin = base / "bin"
        self.bin.mkdir()

        self.git("init", "-q", "--bare", "--initial-branch=main", str(self.origin))
        self.git("init", "-q", "--initial-branch=main", str(self.upstream))
        (self.upstream / "pyproject.toml").write_text(
            '[project]\nname = "demo"\nversion = "0.1.0"\n'
            'dependencies = ["scipy>=1.11"]\n'
        )
        (self.upstream / "README.md").write_text("# demo\n")
        self.commit_upstream("seed")
        self.git("remote", "add", "origin", str(self.origin), cwd=self.upstream)
        self.git("push", "-q", "origin", "main", cwd=self.upstream)

        self.git("clone", "-q", str(self.origin), str(self.work))
        scripts = self.work / "scripts"
        scripts.mkdir()
        for name in ("git-pull.sh", "gateway-task.sh", "tick-receipt.sh"):
            source = SCRIPT.with_name(name)
            if source.exists():
                shutil.copy2(source, scripts / name)
        (scripts / "git-pull.sh").chmod(0o755)

        # The wrapper prefers .venv/bin/python when a virtualenv exists, and
        # resolves that interpreter's installer. Both are stubs: the test is
        # about which command runs, not about installing anything.
        standalone = self.work / ".venv" / "bin" / "python"
        standalone.parent.mkdir(parents=True)
        standalone.write_text('#!/bin/sh\nexit "${GATEWAY_RC:-0}"\n')
        standalone.chmod(0o755)
        uv = self.bin / "uv"
        uv.write_text(
            '#!/bin/sh\nprintf "%s\\n" "$*" >> ' + str(self.installer_log) + "\n"
            "exit ${INSTALLER_RC:-0}\n"
        )
        uv.chmod(0o755)

    def git(self, *args, cwd=None, check=True):
        return subprocess.run(
            ["git", *args],
            cwd=str(cwd or self.base),
            check=check,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def commit_upstream(self, message):
        self.git("add", "-A", cwd=self.upstream)
        self.git(
            "-c", "user.name=t", "-c", "user.email=t@t",
            "commit", "-qm", message, cwd=self.upstream,
        )

    def publish(self, relative, text, message="upstream"):
        path = self.upstream / relative
        path.write_text(path.read_text() + text)
        self.commit_upstream(message)
        self.git("push", "-q", "origin", "main", cwd=self.upstream)

    def pull(self, installer_rc=0, args=(), script="git-pull.sh", gateway_rc=0):
        env = dict(os.environ)
        env["PATH"] = str(self.bin) + os.pathsep + env["PATH"]
        env["INSTALLER_RC"] = str(installer_rc)
        env["GATEWAY_RC"] = str(gateway_rc)
        return subprocess.run(
            ["bash", str(self.work / "scripts" / script), *args],
            cwd=str(self.work),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def installs(self):
        if not self.installer_log.exists():
            return []
        return [line for line in self.installer_log.read_text().splitlines() if line]

    def head(self, cwd):
        return self.git("rev-parse", "HEAD", cwd=cwd).stdout.strip()

    def test_an_up_to_date_checkout_installs_nothing(self):
        result = self.pull()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("up to date", result.stdout)
        self.assertEqual(self.installs(), [])

    def test_a_docs_commit_fast_forwards_without_reinstalling(self):
        self.publish("README.md", "more words\n")

        result = self.pull()

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("advanced", result.stdout)
        self.assertEqual(self.installs(), [])
        self.assertEqual(self.head(self.work), self.head(self.upstream))

    def test_a_manifest_commit_reinstalls_the_editable_package(self):
        self.publish("pyproject.toml", 'dependencies = ["scipy>=1.11", "numpy"]\n')

        result = self.pull()

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("reinstalled editable package", result.stdout)
        self.assertEqual(
            self.installs(),
            ["pip install --python .venv/bin/python --quiet -e ."],
        )

    def test_recorded_manifest_reinstall_proves_the_fast_forward(self):
        """A successful manifest reinstall records the exact moved checkout."""
        before = self.head(self.work)
        self.publish("pyproject.toml", 'dependencies = ["scipy>=1.11", "numpy"]\n')
        after = self.head(self.upstream)

        result = self.pull(args=("--record-receipt",))

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("reinstalled editable package", result.stdout)
        self.assertEqual(
            self.installs(),
            ["pip install --python .venv/bin/python --quiet -e ."],
        )
        row = self.receipt()
        self.assertEqual((row["before"], row["after"]), (before, after))
        self.assertEqual((row["status"], row["exit_code"]), ("completed", "0"))

    def test_a_failed_reinstall_is_reported_not_swallowed(self):
        self.publish("pyproject.toml", 'requires-python = ">=3.10"\n')

        result = self.pull(installer_rc=1)

        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("failed (reinstall", result.stdout)

    def test_a_modified_tracked_file_is_not_pulled(self):
        self.publish("pyproject.toml", 'description = "changed upstream"\n')
        before = self.head(self.work)
        (self.work / "README.md").write_text("local edit in progress\n")

        result = self.pull()

        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("failed (tracked files modified", result.stdout)
        self.assertEqual(self.installs(), [])
        self.assertEqual(self.head(self.work), before)

    def test_an_unpushed_local_main_commit_is_a_failure(self):
        (self.work / "README.md").write_text("local commit\n")
        self.git("add", "README.md", cwd=self.work)
        self.git(
            "-c", "user.name=t", "-c", "user.email=t@t",
            "commit", "-qm", "local only", cwd=self.work,
        )
        before = self.head(self.work)

        result = self.pull()

        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("failed (main has local commits", result.stdout)
        self.assertEqual(self.installs(), [])
        self.assertEqual(self.head(self.work), before)

    def test_a_feature_branch_is_not_pulled(self):
        self.publish("pyproject.toml", 'description = "changed upstream"\n')
        self.git("checkout", "-q", "-b", "feature", cwd=self.work)
        before = self.head(self.work)

        result = self.pull()

        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("failed (checked out: feature, not main", result.stdout)
        self.assertEqual(self.installs(), [])
        self.assertEqual(self.head(self.work), before)

    def receipt(self, script="git-pull.sh"):
        result = self.pull(args=("--read-receipt",), script=script)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        row = dict(line.split("=", 1) for line in result.stdout.splitlines())
        self.assertRegex(row["started_utc"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
        self.assertRegex(row["finished_utc"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
        return row

    def test_pull_publishes_full_revision_and_does_not_need_origin_to_read(self):
        before = self.head(self.work)
        self.publish("README.md", "verified revision\n")
        result = self.pull(args=("--record-receipt",))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.git("remote", "remove", "origin", cwd=self.work)
        row = self.receipt()
        self.assertEqual((row["before"], row["after"]), (before, self.head(self.upstream)))
        self.assertEqual((row["status"], row["exit_code"]), ("completed", "0"))
        self.assertEqual((self.work / ".git/auto-router-pool-pull.receipt").stat().st_mode & 0o777, 0o600)

    def test_no_receipt_does_not_silently_start_the_pull(self):
        before = self.head(self.work)
        self.publish("README.md", "must not fetch\n")
        result = self.pull(args=("--read-receipt",))
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.head(self.work), before)
        self.assertEqual(self.installs(), [])

    def test_skip_and_failed_install_are_not_completion(self):
        self.publish("pyproject.toml", '# dependency update\n')
        tracked = self.work / "README.md"
        old = tracked.read_text()
        tracked.write_text(old + "local edit")
        self.assertEqual(self.pull(args=("--record-receipt",)).returncode, 0)
        self.assertEqual(self.receipt()["status"], "skipped")
        tracked.write_text(old)
        self.assertEqual(self.pull(installer_rc=1, args=("--record-receipt",)).returncode, 1)
        row = self.receipt()
        self.assertEqual((row["status"], row["exit_code"]), ("failed", "1"))
        self.assertEqual(row["after"], self.head(self.upstream))

    def test_gateway_publishes_full_revision_after_fast_forward(self):
        """A gateway receipt identifies the pre-CLI and post-exit checkouts."""
        initial = self.head(self.work)
        self.publish("README.md", "gateway revision\n")
        expected = self.head(self.upstream)
        result = self.pull(args=("--record-receipt",), script="gateway-task.sh")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.git("remote", "remove", "origin", cwd=self.work)
        row = self.receipt("gateway-task.sh")
        self.assertEqual(row["status"], "completed")
        self.assertEqual(row["exit_code"], "0")
        # Gateway ``before`` is the post-fast-forward checkout immediately
        # before the CLI starts; ``after`` is the checkout at wrapper exit.
        self.assertEqual((row["before"], row["after"]), (expected, expected))
        self.assertNotEqual(initial, expected)

    def test_recorded_gateway_exit_does_not_overwrite_pull_or_echo_task_arguments(self):
        self.assertEqual(self.pull(args=("--record-receipt",)).returncode, 0)
        result = self.pull(args=("--record-receipt", "--placeholder-value"),
                           script="gateway-task.sh", gateway_rc=23)
        self.assertEqual(result.returncode, 23, result.stdout + result.stderr)
        row = self.receipt("gateway-task.sh")
        self.assertEqual((row["status"], row["exit_code"]), ("failed", "23"))
        self.assertEqual(row["before"], self.head(self.work))
        self.assertNotIn("placeholder", str(row))
        self.assertEqual(self.receipt()["exit_code"], "0")

    def test_corrupted_receipt_does_not_echo_its_contents(self):
        (self.work / ".git/auto-router-pool-pull.receipt").write_text("sensitive-fixture\n")
        result = self.pull(args=("--read-receipt",))
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("sensitive-fixture", result.stdout + result.stderr)

    def test_read_never_follows_a_receipt_symlink(self):
        receipt = self.work / ".git/auto-router-pool-pull.receipt"
        self.assertEqual(self.pull(args=("--record-receipt",)).returncode, 0)
        outside = self.base / "third-party-file"
        receipt.rename(outside)
        receipt.symlink_to(outside)
        result = self.pull(args=("--read-receipt",))
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")

    def test_default_modes_do_not_write_receipts(self):
        self.assertEqual(self.pull().returncode, 0)
        self.assertEqual(self.pull(script="gateway-task.sh").returncode, 0)
        self.assertEqual(list((self.work / ".git").glob("auto-router-pool-*.receipt")), [])

    def test_default_gateway_runs_the_cli_when_origin_is_unreachable(self):
        """Without the opt-in flag a failed fetch does not block the CLI."""
        started = self.base / "cli-started"
        launcher = self.work / ".venv/bin/python"
        launcher.write_text('#!/bin/sh\n: > "$STARTED"\nexit "${GATEWAY_RC:-0}"\n')
        os.environ["STARTED"] = str(started)
        self.addCleanup(os.environ.pop, "STARTED", None)
        self.git("remote", "set-url", "origin", str(self.base / "missing.git"), cwd=self.work)

        result = self.pull(script="gateway-task.sh", gateway_rc=23)

        self.assertEqual(result.returncode, 23, result.stdout + result.stderr)
        self.assertTrue(started.exists(), "the CLI never ran")
        self.assertNotIn("failed", result.stdout + result.stderr)
        self.assertEqual(list((self.work / ".git").glob("auto-router-pool-*.receipt")), [])

    def test_default_gateway_rejects_checkout_failures_before_running_cli(self):
        """Main's production checks fail closed on branch, dirty and diverged trees."""
        started = self.base / "cli-started"
        launcher = self.work / ".venv/bin/python"
        launcher.write_text('#!/bin/sh\n: > "$STARTED"\nexit 23\n')
        os.environ["STARTED"] = str(started)
        self.addCleanup(os.environ.pop, "STARTED", None)
        readme = self.work / "README.md"
        original = readme.read_text()

        self.git("checkout", "-q", "-b", "feature", cwd=self.work)
        result = self.pull(script="gateway-task.sh")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("failed (checked out: feature, not main", result.stdout)
        self.assertFalse(started.exists())
        self.assertEqual(list((self.work / ".git").glob("auto-router-pool-*.receipt")), [])
        self.git("checkout", "-q", "main", cwd=self.work)

        readme.write_text(original + "local edit\n")
        result = self.pull(script="gateway-task.sh")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("failed (tracked files modified", result.stdout)
        self.assertFalse(started.exists())
        readme.write_text(original)

        self.git("add", "README.md", cwd=self.work)
        readme.write_text(original + "local commit\n")
        self.git("-c", "user.name=t", "-c", "user.email=t@t",
                 "commit", "-qam", "local only", cwd=self.work)
        self.publish("README.md", "upstream commit\n")
        result = self.pull(script="gateway-task.sh")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("failed (main is not a fast-forward of origin/main)", result.stdout)
        self.assertFalse(started.exists())
        self.assertEqual(list((self.work / ".git").glob("auto-router-pool-*.receipt")), [])

    def test_recorded_gateway_stops_before_the_cli_when_origin_is_unreachable(self):
        started = self.base / "cli-started"
        launcher = self.work / ".venv/bin/python"
        launcher.write_text('#!/bin/sh\n: > "$STARTED"\nexit 0\n')
        os.environ["STARTED"] = str(started)
        self.addCleanup(os.environ.pop, "STARTED", None)
        self.git("remote", "set-url", "origin", str(self.base / "missing.git"), cwd=self.work)

        result = self.pull(args=("--record-receipt",), script="gateway-task.sh")

        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("failed (git fetch origin main)", result.stderr)
        self.assertFalse(started.exists())
        row = self.receipt("gateway-task.sh")
        self.assertEqual((row["status"], row["exit_code"]), ("failed", "1"))

    def race_with_unrelated_fetch(self):
        # The unrelated topic is a sibling of origin/main: HEAD is an ancestor
        # of both, so validating FETCH_HEAD is insufficient if the wrapper later
        # merges the mutable origin/main ref.
        self.git("checkout", "-q", "main", cwd=self.work)
        self.git("checkout", "-q", "-b", "unrelated-topic", cwd=self.upstream)
        path = self.upstream / "README.md"
        path.write_text(path.read_text() + "topic-only\n")
        self.commit_upstream("topic")
        self.git("push", "-q", "origin", "unrelated-topic", cwd=self.upstream)
        self.git("checkout", "-q", "main", cwd=self.upstream)
        path.write_text(path.read_text() + "main-only\n")
        self.commit_upstream("main")
        self.git("push", "-q", "origin", "main", cwd=self.upstream)
        expected_main = self.head(self.upstream)

        marker = self.base / "competing-fetch-ran"
        real_git = shutil.which("git")
        shim = self.bin / "git"
        shim.write_text(
            "#!/bin/bash\n"
            f"real_git={real_git!r}\n"
            f"marker={str(marker)!r}\n"
            'if [[ "$1" == fetch && ! -e "$marker" ]]; then\n'
            '  : > "$marker"\n'
            '  "$real_git" "$@" || exit $?\n'
            '  "$real_git" fetch --quiet origin +unrelated-topic:refs/remotes/origin/main\n'
            '  exit $?\n'
            'fi\n'
            'exec "$real_git" "$@"\n'
        )
        shim.chmod(0o755)
        return expected_main, marker

    def assert_no_private_fetch_refs(self):
        refs = self.git(
            "for-each-ref", "--format=%(refname)", "refs/auto-router-pool/tick-fetch",
            cwd=self.work,
        ).stdout.splitlines()
        self.assertEqual(refs, [])

    def test_recorded_pull_merges_the_exact_fetch_despite_a_competing_fetch(self):
        expected_main, marker = self.race_with_unrelated_fetch()

        result = self.pull(args=("--record-receipt",))

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(marker.exists())
        self.assertEqual(self.head(self.work), expected_main)
        self.assertNotIn("topic-only", (self.work / "README.md").read_text())
        self.assert_no_private_fetch_refs()

    def test_recorded_gateway_merges_the_exact_fetch_despite_a_competing_fetch(self):
        expected_main, marker = self.race_with_unrelated_fetch()

        result = self.pull(args=("--record-receipt",), script="gateway-task.sh")

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(marker.exists())
        self.assertEqual(self.head(self.work), expected_main)
        self.assertNotIn("topic-only", (self.work / "README.md").read_text())
        self.assert_no_private_fetch_refs()

    def test_successful_gateway_fails_if_required_receipt_cannot_be_published(self):
        receipt = self.work / ".git/auto-router-pool-gateway.receipt"
        receipt.mkdir()

        result = self.pull(args=("--record-receipt",), script="gateway-task.sh")

        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("tick receipt: write failed", result.stderr)
        unreadable = self.pull(args=("--read-receipt",), script="gateway-task.sh")
        self.assertNotEqual(unreadable.returncode, 0)

    def test_recording_refuses_a_local_only_commit_on_main(self):
        path = self.work / "README.md"
        path.write_text(path.read_text() + "local commit\n")
        self.git("add", "README.md", cwd=self.work)
        self.git("-c", "user.name=t", "-c", "user.email=t@t",
                 "commit", "-qm", "local only", cwd=self.work)
        local = self.head(self.work)
        for script in ("git-pull.sh", "gateway-task.sh"):
            with self.subTest(script=script):
                result = self.pull(args=("--record-receipt",), script=script, gateway_rc=23)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertEqual(self.receipt(script)["status"], "failed")
                self.assertEqual(self.head(self.work), local)
                self.assert_no_private_fetch_refs()

    def test_signal_during_gateway_launch_does_not_orphan_child(self):
        """TERM after launch but before PID capture reaps the child and records failure."""
        started = self.base / "launch-race-child"
        # The DEBUG hook runs before the PID assignment in both versions.
        # Wait for the child to enter Python before signaling the wrapper.
        harness = r"""
source scripts/tick-receipt.sh
tick_file=.git/auto-router-pool-gateway.receipt
tick_begin || exit 1
started=$1
set -T
trap '
    if [[ "$BASH_COMMAND" == "tick_child=\$!" ]]; then
        trap - DEBUG
        for ((i = 0; i < 200; i++)); do
            [[ -s "$started" ]] && break
            sleep .01
        done
        [[ -s "$started" ]] || exit 99
        kill -TERM "$$"
    fi
' DEBUG
tick_run "$2" -c 'import os, signal; print(os.getpid(), flush=True); signal.pause()' > "$started"
"""
        with subprocess.Popen(
            ["bash", "-c", harness, "launch-race", str(started), sys.executable],
            cwd=self.work,
            start_new_session=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ) as proc:
            try:
                rc = proc.wait(timeout=10)
                self.assertTrue(started.exists(), "CLI did not start")
                pid = int(started.read_text())
                with self.assertRaises(ProcessLookupError):
                    os.kill(pid, 0)
                self.assertEqual(rc, 143)
            finally:
                # Also clean up the orphan when running against the old wrapper.
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

        row = self.receipt("gateway-task.sh")
        self.assertEqual((row["status"], row["exit_code"]), ("failed", "143"))

    def test_terminating_recorded_gateway_cannot_publish_success(self):
        started = self.base / "fake-gateway-started"
        launcher = self.work / ".venv/bin/python"
        launcher.write_text('#!/bin/sh\nprintf x > "$STARTED"\nexec sleep 10\n')
        proc = subprocess.Popen(
            ["bash", str(self.work / "scripts/gateway-task.sh"), "--record-receipt"],
            cwd=self.work, env=dict(os.environ, STARTED=str(started)),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            deadline = time.monotonic() + 4
            while not started.exists() and proc.poll() is None and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertTrue(started.exists())
            proc.send_signal(signal.SIGTERM)
            proc.communicate(timeout=4)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        self.assertEqual(proc.returncode, 143)
        row = self.receipt("gateway-task.sh")
        self.assertEqual((row["status"], row["exit_code"]), ("failed", "143"))


if __name__ == "__main__":
    unittest.main()
