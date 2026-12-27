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
import subprocess
import tempfile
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
        shutil.copy2(SCRIPT, scripts / "git-pull.sh")
        (scripts / "git-pull.sh").chmod(0o755)

        # The wrapper prefers .venv/bin/python when a virtualenv exists, and
        # resolves that interpreter's installer. Both are stubs: the test is
        # about which command runs, not about installing anything.
        standalone = self.work / ".venv" / "bin" / "python"
        standalone.parent.mkdir(parents=True)
        standalone.write_text("#!/bin/sh\nexit 0\n")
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

    def pull(self, installer_rc=0):
        env = dict(os.environ)
        env["PATH"] = str(self.bin) + os.pathsep + env["PATH"]
        env["INSTALLER_RC"] = str(installer_rc)
        return subprocess.run(
            ["bash", str(self.work / "scripts" / "git-pull.sh")],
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


if __name__ == "__main__":
    unittest.main()
