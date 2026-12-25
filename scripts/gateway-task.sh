#!/usr/bin/env bash
# Run one gateway task from the repository's main branch, never from a tree
# that is mid-edit.
#
# The cron entries used to run `.venv/bin/auto-router-pool` directly from the
# checkout, so a tick that fired while a branch was checked out or a file was
# half-saved executed that state. That is how an `UnboundLocalError` from an
# in-progress edit reached the gateway log. This wrapper makes the running code
# and the committed code the same thing:
#
#   * it fetches main, then fast-forwards only, so a task never runs a merge
#     result nobody reviewed;
#   * it refuses to run unless HEAD is main and the tracked tree is clean, so a
#     half-edited file cannot be executed;
#   * a skip is logged and exits 0, because the gateway keeps serving the last
#     applied configuration and a skipped tick must not look like a failure.
#
# The repository lock guards only the fast git sync (fetch + fast-forward).
# Once the checkout is in sync the lock is released *before* the long python
# task starts, so a 14-minute --watch tick no longer starves the maintenance,
# repair-cooldowns and live-fallbacks crons that share this lock. fd 9 is
# closed before the exec, so it never survives into the python process.
#
# Untracked files are ignored: they are not imported.
set -uo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1
cd "$root" || exit 1

gitdir="$(git rev-parse --absolute-git-dir 2>/dev/null)" || gitdir="$root/.git"
lockfile="$gitdir/auto-router-pool-repo.lock"
PROC_LOCKS="${PROC_LOCKS:-/proc/locks}"

# Report the process that holds the repository lock, so a skip names the real
# culprit instead of blaming "the checkout is being pulled." /proc/locks line
# fields for a flock WRITE entry are: $2=FLOCK $4=WRITE $5=PID
# $6="hexmajor:hexminor:indecimal" (the last colon field is the decimal inode
# that stat -c %i reports).
lock_holder() {
    local lockfile="$1" ino pid cmd
    ino="$(stat -c '%i' "$lockfile" 2>/dev/null)" || { echo "unknown"; return; }
    pid="$(awk -v ino="$ino" '
        $2 == "FLOCK" && $4 == "WRITE" {
            n = split($6, a, ":")
            if (a[n] == ino) { print $5; exit }
        }' "$PROC_LOCKS" 2>/dev/null)"
    if [ -z "$pid" ]; then
        echo "unknown"
        return
    fi
    if cmd="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null)" && [ -n "$cmd" ]; then
        echo "$pid ($cmd)"
    else
        echo "$pid"
    fi
}

# --- Phase 1: fast git sync under the repository lock -----------------------
exec 9>"$lockfile" || exit 1
if ! flock -w 120 9; then
    echo "gateway-task: skipped (repository lock held by $(lock_holder "$lockfile"))"
    exit 0
fi

git fetch --quiet origin main 2>/dev/null

branch="$(git branch --show-current 2>/dev/null || true)"
if [ "$branch" != "main" ]; then
    exec 9>&-
    echo "gateway-task: skipped (checked out: ${branch:-detached}, not main)"
    exit 0
fi

if [ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ]; then
    exec 9>&-
    echo "gateway-task: skipped (tracked files modified)"
    exit 0
fi

if ! git merge --ff-only --quiet origin/main 2>/dev/null; then
    exec 9>&-
    echo "gateway-task: skipped (main is not a fast-forward of origin/main)"
    exit 0
fi

# The checkout is in sync. Release the repository lock before the long python
# task so sibling cron jobs are not starved for the whole task run.
exec 9>&-

# --- Phase 2: the long task, lock-free --------------------------------------
# The interpreter is whatever environment the install used: a virtualenv at the
# repository root when there is one, otherwise the system interpreter with the
# source tree on the path. Either way the code that runs is this checkout.
if [ -x .venv/bin/python ]; then
    python=.venv/bin/python
else
    python=python3
fi
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$python" -m auto_router_pool.cli "$@"
