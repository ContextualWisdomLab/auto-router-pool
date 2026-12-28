#!/usr/bin/env bash
# Run one gateway task from the dedicated production checkout, on main,
# never from a tree that is mid-edit.
#
# Cron must point at that production checkout (on s1:
# ~/auto-router-pool-production), never at a development checkout. When cron
# ran from the development checkout, checking out a work branch there stopped
# every allocation tick for about 16 hours (2026-12-26), because this wrapper
# rightly refuses to run branch code. The development checkout's branch is
# now irrelevant to cron, which is the point of the separation.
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
#   * lock contention is logged and exits 0: a sibling tick is running and
#     the next tick picks the work up;
#   * a production checkout that is not on main, has tracked modifications,
#     or has diverged from origin/main exits 1. Those states mean the
#     production checkout itself is broken, and exiting 0 hid exactly that
#     failure for about 16 hours while the gateway served a stale pool.
#
# The repository lock guards only the fast git sync (fetch + fast-forward).
# Once the checkout is in sync, a recorded tick keeps the lock until its receipt
# is published; otherwise it is released *before* the long python task starts,
# so a 14-minute --watch tick no longer starves the other crons. fd 9 is closed
# before unrecorded task execution, so it does not survive into the Python process.
#
# Untracked files are ignored: they are not imported.
set -uo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1
cd "$root" || exit 1

gitdir="$(git rev-parse --absolute-git-dir 2>/dev/null)" || gitdir="$root/.git"
record_tick=false
if [[ "${1:-}" == --read-receipt || "${1:-}" == --record-receipt ]]; then
    source "$root/scripts/tick-receipt.sh" || exit 1
    tick_option "$gitdir/auto-router-pool-gateway.receipt" "$@"
    shift
fi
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

if "$record_tick"; then
    tick_begin || { echo "tick receipt: could not observe checkout" >&2; exit 1; }
fi

if "$record_tick"; then
    if ! tick_pin_fetch; then
        echo "gateway-task: failed (git fetch origin main)" >&2
        exit 1
    fi
else
    # Default mode keeps the original contract: an unreachable origin runs the
    # task on the current checkout rather than skipping the tick.
    git fetch --quiet origin main 2>/dev/null
fi

branch="$(git branch --show-current 2>/dev/null || true)"
if [ "$branch" != "main" ]; then
    exec 9>&-
    if "$record_tick"; then
        echo "gateway-task: skipped (checked out: ${branch:-detached}, not main)"
        exit 0
    fi
    echo "gateway-task: failed (checked out: ${branch:-detached}, not main; cron must run from the dedicated production checkout)"
    exit 1
fi

if [ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ]; then
    exec 9>&-
    if "$record_tick"; then
        echo "gateway-task: skipped (tracked files modified)"
        exit 0
    fi
    echo "gateway-task: failed (tracked files modified in the production checkout)"
    exit 1
fi

if "$record_tick"; then
    if ! tick_validate_fetch; then
        echo "gateway-task: failed (checkout is not an ancestor of fetched main)" >&2
        exit 1
    fi
else
    tick_target=origin/main
fi
if ! git merge --ff-only --quiet "$tick_target" 2>/dev/null; then
    exec 9>&-
    if "$record_tick"; then
        echo "gateway-task: failed (main is not a fast-forward of fetched main)" >&2
        exit 1
    fi
    echo "gateway-task: failed (main is not a fast-forward of origin/main)"
    exit 1
fi
if "$record_tick"; then tick_cleanup_fetch; fi

if ! "$record_tick"; then
    # Fast-forward also succeeds when local main is merely ahead, which would run
    # unpushed, unreviewed commits. The production checkout runs origin/main
    # exactly, nothing else.
    if [ "$(git rev-parse HEAD 2>/dev/null)" != "$(git rev-parse origin/main 2>/dev/null)" ]; then
        exec 9>&-
        echo "gateway-task: failed (main has local commits that are not on origin/main)"
        exit 1
    fi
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
if "$record_tick"; then
    tick_before="$(git rev-parse --verify HEAD 2>/dev/null)" || exit 1
    tick_run "$python" -m auto_router_pool.cli "$@"
    exit $?
fi
exec "$python" -m auto_router_pool.cli "$@"
