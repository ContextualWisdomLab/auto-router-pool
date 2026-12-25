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

# Hold the repository lock from the fetch until this process exits (fd 9
# survives the exec below), so `scripts/git-pull.sh` can never fast-forward the
# checkout out from under a task that is importing it. The pull tick waits a few
# seconds for the lock; this side waits longer, then skips like every other
# reason a tick cannot run.
exec 9>"$gitdir/auto-router-pool-repo.lock" || exit 1
if ! flock -w 120 9; then
    echo "gateway-task: skipped (the checkout is being pulled)"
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
    echo "gateway-task: skipped (checked out: ${branch:-detached}, not main)"
    exit 0
fi

if [ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ]; then
    echo "gateway-task: skipped (tracked files modified)"
    exit 0
fi

if "$record_tick" && ! tick_validate_fetch; then
    echo "gateway-task: failed (checkout is not an ancestor of fetched main)" >&2
    exit 1
fi
if ! "$record_tick"; then tick_target=origin/main; fi
if ! git merge --ff-only --quiet "$tick_target" 2>/dev/null; then
    echo "gateway-task: skipped (main is not a fast-forward of origin/main)"
    exit 0
fi
if "$record_tick"; then tick_cleanup_fetch; fi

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
