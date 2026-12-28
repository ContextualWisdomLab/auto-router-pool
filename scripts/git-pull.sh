#!/usr/bin/env bash
# Fast-forward this checkout to origin/main on its own schedule.
#
# gateway-task.sh pulls only as a side effect of running a task, and it skips
# the whole tick -- pull included -- when the tree is not on main, is dirty, or
# when the task itself has nothing to do. A day of skipped ticks therefore
# leaves the checkout behind by however many commits landed meanwhile. This
# wrapper separates the pull from the task so the tree tracks origin/main even
# when no task needs to run.
#
# It applies the task wrapper's rules, for the same reason: a pull must never
# produce a tree nobody reviewed.
#
#   * fast-forward only, so no merge commit is created behind your back and a
#     divergence is reported instead of resolved;
#   * only while HEAD is main and the tracked tree is clean, so a pull cannot
#     land on top of a branch checkout or a half-saved file;
#   * under the same flock the task wrapper holds for its whole run, so files
#     are never rewritten while a task is importing or executing them.
#
# Untracked files are ignored: they are not imported, and a pull that refused
# over a stray log file would never advance such a tree.
#
# Lock contention logs its reason and exits 0 -- that tick simply had nothing
# to do. A production checkout that is not on main or has tracked
# modifications, a failed fetch, or a main that has diverged from origin/main
# exits 1, because those need a person to look and exiting 0 hid a stopped
# allocation for about 16 hours on 2026-12-26.
set -uo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1
cd "$root" || exit 1

gitdir="$(git rev-parse --absolute-git-dir 2>/dev/null)" || gitdir="$root/.git"
record_tick=false
if [[ "${1:-}" == --read-receipt || "${1:-}" == --record-receipt ]]; then
    source "$root/scripts/tick-receipt.sh" || exit 1
    tick_option "$gitdir/auto-router-pool-pull.receipt" "$@"
    shift
fi

# A task run holds this lock from its fetch until the process exits (fd 9
# survives the exec in gateway-task.sh), which is minutes. Waiting briefly and
# skipping is right: the next tick picks the pull up.
exec 9>"$gitdir/auto-router-pool-repo.lock" || exit 1
if ! flock -w 30 9; then
    echo "git-pull: skipped (a task run holds the repository lock)"
    exit 0
fi

if "$record_tick"; then
    tick_begin || { echo "tick receipt: could not observe checkout" >&2; exit 1; }
fi

branch="$(git branch --show-current 2>/dev/null || true)"
if [ "$branch" != "main" ]; then
    if "$record_tick"; then
        echo "git-pull: skipped (checked out: ${branch:-detached}, not main)"
        exit 0
    fi
    echo "git-pull: failed (checked out: ${branch:-detached}, not main; cron must run from the dedicated production checkout)"
    exit 1
fi

if [ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ]; then
    if "$record_tick"; then
        echo "git-pull: skipped (tracked files modified)"
        exit 0
    fi
    echo "git-pull: failed (tracked files modified in the production checkout)"
    exit 1
fi

before="$(git rev-parse --short HEAD 2>/dev/null)"

# stderr stays attached: on a pull tick a failed fetch is the finding, not noise.
if "$record_tick"; then
    if ! tick_pin_fetch; then
        echo "git-pull: failed (git fetch origin main)" >&2
        exit 1
    fi
    if ! tick_validate_fetch; then
        echo "git-pull: failed (checkout is not an ancestor of fetched main)" >&2
        exit 1
    fi
else
    if ! git fetch --quiet origin main; then
        echo "git-pull: failed (git fetch origin main)"
        exit 1
    fi
    tick_target=origin/main
fi
if ! git merge --ff-only --quiet "$tick_target" 2>/dev/null; then
    echo "git-pull: failed (main has diverged from origin/main; not fast-forwarding)"
    exit 1
fi
if "$record_tick"; then tick_cleanup_fetch; fi

if ! "$record_tick"; then
    # Fast-forward also succeeds when local main is merely ahead. A production
    # checkout with unpushed local commits is broken, not up to date.
    if [ "$(git rev-parse HEAD 2>/dev/null)" != "$(git rev-parse origin/main 2>/dev/null)" ]; then
        echo "git-pull: failed (main has local commits that are not on origin/main)"
        exit 1
    fi
fi

after="$(git rev-parse --short HEAD 2>/dev/null)"
if [ "$before" = "$after" ]; then
    tick_status=completed
    echo "git-pull: up to date ($after)"
    exit 0
fi
echo "git-pull: advanced $before..$after"

# An editable install is a .pth pointing at src/, so pulled code is live with no
# reinstall -- but a commit that changes pyproject.toml can also change what has
# to be installed (a new dependency, a new entry point), and nothing updates the
# environment for that. Reinstall only in that case, from this checkout's own
# interpreter, and only while the repository lock is held, so a task is never
# importing the package during a half-finished install.
#
# The install must not consult uv.lock: it pins scipy 1.15.3 while this venv has
# 1.18.1, so `uv sync` would downgrade. `uv pip install` (like pip) resolves the
# `scipy>=1.11` requirement against what is installed and leaves it alone.
if [ -n "$(git diff --name-only "$before" "$after" -- pyproject.toml 2>/dev/null)" ]; then
    if [ -x .venv/bin/python ]; then
        python=.venv/bin/python
    else
        python=python3
    fi
    if command -v uv >/dev/null 2>&1; then
        installer=(uv pip install --python "$python" --quiet -e .)
    elif "$python" -m pip --version >/dev/null 2>&1; then
        installer=("$python" -m pip install --quiet --disable-pip-version-check -e .)
    else
        echo "git-pull: failed (pyproject.toml changed in $before..$after, but this environment has neither uv nor pip)"
        exit 1
    fi
    if "${installer[@]}"; then
        echo "git-pull: reinstalled editable package (pyproject.toml changed in $before..$after)"
    else
        echo "git-pull: failed (reinstall after pyproject.toml changed in $before..$after)"
        exit 1
    fi
fi

tick_status=completed
