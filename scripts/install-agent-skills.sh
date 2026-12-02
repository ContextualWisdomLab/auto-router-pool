#!/usr/bin/env bash
# Install the agent skills this repository depends on.
#
# The two writing skills and the diagram skill are vendored under
# .agents/skills, so a clone already has them. pstack is invoked here instead of
# vendored: it is 59 third-party skills, and a library should not ship that much
# unreviewed instruction text into every agent session. Ask for it explicitly.
#
# Usage: scripts/install-agent-skills.sh [--with-pstack]
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

install() {
  local source="$1" skill="$2"
  echo "== $source :: $skill"
  npx --yes skills add "$source" --skill "$skill" --yes
}

install ContextualWisdomLab/korean-writing-skills korean-editing
install ContextualWisdomLab/korean-writing-skills apa7-manuscript-writing
install caru-ini/stack-diagram stack-diagram

if [[ "${1:-}" == "--with-pstack" ]]; then
  echo "== cursor/plugins :: pstack"
  # The plugin lays each skill out under pstack/skills/<name>; install them all.
  listing="$(mktemp)"
  trap 'rm -f "$listing"' EXIT
  git clone --depth 1 --filter=blob:none --no-checkout \
    https://github.com/cursor/plugins.git "$listing" >/dev/null 2>&1
  git -C "$listing" ls-tree -d --name-only HEAD:pstack/skills \
    | while read -r skill; do
        npx --yes skills add cursor/plugins --skill "$skill" --yes \
          || echo "skipped $skill"
      done
fi

echo "done; skills live in $repo_root/.agents/skills"
