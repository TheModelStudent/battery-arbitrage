#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# One-shot: initialize git and push this project to YOUR GitHub.
# Run this ON YOUR MAC (not needed if you'd rather do the steps by hand — see README).
#
#   bash push_to_github.sh <github-username> [repo-name]
#
# Examples:
#   bash push_to_github.sh architatri
#   bash push_to_github.sh architatri battery-arbitrage
#
# What it does:
#   1. stamps your GitHub username into the README/pyproject badge & URLs
#   2. creates a fresh git repo + first commit
#   3. creates the GitHub repo and pushes — via the `gh` CLI if you have it,
#      otherwise it prints the exact two commands to finish.
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

USER_NAME="${1:-}"
REPO_NAME="${2:-battery-arbitrage}"

if [[ -z "$USER_NAME" ]]; then
  echo "usage: bash push_to_github.sh <github-username> [repo-name]"; exit 1
fi
if [[ ! -f run_all.py ]]; then
  echo "Run this from inside the battery-arbitrage folder (run_all.py not found here)."; exit 1
fi

echo "· stamping GitHub username '$USER_NAME' into README.md and pyproject.toml"
sed -i.bak "s/USERNAME/${USER_NAME}/g" README.md pyproject.toml && rm -f README.md.bak pyproject.toml.bak

echo "· initializing a fresh git repository"
rm -rf .git                      # clear any partial repo
git init -b main -q
git add -A
git -c user.name="${GIT_AUTHOR_NAME:-$USER_NAME}" \
    -c user.email="${GIT_AUTHOR_EMAIL:-$USER_NAME@users.noreply.github.com}" \
    commit -q -m "Battery day-ahead arbitrage: forecaster + HiGHS dispatch + leak-proof backtester"
echo "· committed $(git rev-list --count HEAD) commit, $(git ls-files | wc -l | tr -d ' ') files tracked"

if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
  echo "· gh CLI detected and authenticated — creating repo and pushing"
  gh repo create "$REPO_NAME" --public --source=. --remote=origin --push
  echo "✓ Done. Your repo: https://github.com/${USER_NAME}/${REPO_NAME}"
else
  cat <<EOF

Almost there — no authenticated 'gh' CLI found, so finish with two commands:

  1) Create an EMPTY repo named '${REPO_NAME}' at  https://github.com/new
     (no README/license — this project already has them)

  2) Then run:
       git remote add origin https://github.com/${USER_NAME}/${REPO_NAME}.git
       git push -u origin main

Tip: to use the automatic path next time, install the GitHub CLI and run 'gh auth login'.
EOF
fi
