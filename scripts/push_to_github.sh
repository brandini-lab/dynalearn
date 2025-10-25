#!/usr/bin/env bash
# Helper script: initialize local git repo and push to GitHub.
# Usage:
#   ./scripts/push_to_github.sh <your_github_repo_url>
#
# Example:
#   ./scripts/push_to_github.sh git@github.com:yourname/dynalearn.git

set -e
if [ -z "$1" ]; then
  echo "Usage: $0 <repo_url>"
  exit 1
fi

REPO_URL="$1"
git init
git add .
git commit -m "Initial commit: DynaLearn scaffold"
git branch -M main
git remote add origin "$REPO_URL"
git push -u origin main
