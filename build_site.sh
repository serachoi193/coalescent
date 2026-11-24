#!/usr/bin/env bash
# Build the static website into site/ (gitignored).
# Copies the page plus ONLY the Python files the browser needs, so the site runs
# the same tested simulator.py, stats.py, sweep.py and web.py as the repo, and nothing else
# (tests, journal, CLAUDE.md) gets published.
# Used locally and as Render's build command; Render publishes site/.
set -euo pipefail
cd "$(dirname "$0")"

rm -rf site
mkdir -p site/coalescent
cp web/index.html site/
cp coalescent/__init__.py coalescent/simulator.py coalescent/stats.py coalescent/sweep.py coalescent/web.py site/coalescent/

echo "built site/:"
find site -type f | sort
