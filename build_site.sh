#!/usr/bin/env bash
# Build the static website into site/ (gitignored).
# Copies the page, ONLY the Python files the browser needs, the Sweep figures and power.csv, so the site runs
# the same tested simulator.py, stats.py, sweep.py and web.py as the repo, and nothing else
# (tests, journal, CLAUDE.md) gets published.
# Used locally and as Render's build command; Render publishes site/.
set -euo pipefail
cd "$(dirname "$0")"

rm -rf site
mkdir -p site/coalescent
cp web/index.html site/
cp coalescent/__init__.py coalescent/simulator.py coalescent/stats.py coalescent/sweep.py coalescent/web.py site/coalescent/
# Sweep tab: only the figures the page shows (regenerate with python -m coalescent.figures)
mkdir -p site/figures
cp figures/heatmap_main.png figures/d_vs_lamd_fine.png figures/sfs_ratio.png site/figures/
# Detect tab: the saved power results (regenerate with python -m coalescent.power, about 17 min)
mkdir -p site/results
cp results/power.csv site/results/

echo "built site/:"
find site -type f | sort
