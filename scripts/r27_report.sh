#!/usr/bin/env bash
# Daily dashboard page of the research 27 P3 paper test (portal tab "Paper P3", /paper/), after the research 20
# ETF snapshot (23:15 UTC). Descriptive only; fetches crypto archives only when a new complete month is due.
cd "$(dirname "$0")/.." || exit 1
mkdir -p runs
exec 9>runs/r27_report.lock
flock -n 9 || { echo "$(date -u +%FT%TZ) already running" >> runs/r27_report.log; exit 0; }
{
  echo "=== $(date -u +%FT%TZ) r27 report"
  /home/kapo/.local/bin/uv run python -W ignore scripts/r27_report.py --out /srv/paper27/site
  echo "exit $?"
} >> runs/r27_report.log 2>&1
