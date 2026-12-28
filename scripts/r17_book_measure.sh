#!/usr/bin/env bash
# Daily measurement of the recorded book (docs/research17/SLIPPAGE_PLAN.md §10): scripts/r17_book_measure.py.
# Runs after the forward job (14:30 UTC), so fresh trades are already protected from pruning and measurable.
cd "$(dirname "$0")/.." || exit 1
mkdir -p runs
exec 9>runs/r17_book_measure.lock
flock -n 9 || { echo "$(date -u +%FT%TZ) already running" >> runs/r17_book_measure.log; exit 0; }
{
  echo "=== $(date -u +%FT%TZ) book measure"
  nice -n 10 /home/kapo/.local/bin/uv run python scripts/r17_book_measure.py
  echo "exit $?"
} >> runs/r17_book_measure.log 2>&1
