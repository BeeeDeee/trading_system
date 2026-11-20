#!/usr/bin/env bash
# Daily pullback scanner (docs/scanner/README.md), after the research 20 download (cron 23:15 UTC) and the UTC day close.
# Optional: ~/.config/scanner/env with NTFY_TOPIC=... (NTFY_SERVER=...) and SCANNER_SITE=/srv/scanner/site.
cd "$(dirname "$0")/.." || exit 1
mkdir -p runs
exec 9>runs/scanner.lock
flock -n 9 || { echo "$(date -u +%FT%TZ) already running" >> runs/scanner.log; exit 0; }
ENVF="$HOME/.config/scanner/env"
[ -r "$ENVF" ] && { set -a; . "$ENVF"; set +a; }
{
  echo "=== $(date -u +%FT%TZ) scan"
  /home/kapo/.local/bin/uv run python scripts/scan_daily.py "$@"
  echo "exit $?"
} >> runs/scanner.log 2>&1
