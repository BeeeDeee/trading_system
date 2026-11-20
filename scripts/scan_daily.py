"""Daily pullback scanner (docs/scanner/README.md). Decision aid, not a study: registers no trials, changes no rules.

    uv run python scripts/scan_daily.py                 # scan, write runs/scanner/<UTC date>.json, the page and the signal log
    uv run python scripts/scan_daily.py --no-alert      # same without the ntfy push
    uv run python scripts/scan_daily.py --test-alert    # send one test push and exit

Output page: $SCANNER_SITE (default runs/scanner/site)/index.html + status.json (portal warning banner).
Push: NTFY_TOPIC (and NTFY_SERVER) from the environment, e.g. ~/.config/scanner/env via scripts/scan_daily.sh.
"""

import json
import os
import sys
import time
import traceback
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from qlab.research20.data import FetchError
from qlab.scanner import etf, fetch, render, rules

OUT = Path("runs/scanner")
SITE = Path(os.environ.get("SCANNER_SITE", OUT / "site"))
LOG = OUT / "signals.jsonl"


def push(title: str, body: str) -> None:
    topic = os.environ.get("NTFY_TOPIC")
    if not topic:
        return
    server = os.environ.get("NTFY_SERVER", "https://ntfy.sh").rstrip("/")
    req = urllib.request.Request(f"{server}/{topic}", data=body.encode(), headers={"Title": title.encode().decode("latin-1", "ignore")})
    try:
        urllib.request.urlopen(req, timeout=15).read()
    except Exception as e:
        print(f"ntfy failed: {e}")


def scan_asset(kind: str, name: str) -> dict:
    try:
        if kind == "stocks":
            d, P, c = fetch.stock_series(name)
        else:
            d, P = fetch.crypto_series(name)
            c = P
        if len(P) < 210:
            raise FetchError(f"only {len(P)} bars")
        return {"asset": name, **rules.snapshot(d, P, c)}
    except (FetchError, KeyError, ValueError) as e:
        return {"asset": name, "error": str(e)}


def log_signals(scan: dict) -> list[str]:
    """Append today's new events to the signal log (deduplicated by date, tier, asset, event); returns the new lines."""
    seen = set()
    if LOG.exists():
        for line in LOG.read_text().splitlines():
            r = json.loads(line)
            seen.add((r["date"], r["tier"], r["asset"], r["event"]))
    rows = []
    a = scan.get("tier_a")
    if a:
        rows += [{"date": a["asof"], "tier": "A-F2", "asset": t, "event": "entry"} for t in a["f2_entered_today"]]
        rows += [{"date": a["asof"], "tier": "A-F2", "asset": t, "event": "exit"} for t in a["f2_exited_today"]]
    for kind in ("stocks", "crypto"):
        for s in scan["watchlist"][kind]:
            if not s.get("error") and s["event"]:
                rows.append({"date": s["asof"], "tier": f"B-{kind}", "asset": s["asset"], "event": s["event"],
                             "close": s["P_close"], "rsi2": s["rsi2"], "dist_sma200": s["dist_sma200"]})
    new = [r for r in rows if (r["date"], r["tier"], r["asset"], r["event"]) not in seen]
    with LOG.open("a") as f:
        for r in new:
            f.write(json.dumps({**r, "logged_at": scan["run_at"]}) + "\n")
    return [f"{r['tier']} {r['event']} {r['asset']} ({r['date']})" for r in new]


def main() -> int:
    if "--test-alert" in sys.argv:
        push("Pullback scanner", "test upozornění")
        print("sent" if os.environ.get("NTFY_TOPIC") else "NTFY_TOPIC not set")
        return 0
    run_at = datetime.now(timezone.utc)
    scan = {"run_at": run_at.strftime("%Y-%m-%d %H:%M UTC"), "alerts": [], "regime": {}}
    try:
        scan["tier_a"] = etf.tier_a()
        age = (run_at.date() - datetime.fromisoformat(scan["tier_a"]["asof"]).date()).days
        if age > 4:
            scan["alerts"].append(f"ETF data jsou {age} dní stará (poslední kompletní den {scan['tier_a']['asof']}); "
                                  "zkontroluj scripts/r20_download.sh")
    except (Exception, SystemExit) as e:   # build_panel raises SystemExit when data are missing
        scan["tier_a"], scan["tier_a_error"] = None, f"{type(e).__name__}: {e}"
        scan["alerts"].append("Tier A: panel výzkumu 20 se nesestavil")
        traceback.print_exc()
    wl = fetch.load_watchlist()
    scan["watchlist"] = {"stocks": [], "crypto": []}
    for kind in ("stocks", "crypto"):
        for name in wl[kind]:
            scan["watchlist"][kind].append(scan_asset(kind, name))
            time.sleep(0.4)
    btc = scan_asset("crypto", "BTCUSDT")
    if not btc.get("error"):
        scan["regime"]["btc"] = {k: btc[k] for k in ("asof", "uptrend", "dist_sma200", "ret30")}
    bad = [s["asset"] for k in ("stocks", "crypto") for s in scan["watchlist"][k] if s.get("error")]
    if bad:
        scan["alerts"].append(f"Chyba dat: {', '.join(bad)}")

    OUT.mkdir(parents=True, exist_ok=True)
    new = log_signals(scan)
    (OUT / f"{run_at.date().isoformat()}.json").write_text(json.dumps(scan, indent=1, default=str))
    SITE.mkdir(parents=True, exist_ok=True)
    tmp = SITE / "index.html.tmp"
    tmp.write_text(render.page(scan))
    tmp.replace(SITE / "index.html")
    (SITE / "status.json").write_text(json.dumps({"title": "Pullback scanner", "last_run": run_at.isoformat(timespec="seconds"),
                                                  "stale_days": 3, "alerts": scan["alerts"]}))
    print(f"{scan['run_at']}: tier A {'ok ' + scan['tier_a']['asof'] if scan['tier_a'] else 'FAILED'}, "
          f"watchlist {sum(len(v) for v in scan['watchlist'].values())} assets, {len(bad)} errors, new events {len(new)}")
    for line in new:
        print("  " + line)
    if new and "--no-alert" not in sys.argv:
        push("Pullback scanner", "\n".join(new))
    return 1 if scan["tier_a"] is None else 0


if __name__ == "__main__":
    sys.exit(main())
