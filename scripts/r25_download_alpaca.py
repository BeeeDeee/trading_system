"""Research 25: download 30-minute SIP bars (adjustment=all) and the trading calendar from Alpaca.

Usage: python scripts/r25_download_alpaca.py alpaca_YYYY-MM-DD [SYM ...]
Output: data/raw/alpaca/<snapshot>/bars30/<SYM>.npz and calendar.json (not committed).
Keys: ~/.config/alpaca/env.
"""

import json
import sys
import time
from datetime import date

from qlab.research25 import alpaca
from qlab.research25.data import ETF, RTH_END, RTH_START, STOCKS

snapshot = sys.argv[1]
syms = sys.argv[2:] or list(ETF.assets + STOCKS.assets)
cli = alpaca.Client()
t0 = time.time()
cal = cli.calendar(date(2015, 12, 1), date(2026, 10, 31))
d = alpaca.raw_dir(snapshot)
d.mkdir(parents=True, exist_ok=True)
(d / "calendar.json").write_text(json.dumps(cal))
print(f"calendar: {len(cal)} days {cal[0]['date']}..{cal[-1]['date']}")
end = date.fromordinal(RTH_END.toordinal() + 1)
meta = {"feed": "sip", "adjustment": "all", "timeframe": "30Min", "start": str(RTH_START), "end_excl": str(end),
        "downloaded": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "symbols": {}}
for s in syms:
    b = cli.bars_30min(s, RTH_START, end)
    alpaca.save_raw(snapshot, s, b)
    meta["symbols"][s] = {"bars": int(len(b["t_ms"])), "first": int(b["t_ms"][0]), "last": int(b["t_ms"][-1])}
    print(f"{s}: {len(b['t_ms'])} bars, {cli.calls} calls, {time.time() - t0:.0f}s", flush=True)
(d / "meta.json").write_text(json.dumps(meta, indent=1))
