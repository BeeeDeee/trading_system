"""Research 25: build 1h bars (prereg §3).

    uv run python scripts/r25_build.py binance_2026-10-03    # CRYPTO from the research 15 perp 15m panel
    uv run python scripts/r25_build.py alpaca_2026-12-24     # ETF + STOCKS: 30m SIP bars -> 1h RTH
"""

import sys

import numpy as np

from qlab.research25 import data

snapshot = sys.argv[1]
if snapshot.startswith("alpaca_"):
    for sym in data.ETF.assets + data.STOCKS.assets:
        p = data.build_rth(snapshot, sym)
        with np.load(p) as z:
            print(f"{sym}: {len(z['c'])} bars {z['date'][0]} -> {z['date'][-1]}, real {z['real'].mean():.5f}, "
                  f"empty {(z['n30'] == 0).sum()}, partial {((z['n30'] > 0) & ~z['real']).sum()}, {p}")
    sys.exit()
for sym in data.CRYPTO.assets:
    p = data.build_crypto(snapshot, sym)
    with np.load(p) as z:
        t = z["t_ms"]
        print(f"{sym}: {len(t)} bars {np.datetime64(int(t[0]), 'ms')} -> {np.datetime64(int(t[-1]), 'ms')}, "
              f"real {z['real'].mean():.4f}, funding settlements {(z['fund'] != 0).sum()}, {p}")
