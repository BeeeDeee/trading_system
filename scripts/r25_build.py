"""Research 25: build 1h bars of the CRYPTO book from the research 15 perp 15m panel (prereg §3).

    uv run python scripts/r25_build.py binance_2026-10-03
"""

import sys

import numpy as np

from qlab.research25 import data

snapshot = sys.argv[1]
for sym in data.CRYPTO.assets:
    p = data.build_crypto(snapshot, sym)
    with np.load(p) as z:
        t = z["t_ms"]
        print(f"{sym}: {len(t)} bars {np.datetime64(int(t[0]), 'ms')} -> {np.datetime64(int(t[-1]), 'ms')}, "
              f"real {z['real'].mean():.4f}, funding settlements {(z['fund'] != 0).sum()}, {p}")
