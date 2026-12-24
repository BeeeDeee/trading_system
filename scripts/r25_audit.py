"""Research 25: data audit of the ETF and STOCKS books on the development stage (prereg §13).

Usage: python scripts/r25_audit.py alpaca_YYYY-MM-DD
Output: docs/research25/results/data_audit.json (the Czech DATA_AUDIT.md is written by hand from it).
Only bars up to the end of the development stage are inspected (the vault boundary).
"""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from qlab.research25 import alpaca
from qlab.research25.data import EARNINGS_SNAPSHOT, ETF, STOCKS, earnings_days, load_dev, rth_slots, to_date

snapshot = sys.argv[1]
cal = alpaca.load_calendar(snapshot)
slots = rth_slots(cal)
dev_end = to_date(ETF.dev[1])
dev_slots = slots["date"] <= dev_end
early = sorted({r["date"] for r in cal if r["close"] != "16:00" and r["date"] <= str(ETF.dev[1])
                and r["date"] >= str(ETF.dev[0])})
src = Path("data/parquet") / EARNINGS_SNAPSHOT
out = {"snapshot": snapshot, "dev_end": str(ETF.dev[1]), "trading_days": int(len(np.unique(slots["date"][dev_slots]))),
       "slots": int(dev_slots.sum()), "early_closes": early, "assets": {}}


def sharadar_close(table: str, sym: str) -> pl.DataFrame:
    return (pl.scan_parquet(src / f"{table}.parquet").filter(pl.col("ticker") == sym)
            .select("date", "closeadj").collect().sort("date"))


for book, table in ((ETF, "funds"), (STOCKS, "stocks")):
    data = load_dev(book, snapshot)
    for sym in book.assets:
        b = data[sym]
        raw = alpaca.load_raw(snapshot, sym)
        rt = raw["t_ms"]
        keep = rt < slots["end"][dev_slots][-1]
        r = {k: v[keep] for k, v in raw.items()}
        ohlc_bad = int(np.sum((r["l"] > np.minimum(r["o"], r["c"]) + 1e-9) | (r["h"] < np.maximum(r["o"], r["c"]) - 1e-9)
                              | (r["l"] <= 0)))
        n = len(b["c"])
        first_day = str(b["date"][0])
        exp = int((slots["date"][dev_slots] >= b["date"][0]).sum())
        empty = int((b["n30"] == 0).sum())
        partial = int(((b["n30"] > 0) & ~b["real"]).sum())
        lr = np.log(b["c"][1:] / b["c"][:-1])
        big = np.argsort(-np.abs(lr))[:3]
        # daily closes vs Sharadar closeadj (close-to-close log returns on common days)
        last = b["m_last"]
        a = pl.DataFrame({"date": b["date"][last], "a": b["c"][last]})
        s = sharadar_close(table, sym).filter(pl.col("date") <= ETF.dev[1])
        j = a.join(s, on="date", how="inner").sort("date")
        ra = np.diff(np.log(j["a"].to_numpy()))
        rs = np.diff(np.log(j["closeadj"].to_numpy()))
        d = (ra - rs) * 1e4
        miss_s = int(len(a) - len(j))
        miss_a = int(s.filter(pl.col("date") >= b["date"][0]).height - len(j))
        info = {"first_day": first_day, "raw_30m_bars": int(keep.sum()), "duplicates": int(np.sum(np.diff(rt) <= 0)),
                "ohlc_inconsistent_30m": ohlc_bad, "bars_1h": n, "expected_1h": exp,
                "empty_1h": empty, "partial_1h": partial, "real_share": float(b["real"].mean()),
                "largest_1h_moves": [{"t": str(np.datetime64(int(b["t_ms"][i + 1]), "ms")), "log_ret": float(lr[i])}
                                     for i in big],
                "vs_sharadar": {"common_days": int(len(j)), "days_missing_in_sharadar": miss_s,
                                "days_missing_in_alpaca": miss_a, "corr": float(np.corrcoef(ra, rs)[0, 1]),
                                "median_abs_diff_bp": float(np.median(np.abs(d))),
                                "p99_abs_diff_bp": float(np.quantile(np.abs(d), 0.99)),
                                "share_gt_50bp": float(np.mean(np.abs(d) > 50)),
                                "worst": [{"date": str(j["date"][int(i) + 1]), "diff_bp": float(d[i])}
                                          for i in np.argsort(-np.abs(d))[:3]],
                                "total_ret_alpaca": float(np.exp(ra.sum()) - 1),
                                "total_ret_sharadar": float(np.exp(rs.sum()) - 1)}}
        if book is STOCKS:
            e = earnings_days((sym,))[sym]
            e = e[(e >= to_date(ETF.dev[0])) & (e <= dev_end)]
            info["earnings_dev"] = int(len(e))
            info["blackout_share"] = float(b["blackout"].mean())
        out["assets"][sym] = info
        print(sym, json.dumps({k: info[k] for k in ("first_day", "bars_1h", "expected_1h", "empty_1h", "partial_1h")}),
              json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in info["vs_sharadar"].items()
                          if k != "worst"}), flush=True)

p = Path("docs/research25/results/data_audit.json")
p.write_text(json.dumps(out, indent=1))
print("->", p)
