"""Tier A: the state of the research 20 paper books (F1 ETF trend, F2 RSI(2)) after the last complete day.

Read-only use of the frozen research 19/20 code: the panel, the rules and the simulation are exactly the forward
test's (`qlab.research20.forward`). Only state is reported (positions, today's entries/exits, target weights),
never forward performance: the forward decision belongs to `scripts/r20_forward.py final`.
"""

import numpy as np

from qlab.research19 import etf_trend as ET
from qlab.research19 import rsi2 as R2
from qlab.research20 import forward as F


def tier_a() -> dict:
    p, cash, tickers, t0 = F.build_panel()
    T = len(p.dates)
    last = T - 1
    out = {"asof": str(p.dates[last]), "t0": str(p.dates[t0])}

    # F2: the event simulation from T0; trades with reason "end" are the open positions after the close of `last`
    o = F.run_f2(p, cash, tickers, t0)
    tr = o.trades
    cfg = R2.Config()
    cols = ET.columns(tickers, list(cfg.tickers))
    ind = R2.indicators(p, cols)
    cond, score = R2.entry_mask(ind, cfg)
    row = lambda a: {"ticker": tickers[a], "rsi2": float(ind.rsi[last, a]),  # noqa: E731
                     "dist_sma200": float(ind.P[last, a] / ind.sma200[last, a] - 1.0),
                     "above_sma5": bool(ind.P[last, a] > ind.sma5[last, a])}
    open_ = tr.filter(tr["reason"] == "end")
    out["f2_open"] = [{**row(a), "entry_date": str(p.dates[e]), "bars": int(last - e)}
                      for a, e in zip(open_["asset"].to_list(), open_["entry_day"].to_list())]
    out["f2_entered_today"] = [x["ticker"] for x in out["f2_open"] if x["bars"] == 0]
    out["f2_exited_today"] = [tickers[a] for a in tr.filter((tr["exit_day"] == last) & (tr["reason"] != "end"))["asset"].to_list()]
    out["f2_slots"] = {"used": len(out["f2_open"]), "max": cfg.max_positions}
    out["f2_candidates_today"] = [{**row(a), "score": float(score[last, a])}
                                  for a in sorted(np.flatnonzero(cond[last]), key=lambda a: score[last, a])]
    out["rsi_universe"] = [row(a) for a in cols]

    # F1: ensemble state and target weight per ETF for the next open, plus the change against the previous day
    c1 = ET.Config()
    tc = ET.columns(tickers, list(c1.tickers))
    E, sig = ET.signals(p, tc, c1)
    w = ET.target_weights(E, sig, tc, c1)
    out["f1"] = [{"ticker": tickers[a], "ensemble": float(E[last, a]), "weight": float(w[last, a]),
                  "weight_prev": float(w[last - 1, a])} for a in tc]
    out["f1_invested"] = float(w[last, tc].sum())

    spy = tickers.index("SPY")
    out["spy_above_sma200"] = bool(ind.P[last, spy] > ind.sma200[last, spy])
    out["spy_dist_sma200"] = float(ind.P[last, spy] / ind.sma200[last, spy] - 1.0)
    return out
