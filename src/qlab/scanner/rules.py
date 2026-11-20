"""Per-asset indicators and the pullback rule on one price series (tier B, watchlist).

The rule is research 19 H2 unchanged (RSI(2) < 10 above SMA200, exit when P > SMA5 or after 10 bars), applied to
assets it was NOT tested on. Single stocks: research 21 found it below SPY; crypto: research 14 found the edge in the
trend, not the dip. Everything here is descriptive. Row t uses prices up to the close of t only.
"""

import numpy as np

from qlab.research19 import setup as S19
from qlab.research19.signals import rsi_wilder, sma

ENTRY_RSI, RSI_N, MAX_HOLD = S19.RSI_ENTRY, S19.RSI_N, S19.MAX_HOLD


def _col(f, P: np.ndarray, *a) -> np.ndarray:
    return f(P[:, None], np.isfinite(P)[:, None], *a)[:, 0]


def indicators(P: np.ndarray) -> dict[str, np.ndarray]:
    """(T,) arrays for a total-return (or close) series P."""
    P = np.asarray(P, float)
    T = len(P)
    r = np.r_[np.nan, P[1:] / P[:-1] - 1.0]
    vol20 = np.full(T, np.nan)
    for t in range(20, T):
        vol20[t] = np.std(r[t - 19:t + 1], ddof=1)
    hi20 = np.array([P[max(0, t - 19):t + 1].max() for t in range(T)])
    hi252 = np.array([P[max(0, t - 251):t + 1].max() for t in range(T)])
    lag = lambda k: np.r_[np.full(k, np.nan), P[:-k]] if k < T else np.full(T, np.nan)  # noqa: E731
    with np.errstate(invalid="ignore", divide="ignore"):
        return {
            "P": P, "rsi2": _col(rsi_wilder, P, RSI_N), "rsi14": _col(rsi_wilder, P, 14),
            "sma5": _col(sma, P, 5), "sma50": _col(sma, P, 50), "sma200": _col(sma, P, 200),
            "ret5": P / lag(5) - 1.0, "ret20": P / lag(20) - 1.0,
            "mom12_1": lag(21) / lag(252) - 1.0,                       # 12-1 month momentum
            "dd20_vol": (P / hi20 - 1.0) / vol20,                      # pullback from the 20-day high in daily-vol units
            "dd252": P / hi252 - 1.0,
        }


def rule_book(ind: dict[str, np.ndarray]) -> list[dict]:
    """Every rule trade on the series, one position at a time, entry and exit on the close of the signal bar.
    The last trade is open if its `exit` is None."""
    P, rsi, s200, s5 = ind["P"], ind["rsi2"], ind["sma200"], ind["sma5"]
    trades, open_at = [], None
    for t in range(len(P)):
        if open_at is not None:
            if P[t] > s5[t] or t - open_at >= MAX_HOLD:
                trades.append({"entry": open_at, "exit": t, "ret": float(P[t] / P[open_at] - 1.0),
                               "reason": "sma5" if P[t] > s5[t] else "time"})
                open_at = None
            continue
        if np.isfinite(rsi[t]) and np.isfinite(s200[t]) and rsi[t] < ENTRY_RSI and P[t] > s200[t]:
            open_at = t
    if open_at is not None:
        trades.append({"entry": open_at, "exit": None, "ret": float(P[-1] / P[open_at] - 1.0), "reason": None})
    return trades


def snapshot(dates: np.ndarray, P: np.ndarray, close: np.ndarray | None = None) -> dict:
    """Last-bar state of one asset: indicators, trend, rule state and today's event (entry / exit / None).
    `P` drives every rule (total return); `close` is only displayed (defaults to P)."""
    ind = indicators(P)
    book = rule_book(ind)
    t = len(P) - 1
    last = {k: (float(v[t]) if np.isfinite(v[t]) else None) for k, v in ind.items()}
    event, pos = None, None
    if book and book[-1]["exit"] is None:
        e = book[-1]["entry"]
        pos = {"since": str(dates[e]), "bars": t - e, "ret": book[-1]["ret"]}
        event = "entry" if e == t else None
    elif book and book[-1]["exit"] == t:
        event = "exit"
    uptrend = last["sma200"] is not None and last["P"] > last["sma200"]
    P30 = P[t - 30] if t >= 30 else np.nan
    return {"asof": str(dates[t]), "n_bars": len(P), **last,
            "P_close": float((P if close is None else close)[t]), "ret30": float(P[t] / P30 - 1.0) if np.isfinite(P30) else None, "uptrend": uptrend, "position": pos, "event": event,
            "dist_sma200": (last["P"] / last["sma200"] - 1.0) if last["sma200"] else None}
