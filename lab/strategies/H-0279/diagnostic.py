"""H-0279 mechanism test: on each funded-status event day mark TLT, TLH, EDV (listed, tradable) with +1.

The event code is copied from strategy.py (diagnostic.py is a separate file).
"""
import numpy as np
from lab.framework.api import total_return_index

LOOKBACK = 5
QWINDOW = 252
REFRACTORY = 5
W_EQ = 0.5
W_DUR = 6.0
MARKED = ("TLT", "TLH", "EDV")


def _ffill(x):
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    idx = np.where(ok, np.arange(x.shape[0]), -1)
    idx = np.maximum.accumulate(idx)
    out = np.full(x.shape[0], np.nan)
    has = idx >= 0
    out[has] = x[idx[has]]
    return out


def _lagged_change(x, k):
    out = np.full(x.shape[0], np.nan)
    if x.shape[0] > k:
        out[k:] = x[k:] - x[:-k]
    return out


def funded_status(data):
    spy = data.col("SPY")
    idx = total_return_index(data)[:, spy].astype(float)
    T = idx.shape[0]
    r = np.full(T, np.nan)
    if T > LOOKBACK:
        r[LOOKBACK:] = idx[LOOKBACK:] / idx[:-LOOKBACK] - 1.0
    y = _ffill(data.series["fred_moody_yields_1d.DAAA"])
    dy = _lagged_change(y, LOOKBACK)
    fs = W_EQ * r + W_DUR * dy / 100.0
    fs[~np.isfinite(fs)] = np.nan
    return fs


def event_days(fs, q):
    T = fs.shape[0]
    ev = np.zeros(T, dtype=bool)
    if T < QWINDOW:
        return ev
    win = np.lib.stride_tricks.sliding_window_view(fs, QWINDOW)
    full = np.all(np.isfinite(win), axis=1)
    thr = np.full(T, np.nan)
    rows = np.arange(QWINDOW - 1, T)
    if np.any(full):
        thr[rows[full]] = np.quantile(win[full], float(q), axis=1)
    with np.errstate(invalid="ignore"):
        cand = np.isfinite(thr) & np.isfinite(fs) & (fs > 0.0) & (fs >= thr)
    last = -10 ** 9
    for t in np.flatnonzero(cand):
        if t - last > REFRACTORY:
            ev[t] = True
            last = t
    return ev


def events(data, params):
    T = len(data.dates)
    N = len(data.instruments)
    ev = event_days(funded_status(data), params["q"])
    mask = np.zeros((T, N), dtype=bool)
    listed = np.asarray(data.listed, dtype=bool)
    tradable = np.asarray(data.tradable, dtype=bool)
    ok = listed & tradable
    if data.universe is not None:
        ok = ok & np.asarray(data.universe, dtype=bool)
    for name in MARKED:
        j = data.col(name)
        mask[:, j] = ev & ok[:, j]
    return mask, None
