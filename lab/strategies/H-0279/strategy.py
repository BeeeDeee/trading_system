"""H-0279 Pension glide-path duration demand.

60/40 SPY/IEF core; after a funded-status jump event the 40 % bond sleeve sits in TLT
for hold_days sessions, then returns to IEF.
"""
import numpy as np
from lab.framework.api import period_starts, total_return_index

PARAMS = {"hold_days": 5, "q": 0.9}

LOOKBACK = 5        # sessions for R_t and dY_t (card: fixed)
QWINDOW = 252       # trailing quantile window, t-251 .. t, all values valid
REFRACTORY = 5      # no event day in the previous 5 sessions (card: fixed, not a parameter)
W_EQ = 0.5          # accounting weights of the funded-status proxy (card: fixed)
W_DUR = 6.0
SPY_W = 0.6
BOND_W = 0.4


def _ffill(x):
    """Point-in-time forward fill of a 1-d array (carry the last finite value)."""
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
    """FS_t = 0.5 * R_t + 6 * dY_t / 100 (rows <= t only)."""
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
    """Event rows: FS_t > 0, FS_t >= q-quantile of FS[t-251..t] (252 valid values),
    no event in the previous REFRACTORY sessions."""
    T = fs.shape[0]
    ev = np.zeros(T, dtype=bool)
    if T < QWINDOW:
        return ev
    win = np.lib.stride_tricks.sliding_window_view(fs, QWINDOW)      # row i = fs[i .. i+251]
    full = np.all(np.isfinite(win), axis=1)
    thr = np.full(T, np.nan)
    rows = np.arange(QWINDOW - 1, T)
    if np.any(full):
        thr_full = np.quantile(win[full], float(q), axis=1)
        thr[rows[full]] = thr_full
    with np.errstate(invalid="ignore"):
        cand = np.isfinite(thr) & np.isfinite(fs) & (fs > 0.0) & (fs >= thr)
    last = -10 ** 9
    for t in np.flatnonzero(cand):
        if t - last > REFRACTORY:
            ev[t] = True
            last = t
    return ev


def sleeve_in_tlt(ev, hold_days, tlt_ok):
    """Decision row r holds TLT if an event e <= r has r <= e + hold_days - 1 and TLT is tradable."""
    T = ev.shape[0]
    h = int(hold_days)
    ar = np.arange(T)
    last_e = np.maximum.accumulate(np.where(ev, ar, -10 ** 9)) if T else np.zeros(0, dtype=int)
    in_win = (last_e >= 0) & (ar <= last_e + h - 1)
    return in_win & tlt_ok


def target_weights(data, params):
    T = len(data.dates)
    N = len(data.instruments)
    spy = data.col("SPY")
    ief = data.col("IEF")
    tlt = data.col("TLT")

    fs = funded_status(data)
    ev = event_days(fs, params["q"])
    tlt_ok = np.asarray(data.tradable[:, tlt], dtype=bool)
    s = sleeve_in_tlt(ev, params["hold_days"], tlt_ok)

    switch = np.zeros(T, dtype=bool)
    if T > 1:
        switch[1:] = s[1:] != s[:-1]
    month = np.asarray(period_starts(data.dates, "M"), dtype=bool)
    decide = switch | month
    if T:
        decide[0] = True

    w = np.full((T, N), np.nan)
    w[decide] = 0.0
    w[decide, spy] = SPY_W
    w[decide & s, tlt] = BOND_W
    w[decide & ~s, ief] = BOND_W
    return w
