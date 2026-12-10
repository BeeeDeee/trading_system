"""H-0264: Japanese foreign-bond buying waves into US Treasuries.

60/40 book (SPY / bond sleeve). The sleeve sits in IEF; after an extreme weekly MoF net purchase
(z >= z_cut) of foreign long-term debt it moves to TLT, after an extreme net sale (z <= -z_cut) to SHY,
for HOLD_DAYS sessions. SHV and BIL are event-study peers only and are never held.
"""
import numpy as np
from lab.framework.api import period_starts

PARAMS = {"lookback_weeks": 52, "z_cut": 1.0}

SERIES_KEY = "mof_japan_its_weekly_1d.out_ltdebt"
HOLD_DAYS = 5          # card: "for hold_days sessions" (title: 5 sessions); not in signal.params
W_EQ = 0.6
W_SLEEVE = 0.4


def release_rows(x):
    """Release sessions of a carried-forward weekly series: the first finite row and every finite row
    whose value differs from the previous row. Rows <= t only."""
    x = np.asarray(x, dtype=np.float64)
    fin = np.isfinite(x)
    rel = np.zeros(x.shape[0], dtype=bool)
    if x.shape[0] == 0:
        return rel
    rel[0] = fin[0]
    prev = x[:-1]
    cur = x[1:]
    changed = fin[1:] & (~np.isfinite(prev) | (cur != prev))
    rel[1:] = changed
    return rel


def event_sides(x, lookback, z_cut):
    """(T,) float: +1 / -1 on release sessions with an extreme flow z-score, 0 elsewhere."""
    x = np.asarray(x, dtype=np.float64)
    lookback = int(lookback)
    rel = release_rows(x)
    idx = np.flatnonzero(rel)
    vals = x[idx]
    side = np.zeros(x.shape[0], dtype=np.float64)
    for k in range(lookback, idx.shape[0]):
        prev = vals[k - lookback:k]
        sd = np.std(prev, ddof=1) if lookback > 1 else np.nan
        if not np.isfinite(sd) or sd <= 0:
            continue
        z = (vals[k] - np.mean(prev)) / sd
        if z >= z_cut:
            side[idx[k]] = 1.0
        elif z <= -z_cut:
            side[idx[k]] = -1.0
    return side


def tilt_path(side, hold_days):
    """(T,) tilt per decision row: an event on row e sets rows e .. e+hold_days-1 (held from the open of
    e+1 to the open of e+1+hold_days); a later event overwrites with its own side and restarts the clock."""
    T = side.shape[0]
    tilt = np.zeros(T, dtype=np.float64)
    for e in np.flatnonzero(side != 0):
        tilt[e:min(T, e + hold_days)] = side[e]
    return tilt


def _month_starts(dates):
    ps = np.asarray(period_starts(dates, "M"))
    if ps.dtype == bool:
        m = ps.copy()
    else:
        m = np.zeros(len(dates), dtype=bool)
        m[ps.astype(np.int64)] = True
    if m.shape[0] > 0:
        m[0] = True       # the book is invested from the first row of the view
    return m


def target_weights(data, params):
    T = len(data.dates)
    N = len(data.instruments)
    c_spy = data.col("SPY")
    c_ief = data.col("IEF")
    c_tlt = data.col("TLT")
    c_shy = data.col("SHY")
    data.col("SHV")       # peers, never held: fail loudly if missing
    data.col("BIL")
    x = data.series[SERIES_KEY]

    side = event_sides(x, params["lookback_weeks"], float(params["z_cut"]))
    tilt = tilt_path(side, HOLD_DAYS)

    close = np.asarray(data.close, dtype=np.float64)
    listed = np.asarray(data.listed, dtype=bool)
    has_tlt = listed[:, c_tlt] & np.isfinite(close[:, c_tlt])
    has_shy = listed[:, c_shy] & np.isfinite(close[:, c_shy])

    sleeve = np.full(T, c_ief, dtype=np.int64)
    sleeve[(tilt > 0) & has_tlt] = c_tlt
    sleeve[(tilt < 0) & has_shy] = c_shy

    decide = _month_starts(data.dates)
    if T > 1:
        decide[1:] |= sleeve[1:] != sleeve[:-1]

    w = np.full((T, N), np.nan, dtype=np.float64)
    rows = np.flatnonzero(decide)
    w[rows, :] = 0.0
    w[rows, c_spy] = W_EQ
    w[rows, sleeve[rows]] = W_SLEEVE
    return w
