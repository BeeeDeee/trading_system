"""H-0264 mechanism test: on release sessions with an extreme flow z-score mark TLT and IEF
(+1 after net buying, -1 after net selling). SPY, SHY, SHV, BIL are never marked (peers)."""
import numpy as np

SERIES_KEY = "mof_japan_its_weekly_1d.out_ltdebt"


def _release_rows(x):
    x = np.asarray(x, dtype=np.float64)
    fin = np.isfinite(x)
    rel = np.zeros(x.shape[0], dtype=bool)
    if x.shape[0] == 0:
        return rel
    rel[0] = fin[0]
    prev = x[:-1]
    cur = x[1:]
    rel[1:] = fin[1:] & (~np.isfinite(prev) | (cur != prev))
    return rel


def _event_sides(x, lookback, z_cut):
    x = np.asarray(x, dtype=np.float64)
    lookback = int(lookback)
    idx = np.flatnonzero(_release_rows(x))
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


def events(data, params):
    T = len(data.dates)
    N = len(data.instruments)
    c_tlt = data.col("TLT")
    c_ief = data.col("IEF")
    x = data.series[SERIES_KEY]
    side_t = _event_sides(x, params["lookback_weeks"], float(params["z_cut"]))

    ok = np.asarray(data.tradable, dtype=bool) & np.asarray(data.listed, dtype=bool)
    if data.universe is not None:
        ok = ok & np.asarray(data.universe, dtype=bool)

    mask = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N), dtype=np.float64)
    ev = side_t != 0
    for c in (c_tlt, c_ief):
        m = ev & ok[:, c]
        mask[:, c] = m
        side[:, c] = np.where(m, side_t, 0.0)
    return mask, side
