"""H-0285 mechanism test: SPY marked on weekly decision rows when the gold/platinum z is >= +0.5 (side +1)
or <= -0.5 (side -1). Same z, staleness and weekly rule as strategy.py (copied, not imported)."""
import numpy as np

EVENT_Z = 0.5            # card: |z| >= 0.5
MIN_VALUES = 60
STALE_MONTHS = 5
STAMP_LAG_MONTHS = 2
GOLD_KEY = "gold_platinum_monthly_1d.GOLD"
PLAT_KEY = "gold_platinum_monthly_1d.PLATINUM"


def _changes(x):
    fin = np.isfinite(x)
    prev = np.empty_like(x)
    prev[0] = np.nan
    prev[1:] = x[:-1]
    return fin & (~np.isfinite(prev) | (x != prev))


def _last_true_index(mask):
    idx = np.where(mask, np.arange(mask.shape[0]), -1)
    return np.maximum.accumulate(idx)


def _decision_days(dates):
    d = np.asarray(dates).astype("datetime64[D]").astype(np.int64)
    weekday = (d + 3) % 7
    week = (d + 3) // 7
    dec = weekday == 4
    if d.shape[0] > 1:
        dec[1:] |= (week[1:] != week[:-1]) & (weekday[:-1] != 4)
    return dec


def _gp_zscore(data, params):
    g = np.asarray(data.series[GOLD_KEY], dtype=np.float64)
    p = np.asarray(data.series[PLAT_KEY], dtype=np.float64)
    T = g.shape[0]
    window = int(params["window_months"])
    chg_g = _changes(g)
    chg_p = _changes(p)
    both = np.isfinite(g) & np.isfinite(p)
    both_prev = np.zeros(T, dtype=bool)
    both_prev[1:] = both[:-1]
    stamp = both & (chg_g | chg_p | ~both_prev)
    with np.errstate(divide="ignore", invalid="ignore"):
        gp = np.log(g / p)
    ev_rows = np.flatnonzero(stamp)
    gp_ev = gp[ev_rows]
    z_ev = np.full(ev_rows.shape[0], np.nan)
    for k in range(ev_rows.shape[0]):
        vals = gp_ev[max(0, k - window + 1):k + 1]
        if vals.shape[0] < MIN_VALUES or not np.all(np.isfinite(vals)):
            continue
        sd = np.std(vals, ddof=1)
        if not sd > 0:
            continue
        z_ev[k] = (vals[-1] - np.mean(vals)) / sd
    pos = np.cumsum(stamp) - 1
    z = np.full(T, np.nan)
    ok = pos >= 0
    z[ok] = z_ev[pos[ok]]
    month = np.asarray(data.dates).astype("datetime64[M]").astype(np.int64)
    for chg in (chg_g, chg_p):
        last = _last_true_index(chg)
        has = last >= 0
        data_month = np.where(has, month[np.maximum(last, 0)] - STAMP_LAG_MONTHS, np.iinfo(np.int64).min // 2)
        z[data_month < month - STALE_MONTHS] = np.nan
    return z


def events(data, params):
    T = len(data.dates)
    N = len(data.instruments)
    spy = data.col("SPY")
    z = _gp_zscore(data, params)
    dec = _decision_days(data.dates)
    zz = np.nan_to_num(z, nan=0.0)
    hi = dec & np.isfinite(z) & (zz >= EVENT_Z)
    lo = dec & np.isfinite(z) & (zz <= -EVENT_Z)

    ok = np.asarray(data.tradable[:, spy], dtype=bool)
    if data.universe is not None:
        ok = ok & np.asarray(data.universe[:, spy], dtype=bool)

    mask = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N), dtype=np.float64)
    mask[:, spy] = (hi | lo) & ok
    side[:, spy] = np.where(hi, 1.0, np.where(lo, -1.0, 0.0))
    side[~mask] = 0.0
    return mask, side
