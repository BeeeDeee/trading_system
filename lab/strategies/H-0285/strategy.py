"""H-0285: gold-to-platinum disaster-risk gauge, weekly SPY/IEF tilt around 60/40.

Rules of the card and their code:
(1) GP = ln(GOLD / PLATINUM) of the latest stamped month on or before t. The generic series are already
    aligned (row t = last value known after the close of t) and carried forward; a "stamp" (new month) is the
    first row where both keys are finite, and every later row where either key's value differs from the row
    before. GP is read from the carried values on those stamp rows.
(2) z over the last window_months stamped GP values (sample sd, ddof=1), at least MIN_VALUES (60) values;
    with 60 <= n < window_months all available values are used; below 60 z is undefined.
(3) Decision after the close of the last session of each calendar week (point-in-time approximation: every
    Friday row; if a week has no Friday row, e.g. Good Friday, the decision is taken on the first row of the
    next week, one session late). w_SPY = 0.60 + tilt * clip(z, -1, 1), w_IEF = 1 - w_SPY.
    z undefined, or the latest stamp of either key older than allowed (data month < M - 5, with data month =
    month of the stamp row - 2), gives 60/40. SHY, TLT, LQD, AGG are never traded (weight 0).
"""
import numpy as np

PARAMS = {"tilt": 0.25, "window_months": 120}

BASE_SPY = 0.60
MIN_VALUES = 60          # card: at least 60 monthly values for z
STALE_MONTHS = 5         # card: stale if the latest data month of a key is earlier than M - 5
STAMP_LAG_MONTHS = 2     # card: month m is stamped on the first XNYS session of month m + 2
GOLD_KEY = "gold_platinum_monthly_1d.GOLD"
PLAT_KEY = "gold_platinum_monthly_1d.PLATINUM"


def _changes(x):
    """Rows where a carried-forward series gets a new value (first finite row, or value differs from the row before)."""
    fin = np.isfinite(x)
    prev = np.empty_like(x)
    prev[0] = np.nan
    prev[1:] = x[:-1]
    return fin & (~np.isfinite(prev) | (x != prev))


def _last_true_index(mask):
    """For each row, index of the last True at or before it (-1 if none)."""
    idx = np.where(mask, np.arange(mask.shape[0]), -1)
    return np.maximum.accumulate(idx)


def decision_days(dates):
    """(T,) bool: rows treated as the last session of their calendar week (Friday, or catch-up row)."""
    d = np.asarray(dates).astype("datetime64[D]").astype(np.int64)
    weekday = (d + 3) % 7            # 1970-01-01 was a Thursday; Monday = 0, Friday = 4
    week = (d + 3) // 7              # Monday-start week number
    dec = weekday == 4
    if d.shape[0] > 1:
        new_week = week[1:] != week[:-1]
        prev_not_friday = weekday[:-1] != 4
        dec[1:] |= new_week & prev_not_friday
    return dec


def gp_zscore(data, params):
    """(T,) z-score of the gold/platinum log ratio known after the close of each row, NaN where undefined or stale."""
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
        lo = max(0, k - window + 1)
        vals = gp_ev[lo:k + 1]
        if vals.shape[0] < MIN_VALUES or not np.all(np.isfinite(vals)):
            continue
        sd = np.std(vals, ddof=1)
        if not sd > 0:
            continue
        z_ev[k] = (vals[-1] - np.mean(vals)) / sd

    # carry the z of the latest stamp forward
    pos = np.cumsum(stamp) - 1
    z = np.full(T, np.nan)
    ok = pos >= 0
    z[ok] = z_ev[pos[ok]]

    # staleness: latest data month of either key earlier than M - 5
    month = np.asarray(data.dates).astype("datetime64[M]").astype(np.int64)
    for chg in (chg_g, chg_p):
        last = _last_true_index(chg)
        has = last >= 0
        data_month = np.where(has, month[np.maximum(last, 0)] - STAMP_LAG_MONTHS, np.iinfo(np.int64).min // 2)
        stale = data_month < month - STALE_MONTHS
        z[stale] = np.nan
    return z


def target_weights(data, params):
    T = len(data.dates)
    N = len(data.instruments)
    spy = data.col("SPY")
    ief = data.col("IEF")
    tilt = float(params["tilt"])

    z = gp_zscore(data, params)
    w_spy = np.where(np.isfinite(z), BASE_SPY + tilt * np.clip(np.nan_to_num(z), -1.0, 1.0), BASE_SPY)

    full = np.zeros((T, N), dtype=np.float64)
    full[:, spy] = w_spy
    full[:, ief] = 1.0 - w_spy

    out = np.full((T, N), np.nan)
    dec = decision_days(data.dates)
    out[dec] = full[dec]
    return out
