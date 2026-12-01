"""H-0228 Liquidation-sold gold rebound.

Core 60 % SPY / 40 % IEF, rebalanced on the first session of each month. After the close of a stress
session t (SPY close-to-close total return <= -k_sigma * its trailing 63-session daily std, at least 60
valid values) on which GLD and/or SLV (each with a price on t and on >= 63 earlier sessions) also fell,
0.30 of NAV moves from IEF into the marked metals (equal parts) from the open of t+1 for hold_days
sessions, then back to IEF. A new event while a tilt is open restarts the clock and re-splits the tilt.
SHY, TIP, AGG are peer-only and always get weight 0.
"""
import numpy as np
from lab.framework.api import period_starts, total_return_index

PARAMS = {"hold_days": 5, "k_sigma": 1.5}

VOL_WINDOW = 63        # sessions ending t
VOL_MIN_VALID = 60     # valid returns needed in the window
METAL_MIN_HISTORY = 63 # earlier priced sessions needed for a metal to be eligible
TILT_WEIGHT = 0.30
CORE_SPY = 0.60
CORE_IEF = 0.40
METALS = ("GLD", "SLV")
PEERS = ("SHY", "TIP", "AGG")


def cc_returns(data):
    """Close-to-close total return on each row and a validity mask (price on t and on t-1)."""
    idx = total_return_index(data).astype(np.float64)
    close = np.asarray(data.close, dtype=np.float64)
    has_px = np.isfinite(close)
    T, N = idx.shape
    r = np.full((T, N), np.nan)
    valid = np.zeros((T, N), dtype=bool)
    if T > 1:
        with np.errstate(divide="ignore", invalid="ignore"):
            rr = idx[1:] / idx[:-1] - 1.0
        v = has_px[1:] & has_px[:-1] & np.isfinite(rr)
        r[1:] = np.where(v, rr, np.nan)
        valid[1:] = v
    return r, valid, has_px


def trailing_std(x, valid, window, min_valid):
    """Sample std (ddof=1) of x over the `window` rows ending t, using valid values only."""
    T = x.shape[0]
    xv = np.where(valid, x, 0.0)
    c = np.concatenate([[0.0], np.cumsum(valid.astype(np.float64))])
    s1 = np.concatenate([[0.0], np.cumsum(xv)])
    s2 = np.concatenate([[0.0], np.cumsum(xv * xv)])
    hi = np.arange(1, T + 1)
    lo = np.maximum(hi - window, 0)
    n = c[hi] - c[lo]
    a = s1[hi] - s1[lo]
    b = s2[hi] - s2[lo]
    out = np.full(T, np.nan)
    ok = n >= min_valid
    with np.errstate(divide="ignore", invalid="ignore"):
        var = (b - a * a / n) / (n - 1.0)
    var = np.maximum(var, 0.0)
    out[ok] = np.sqrt(var[ok])
    return out


def marked_metals(data, params):
    """(T, 2) bool: GLD / SLV marked after the close of row t (columns in METALS order)."""
    k = float(params["k_sigma"])
    r, valid, has_px = cc_returns(data)
    j_spy = data.col("SPY")
    sigma = trailing_std(r[:, j_spy], valid[:, j_spy], VOL_WINDOW, VOL_MIN_VALID)
    r_spy = r[:, j_spy]
    with np.errstate(invalid="ignore"):
        stress = valid[:, j_spy] & np.isfinite(sigma) & (r_spy <= -k * sigma)
    T = r.shape[0]
    marks = np.zeros((T, len(METALS)), dtype=bool)
    for i, m in enumerate(METALS):
        j = data.col(m)
        px = has_px[:, j]
        earlier = np.concatenate([[0], np.cumsum(px.astype(np.int64))[:-1]])  # priced rows < t
        eligible = px & (earlier >= METAL_MIN_HISTORY)
        with np.errstate(invalid="ignore"):
            down = valid[:, j] & (r[:, j] < 0.0)
        marks[:, i] = stress & eligible & down
    return marks


def target_weights(data, params):
    hold = int(params["hold_days"])
    marks = marked_metals(data, params)
    T = len(data.dates)
    N = len(data.instruments)
    j_spy = data.col("SPY")
    j_ief = data.col("IEF")
    j_met = [data.col(m) for m in METALS]
    for p in PEERS:            # peer-only instruments must exist (fail loudly); never traded
        data.col(p)

    month_start = np.zeros(T, dtype=bool)
    month_start[period_starts(data.dates, "M")] = True
    if T > 0:
        month_start[0] = True  # invest the core from the first decision row

    w = np.full((T, N), np.nan)
    tilt = np.zeros(len(METALS))   # current metal weights
    end_row = -1                   # last decision row of the open tilt (move back to IEF here)
    for t in range(T):
        decide = False
        if marks[t].any():
            tilt = TILT_WEIGHT * marks[t] / marks[t].sum()
            end_row = t + hold    # held from open t+1 for `hold` sessions, back at open t+hold+1
            decide = True
        elif end_row == t:
            tilt = np.zeros(len(METALS))
            end_row = -1
            decide = True
        if month_start[t]:
            decide = True
        if decide:
            row = np.zeros(N)
            row[j_spy] = CORE_SPY
            row[j_ief] = CORE_IEF - tilt.sum()
            for i, j in enumerate(j_met):
                row[j] = tilt[i]
            w[t] = row
    return w
