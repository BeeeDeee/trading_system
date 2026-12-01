"""H-0229 mechanism_test events: tilt starts of the strategy (same signal and same 4-session same-side rule).

Copy of the signal code of strategy.py (diagnostic.py is a separate file)."""
import numpy as np
from lab.framework.api import total_return_index

PAIRS = (
    ("SSO", "SDS"),
    ("QLD", "QID"),
    ("DDM", "DXD"),
    ("UWM", "TWM"),
    ("UPRO", "SPXU"),
    ("SPXL", "SPXS"),
    ("TQQQ", "SQQQ"),
    ("TNA", "TZA"),
)
BASE_WIN = 126
MIN_OBS = 120
SMOOTH = 5
SMOOTH_MIN = 3
REG_WIN = 504
REG_MIN = 252
HOLD = 5
GAP = 4
MARKED = ("SPY", "QQQ", "IWM")


def _rolling_sum(x, n):
    x = np.asarray(x, dtype=np.float64)
    out = np.full(x.shape, np.nan)
    if x.shape[0] < n:
        return out
    c = np.cumsum(x, axis=0)
    prev = np.concatenate([np.zeros((1,) + x.shape[1:]), c[:-n]], axis=0)
    out[n - 1:] = c[n - 1:] - prev
    return out


def pair_columns(data):
    names = set(data.instruments)
    cols = []
    for bull, bear in PAIRS:
        missing = [tk for tk in (bull, bear) if tk not in names]
        if missing:
            print("H-0229 WARNING: twin pair (%s, %s) dropped, missing from the data: %s" % (bull, bear, ",".join(missing)))
            continue
        cols.append((data.col(bull), data.col(bear)))
    if not cols:
        raise ValueError("H-0229: none of the leveraged-ETF twin pairs is in the data")
    return cols


def bear_lean(dv_bull, dv_bear):
    dv_bull = np.asarray(dv_bull, dtype=np.float64)
    dv_bear = np.asarray(dv_bear, dtype=np.float64)
    vb = np.isfinite(dv_bull) & (dv_bull > 0)
    vs = np.isfinite(dv_bear) & (dv_bear > 0)
    cnt_b = _rolling_sum(vb, BASE_WIN)
    cnt_s = _rolling_sum(vs, BASE_WIN)
    with np.errstate(invalid="ignore"):
        elig = (cnt_b >= MIN_OBS) & (cnt_s >= MIN_OBS)
    both = vb & vs
    lr = np.full(dv_bull.shape, np.nan)
    lr[both] = np.log(dv_bear[both] / dv_bull[both])
    s = _rolling_sum(np.where(both, lr, 0.0), BASE_WIN)
    n = _rolling_sum(both, BASE_WIN)
    with np.errstate(invalid="ignore", divide="ignore"):
        base = s / n
    x = lr - base
    x[~elig] = np.nan
    xv = np.isfinite(x)
    k = xv.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        B = np.where(k > 0, np.where(xv, x, 0.0).sum(axis=1) / np.maximum(k, 1), np.nan)
    bv = np.isfinite(B)
    sb = _rolling_sum(np.where(bv, B, 0.0), SMOOTH)
    nb = _rolling_sum(bv, SMOOTH)
    with np.errstate(invalid="ignore", divide="ignore"):
        Bbar = np.where(nb >= SMOOTH_MIN, sb / nb, np.nan)
    return Bbar


def market_controls(idx):
    idx = np.asarray(idx, dtype=np.float64)
    T = idx.shape[0]
    r5 = np.full(T, np.nan)
    r21 = np.full(T, np.nan)
    lv = np.full(T, np.nan)
    if T > 5:
        r5[5:] = idx[5:] / idx[:-5] - 1.0
    if T > 21:
        r21[21:] = idx[21:] / idx[:-21] - 1.0
        dr = idx[1:] / idx[:-1] - 1.0
        win = np.lib.stride_tricks.sliding_window_view(dr, 21)
        vol = win.std(axis=1, ddof=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            lv[21:] = np.where(vol > 0, np.log(np.where(vol > 0, vol, 1.0)), np.nan)
    return np.column_stack([r5, r21, lv])


def residual_z(Bbar, controls):
    Bbar = np.asarray(Bbar, dtype=np.float64)
    T = Bbar.shape[0]
    X = np.column_stack([np.ones(T), np.asarray(controls, dtype=np.float64)])
    ok = np.isfinite(Bbar) & np.all(np.isfinite(X), axis=1)
    cum = np.cumsum(ok)
    z = np.full(T, np.nan)
    for t in range(T):
        if not ok[t]:
            continue
        lo = max(0, t - REG_WIN + 1)
        nvalid = cum[t] - (cum[lo - 1] if lo > 0 else 0)
        if nvalid < REG_MIN:
            continue
        m = ok[lo:t + 1]
        Xw = X[lo:t + 1][m]
        yw = Bbar[lo:t + 1][m]
        beta = np.linalg.lstsq(Xw, yw, rcond=None)[0]
        res = yw - Xw @ beta
        sd = res.std(ddof=1)
        if sd > 0:
            z[t] = res[-1] / sd
    return z


def signal_z(data):
    cols = pair_columns(data)
    dv = np.asarray(data.dollar_volume, dtype=np.float64)
    dv_bull = dv[:, [c[0] for c in cols]]
    dv_bear = dv[:, [c[1] for c in cols]]
    Bbar = bear_lean(dv_bull, dv_bear)
    idx = np.asarray(total_return_index(data), dtype=np.float64)[:, data.col("SPY")]
    return residual_z(Bbar, market_controls(idx))


def tilt_starts(z, z_entry):
    """Event dates: z at/beyond +-z_entry and no event of the same side in the previous GAP sessions."""
    z = np.asarray(z, dtype=np.float64)
    T = z.shape[0]
    ev = np.zeros(T)
    last = {1: -10 ** 9, -1: -10 ** 9}
    for t in range(T):
        zt = z[t]
        s = 0
        if np.isfinite(zt):
            if zt >= z_entry:
                s = 1
            elif zt <= -z_entry:
                s = -1
        if s != 0 and t - last[s] > GAP:
            last[s] = t
            ev[t] = s
    return ev


def events(data, params):
    z_entry = float(params["z_entry"])
    T = len(data.dates)
    N = len(data.instruments)
    ev = tilt_starts(signal_z(data), z_entry)
    tradable = np.asarray(data.tradable, dtype=bool)
    uni = None if data.universe is None else np.asarray(data.universe, dtype=bool)
    mask = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N))
    for name in MARKED:
        j = data.col(name)
        ok = (ev != 0) & tradable[:, j]
        if uni is not None:
            ok = ok & uni[:, j]
        mask[:, j] = ok
        side[:, j] = np.where(ok, ev, 0.0)
    return mask, side
