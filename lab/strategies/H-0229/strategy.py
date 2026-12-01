"""H-0229: leveraged-ETF twin bear lean (net of SPY move and vol) as contrarian 5-session tilt on a 60/40 SPY/IEF core."""
import numpy as np
from lab.framework.api import period_starts, total_return_index

PARAMS = {"tilt": 0.3, "z_entry": 1.0}

# (bull, bear) twins, signal only, never traded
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
BASE_WIN = 126      # pair baseline / eligibility window (sessions)
MIN_OBS = 120       # sessions with dollar volume required in BASE_WIN, per fund
SMOOTH = 5          # Bbar window
SMOOTH_MIN = 3      # minimum valid B values in the Bbar window
REG_WIN = 504       # trailing OLS window
REG_MIN = 252       # minimum valid rows in the OLS window
HOLD = 5            # tilt length in sessions
GAP = 4             # no new tilt of the same side if one started in the previous GAP sessions
CORE_SPY = 0.60
CORE_IEF = 0.40


def _rolling_sum(x, n):
    """Sum over rows t-n+1..t (x without NaN); NaN where fewer than n rows exist."""
    x = np.asarray(x, dtype=np.float64)
    out = np.full(x.shape, np.nan)
    if x.shape[0] < n:
        return out
    c = np.cumsum(x, axis=0)
    prev = np.concatenate([np.zeros((1,) + x.shape[1:]), c[:-n]], axis=0)
    out[n - 1:] = c[n - 1:] - prev
    return out


def pair_columns(data):
    """Column indices of the twin pairs present in the data; a pair with a missing ticker is dropped (and reported)."""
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
    """Steps 1-2. dv_bull, dv_bear: (T, P) dollar volumes. Returns Bbar (T,)."""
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
    """SPY 5- and 21-session total return and log 21-session realized vol of daily returns, (T, 3)."""
    idx = np.asarray(idx, dtype=np.float64)
    T = idx.shape[0]
    r5 = np.full(T, np.nan)
    r21 = np.full(T, np.nan)
    lv = np.full(T, np.nan)
    if T > 5:
        r5[5:] = idx[5:] / idx[:-5] - 1.0
    if T > 21:
        r21[21:] = idx[21:] / idx[:-21] - 1.0
        dr = idx[1:] / idx[:-1] - 1.0                      # dr[i] = return of row i+1
        win = np.lib.stride_tricks.sliding_window_view(dr, 21)   # win[j] = rows j+1..j+21
        vol = win.std(axis=1, ddof=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            lv[21:] = np.where(vol > 0, np.log(np.where(vol > 0, vol, 1.0)), np.nan)
    return np.column_stack([r5, r21, lv])


def residual_z(Bbar, controls):
    """Step 3: trailing OLS of Bbar on [1, controls] over REG_WIN rows ending at t; z_t = e_t / sd(window residuals)."""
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
            z[t] = res[-1] / sd          # row t is the last valid row of the window
    return z


def signal_z(data):
    cols = pair_columns(data)
    dv = np.asarray(data.dollar_volume, dtype=np.float64)
    dv_bull = dv[:, [c[0] for c in cols]]
    dv_bear = dv[:, [c[1] for c in cols]]
    Bbar = bear_lean(dv_bull, dv_bear)
    idx = np.asarray(total_return_index(data), dtype=np.float64)[:, data.col("SPY")]
    return residual_z(Bbar, market_controls(idx))


def tilt_path(z, z_entry):
    """Step 4 and the tilt clock. Returns (active side per row, start mask, end mask, start side per row)."""
    z = np.asarray(z, dtype=np.float64)
    T = z.shape[0]
    side = np.zeros(T)
    start = np.zeros(T, dtype=bool)
    end = np.zeros(T, dtype=bool)
    ev = np.zeros(T)
    last = {1: -10 ** 9, -1: -10 ** 9}
    act = 0
    act_start = -1
    for t in range(T):
        zt = z[t]
        s = 0
        if np.isfinite(zt):
            if zt >= z_entry:
                s = 1
            elif zt <= -z_entry:
                s = -1
        if act != 0 and t - act_start >= HOLD:
            act = 0
            end[t] = True
        if s != 0 and t - last[s] > GAP:
            act = s
            act_start = t
            last[s] = t
            start[t] = True
            ev[t] = s
        side[t] = act
    return side, start, end, ev


def month_starts(dates):
    ps = np.asarray(period_starts(dates, "M"))
    if ps.dtype == bool:
        return ps
    m = np.zeros(len(dates), dtype=bool)
    m[ps.astype(int)] = True
    return m


def target_weights(data, params):
    tilt = float(params["tilt"])
    z_entry = float(params["z_entry"])
    T = len(data.dates)
    N = len(data.instruments)
    spy, qqq, iwm, ief = data.col("SPY"), data.col("QQQ"), data.col("IWM"), data.col("IEF")

    z = signal_z(data)
    side, start, end, _ = tilt_path(z, z_entry)

    tgt = np.zeros((T, N))
    tgt[:, spy] = CORE_SPY
    tgt[:, ief] = CORE_IEF
    bear = side > 0
    bull = side < 0
    tgt[bear, spy] = CORE_SPY + tilt / 3.0
    tgt[bear, qqq] = tilt / 3.0
    tgt[bear, iwm] = tilt / 3.0
    tgt[bear, ief] = CORE_IEF - tilt
    tgt[bull, spy] = CORE_SPY - tilt
    tgt[bull, ief] = CORE_IEF + tilt

    decide = month_starts(data.dates) | start | end
    if T > 0:
        decide[0] = True
    close = np.asarray(data.close, dtype=np.float64)
    px_ok = np.all(np.isfinite(close[:, [spy, qqq, iwm, ief]]), axis=1)

    w = np.full((T, N), np.nan)
    pending = False
    for t in range(T):
        pending = pending or bool(decide[t])
        if pending and px_ok[t]:
            w[t] = tgt[t]
            pending = False
    return w
