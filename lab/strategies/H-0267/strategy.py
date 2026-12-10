"""H-0267: yield-level demand and issuance in IG credit.

After a large calm-VIX move of the 10y Treasury yield, hold IG credit ETFs (LQD, VCIT) against a
rate-beta-matched Treasury basket (IEF, IEI, TLH, SHY) in the move's direction, in 5-session cohorts.
"""
import numpy as np

PARAMS = {"move_window": 10, "z_threshold": 0.75}

CREDIT = ("LQD", "VCIT")
TREASURY = ("IEF", "IEI", "TLH", "SHY")
HOLD = 5            # cohort holding period (sessions), fixed by the card
WARMUP = 250        # no signal before row 250 of the view
VOL_WIN = 250       # window of daily yield changes for the scale
VOL_MIN = 200       # minimum valid changes in that window
BETA_WIN = 250      # window of the rate-beta regression
BETA_MIN = 120      # minimum joint observations
BETA_LO, BETA_HI = 0.5, 1.5
MAX_FILL = 5        # never carry a FRED value forward more than 5 sessions
MIN_TREASURY = 3    # Treasury leg needs at least 3 priced ETFs


def cap_stale(x, max_fill):
    """Keep a carried-forward value for at most `max_fill` sessions after its last change, else NaN."""
    x = np.asarray(x, dtype=np.float64)
    T = x.shape[0]
    fin = np.isfinite(x)
    prev = np.full(T, np.nan)
    if T > 1:
        prev[1:] = x[:-1]
    changed = fin & ~(prev == x)
    idx = np.arange(T)
    last = np.maximum.accumulate(np.where(changed, idx, -1))
    age = idx - last
    return np.where(fin & (last >= 0) & (age <= max_fill), x, np.nan)


def lag(x, k):
    """x shifted down by k >= 0 rows (row t holds x[t-k]); NaN for the first k rows."""
    x = np.asarray(x, dtype=np.float64)
    out = np.full(x.shape, np.nan)
    if k == 0:
        return x.copy()
    if k < x.shape[0]:
        out[k:] = x[:-k]
    return out


def rolling_sum(a, n):
    """Trailing sum over the n rows ending t (fewer at the start)."""
    a = np.asarray(a, dtype=np.float64)
    c = np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(a, axis=0)])
    T = a.shape[0]
    hi = np.arange(1, T + 1)
    lo = np.maximum(hi - n, 0)
    return c[hi] - c[lo]


def rolling_std_valid(x, n, min_n):
    """Sample std (ddof=1) of the finite values among the n rows ending t; NaN with < min_n values."""
    x = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(x)
    a = np.where(ok, x, 0.0)
    cnt = rolling_sum(ok.astype(np.float64), n)
    s1 = rolling_sum(a, n)
    s2 = rolling_sum(a * a, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        var = (s2 - s1 * s1 / cnt) / (cnt - 1.0)
    var = np.maximum(var, 0.0)
    return np.where(cnt >= min_n, np.sqrt(var), np.nan)


def rolling_beta(yv, xv, n, min_n):
    """OLS slope of yv on xv (with intercept) over the n rows ending t, joint finite obs only."""
    yv = np.asarray(yv, dtype=np.float64)
    xv = np.asarray(xv, dtype=np.float64)
    ok = np.isfinite(yv) & np.isfinite(xv)
    x0 = np.where(ok, xv, 0.0)
    y0 = np.where(ok, yv, 0.0)
    cnt = rolling_sum(ok.astype(np.float64), n)
    sx = rolling_sum(x0, n)
    sy = rolling_sum(y0, n)
    sxy = rolling_sum(x0 * y0, n)
    sxx = rolling_sum(x0 * x0, n)
    num = cnt * sxy - sx * sy
    den = cnt * sxx - sx * sx
    with np.errstate(invalid="ignore", divide="ignore"):
        b = num / den
    return np.where((cnt >= min_n) & (den > 0), b, np.nan)


def signal(y_raw, v_raw, W, thr):
    """Active flag and side d_t from the (already clock-aligned) DGS10 and VIXCLS series."""
    y = cap_stale(y_raw, MAX_FILL)
    v = cap_stale(v_raw, MAX_FILL)
    T = y.shape[0]
    dy = y - lag(y, 1)
    s = rolling_std_valid(dy, VOL_WIN, VOL_MIN) * np.sqrt(W)
    dY = y - lag(y, W)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(s > 0, dY / s, np.nan)
    v_start = lag(v, W)
    gate = np.isfinite(v) & np.isfinite(v_start) & (v <= v_start)
    active = np.isfinite(z) & (np.abs(z) >= thr) & gate & (np.arange(T) >= WARMUP)
    d = np.where(active, np.sign(z), 0.0)
    return active, d, z


def leg_returns(ret_cc, priced, cols, min_n):
    """Equal-weight daily close-to-close return of the instruments priced on t and t-1."""
    r = ret_cc[:, cols]
    p = priced[:, cols]
    p_prev = np.zeros_like(p)
    p_prev[1:] = p[:-1]
    ok = p & p_prev & np.isfinite(r)
    n = ok.sum(axis=1)
    s = np.where(ok, r, 0.0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = s / n
    return np.where(n >= min_n, out, np.nan)


def book(y_raw, v_raw, priced, ret_cc, c_cols, t_cols, W, thr):
    """(T, N) target weights: the mean of the cohorts opened on the last HOLD sessions."""
    T, N = priced.shape
    active, d, _ = signal(y_raw, v_raw, W, thr)
    rc = leg_returns(ret_cc, priced, c_cols, 1)
    rt = leg_returns(ret_cc, priced, t_cols, MIN_TREASURY)
    b = np.clip(rolling_beta(rc, rt, BETA_WIN, BETA_MIN), BETA_LO, BETA_HI)

    pc = priced[:, c_cols]
    pt = priced[:, t_cols]
    nc = pc.sum(axis=1)
    nt = pt.sum(axis=1)
    opens = active & (nc >= 1) & (nt >= MIN_TREASURY) & np.isfinite(b)

    bb = np.where(opens, b, 0.0)
    dd = np.where(opens, d, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        wc = np.where(opens, dd / (1.0 + bb) / np.maximum(nc, 1), 0.0)
        wt = np.where(opens, -dd * bb / (1.0 + bb) / np.maximum(nt, 1), 0.0)
    coh = np.zeros((T, N))
    coh[:, c_cols] = pc * wc[:, None]
    coh[:, t_cols] = pt * wt[:, None]

    out = np.zeros((T, N))
    for k in range(HOLD):
        out[k:] += coh[: T - k] / HOLD
    return out


def target_weights(data, params):
    W = int(params["move_window"])
    thr = float(params["z_threshold"])
    y_raw = np.asarray(data.series["fred_macro.DGS10"], dtype=np.float64)
    v_raw = np.asarray(data.series["fred_macro.VIXCLS"], dtype=np.float64)
    c_cols = [data.col(n) for n in CREDIT]
    t_cols = [data.col(n) for n in TREASURY]

    close = np.asarray(data.close, dtype=np.float64)
    priced = np.asarray(data.listed, dtype=bool) & np.isfinite(close)
    ret_co = np.asarray(data.ret_co, dtype=np.float64)
    ret_oc = np.asarray(data.ret_oc, dtype=np.float64)
    ret_cc = (1.0 + ret_co) * (1.0 + ret_oc) - 1.0

    w = book(y_raw, v_raw, priced, ret_cc, c_cols, t_cols, W, thr)
    if data.universe is not None:
        w = np.where(np.asarray(data.universe, dtype=bool), w, 0.0)
    return w
