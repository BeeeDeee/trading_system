"""H-0218 Leveraged-ETF close-rebalancing concession in single stocks (LIQ-500, learned, hedged 5-day slots).

Decision after the close of row t with rows <= t only; the engine fills at the open of t+1.
The same feature / model / event code is copied in diagnostic.py.
"""
import numpy as np
from lab.framework.ml import cs_rank, cs_zscore, forward_return, stack, walk_forward

PARAMS = {"flow_pct": 0.8, "n_estimators": 100}

# card constants (not in signal.params, so fixed)
SECTORS = ("IWM", "XLF", "XLE", "XLK", "SMH", "IYR", "IBB", "XLB", "XLI", "XLV", "XLU")
SECTOR_FUNDS = {
    "IWM": (("UWM", 2), ("TWM", -2), ("TNA", 3), ("TZA", -3)),
    "XLF": (("UYG", 2), ("SKF", -2), ("FAS", 3), ("FAZ", -3)),
    "XLE": (("DIG", 2), ("DUG", -2), ("ERX", 3), ("ERY", -3)),
    "XLK": (("ROM", 2), ("REW", -2), ("TECL", 3), ("TECS", -3)),
    "SMH": (("USD", 2), ("SSG", -2), ("SOXL", 3), ("SOXS", -3)),
    "IYR": (("URE", 2), ("SRS", -2), ("DRN", 3), ("DRV", -3)),
    "IBB": (("BIB", 2), ("BIS", -2)),
    "XLB": (("UYM", 2), ("SMN", -2)),
    "XLI": (("UXI", 2), ("SIJ", -2)),
    "XLV": (("RXL", 2), ("RXD", -2)),
    "XLU": (("UPW", 2), ("SDP", -2)),
}
MARKET_FUNDS = {
    "SPY": (("SSO", 2), ("SDS", -2), ("UPRO", 3), ("SPXU", -3), ("SPXL", 3), ("SPXS", -3)),
    "QQQ": (("QLD", 2), ("QID", -2), ("TQQQ", 3), ("SQQQ", -3)),
}
VIX_KEY = "fred_macro.VIXCLS"

DV_WIN, DV_MIN = 63, 40            # DV63: median over 63 sessions, >= 40 valid
CORR_WIN, CORR_MIN = 252, 200      # SPY OLS, residual correlation and gamma window
CORR_FLOOR = 0.4                   # assignment floor
FLOW_WIN, FLOW_MIN = 252, 200      # flow-day quantile window (t excluded)
HORIZON = 5                        # label: open t+1 -> open t+6
RETRAIN = 63
GBM_FIXED = {"num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 200}
LEG_FRAC = 0.3                     # top / bottom 30 % of scored members
HOLD = 5                           # cohort open t+1 .. close at open t+6
COHORT_GROSS = 0.2                 # 20 % of NAV per cohort, half events, half hedge
NAME_CAP = 0.02                    # per event name
CHUNK = 256                        # stock columns per block (memory)
TINY = 1e-12


# ----------------------------------------------------------------------------- basic helpers
def _rolling_sum(x, w):
    """Trailing sum over the last w rows including the current one (partial windows at the start)."""
    x = np.asarray(x, dtype=np.float64)
    T = x.shape[0]
    c = np.zeros((T + 1,) + x.shape[1:], dtype=np.float64)
    np.cumsum(x, axis=0, out=c[1:])
    hi = np.arange(1, T + 1)
    lo = np.maximum(hi - w, 0)
    return c[hi] - c[lo]


def _returns(data):
    """Close-to-close total return r = (1+ret_co)(1+ret_oc)-1; valid only with a bar on t and t-1."""
    rco = np.asarray(data.ret_co, dtype=np.float64)
    roc = np.asarray(data.ret_oc, dtype=np.float64)
    r = (1.0 + rco) * (1.0 + roc) - 1.0
    bar = np.isfinite(np.asarray(data.close, dtype=np.float64))
    prev = np.zeros_like(bar)
    prev[1:] = bar[:-1]
    valid = bar & prev & np.isfinite(r)
    r = np.where(valid, r, 0.0)
    return r, valid, bar


def _median_at(x, w, minn, ti, ji, block=40000):
    """Median of x[t-w+1..t, j] over the finite values at the (t, j) pairs; NaN with fewer than minn."""
    out = np.full(ti.shape[0], np.nan)
    lag = np.arange(w - 1, -1, -1)
    for b in range(0, ti.shape[0], block):
        t = ti[b:b + block]
        j = ji[b:b + block]
        rows = t[:, None] - lag[None, :]
        good = rows >= 0
        vals = np.asarray(x[np.maximum(rows, 0), j[:, None]], dtype=np.float64)
        vals[~good] = np.nan
        vals.sort(axis=1)                                   # NaN go to the end
        n = np.isfinite(vals).sum(axis=1)
        lo = np.maximum((n - 1) // 2, 0)
        hi = np.maximum(n // 2, 0)
        med = 0.5 * (np.take_along_axis(vals, lo[:, None], 1)[:, 0] + np.take_along_axis(vals, hi[:, None], 1)[:, 0])
        med[n < minn] = np.nan
        out[b:b + block] = med
    return out


def _trailing_quantile(a, w, minn, q):
    """Linear-interpolated q-quantile of the finite a[t-w..t-1] (row t excluded); NaN with fewer than minn."""
    a = np.asarray(a, dtype=np.float64)
    T = a.shape[0]
    rows = np.arange(T)[:, None] - np.arange(w, 0, -1)[None, :]
    good = rows >= 0
    vals = a[np.maximum(rows, 0)]
    vals[~good] = np.nan
    vals.sort(axis=1)
    n = np.isfinite(vals).sum(axis=1)
    pos = q * np.maximum(n - 1, 0)
    lo = np.floor(pos).astype(np.int64)
    hi = np.ceil(pos).astype(np.int64)
    vlo = np.take_along_axis(vals, lo[:, None], 1)[:, 0]
    vhi = np.take_along_axis(vals, hi[:, None], 1)[:, 0]
    out = vlo + (vhi - vlo) * (pos - lo)
    out[n < minn] = np.nan
    return out


def _market_residual(r, v, rm, vm, w=CORR_WIN, minn=CORR_MIN):
    """SPY-residual return on each row: r - alpha - beta * r_spy, alpha/beta from the trailing w-row OLS."""
    M = v & vm[:, None]
    Mf = M.astype(np.float64)
    x = np.where(M, r, 0.0)
    m = Mf * rm[:, None]
    n = _rolling_sum(Mf, w)
    with np.errstate(divide="ignore", invalid="ignore"):
        mx = _rolling_sum(x, w) / n
        mm = _rolling_sum(m, w) / n
        vmm = _rolling_sum(m * m, w) / n - mm * mm
        cxm = _rolling_sum(x * m, w) / n - mx * mm
        beta = cxm / vmm
        alpha = mx - beta * mm
        ok = (n >= minn) & (vmm > TINY)
        e = r - alpha - beta * rm[:, None]
    return np.where(M & ok, e, np.nan)


def _partial_corr(rx, vx, ry, vy, rm, vm, w=CORR_WIN, minn=CORR_MIN):
    """Correlation and slope of the SPY residuals of columns rx on series ry over the trailing w rows.

    Residuals of an OLS on SPY with intercept over the joint valid sample (x, y and SPY valid),
    computed from moments: cov(ex, ey) = cxy - cxm cym / vmm, var(ex) = vxx - cxm^2 / vmm.
    """
    M = vx & (vy & vm)[:, None]
    Mf = M.astype(np.float64)
    x = np.where(M, rx, 0.0)
    y = Mf * ry[:, None]
    m = Mf * rm[:, None]
    n = _rolling_sum(Mf, w)
    with np.errstate(divide="ignore", invalid="ignore"):
        mx = _rolling_sum(x, w) / n
        my = _rolling_sum(y, w) / n
        mm = _rolling_sum(m, w) / n
        cxy = _rolling_sum(x * y, w) / n - mx * my
        cxm = _rolling_sum(x * m, w) / n - mx * mm
        cym = _rolling_sum(y * m, w) / n - my * mm
        vxx = _rolling_sum(x * x, w) / n - mx * mx
        vyy = _rolling_sum(y * y, w) / n - my * my
        vmm = _rolling_sum(m * m, w) / n - mm * mm
        ce = cxy - cxm * cym / vmm
        vex = vxx - cxm * cxm / vmm
        vey = vyy - cym * cym / vmm
        ok = (n >= minn) & (vmm > TINY) & (vex > TINY) & (vey > TINY)
        corr = np.where(ok, ce / np.sqrt(np.where(ok, vex * vey, 1.0)), np.nan)
        gamma = np.where(ok, ce / np.where(ok, vey, 1.0), np.nan)
    return corr, gamma


# ----------------------------------------------------------------------------- card steps
def _sector_assignment(r, valid, stock_cols, spy, sec_cols):
    """Step (2): best sector by SPY-residual correlation (>= floor), gamma, and the stock's SPY residual."""
    T, N = r.shape
    best_s = np.full((T, N), -1, dtype=np.int16)
    best_c = np.full((T, N), np.nan, dtype=np.float32)
    gamma = np.full((T, N), np.nan, dtype=np.float32)
    e_stk = np.full((T, N), np.nan, dtype=np.float32)
    rm, vm = r[:, spy], valid[:, spy]
    for b in range(0, len(stock_cols), CHUNK):
        cols = stock_cols[b:b + CHUNK]
        rx, vx = r[:, cols], valid[:, cols]
        e_stk[:, cols] = _market_residual(rx, vx, rm, vm)
        bc = np.full((T, len(cols)), -np.inf)
        bs = np.full((T, len(cols)), -1, dtype=np.int16)
        bg = np.full((T, len(cols)), np.nan)
        for k, sc in enumerate(sec_cols):
            corr, g = _partial_corr(rx, vx, r[:, sc], valid[:, sc], rm, vm)
            better = np.isfinite(corr) & (corr > bc)          # ties keep the earlier sector (card order)
            bc = np.where(better, corr, bc)
            bs = np.where(better, k, bs)
            bg = np.where(better, g, bg)
        has = np.isfinite(bc)
        best_c[:, cols] = np.where(has, bc, np.nan)
        best_s[:, cols] = np.where(has, bs, -1)
        gamma[:, cols] = np.where(has, bg, np.nan)
    return best_s, best_c, gamma, e_stk


def _dv63_series(data, name):
    c = data.col(name)
    dv = np.asarray(data.dollar_volume[:, c], dtype=np.float64)[:, None]
    T = dv.shape[0]
    return _median_at(dv, DV_WIN, DV_MIN, np.arange(T), np.zeros(T, dtype=np.int64))


def _fund_footprint(data, funds, bar):
    """sum_k L_k (L_k - 1) DV63[k]; a fund missing from the data, without DV63 or without a bar contributes 0."""
    T = len(data.dates)
    tot = np.zeros(T)
    for name, lev in funds:
        if name not in data.instruments:
            continue
        d = _dv63_series(data, name)
        ok = np.isfinite(d) & bar[:, data.col(name)]
        tot += np.where(ok, lev * (lev - 1) * d, 0.0)
    return tot


def _pressure(data, r, valid, bar):
    """Step (1): sector pressure P[s,t] (T, 11) and market pressure P[m,t] (T,)."""
    T = len(data.dates)
    P = np.full((T, len(SECTORS)), np.nan)
    for k, s in enumerate(SECTORS):
        cs = data.col(s)
        ds = _dv63_series(data, s)
        foot = _fund_footprint(data, SECTOR_FUNDS[s], bar)
        ok = valid[:, cs] & np.isfinite(ds) & (ds > 0)
        P[:, k] = np.where(ok, r[:, cs] * foot / np.where(ok, ds, 1.0), np.nan)
    cspy, cqqq = data.col("SPY"), data.col("QQQ")
    dspy, dqqq = _dv63_series(data, "SPY"), _dv63_series(data, "QQQ")
    fspy = _fund_footprint(data, MARKET_FUNDS["SPY"], bar)
    fqqq = _fund_footprint(data, MARKET_FUNDS["QQQ"], bar)
    den = dspy + dqqq
    okm = valid[:, cspy] & valid[:, cqqq] & np.isfinite(den) & (den > 0)
    Pm = np.where(okm, (r[:, cspy] * fspy + r[:, cqqq] * fqqq) / np.where(okm, den, 1.0), np.nan)
    return P, Pm


def _flow_days(P, flow_pct):
    """Step (5): |P[s,t]| at or above the flow_pct quantile of |P[s,.]| over the previous 252 rows (>= 200 valid)."""
    A = np.abs(P)
    flow = np.zeros(P.shape, dtype=bool)
    for k in range(P.shape[1]):
        thr = _trailing_quantile(A[:, k], FLOW_WIN, FLOW_MIN, float(flow_pct))
        flow[:, k] = np.isfinite(A[:, k]) & np.isfinite(thr) & (A[:, k] >= thr)
    return flow


def _model_inputs(data, params):
    """Steps (1)-(3) and (5): assigned mask, the six features, flow eligibility."""
    if data.universe is None:
        raise ValueError("liq_n card: data.universe is required")
    uni = np.asarray(data.universe, dtype=bool)
    T, N = uni.shape
    is_stock = np.array([a == "us_equity" for a in data.asset_class], dtype=bool)
    stock_cols = np.flatnonzero(is_stock)

    vix = np.asarray(data.series[VIX_KEY], dtype=np.float64).reshape(T)
    r, valid, bar = _returns(data)
    P, Pm = _pressure(data, r, valid, bar)
    del bar
    flow = _flow_days(P, params["flow_pct"])
    spy = data.col("SPY")
    sec_cols = [data.col(s) for s in SECTORS]
    e_sec = _market_residual(r[:, sec_cols], valid[:, sec_cols], r[:, spy], valid[:, spy])   # (T, 11)
    best_s, best_c, gamma, e_stk = _sector_assignment(r, valid, stock_cols, spy, sec_cols)
    del r, valid
    with np.errstate(invalid="ignore"):
        assigned = uni & is_stock[None, :] & (best_c >= CORR_FLOOR)
    del best_c
    sidx = np.maximum(best_s, 0).astype(np.intp)
    del best_s
    eligible = assigned & np.take_along_axis(flow, sidx, axis=1)

    feats = []

    def add_z(f):                                     # per-stock feature, z-scored over the assigned members
        f = np.where(assigned, f, np.nan).astype(np.float32)
        feats.append(np.asarray(cs_zscore(f, assigned), dtype=np.float32))

    def add_raw(v):                                   # date-level feature, raw
        feats.append(np.where(assigned, v[:, None], np.nan).astype(np.float32))

    add_z(np.take_along_axis(P, sidx, axis=1))                      # P[s(j), t], signed
    f_sec = np.take_along_axis(e_sec, sidx, axis=1).astype(np.float32)
    del sidx
    add_z(f_sec)                                                    # SPY-residual return of s(j) on t
    add_z(e_stk - gamma * f_sec)                                    # idiosyncratic return of j on t
    del e_stk, gamma, f_sec

    f_dv = np.full((T, N), np.nan, dtype=np.float32)
    ti, ji = np.nonzero(assigned)
    if ti.size:
        med = _median_at(data.dollar_volume, DV_WIN, DV_MIN, ti, ji)
        with np.errstate(divide="ignore", invalid="ignore"):
            f_dv[ti, ji] = np.where(med > 0, np.log(np.where(med > 0, med, 1.0)), np.nan)
    add_z(f_dv)                                                     # log DV63[j]
    del f_dv, ti, ji

    add_raw(Pm)                                                     # market LETF pressure, raw
    add_raw(vix)                                                    # VIX close known at t, raw
    X = stack(*feats)
    del feats
    return X, assigned, eligible, uni


def _scores(data, params):
    """Step (4): walk-forward LightGBM score, point-in-time, only for assigned members."""
    X, assigned, eligible, uni = _model_inputs(data, params)
    y = cs_rank(forward_return(data, HORIZON), assigned)
    gbm = dict(GBM_FIXED)
    gbm["n_estimators"] = int(params["n_estimators"])
    score = walk_forward(X, y, horizon=HORIZON, model="gbm", params=gbm,
                         retrain_every=RETRAIN, universe=assigned)
    score = np.where(assigned, np.asarray(score, dtype=np.float64), np.nan)
    scored = np.isfinite(score)
    return score, scored, eligible & scored, uni


def _legs(score, scored, frac=LEG_FRAC):
    """Top / bottom floor(frac * n) of the n scored members of each row (stable ties by column order)."""
    T, N = score.shape
    top = np.zeros((T, N), dtype=bool)
    bot = np.zeros((T, N), dtype=bool)
    for t in range(T):
        idx = np.flatnonzero(scored[t])
        n = idx.size
        k = int(np.floor(frac * n + 1e-9))
        if k == 0:
            continue
        order = idx[np.argsort(score[t, idx], kind="stable")]
        bot[t, order[:k]] = True
        top[t, order[n - k:]] = True
    return top, bot


# ----------------------------------------------------------------------------- book
def _cohorts(top, bot, eligible, scored):
    """Step (6): the cohort decided on row t (opened at the open of t+1)."""
    T, N = top.shape
    coh = np.zeros((T, N))
    half = 0.5 * COHORT_GROSS
    for t in range(T):
        L = eligible[t] & top[t]
        S = eligible[t] & bot[t]
        nL, nS = int(L.sum()), int(S.sum())
        E = nL + nS
        if E == 0:
            continue                                   # slot stays in cash
        w = min(half / E, NAME_CAP)                    # excess over the 2 % cap stays in cash
        c = np.zeros(N)
        c[L] = w
        c[S] = -w
        if nL != nS:
            H = scored[t] & ~eligible[t]
            nH = int(H.sum())
            if nH == 0:
                continue                               # no hedge basket: cohort cannot be neutral, stays in cash
            c[H] = -w * (nL - nS) / nH                 # netted opposite basket, equal weight
        coh[t] = c
    return coh


def _book(coh, uni, hold=HOLD):
    T, N = coh.shape
    W = np.zeros((T, N))
    for k in range(hold):
        if k == 0:
            W += coh
        elif k < T:
            W[k:] += coh[:-k]
    W = np.where(uni, W, 0.0)                          # leaving LIQ-500 = closed at the next open
    g = np.abs(W).sum(axis=1)
    scale = np.where(g > 1.0, 1.0 / np.where(g > 0, g, 1.0), 1.0)   # only float rounding can exceed 1
    return W * scale[:, None]


def target_weights(data, params):
    score, scored, eligible, uni = _scores(data, params)
    top, bot = _legs(score, scored)
    coh = _cohorts(top, bot, eligible, scored)
    return _book(coh, uni)
