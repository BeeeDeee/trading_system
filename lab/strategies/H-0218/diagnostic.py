"""H-0218 mechanism_test events: assigned stock on a sector flow day whose model score is in the top 30 %
(side +1) or bottom 30 % (side -1) of the date's scored members. Copy of the strategy's feature, model and
leg code (strategy.py), so events are exactly the strategy's cohort event names."""
import numpy as np
from lab.framework.ml import cs_rank, cs_zscore, forward_return, stack, walk_forward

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

DV_WIN, DV_MIN = 63, 40
CORR_WIN, CORR_MIN = 252, 200
CORR_FLOOR = 0.4
FLOW_WIN, FLOW_MIN = 252, 200
HORIZON = 5
RETRAIN = 63
GBM_FIXED = {"num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 200}
LEG_FRAC = 0.3
CHUNK = 256
TINY = 1e-12


def _rolling_sum(x, w):
    x = np.asarray(x, dtype=np.float64)
    T = x.shape[0]
    c = np.zeros((T + 1,) + x.shape[1:], dtype=np.float64)
    np.cumsum(x, axis=0, out=c[1:])
    hi = np.arange(1, T + 1)
    lo = np.maximum(hi - w, 0)
    return c[hi] - c[lo]


def _returns(data):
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
    out = np.full(ti.shape[0], np.nan)
    lag = np.arange(w - 1, -1, -1)
    for b in range(0, ti.shape[0], block):
        t = ti[b:b + block]
        j = ji[b:b + block]
        rows = t[:, None] - lag[None, :]
        good = rows >= 0
        vals = np.asarray(x[np.maximum(rows, 0), j[:, None]], dtype=np.float64)
        vals[~good] = np.nan
        vals.sort(axis=1)
        n = np.isfinite(vals).sum(axis=1)
        lo = np.maximum((n - 1) // 2, 0)
        hi = np.maximum(n // 2, 0)
        med = 0.5 * (np.take_along_axis(vals, lo[:, None], 1)[:, 0] + np.take_along_axis(vals, hi[:, None], 1)[:, 0])
        med[n < minn] = np.nan
        out[b:b + block] = med
    return out


def _trailing_quantile(a, w, minn, q):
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


def _sector_assignment(r, valid, stock_cols, spy, sec_cols):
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
            better = np.isfinite(corr) & (corr > bc)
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
    A = np.abs(P)
    flow = np.zeros(P.shape, dtype=bool)
    for k in range(P.shape[1]):
        thr = _trailing_quantile(A[:, k], FLOW_WIN, FLOW_MIN, float(flow_pct))
        flow[:, k] = np.isfinite(A[:, k]) & np.isfinite(thr) & (A[:, k] >= thr)
    return flow


def _model_inputs(data, params):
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
    e_sec = _market_residual(r[:, sec_cols], valid[:, sec_cols], r[:, spy], valid[:, spy])
    best_s, best_c, gamma, e_stk = _sector_assignment(r, valid, stock_cols, spy, sec_cols)
    del r, valid
    with np.errstate(invalid="ignore"):
        assigned = uni & is_stock[None, :] & (best_c >= CORR_FLOOR)
    del best_c
    sidx = np.maximum(best_s, 0).astype(np.intp)
    del best_s
    eligible = assigned & np.take_along_axis(flow, sidx, axis=1)

    feats = []

    def add_z(f):
        f = np.where(assigned, f, np.nan).astype(np.float32)
        feats.append(np.asarray(cs_zscore(f, assigned), dtype=np.float32))

    def add_raw(v):
        feats.append(np.where(assigned, v[:, None], np.nan).astype(np.float32))

    add_z(np.take_along_axis(P, sidx, axis=1))
    f_sec = np.take_along_axis(e_sec, sidx, axis=1).astype(np.float32)
    del sidx
    add_z(f_sec)
    add_z(e_stk - gamma * f_sec)
    del e_stk, gamma, f_sec

    f_dv = np.full((T, N), np.nan, dtype=np.float32)
    ti, ji = np.nonzero(assigned)
    if ti.size:
        med = _median_at(data.dollar_volume, DV_WIN, DV_MIN, ti, ji)
        with np.errstate(divide="ignore", invalid="ignore"):
            f_dv[ti, ji] = np.where(med > 0, np.log(np.where(med > 0, med, 1.0)), np.nan)
    add_z(f_dv)
    del f_dv, ti, ji

    add_raw(Pm)
    add_raw(vix)
    X = stack(*feats)
    del feats
    return X, assigned, eligible, uni


def _scores(data, params):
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


def events(data, params):
    score, scored, eligible, uni = _scores(data, params)
    top, bot = _legs(score, scored)
    tradable = np.asarray(data.tradable, dtype=bool)
    mask = eligible & (top | bot) & uni & tradable
    side = np.where(top, 1.0, -1.0)
    return mask, side
