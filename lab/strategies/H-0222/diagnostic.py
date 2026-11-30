"""H-0222 mechanism test: at a shock-week decision date, a LIQ-500 member enters the top fraction
(top = 0.2 at the primary, the card's top fifth) of the ridge score and was not in it at the
previous weekly decision; side +1. Pipeline copied verbatim from strategy.py."""
import numpy as np
from lab.framework.api import period_starts, total_return_index
from lab.framework.ml import cs_rank, forward_return, walk_forward

CHG = 5
SHOCK_WIN = 252
VOL_WIN = 63
VOL_MIN = 50
MIN_SCORED = 50
HORIZON = 5
RETRAIN = 63
WINSOR = (1.0, 99.0)


def _ffill(x):
    x = np.asarray(x, dtype=float)
    pos = np.where(np.isfinite(x), np.arange(x.shape[0]), -1)
    pos = np.maximum.accumulate(pos)
    return np.where(pos >= 0, x[np.maximum(pos, 0)], np.nan)


def _change(x, k):
    x = np.asarray(x, dtype=float)
    out = np.full(x.shape[0], np.nan)
    if x.shape[0] > k:
        out[k:] = x[k:] - x[:-k]
    return out


def _rsum(x, n):
    c = np.cumsum(x, axis=0)
    out = c.copy()
    if c.shape[0] > n:
        out[n:] = c[n:] - c[:-n]
    return out


def _rolling_std(x, n):
    x = np.asarray(x, dtype=float)
    v = np.isfinite(x)
    x0 = np.where(v, x, 0.0)
    c = _rsum(v.astype(float), n)
    s = _rsum(x0, n)
    ss = _rsum(x0 * x0, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        var = (ss - s * s / c) / (c - 1.0)
    var = np.maximum(var, 0.0)
    return np.where(c >= n, np.sqrt(var), np.nan)


def _shock_z(x, n):
    d = _change(_ffill(x), CHG)
    sd = _rolling_std(d, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = d / sd
    return np.where(np.isfinite(z) & (sd > 1e-12), z, np.nan)


def _resid_z(y, x, n):
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    v = np.isfinite(y) & np.isfinite(x)
    y0 = np.where(v, y, 0.0)
    x0 = np.where(v, x, 0.0)
    c = _rsum(v.astype(float), n)
    sx, sy = _rsum(x0, n), _rsum(y0, n)
    sxx, sxy, syy = _rsum(x0 * x0, n), _rsum(x0 * y0, n), _rsum(y0 * y0, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        cxx = sxx - sx * sx / c
        cxy = sxy - sx * sy / c
        cyy = syy - sy * sy / c
        b = cxy / cxx
        a = (sy - b * sx) / c
        ssr = np.maximum(cyy - b * cxy, 0.0)
        sd = np.sqrt(ssr / (c - 2.0))
        z = (y - a - b * x) / sd
    ok = v & (c >= n) & (cxx > 1e-14) & (sd > 1e-12) & np.isfinite(z)
    return np.where(ok, z, np.nan)


def _winsorize_row(e, m, lo=WINSOR[0], hi=WINSOR[1]):
    out = e.copy()
    if m.any():
        ql, qh = np.percentile(e[m], [lo, hi])
        out[m] = np.clip(e[m], ql, qh)
    return out


def _top_set(has, score, top):
    out = np.zeros(has.shape[0], dtype=bool)
    cand = np.flatnonzero(has)
    if cand.size == 0:
        return out
    k = max(1, int(np.floor(float(top) * cand.size + 1e-9)))
    order = cand[np.lexsort((cand, -score[cand]))]
    out[order[:k]] = True
    return out


def _decision_rows(dates):
    ps = np.asarray(period_starts(dates, "W"))
    if ps.dtype == bool:
        return np.flatnonzero(ps)
    return np.sort(ps.astype(int))


def _pipeline(data, params):
    uni = data.universe
    if uni is None:
        raise ValueError("H-0222 needs the point-in-time LIQ-500 universe (data.universe is None)")
    uni = np.asarray(uni, dtype=bool)
    T, N = uni.shape
    rows = _decision_rows(data.dates)

    baa = np.asarray(data.series["fred_moody_yields_1d.DBAA"], dtype=float)
    aaa = np.asarray(data.series["fred_moody_yields_1d.DAAA"], dtype=float)
    slope = np.asarray(data.series["fred_macro.T10Y3M"], dtype=float)
    dgs2 = np.asarray(data.series["fred_macro.DGS2"], dtype=float)

    spread_d5 = _change(_ffill(baa) - _ffill(aaa), CHG)
    idx = total_return_index(data)
    mkt5 = np.full(T, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        for s in range(CHG, T, 512):
            e = min(T, s + 512)
            r5 = idx[s:e] / idx[s - CHG:e - CHG] - 1.0
            ok = uni[s:e] & np.isfinite(r5)
            cnt = ok.sum(axis=1)
            sm = np.where(ok, r5, 0.0).sum(axis=1)
            mkt5[s:e] = np.where(cnt > 0, sm / np.maximum(cnt, 1), np.nan)
    del idx
    credit_z = np.nan_to_num(_resid_z(spread_d5, mkt5, SHOCK_WIN), nan=0.0)
    slope_z = np.nan_to_num(_shock_z(slope, SHOCK_WIN), nan=0.0)
    rate_z = np.nan_to_num(_shock_z(dgs2, SHOCK_WIN), nan=0.0)

    ex = data.extras
    debt = ex["sf1_arq_debt"]
    debtc = ex["sf1_arq_debtc"]
    cashneq = ex["sf1_arq_cashneq"]
    assets = ex["sf1_arq_assets"]
    deposits = ex["sf1_arq_deposits"]
    ret_co, ret_oc = data.ret_co, data.ret_oc
    listed, close = data.listed, data.close

    D = rows.size
    scored = np.zeros((D, N), dtype=bool)
    X = np.full((T, N, 5), np.nan, dtype=np.float32)
    for i, t in enumerate(rows):
        a = np.asarray(assets[t], dtype=float)
        dt = np.asarray(debt[t], dtype=float)
        base = np.isfinite(a) & (a > 0) & np.isfinite(dt)
        with np.errstate(divide="ignore", invalid="ignore"):
            lev = dt / a
            std = np.nan_to_num(np.asarray(debtc[t], dtype=float), nan=0.0) / a
            cash = np.nan_to_num(np.asarray(cashneq[t], dtype=float), nan=0.0) / a
            dep = np.nan_to_num(np.asarray(deposits[t], dtype=float), nan=0.0) / a
        s0 = max(0, t - VOL_WIN + 1)
        r = (1.0 + np.asarray(ret_co[s0:t + 1], dtype=float)) * (1.0 + np.asarray(ret_oc[s0:t + 1], dtype=float)) - 1.0
        v = np.asarray(listed[s0:t + 1], dtype=bool) & np.isfinite(np.asarray(close[s0:t + 1], dtype=float)) & np.isfinite(r)
        cnt = v.sum(axis=0)
        r0 = np.where(v, r, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            mu = r0.sum(axis=0) / cnt
            var = (np.where(v, (r - mu) ** 2, 0.0)).sum(axis=0) / (cnt - 1.0)
        vol = np.where(cnt >= VOL_MIN, np.sqrt(np.maximum(var, 0.0)), np.nan)

        m = uni[t] & base & np.isfinite(vol) & np.isfinite(lev) & np.isfinite(std) & np.isfinite(cash) & np.isfinite(dep)
        scored[i] = m
        if not m.any():
            continue
        lev, std, cash, dep, vol = (_winsorize_row(z, m) for z in (lev, std, cash, dep, vol))
        cz, sz, rz = credit_z[t], slope_z[t], rate_z[t]
        X[t, m, 0] = lev[m] * cz
        X[t, m, 1] = std[m] * cz
        X[t, m, 2] = vol[m] * cz
        X[t, m, 3] = dep[m] * sz
        X[t, m, 4] = (std[m] - cash[m]) * rz

    y = cs_rank(forward_return(data, HORIZON), uni)
    score = walk_forward(X, y, horizon=HORIZON, model="ridge", params={"alpha": float(params["alpha"])},
                         retrain_every=RETRAIN, universe=uni)
    del X, y
    score_rows = np.asarray(score, dtype=float)[rows]

    shock_max = np.maximum(np.maximum(np.abs(credit_z), np.abs(slope_z)), np.abs(rate_z))[rows]
    shock = shock_max >= float(params["shock_z"])
    return rows, scored, score_rows, shock, uni


def events(data, params):
    rows, scored, score_rows, shock, uni = _pipeline(data, params)
    T, N = uni.shape
    tradable = np.asarray(data.tradable, dtype=bool)
    top = float(params["top"])
    mask = np.zeros((T, N), dtype=bool)
    prev_top = np.zeros(N, dtype=bool)
    for i, t in enumerate(rows):
        has = scored[i] & np.isfinite(score_rows[i])
        if int(has.sum()) >= MIN_SCORED:
            cur_top = _top_set(has, score_rows[i], top)
        else:
            cur_top = np.zeros(N, dtype=bool)
        if shock[i]:
            mask[t] = cur_top & ~prev_top & uni[t] & tradable[t]
        prev_top = cur_top
    return mask, None
