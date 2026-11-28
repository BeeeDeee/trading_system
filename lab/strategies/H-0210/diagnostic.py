"""H-0210 mechanism events: gbm-only picks against the ridge control on shock-week decision rows.

Same feature, label and walk-forward pipeline as strategy.py (copied: diagnostic.py is a separate
file). Event on shock-week decision row t (|shock| >= shock_z): stock j in the gbm top fifth but not in
the ridge top fifth (side +1), or in the gbm bottom fifth but not in the ridge bottom fifth (side -1).
Fifths are formed exactly as the strategy's legs (scored members, at least 100, n // 5 per leg).
"""
import numpy as np
from lab.framework.api import period_starts, total_return_index
from lab.framework.ml import cs_rank, cs_zscore, forward_return, stack, walk_forward

HORIZON = 5
RETRAIN_EVERY = 126
CS_STEP = 5
SHOCK_WINDOW = 260
SHOCK_MIN = 104
VOL_WINDOW = 252
VOL_MIN = 200
BETA_WINDOW = 252
BETA_MIN = 200
COV_LO = -10.0
COV_HI = 50.0
MIN_SCORED = 100
GBM_FIXED = {"num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 200,
             "subsample": 0.8, "colsample": 0.8}
RIDGE_FIXED = {"alpha": 1.0}


def decision_rows(dates):
    days = np.asarray(period_starts(dates, "W"))
    if days.dtype == bool:
        return np.flatnonzero(days)
    if np.issubdtype(days.dtype, np.integer):
        return days.astype(np.int64)
    return np.flatnonzero(np.isin(dates, days))


def daily_returns(data):
    r = (1.0 + data.ret_co.astype(np.float64)) * (1.0 + data.ret_oc.astype(np.float64)) - 1.0
    valid = np.asarray(data.listed, dtype=bool) & np.isfinite(data.close) & np.isfinite(r)
    return np.where(valid, r, np.nan)


def market_return(r, uni):
    ok = uni & np.isfinite(r)
    n = ok.sum(axis=1)
    s = np.where(ok, r, 0.0).sum(axis=1)
    out = np.full(r.shape[0], np.nan)
    out[n > 0] = s[n > 0] / n[n > 0]
    return out


def credit_shock(cs, m, D):
    K = len(D)
    dcs = np.full(K, np.nan)
    mm = np.full(K, np.nan)
    for k in range(K):
        t = int(D[k])
        if t >= CS_STEP:
            dcs[k] = cs[t] - cs[t - CS_STEP]
            win = m[t - CS_STEP:t]
            if np.all(np.isfinite(win)):
                mm[k] = np.prod(1.0 + win) - 1.0
    shock = np.full(K, np.nan)
    ok = np.isfinite(dcs) & np.isfinite(mm)
    for k in range(K):
        if not ok[k]:
            continue
        lo = max(0, k - SHOCK_WINDOW + 1)
        sel = ok[lo:k + 1]
        if sel.sum() < SHOCK_MIN:
            continue
        y = dcs[lo:k + 1][sel]
        x = mm[lo:k + 1][sel]
        xc = x - x.mean()
        sxx = float(np.dot(xc, xc))
        if sxx <= 0.0:
            continue
        b = float(np.dot(xc, y - y.mean())) / sxx
        resid = y - b * x
        sd = float(np.std(resid, ddof=1))
        if not np.isfinite(sd) or sd <= 0.0:
            continue
        shock[k] = (dcs[k] - b * mm[k]) / sd
    return shock


def window_sums(x, D, w):
    C = np.cumsum(x, axis=0)
    hi = C[D]
    lo_idx = D - w
    lo = C[np.maximum(lo_idx, 0)]
    lo[lo_idx < 0] = 0.0
    return hi - lo


def rolling_vol(r, D):
    valid = np.isfinite(r)
    r0 = np.where(valid, r, 0.0)
    n = window_sums(valid.astype(np.float64), D, VOL_WINDOW)
    s1 = window_sums(r0, D, VOL_WINDOW)
    s2 = window_sums(r0 * r0, D, VOL_WINDOW)
    with np.errstate(invalid="ignore", divide="ignore"):
        var = (s2 - s1 * s1 / n) / (n - 1.0)
    return np.where(n >= VOL_MIN, np.sqrt(np.maximum(var, 0.0)), np.nan)


def anchored_mcap(mc, tri, D):
    T = mc.shape[0]
    fin = np.isfinite(mc)
    prev = np.empty_like(mc)
    prev[0] = np.nan
    prev[1:] = mc[:-1]
    changed = fin & (~np.isfinite(prev) | (mc != prev))
    rows = np.where(changed, np.arange(T, dtype=np.int32)[:, None], np.int32(-1))
    anchor = np.maximum.accumulate(rows, axis=0)[D]
    base = np.maximum(anchor - 1, 0)
    tri_base = np.take_along_axis(tri, base, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = mc[D] * tri[D] / tri_base
    return np.where((anchor >= 0) & fin[D], out, np.nan)


def leverage(debt, mcap):
    with np.errstate(invalid="ignore", divide="ignore"):
        lev = debt / (debt + mcap)
    ok = np.isfinite(debt) & np.isfinite(mcap) & (mcap > 0) & (debt >= 0)
    return np.where(ok, lev, np.nan)


def coverage(ebit, intexp, debt):
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.clip(ebit / intexp, COV_LO, COV_HI)
    nodebt_flag = (debt == 0) & ~(np.isfinite(intexp) & (intexp > 0))
    out = np.where(nodebt_flag, COV_HI, ratio)
    out = np.where(np.isfinite(debt), out, np.nan)
    out = np.where((debt > 0) & ~np.isfinite(intexp), np.nan, out)
    return out


def leg_members(score_row, member_row):
    ok = np.isfinite(score_row) & member_row
    n = int(ok.sum())
    empty = np.zeros(0, dtype=np.int64)
    if n < MIN_SCORED:
        return empty, empty
    idx = np.flatnonzero(ok)
    order = idx[np.argsort(score_row[idx], kind="stable")]
    k = n // 5
    return order[n - k:], order[:k]


def build_features(data):
    uni = data.universe
    if uni is None:
        raise ValueError("H-0210 needs the point-in-time LIQ-500 universe")
    uni = np.asarray(uni, dtype=bool)
    T, N = uni.shape
    D = decision_rows(data.dates)

    cs = (data.series["fred_moody_yields_1d.DBAA"].astype(np.float64)
          - data.series["fred_moody_yields_1d.DAAA"].astype(np.float64))
    r = daily_returns(data)
    m = market_return(r, uni)
    shock = credit_shock(cs, m, D)

    vol = rolling_vol(r, D)
    del r
    tri = total_return_index(data).astype(np.float64)
    mcap = anchored_mcap(data.extras["sf1_arq_marketcap"].astype(np.float64), tri, D)
    del tri
    debt = data.extras["sf1_arq_debt"].astype(np.float64)[D]
    ebit = data.extras["sf1_art_ebit"].astype(np.float64)[D]
    intexp = data.extras["sf1_art_intexp"].astype(np.float64)[D]
    deposits = data.extras["sf1_arq_deposits"].astype(np.float64)[D]

    lev = leverage(debt, mcap)
    cov = coverage(ebit, intexp, debt)
    bank = np.isfinite(deposits) & (deposits > 0)
    elig = (uni[D] & ~bank & np.isfinite(lev) & np.isfinite(vol) & np.isfinite(cov)
            & np.isfinite(shock)[:, None])

    def full(x):
        out = np.full((T, N), np.nan, dtype=np.float32)
        out[D] = np.where(elig, x, np.nan)
        return out

    elig_full = np.zeros((T, N), dtype=bool)
    elig_full[D] = elig
    z_lev = cs_zscore(full(lev), elig_full)
    z_vol = cs_zscore(full(vol), elig_full)
    z_cov = cs_zscore(full(cov), elig_full)
    sh = full(np.broadcast_to(shock[:, None], elig.shape))
    X = stack(z_lev, z_vol, z_cov, sh, z_lev * sh, z_vol * sh, z_cov * sh)
    return D, shock, uni, X


def events(data, params):
    D, shock, uni, X = build_features(data)
    y = cs_rank(forward_return(data, HORIZON), data.universe)
    pg = dict(GBM_FIXED)
    pg["n_estimators"] = int(params["n_estimators"])
    gbm = walk_forward(X, y, horizon=HORIZON, model="gbm", params=pg,
                       retrain_every=RETRAIN_EVERY, universe=uni)
    ridge = walk_forward(X, y, horizon=HORIZON, model="ridge", params=dict(RIDGE_FIXED),
                         retrain_every=RETRAIN_EVERY, universe=uni)
    del X, y
    shock_z = float(params["shock_z"])
    T, N = uni.shape
    tradable = np.asarray(data.tradable, dtype=bool)
    mask = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N))
    for k in range(len(D)):
        if not (np.isfinite(shock[k]) and abs(shock[k]) >= shock_z):
            continue
        t = int(D[k])
        g_long, g_short = leg_members(gbm[t], uni[t])
        if len(g_long) == 0:
            continue
        r_long, r_short = leg_members(ridge[t], uni[t])
        lo = np.setdiff1d(g_long, r_long)
        so = np.setdiff1d(g_short, r_short)
        side[t, lo] = 1.0
        side[t, so] = -1.0
        mask[t, lo] = True
        mask[t, so] = True
    mask &= uni & tradable
    side = np.where(mask, side, 0.0)
    return mask, side
