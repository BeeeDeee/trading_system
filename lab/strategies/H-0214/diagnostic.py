"""H-0214 mechanism-test events: on a qualifying decision date (session after a scheduled CPI / Employment
Situation / FOMC release session with |rate_news| >= 0.5 and a book opened), a scored LIQ-500 member in the
top `top` fraction of the walk-forward gbm score (+1) or the bottom `top` fraction (-1).

Same pipeline as strategy.py (copied: diagnostic.py is a separate file).
"""
import numpy as np
from lab.framework.ml import cs_rank, cs_zscore, forward_return, score_weights, stack, walk_forward

HORIZON = 5
RETRAIN_EVERY = 63
SHOCK_MIN = 0.5
MIN_SCORED = 100
STD_WIN, STD_MIN = 252, 200
BETA_WIN, BETA_MIN = 252, 200
VOL_WIN = 63
LEG_MIN, LEG_MAX = 0.4, 0.6
GBM_FIXED = {"num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 500,
             "subsample": 0.8, "colsample": 0.8}

CAL_KEY = "macro_release_calendar_1d.next_release_sessions"
DGS2_KEY = "fred_macro.DGS2"
SF1_KEYS = ("sf1_arq_debtc", "sf1_arq_debt", "sf1_arq_cashneq", "sf1_arq_assets", "sf1_art_intexp")


def decision_rows(next_release_sessions):
    nrs = np.asarray(next_release_sessions, dtype=float)
    dec = np.zeros(nrs.shape[0], dtype=bool)
    if nrs.shape[0] > 2:
        dec[2:] = nrs[:-2] == 1.0
    return dec


def rate_news(dgs2_aligned, dec):
    g = np.asarray(dgs2_aligned, dtype=float)
    T = g.shape[0]
    dg = np.full(T, np.nan)
    if T > 1:
        dg[1:] = g[1:] - g[:-1]
    out = np.full(T, np.nan)
    for t in np.flatnonzero(dec):
        ch = dg[t]
        if not np.isfinite(ch):
            continue
        w = dg[max(0, t - STD_WIN):t]
        w = w[np.isfinite(w)]
        if w.shape[0] < STD_MIN:
            continue
        sd = float(np.std(w, ddof=1))
        if not sd > 0.0:
            continue
        out[t] = ch / sd
    return out


def daily_returns(data):
    r = (1.0 + data.ret_co) * (1.0 + data.ret_oc) - 1.0
    r = np.where(np.asarray(data.listed, dtype=bool), r, np.nan).astype(np.float32)
    return r


def member_ew_return(r, uni):
    ok = uni & np.isfinite(r)
    n = ok.sum(axis=1)
    s = np.where(ok, r, 0.0).sum(axis=1, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    return m


def vol63_at(r, t):
    N = r.shape[1]
    if t + 1 < VOL_WIN:
        return np.full(N, np.nan)
    w = r[t + 1 - VOL_WIN:t + 1].astype(np.float64)
    full = np.isfinite(w).all(axis=0)
    sd = np.std(np.where(np.isfinite(w), w, 0.0), axis=0, ddof=1)
    return np.where(full, sd, np.nan)


def beta_at(r, m, t):
    N = r.shape[1]
    hi = t - 1
    lo = max(0, hi - BETA_WIN)
    if hi - lo < BETA_MIN:
        return np.full(N, np.nan)
    y = r[lo:hi].astype(np.float64)
    x = m[lo:hi][:, None]
    ok = np.isfinite(y) & np.isfinite(x)
    n = ok.sum(axis=0).astype(np.float64)
    xv = np.where(ok, x, 0.0)
    yv = np.where(ok, y, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx = xv.sum(axis=0) / n
        my = yv.sum(axis=0) / n
        cov = (xv * yv).sum(axis=0) / n - mx * my
        var = (xv * xv).sum(axis=0) / n - mx * mx
        b = cov / var
    return np.where((n >= BETA_MIN) & (var > 0), b, np.nan)


def reaction_at(r, m, beta, t):
    N = r.shape[1]
    if t < 1:
        return np.full(N, np.nan)
    rs = (1.0 + r[t - 1].astype(np.float64)) * (1.0 + r[t].astype(np.float64)) - 1.0
    rm = (1.0 + m[t - 1]) * (1.0 + m[t]) - 1.0
    return rs - beta * rm


def features(data):
    if data.universe is None:
        raise ValueError("H-0214 needs the point-in-time LIQ-500 universe")
    uni = np.asarray(data.universe, dtype=bool)
    T, N = uni.shape
    nrs = np.asarray(data.series[CAL_KEY], dtype=float)
    dgs2 = np.asarray(data.series[DGS2_KEY], dtype=float)
    sf1 = {k: data.extras[k] for k in SF1_KEYS}

    dec = decision_rows(nrs)
    rn = rate_news(dgs2, dec)
    rows = np.flatnonzero(np.isfinite(rn))

    r = daily_returns(data)
    m = member_ew_return(r, uni)

    D = rows.shape[0]
    F = np.full((6, D, N), np.nan, dtype=np.float32)
    B = np.full((D, N), np.nan)
    for k, t in enumerate(rows):
        assets = sf1["sf1_arq_assets"][t].astype(np.float64)
        assets = np.where(assets > 0, assets, np.nan)
        stdebt = sf1["sf1_arq_debtc"][t] / assets
        netcash = (sf1["sf1_arq_cashneq"][t].astype(np.float64) - sf1["sf1_arq_debt"][t]) / assets
        intburden = sf1["sf1_art_intexp"][t] / assets
        vol = vol63_at(r, t)
        beta = beta_at(r, m, t)
        react = reaction_at(r, m, beta, t)
        F[0, k], F[1, k], F[2, k] = stdebt, netcash, intburden
        F[3, k], F[4, k], F[5, k] = vol, beta, react
        B[k] = beta
    scored_c = uni[rows] & np.isfinite(F).all(axis=0)

    cols = []
    for f in range(6):
        z = cs_zscore(np.where(scored_c, F[f], np.nan), scored_c)
        cols.append(np.where(scored_c, z, np.nan))
    cols.append(np.where(scored_c, rn[rows][:, None], np.nan))
    Xc = stack(*cols)

    X = np.full((T, N, 7), np.nan, dtype=np.float32)
    X[rows] = Xc
    scored = np.zeros((T, N), dtype=bool)
    scored[rows] = scored_c
    return rows, X, scored, B, rn


def model_scores(data, params, X, scored):
    uni = np.asarray(data.universe, dtype=bool)
    y = cs_rank(forward_return(data, HORIZON), uni)
    gbm = dict(GBM_FIXED)
    gbm["n_estimators"] = int(params["n_estimators"])
    score = walk_forward(X, y, horizon=HORIZON, model="gbm", params=gbm,
                         retrain_every=RETRAIN_EVERY, universe=uni)
    return np.where(scored, score, np.nan)


def events(data, params):
    uni = np.asarray(data.universe, dtype=bool)
    T, N = uni.shape
    tradable = np.asarray(data.tradable, dtype=bool)
    rows, X, scored, B, rn = features(data)
    score = model_scores(data, params, X, scored)
    top = float(params["top"])
    sw = score_weights(score, uni, top=top, bottom=top, min_names=MIN_SCORED)
    mask = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N), dtype=float)
    for t in rows:
        if not abs(rn[t]) >= SHOCK_MIN:
            continue
        if int(scored[t].sum()) < MIN_SCORED:
            continue
        swr = np.nan_to_num(np.asarray(sw[t], dtype=float), nan=0.0)
        swr = np.where(scored[t], swr, 0.0)
        long = swr > 0
        short = swr < 0
        if not long.any() or not short.any():
            continue
        ok = uni[t] & tradable[t]
        mask[t] = (long | short) & ok
        side[t] = np.where(long, 1.0, np.where(short, -1.0, 0.0))
    return mask, side
