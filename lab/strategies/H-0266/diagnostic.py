"""H-0266 mechanism event: on a pre-release decision date (next_empsit_sessions == 5) a LIQ-500 member is in the
top `top` fraction (side +1) or the bottom `top` fraction (side -1) of the gbm score (top = 0.2 = fifth at the
primary). Same feature / walk_forward / book pipeline as strategy.py (copied: this is a separate file)."""
import numpy as np
from lab.framework.api import only_on
from lab.framework.ml import cs_rank, cs_zscore, forward_return, score_weights, stack, walk_forward

HORIZON = 5
DECISION_SESSIONS = 5
BETA_WIN = 252
BETA_MIN = 189
PAYDAY_N = 24
PAYDAY_MIN = 18
G_WIN = 20
YEAR_LAG = 252
TREND_FAR = 126
TREND_NEAR = 21
RETRAIN_EVERY = 63
MIN_TRAIN_DATES = 24
MIN_NAMES = 100
GBM_FIXED = {"num_leaves": 8, "min_child_samples": 500, "learning_rate": 0.05}

CAL_KEY = "macro_release_calendar_1d.next_empsit_sessions"
DTS_KEY = "dts_withheld_taxes_1d.withheld_cum"
DGS2_KEY = "fred_macro.DGS2"


def daily_returns(ret_co, ret_oc, listed, close):
    r = (1.0 + np.asarray(ret_co, dtype=np.float64)) * (1.0 + np.asarray(ret_oc, dtype=np.float64)) - 1.0
    lst = np.asarray(listed, dtype=bool)
    px = np.isfinite(np.asarray(close, dtype=np.float64))
    ok = lst & px & np.isfinite(r)
    prev = np.zeros_like(ok)
    prev[1:] = lst[:-1] & px[:-1]
    ok &= prev
    return np.where(ok, r, np.nan)


def member_mean(r, uni):
    ok = np.asarray(uni, dtype=bool) & np.isfinite(r)
    cnt = ok.sum(axis=1)
    s = np.where(ok, r, 0.0).sum(axis=1)
    out = np.full(r.shape[0], np.nan)
    has = cnt > 0
    out[has] = s[has] / cnt[has]
    return out


def ols_slope(x, y, min_n):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    xb = np.broadcast_to(x[:, None], y.shape)
    ok = np.isfinite(xb) & np.isfinite(y)
    n = ok.sum(axis=0).astype(np.float64)
    xs = np.where(ok, xb, 0.0)
    ys = np.where(ok, y, 0.0)
    nn = np.maximum(n, 1.0)
    sx = xs.sum(axis=0)
    sy = ys.sum(axis=0)
    vx = (xs * xs).sum(axis=0) - sx * sx / nn
    cxy = (xs * ys).sum(axis=0) - sx * sy / nn
    good = (n >= min_n) & (vx > 1e-14 * np.maximum((xs * xs).sum(axis=0), 1e-300))
    out = np.full(y.shape[1], np.nan)
    out[good] = cxy[good] / vx[good]
    return out


def decision_rows(nes):
    nes = np.asarray(nes, dtype=np.float64)
    return np.isfinite(nes) & (np.rint(nes) == DECISION_SESSIONS)


def release_rows(nes):
    nes = np.asarray(nes, dtype=np.float64)
    out = np.zeros(nes.shape[0], dtype=bool)
    out[1:] = np.isfinite(nes[:-1]) & (np.rint(nes[:-1]) == 1)
    return out


def nowcast_series(cum):
    c = np.asarray(cum, dtype=np.float64)
    T = c.shape[0]
    g = np.full(T, np.nan)
    lag = YEAR_LAG + G_WIN
    if T > lag:
        num = c[lag:] - c[lag - G_WIN:T - G_WIN]
        den = c[G_WIN:T - YEAR_LAG] - c[0:T - lag]
        ok = np.isfinite(num) & np.isfinite(den) & (num > 0) & (den > 0)
        val = np.full(num.shape[0], np.nan)
        val[ok] = np.log(num[ok] / den[ok])
        g[lag:] = val
    fin = np.isfinite(g)
    cs = np.concatenate([[0.0], np.cumsum(np.where(fin, g, 0.0))])
    cn = np.concatenate([[0], np.cumsum(fin.astype(np.int64))])
    width = TREND_FAR - TREND_NEAR + 1
    out = np.full(T, np.nan)
    if T > TREND_FAR:
        t = np.arange(TREND_FAR, T)
        a = t - TREND_FAR
        b = t - TREND_NEAR + 1
        cnt = cn[b] - cn[a]
        mean = (cs[b] - cs[a]) / width
        ok = (cnt == width) & fin[t]
        out[t[ok]] = g[t[ok]] - mean[ok]
    return out


def stock_features(r, m, dgs2, dec, rel):
    T, N = r.shape
    beta = np.full((T, N), np.nan)
    payday = np.full((T, N), np.nan)
    rate = np.full((T, N), np.nan)
    dgs2 = np.asarray(dgs2, dtype=np.float64)
    dchg = np.full(T, np.nan)
    dchg[1:] = dgs2[1:] - dgs2[:-1]
    rel_idx = np.flatnonzero(rel)
    for d in np.flatnonzero(dec):
        a = max(0, d - BETA_WIN + 1)
        beta[d] = ols_slope(m[a:d + 1], r[a:d + 1], BETA_MIN)
        ri = rel_idx[rel_idx <= d][-PAYDAY_N:]
        if ri.size >= PAYDAY_MIN:
            payday[d] = ols_slope(m[ri], r[ri], PAYDAY_MIN)
        a = max(0, d - BETA_WIN)
        if d - a >= BETA_MIN:
            rate[d] = ols_slope(dchg[a + 1:d + 1], r[a:d], BETA_MIN)
    return beta, payday, rate


def first_fit_gate(score, dec, complete, horizon):
    elig = (np.asarray(dec, dtype=bool) & np.asarray(complete, dtype=bool)).astype(np.int64)
    ce = np.cumsum(elig)
    T = elig.shape[0]
    count = np.zeros(T, dtype=np.int64)
    k = horizon + 1
    if T > k:
        count[k:] = ce[:T - k]
    out = np.array(score, dtype=np.float64, copy=True)
    out[count < MIN_TRAIN_DATES] = np.nan
    return out


def make_book(score, uni, dec, top, horizon):
    sw = score_weights(score, uni, top=top, bottom=top, min_names=MIN_NAMES)
    w = np.array(only_on(dec, sw), dtype=np.float64, copy=True)
    T = w.shape[0]
    close = np.zeros(T, dtype=bool)
    d = np.flatnonzero(dec) + horizon
    close[d[d < T]] = True
    close &= ~np.asarray(dec, dtype=bool)
    w[close] = 0.0
    return w


def model_scores(data, params):
    uni = data.universe
    if uni is None:
        raise ValueError("H-0266 needs the LIQ-500 universe")
    uni = np.asarray(uni, dtype=bool)
    nes = np.asarray(data.series[CAL_KEY], dtype=np.float64)
    cum = np.asarray(data.series[DTS_KEY], dtype=np.float64)
    dgs2 = np.asarray(data.series[DGS2_KEY], dtype=np.float64)
    T, N = uni.shape

    dec = decision_rows(nes)
    rel = release_rows(nes)
    r = daily_returns(data.ret_co, data.ret_oc, data.listed, data.close)
    m = member_mean(r, uni)
    beta, payday, rate = stock_features(r, m, dgs2, dec, rel)

    nc = nowcast_series(cum)
    nc_b = np.where(dec[:, None], np.broadcast_to(nc[:, None], (T, N)), np.nan)
    lvl_b = np.where(dec[:, None], np.broadcast_to(dgs2[:, None], (T, N)), np.nan)

    feats = [cs_zscore(beta, uni), cs_zscore(payday, uni), cs_zscore(rate, uni), nc_b, lvl_b]
    feats = [np.where(uni, np.asarray(f, dtype=np.float64), np.nan) for f in feats]
    X = stack(*feats)

    h = HORIZON
    y = cs_rank(forward_return(data, h), uni)
    gbm_params = dict(GBM_FIXED)
    gbm_params["n_estimators"] = int(params["n_estimators"])
    score = walk_forward(X, y, horizon=h, model="gbm", params=gbm_params,
                         retrain_every=RETRAIN_EVERY, universe=uni)
    complete = (np.isfinite(X).all(axis=2) & uni).any(axis=1)
    score = first_fit_gate(score, dec, complete, h)
    score = np.where(uni & dec[:, None], score, np.nan)
    return score, uni, dec


def events(data, params):
    score, uni, dec = model_scores(data, params)
    w = make_book(score, uni, dec, float(params["top"]), HORIZON)
    tradable = np.asarray(data.tradable, dtype=bool)
    on = dec[:, None] & uni & tradable & np.isfinite(w)
    mask = on & (w != 0.0)
    side = np.where(mask, np.sign(np.nan_to_num(w)), 0.0)
    return mask, side
