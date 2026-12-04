"""H-0242 mechanism diagnostic: a scored LIQ-500 member enters the top `top` fraction (the
card's top fifth at the primary value 0.2) of the model score at a monthly decision date,
not having been in it at the previous monthly decision date; side +1.

The feature / walk_forward / calendar code is a copy of strategy.py (separate file).
"""
import numpy as np
from lab.framework.ml import cs_rank, forward_return, score_weights, stack, walk_forward

HORIZON = 60
RETRAIN = 252
VOL_WIN = 126
VOL_MIN = 100
DSPREAD = 126
MIN_NAMES = 50
GBM_FIXED = {"num_leaves": 8, "learning_rate": 0.05, "min_child_samples": 2000,
             "subsample": 0.5, "colsample": 1.0}
CHUNK = 512


def decision_rows(dates):
    d = np.asarray(dates).astype("datetime64[D]")
    T = d.shape[0]
    if T == 0:
        return np.zeros(0, dtype=np.int64)
    month = d.astype("datetime64[M]")
    nxt = np.busday_offset(d, 1, roll="backward")
    is_last = nxt.astype("datetime64[M]") != month
    flag = is_last.copy()
    flag[0] = True
    starts = np.flatnonzero(np.concatenate([[True], month[1:] != month[:-1]]))
    for i in range(1, starts.shape[0]):
        a, b = starts[i - 1], starts[i]
        if not is_last[a:b].any():
            flag[b] = True
    return np.flatnonzero(flag)


def daily_log_growth(ret_co, ret_oc):
    g = (1.0 + np.asarray(ret_co, dtype=np.float64)) * (1.0 + np.asarray(ret_oc, dtype=np.float64))
    g = np.where(np.isfinite(g), g, 1.0)
    return np.log(np.maximum(g, 1e-6))


def anchored_mcap(mc, logg):
    mc = np.asarray(mc, dtype=np.float64)
    T, n = mc.shape
    L = np.cumsum(logg, axis=0)
    Lprev = np.vstack([np.zeros((1, n)), L[:-1]])
    fin = np.isfinite(mc)
    prev = np.vstack([np.full((1, n), np.nan), mc[:-1]])
    same = np.isfinite(prev) & (prev == mc)
    chg = fin & ~same
    idx = np.where(chg, np.arange(T)[:, None], -1)
    np.maximum.accumulate(idx, axis=0, out=idx)
    has = idx >= 0
    ii = np.where(has, idx, 0)
    cols = np.arange(n)[None, :]
    out = mc[ii, cols] * np.exp(L - Lprev[ii, cols])
    out[~(has & fin)] = np.nan
    return out


def rolling_vol(r, valid, win, min_n):
    r = np.asarray(r, dtype=np.float64)
    T, n = r.shape
    x = np.where(valid, r, 0.0)
    v = valid.astype(np.float64)
    z = np.zeros((1, n))
    c0 = np.vstack([z, np.cumsum(v, axis=0)])
    c1 = np.vstack([z, np.cumsum(x, axis=0)])
    c2 = np.vstack([z, np.cumsum(x * x, axis=0)])
    hi = np.arange(1, T + 1)
    lo = np.maximum(hi - win, 0)
    cnt = c0[hi] - c0[lo]
    s1 = c1[hi] - c1[lo]
    s2 = c2[hi] - c2[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        var = (s2 - s1 * s1 / cnt) / (cnt - 1.0)
    var = np.maximum(var, 0.0)
    out = np.sqrt(var)
    out[cnt < min_n] = np.nan
    return out


def raw_stock_features(data):
    T, N = len(data.dates), len(data.instruments)
    debt_all = data.extras["sf1_arq_debt"]
    mc_all = data.extras["sf1_arq_marketcap"]
    roa = np.asarray(data.extras["sf1_art_roa"], dtype=np.float32)
    lev = np.full((T, N), np.nan, dtype=np.float32)
    vol = np.full((T, N), np.nan, dtype=np.float32)
    lmc = np.full((T, N), np.nan, dtype=np.float32)
    for c0 in range(0, N, CHUNK):
        sl = slice(c0, min(N, c0 + CHUNK))
        rco = np.asarray(data.ret_co[:, sl], dtype=np.float64)
        roc = np.asarray(data.ret_oc[:, sl], dtype=np.float64)
        logg = daily_log_growth(rco, roc)
        mcap = anchored_mcap(mc_all[:, sl], logg)
        debt = np.asarray(debt_all[:, sl], dtype=np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            ok_m = np.isfinite(mcap) & (mcap > 0)
            lv = debt / (debt + mcap)
            lv[~(ok_m & np.isfinite(debt) & (debt >= 0))] = np.nan
            lm = np.where(ok_m, np.log(np.where(ok_m, mcap, 1.0)), np.nan)
        lev[:, sl] = lv
        lmc[:, sl] = lm
        r = (1.0 + rco) * (1.0 + roc) - 1.0
        valid = (np.asarray(data.listed[:, sl], dtype=bool)
                 & np.isfinite(np.asarray(data.close[:, sl], dtype=np.float64))
                 & np.isfinite(rco) & np.isfinite(roc))
        vol[:, sl] = rolling_vol(r, valid, VOL_WIN, VOL_MIN)
    return lev, vol, lmc, roa


def ffill_1d(x):
    x = np.asarray(x, dtype=np.float64)
    fin = np.isfinite(x)
    idx = np.where(fin, np.arange(x.shape[0]), -1)
    np.maximum.accumulate(idx, out=idx)
    out = x[np.maximum(idx, 0)]
    out[idx < 0] = np.nan
    return out


def credit_features(data):
    baa = np.asarray(data.series["fred_moody_yields_1d.DBAA"], dtype=np.float64).reshape(-1)
    aaa = np.asarray(data.series["fred_moody_yields_1d.DAAA"], dtype=np.float64).reshape(-1)
    s = ffill_1d(baa) - ffill_1d(aaa)
    ds = np.full_like(s, np.nan)
    if s.shape[0] > DSPREAD:
        ds[DSPREAD:] = s[DSPREAD:] - s[:-DSPREAD]
    return s, ds


def model_scores(data, params):
    uni = data.universe
    if uni is None:
        raise ValueError("H-0242 needs the LIQ-500 point-in-time universe (data.universe)")
    uni = np.asarray(uni, dtype=bool)
    lev, vol, lmc, roa = raw_stock_features(data)
    scored = uni & np.isfinite(lev) & np.isfinite(vol) & np.isfinite(lmc) & np.isfinite(roa)
    nan32 = np.float32(np.nan)
    feats = []
    for x in (lev, vol, lmc, roa):
        feats.append(np.asarray(cs_rank(np.where(scored, x, nan32), scored), dtype=np.float32))
    del lev, vol, lmc, roa
    s, ds = credit_features(data)
    feats.append(np.where(scored, s.astype(np.float32)[:, None], nan32))
    feats.append(np.where(scored, ds.astype(np.float32)[:, None], nan32))
    X = stack(*feats)
    del feats
    h = HORIZON
    y = cs_rank(forward_return(data, h), uni)
    gbm = dict(GBM_FIXED)
    gbm["n_estimators"] = int(params["n_estimators"])
    score = walk_forward(X, y, horizon=h, model="gbm", params=gbm,
                         retrain_every=RETRAIN, universe=uni, train_days=None, seed=0)
    score = np.where(scored, np.asarray(score, dtype=np.float64), np.nan)
    return score, scored


def ok_mask(data):
    ok = np.asarray(data.universe, dtype=bool) & np.asarray(data.listed, dtype=bool)
    ok &= np.asarray(data.tradable, dtype=bool)
    ok &= ~np.asarray(data.delisting, dtype=bool)
    return ok


def tranche_sets(score, uni, drows, top):
    if len(drows) == 0:
        return np.zeros((0, score.shape[1]), dtype=bool)
    tw = score_weights(score[drows], uni[drows], top=float(top), bottom=0.0, min_names=MIN_NAMES)
    tw = np.asarray(tw, dtype=np.float64)
    return np.isfinite(tw) & (tw > 0)


def entry_events(T, N, drows, sets, ok):
    """Mark names in the top set at decision k that were not in it at decision k - 1."""
    mask = np.zeros((T, N), dtype=bool)
    for k in range(1, len(drows)):
        d = int(drows[k])
        mask[d] = sets[k] & ~sets[k - 1] & ok[d]
    return mask


def events(data, params):
    T, N = len(data.dates), len(data.instruments)
    score, scored = model_scores(data, params)
    uni = np.asarray(data.universe, dtype=bool)
    drows = decision_rows(data.dates)
    sets = tranche_sets(score, uni, drows, params["top"])
    mask = entry_events(T, N, drows, sets, ok_mask(data))
    return mask, None
