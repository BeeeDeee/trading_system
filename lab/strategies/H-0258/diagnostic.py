"""H-0258 mechanism event: a stock enters the top fraction of the model score at a weekly decision date (it was
not in it at the previous weekly decision) while its ret_5d is in the bottom fifth and its f13_d_io in the top fifth
of that date's LIQ-500 members. Side +1. Same features, walk_forward and book code as strategy.py (copied)."""
import numpy as np
from lab.framework.ml import cs_rank, cs_zscore, forward_return, score_weights, stack, walk_forward

HORIZON = 5
RETRAIN_EVERY = 63
RET_WIN = 5
DV_LONG = 63
VOL_WIN = 63
MIN_NAMES = 50
GBM_FIXED = {"learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 200}
FIFTH = 0.2                 # the event's "bottom fifth" / "top fifth" cells


def decision_days(dates):
    d = np.asarray(dates).astype("datetime64[D]").astype(np.int64)
    return ((d + 3) % 7) == 4          # Friday


def rolling_sum_full(x, n):
    x = np.asarray(x, dtype=np.float64)
    T = x.shape[0]
    out = np.full(x.shape, np.nan)
    if T < n:
        return out
    fin = np.isfinite(x)
    cs = np.cumsum(np.where(fin, x, 0.0), axis=0)
    cc = np.cumsum(fin.astype(np.int64), axis=0)
    s = cs[n - 1:].copy()
    s[1:] -= cs[:-n]
    c = cc[n - 1:].copy()
    c[1:] -= cc[:-n]
    out[n - 1:] = np.where(c == n, s, np.nan)
    return out


def daily_total_return(data):
    r = (1.0 + np.asarray(data.ret_co, dtype=np.float64)) * (1.0 + np.asarray(data.ret_oc, dtype=np.float64)) - 1.0
    return np.where(np.asarray(data.listed, dtype=bool), r, np.nan)


def raw_features(data):
    uni = data.universe
    if uni is None:
        raise ValueError("H-0258 needs the point-in-time LIQ-500 universe (data.universe is None)")
    uni = np.asarray(uni, dtype=bool)
    r = daily_total_return(data)
    with np.errstate(invalid="ignore", divide="ignore"):
        lr = np.log1p(r)
    ret5 = np.expm1(rolling_sum_full(lr, RET_WIN))
    dv = np.asarray(data.dollar_volume, dtype=np.float64)
    dv = np.where(np.asarray(data.listed, dtype=bool), dv, np.nan)
    m5 = rolling_sum_full(dv, RET_WIN) / RET_WIN
    m63 = rolling_sum_full(dv, DV_LONG) / DV_LONG
    ok = (m5 > 0) & (m63 > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        dvr = np.where(ok, np.log(np.where(ok, m5, 1.0) / np.where(ok, m63, 1.0)), np.nan)
    f13d = np.asarray(data.extras["f13_d_io"], dtype=np.float64)
    f13io = np.asarray(data.extras["f13_io"], dtype=np.float64)
    s1 = rolling_sum_full(r, VOL_WIN)
    s2 = rolling_sum_full(r * r, VOL_WIN)
    var = (s2 - s1 * s1 / VOL_WIN) / (VOL_WIN - 1)
    vol63 = np.sqrt(np.maximum(var, 0.0))
    m = uni & np.isfinite(ret5)
    cnt = m.sum(axis=1)
    tot = np.where(m, ret5, 0.0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mk = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    mkt5 = np.broadcast_to(mk[:, None], ret5.shape).copy()
    return {"ret_5d": ret5, "dvol_ratio": dvr, "f13_d_io": f13d, "f13_io": f13io, "vol_63": vol63, "mkt_5d": mkt5}


def model_scores(data, params, f=None):
    uni = np.asarray(data.universe, dtype=bool) if data.universe is not None else None
    if f is None:
        f = raw_features(data)
    X = stack(
        cs_zscore(f["ret_5d"], uni),
        cs_zscore(f["dvol_ratio"], uni),
        cs_zscore(f["f13_d_io"], uni),
        cs_zscore(f["f13_io"], uni),
        cs_zscore(f["vol_63"], uni),
        f["mkt_5d"],
    )
    y = cs_rank(forward_return(data, HORIZON), uni)
    gbm = dict(GBM_FIXED)
    gbm["n_estimators"] = int(params["n_estimators"])
    return walk_forward(X, y, horizon=HORIZON, model="gbm", params=gbm,
                        retrain_every=RETRAIN_EVERY, universe=uni, train_days=None, seed=0)


def member_pct(x, members):
    """Per row: ascending percentile (rank+1)/n among members with finite x; NaN elsewhere."""
    x = np.asarray(x, dtype=np.float64)
    out = np.full(x.shape, np.nan)
    for t in range(x.shape[0]):
        ok = members[t] & np.isfinite(x[t])
        n = int(ok.sum())
        if n == 0:
            continue
        idx = np.flatnonzero(ok)
        order = np.argsort(x[t, idx], kind="stable")
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = np.arange(1, n + 1, dtype=np.float64)
        out[t, idx] = ranks / n
    return out


def event_mask(in_top, ret5_pct, f13d_pct, dec, members, tradable):
    """Pure event logic on precomputed inputs (testable by hand)."""
    T, N = in_top.shape
    mask = np.zeros((T, N), dtype=bool)
    prev = np.zeros(N, dtype=bool)
    for t in np.flatnonzero(dec):
        cur = in_top[t]
        entry = cur & ~prev
        sold = np.isfinite(ret5_pct[t]) & (ret5_pct[t] <= FIFTH)
        crowded = np.isfinite(f13d_pct[t]) & (f13d_pct[t] > 1.0 - FIFTH)
        mask[t] = entry & sold & crowded & members[t] & tradable[t]
        prev = cur
    return mask


def events(data, params):
    uni = data.universe
    if uni is None:
        raise ValueError("H-0258 needs the point-in-time LIQ-500 universe (data.universe is None)")
    uni = np.asarray(uni, dtype=bool)
    f = raw_features(data)
    score = model_scores(data, params, f)
    w = score_weights(score, uni, top=float(params["top"]), bottom=0.0, min_names=MIN_NAMES)
    in_top = np.nan_to_num(np.asarray(w, dtype=np.float64), nan=0.0) > 0
    dec = decision_days(data.dates)
    ret5_pct = member_pct(f["ret_5d"], uni)
    f13d_pct = member_pct(f["f13_d_io"], uni)
    mask = event_mask(in_top, ret5_pct, f13d_pct, dec, uni, np.asarray(data.tradable, dtype=bool))
    return mask, None
