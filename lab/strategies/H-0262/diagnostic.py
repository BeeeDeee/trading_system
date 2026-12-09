"""H-0262 mechanism events: on a shock day, scored LIQ-500 members entering the top (+1) or bottom (-1) `top`
fraction of the model score that were not in that same leg on the previous scored session.
Same feature / walk_forward pipeline as strategy.py (copied; this file is separate)."""
import numpy as np
from lab.framework.ml import cs_rank, cs_zscore, forward_return, score_weights, stack, walk_forward

SHOCK_Z = 1.0
Z_WINDOW = 252
SURGE_WINDOW = 63
MAX_STALE = 5
HORIZON = 5
MIN_NAMES = 50
RETRAIN_EVERY = 63
GBM_FIXED = {"num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 500}
CHUNK = 128


def _roll_mean_strict(x, w):
    x = np.asarray(x, dtype=np.float64)
    out = np.full(x.shape, np.nan)
    T = x.shape[0]
    if T < w:
        return out
    fin = np.isfinite(x)
    pad = ((1, 0),) + ((0, 0),) * (x.ndim - 1)
    cs = np.pad(np.cumsum(np.where(fin, x, 0.0), axis=0), pad)
    cn = np.pad(np.cumsum(fin.astype(np.int64), axis=0), pad)
    s = cs[w:] - cs[:-w]
    n = cn[w:] - cn[:-w]
    out[w - 1:] = np.where(n == w, s / w, np.nan)
    return out


def _roll_apply_strict(x, w, how):
    x = np.asarray(x, dtype=np.float64)
    out = np.full(x.shape, np.nan)
    T = x.shape[0]
    if T < w:
        return out
    view = np.lib.stride_tricks.sliding_window_view(x, w, axis=0)
    for a in range(0, view.shape[0], CHUNK):
        blk = view[a:a + CHUNK]
        if how == "std":
            r = np.std(blk, axis=-1, ddof=1)
        else:
            r = np.median(blk, axis=-1)
        bad = ~np.all(np.isfinite(blk), axis=-1)
        r = np.where(bad, np.nan, r)
        out[w - 1 + a:w - 1 + a + r.shape[0]] = r
    return out


def _cboe_date_features(call, put):
    call = np.asarray(call, dtype=np.float64)
    put = np.asarray(put, dtype=np.float64)
    T = call.shape[0]
    fin = np.isfinite(call) & np.isfinite(put) & (call > 0) & (put > 0)
    prev_c = np.concatenate([[np.nan], call[:-1]])
    prev_p = np.concatenate([[np.nan], put[:-1]])
    prev_fin = np.concatenate([[False], fin[:-1]])
    new = fin & (~prev_fin | (call != prev_c) | (put != prev_p))
    ev = np.flatnonzero(new)
    net_shock = np.full(T, np.nan)
    call_surge = np.full(T, np.nan)
    if ev.size == 0:
        return net_shock, call_surge
    x = np.log(call[ev] / put[ev])
    lc = np.log(call[ev])
    mu = _roll_mean_strict(x, Z_WINDOW)
    sd = _roll_apply_strict(x, Z_WINDOW, "std")
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(sd > 0, (x - mu) / sd, np.nan)
    surge = lc - _roll_mean_strict(lc, SURGE_WINDOW)
    pos = np.cumsum(new) - 1
    rows = np.arange(T)
    has = pos >= 0
    posc = np.where(has, pos, 0)
    age = rows - ev[posc]
    ok = has & fin & (age <= MAX_STALE)
    net_shock = np.where(ok, z[posc], np.nan)
    call_surge = np.where(ok, surge[posc], np.nan)
    return net_shock, call_surge


def _stock_features(ret_co, ret_oc, dollar_volume, listed):
    r = (1.0 + np.asarray(ret_co, dtype=np.float64)) * (1.0 + np.asarray(ret_oc, dtype=np.float64)) - 1.0
    r = np.where(np.asarray(listed, dtype=bool), r, np.nan)
    vol21 = _roll_apply_strict(r, 21, "std").astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.log1p(np.where(r > -1.0, r, np.nan))
    del r
    ret63 = np.expm1(_roll_mean_strict(lr, 63) * 63.0).astype(np.float32)
    del lr
    dv = np.asarray(dollar_volume, dtype=np.float64)
    dv = np.where(np.isfinite(dv) & (dv >= 0), dv, np.nan)
    m21 = _roll_mean_strict(dv, 21)
    m252 = _roll_mean_strict(dv, 252)
    with np.errstate(divide="ignore", invalid="ignore"):
        attn = np.where(m252 > 0, m21 / m252, np.nan).astype(np.float32)
        del m21, m252
        med63 = _roll_apply_strict(dv, 63, "median")
        size = np.where(med63 > 0, np.log(np.where(med63 > 0, med63, 1.0)), np.nan).astype(np.float32)
    return vol21, attn, size, ret63


def leg_entries(sw, shock):
    """Long / short leg entrants on shock rows, relative to the previous scored row (a row whose book is not flat)."""
    sw = np.where(np.isfinite(sw), sw, 0.0)
    long_ = sw > 0
    short_ = sw < 0
    T = sw.shape[0]
    scored = np.any(sw != 0, axis=1)
    idx = np.where(scored, np.arange(T), -1)
    last = np.maximum.accumulate(idx) if T else idx
    prev = np.concatenate([[-1], last[:-1]]) if T else idx
    has = prev >= 0
    pc = np.where(has, prev, 0)
    prev_long = long_[pc] & has[:, None]
    prev_short = short_[pc] & has[:, None]
    sh = np.asarray(shock, dtype=bool)[:, None]
    ent_long = sh & long_ & ~prev_long
    ent_short = sh & short_ & ~prev_short
    return ent_long, ent_short


def events(data, params):
    uni = data.universe
    call = data.series["cboe_putcall_1d.equity_call"]
    put = data.series["cboe_putcall_1d.equity_put"]
    net_shock, call_surge = _cboe_date_features(call, put)
    T, N = len(data.dates), len(data.instruments)
    f1 = np.repeat(net_shock[:, None], N, axis=1)
    f2 = np.repeat(call_surge[:, None], N, axis=1)
    vol21, attn, size, ret63 = _stock_features(data.ret_co, data.ret_oc, data.dollar_volume, data.listed)
    X = stack(f1, f2, cs_zscore(vol21, uni), cs_zscore(attn, uni), cs_zscore(size, uni), cs_zscore(ret63, uni))
    y = cs_rank(forward_return(data, HORIZON), uni)
    gbm = dict(GBM_FIXED)
    gbm["n_estimators"] = int(params["n_estimators"])
    score = walk_forward(X, y, horizon=HORIZON, model="gbm", params=gbm, retrain_every=RETRAIN_EVERY,
                         universe=uni, train_days=None, seed=0)
    top = float(params["top"])
    sw = score_weights(score, uni, top=top, bottom=top, min_names=MIN_NAMES)
    shock = np.isfinite(net_shock) & (np.abs(np.where(np.isfinite(net_shock), net_shock, 0.0)) >= SHOCK_Z)
    ent_long, ent_short = leg_entries(sw, shock)
    ok = np.asarray(data.tradable, dtype=bool)
    if uni is not None:
        ok = ok & np.asarray(uni, dtype=bool)
    mask = (ent_long | ent_short) & ok
    side = np.where(ent_short, -1.0, 1.0)
    return mask, side
