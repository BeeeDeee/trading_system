"""H-0278 mechanism events: on a release eve, the 4 members with the highest model score
(side +1) and the 4 with the lowest (side -1). Same features and walk_forward as strategy.py
(copied, this file is standalone)."""
import numpy as np
from lab.framework.api import total_return_index
from lab.framework.ml import cs_zscore, forward_return, stack, walk_forward

BTC = "BTCUSDT"
CAL_KEY = "macro_release_calendar_1d.next_release_sessions"
VIX_KEY = "fred_macro.VIXCLS"
BETA_WIN = 60
MOM_WIN = 5
VOL_WIN = 30
CLOCK_CAP = 10.0
VIX_WIN = 252
N_PICKS = 4
MIN_SCORED = 10
HORIZON = 1
RETRAIN_EVERY = 63


def _rsum(x, n):
    x = np.asarray(x, dtype=float)
    c = np.cumsum(x, axis=0)
    out = c.copy()
    if x.shape[0] > n:
        out[n:] = c[n:] - c[:-n]
    out[: min(n - 1, x.shape[0])] = np.nan
    return out


def _simple_returns(idx):
    r = np.full(idx.shape, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        r[1:] = idx[1:] / idx[:-1] - 1.0
    r[~np.isfinite(r)] = np.nan
    return r


def _ols_beta_resid(r, rb, valid, n):
    v = valid & np.isfinite(r) & np.isfinite(rb)[:, None]
    cnt = _rsum(v.astype(float), n)
    ok = cnt >= n - 0.5
    y = np.where(v, r, 0.0)
    x = np.where(np.isfinite(rb), rb, 0.0)
    xb = np.broadcast_to(x[:, None], y.shape)
    sx = _rsum(xb, n)
    sy = _rsum(y, n)
    sxx = _rsum(xb * xb, n)
    sxy = _rsum(xb * y, n)
    syy = _rsum(y * y, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        varx = sxx / n - (sx / n) ** 2
        cov = sxy / n - sx * sy / n ** 2
        vary = syy / n - (sy / n) ** 2
        beta = cov / varx
        var_e = np.maximum(vary - beta * cov, 0.0) * n / (n - 2)
        rvol = np.sqrt(var_e)
    bad = ~ok | ~np.isfinite(beta) | (varx <= 0)
    beta[bad] = np.nan
    rvol[bad] = np.nan
    return beta, rvol, ok


def _trailing_return(idx, k):
    out = np.full(idx.shape, np.nan)
    if idx.shape[0] > k:
        with np.errstate(divide="ignore", invalid="ignore"):
            out[k:] = idx[k:] / idx[:-k] - 1.0
    out[~np.isfinite(out)] = np.nan
    return out


def _rolling_median(x, n, cols):
    T, N = x.shape
    out = np.full((T, N), np.nan)
    if T < n:
        return out
    for j in cols:
        win = np.lib.stride_tricks.sliding_window_view(x[:, j].astype(float), n)
        out[n - 1:, j] = np.median(win, axis=1)
    return out


def _session_demean_log(level, n):
    level = np.asarray(level, dtype=float)
    T = level.shape[0]
    out = np.full(T, np.nan)
    fin = np.isfinite(level) & (level > 0)
    prev = np.empty(T)
    prev[0] = np.nan
    prev[1:] = level[:-1]
    sess = fin & ~(np.isfinite(prev) & (level == prev))
    pos = np.where(sess)[0]
    if pos.size < n:
        return out
    vals = np.log(level[pos])
    m = _rsum(vals, n) / n
    dev = vals - m
    k = np.cumsum(sess) - 1
    has = (k >= 0) & fin
    out[has] = dev[k[has]]
    return out


def _weekday(dates):
    d = np.asarray(dates).astype(np.int64)
    return (d + 3) % 7


def _eve_flag(dates, nrs):
    wd = _weekday(dates)
    nrs = np.asarray(nrs, dtype=float)
    one = np.isfinite(nrs) & (np.abs(nrs - 1.0) < 1e-9)
    return (wd <= 3) & one


def _gbm_params(params):
    return {
        "n_estimators": 100,
        "learning_rate": 0.05,
        "min_child_samples": 200,
        "num_leaves": int(params["num_leaves"]),
    }


def _features(data):
    uni = data.universe
    if uni is None:
        raise ValueError("H-0278 needs the crypto_top_n universe (data.universe is None)")
    uni = np.asarray(uni, dtype=bool)
    b = data.col(BTC)
    T, N = uni.shape

    idx = np.asarray(total_return_index(data), dtype=float)
    listed = np.asarray(data.listed, dtype=bool)
    r = _simple_returns(idx)
    valid = np.zeros((T, N), dtype=bool)
    valid[1:] = listed[1:] & listed[:-1]
    rb = r[:, b].copy()
    rb[~valid[:, b]] = np.nan

    beta, rvol, ok = _ols_beta_resid(r, rb, valid, BETA_WIN)
    beta[:, b] = np.where(ok[:, b], 1.0, np.nan)
    rvol[:, b] = np.where(ok[:, b], 0.0, np.nan)

    r5 = _trailing_return(idx, MOM_WIN)
    net5 = r5 - beta * r5[:, b][:, None]

    cols = np.where(uni.any(axis=0))[0]
    med = _rolling_median(np.asarray(data.dollar_volume, dtype=float), VOL_WIN, cols)
    with np.errstate(divide="ignore", invalid="ignore"):
        lvol = np.where(med > 0, np.log(med), np.nan)

    nrs = np.asarray(data.series[CAL_KEY], dtype=float)
    clock = np.minimum(nrs, CLOCK_CAP)
    vixd = _session_demean_log(np.asarray(data.series[VIX_KEY], dtype=float), VIX_WIN)

    scored = uni & ok & np.isfinite(beta) & np.isfinite(rvol) & np.isfinite(net5) & np.isfinite(lvol)
    nan = np.nan
    f1 = cs_zscore(np.where(scored, beta, nan), uni)
    f2 = cs_zscore(np.where(scored, rvol, nan), uni)
    f3 = cs_zscore(np.where(scored, net5, nan), uni)
    f4 = cs_zscore(np.where(scored, lvol, nan), uni)
    f5 = np.where(scored, clock[:, None], nan)
    f6 = np.where(scored, vixd[:, None], nan)
    X = stack(f1, f2, f3, f4, f5, f6)
    eve = _eve_flag(data.dates, nrs)
    return X, uni, eve, b


def _model_score(data, params):
    X, uni, eve, b = _features(data)
    y = forward_return(data, HORIZON)
    score = walk_forward(X, y, horizon=HORIZON, model="gbm", params=_gbm_params(params),
                         retrain_every=RETRAIN_EVERY, universe=uni)
    score = np.where(uni & np.isfinite(score), score, np.nan)
    return score, uni, eve, b


def events(data, params):
    score, uni, eve, b = _model_score(data, params)
    T, N = score.shape
    tradable = np.asarray(data.tradable, dtype=bool)
    nsc = np.isfinite(score).sum(axis=1)
    mask = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N), dtype=float)
    for t in np.where(eve & (nsc >= MIN_SCORED))[0]:
        s = score[t]
        top = np.argsort(-s, kind="stable")[:N_PICKS]          # NaN last
        low = np.argsort(s, kind="stable")[:N_PICKS]           # NaN last
        mask[t, top] = True
        side[t, top] = 1.0
        mask[t, low] = True
        side[t, low] = -1.0
    mask &= uni & tradable
    side[~mask] = 0.0
    return mask, side
