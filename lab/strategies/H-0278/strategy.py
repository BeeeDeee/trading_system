"""H-0278: US macro-release beta premium in crypto (learned).

BTC core (100 % BTCUSDT) plus, after the close of a release eve, a one-day tilt of
`tilt` of the book into the 4 members with the highest LightGBM score.
"""
import numpy as np
from lab.framework.api import total_return_index
from lab.framework.ml import cs_zscore, forward_return, stack, walk_forward

PARAMS = {"num_leaves": 15, "tilt": 0.5}

BTC = "BTCUSDT"
CAL_KEY = "macro_release_calendar_1d.next_release_sessions"
VIX_KEY = "fred_macro.VIXCLS"
BETA_WIN = 60          # beta / residual vol window (and minimum history)
MOM_WIN = 5            # 5-day BTC-residual return
VOL_WIN = 30           # 30-day median quote volume
CLOCK_CAP = 10.0       # min(next_release_sessions, 10)
VIX_WIN = 252          # trailing sessions of log VIX
N_PICKS = 4            # top-4 tilt
MIN_SCORED = 10        # fewer scored members -> 100 % BTC
HORIZON = 1
RETRAIN_EVERY = 63


# ----------------------------------------------------------------- helpers
def _rsum(x, n):
    """Trailing sum over rows t-n+1..t (x has no NaN); NaN for the first n-1 rows."""
    x = np.asarray(x, dtype=float)
    c = np.cumsum(x, axis=0)
    out = c.copy()
    if x.shape[0] > n:
        out[n:] = c[n:] - c[:-n]
    out[: min(n - 1, x.shape[0])] = np.nan
    return out


def _simple_returns(idx):
    """Close-to-close return from a total-return index; row 0 is NaN."""
    r = np.full(idx.shape, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        r[1:] = idx[1:] / idx[:-1] - 1.0
    r[~np.isfinite(r)] = np.nan
    return r


def _ols_beta_resid(r, rb, valid, n):
    """Rolling n-day OLS of r (T,N) on rb (T,): beta and residual vol.

    A coin is estimated on row t only if all n returns t-n+1..t are valid (its own and BTC's).
    """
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
    """Trailing n-row median per column in `cols` (NaN if any value in the window is NaN)."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    if T < n:
        return out
    for j in cols:
        win = np.lib.stride_tricks.sliding_window_view(x[:, j].astype(float), n)
        out[n - 1:, j] = np.median(win, axis=1)
    return out


def _session_demean_log(level, n):
    """log(level) minus the trailing n-session mean of log(level).

    `level` is carried forward to every row; a session (new value) is the first finite row
    and every row whose value differs from the row before.
    """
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
    dev = vals - m                       # per session
    k = np.cumsum(sess) - 1              # index of the last session at or before row t
    has = (k >= 0) & fin
    out[has] = dev[k[has]]
    return out


def _weekday(dates):
    """Monday = 0 ... Sunday = 6; day number 0 of the epoch was a Thursday, hence + 3."""
    d = np.asarray(dates).astype(np.int64)     # datetime64[D] -> days since the epoch
    return (d + 3) % 7


def _eve_flag(dates, nrs):
    """Release eve: Mon-Thu (UTC) and next_release_sessions of session t equals 1."""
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


def _book(score, uni, eve, btc, tilt):
    """Weights: 100 % BTC; on a release eve with >= 10 scored members, tilt into the top 4."""
    T, N = score.shape
    sc = np.where(uni & np.isfinite(score), score, np.nan)
    nsc = np.isfinite(sc).sum(axis=1)
    w = np.zeros((T, N))
    w[:, btc] = np.where(uni[:, btc], 1.0, 0.0)
    rows = np.where(eve & (nsc >= MIN_SCORED))[0]
    for t in rows:
        order = np.argsort(-sc[t], kind="stable")      # NaN last; ties -> lower column
        top = order[:N_PICKS]
        w[t, :] = 0.0
        w[t, btc] = (1.0 - tilt) if uni[t, btc] else 0.0
        for j in top:
            w[t, j] += tilt / N_PICKS
    return w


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


def model_score(data, params):
    X, uni, eve, b = _features(data)
    y = forward_return(data, HORIZON)
    score = walk_forward(X, y, horizon=HORIZON, model="gbm", params=_gbm_params(params),
                         retrain_every=RETRAIN_EVERY, universe=uni)
    score = np.where(uni & np.isfinite(score), score, np.nan)
    return score, uni, eve, b


def target_weights(data, params):
    score, uni, eve, b = model_score(data, params)
    return _book(score, uni, eve, b, float(params["tilt"]))
