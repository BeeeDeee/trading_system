"""H-0226: weekend thin-liquidity overshoot in crypto perps, learned (gbm), Monday dollar-neutral books.

Decision rows (row t decided after the UTC close of day t, filled at the open of t + 1):
  * Sunday rows   -> new book (enter Monday 00:00 UTC open): long the legs_k highest, short the legs_k
                     lowest gbm scores among scored members (BTCUSDT.P excluded), 0.5 / legs_k each;
                     fewer than 12 scored members -> flat that week.
  * Monday/Tuesday rows -> NaN (hold), except a held coin that left the point-in-time universe is set to 0.
  * Wednesday rows -> all 0 (exit at Thursday open).
  * Thursday..Saturday rows -> NaN (flat anyway).
"""
import numpy as np
from lab.framework.ml import cs_zscore, forward_return, stack, walk_forward

PARAMS = {"legs_k": 4, "n_estimators": 100}

FACTOR = "BTCUSDT.P"        # the BTC factor: never scored or traded, stays a peer in the label universe
UNIVERSE_N = 20             # card universe: crypto_top_n, n = 20 (fallback only if the gate passes none)
UNIVERSE_WINDOW = 30        # trailing 30-day quote volume for the fallback universe
BETA_WINDOW = 60
BETA_MIN_PAIRS = 45
VOL_WEEKS = 4
VOL_MIN_WEEKS = 3
DEPTH_WINDOW = 30
MIN_NAMES = 12
HORIZON = 3
RETRAIN_EVERY = 56
GBM_FIXED = {"learning_rate": 0.05, "num_leaves": 8, "min_child_samples": 200, "subsample": 0.8,
             "colsample": 1.0}
WINSOR = 3.0


# ----------------------------------------------------------------------------------------------- helpers
def weekday(dates):
    """Monday = 0 ... Sunday = 6 from the date of each row alone (day 0 of the epoch was a Thursday)."""
    d = dates.astype("datetime64[D]").astype(np.int64)
    return (d + 3) % 7


def rolling_sum(x, w):
    """Trailing sum over rows t-w+1..t (fewer rows at the start); works for views shorter than w."""
    x = np.asarray(x, dtype=np.float64)
    c = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, axis=0)], axis=0)
    T = x.shape[0]
    hi = np.arange(1, T + 1)
    lo = np.maximum(hi - w, 0)
    return c[hi] - c[lo]


def lag(x, k):
    """x shifted down by k rows (row t holds x[t-k]); NaN for the first k rows."""
    out = np.full(x.shape, np.nan)
    if k < x.shape[0]:
        out[k:] = x[: x.shape[0] - k]
    return out


def daily_log_returns(data):
    """Close-to-close log total return of day t; NaN unless the instrument has a price on t-1 and t."""
    lr = np.log1p(np.asarray(data.ret_co, dtype=np.float64)) + np.log1p(np.asarray(data.ret_oc, dtype=np.float64))
    has_px = np.asarray(data.listed, dtype=bool) & np.isfinite(np.asarray(data.close, dtype=np.float64))
    valid = has_px & lag(has_px.astype(np.float64), 1).astype(bool) & np.isfinite(lr)
    valid[0] = False
    return np.where(valid, lr, np.nan)


def rolling_beta(y, x, w, min_pairs):
    """OLS beta of y (T, N) on x (T,) over the w rows ending t, pairs where both are finite."""
    m = np.isfinite(y) & np.isfinite(x)[:, None]
    xx = np.where(m, x[:, None], 0.0)
    yy = np.where(m, y, 0.0)
    n = rolling_sum(m.astype(np.float64), w)
    sx = rolling_sum(xx, w)
    sy = rolling_sum(yy, w)
    sxy = rolling_sum(xx * yy, w)
    sxx = rolling_sum(xx * xx, w)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sxy - sx * sy / n
        var = sxx - sx * sx / n
        beta = cov / var
    ok = (n >= min_pairs) & (var > 1e-18)
    return np.where(ok, beta, np.nan)


def fallback_universe(dollar_volume, listed, n, w):
    """Point-in-time top n by trailing w-day quote volume among listed instruments (used only when the
    gate passes no universe, K-0131)."""
    dv = np.asarray(dollar_volume, dtype=np.float64)
    vol = rolling_sum(np.where(np.isfinite(dv), dv, 0.0), w)
    ok = np.asarray(listed, dtype=bool) & np.isfinite(dv) & (vol > 0)
    key = np.where(ok, vol, -np.inf)
    T, N = key.shape
    order = np.argsort(-key, axis=1, kind="stable")
    rank = np.empty((T, N), dtype=np.int64)
    rank[np.arange(T)[:, None], order] = np.arange(N)[None, :]
    return ok & (rank < n)


def membership(data):
    uni = data.universe
    if uni is None:
        uni = fallback_universe(data.dollar_volume, data.listed, UNIVERSE_N, UNIVERSE_WINDOW)
    return np.asarray(uni, dtype=bool)


def raw_features(data):
    """The six card features, raw (before the cross-sectional z-score), each (T, N) float64."""
    T, N = len(data.dates), len(data.instruments)
    b = data.col(FACTOR)
    lr = daily_log_returns(data)
    x = lr[:, b]
    beta = rolling_beta(lr, x, BETA_WINDOW, BETA_MIN_PAIRS)

    # F1 resid2: log return over t-1..t minus beta_t x BTC's
    r2 = lr + lag(lr, 1)
    x2 = x + lag(x[:, None], 1)[:, 0]
    resid2 = r2 - beta * x2[:, None]

    # F5 resid5_prior: residual log return over t-6..t-2 with the same beta_t (all five days needed)
    r5 = lag(lr, 2) + lag(lr, 3) + lag(lr, 4) + lag(lr, 5) + lag(lr, 6)
    xc = x[:, None]
    x5 = lag(xc, 2) + lag(xc, 3) + lag(xc, 4) + lag(xc, 5) + lag(xc, 6)
    resid5 = r5 - beta * x5

    # F2 weekend_share: fraction of the dates of rows t-1, t that are Saturday or Sunday (date-level, raw)
    wd = weekday(data.dates)
    we = (wd >= 5).astype(np.float64)
    ws = np.full(T, np.nan)
    if T > 1:
        ws[1:] = 0.5 * (we[1:] + we[:-1])
    weekend = np.repeat(ws[:, None], N, axis=1)

    # F3 vol_surprise: log 2-day quote volume vs mean of the same 2-day window 7, 14, 21, 28 rows earlier
    dv = np.asarray(data.dollar_volume, dtype=np.float64)
    dv = np.where(np.isfinite(dv), dv, np.nan)
    v2 = dv + lag(dv, 1)
    v2 = np.where(v2 > 0, v2, np.nan)
    hist = np.stack([lag(v2, 7 * k) for k in range(1, VOL_WEEKS + 1)], axis=0)
    cnt = np.isfinite(hist).sum(axis=0)
    hsum = np.where(np.isfinite(hist), hist, 0.0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        hmean = hsum / cnt
        vol_surprise = np.log(v2 / hmean)
    vol_surprise = np.where(cnt >= VOL_MIN_WEEKS, vol_surprise, np.nan)

    # F4 funding_shift: mean funding over t-1..t minus mean funding over t-8..t-2 (all days needed)
    f = np.asarray(data.extras["funding"], dtype=np.float64)
    f2 = 0.5 * (f + lag(f, 1))
    f7 = sum(lag(f, k) for k in range(2, 9)) / 7.0
    funding_shift = f2 - f7

    # F6 depth: log median daily quote volume over the 30 rows ending t (full window, positive volume)
    depth = np.full((T, N), np.nan)
    if T >= DEPTH_WINDOW:
        win = np.lib.stride_tricks.sliding_window_view(dv, DEPTH_WINDOW, axis=0)   # (T-W+1, N, W)
        full = np.all(np.isfinite(win) & (win > 0), axis=2)
        med = np.median(np.where(np.isfinite(win), win, 1.0), axis=2)
        depth[DEPTH_WINDOW - 1:] = np.where(full, np.log(np.where(full, med, 1.0)), np.nan)

    return resid2, weekend, vol_surprise, funding_shift, resid5, depth


def model_inputs(data):
    """Scored mask (members, not the factor, every feature present) and the (T, N, 6) feature stack."""
    member = membership(data)
    b = data.col(FACTOR)
    resid2, weekend, vol_s, fund_s, resid5, depth = raw_features(data)
    scored = member.copy()
    scored[:, b] = False
    for f in (resid2, weekend, vol_s, fund_s, resid5, depth):
        scored &= np.isfinite(f)

    def z(f):
        zz = np.asarray(cs_zscore(np.where(scored, f, np.nan), scored), dtype=np.float64)
        zz = np.clip(zz, -WINSOR, WINSOR)
        return np.where(scored, zz, np.nan)

    ws = np.where(scored, weekend, np.nan)      # date-level, fed raw (not z-scored)
    X = stack(z(resid2), ws, z(vol_s), z(fund_s), z(resid5), z(depth))
    return member, scored, X


def model_scores(data, params):
    member, scored, X = model_inputs(data)
    y = forward_return(data, HORIZON)
    gbm = dict(GBM_FIXED)
    gbm["n_estimators"] = int(params["n_estimators"])
    score = walk_forward(X, y, horizon=HORIZON, model="gbm", params=gbm, retrain_every=RETRAIN_EVERY,
                         universe=member)
    score = np.asarray(score, dtype=np.float64)
    score = np.where(scored, score, np.nan)
    return member, scored, score


def leg_masks(score, k, min_names):
    """Per row: long the k highest, short the k lowest finite scores; empty if fewer than min_names scored.
    Ties broken by column order (deterministic)."""
    T, N = score.shape
    longs = np.zeros((T, N), dtype=bool)
    shorts = np.zeros((T, N), dtype=bool)
    fin = np.isfinite(score)
    n = fin.sum(axis=1)
    rows = np.nonzero((n >= min_names) & (n >= 2 * k))[0]
    for t in rows:
        cols = np.nonzero(fin[t])[0]
        s = score[t, cols]
        asc = cols[np.argsort(s, kind="stable")]
        desc = cols[np.argsort(-s, kind="stable")]
        longs[t, desc[:k]] = True
        shorts[t, asc[:k]] = True
    return longs, shorts


def book(dates, score, member, k, min_names):
    """Target weights from scores: Sunday rows open the book, Wednesday rows close it, coins leaving the
    universe while held are closed on Monday/Tuesday rows, all other rows NaN."""
    T, N = score.shape
    wd = weekday(dates)
    sunday = wd == 6
    wednesday = wd == 2
    s = np.where(sunday[:, None], score, np.nan)
    longs, shorts = leg_masks(s, k, min_names)
    w_open = np.where(longs, 0.5 / k, 0.0) - np.where(shorts, 0.5 / k, 0.0)

    w = np.full((T, N), np.nan)
    held = np.zeros(N)
    for t in range(T):
        if sunday[t]:
            w[t] = w_open[t]
            held = w_open[t].copy()
        elif wednesday[t]:
            w[t] = 0.0
            held = np.zeros(N)
        else:
            out = (held != 0) & ~member[t]
            if out.any():
                w[t, out] = 0.0
                held[out] = 0.0
    return w


def target_weights(data, params):
    k = int(params["legs_k"])
    member, scored, score = model_scores(data, params)
    # book() already leaves every non-decision row NaN (only Sunday / Wednesday rows and universe exits decide)
    return book(data.dates, score, member, k, MIN_NAMES)
