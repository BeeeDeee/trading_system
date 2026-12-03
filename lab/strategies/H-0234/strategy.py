"""H-0234 Foreign-market news not yet in US multinationals, learned (LIQ-500, beta-balanced weekly).

Pipeline (card rules -> code):
  * decision date t = last session of the calendar week, approximated point-in-time as every Friday row
    (weekday arithmetic on the date of row t; a week whose Friday is an exchange holiday has no decision).
  * weekly returns = total return between the last sessions of consecutive calendar weeks; for weeks before
    t's week the last session is the last row of that week in the data (known at t), t's week ends at t.
  * estimation on the trailing 104 weekly returns ending at t (>= 78 valid weeks, else not scored):
    b_E, b_M = OLS slopes of EFA / EEM on SPY; EFA_res, EEM_res; beta_i = OLS slope on SPY;
    s_res = r_i - beta_i r_SPY; (fd, fe) = OLS of s_res on (EFA_res, EEM_res) with intercept.
  * features f1..f6 as in the card, z-scored across the scored members of the date (cs_zscore).
  * label = framework forward_return (open t+1 -> open t+6), cross-sectionally ranked (cs_rank).
  * gbm walk_forward, training rows = weekly decision dates only (features are NaN on all other rows),
    expanding window, refit every 126 rows, flat until 52 decision dates with features and realized labels.
  * book: score_weights long top / short bottom `top` fraction (min 50 scored members), then legs re-sized
    for beta balance (betas floored at 0.3), total gross 1; decided only on decision rows.
  * a held stock that leaves the universe is closed at the first row it is not a member.
"""
import numpy as np
from lab.framework.api import total_return_index
from lab.framework.ml import cs_rank, cs_zscore, forward_return, score_weights, walk_forward

PARAMS = {"n_estimators": 100, "top": 0.2}

HORIZON = 5                # label horizon (rows), card ml.horizon_days
EST_WEEKS = 104            # trailing weekly returns for the estimation
MIN_WEEKS = 78             # minimum valid weeks
SHORT_SESSIONS = 5         # f3 / f5 window (sessions t-4..t)
LAG_SESSIONS = 20          # f4 window (sessions t-24..t-5)
RETRAIN_EVERY = 126        # card ml.retrain_every_days
MIN_TRAIN_DATES = 52       # decision dates with complete features and realized labels before the first fit
MIN_TRAIN_ROWS = 60        # framework minimum; the binding rule is MIN_TRAIN_DATES (first_fit_row)
MIN_SCORED = 50            # fewer scored members: flat
BETA_FLOOR = 0.3           # floor of beta_i in the leg beta balance
GBM_FIXED = {"num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 500, "subsample": 0.8}
N_FEATURES = 6


def _calendar(dates):
    """Monday-based week number, weekday (Mon=0), decision flag and week-end flag for each row."""
    days = np.asarray(dates).astype(np.int64)          # days since 1970-01-01 (a Thursday)
    week = (days + 3) // 7
    wday = (days + 3) % 7
    decision = wday == 4                               # Friday = last session of the week (approximation)
    wend = np.zeros(len(days), dtype=bool)
    if len(days):
        wend[:-1] = week[1:] != week[:-1]              # last row of a week that is already complete
        wend[-1] = wday[-1] >= 4                       # the current row ends its week only if it is a Friday
    return week, wday, decision, wend


def _slope(x, y):
    """OLS slope of y on x (with intercept) over weeks where both are finite; NaN below MIN_WEEKS."""
    ok = np.isfinite(x) & np.isfinite(y)
    if int(ok.sum()) < MIN_WEEKS:
        return np.nan
    xs, ys = x[ok], y[ok]
    xc = xs - xs.mean()
    sxx = float((xc * xc).sum())
    if not sxx > 0.0:
        return np.nan
    return float((xc * (ys - ys.mean())).sum() / sxx)


def _stock_fit(R, s, x1, x2, base):
    """Per-stock estimation on one window.

    R (W, n) weekly stock returns (NaN = invalid), s / x1 / x2 (W,) SPY, EFA_res, EEM_res,
    base (W,) weeks where the three ETFs are valid. Returns beta, fd, fe, idio_vol (n,), NaN if < MIN_WEEKS.
    """
    M = np.isfinite(R) & base[:, None]
    w = M.astype(np.float64)
    n = w.sum(axis=0)
    nn = np.where(n > 0, n, 1.0)
    R0 = np.where(M, R, 0.0)
    s0 = np.where(base, s, 0.0)[:, None]
    a0 = np.where(base, x1, 0.0)[:, None]
    b0 = np.where(base, x2, 0.0)[:, None]

    sbar = (w * s0).sum(axis=0) / nn
    ds = w * (s0 - sbar)
    sss = (ds * ds).sum(axis=0)
    ssr = (ds * R0).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        beta = np.where(sss > 0, ssr / np.where(sss > 0, sss, 1.0), np.nan)
    sres = w * (R0 - beta * s0)                        # zero outside the valid weeks

    m1 = (w * a0).sum(axis=0) / nn
    m2 = (w * b0).sum(axis=0) / nn
    d1 = w * (a0 - m1)
    d2 = w * (b0 - m2)
    s11 = (d1 * d1).sum(axis=0)
    s22 = (d2 * d2).sum(axis=0)
    s12 = (d1 * d2).sum(axis=0)
    s1y = (d1 * sres).sum(axis=0)
    s2y = (d2 * sres).sum(axis=0)
    det = s11 * s22 - s12 * s12
    good_det = det > 1e-12 * np.maximum(s11 * s22, 1e-300)
    with np.errstate(divide="ignore", invalid="ignore"):
        safe = np.where(good_det, det, 1.0)
        fd = np.where(good_det, (s22 * s1y - s12 * s2y) / safe, np.nan)
        fe = np.where(good_det, (s11 * s2y - s12 * s1y) / safe, np.nan)
        mres = sres.sum(axis=0) / nn
        dev = w * (sres - mres)
        ivol = np.sqrt((dev * dev).sum(axis=0) / np.where(n > 1, n - 1, 1.0))

    ok = n >= MIN_WEEKS
    out = []
    for v in (beta, fd, fe, ivol):
        out.append(np.where(ok, v, np.nan))
    return out


def compute_features(data):
    """Raw features on the decision rows.

    Returns (dec_rows, feats, beta): dec_rows (D,) Friday row indices, feats (D, N, 6) float64 with NaN
    where a stock is not scored (not a member, < 78 valid weeks or any feature missing), beta (D, N).
    """
    uni = data.universe
    if uni is None:
        raise ValueError("H-0234 needs the liq_n universe (data.universe is None)")
    uni = np.asarray(uni, dtype=bool)
    cs, ce, cm = data.col("SPY"), data.col("EFA"), data.col("EEM")
    idx = np.asarray(total_return_index(data), dtype=np.float64)
    T, N = idx.shape
    listed = np.asarray(data.listed, dtype=bool)
    valid = listed & np.isfinite(idx) & (idx > 0)

    _, _, decision, wend = _calendar(data.dates)
    dec_rows = np.flatnonzero(decision)
    feats = np.full((len(dec_rows), N, N_FEATURES), np.nan)
    beta_out = np.full((len(dec_rows), N), np.nan)

    E = np.flatnonzero(wend)                           # week-end rows (valid for every row <= last decision)
    pos = np.full(T, -1, dtype=np.int64)
    pos[E] = np.arange(len(E))
    if len(E) >= 2:
        with np.errstate(divide="ignore", invalid="ignore"):
            WR = idx[E[1:]] / idx[E[:-1]] - 1.0        # row k = week ending at E[k + 1]
        WR[~(valid[E[1:]] & valid[E[:-1]])] = np.nan
    else:
        WR = np.full((0, N), np.nan)

    def ret(col, a, b):
        """Total return of column(s) from close of row a to close of row b, NaN if invalid."""
        ok = valid[b, col] & valid[a, col]
        with np.errstate(divide="ignore", invalid="ignore"):
            r = idx[b, col] / idx[a, col] - 1.0
        return np.where(ok, r, np.nan)

    lag_back = SHORT_SESSIONS + LAG_SESSIONS
    for i, t in enumerate(dec_rows):
        kt = pos[t]
        if kt < 1 or t < lag_back:
            continue
        hi = kt                                         # WR rows [lo, hi) = weeks ending at E[lo+1] .. E[kt] = t
        lo = max(0, hi - EST_WEEKS)
        mem = np.flatnonzero(uni[t])
        if len(mem) == 0:
            continue
        s = WR[lo:hi, cs]
        e = WR[lo:hi, ce]
        m = WR[lo:hi, cm]
        b_e = _slope(s, e)
        b_m = _slope(s, m)
        if not (np.isfinite(b_e) and np.isfinite(b_m)):
            continue
        base = np.isfinite(s) & np.isfinite(e) & np.isfinite(m)
        x1 = e - b_e * s
        x2 = m - b_m * s
        beta, fd, fe, ivol = _stock_fit(WR[lo:hi][:, mem], s, x1, x2, base)

        t5, t25 = t - SHORT_SESSIONS, t - lag_back
        spy5, efa5, eem5 = ret(cs, t5, t), ret(ce, t5, t), ret(cm, t5, t)
        spy20, efa20, eem20 = ret(cs, t25, t5), ret(ce, t25, t5), ret(cm, t25, t5)
        imp1 = fd * (efa5 - b_e * spy5) + fe * (eem5 - b_m * spy5)
        imp_lag = fd * (efa20 - b_e * spy20) + fe * (eem20 - b_m * spy20)
        own = ret(mem, t5, t) - beta * spy5
        f = np.stack([fd, fe, imp1, imp_lag, own, ivol], axis=1)
        complete = np.isfinite(f).all(axis=1) & np.isfinite(beta)
        f[~complete] = np.nan
        feats[i, mem] = f
        beta_out[i, mem] = np.where(complete, beta, np.nan)
    return dec_rows, feats, beta_out


def model_scores(data, params, dec_rows, feats):
    """Point-in-time gbm scores (T, N); NaN on non-decision rows and before the first allowed fit."""
    uni = np.asarray(data.universe, dtype=bool)
    T, N = uni.shape
    X = np.full((T, N, N_FEATURES), np.nan, dtype=np.float32)
    for k in range(N_FEATURES):
        full = np.full((T, N), np.nan, dtype=np.float32)
        full[dec_rows] = feats[:, :, k]
        X[:, :, k] = cs_zscore(full, uni)
    h = HORIZON
    y = cs_rank(forward_return(data, h), uni)
    gbm = dict(GBM_FIXED)
    gbm["n_estimators"] = int(params["n_estimators"])
    score = np.array(walk_forward(X, y, horizon=h, model="gbm", params=gbm, retrain_every=RETRAIN_EVERY,
                                  universe=uni, min_train_days=MIN_TRAIN_ROWS), dtype=np.float64)
    del X, y
    score[:first_fit_row(dec_rows, feats, T)] = np.nan
    return score


def first_fit_row(dec_rows, feats, T):
    """First refit row of walk_forward (multiples of RETRAIN_EVERY from row 0) at which at least
    MIN_TRAIN_DATES decision dates with complete features have a realized label (d + HORIZON + 1 <= r).
    Scores before it are discarded (flat), so the first model used is fitted on >= 52 decision dates."""
    if len(dec_rows) == 0:
        return T
    has_feat = np.isfinite(feats).all(axis=2).any(axis=1)
    realized = np.sort(dec_rows[has_feat] + HORIZON + 1)
    for r in range(RETRAIN_EVERY, T, RETRAIN_EVERY):
        if int(np.searchsorted(realized, r, side="right")) >= MIN_TRAIN_DATES:
            return r
    return T


def beta_balanced(row, beta):
    """Re-size the legs of one score_weights row: equal weight within a leg, long gross = B_S/(B_L+B_S),
    short gross = B_L/(B_L+B_S), B = mean of max(beta, BETA_FLOOR) over the leg."""
    out = np.zeros(len(row))
    long_, short = row > 0, row < 0
    if not (long_.any() and short.any()):
        return out
    bl = np.maximum(beta[long_], BETA_FLOOR)
    bs = np.maximum(beta[short], BETA_FLOOR)
    if not (np.isfinite(bl).all() and np.isfinite(bs).all()):
        raise ValueError("selected stock without an estimated beta")
    b_l, b_s = float(bl.mean()), float(bs.mean())
    out[long_] = b_s / (b_l + b_s) / long_.sum()
    out[short] = -b_l / (b_l + b_s) / short.sum()
    return out


def close_universe_exits(weights, dec_rows, uni):
    """On non-decision rows, close (0) a position held from the last decision once the stock is not a member."""
    T, N = weights.shape
    if len(dec_rows) == 0:
        return weights
    held_dec = np.nan_to_num(weights[dec_rows]) != 0
    marker = np.full(T, -1, dtype=np.int64)
    marker[dec_rows] = np.arange(len(dec_rows))
    last = np.maximum.accumulate(marker)
    nondec = np.ones(T, dtype=bool)
    nondec[dec_rows] = False
    rows = np.flatnonzero(nondec & (last >= 0))
    if len(rows):
        held = held_dec[last[rows]]
        close = held & ~uni[rows]
        sub = weights[rows]
        sub[close] = 0.0
        weights[rows] = sub
    return weights


def f3_fifths(f3_row):
    """Top / bottom fifth flags of f3 among the scored members of one date (used by diagnostic.py)."""
    top = np.zeros(len(f3_row), dtype=bool)
    bot = np.zeros(len(f3_row), dtype=bool)
    cols = np.flatnonzero(np.isfinite(f3_row))
    n = len(cols)
    if n == 0:
        return top, bot
    rank = np.empty(n, dtype=np.int64)
    rank[np.argsort(f3_row[cols], kind="stable")] = np.arange(n)   # 0 = lowest f3
    top[cols[rank >= 0.8 * n]] = True
    bot[cols[rank < 0.2 * n]] = True
    return top, bot


def build_book(data, params):
    """Decision rows, raw features on them and the beta-balanced book (D, N) on each decision row."""
    dec_rows, feats, beta = compute_features(data)
    uni = np.asarray(data.universe, dtype=bool)
    N = uni.shape[1]
    book = np.zeros((len(dec_rows), N))
    if len(dec_rows) == 0:
        return dec_rows, feats, book
    score = model_scores(data, params, dec_rows, feats)
    top = float(params["top"])
    sw = np.asarray(score_weights(score, uni, top=top, bottom=top, min_names=MIN_SCORED), dtype=np.float64)
    for i, t in enumerate(dec_rows):
        book[i] = beta_balanced(np.nan_to_num(sw[t]), beta[i])
    return dec_rows, feats, book


def target_weights(data, params):
    dec_rows, _, book = build_book(data, params)
    uni = np.asarray(data.universe, dtype=bool)
    weights = np.full(uni.shape, np.nan)
    weights[dec_rows] = book
    return close_universe_exits(weights, dec_rows, uni)
