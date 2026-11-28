"""H-0214: scheduled rate news (CPI, payrolls, FOMC 2y yield moves) x funding structure, LightGBM, LIQ-500,
beta-balanced long/short legs held 5 sessions after the session that follows a release.

Row t is decided after the close of t and executed at the open of t+1.
"""
import numpy as np
from lab.framework.api import total_return_index
from lab.framework.ml import cs_rank, cs_zscore, forward_return, score_weights, stack, walk_forward

PARAMS = {"n_estimators": 100, "top": 0.2}

# fixed values of the card (not in signal.params)
HORIZON = 5               # label: open t+1 -> open t+6; hold: open t+1 -> open t+6
RETRAIN_EVERY = 63        # ml.retrain_every_days
SHOCK_MIN = 0.5           # |rate_news| that opens a book
MIN_SCORED = 100          # scored members needed to open a book
STD_WIN, STD_MIN = 252, 200
BETA_WIN, BETA_MIN = 252, 200
VOL_WIN = 63
LEG_MIN, LEG_MAX = 0.4, 0.6
GBM_FIXED = {"num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 500,
             "subsample": 0.8, "colsample": 0.8}

CAL_KEY = "macro_release_calendar_1d.next_release_sessions"
DGS2_KEY = "fred_macro.DGS2"
SF1_KEYS = ("sf1_arq_debtc", "sf1_arq_debt", "sf1_arq_cashneq", "sf1_arq_assets", "sf1_art_intexp")


# ----------------------------------------------------------------------------------------------- helpers
def decision_rows(next_release_sessions):
    """Bool (T,): session t is a decision date when next_release_sessions on session t-2 equals 1
    (i.e. session t-1 was a scheduled CPI / Employment Situation / FOMC session)."""
    nrs = np.asarray(next_release_sessions, dtype=float)
    dec = np.zeros(nrs.shape[0], dtype=bool)
    if nrs.shape[0] > 2:
        dec[2:] = nrs[:-2] == 1.0
    return dec


def rate_news(dgs2_aligned, dec):
    """(T,) rate news on decision rows, NaN elsewhere.

    dgs2_aligned[t] is the DGS2 value usable at t (next_morning clock: the value for session t-1 = d).
    change(d) = row t - row t-1; scale = std of the daily changes of the 252 sessions ending at d-1
    (rows t-252 .. t-1 of the change series), at least 200 valid changes. Missing DGS2 -> NaN (no decision)."""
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
    """(T,N) float32 daily total return close->close, NaN where the instrument is not listed."""
    r = (1.0 + data.ret_co) * (1.0 + data.ret_oc) - 1.0
    r = np.where(np.asarray(data.listed, dtype=bool), r, np.nan).astype(np.float32)
    return r


def member_ew_return(r, uni):
    """(T,) equal-weight return of the point-in-time members of each row (NaN with no member)."""
    ok = uni & np.isfinite(r)
    n = ok.sum(axis=1)
    s = np.where(ok, r, 0.0).sum(axis=1, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    return m


def vol63_at(r, t):
    """(N,) std of daily total returns over the 63 sessions ending at t (all 63 must be valid)."""
    N = r.shape[1]
    if t + 1 < VOL_WIN:
        return np.full(N, np.nan)
    w = r[t + 1 - VOL_WIN:t + 1].astype(np.float64)
    full = np.isfinite(w).all(axis=0)
    sd = np.std(np.where(np.isfinite(w), w, 0.0), axis=0, ddof=1)
    return np.where(full, sd, np.nan)


def beta_at(r, m, t):
    """(N,) OLS slope of the stock's daily return on the member EW return over the 252 sessions ending at
    d-1 = t-2 (rows t-253 .. t-2), pairwise valid days, at least 200."""
    N = r.shape[1]
    hi = t - 1                           # exclusive end -> last row t-2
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
    """(N,) stock return close d-1 -> close t minus beta x member EW return over the same two sessions
    (the EW return is the compounded daily EW member return of rows t-1 and t)."""
    N = r.shape[1]
    if t < 1:
        return np.full(N, np.nan)
    rs = (1.0 + r[t - 1].astype(np.float64)) * (1.0 + r[t].astype(np.float64)) - 1.0
    rm = (1.0 + m[t - 1]) * (1.0 + m[t]) - 1.0
    return rs - beta * rm


def leg_gross(beta_long_mean, beta_short_mean):
    """Long gross gL (short = 1 - gL) with gL*bL - (1-gL)*bS = 0, clipped to [0.4, 0.6]
    (the clip is the closest admissible point to zero book beta)."""
    bl, bs = float(beta_long_mean), float(beta_short_mean)
    s = bl + bs
    if not np.isfinite(s) or s == 0.0:
        return 0.5
    return float(np.clip(bs / s, LEG_MIN, LEG_MAX))


def balanced_book(sw_row, beta_row):
    """Re-size the score_weights legs (equal weight inside each leg) so that sum(w * beta252) = 0 with
    long gross + short gross = 1. Returns None when a leg is empty."""
    long = sw_row > 0
    short = sw_row < 0
    nl, ns = int(long.sum()), int(short.sum())
    if nl == 0 or ns == 0:
        return None
    gl = leg_gross(np.mean(beta_row[long]), np.mean(beta_row[short]))
    w = np.zeros(sw_row.shape[0])
    w[long] = gl / nl
    w[short] = -(1.0 - gl) / ns
    g = np.abs(w).sum()
    if g > 1.0:
        w = w / g
    return w


def hold_books(T, N, book_rows, books, uni):
    """Weights (T,N): book at its decision row, NaN (keep) while held, zeros at row q+5 (exit at the open of
    q+6) unless a new book replaces it earlier. A held name that leaves the point-in-time universe is sold
    on the first row it is no longer a member (the engine only allows holding members)."""
    out = np.full((T, N), np.nan)
    if T > 0:
        out[0] = 0.0
    for i, q in enumerate(book_rows):
        nxt = book_rows[i + 1] if i + 1 < len(book_rows) else T + HORIZON + 1
        book = books[i]
        out[q] = book
        held = book != 0.0
        end = q + HORIZON
        for rr in range(q + 1, min(end, nxt, T)):
            drop = held & ~uni[rr]
            if drop.any():
                row = np.full(N, np.nan)
                row[drop] = 0.0
                out[rr] = row
                held = held & ~drop
        if end < nxt and end < T:
            out[end] = 0.0
    return out


# ----------------------------------------------------------------------------------------------- pipeline
def features(data):
    """Compact features on the decision rows with a valid rate_news.

    Returns rows (D,), X (T,N,7) float32 (NaN off the sample), scored (T,N) bool, beta (D,N), rn (T,)."""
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


def books(data, params):
    """Book rows and their beta-balanced weights; also the score_weights legs per book row."""
    uni = np.asarray(data.universe, dtype=bool)
    rows, X, scored, B, rn = features(data)
    score = model_scores(data, params, X, scored)
    top = float(params["top"])
    sw = score_weights(score, uni, top=top, bottom=top, min_names=MIN_SCORED)
    book_rows, book_w, legs = [], [], []
    for k, t in enumerate(rows):
        if not abs(rn[t]) >= SHOCK_MIN:
            continue
        if int(scored[t].sum()) < MIN_SCORED:
            continue
        swr = np.nan_to_num(np.asarray(sw[t], dtype=float), nan=0.0)
        swr = np.where(scored[t], swr, 0.0)
        w = balanced_book(swr, B[k])
        if w is None:
            continue
        book_rows.append(int(t))
        book_w.append(w)
        legs.append(np.sign(swr))
    return book_rows, book_w, legs


def target_weights(data, params):
    uni = np.asarray(data.universe, dtype=bool)
    T, N = uni.shape
    book_rows, book_w, _ = books(data, params)
    return hold_books(T, N, book_rows, book_w, uni)
