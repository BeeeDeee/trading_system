"""H-0282: cross-asset carry with a crash-state switch, learned (LightGBM), 14 bond/gold/currency ETFs.

Book: two overlapping long/short sleeves, each formed at a month-end decision and held until the second
following month-end decision (about 42 sessions), sleeve gross 0.5 (0.25 long, 0.25 short).
"""
import numpy as np
from lab.framework.ml import cs_rank, cs_zscore, forward_return, stack, walk_forward

PARAMS = {"n_estimators": 100, "top_n": 4}

UNIVERSE = ("SHY", "IEI", "IEF", "TLH", "TLT", "LQD", "GLD",
            "FXE", "FXY", "FXB", "FXA", "FXC", "FXF", "UUP")
FX_HOME = (("FXE", "DE"), ("FXY", "JP"), ("FXB", "GB"), ("FXA", "AU"), ("FXC", "CA"), ("FXF", "CH"))
UUP_WEIGHTS = (("DE", 0.576), ("JP", 0.136), ("GB", 0.119), ("CA", 0.091), ("SE", 0.042), ("CH", 0.036))

HORIZON = 42            # label horizon = purge (card STEP 3)
RETRAIN_EVERY = 63      # refit every 63 rows (card ml.retrain_every_days)
VOL_WIN, VOL_MIN = 63, 50
BETA_WIN, BETA_MIN = 252, 200
MED_WIN = 252
CREDIT_LAG = 63
MIN_SCORED = 12
SIDE_GROSS = 0.25       # per sleeve: +0.25 long, -0.25 short
GBM_FIXED = {"num_leaves": 8, "learning_rate": 0.05, "min_child_samples": 300,
             "subsample": 0.8, "colsample": 1.0}


# ----------------------------------------------------------------------------------------------- inputs
def _series(data, key):
    return np.asarray(data.series[key], dtype=np.float64)   # raises if the series is missing


def carry_matrix(data):
    """STEP 1: yield-implied carry, percent per year, (T, N); NaN for columns outside the card's universe."""
    T, N = len(data.dates), len(data.instruments)
    y2 = _series(data, "fred_macro.DGS2")
    y10 = _series(data, "fred_macro.DGS10")
    tb = _series(data, "fred_dtb3.DTB3")
    aaa = _series(data, "fred_moody_yields_1d.DAAA")
    baa = _series(data, "fred_moody_yields_1d.DBAA")
    slope = y10 - y2
    ylong = y10 + 0.5 * slope
    bond_yield = (
        ("SHY", y2),
        ("IEI", y2 + 0.375 * slope),
        ("IEF", y10),
        ("TLH", y10 + 0.25 * slope),
        ("TLT", ylong),
        ("LQD", y10 + ((aaa + baa) / 2.0 - ylong)),
    )
    out = np.full((T, N), np.nan)
    for name, yy in bond_yield:
        out[:, data.col(name)] = yy - tb
    out[:, data.col("GLD")] = -tb
    us = _series(data, "fred_oecd_10y_yields_1d.US")
    for name, cc in FX_HOME:
        out[:, data.col(name)] = _series(data, "fred_oecd_10y_yields_1d." + cc) - us
    foreign = np.zeros(T)
    for cc, wgt in UUP_WEIGHTS:
        foreign = foreign + wgt * _series(data, "fred_oecd_10y_yields_1d." + cc)
    out[:, data.col("UUP")] = us - foreign
    return out


def _trailing_sum(x, n):
    """Sum over the last n rows (rows t-n+1..t), point-in-time, via a sequential cumulative sum."""
    c = np.cumsum(x, axis=0)
    out = c.copy()
    out[n:] = c[n:] - c[:-n]
    return out


def _shift1(x, fill):
    out = np.empty_like(x)
    out[0] = fill
    out[1:] = x[:-1]
    return out


def daily_returns(ret_co, ret_oc, listed, close):
    """Close-to-close total return (ret_co and ret_oc compounded) and its validity mask
    (instrument listed with a price on t and on t-1)."""
    r = (1.0 + np.nan_to_num(np.asarray(ret_co, dtype=np.float64))) * \
        (1.0 + np.nan_to_num(np.asarray(ret_oc, dtype=np.float64))) - 1.0
    has_px = np.asarray(listed, dtype=bool) & np.isfinite(np.asarray(close, dtype=np.float64))
    valid = has_px & _shift1(has_px, False)
    return r, valid


def vol63(r, valid, win=VOL_WIN, min_n=VOL_MIN):
    """f2: std (ddof 1) of the last `win` valid daily returns x sqrt(252), at least `min_n` valid days."""
    x = np.where(valid, r, 0.0)
    n = _trailing_sum(valid.astype(np.float64), win)
    s = _trailing_sum(x, win)
    ss = _trailing_sum(x * x, win)
    with np.errstate(invalid="ignore", divide="ignore"):
        var = (ss - s * s / n) / (n - 1.0)
    var = np.maximum(var, 0.0)
    out = np.sqrt(var) * np.sqrt(252.0)
    out[n < min_n] = np.nan
    return out


def vix_beta(r, valid, vix, win=BETA_WIN, min_n=BETA_MIN):
    """f3: OLS slope of the ETF's daily return on the same day's change in log(VIX).

    With the next_morning clock, row t of the VIX series holds the close of the previous session, so
    dlv[t] = log VIX[t] - log VIX[t-1] is the change on session t-1; it is paired with the ETF's
    close-to-close return of row t-1 (both known after the close of t). Window: last `win` pairs rows."""
    with np.errstate(invalid="ignore", divide="ignore"):
        lv = np.log(np.asarray(vix, dtype=np.float64))
    dlv = np.full(lv.shape, np.nan)
    dlv[1:] = lv[1:] - lv[:-1]
    y_prev = _shift1(r, 0.0)
    v_prev = _shift1(valid, False)
    pair = np.isfinite(dlv)[:, None] & v_prev
    xx = np.where(pair, np.nan_to_num(dlv)[:, None], 0.0)
    yy = np.where(pair, y_prev, 0.0)
    n = _trailing_sum(pair.astype(np.float64), win)
    sx = _trailing_sum(xx, win)
    sy = _trailing_sum(yy, win)
    sxx = _trailing_sum(xx * xx, win)
    sxy = _trailing_sum(xx * yy, win)
    den = n * sxx - sx * sx
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = (n * sxy - sx * sy) / den
    beta[(n < min_n) | ~(den > 1e-12 * np.maximum(n * sxx, 1e-300))] = np.nan
    return beta


def vix_state(vix, win=MED_WIN):
    """f4: log(last VIX / median of the last `win` VIX values); NaN until `win` finite values exist."""
    v = np.asarray(vix, dtype=np.float64)
    T = len(v)
    med = np.full(T, np.nan)
    if T >= win:
        windows = np.lib.stride_tricks.sliding_window_view(v, win)
        med[win - 1:] = np.median(windows, axis=1)       # NaN anywhere in the window -> NaN
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(v / med)


def credit_state(aaa, baa, lag=CREDIT_LAG):
    """f5: (DBAA - DAAA) now minus 63 sessions earlier, percentage points."""
    sp = np.asarray(baa, dtype=np.float64) - np.asarray(aaa, dtype=np.float64)
    out = np.full(sp.shape, np.nan)
    out[lag:] = sp[lag:] - sp[:-lag]
    return out


def features(data):
    """Raw features, the scored mask and the date mask (all point-in-time)."""
    T, N = len(data.dates), len(data.instruments)
    in_card = np.zeros(N, dtype=bool)
    for name in UNIVERSE:
        in_card[data.col(name)] = True
    f1 = carry_matrix(data)
    r, valid = daily_returns(data.ret_co, data.ret_oc, data.listed, data.close)
    f2 = vol63(r, valid)
    vix = _series(data, "fred_macro.VIXCLS")
    f3 = vix_beta(r, valid, vix)
    f4 = vix_state(vix)
    f5 = credit_state(_series(data, "fred_moody_yields_1d.DAAA"), _series(data, "fred_moody_yields_1d.DBAA"))

    base = (np.asarray(data.listed, dtype=bool) & np.asarray(data.tradable, dtype=bool)
            & np.isfinite(f1) & np.isfinite(f2) & np.isfinite(f3) & in_card[None, :])
    if data.universe is not None:
        base &= np.asarray(data.universe, dtype=bool)
    date_ok = np.isfinite(f4) & np.isfinite(f5)
    cnt = (base & date_ok[:, None]).sum(axis=1)
    day_ok = date_ok & (cnt >= MIN_SCORED)
    scored = base & day_ok[:, None]
    return f1, f2, f3, f4, f5, scored, day_ok


def model_scores(data, params):
    """STEP 2 + STEP 3: z-scored f1-f3, raw f4-f5, ranked 42-session label, walk-forward LightGBM."""
    f1, f2, f3, f4, f5, scored, day_ok = features(data)
    N = scored.shape[1]
    nan = np.nan
    z = [np.where(scored, cs_zscore(np.where(scored, f, nan), scored), nan) for f in (f1, f2, f3)]
    f4m = np.where(scored, np.repeat(f4[:, None], N, axis=1), nan)
    f5m = np.where(scored, np.repeat(f5[:, None], N, axis=1), nan)
    X = stack(z[0], z[1], z[2], f4m, f5m)
    fwd = forward_return(data, HORIZON)
    y = np.where(scored, cs_rank(np.where(scored, fwd, nan), scored), nan)
    gbm = dict(GBM_FIXED)
    gbm["n_estimators"] = int(params["n_estimators"])
    score = walk_forward(X, y, horizon=HORIZON, model="gbm", params=gbm,
                         retrain_every=RETRAIN_EVERY, universe=scored, seed=0)
    score = np.where(scored, np.asarray(score, dtype=np.float64), nan)
    return score, scored, day_ok


# ----------------------------------------------------------------------------------------------- calendar
def month_end_rows(dates):
    """Decision rows: the last trading day of each month, point-in-time.

    Row t is a month end when the next weekday (np.busday_offset, ignores exchange holidays) falls in a
    new month. If the last weekday of a month was a holiday (e.g. Memorial Day on May 31, Good Friday on
    the last weekday of March), that month had no such row; the decision is then taken on the first row of
    the next month (one session late)."""
    d = np.asarray(dates).astype("datetime64[D]")
    T = len(d)
    if T == 0:
        return np.zeros(0, dtype=bool)
    m = d.astype("datetime64[M]")
    nxt = np.busday_offset(d, 1, roll="forward")
    last = nxt.astype("datetime64[M]") != m
    first = np.zeros(T, dtype=bool)
    first[1:] = m[1:] != m[:-1]
    late = np.zeros(T, dtype=bool)
    late[1:] = first[1:] & ~last[:-1]
    return last | late


# ----------------------------------------------------------------------------------------------- book
def legs(score_row, elig_row, top_n):
    """Long top_n and short bottom_n column indices by score (ties: lower column first, stable)."""
    idx = np.flatnonzero(elig_row)
    order = idx[np.argsort(-score_row[idx], kind="stable")]
    return order[:top_n], order[len(order) - top_n:]


def build_book(score, scored, day_ok, decision, listed, top_n):
    """STEP 4: two overlapping sleeves; sleeve k (k-th month-end decision) lives in slot k % 2 until the
    decision k + 2 replaces it. NaN rows = keep positions."""
    T, N = score.shape
    w = np.full((T, N), np.nan)
    slots = np.zeros((2, N))
    k = 0
    for t in np.flatnonzero(decision):
        new = np.zeros(N)
        elig = scored[t] & np.isfinite(score[t])
        if day_ok[t] and elig.sum() >= max(MIN_SCORED, 2 * top_n):
            lo, sh = legs(score[t], elig, top_n)
            new[lo] += SIDE_GROSS / top_n
            new[sh] -= SIDE_GROSS / top_n
        slots[k % 2] = new
        slots[:, ~listed[t]] = 0.0          # a delisted ETF's slot stays in cash until the sleeve ends
        w[t] = slots[0] + slots[1]
        k += 1
    return w


def target_weights(data, params):
    top_n = int(params["top_n"])
    score, scored, day_ok = model_scores(data, params)
    decision = month_end_rows(data.dates)
    return build_book(score, scored, day_ok, decision, np.asarray(data.listed, dtype=bool), top_n)
