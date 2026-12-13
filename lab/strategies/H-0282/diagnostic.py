"""H-0282 mechanism test: leg entrants at monthly decisions.

Same features, label and walk-forward model as strategy.py (code copied, this file is separate).
Event: at a month-end decision with a score (from the second scored decision on), an ETF enters the long
leg (top_n by score) when it was not in the long leg at the previous scored decision: side +1; or enters
the short leg (bottom_n) when it was not in the short leg at the previous scored decision: side -1.
"""
import numpy as np
from lab.framework.ml import cs_rank, cs_zscore, forward_return, stack, walk_forward

UNIVERSE = ("SHY", "IEI", "IEF", "TLH", "TLT", "LQD", "GLD",
            "FXE", "FXY", "FXB", "FXA", "FXC", "FXF", "UUP")
FX_HOME = (("FXE", "DE"), ("FXY", "JP"), ("FXB", "GB"), ("FXA", "AU"), ("FXC", "CA"), ("FXF", "CH"))
UUP_WEIGHTS = (("DE", 0.576), ("JP", 0.136), ("GB", 0.119), ("CA", 0.091), ("SE", 0.042), ("CH", 0.036))

HORIZON = 42
RETRAIN_EVERY = 63
VOL_WIN, VOL_MIN = 63, 50
BETA_WIN, BETA_MIN = 252, 200
MED_WIN = 252
CREDIT_LAG = 63
MIN_SCORED = 12
GBM_FIXED = {"num_leaves": 8, "learning_rate": 0.05, "min_child_samples": 300,
             "subsample": 0.8, "colsample": 1.0}


def _series(data, key):
    return np.asarray(data.series[key], dtype=np.float64)


def carry_matrix(data):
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
    r = (1.0 + np.nan_to_num(np.asarray(ret_co, dtype=np.float64))) * \
        (1.0 + np.nan_to_num(np.asarray(ret_oc, dtype=np.float64))) - 1.0
    has_px = np.asarray(listed, dtype=bool) & np.isfinite(np.asarray(close, dtype=np.float64))
    valid = has_px & _shift1(has_px, False)
    return r, valid


def vol63(r, valid, win=VOL_WIN, min_n=VOL_MIN):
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
    v = np.asarray(vix, dtype=np.float64)
    T = len(v)
    med = np.full(T, np.nan)
    if T >= win:
        windows = np.lib.stride_tricks.sliding_window_view(v, win)
        med[win - 1:] = np.median(windows, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(v / med)


def credit_state(aaa, baa, lag=CREDIT_LAG):
    sp = np.asarray(baa, dtype=np.float64) - np.asarray(aaa, dtype=np.float64)
    out = np.full(sp.shape, np.nan)
    out[lag:] = sp[lag:] - sp[:-lag]
    return out


def features(data):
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


def month_end_rows(dates):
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


def legs(score_row, elig_row, top_n):
    idx = np.flatnonzero(elig_row)
    order = idx[np.argsort(-score_row[idx], kind="stable")]
    return order[:top_n], order[len(order) - top_n:]


def entrant_events(score, scored, day_ok, decision, top_n):
    """Mask/side of leg entrants, from the second scored decision on (previous = previous scored decision)."""
    T, N = score.shape
    mask = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N))
    prev_long = None
    prev_short = None
    for t in np.flatnonzero(decision):
        elig = scored[t] & np.isfinite(score[t])
        if not (day_ok[t] and elig.sum() >= max(MIN_SCORED, 2 * top_n)):
            continue
        lo, sh = legs(score[t], elig, top_n)
        long_now = np.zeros(N, dtype=bool)
        long_now[lo] = True
        short_now = np.zeros(N, dtype=bool)
        short_now[sh] = True
        if prev_long is not None:
            enter_long = long_now & ~prev_long
            enter_short = short_now & ~prev_short
            mask[t] = enter_long | enter_short
            side[t, enter_long] = 1.0
            side[t, enter_short] = -1.0
        prev_long, prev_short = long_now, short_now
    return mask, side


def events(data, params):
    top_n = int(params["top_n"])
    score, scored, day_ok = model_scores(data, params)
    decision = month_end_rows(data.dates)
    mask, side = entrant_events(score, scored, day_ok, decision, top_n)
    tradable = np.asarray(data.tradable, dtype=bool)
    mask &= scored & tradable          # members of the scored set (universe-masked) and tradable on t
    side = np.where(mask, side, 0.0)
    return mask, side
