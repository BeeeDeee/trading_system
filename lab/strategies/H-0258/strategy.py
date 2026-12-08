"""H-0258: fire sales of 13F-crowded stocks, learned.

LIQ-500 long-only weekly top fraction of a LightGBM 5-day score on six features:
ret_5d, dvol_ratio, f13_d_io, f13_io, vol_63 (z-scored across the date's members) and mkt_5d (raw, date level).
All arrays stay on all columns; non-members are masked per row (K-0134).
"""
import numpy as np
from lab.framework.api import only_on
from lab.framework.ml import cs_rank, cs_zscore, forward_return, score_weights, stack, walk_forward

PARAMS = {"n_estimators": 100, "top": 0.2}

# fixed by the card (not in signal.params)
HORIZON = 5                 # ml.horizon_days
RETRAIN_EVERY = 63          # ml.retrain_every_days
RET_WIN = 5                 # ret_5d / mkt_5d / short dollar-volume window
DV_LONG = 63                # long dollar-volume window
VOL_WIN = 63                # vol_63
MIN_NAMES = 50              # fewer scored members -> flat
GBM_FIXED = {"learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 200}


def decision_days(dates):
    """Weekly decision rows: the session is a Friday (weekday from the row's own date only).

    The last trading session of a calendar week is not knowable point-in-time (needs tomorrow's date);
    weekday arithmetic ignores exchange holidays, so a week whose Friday is a holiday has no decision row.
    """
    d = np.asarray(dates).astype("datetime64[D]").astype(np.int64)
    return ((d + 3) % 7) == 4          # 1970-01-01 was a Thursday; Monday = 0, Friday = 4


def rolling_sum_full(x, n):
    """Trailing sum over rows t-n+1..t; NaN unless all n values are finite (and NaN while t < n-1)."""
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
    """Close-to-close total return (1+ret_co)(1+ret_oc)-1, NaN where the stock is not listed."""
    r = (1.0 + np.asarray(data.ret_co, dtype=np.float64)) * (1.0 + np.asarray(data.ret_oc, dtype=np.float64)) - 1.0
    return np.where(np.asarray(data.listed, dtype=bool), r, np.nan)


def raw_features(data):
    """The six features before cross-sectional scaling: dict of (T, N) float64 arrays."""
    uni = data.universe
    if uni is None:
        raise ValueError("H-0258 needs the point-in-time LIQ-500 universe (data.universe is None)")
    uni = np.asarray(uni, dtype=bool)
    r = daily_total_return(data)

    # (1) ret_5d: compounded total return over the last 5 sessions
    with np.errstate(invalid="ignore", divide="ignore"):
        lr = np.log1p(r)
    ret5 = np.expm1(rolling_sum_full(lr, RET_WIN))

    # (2) dvol_ratio: log(mean dollar volume 5 sessions / mean dollar volume 63 sessions)
    dv = np.asarray(data.dollar_volume, dtype=np.float64)
    dv = np.where(np.asarray(data.listed, dtype=bool), dv, np.nan)
    m5 = rolling_sum_full(dv, RET_WIN) / RET_WIN
    m63 = rolling_sum_full(dv, DV_LONG) / DV_LONG
    ok = (m5 > 0) & (m63 > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        dvr = np.where(ok, np.log(np.where(ok, m5, 1.0) / np.where(ok, m63, 1.0)), np.nan)

    # (3), (4) 13F fields, already point-in-time from the loader (usable quarter end + 46 days); NaN stays NaN
    f13d = np.asarray(data.extras["f13_d_io"], dtype=np.float64)
    f13io = np.asarray(data.extras["f13_io"], dtype=np.float64)

    # (5) vol_63: standard deviation of daily total returns over the last 63 sessions
    s1 = rolling_sum_full(r, VOL_WIN)
    s2 = rolling_sum_full(r * r, VOL_WIN)
    var = (s2 - s1 * s1 / VOL_WIN) / (VOL_WIN - 1)
    vol63 = np.sqrt(np.maximum(var, 0.0))

    # (6) mkt_5d: equal-weight mean of ret_5d over the date's members (raw, date level)
    m = uni & np.isfinite(ret5)
    cnt = m.sum(axis=1)
    tot = np.where(m, ret5, 0.0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mk = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    mkt5 = np.broadcast_to(mk[:, None], ret5.shape).copy()

    return {"ret_5d": ret5, "dvol_ratio": dvr, "f13_d_io": f13d, "f13_io": f13io, "vol_63": vol63, "mkt_5d": mkt5}


def model_scores(data, params):
    """Walk-forward LightGBM scores (T, N), point-in-time."""
    uni = np.asarray(data.universe, dtype=bool) if data.universe is not None else None
    f = raw_features(data)
    X = stack(
        cs_zscore(f["ret_5d"], uni),
        cs_zscore(f["dvol_ratio"], uni),
        cs_zscore(f["f13_d_io"], uni),
        cs_zscore(f["f13_io"], uni),
        cs_zscore(f["vol_63"], uni),
        f["mkt_5d"],                      # date-level feature, fed raw
    )
    y = cs_rank(forward_return(data, HORIZON), uni)   # label ranked across the universe on each date
    gbm = dict(GBM_FIXED)
    gbm["n_estimators"] = int(params["n_estimators"])
    return walk_forward(X, y, horizon=HORIZON, model="gbm", params=gbm,
                        retrain_every=RETRAIN_EVERY, universe=uni, train_days=None, seed=0)


# --- mechanism-event helpers: identical copies live in diagnostic.py (tests may import only `strategy`) ---
FIFTH = 0.2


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


def target_weights(data, params):
    uni = data.universe
    if uni is None:
        raise ValueError("H-0258 needs the point-in-time LIQ-500 universe (data.universe is None)")
    score = model_scores(data, params)
    w = score_weights(score, np.asarray(uni, dtype=bool), top=float(params["top"]), bottom=0.0,
                      min_names=MIN_NAMES)
    return only_on(decision_days(data.dates), w)
