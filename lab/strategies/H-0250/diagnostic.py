"""H-0250 mechanism_test events: fresh-filing LIQ-500 non-bank members whose walk-forward gbm score
is at or above the (1 - top) quantile of the fresh-filer scores of the trailing 63 sessions.
Same pipeline as strategy.py (copied: diagnostic.py is a separate file). Side +1 (long leg only)."""
import numpy as np
from lab.framework.api import total_return_index
from lab.framework.ml import cs_rank, cs_zscore, forward_return, stack, walk_forward

HORIZON = 5
RETRAIN_EVERY = 63
MIN_TRAIN_ROWS = 3000
QUIET = 20
RET_WIN = 21
VOL_WIN = 63
VOL_MIN = 50
THR_WIN = 63
THR_MIN = 50
GBM_PARAMS = {"num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 200,
              "subsample": 0.8, "colsample": 1.0}
MIN_TRAIN_DAYS = 60

SF1_CHANGE_FIELDS = ("sf1_art_netinc", "sf1_art_ncfo", "sf1_art_assets",
                     "sf1_art_ncfcommon", "sf1_art_ncfdebt")


def _shift(x, k, fill):
    out = np.empty_like(x)
    out[:k] = fill
    out[k:] = x[:-k] if k > 0 else x
    return out


def _fresh_rows(data):
    T, N = len(data.dates), len(data.instruments)
    change = np.zeros((T, N), dtype=bool)
    for f in SF1_CHANGE_FIELDS:
        a = np.asarray(data.extras[f], dtype=np.float64)
        prev = _shift(a, 1, np.nan)
        ch = np.isfinite(a) & ~(prev == a)
        ch[0] = False
        change |= ch
    c = np.cumsum(change.astype(np.int32), axis=0)
    prior = c - change.astype(np.int32)
    prior_q = _shift(c, QUIET + 1, 0)
    recent = prior - prior_q
    return change & (recent == 0)


def _daily_ret(data):
    r = (1.0 + np.asarray(data.ret_co, dtype=np.float64)) * (1.0 + np.asarray(data.ret_oc, dtype=np.float64)) - 1.0
    valid = np.asarray(data.listed, dtype=bool) & np.isfinite(np.asarray(data.close, dtype=np.float64))
    return np.where(valid, r, np.nan)


def _rolling_nanstd(x, win, min_n):
    ok = np.isfinite(x)
    v = np.where(ok, x, 0.0)
    T = x.shape[0]
    z = np.zeros((1,) + x.shape[1:])
    c1 = np.concatenate([z, np.cumsum(v, axis=0)])
    c2 = np.concatenate([z, np.cumsum(v * v, axis=0)])
    cn = np.concatenate([z, np.cumsum(ok.astype(np.float64), axis=0)])
    lo = np.maximum(np.arange(T) - win + 1, 0)
    hi = np.arange(T) + 1
    s1 = c1[hi] - c1[lo]
    s2 = c2[hi] - c2[lo]
    n = cn[hi] - cn[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        var = (s2 - s1 * s1 / n) / (n - 1.0)
    var = np.maximum(var, 0.0)
    return np.where(n >= min_n, np.sqrt(var), np.nan)


def _features(data):
    uni = data.universe
    if uni is None:
        raise ValueError("H-0250 needs the point-in-time LIQ-500 universe")
    uni = np.asarray(uni, dtype=bool)
    ex = data.extras
    netinc = np.asarray(ex["sf1_art_netinc"], dtype=np.float64)
    ncfo = np.asarray(ex["sf1_art_ncfo"], dtype=np.float64)
    assets = np.asarray(ex["sf1_art_assets"], dtype=np.float64)
    ncfcommon = np.asarray(ex["sf1_art_ncfcommon"], dtype=np.float64)
    ncfdebt = np.asarray(ex["sf1_art_ncfdebt"], dtype=np.float64)
    deposits = np.asarray(ex["sf1_art_deposits"], dtype=np.float64)

    pos_assets = np.isfinite(assets) & (assets > 0)
    a = np.where(pos_assets, assets, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        accruals = (netinc - ncfo) / a
        eq_fin = ncfcommon / a
        debt_fin = ncfdebt / a

    T = len(data.dates)
    tri = np.asarray(total_return_index(data), dtype=np.float64)
    listed = np.asarray(data.listed, dtype=bool)
    ret21 = np.full(tri.shape, np.nan)
    if T > RET_WIN:
        with np.errstate(invalid="ignore", divide="ignore"):
            ret21[RET_WIN:] = tri[RET_WIN:] / tri[:-RET_WIN] - 1.0
        ret21[RET_WIN:] = np.where(listed[RET_WIN:] & listed[:-RET_WIN], ret21[RET_WIN:], np.nan)

    r = _daily_ret(data)
    rm = np.where(uni, r, np.nan)
    cnt = np.isfinite(rm).sum(axis=1)
    ew = np.where(cnt > 0, np.nansum(np.where(np.isfinite(rm), rm, 0.0), axis=1) / np.maximum(cnt, 1), np.nan)
    ivol = _rolling_nanstd(r - ew[:, None], VOL_WIN, VOL_MIN)

    raw = [accruals, eq_fin, debt_fin, ret21, ivol]
    complete = np.ones(uni.shape, dtype=bool)
    for f in raw:
        complete &= np.isfinite(f)
    not_bank = ~(deposits > 0)
    elig = uni & not_bank & pos_assets & complete

    z = [np.where(elig, cs_zscore(np.where(elig, f, np.nan), elig), np.nan) for f in raw]
    fresh_elig = _fresh_rows(data) & elig
    zf = [np.where(fresh_elig, f, np.nan) for f in z]
    return stack(*zf), fresh_elig


def _first_fit_mask(X, y, fresh_elig):
    T = X.shape[0]
    usable = fresh_elig & np.all(np.isfinite(X), axis=2) & np.isfinite(np.asarray(y, dtype=np.float64))
    avail = _shift(np.cumsum(usable.sum(axis=1)), HORIZON + 1, 0)
    rows = np.arange(T)
    ok = (rows % RETRAIN_EVERY == 0) & (avail >= MIN_TRAIN_ROWS)
    if not ok.any():
        return np.zeros(T, dtype=bool)
    return rows >= int(np.argmax(ok))


def _scores(data, params):
    X, fresh_elig = _features(data)
    uni = np.asarray(data.universe, dtype=bool)
    y = cs_rank(forward_return(data, HORIZON), uni)
    score = walk_forward(X, y, horizon=HORIZON, model="gbm",
                         params=dict(GBM_PARAMS, n_estimators=int(params["n_estimators"])),
                         retrain_every=RETRAIN_EVERY, universe=uni, min_train_days=MIN_TRAIN_DAYS)
    score = np.asarray(score, dtype=np.float64)
    score = np.where(_first_fit_mask(X, y, fresh_elig)[:, None], score, np.nan)
    return np.where(fresh_elig, score, np.nan)


def _entries(data, params):
    return _threshold_entries(_scores(data, params), float(params["top"]))


def _threshold_entries(s, top):
    T, N = s.shape
    ok = np.isfinite(s)
    rows, cols = np.nonzero(ok)
    vals = s[rows, cols]
    off = np.searchsorted(rows, np.arange(T + 1), side="left")
    ent = np.zeros((T, N), dtype=bool)
    for t in range(T):
        if off[t + 1] == off[t]:
            continue
        lo = off[max(t - THR_WIN + 1, 0)]
        window = vals[lo:off[t + 1]]
        if window.size < THR_MIN:
            continue
        q = np.quantile(window, 1.0 - top)
        ent[t] = ok[t] & (s[t] >= q)
    return ent


def events(data, params):
    uni = np.asarray(data.universe, dtype=bool)
    tradable = np.asarray(data.tradable, dtype=bool)
    mask = _entries(data, params) & uni & tradable
    return mask, None
