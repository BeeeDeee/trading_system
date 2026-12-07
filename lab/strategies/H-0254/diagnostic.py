"""H-0254 mechanism diagnostic: a new long-leg (+1) or short-leg (-1) slot decided after the close of t.

Same pipeline as strategy.py (copied, diagnostic.py is a separate file): window entrant, five features
z-scored across members and kept on entrant rows, walk_forward gbm score, pooled ranking over rows t-62..t.
An event is marked only where the stock is a LIQ-500 member and tradable on t.
"""
import numpy as np
from lab.framework.api import total_return_index
from lab.framework.ml import cs_zscore, forward_return, stack, walk_forward

LAG_LAST_YEAR = 249
QUIET_ROWS = 40
L_MIN_LAG = 41
L_MAX_LAG = 100
VOL_N = 63
ACCR_MAX_AGE = 130
EARN_LAG = 252
HORIZON = 5
RETRAIN_EVERY = 63
GBM_FIXED = {"n_estimators": 100, "learning_rate": 0.05, "min_child_samples": 200}
POOL_ROWS = 63
BLOCK = 256


def _shift(x, k, fill):
    T = x.shape[0]
    if k <= 0:
        return x.copy()
    out = np.empty_like(x)
    if k >= T:
        out[...] = fill
        return out
    out[:k] = fill
    out[k:] = x[:T - k]
    return out


def _last_true_row(mask):
    T = mask.shape[0]
    rows = np.arange(T, dtype=np.int32)[:, None]
    return np.maximum.accumulate(np.where(mask, rows, np.int32(-1)), axis=0)


def _entrants(flag, uni):
    T, N = flag.shape
    rows = np.arange(T, dtype=np.int32)[:, None]
    a = _shift(flag, LAG_LAST_YEAR, False)
    cs = np.cumsum(flag, axis=0, dtype=np.int32)
    b = (cs - _shift(cs, QUIET_ROWS + 1, 0)) == 0
    del cs
    L = _shift(_last_true_row(flag), L_MIN_LAG, -1)
    c = (L >= 0) & (L >= rows - L_MAX_LAG)
    L = np.where(c, L, np.int32(-1))
    entrant = a & b & c & uni
    return entrant, L


def _rolling_std_full(r, n):
    T, N = r.shape
    out = np.full((T, N), np.nan)
    if T < n:
        return out
    fin = np.isfinite(r)
    x = np.where(fin, r, 0.0)
    z = np.zeros((1, N))
    c1 = np.concatenate([z, np.cumsum(x, axis=0)])
    c2 = np.concatenate([z, np.cumsum(x * x, axis=0)])
    cn = np.concatenate([z, np.cumsum(fin, axis=0, dtype=np.float64)])
    s1 = c1[n:] - c1[:-n]
    s2 = c2[n:] - c2[:-n]
    k = cn[n:] - cn[:-n]
    var = np.maximum((s2 - s1 * s1 / n) / (n - 1), 0.0)
    out[n - 1:] = np.where(k == n, np.sqrt(var), np.nan)
    return out


def _change_age(cols):
    T, N = cols[0].shape
    changed = np.zeros((T, N), dtype=bool)
    for x in cols:
        fin = np.isfinite(x)
        prev = _shift(x, 1, np.nan)
        changed |= fin & (~np.isfinite(prev) | (x != prev))
    last = _last_true_row(changed)
    rows = np.arange(T, dtype=np.int32)[:, None]
    return np.where(last >= 0, rows - last, np.int32(-1))


def _gather(arr, rows_idx):
    N = rows_idx.shape[1]
    ok = rows_idx >= 0
    out = arr[np.where(ok, rows_idx, 0), np.arange(N)[None, :]]
    return np.where(ok, out, np.nan)


def _blocks(N):
    return [slice(s, min(s + BLOCK, N)) for s in range(0, N, BLOCK)]


def _daily_ret(data, sl):
    r = (1.0 + np.asarray(data.ret_co[:, sl], dtype=np.float64)) * \
        (1.0 + np.asarray(data.ret_oc[:, sl], dtype=np.float64)) - 1.0
    return np.where(np.asarray(data.listed[:, sl], dtype=bool), r, np.nan)


def _ret2(idx):
    with np.errstate(divide="ignore", invalid="ignore"):
        return idx / _shift(idx, 2, np.nan) - 1.0


def _features(data, uni, L):
    T, N = uni.shape
    idx_all = total_return_index(data)

    s_r = np.zeros(T)
    n_r = np.zeros(T)
    s_2 = np.zeros(T)
    n_2 = np.zeros(T)
    for sl in _blocks(N):
        u = uni[:, sl]
        r = _daily_ret(data, sl)
        ok = u & np.isfinite(r)
        s_r += np.where(ok, r, 0.0).sum(axis=1)
        n_r += ok.sum(axis=1)
        r2 = _ret2(np.asarray(idx_all[:, sl], dtype=np.float64))
        ok = u & np.isfinite(r2)
        s_2 += np.where(ok, r2, 0.0).sum(axis=1)
        n_2 += ok.sum(axis=1)
    mean_r = np.where(n_r > 0, s_r / np.maximum(n_r, 1), 0.0)
    mean_2 = np.where(n_2 > 0, s_2 / np.maximum(n_2, 1), np.nan)
    M = np.cumprod(1.0 + mean_r)

    out = [np.full((T, N), np.nan, dtype=np.float32) for _ in range(5)]
    for sl in _blocks(N):
        Lb = L[:, sl]
        Lp1 = np.where(Lb >= 0, Lb + 1, -1)
        idx = np.asarray(idx_all[:, sl], dtype=np.float64)
        vol = _rolling_std_full(_daily_ret(data, sl), VOL_N)

        with np.errstate(divide="ignore", invalid="ignore"):
            rz_row = (_ret2(idx) - mean_2[:, None]) / _shift(vol, 2, np.nan)
        out[0][:, sl] = _gather(rz_row, Lp1)
        del rz_row

        okL = Lp1 >= 0
        M_L = np.where(okL, M[np.where(okL, Lp1, 0)], np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[3][:, sl] = (idx / _gather(idx, Lp1) - 1.0) - (M[:, None] / M_L - 1.0)

        out[4][:, sl] = vol
        del vol, idx

        ni = np.asarray(data.extras["sf1_arq_netinc"][:, sl], dtype=np.float64)
        cf = np.asarray(data.extras["sf1_arq_ncfo"][:, sl], dtype=np.float64)
        at = np.asarray(data.extras["sf1_arq_assets"][:, sl], dtype=np.float64)
        age = _change_age([ni, cf, at])
        at_ok = np.isfinite(at) & (at > 0)
        den = np.where(at_ok, at, 1.0)
        acc = np.where(at_ok, (ni - cf) / den, np.nan)
        out[1][:, sl] = np.where((age >= 0) & (age <= ACCR_MAX_AGE), acc, np.nan)
        out[2][:, sl] = np.where(at_ok, (ni - _shift(ni, EARN_LAG, np.nan)) / den, np.nan)

    for f in out:
        f[~np.isfinite(f)] = np.nan
    return out


def _pool_sides(score, scored, top):
    T, N = score.shape
    e = np.zeros((T, N), dtype=np.float32)
    rr, cc = np.nonzero(scored)
    if rr.size == 0:
        return e
    vals = score[rr, cc]
    for t in np.unique(rr):
        lo = np.searchsorted(rr, t - (POOL_ROWS - 1), side="left")
        hi = np.searchsorted(rr, t, side="right")
        pool = np.sort(vals[lo:hi])
        n = pool.size
        lim = top * n - 1e-9
        t0 = np.searchsorted(rr, t, side="left")
        s = vals[t0:hi]
        n_greater = n - np.searchsorted(pool, s, side="right")
        n_less = np.searchsorted(pool, s, side="left")
        is_long = n_greater < lim
        is_short = n_less < lim
        e[t, cc[t0:hi]] = np.where(is_long & ~is_short, 1.0, np.where(is_short & ~is_long, -1.0, 0.0))
    return e


def _scores(data, params):
    uni = data.universe
    if uni is None:
        raise ValueError("H-0254 needs the point-in-time LIQ-500 universe (data.universe is None)")
    uni = np.asarray(uni, dtype=bool)
    ea = np.asarray(data.extras["ea_reaction_day"])
    flag = np.isfinite(ea) & (ea == 1.0)
    entrant, L = _entrants(flag, uni)
    del flag
    feats = _features(data, uni, L)
    del L
    z = []
    while feats:
        f = feats.pop(0)
        zf = np.asarray(cs_zscore(f, uni), dtype=np.float32)
        del f
        zf[~entrant] = np.nan
        z.append(zf)
    X = stack(*z)
    del z
    gbm_params = dict(GBM_FIXED)
    gbm_params["num_leaves"] = int(params["num_leaves"])
    score = walk_forward(X, forward_return(data, HORIZON), horizon=HORIZON, model="gbm",
                         params=gbm_params, retrain_every=RETRAIN_EVERY, universe=uni)
    del X
    score = np.asarray(score, dtype=np.float64)
    scored = entrant & np.isfinite(score)
    return score, scored, uni


def events(data, params):
    score, scored, uni = _scores(data, params)
    e = _pool_sides(score, scored, float(params["top"]))
    tradable = np.asarray(data.tradable, dtype=bool)
    mask = (e != 0) & uni & tradable
    side = np.where(mask, e, 0.0).astype(np.float64)
    return mask, side
