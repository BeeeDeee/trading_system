"""H-0248 mechanism test: low-turnover-half 8-K Item 2.02 release reactions with |z| >= z_threshold, both signs.

Same event code as strategy.py (copied: this file is separate). Side = sign of the market-adjusted reaction."""
import numpy as np

TURN_WIN = 63
VOL_WIN = 63
MIN_VALID = 40
COL_CHUNK = 256


def _members(data):
    uni = data.universe
    if uni is None:
        raise ValueError("H-0248 needs the point-in-time LIQ-500 universe (data.universe is None)")
    return np.asarray(uni, dtype=bool)


def market_value(data):
    raw = data.extras["sf1_arq_marketcap"]
    co_all = data.ret_co
    oc_all = data.ret_oc
    T, N = raw.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    rows = np.arange(T)[:, None]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for c0 in range(0, N, COL_CHUNK):
            sl = slice(c0, min(N, c0 + COL_CHUNK))
            v = np.asarray(raw[:, sl], dtype=np.float64)
            g = (1.0 + np.nan_to_num(np.asarray(co_all[:, sl], dtype=np.float64))) * \
                (1.0 + np.nan_to_num(np.asarray(oc_all[:, sl], dtype=np.float64)))
            cum = np.cumprod(g, axis=0)
            cum_prev = np.vstack([np.ones((1, v.shape[1])), cum[:-1]])
            prev = np.vstack([np.full((1, v.shape[1]), np.nan), v[:-1]])
            fin = np.isfinite(v)
            change = fin & ~(v == prev)
            anchor = np.maximum.accumulate(np.where(change, rows, -1), axis=0)
            base = np.take_along_axis(cum_prev, np.maximum(anchor, 0), axis=0)
            m = v * cum / base
            ok = fin & (v > 0) & (anchor >= 0) & np.isfinite(m) & (m > 0)
            out[:, sl] = np.where(ok, m, np.nan)
    return out


def _daily_returns(data):
    co = np.asarray(data.ret_co, dtype=np.float64)
    oc = np.asarray(data.ret_oc, dtype=np.float64)
    d = (1.0 + co) * (1.0 + oc) - 1.0
    d[~np.asarray(data.listed, dtype=bool)] = np.nan
    d[~np.isfinite(d)] = np.nan
    return d


def _low_half_row(dv, mcap, mem, s):
    N = mem.shape[1]
    low = np.zeros(N, dtype=bool)
    cols = np.nonzero(mem[s])[0]
    if cols.size == 0:
        return low
    lo = max(0, s - TURN_WIN + 1)
    win = np.asarray(dv[lo:s + 1][:, cols], dtype=np.float64)
    win = np.where(np.isfinite(win), win, np.nan)
    k = np.isfinite(win).sum(axis=0)
    srt = np.sort(win, axis=0)
    kk = np.maximum(k, 1)
    a = np.take_along_axis(srt, ((kk - 1) // 2)[None, :], axis=0)[0]
    b = np.take_along_axis(srt, (kk // 2)[None, :], axis=0)[0]
    med = 0.5 * (a + b)
    mc = mcap[s, cols]
    with np.errstate(divide="ignore", invalid="ignore"):
        turn = med / mc
    valid = (k >= MIN_VALID) & np.isfinite(turn) & (turn > 0) & np.isfinite(mc) & (mc > 0)
    if not valid.any():
        return low
    xs_med = np.median(turn[valid])
    low[cols[valid & (turn <= xs_med)]] = True
    return low


def release_events(data, params, mcap=None):
    zt = float(params["z_threshold"])
    mem = _members(data)
    ea = np.asarray(data.extras["ea_reaction_day"], dtype=np.float64)
    trad = np.asarray(data.tradable, dtype=bool)
    T, N = mem.shape
    empty = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0))
    if T < 2:
        return empty

    d = _daily_returns(data)
    okm = mem & np.isfinite(d)
    cnt = okm.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mkt = np.where(okm, d, 0.0).sum(axis=1) / cnt
    mkt[cnt == 0] = np.nan

    cand = (ea == 1.0) & mem & trad & np.isfinite(d)
    cand[0] = False
    cand[1:] &= mem[:-1]
    rows, cols = np.nonzero(cand)
    if rows.size == 0:
        return empty

    r = d[rows, cols] - mkt[rows]
    off = np.arange(-VOL_WIN, 0)
    idx = rows[:, None] + off[None, :]
    inside = idx >= 0
    idx0 = np.maximum(idx, 0)
    w = d[idx0, cols[:, None]] - mkt[idx0]
    w = np.where(inside & np.isfinite(w), w, np.nan)
    n = np.isfinite(w).sum(axis=1)
    x = np.where(np.isfinite(w), w, 0.0)
    s1 = x.sum(axis=1)
    s2 = (x * x).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        var = (s2 - s1 * s1 / n) / (n - 1)
        sigma = np.sqrt(np.maximum(var, 0.0))
        z = r / sigma
    keep = (n >= MIN_VALID) & np.isfinite(z) & (sigma > 0) & (np.abs(z) >= zt)
    rows, cols, z = rows[keep], cols[keep], z[keep]
    if rows.size == 0:
        return empty

    if mcap is None:
        mcap = market_value(data)
    dv = data.dollar_volume
    keep = np.zeros(rows.size, dtype=bool)
    for s in np.unique(rows - 1):
        low = _low_half_row(dv, mcap, mem, int(s))
        sel = rows == s + 1
        keep[sel] = low[cols[sel]]
    return rows[keep], cols[keep], z[keep]


def events(data, params):
    mem = _members(data)
    T, N = mem.shape
    mask = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N), dtype=np.float64)
    rows, cols, z = release_events(data, params)
    mask[rows, cols] = True
    side[rows, cols] = np.sign(z)
    side[~mask] = 1.0
    return mask, side
