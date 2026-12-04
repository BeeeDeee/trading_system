import numpy as np

LOOKBACK = 365


def _rolling_max_prev(x, n):
    """m[t] = max(x[t-n .. t-1]) using a sparse table; valid only for t >= n."""
    T = x.shape[0]
    out = np.full(x.shape, -np.inf)
    if T <= n:
        return out
    lev = x.copy()
    span = 1
    while span * 2 <= n:
        nxt = lev.copy()
        nxt[span:] = np.maximum(lev[span:], lev[:-span])
        lev = nxt
        span *= 2
    t = np.arange(n, T)
    out[n:] = np.maximum(lev[t - 1], lev[t - n + span - 1])
    return out


def _reclaim_events(close, uni, drawdown_min, lookback=LOOKBACK):
    """Same event as strategy.reclaim_events (copied: diagnostic.py is a separate file)."""
    c = np.asarray(close, dtype=np.float64)
    T, N = c.shape
    ev = np.zeros((T, N), dtype=bool)
    if T <= lookback:
        return ev
    fin = np.isfinite(c)
    cnt = np.concatenate([np.zeros((1, N)), np.cumsum(fin, axis=0, dtype=np.float64)], axis=0)
    full = np.zeros((T, N), dtype=bool)
    full[lookback:] = (cnt[lookback:T] - cnt[0:T - lookback]) == lookback
    cm = np.where(fin, c, -np.inf)
    hmax = _rolling_max_prev(cm, lookback)
    u = np.asarray(uni, dtype=bool)
    with np.errstate(invalid="ignore"):
        cand = full & u & fin & (cm > hmax)
    rows, cols = np.nonzero(cand)
    thr = 1.0 - float(drawdown_min)
    for t, j in zip(rows.tolist(), cols.tolist()):
        w = c[t - lookback:t, j]
        H = hmax[t, j]
        h = np.flatnonzero(w == H)[-1]
        if w[h:].min() <= thr * H:
            ev[t, j] = True
    return ev


def events(data, params):
    uni = data.universe
    if uni is None:
        raise ValueError("H-0240 needs the point-in-time crypto_top_n universe")
    ev = _reclaim_events(data.close, uni, float(params["drawdown_min"]))
    mask = ev & np.asarray(data.tradable, dtype=bool) & np.asarray(uni, dtype=bool)
    return mask, None     # side +1 for every event (BTCUSDT included)
