"""H-0252 mechanism-test events: on each weekly decision date (last session of the calendar
week), LIQ-500 members selected into the long leg (+1) or short leg (-1) of that week's cohort.
Same selection code as strategy.py (copied)."""
import numpy as np

BETA_WINDOW = 252
BETA_MIN_OBS = 200
VALID_FRAC = 0.8
EPS = 1e-12


def week_end_rows(dates):
    d = np.asarray(dates)
    nxt = np.busday_offset(d, 1, roll="backward")
    wk = (d.astype(np.int64) + 3) // 7
    wk_next = (nxt.astype(np.int64) + 3) // 7
    return wk_next != wk


def avg_pct_rank(v):
    v = np.asarray(v, dtype=np.float64)
    k = v.size
    if k == 0:
        return np.zeros(0)
    u, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
    inv = np.asarray(inv).reshape(-1)
    before = np.cumsum(cnt) - cnt
    avg = before + (cnt + 1) / 2.0
    return avg[inv] / k


def prepare(data):
    uni = data.universe
    if uni is None:
        raise ValueError("H-0252 needs the point-in-time LIQ-500 universe")
    uni = np.asarray(uni, dtype=bool)
    co = np.asarray(data.ret_co, dtype=np.float64)
    oc = np.asarray(data.ret_oc, dtype=np.float64)
    listed = np.asarray(data.listed, dtype=bool)
    close = np.asarray(data.close, dtype=np.float64)
    valid = listed & np.isfinite(close) & np.isfinite(co) & np.isfinite(oc)
    gross = (1.0 + np.where(valid, co, 0.0)) * (1.0 + np.where(valid, oc, 0.0))
    r = np.where(valid, gross - 1.0, np.nan)
    nr = valid & (co > 0) & (gross < 1.0)
    mv = uni & valid
    cnt = mv.sum(axis=1)
    s = np.where(mv, r, 0.0).sum(axis=1)
    m = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
    return uni, valid, r, nr, m


def select_legs(t, uni, valid, r, nr, m, lookback, leg_frac):
    empty = np.zeros(0, dtype=np.int64)
    cols = np.flatnonzero(uni[t])
    if cols.size == 0:
        return empty, empty
    a = max(0, t - lookback + 1)
    v = valid[a:t + 1][:, cols]
    nv = v.sum(axis=0)
    nrc = (nr[a:t + 1][:, cols] & v).sum(axis=0)
    ok = nv >= VALID_FRAC * lookback - EPS
    freq = nrc / np.maximum(nv, 1)
    b = max(0, t - BETA_WINDOW + 1)
    x = m[b:t + 1]
    mk = valid[b:t + 1][:, cols] & np.isfinite(x)[:, None]
    n = mk.sum(axis=0)
    nn = np.maximum(n, 1)
    xb = np.where(mk, x[:, None], 0.0)
    yb = np.where(mk, r[b:t + 1][:, cols], 0.0)
    mx = xb.sum(axis=0) / nn
    my = yb.sum(axis=0) / nn
    xc = np.where(mk, xb - mx, 0.0)
    yc = np.where(mk, yb - my, 0.0)
    sxx = (xc * xc).sum(axis=0)
    sxy = (xc * yc).sum(axis=0)
    ok &= (n >= BETA_MIN_OBS) & (sxx > 0)
    if not ok.any():
        return empty, empty
    ec = cols[ok]
    beta = sxy[ok] / sxx[ok]
    fe = freq[ok]
    ne = ec.size
    order = np.argsort(beta, kind="stable")
    rank = np.empty(ne, dtype=np.int64)
    rank[order] = np.arange(ne)
    terc = (rank * 3) // ne
    is_long = np.zeros(ne, dtype=bool)
    is_short = np.zeros(ne, dtype=bool)
    for g in range(3):
        idx = np.flatnonzero(terc == g)
        if idx.size == 0:
            continue
        pr = avg_pct_rank(fe[idx])
        is_long[idx] = pr >= 1.0 - leg_frac - EPS
        is_short[idx] = pr <= leg_frac + EPS
    return ec[is_long], ec[is_short]


def events(data, params):
    lookback = int(params["lookback_days"])
    leg_frac = float(params["leg_frac"])
    uni, valid, r, nr, m = prepare(data)
    tradable = np.asarray(data.tradable, dtype=bool)
    T, N = uni.shape
    mask = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N), dtype=np.float64)
    for t in np.flatnonzero(week_end_rows(data.dates)):
        lo, sh = select_legs(t, uni, valid, r, nr, m, lookback, leg_frac)
        mask[t, lo] = True
        side[t, lo] = 1.0
        mask[t, sh] = True
        side[t, sh] = -1.0
    mask &= uni & tradable
    side = np.where(mask, side, 0.0)
    return mask, side
