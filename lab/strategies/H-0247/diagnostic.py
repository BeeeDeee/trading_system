"""H-0247 mechanism_test events: the same event and side logic as strategy.compute_events (copied, since
diagnostic.py is a separate file). Every event is marked (also on a stock that already holds a slot in the book)."""
import numpy as np
from lab.framework.api import period_starts

WIN = 40
SIG_FAR = 251
SIG_NEAR = 40
SIG_MIN = 150
CORR_LEN = 252
CORR_MIN = 200
DUE_LAG = 249
N_PEER_MIN = 2
TS_OTHER_MAX = 1.0


def _month_starts(dates):
    ps = np.asarray(period_starts(dates, "M"))
    if ps.dtype == bool:
        return np.flatnonzero(ps)
    return np.sort(ps.astype(np.int64))


def _market_adjusted(data):
    uni = np.asarray(data.universe, dtype=bool)
    r = (1.0 + np.asarray(data.ret_co, dtype=float)) * (1.0 + np.asarray(data.ret_oc, dtype=float)) - 1.0
    valid = uni & np.asarray(data.listed, dtype=bool) & np.isfinite(r)
    rv = np.where(valid, r, 0.0)
    cnt = valid.sum(axis=1)
    mkt = rv.sum(axis=1) / np.maximum(cnt, 1)
    return np.where(valid & (cnt[:, None] > 0), r - mkt[:, None], np.nan)


def _peers(E, k):
    M = E.shape[1]
    V = np.isfinite(E)
    X = np.where(V, E, 0.0)
    Vf = V.astype(float)
    n = Vf.T @ Vf
    sx = X.T @ Vf
    sxx = (X * X).T @ Vf
    sxy = X.T @ X
    sy = sx.T
    syy = sxx.T
    with np.errstate(divide="ignore", invalid="ignore"):
        nn = np.maximum(n, 1.0)
        cov = sxy - sx * sy / nn
        vx = sxx - sx * sx / nn
        vy = syy - sy * sy / nn
        corr = cov / np.sqrt(vx * vy)
    ok = (n >= CORR_MIN) & (vx > 1e-14) & (vy > 1e-14) & np.isfinite(corr)
    np.fill_diagonal(ok, False)
    c = np.where(ok, corr, -np.inf)
    kk = min(int(k), M)
    order = np.argsort(-c, axis=1, kind="stable")[:, :kk]
    rows = np.repeat(np.arange(M), kk)
    sel = order.ravel()
    good = ok[rows, sel]
    P = np.zeros((M, M), dtype=bool)
    P[rows[good], sel[good]] = True
    return P


def _wsum(A, p, q):
    cs = np.concatenate([np.zeros((1,) + A.shape[1:]), np.cumsum(A, axis=0)], axis=0)
    return cs[q + 1] - cs[p]


def events(data, params):
    k = int(params["peers_k"])
    z_min = float(params["z_min"])
    if data.universe is None:
        raise ValueError("H-0247 needs the LIQ-500 point-in-time universe")
    uni = np.asarray(data.universe, dtype=bool)
    T, N = uni.shape
    ea = np.asarray(data.extras["ea_reaction_day"], dtype=float)
    ea1 = ea == 1.0
    trad = np.asarray(data.tradable, dtype=bool)
    e = _market_adjusted(data)

    event = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N), dtype=float)
    starts = _month_starts(data.dates)
    for si in range(len(starts)):
        a = int(starts[si])
        b = int(starts[si + 1]) if si + 1 < len(starts) else T
        if b - 1 < SIG_FAR:
            continue
        C = np.flatnonzero(uni[a])
        if C.size < 2:
            continue
        P = _peers(e[max(0, a - CORR_LEN + 1):a + 1][:, C], k)

        lo = max(0, a - SIG_FAR)
        E = e[lo:b][:, C]
        V = np.isfinite(E)
        EA = ea1[lo:b][:, C]
        prc = EA.astype(float) @ P.T.astype(float)
        pf = (prc > 0.5) & ~EA

        ts = np.arange(a, b)
        ts = ts[ts >= SIG_FAR]
        if ts.size == 0:
            continue
        i = ts - lo

        wp, wq = i - (WIN - 1), i
        s_peer = _wsum(np.where(pf & V, E, 0.0), wp, wq)
        n_peer = _wsum((pf & V).astype(float), wp, wq)
        s_all = _wsum(np.where(V, E, 0.0), wp, wq)
        n_all = _wsum(V.astype(float), wp, wq)
        s_oth = s_all - s_peer
        n_oth = n_all - n_peer
        n_ea_w = _wsum(EA.astype(float), wp, wq)

        sp, sq = i - SIG_FAR, i - SIG_NEAR
        Ez = np.where(V, E, 0.0)
        s1 = _wsum(Ez, sp, sq)
        s2 = _wsum(Ez * Ez, sp, sq)
        ns = _wsum(V.astype(float), sp, sq)
        with np.errstate(divide="ignore", invalid="ignore"):
            var = (s2 - s1 * s1 / np.maximum(ns, 1.0)) / np.maximum(ns - 1.0, 1.0)
            sigma = np.sqrt(np.maximum(var, 0.0))
            ts_peer = s_peer / (sigma * np.sqrt(n_peer))
            ts_oth = s_oth / (sigma * np.sqrt(n_oth))

        due = EA[i - DUE_LAG] & (n_ea_w < 0.5) & np.isfinite(ea[ts][:, C])

        ev = (uni[ts][:, C] & trad[ts][:, C] & due
              & (n_peer >= N_PEER_MIN) & (n_oth >= 1) & (ns >= SIG_MIN) & (sigma > 0)
              & np.isfinite(ts_peer) & np.isfinite(ts_oth)
              & (np.abs(ts_peer) >= z_min) & (np.abs(ts_oth) < TS_OTHER_MAX))
        if not ev.any():
            continue
        ev_full = np.zeros((ts.size, N), dtype=bool)
        sd_full = np.zeros((ts.size, N), dtype=float)
        ev_full[:, C] = ev
        sd_full[:, C] = np.where(ev, -np.sign(ts_peer), 0.0)
        event[ts] |= ev_full
        side[ts] += sd_full
    side = np.where(event, side, 1.0)
    return event, side
