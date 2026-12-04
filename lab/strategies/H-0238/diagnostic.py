"""H-0238 mechanism event: auction session with |S(d)| >= k; LQD and VCIT marked (VCIT once priced).

Same auction-session / z / S code as strategy.py (copied: diagnostic.py is a separate file).
"""
import numpy as np

TENORS = ("y05", "y07", "y10", "y30")
DATASET = "treasury_auction_results_1d"
CREDIT = ("LQD", "VCIT")
WINDOW = 12


def auction_flags(share):
    s = np.asarray(share, dtype=float)
    fin = np.isfinite(s)
    flag = np.zeros(s.shape[0], dtype=bool)
    if s.shape[0] == 0:
        return flag
    flag[0] = fin[0]
    prev = s[:-1]
    cur = s[1:]
    prev_fin = fin[:-1]
    cur_fin = fin[1:]
    changed = np.zeros(cur.shape[0], dtype=bool)
    both = prev_fin & cur_fin
    changed[both] = cur[both] != prev[both]
    flag[1:] = cur_fin & (~prev_fin | changed)
    return flag


def tenor_z(share, window=WINDOW):
    s = np.asarray(share, dtype=float)
    flag = auction_flags(s)
    z = np.full(s.shape[0], np.nan)
    rows = np.flatnonzero(flag)
    vals = s[rows]
    for i in range(window, rows.shape[0]):
        hist = vals[i - window:i]
        sd = float(np.std(hist, ddof=1))
        if not np.isfinite(sd) or sd <= 0.0:
            continue
        z[rows[i]] = (vals[i] - float(np.mean(hist))) / sd
    return z


def session_score(data):
    zs = np.vstack([tenor_z(data.series[DATASET + "." + t + ".dealer_share"]) for t in TENORS])
    cnt = np.isfinite(zs).sum(axis=0)
    tot = np.where(np.isfinite(zs), zs, 0.0).sum(axis=0)
    S = np.full(zs.shape[1], np.nan)
    ok = cnt > 0
    S[ok] = tot[ok] / cnt[ok]
    return S


def events(data, params):
    k = float(params["k"])
    T = len(data.dates)
    N = len(data.instruments)
    S = session_score(data)
    fin = np.isfinite(S)
    hi = fin & (S >= k)
    lo = fin & (S <= -k)
    ev = hi | lo
    ev_side = np.where(hi, -1.0, np.where(lo, 1.0, 0.0))

    mask = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N))
    close = np.asarray(data.close, dtype=float)
    for name in CREDIT:
        j = data.col(name)
        ok = ev & np.isfinite(close[:, j]) & (close[:, j] > 0)
        if data.listed is not None:
            ok &= np.asarray(data.listed, dtype=bool)[:, j]
        if data.tradable is not None:
            ok &= np.asarray(data.tradable, dtype=bool)[:, j]
        if data.universe is not None:
            ok &= np.asarray(data.universe, dtype=bool)[:, j]
        mask[:, j] = ok
        side[:, j] = np.where(ok, ev_side, 0.0)
    return mask, side
