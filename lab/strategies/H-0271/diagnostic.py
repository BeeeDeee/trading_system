import numpy as np

# H-0271 mechanism event: a CFTC release session whose freshly computed state is HIGH (IEF, TLT side -1)
# or LOW (IEF, TLT side +1). Same state code as strategy.py (copied).

DS = "cftc_cot_legacy_1d"
REF = "088691"
MARKETS = ("088691", "084691", "067651", "023651", "111659", "002602",
           "001602", "005602", "085692", "076651", "075651", "080732")
MIN_MARKETS = 8
TOL_DAYS = 10.0
MIN_HIST_FRAC = 0.75


def _changes(a):
    a = np.asarray(a, dtype=np.float64)
    prev = np.concatenate([np.array([np.nan]), a[:-1]])
    return np.isfinite(a) & ~(prev == a)


def _growth_per_report(A, O, growth_weeks):
    n = len(A)
    g = np.full(n, np.nan)
    lag = 7.0 * growth_weeks
    for k in range(1, n):
        ok_k = np.isfinite(O[k]) and O[k] > 0 and np.isfinite(A[k])
        if not ok_k:
            continue
        target = A[k] - lag
        prev = A[:k]
        p = int(np.searchsorted(prev, target))
        best = -1
        bestd = np.inf
        for c in (p - 1, p):
            if 0 <= c < k and np.isfinite(prev[c]) and prev[c] < A[k]:
                d = abs(prev[c] - target)
                if d < bestd:
                    bestd = d
                    best = c
        if best >= 0 and bestd <= TOL_DAYS and np.isfinite(O[best]) and O[best] > 0:
            g[k] = np.log(O[k]) - np.log(O[best])
    return g


def _release_states(data, params):
    gw = int(params["growth_weeks"])
    hw = int(params["history_weeks"])
    ser = data.series
    asof = {}
    oi = {}
    for m in MARKETS:
        ka = DS + "." + m + ".asof_date"
        if ka in ser:
            asof[m] = np.asarray(ser[ka], dtype=np.float64)
        oi[m] = np.asarray(ser[DS + "." + m + ".open_interest"], dtype=np.float64)
    if not asof:
        raise KeyError("no asof_date key of the 12 CFTC commodity markets in data.series")

    if REF in asof:
        ref = asof[REF]
        rel = _changes(ref)
    else:
        present = [asof[m] for m in MARKETS if m in asof]
        ref = np.fmax.reduce(np.vstack(present), axis=0)
        rel = np.zeros(len(ref), dtype=bool)
        for a in present:
            rel |= _changes(a)
    rel_rows = np.flatnonzero(rel)
    R = len(rel_rows)

    g = np.full((R, len(MARKETS)), np.nan)
    for j, m in enumerate(MARKETS):
        if m not in asof:
            continue
        a = asof[m]
        ch = _changes(a)
        rep_rows = np.flatnonzero(ch)
        if len(rep_rows) == 0 or R == 0:
            continue
        gk = _growth_per_report(a[rep_rows], oi[m][rep_rows], gw)
        kidx = np.cumsum(ch) - 1
        k = kidx[rel_rows]
        same = (k >= 0) & (a[rel_rows] == ref[rel_rows])
        vals = np.full(R, np.nan)
        vals[same] = gk[k[same]]
        g[:, j] = vals

    cnt = np.isfinite(g).sum(axis=1)
    G = np.full(R, np.nan)
    ok = cnt >= MIN_MARKETS
    if ok.any():
        G[ok] = np.nanmedian(g[ok], axis=1)

    state = np.full(R, np.nan)
    need = MIN_HIST_FRAC * hw
    for i in range(R):
        if not np.isfinite(G[i]):
            continue
        hist = G[max(0, i - hw):i]
        v = hist[np.isfinite(hist)]
        if len(v) < need or len(v) == 0:
            continue
        q1, q2 = np.quantile(v, [1.0 / 3.0, 2.0 / 3.0])
        if G[i] > q2:
            state[i] = 1.0
        elif G[i] < q1:
            state[i] = -1.0
        else:
            state[i] = 0.0
    return rel_rows, state, G


def events(data, params):
    T = len(data.dates)
    N = len(data.instruments)
    cols = [data.col("IEF"), data.col("TLT")]
    rel_rows, state, _ = _release_states(data, params)
    mask = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N), dtype=np.float64)
    tradable = np.asarray(data.tradable, dtype=bool)
    uni = data.universe
    for i, r in enumerate(rel_rows):
        s = state[i]
        if not np.isfinite(s) or s == 0.0:
            continue
        sd = -1.0 if s == 1.0 else 1.0               # HIGH -> duration lags (-1); LOW -> leads (+1)
        for c in cols:
            if not tradable[r, c]:
                continue
            if uni is not None and not bool(uni[r, c]):
                continue
            mask[r, c] = True
            side[r, c] = sd
    return mask, side
