"""H-0248: earnings-reaction drift in the low-turnover half of LIQ-500.

Cap-weighted core (refreshed on the first session of each month) plus a 0.03 tilt slot for hold_days sessions
after each positive, large, market-adjusted 8-K Item 2.02 release reaction of a member in the low-turnover half
(turnover rank of session t-1). Long-only, gross <= 1.
"""
import numpy as np
from lab.framework.api import period_starts

PARAMS = {"hold_days": 5, "z_threshold": 2.0}

SLOT = 0.03            # card: tilt per open slot
MAX_TILT = 0.30        # card: total tilt cap (more than 10 slots are scaled down)
TURN_WIN = 63          # card: median dollar volume over sessions t-62..t
VOL_WIN = 63           # card: sigma over sessions t-63..t-1
MIN_VALID = 40         # card: at least 40 valid values for sigma (also used for the dollar-volume median)
COL_CHUNK = 256


def _members(data):
    uni = data.universe
    if uni is None:
        raise ValueError("H-0248 needs the point-in-time LIQ-500 universe (data.universe is None)")
    return np.asarray(uni, dtype=bool)


def market_value(data):
    """mcap(i,t): sf1_arq_marketcap of the latest usable filing x cumulative total return since that filing
    became usable (return of the first usable session included). NaN when missing or non-positive."""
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
            cum_prev = np.vstack([np.ones((1, v.shape[1])), cum[:-1]])      # index level at close t-1
            prev = np.vstack([np.full((1, v.shape[1]), np.nan), v[:-1]])
            fin = np.isfinite(v)
            change = fin & ~(v == prev)                                       # first usable session of a value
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
    """Low-turnover mask over all columns for session s (members with a valid turnover, at or below the median)."""
    N = mem.shape[1]
    low = np.zeros(N, dtype=bool)
    cols = np.nonzero(mem[s])[0]
    if cols.size == 0:
        return low
    lo = max(0, s - TURN_WIN + 1)
    win = np.asarray(dv[lo:s + 1][:, cols], dtype=np.float64)
    win = np.where(np.isfinite(win), win, np.nan)
    k = np.isfinite(win).sum(axis=0)
    srt = np.sort(win, axis=0)                                                # NaN sorted last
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
    """All events of the card (both signs): rows, cols, z, sorted by (row, col).

    Event on session t for stock i: ea_reaction_day == 1, member on t and t-1, tradable on t, in the low-turnover
    half by the rank of t-1, sigma from >= 40 valid market-adjusted returns of t-63..t-1, |z| >= z_threshold."""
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


def _month_start_mask(dates):
    ps = np.asarray(period_starts(dates, "M"))
    T = len(dates)
    if ps.dtype == bool:
        return ps
    m = np.zeros(T, dtype=bool)
    m[ps.astype(np.int64)] = True
    return m


def target_weights(data, params):
    h = int(params["hold_days"])
    mem = _members(data)
    trad = np.asarray(data.tradable, dtype=bool)
    T, N = mem.shape
    mcap = market_value(data)
    rows, cols, z = release_events(data, params, mcap=mcap)
    pos = z > 0
    ev_by_row = {}
    for t, j in zip(rows[pos].tolist(), cols[pos].tolist()):
        ev_by_row.setdefault(t, []).append(j)

    month_start = _month_start_mask(data.dates)
    W = np.full((T, N), np.nan)
    core = None
    slots = {}                                   # column -> last target row of the tilt
    for t in range(T):
        changed = False
        if month_start[t]:                       # core refresh
            mc = mcap[t]
            ok = mem[t] & np.isfinite(mc) & (mc > 0)
            c = np.where(ok, mc, 0.0)
            tot = c.sum()
            core = c / tot if tot > 0 else np.zeros(N)
            changed = True
        if core is None:
            continue
        for j in sorted(slots):                  # slot exits: after hold_days sessions, left universe, not trading
            if t > slots[j] or not mem[t, j] or not trad[t, j]:
                del slots[j]
                changed = True
        gone = (core > 0) & ~mem[t]              # hold only members: drop a core name that left the universe,
        if gone.any():                           # the rest of the month's core is renormalized (fully invested)
            core = np.where(gone, 0.0, core)
            tot = core.sum()
            core = core / tot if tot > 0 else core
            changed = True
        for j in ev_by_row.get(t, ()):           # slot entries (no second slot, no extension)
            if j not in slots:
                slots[j] = t + h - 1
                changed = True
        if not changed:
            continue
        k = len(slots)
        per = SLOT if SLOT * k <= MAX_TILT else MAX_TILT / k
        tilt = per * k
        w = core * (1.0 - tilt)
        for j in slots:
            w[j] += per
        gross = w.sum()
        if gross > 1.0:
            w = w * ((1.0 - 1e-12) / gross)
        W[t] = w
    return W
