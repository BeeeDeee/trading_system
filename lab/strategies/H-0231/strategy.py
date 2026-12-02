"""H-0231: equity-to-FX rebalancing outside the month-end fix.

Weekly (after the last weekday of each calendar week), long the currency trust whose home equity
market (in local currency) lagged SPY most over the last L sessions, short the one that led most,
0.5 / -0.5, held 5 sessions; decisions whose 5-session hold touches the last 5 sessions of a calendar
month are skipped (book flat).
"""
import numpy as np

PARAMS = {"lookback_days": 21}

# (trust, country equity ETF); trusts sorted alphabetically for the tie-break
PAIRS = (
    ("FXA", "EWA"),
    ("FXB", "EWU"),
    ("FXC", "EWC"),
    ("FXE", "EZU"),
    ("FXF", "EWL"),
    ("FXY", "EWJ"),
)
US = "SPY"
HOLD = 5
MONTH_END_WINDOW = 5
MIN_ELIGIBLE = 5


def _day_numbers(d):
    return d.astype("datetime64[D]").astype(np.int64)


def _week_id(d):
    # 1970-01-01 is a Thursday; (days + 3) // 7 changes on Mondays
    return (_day_numbers(d) + 3) // 7


def _in_month_end_window(s):
    """True where business day s is among the last MONTH_END_WINDOW weekdays of its month."""
    nxt_month = (s.astype("datetime64[M]").astype(np.int64) + 1).astype("datetime64[M]").astype("datetime64[D]")
    return np.busday_count(s, nxt_month) <= MONTH_END_WINDOW


def calendar(dates):
    """Decision rows (last weekday of the calendar week) and which of them are skipped.

    Point-in-time: uses only the date of row t (weekday arithmetic, exchange holidays ignored).
    """
    d = dates.astype("datetime64[D]")
    nxt = np.busday_offset(d, 1, roll="forward")
    decision = _week_id(nxt) != _week_id(d)
    skip = np.zeros(len(d), dtype=bool)
    base = np.busday_offset(d, 0, roll="forward")
    for k in range(1, HOLD + 1):
        s = np.busday_offset(base, k, roll="forward")
        skip |= _in_month_end_window(s)
    return decision, skip


def _session_returns(data, j):
    return (1.0 + data.ret_co[:, j].astype(np.float64)) * (1.0 + data.ret_oc[:, j].astype(np.float64)) - 1.0


def gaps(data, L):
    """(T, 6) gap G_c = LOC_c - US_L over the last L sessions up to row t; NaN where ineligible."""
    T = len(data.dates)
    L = int(L)
    listed = np.asarray(data.listed, dtype=bool)
    jus = data.col(US)
    r_us = _session_returns(data, jus)
    G = np.full((T, len(PAIRS)), np.nan)
    if T <= L:
        return G
    # window rows t-L+1..t; a return at row t-L+1 needs a price at row t-L, so listing is required on t-L..t
    def full_window(ok):
        okc = np.concatenate([[0], np.cumsum(ok.astype(np.int64))])
        out = np.zeros(T, dtype=bool)
        t = np.arange(L, T)
        out[L:] = (okc[t + 1] - okc[t - L]) == (L + 1)
        return out

    def compound(x):
        out = np.full(T, np.nan)
        acc = np.ones(T - L + 1)
        for k in range(L):
            acc = acc * (1.0 + x[k:T - L + 1 + k])
        out[L - 1:] = acc - 1.0
        return out

    us_ok = full_window(listed[:, jus])
    us_L = compound(r_us)
    for i, (trust, etf) in enumerate(PAIRS):
        jt = data.col(trust)
        je = data.col(etf)
        r_t = _session_returns(data, jt)
        r_e = _session_returns(data, je)
        local = (1.0 + r_e) / (1.0 + r_t) - 1.0
        ok = full_window(listed[:, jt] & listed[:, je]) & us_ok
        loc = compound(local)
        g = loc - us_L
        ok &= np.isfinite(g)
        G[:, i] = np.where(ok, g, np.nan)
    return G


def select(G):
    """Per row: (long index, short index) into PAIRS, or (-1, -1) if fewer than MIN_ELIGIBLE eligible."""
    T, C = G.shape
    long_i = np.full(T, -1, dtype=np.int64)
    short_i = np.full(T, -1, dtype=np.int64)
    for t in range(T):
        g = G[t]
        elig = [c for c in range(C) if np.isfinite(g[c])]
        if len(elig) < MIN_ELIGIBLE:
            continue
        med = float(np.median(g[elig]))
        # lowest G; ties -> larger |G - median|, then alphabetical (PAIRS order)
        lo = min(elig, key=lambda c: (g[c], -abs(g[c] - med), c))
        rest = [c for c in elig if c != lo]
        hi = min(rest, key=lambda c: (-g[c], -abs(g[c] - med), c))
        long_i[t] = lo
        short_i[t] = hi
    return long_i, short_i


def target_weights(data, params):
    L = int(params["lookback_days"])
    T = len(data.dates)
    N = len(data.instruments)
    cols = np.array([data.col(trust) for trust, _ in PAIRS], dtype=np.int64)
    for _, etf in PAIRS:
        data.col(etf)  # fail loudly if a signal input is missing
    data.col(US)

    decision, skip = calendar(data.dates)
    G = gaps(data, L)
    long_i, short_i = select(G)
    active = decision & ~skip & (long_i >= 0)

    W = np.full((T, N), np.nan)
    rows = np.nonzero(decision)[0]
    W[rows] = 0.0
    act = np.nonzero(active)[0]
    W[act, cols[long_i[act]]] = 0.5
    W[act, cols[short_i[act]]] = -0.5
    # exit at the open HOLD sessions after entry, unless a new weekly decision replaces the book first
    dc = np.concatenate([[0], np.cumsum(decision.astype(np.int64))])
    ex = act + HOLD
    keep = ex < T
    act, ex = act[keep], ex[keep]
    # no decision row in act+1..act+HOLD
    ex = ex[(dc[ex + 1] - dc[act + 1]) == 0]
    W[ex] = 0.0
    return W
