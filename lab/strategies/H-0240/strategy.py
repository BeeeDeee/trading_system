import numpy as np

PARAMS = {"drawdown_min": 0.4, "hold_days": 182}

LOOKBACK = 365        # days t-365 .. t-1 (card: one-year closing high)
SLOT_WEIGHT = 0.05    # fixed book-capacity choice of the card (not a parameter)
MAX_SLOTS = 16        # fixed book-capacity choice of the card (not a parameter)
QV_WINDOW = 30        # trailing 30-day quote volume for slot priority
CORE = "BTCUSDT"


def _rolling_max_prev(x, n):
    """m[t] = max(x[t-n .. t-1]) using a sparse table; valid only for t >= n."""
    T = x.shape[0]
    out = np.full(x.shape, -np.inf)
    if T <= n:
        return out
    # level k holds the max of x[t - 2^k + 1 .. t]
    lev = x.copy()
    span = 1
    while span * 2 <= n:
        nxt = lev.copy()
        nxt[span:] = np.maximum(lev[span:], lev[:-span])
        lev = nxt
        span *= 2
    # window [t-n, t-1] = [t-span, t-1] U [t-n, t-n+span-1]
    t = np.arange(n, T)
    out[n:] = np.maximum(lev[t - 1], lev[t - n + span - 1])
    return out


def reclaim_events(close, uni, drawdown_min, lookback=LOOKBACK):
    """(T, N) bool: coin j reclaims its one-year closing high after a deep drawdown on day t.

    (1) in the universe on t, closes on all of t-lookback .. t-1 and on t;
    (2) H = max close over t-lookback .. t-1, h = the last day in that window with close == H;
    (3) L = min close over h .. t-1 <= (1 - drawdown_min) * H;
    (4) close_t > H.
    Uses rows <= t only.
    """
    c = np.asarray(close, dtype=np.float64)
    T, N = c.shape
    ev = np.zeros((T, N), dtype=bool)
    if T <= lookback:
        return ev
    fin = np.isfinite(c)
    cnt = np.concatenate([np.zeros((1, N)), np.cumsum(fin, axis=0, dtype=np.float64)], axis=0)
    full = np.zeros((T, N), dtype=bool)
    full[lookback:] = (cnt[lookback:T] - cnt[0:T - lookback]) == lookback   # rows t-lookback .. t-1 all present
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


def trailing_quote_volume(qv, n=QV_WINDOW):
    """Sum of quote volume over rows t-n+1 .. t (missing days count as 0)."""
    q = np.where(np.isfinite(qv), qv, 0.0).astype(np.float64)
    cs = np.cumsum(q, axis=0)
    out = cs.copy()
    if q.shape[0] > n:
        out[n:] = cs[n:] - cs[:-n]
    return out


def build_book(ev, uni, close, qv30, days, core, hold_days):
    """Event-slot book on a core. Returns (T, N) weights, NaN on non-decision rows."""
    T, N = ev.shape
    W = np.full((T, N), np.nan)
    fin = np.isfinite(close)
    u = np.asarray(uni, dtype=bool)
    weekday = (days + 3) % 7               # 0 = Monday (1970-01-01 was a Thursday)
    held = {}                              # column -> event row
    prev_key = None
    for t in range(T):
        # exits: age reached, left the universe, or no close
        for j in sorted(held):
            if (not u[t, j]) or (not fin[t, j]) or (days[t] - days[held[j]] >= hold_days):
                del held[j]
        # entries: new events of coins not held, liquidity first
        free = MAX_SLOTS - len(held)
        if free > 0:
            new = [j for j in np.flatnonzero(ev[t]).tolist() if j != core and j not in held]
            if new:
                new.sort(key=lambda j: (-qv30[t, j], j))
                for j in new[:free]:
                    held[j] = t
        core_on = bool(u[t, core])
        key = (tuple(sorted(held)), core_on)
        if t == 0 or key != prev_key or weekday[t] == 0:
            row = np.zeros(N)
            for j in held:
                row[j] = SLOT_WEIGHT
            if core_on:
                row[core] = 1.0 - SLOT_WEIGHT * len(held)
            W[t] = row
        prev_key = key
    return W


def target_weights(data, params):
    uni = data.universe
    if uni is None:
        raise ValueError("H-0240 needs the point-in-time crypto_top_n universe")
    core = data.col(CORE)
    close = np.asarray(data.close, dtype=np.float64)
    qv = np.asarray(data.dollar_volume, dtype=np.float64)
    days = np.asarray(data.dates).astype(np.int64)      # datetime64[D] -> day number
    ev = reclaim_events(close, uni, float(params["drawdown_min"]))
    qv30 = trailing_quote_volume(qv)
    # NaN rows = no decision (keep positions); decision rows carry the full target vector
    return build_book(ev, uni, close, qv30, days, core, int(params["hold_days"]))
