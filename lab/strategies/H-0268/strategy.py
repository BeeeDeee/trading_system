"""H-0268: post-US-macro-release BTC-residual drift in the top-20 Binance perps.

After the close of a release-visible day t (a CPI / Employment Situation / FOMC countdown in
macro_release_calendar_1d resets from 1 to > 1), rank eligible coins (PIT top 20, ex BTC) by the
standardized BTC-residual return over the two UTC days ending at t's close; long the top_k, short
the bottom top_k (0.5 / 0.5), held from the open of t+1 to the open of t+1+hold_days. Live
cohorts share the book equally.
"""
import numpy as np
from lab.framework.api import total_return_index

PARAMS = {"hold_days": 5, "top_k": 4}

BTC = "BTCUSDT.P"
CAL_KEYS = (
    "macro_release_calendar_1d.next_cpi_sessions",
    "macro_release_calendar_1d.next_empsit_sessions",
    "macro_release_calendar_1d.next_fomc_sessions",
)
UNIVERSE_N = 20          # card universe: crypto_top_n, n = 20
VOLUME_WINDOW = 30       # fallback universe: trailing 30-day quote volume
MIN_BARS = 60            # fallback universe: at least 60 daily bars
BETA_WINDOW = 60         # 60 daily returns ending at t-2
REACTION_DAYS = 2        # close(t-2) -> close(t)


def release_days(countdowns):
    """countdowns: list of (T,) arrays. Row t is an event if for some key x[t-1] == 1 and x[t] > 1.
    NaN on t-1 or t means no event for that key."""
    T = len(countdowns[0])
    evt = np.zeros(T, dtype=bool)
    if T < 2:
        return evt
    for x in countdowns:
        x = np.asarray(x, dtype=float)
        prev = x[:-1]
        cur = x[1:]
        ok = np.isfinite(prev) & np.isfinite(cur)
        hit = np.zeros(T - 1, dtype=bool)
        hit[ok] = (prev[ok] == 1.0) & (cur[ok] > 1.0)
        evt[1:] |= hit
    return evt


def fallback_universe(close, dollar_volume, listed, n=UNIVERSE_N, window=VOLUME_WINDOW, min_bars=MIN_BARS):
    """Top n by trailing `window`-day quote volume (shorter at the start of a view) among perps with
    at least `min_bars` daily bars up to row t, a price on t and listed on t. Rows <= t only."""
    close = np.asarray(close, dtype=float)
    T, N = close.shape
    has_bar = np.isfinite(close)
    bars = np.cumsum(has_bar, axis=0)
    dv = np.where(np.isfinite(dollar_volume), dollar_volume, 0.0).astype(float)
    cs = np.cumsum(dv, axis=0)
    vol = cs.copy()
    if T > window:
        vol[window:] = cs[window:] - cs[:-window]
    elig = (bars >= min_bars) & has_bar & np.asarray(listed, dtype=bool)
    score = np.where(elig, vol, -np.inf)
    order = np.argsort(-score, axis=1, kind="stable")
    uni = np.zeros((T, N), dtype=bool)
    rows = np.arange(T)[:, None]
    top = order[:, :min(n, N)]
    uni[rows, top] = True
    return uni & elig


def get_universe(data):
    if data.universe is not None:
        return np.asarray(data.universe, dtype=bool)
    return fallback_universe(data.close, data.dollar_volume, data.listed)


def daily_returns(tri, close):
    """Close-to-close total returns; NaN where the close on t or t-1 is missing."""
    T, N = tri.shape
    r = np.full((T, N), np.nan)
    if T < 2:
        return r
    ok = np.isfinite(close[1:]) & np.isfinite(close[:-1]) & np.isfinite(tri[1:]) & np.isfinite(tri[:-1])
    with np.errstate(divide="ignore", invalid="ignore"):
        rr = tri[1:] / tri[:-1] - 1.0
    r[1:] = np.where(ok, rr, np.nan)
    return r


def cohort_zscores(t, r, tri, close, uni_row, btc):
    """z_j for every eligible coin at event row t (NaN where not eligible). Uses rows <= t only."""
    T, N = r.shape
    z = np.full(N, np.nan)
    lo = t - REACTION_DAYS - BETA_WINDOW + 1      # first return row of the beta window
    hi = t - REACTION_DAYS                        # last return row (t-2)
    if lo < 1 or hi < 0:
        return z
    x = r[lo:hi + 1, btc]
    if not np.all(np.isfinite(x)):
        return z
    t0 = t - REACTION_DAYS
    if not (np.isfinite(close[t, btc]) and np.isfinite(close[t0, btc])):
        return z
    R_btc = tri[t, btc] / tri[t0, btc] - 1.0
    cand = uni_row.copy()
    cand[btc] = False
    cand &= np.isfinite(close[t]) & np.isfinite(close[t0])
    Y = r[lo:hi + 1]
    cand &= np.all(np.isfinite(Y), axis=0)
    idx = np.flatnonzero(cand)
    if idx.size == 0:
        return z
    Y = Y[:, idx]
    xd = x - x.mean()
    sxx = float(np.sum(xd * xd))
    if not sxx > 0.0:
        return z
    yd = Y - Y.mean(axis=0)
    beta = (xd @ yd) / sxx
    resid = Y - beta[None, :] * x[:, None]
    s = np.std(resid, axis=0, ddof=1)
    R = tri[t, idx] / tri[t0, idx] - 1.0
    e = R - beta * R_btc
    with np.errstate(divide="ignore", invalid="ignore"):
        zz = e / (s * np.sqrt(float(REACTION_DAYS)))
    good = np.isfinite(zz) & (s > 0.0)
    z[idx[good]] = zz[good]
    return z


def cohorts(data, params):
    """List of (t, long_cols, short_cols), one per release-visible day with enough eligible coins."""
    top_k = int(params["top_k"])
    btc = data.col(BTC)
    evt = release_days([data.series[k] for k in CAL_KEYS])
    uni = get_universe(data)
    close = np.asarray(data.close, dtype=float)
    tri = np.asarray(total_return_index(data), dtype=float)
    r = daily_returns(tri, close)
    out = []
    for t in np.flatnonzero(evt):
        z = cohort_zscores(int(t), r, tri, close, uni[t], btc)
        el = np.flatnonzero(np.isfinite(z))
        if el.size < 2 * top_k + 3:
            continue
        order = el[np.argsort(z[el], kind="stable")]
        out.append((int(t), order[-top_k:], order[:top_k]))
    return out


def build_book(cohort_list, alive_ok, hold_days, top_k):
    """Sum of live cohorts, each scaled by 1 / (number of live cohorts on the row).
    A cohort formed after the close of t holds on decision rows t .. t+hold_days-1 (entered at the
    open of t+1, closed at the open of t+1+hold_days). A coin is dropped from its cohort from the first
    row on which alive_ok is False (left the universe / stopped trading) and not replaced."""
    T, N = alive_ok.shape
    w = np.zeros((T, N))
    live = np.zeros(T)
    leg = 0.5 / top_k
    for t, longs, shorts in cohort_list:
        end = min(t + hold_days, T)
        if end <= t:
            continue
        live[t:end] += 1.0
        for cols, sgn in ((longs, 1.0), (shorts, -1.0)):
            for j in cols:
                alive = np.cumprod(alive_ok[t:end, j].astype(int)).astype(bool)
                w[t:end, j] += sgn * leg * alive
    m = np.where(live > 0, live, 1.0)
    return w / m[:, None]


def target_weights(data, params):
    hold_days = int(params["hold_days"])
    top_k = int(params["top_k"])
    cl = cohorts(data, params)
    uni = get_universe(data)
    alive_ok = uni & np.asarray(data.listed, dtype=bool) & np.isfinite(np.asarray(data.close, dtype=float))
    return build_book(cl, alive_ok, hold_days, top_k)
