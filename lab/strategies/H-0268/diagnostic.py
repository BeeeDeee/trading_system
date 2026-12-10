"""H-0268 mechanism_test events: cohort formation after a release-visible day.

Same pipeline as strategy.py (copied): long-leg entrants side +1, short-leg entrants side -1,
marked on the formation row t, only where the coin is a universe member and tradable on t.
"""
import numpy as np
from lab.framework.api import total_return_index

BTC = "BTCUSDT.P"
CAL_KEYS = (
    "macro_release_calendar_1d.next_cpi_sessions",
    "macro_release_calendar_1d.next_empsit_sessions",
    "macro_release_calendar_1d.next_fomc_sessions",
)
UNIVERSE_N = 20
VOLUME_WINDOW = 30
MIN_BARS = 60
BETA_WINDOW = 60
REACTION_DAYS = 2


def _release_days(countdowns):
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


def _fallback_universe(close, dollar_volume, listed, n=UNIVERSE_N, window=VOLUME_WINDOW, min_bars=MIN_BARS):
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


def _get_universe(data):
    if data.universe is not None:
        return np.asarray(data.universe, dtype=bool)
    return _fallback_universe(data.close, data.dollar_volume, data.listed)


def _daily_returns(tri, close):
    T, N = tri.shape
    r = np.full((T, N), np.nan)
    if T < 2:
        return r
    ok = np.isfinite(close[1:]) & np.isfinite(close[:-1]) & np.isfinite(tri[1:]) & np.isfinite(tri[:-1])
    with np.errstate(divide="ignore", invalid="ignore"):
        rr = tri[1:] / tri[:-1] - 1.0
    r[1:] = np.where(ok, rr, np.nan)
    return r


def _cohort_zscores(t, r, tri, close, uni_row, btc):
    T, N = r.shape
    z = np.full(N, np.nan)
    lo = t - REACTION_DAYS - BETA_WINDOW + 1
    hi = t - REACTION_DAYS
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


def events(data, params):
    top_k = int(params["top_k"])
    btc = data.col(BTC)
    evt = _release_days([data.series[k] for k in CAL_KEYS])
    uni = _get_universe(data)
    close = np.asarray(data.close, dtype=float)
    tri = np.asarray(total_return_index(data), dtype=float)
    r = _daily_returns(tri, close)
    T, N = close.shape
    mask = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N))
    tradable = np.asarray(data.tradable, dtype=bool)
    for t in np.flatnonzero(evt):
        t = int(t)
        z = _cohort_zscores(t, r, tri, close, uni[t], btc)
        el = np.flatnonzero(np.isfinite(z))
        if el.size < 2 * top_k + 3:
            continue
        order = el[np.argsort(z[el], kind="stable")]
        side[t, order[-top_k:]] = 1.0
        side[t, order[:top_k]] = -1.0
        mask[t, order[-top_k:]] = True
        mask[t, order[:top_k]] = True
    mask &= uni & tradable
    side = np.where(mask, side, 0.0)
    return mask, side
