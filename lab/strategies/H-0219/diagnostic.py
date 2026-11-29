"""H-0219 mechanism_test events: episode starts of VIX shocks, marked on eligible credit ETFs.

Event on session t: z(t) >= k_sigma (risk-off, side -1) or z(t) <= -k_sigma (risk-on, side +1), with no trigger
of the same side in sessions t-5..t-1. Every eligible credit ETF (also in the universe and tradable) is marked.
Treasury ETFs are never marked (they are the peers). Trigger code is a copy of strategy.py.
"""
import numpy as np

CREDIT = ("HYG", "JNK", "LQD", "EMB", "BKLN", "VCIT")
VIX_KEY = "fred_macro.VIXCLS"
STD_WINDOW = 252
STD_MIN_VALID = 200
LOOKBACK_SAME_SIDE = 5     # t-5..t-1
MIN_PRICE_HISTORY = 21


def _vix_change(vix, window):
    v = np.asarray(vix, dtype=np.float64)
    T = v.shape[0]
    lv = np.full(T, np.nan)
    ok = np.isfinite(v) & (v > 0)
    lv[ok] = np.log(v[ok])
    x = np.full(T, np.nan)
    if window < T:
        x[window:] = lv[window:] - lv[:-window]
    return x


def _trailing_std(x, window, min_valid):
    T = x.shape[0]
    ok = np.isfinite(x)
    xv = np.where(ok, x, 0.0)
    c1 = np.concatenate([[0.0], np.cumsum(xv)])
    c2 = np.concatenate([[0.0], np.cumsum(xv * xv)])
    cn = np.concatenate([[0], np.cumsum(ok.astype(np.int64))])
    hi = np.arange(1, T + 1)
    lo = np.maximum(hi - window, 0)
    n = (cn[hi] - cn[lo]).astype(np.float64)
    s1 = c1[hi] - c1[lo]
    s2 = c2[hi] - c2[lo]
    out = np.full(T, np.nan)
    good = n >= max(min_valid, 2)
    mean = np.where(good, s1 / np.maximum(n, 1.0), 0.0)
    var = np.where(good, (s2 - n * mean * mean) / np.maximum(n - 1.0, 1.0), np.nan)
    var = np.where(good, np.maximum(var, 0.0), np.nan)
    out[good] = np.sqrt(var[good])
    return out


def _trigger_side(vix, k_sigma, window):
    x = _vix_change(vix, window)
    s = _trailing_std(x, STD_WINDOW, STD_MIN_VALID)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(np.isfinite(x) & np.isfinite(s) & (s > 0), x / s, np.nan)
    side = np.zeros(x.shape[0])
    side[np.isfinite(z) & (z >= k_sigma)] = -1.0
    side[np.isfinite(z) & (z <= -k_sigma)] = 1.0
    return side


def _recent_same_side(trig, side_value, lookback):
    """bool (T,): a trigger of side_value occurred in rows t-lookback..t-1."""
    T = trig.shape[0]
    hit = (trig == side_value).astype(np.int64)
    c = np.concatenate([[0], np.cumsum(hit)])
    hi = np.arange(T)                      # rows < t
    lo = np.maximum(hi - lookback, 0)
    return (c[hi] - c[lo]) > 0


def episode_starts(trig):
    """(T,) side of the episode start on t (0 if none)."""
    start = np.zeros(trig.shape[0])
    for s in (-1.0, 1.0):
        m = (trig == s) & ~_recent_same_side(trig, s, LOOKBACK_SAME_SIDE)
        start[m] = s
    return start


def events(data, params):
    k_sigma = float(params["k_sigma"])
    window = int(params["vix_window"])
    vix = np.asarray(data.series[VIX_KEY], dtype=np.float64)
    T = len(data.dates)
    N = len(data.instruments)
    ci = np.array([data.col(n) for n in CREDIT])

    start = episode_starts(_trigger_side(vix, k_sigma, window))

    has_px = np.isfinite(np.asarray(data.close, dtype=np.float64))
    prior = np.cumsum(has_px, axis=0) - has_px
    elig = has_px & (prior >= MIN_PRICE_HISTORY) & np.asarray(data.tradable, dtype=bool)
    if data.universe is not None:
        elig = elig & np.asarray(data.universe, dtype=bool)

    mask = np.zeros((T, N), dtype=bool)
    side = np.ones((T, N), dtype=float)     # unmarked cells: +1 placeholder (ignored where mask is False)
    ev = start != 0
    mask[:, ci] = ev[:, None] & elig[:, ci]
    side[:, ci] = np.where(mask[:, ci], start[:, None], 1.0)
    return mask, side
