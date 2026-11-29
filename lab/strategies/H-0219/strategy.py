"""H-0219: credit vs Treasury ETFs for 5 sessions after a VIX shock (market-neutral).

Rules (card signal.description):
  x(t) = ln VIX_usable(t) - ln VIX_usable(t - vix_window)   (VIX via framework alignment, next_morning clock)
  s(t) = sample std of x over rows t-251..t, needs >= 200 valid values
  z(t) = x(t) / s(t); z >= k_sigma -> side -1 (risk-off), z <= -k_sigma -> side +1 (risk-on)
  state(t) = side of the most recent trigger in t-4..t, else flat
  weights: +0.5*side equally over eligible credit ETFs, -0.5*side equally over eligible Treasury ETFs
  eligible(t): price on t and >= 21 sessions with a price before t
  rows emitted only when the target vector changes (no daily re-equalizing).
"""
import numpy as np

PARAMS = {"k_sigma": 1.5, "vix_window": 5}

CREDIT = ("HYG", "JNK", "LQD", "EMB", "BKLN", "VCIT")
TREASURY = ("SHY", "IEI", "IEF", "VGSH", "VGIT")
VIX_KEY = "fred_macro.VIXCLS"
STD_WINDOW = 252
STD_MIN_VALID = 200
HOLD_SESSIONS = 5          # t-4..t
MIN_PRICE_HISTORY = 21


def vix_change(vix, window):
    """x(t) = ln v(t) - ln v(t-window); NaN where either value is missing (missing VIX is skipped)."""
    v = np.asarray(vix, dtype=np.float64)
    T = v.shape[0]
    lv = np.full(T, np.nan)
    ok = np.isfinite(v) & (v > 0)
    lv[ok] = np.log(v[ok])
    x = np.full(T, np.nan)
    if window < T:
        x[window:] = lv[window:] - lv[:-window]
    return x


def trailing_std(x, window, min_valid):
    """Sample std (ddof=1) over rows t-window+1..t of the valid values; NaN if fewer than min_valid."""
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


def trigger_side(vix, k_sigma, window):
    """(T,) trigger side: -1 risk-off, +1 risk-on, 0 none."""
    x = vix_change(vix, window)
    s = trailing_std(x, STD_WINDOW, STD_MIN_VALID)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(np.isfinite(x) & np.isfinite(s) & (s > 0), x / s, np.nan)
    side = np.zeros(x.shape[0])
    side[np.isfinite(z) & (z >= k_sigma)] = -1.0
    side[np.isfinite(z) & (z <= -k_sigma)] = 1.0
    return side


def book_state(trig, hold=HOLD_SESSIONS):
    """Side of the most recent trigger within rows t-hold+1..t, else 0."""
    T = trig.shape[0]
    idx = np.where(trig != 0, np.arange(T), -1)
    last = np.maximum.accumulate(idx) if T else idx
    state = np.zeros(T)
    has = (last >= 0) & (np.arange(T) - last <= hold - 1)
    state[has] = trig[last[has]]
    return state


def eligibility(data):
    """(T, N) bool: price on t and at least 21 sessions with a price before t."""
    has_px = np.isfinite(np.asarray(data.close, dtype=np.float64))
    prior = np.cumsum(has_px, axis=0) - has_px
    elig = has_px & (prior >= MIN_PRICE_HISTORY)
    if data.universe is not None:
        elig = elig & np.asarray(data.universe, dtype=bool)
    return elig


def target_weights(data, params):
    k_sigma = float(params["k_sigma"])
    window = int(params["vix_window"])
    vix = np.asarray(data.series[VIX_KEY], dtype=np.float64)
    T = len(data.dates)
    N = len(data.instruments)
    ci = np.array([data.col(n) for n in CREDIT])
    ti = np.array([data.col(n) for n in TREASURY])

    state = book_state(trigger_side(vix, k_sigma, window))
    elig = eligibility(data)

    ec = elig[:, ci]
    et = elig[:, ti]
    nc = ec.sum(axis=1)
    nt = et.sum(axis=1)
    active = (state != 0) & (nc > 0) & (nt > 0)

    w = np.zeros((T, N))
    with np.errstate(divide="ignore", invalid="ignore"):
        wc = np.where(ec, (0.5 * state / np.maximum(nc, 1))[:, None], 0.0)
        wt = np.where(et, (-0.5 * state / np.maximum(nt, 1))[:, None], 0.0)
    w[:, ci] = np.where(active[:, None], wc, 0.0)
    w[:, ti] = np.where(active[:, None], wt, 0.0)

    # set weights only when the target changes (state or eligible set); otherwise keep (NaN row)
    out = np.full((T, N), np.nan)
    if T == 0:
        return out
    change = np.ones(T, dtype=bool)
    change[1:] = np.any(w[1:] != w[:-1], axis=1)
    out[change] = w[change]
    return out
