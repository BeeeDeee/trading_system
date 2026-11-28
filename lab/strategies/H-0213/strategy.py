"""H-0213: closed-end fund catch-up as a 10 % tilt on a 60/40 SPY/IEF core.

Decision after the close of row t (rows 0..t only), executed by the engine at the open of t+1.
"""
import numpy as np
from lab.framework.api import period_starts

PARAMS = {"hold_days": 5, "lookback_days": 5, "z_entry": 2.0}

# fixed constants of the card (not grid parameters)
CORE_SPY, CORE_IEF = "SPY", "IEF"
SPY_SHARE = 0.60            # core mix 60/40 of (1 - total CEF weight)
SLOT = 0.10                 # 10 % of NAV per event
CEF_CAP = 0.40              # total CEF weight cap
BETA_WINDOW = 252           # sessions t-256 .. t-5
BETA_GAP = 5
MIN_PAIRS = 200
MIN_HISTORY = 252           # sessions of price history for fund and anchor
DV_WINDOW = 63
MIN_DV = 0.5e6              # USD, 63-session median dollar volume

# fund classes -> fixed anchor ETF
CLASSES = (
    ("SPY", ("ADX", "GAM", "TY", "USA", "GDV", "ETY", "EOS")),
    ("MUB", ("NEA", "NAD", "NVG", "NZF", "VKQ", "BFK", "PML", "EIM", "MYI", "NUV")),
    ("HYG", ("HYT", "DHY", "PHK", "HIX", "EHI", "DSU")),
    ("BKLN", ("EFT", "EFR", "BGT", "JFR", "VVR")),
    ("PFF", ("JPC", "FFC", "HPI", "PDT")),
    ("EMB", ("EMD", "MSD")),
)


def fund_pairs(data):
    """Column indices of the funds and of their anchors (raises if an instrument is missing)."""
    fcols, acols = [], []
    for anchor, funds in CLASSES:
        a = data.col(anchor)
        for f in funds:
            fcols.append(data.col(f))
            acols.append(a)
    return np.array(fcols, dtype=int), np.array(acols, dtype=int)


def _window_sum(x, end_lag, length):
    """Sum of x over rows t-end_lag-length+1 .. t-end_lag (clipped at row 0), for every row t."""
    T = x.shape[0]
    cs = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, axis=0)], axis=0)
    t = np.arange(T)
    hi = np.clip(t - end_lag + 1, 0, T)
    lo = np.clip(t - end_lag - length + 1, 0, T)
    return cs[hi] - cs[lo]


def _rolling_median(x, n):
    """Trailing median over rows t-n+1..t (front padded with 0, i.e. no volume before the data)."""
    T, K = x.shape
    out = np.empty((T, K))
    pad = np.zeros(n - 1)
    for k in range(K):
        col = np.concatenate([pad, x[:, k]])
        win = np.lib.stride_tricks.sliding_window_view(col, n)
        out[:, k] = np.median(win, axis=1)
    return out


def signal(data, params):
    """Returns (z, events, fcols): shortfall z (T, F), entry events (T, F) bool, fund columns (F,)."""
    L = int(params["lookback_days"])
    H = int(params["hold_days"])
    z_entry = float(params["z_entry"])
    fcols, acols = fund_pairs(data)
    T = len(data.dates)

    close = np.asarray(data.close, dtype=float)
    price = np.isfinite(close)                                    # a price on row t
    r = (1.0 + np.asarray(data.ret_co, dtype=float)) * (1.0 + np.asarray(data.ret_oc, dtype=float)) - 1.0
    r = np.where(np.isfinite(r), r, 0.0)                           # close-to-close total return, 0 w/o trading

    # sessions of history since the first price (inclusive of t)
    age = np.cumsum(np.maximum.accumulate(price, axis=0), axis=0)
    dv = np.asarray(data.dollar_volume, dtype=float)
    dv = np.where(np.isfinite(dv), dv, 0.0)                        # a session without a price traded nothing
    med_dv = _rolling_median(dv, DV_WINDOW)

    pf, pa = price[:, fcols], price[:, acols]
    prev_pf = np.vstack([np.zeros((1, len(fcols)), bool), pf[:-1]])
    prev_pa = np.vstack([np.zeros((1, len(acols)), bool), pa[:-1]])
    valid = pf & pa & prev_pf & prev_pa                            # a clean one-session pair
    rf, ra = r[:, fcols], r[:, acols]
    x = np.where(valid, ra, 0.0)
    y = np.where(valid, rf, 0.0)

    def ws(v):
        return _window_sum(v, BETA_GAP, BETA_WINDOW)

    n = ws(valid.astype(float))
    sx, sy, sxx, sxy, syy = ws(x), ws(y), ws(x * x), ws(x * y), ws(y * y)
    with np.errstate(divide="ignore", invalid="ignore"):
        cxx = sxx - sx * sx / n
        cxy = sxy - sx * sy / n
        cyy = syy - sy * sy / n
        beta = cxy / cxx
        var_e = (cyy - 2.0 * beta * cxy + beta * beta * cxx) / (n - 1.0)
        sigma = np.sqrt(np.maximum(var_e, 0.0))
        short = _window_sum(rf, 0, L) - beta * _window_sum(ra, 0, L)
        z = short / (sigma * np.sqrt(L))

    eligible = (pf & pa
                & (age[:, fcols] >= MIN_HISTORY) & (age[:, acols] >= MIN_HISTORY)
                & (med_dv[:, fcols] >= MIN_DV) & (med_dv[:, acols] >= MIN_DV)
                & (n >= MIN_PAIRS) & (cxx > 0) & (sigma > 0) & np.isfinite(z))
    if data.universe is not None:
        eligible &= np.asarray(data.universe, dtype=bool)[:, fcols]
    cand = eligible & (z <= -z_entry)

    # entries only: no event of the same fund in the previous H sessions
    events = np.zeros_like(cand)
    for k in range(cand.shape[1]):
        last = -10 ** 9
        for t in np.flatnonzero(cand[:, k]):
            if t - last > H:
                events[t, k] = True
                last = t
    return z, events, fcols


def target_weights(data, params):
    H = int(params["hold_days"])
    z, events, fcols = signal(data, params)
    T, N = len(data.dates), len(data.instruments)
    spy, ief = data.col(CORE_SPY), data.col(CORE_IEF)
    price_f = np.isfinite(np.asarray(data.close, dtype=float))[:, fcols]
    max_slots = int(round(CEF_CAP / SLOT))

    month_start = np.zeros(T, dtype=bool)
    month_start[period_starts(data.dates, "M")] = True

    W = np.full((T, N), np.nan)
    active = {}                                   # fund index -> entry row
    for t in range(T):
        changed = False
        for k in list(active):
            # sold at the open of t0+1+H (row t0+H targets 0); a held fund without a price is closed
            if t - active[k] >= H or not price_f[t, k]:
                del active[k]
                changed = True
        ev = np.flatnonzero(events[t])
        free = max_slots - len(active)
        if ev.size and free > 0:
            order = ev[np.argsort(z[t, ev], kind="stable")]    # most negative z first
            for k in order[:free]:
                active[int(k)] = t
                changed = True
        if changed or month_start[t] or t == 0:
            row = np.zeros(N)
            for k in active:
                row[fcols[k]] = SLOT
            rest = 1.0 - SLOT * len(active)
            row[spy] = SPY_SHARE * rest
            row[ief] = rest - row[spy]
            W[t] = row
    return W
