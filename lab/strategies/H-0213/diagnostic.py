"""H-0213 mechanism test: CEF beta-adjusted 5-session shortfall vs its asset-class ETF anchor, z <= -2.

Same event code as strategy.py (copied): eligible fund, z <= -z_entry, no event of the fund in the
previous hold_days sessions (entries only). Side +1. The 40 % book cap is not applied (it is a book rule).
"""
import numpy as np

PARAMS = {"hold_days": 5, "lookback_days": 5, "z_entry": 2.0}

BETA_WINDOW = 252
BETA_GAP = 5
MIN_PAIRS = 200
MIN_HISTORY = 252
DV_WINDOW = 63
MIN_DV = 0.5e6

CLASSES = (
    ("SPY", ("ADX", "GAM", "TY", "USA", "GDV", "ETY", "EOS")),
    ("MUB", ("NEA", "NAD", "NVG", "NZF", "VKQ", "BFK", "PML", "EIM", "MYI", "NUV")),
    ("HYG", ("HYT", "DHY", "PHK", "HIX", "EHI", "DSU")),
    ("BKLN", ("EFT", "EFR", "BGT", "JFR", "VVR")),
    ("PFF", ("JPC", "FFC", "HPI", "PDT")),
    ("EMB", ("EMD", "MSD")),
)


def _fund_pairs(data):
    fcols, acols = [], []
    for anchor, funds in CLASSES:
        a = data.col(anchor)
        for f in funds:
            fcols.append(data.col(f))
            acols.append(a)
    return np.array(fcols, dtype=int), np.array(acols, dtype=int)


def _window_sum(x, end_lag, length):
    T = x.shape[0]
    cs = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, axis=0)], axis=0)
    t = np.arange(T)
    hi = np.clip(t - end_lag + 1, 0, T)
    lo = np.clip(t - end_lag - length + 1, 0, T)
    return cs[hi] - cs[lo]


def _rolling_median(x, n):
    T, K = x.shape
    out = np.empty((T, K))
    pad = np.zeros(n - 1)
    for k in range(K):
        col = np.concatenate([pad, x[:, k]])
        win = np.lib.stride_tricks.sliding_window_view(col, n)
        out[:, k] = np.median(win, axis=1)
    return out


def _signal(data, params):
    L = int(params["lookback_days"])
    H = int(params["hold_days"])
    z_entry = float(params["z_entry"])
    fcols, acols = _fund_pairs(data)

    close = np.asarray(data.close, dtype=float)
    price = np.isfinite(close)
    r = (1.0 + np.asarray(data.ret_co, dtype=float)) * (1.0 + np.asarray(data.ret_oc, dtype=float)) - 1.0
    r = np.where(np.isfinite(r), r, 0.0)

    age = np.cumsum(np.maximum.accumulate(price, axis=0), axis=0)
    dv = np.asarray(data.dollar_volume, dtype=float)
    dv = np.where(np.isfinite(dv), dv, 0.0)
    med_dv = _rolling_median(dv, DV_WINDOW)

    pf, pa = price[:, fcols], price[:, acols]
    prev_pf = np.vstack([np.zeros((1, len(fcols)), bool), pf[:-1]])
    prev_pa = np.vstack([np.zeros((1, len(acols)), bool), pa[:-1]])
    valid = pf & pa & prev_pf & prev_pa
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

    events = np.zeros_like(cand)
    for k in range(cand.shape[1]):
        last = -10 ** 9
        for t in np.flatnonzero(cand[:, k]):
            if t - last > H:
                events[t, k] = True
                last = t
    return events, fcols


def events(data, params):
    ev, fcols = _signal(data, params)
    T, N = len(data.dates), len(data.instruments)
    mask = np.zeros((T, N), dtype=bool)
    mask[:, fcols] = ev
    mask &= np.asarray(data.tradable, dtype=bool)
    if data.universe is not None:
        mask &= np.asarray(data.universe, dtype=bool)
    return mask, None
