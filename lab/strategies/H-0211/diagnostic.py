"""H-0211 mechanism test: at decision row d, session d-1 was a CPI / payrolls / FOMC day with
|z| >= z_threshold of the 2-year yield change (DGS2 of d-1 first known at d). Every eligible EM country
ETF (listed, tradable, >= 252 sessions of history) is marked with side -sign(dy). DM ETFs are never marked.
Same event code as strategy.py (copied, this is a separate file)."""
import numpy as np

EM = ("EWZ", "EWW", "EWT", "EWY", "EZA", "EWM", "FXI", "ECH", "TUR", "THD", "EIDO", "INDA")

DGS2_KEY = "fred_macro.DGS2"
CAL_KEY = "macro_release_calendar_1d.next_release_sessions"

VOL_WINDOW = 252
MIN_CHANGES = 200
MIN_HISTORY = 252


def _shock_z(x):
    x = np.asarray(x, dtype=np.float64)
    T = x.shape[0]
    valid = np.isfinite(x)
    idx = np.where(valid, np.arange(T), -1)
    last = np.maximum.accumulate(idx) if T else idx
    prev = np.full(T, -1, dtype=np.int64)
    if T > 1:
        prev[1:] = last[:-1]
    dy = np.full(T, np.nan)
    ok = valid & (prev >= 0)
    dy[ok] = x[ok] - x[prev[ok]]

    sigma = np.full(T, np.nan)
    if T > VOL_WINDOW:
        win = np.lib.stride_tricks.sliding_window_view(dy[:-1], VOL_WINDOW)
        fin = np.isfinite(win)
        cnt = np.sum(fin, axis=1)
        v = np.where(fin, win, 0.0)
        safe = np.maximum(cnt, 2)
        m = np.sum(v, axis=1) / safe
        var = np.sum(np.where(fin, (win - m[:, None]) ** 2, 0.0), axis=1) / (safe - 1)
        sigma[VOL_WINDOW:] = np.where(cnt >= MIN_CHANGES, np.sqrt(var), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(np.isfinite(sigma) & (sigma > 0), dy / sigma, np.nan)
    return dy, z


def events(data, params):
    thr = float(params["z_threshold"])
    x = np.asarray(data.series[DGS2_KEY], dtype=np.float64)
    nrs = np.asarray(data.series[CAL_KEY], dtype=np.float64)
    T = len(data.dates)
    N = len(data.instruments)
    em_cols = np.array([data.col(n) for n in EM], dtype=np.int64)

    dy, z = _shock_z(x)
    rel_at_decision = np.zeros(T, dtype=bool)
    if T > 2:
        rel_at_decision[2:] = nrs[:-2] == 1
    with np.errstate(invalid="ignore"):
        big = np.isfinite(z) & (np.abs(z) >= thr)
    ev = rel_at_decision & big
    s = np.where(ev, -np.sign(dy), 0.0)
    ev = ev & (s != 0)

    listed = np.asarray(data.listed, dtype=bool)
    tradable = np.asarray(data.tradable, dtype=bool)
    hist = np.cumsum(listed, axis=0)
    elig = listed & tradable & (hist >= MIN_HISTORY)
    if data.universe is not None:
        elig = elig & np.asarray(data.universe, dtype=bool)

    is_em = np.zeros(N, dtype=bool)
    is_em[em_cols] = True
    mask = ev[:, None] & elig & is_em[None, :]
    side = np.where(mask, s[:, None], 1.0)
    return mask, side
