"""H-0217: after a Treasury (IEF) loss week, short muni ETFs vs IEI/IEF for 5 sessions, market-neutral.

Rules of the card and their implementation:
(1) r_t = IEF close-to-close total return (1+ret_co)(1+ret_oc)-1, valid only when IEF has a price at t and t-1.
    R_t = compounded r over sessions t-w+1..t (all w returns valid, else no signal).
    sigma_t = sample std (ddof=1) of r over the 252 sessions ending at t-w, >= 200 valid returns, else no signal.
    z_t = R_t / (sigma_t * sqrt(w)); C_t = z_t <= -k.
(2) Book ON at row t (executed at the open of t+1) if C held on any of rows t-4..t.
    ON: -0.5/n in each of MUB, TFI, SHM listed and tradable at t, +0.25 IEI, +0.25 IEF.
    OFF (or no muni available, or IEI/IEF not tradable at t): all zeros. TLH, SHY never traded.
"""
import numpy as np

PARAMS = {"loss_threshold_z": 1.0, "signal_window_days": 5}

HOLD_SESSIONS = 5      # card: position held for 5 sessions after the last condition day (fixed, not a param)
SIGMA_WINDOW = 252     # card: 252 sessions ending at t-w
SIGMA_MIN_OBS = 200    # card: at least 200 valid returns
MUNIS = ("MUB", "TFI", "SHM")
HEDGE_WEIGHT = 0.25    # +0.25 IEI, +0.25 IEF
MUNI_GROSS = 0.5


def _trailing_windows(x, n):
    """(T, n) matrix whose row t holds x[t-n+1..t]; rows before the start are NaN (point-in-time)."""
    T = x.shape[0]
    pad = np.concatenate([np.full(n - 1, np.nan), x])
    return np.lib.stride_tricks.sliding_window_view(pad, n)[:T]


def ief_daily_returns(data):
    j = data.col("IEF")
    rco = np.asarray(data.ret_co[:, j], dtype=float)
    roc = np.asarray(data.ret_oc[:, j], dtype=float)
    r = (1.0 + rco) * (1.0 + roc) - 1.0
    close = np.asarray(data.close[:, j], dtype=float)
    has_price = np.asarray(data.listed[:, j], dtype=bool) & np.isfinite(close)
    valid = np.zeros(r.shape[0], dtype=bool)
    valid[1:] = has_price[1:] & has_price[:-1]
    valid &= np.isfinite(r)
    return np.where(valid, r, np.nan)


def loss_condition(data, params):
    """C_t (T,) bool: IEF's w-session total-return z-score <= -k, rows <= t only."""
    w = int(params["signal_window_days"])
    k = float(params["loss_threshold_z"])
    r = ief_daily_returns(data)
    T = r.shape[0]

    # R_t: compounded return over t-w+1..t; NaN if any return in the window is missing
    R = np.expm1(_trailing_windows(np.log1p(r), w).sum(axis=1))

    # S_j: std over the 252 sessions ending at j (>= 200 valid)
    win = _trailing_windows(r, SIGMA_WINDOW)
    fin = np.isfinite(win)
    cnt = fin.sum(axis=1)
    safe_cnt = np.maximum(cnt, 2)
    mean = np.where(fin, win, 0.0).sum(axis=1) / safe_cnt
    dev = np.where(fin, win - mean[:, None], 0.0)
    S = np.sqrt((dev * dev).sum(axis=1) / (safe_cnt - 1))
    S = np.where(cnt >= SIGMA_MIN_OBS, S, np.nan)

    # sigma_t = S_{t-w}: the window just before the signal window
    sigma = np.full(T, np.nan)
    if T > w:
        sigma[w:] = S[: T - w]

    ok = np.isfinite(R) & np.isfinite(sigma) & (sigma > 0)
    z = np.full(T, np.nan)
    z[ok] = R[ok] / (sigma[ok] * np.sqrt(w))
    return ok & (z <= -k)


def _available(data, j):
    close = np.asarray(data.close[:, j], dtype=float)
    a = np.asarray(data.listed[:, j], dtype=bool) & np.asarray(data.tradable[:, j], dtype=bool) & np.isfinite(close)
    if data.universe is not None:
        a &= np.asarray(data.universe[:, j], dtype=bool)
    return a


def book_on(cond):
    """ON at row t if cond held on any of rows t-HOLD_SESSIONS+1..t."""
    cs = np.concatenate([[0], np.cumsum(cond.astype(np.int64))])
    T = cond.shape[0]
    t = np.arange(T)
    lo = np.maximum(t + 1 - HOLD_SESSIONS, 0)
    return (cs[t + 1] - cs[lo]) > 0


def target_weights(data, params):
    T = len(data.dates)
    N = len(data.instruments)
    cond = loss_condition(data, params)
    on = book_on(cond)

    muni_cols = [data.col(m) for m in MUNIS]
    iei, ief = data.col("IEI"), data.col("IEF")
    muni_av = np.stack([_available(data, j) for j in muni_cols], axis=1)   # (T, 3)
    n = muni_av.sum(axis=1)
    hedge_ok = _available(data, iei) & _available(data, ief)
    on = on & (n > 0) & hedge_ok

    W = np.zeros((T, N), dtype=float)
    per = np.where(n > 0, MUNI_GROSS / np.maximum(n, 1), 0.0)
    for c, j in enumerate(muni_cols):
        W[:, j] = np.where(on & muni_av[:, c], -per, 0.0)
    W[:, iei] = np.where(on, HEDGE_WEIGHT, 0.0)
    W[:, ief] = np.where(on, HEDGE_WEIGHT, 0.0)
    return W
