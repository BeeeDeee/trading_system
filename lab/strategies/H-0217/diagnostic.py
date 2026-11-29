"""H-0217 mechanism event: a fresh Treasury loss week (C_t and not C_{t-1}); marks MUB, TFI, SHM with side -1.

The condition code is a copy of strategy.loss_condition (same rule, same params).
"""
import numpy as np

SIGMA_WINDOW = 252
SIGMA_MIN_OBS = 200
MUNIS = ("MUB", "TFI", "SHM")


def _trailing_windows(x, n):
    T = x.shape[0]
    pad = np.concatenate([np.full(n - 1, np.nan), x])
    return np.lib.stride_tricks.sliding_window_view(pad, n)[:T]


def _ief_daily_returns(data):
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


def _loss_condition(data, params):
    w = int(params["signal_window_days"])
    k = float(params["loss_threshold_z"])
    r = _ief_daily_returns(data)
    T = r.shape[0]
    R = np.expm1(_trailing_windows(np.log1p(r), w).sum(axis=1))
    win = _trailing_windows(r, SIGMA_WINDOW)
    fin = np.isfinite(win)
    cnt = fin.sum(axis=1)
    safe_cnt = np.maximum(cnt, 2)
    mean = np.where(fin, win, 0.0).sum(axis=1) / safe_cnt
    dev = np.where(fin, win - mean[:, None], 0.0)
    S = np.sqrt((dev * dev).sum(axis=1) / (safe_cnt - 1))
    S = np.where(cnt >= SIGMA_MIN_OBS, S, np.nan)
    sigma = np.full(T, np.nan)
    if T > w:
        sigma[w:] = S[: T - w]
    ok = np.isfinite(R) & np.isfinite(sigma) & (sigma > 0)
    z = np.full(T, np.nan)
    z[ok] = R[ok] / (sigma[ok] * np.sqrt(w))
    return ok & (z <= -k)


def events(data, params):
    T = len(data.dates)
    N = len(data.instruments)
    cond = _loss_condition(data, params)
    prev = np.zeros(T, dtype=bool)
    prev[1:] = cond[:-1]
    fresh = cond & ~prev
    mask = np.zeros((T, N), dtype=bool)
    for m in MUNIS:
        j = data.col(m)
        close = np.asarray(data.close[:, j], dtype=float)
        a = np.asarray(data.listed[:, j], dtype=bool) & np.asarray(data.tradable[:, j], dtype=bool) & np.isfinite(close)
        if data.universe is not None:
            a &= np.asarray(data.universe[:, j], dtype=bool)
        mask[:, j] = fresh & a
    side = np.where(mask, -1.0, 0.0)
    return mask, side
