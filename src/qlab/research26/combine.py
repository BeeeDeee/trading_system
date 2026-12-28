"""Combination schemes of research 26 (prereg §4). All work on daily EXCESS returns X (T x k) on US trading days.

Point-in-time contract: the weights of the segment starting at row a (the day after the first trading day of a
month, like `research19.combine.mix`) use rows < a only. Sleeves drift inside the month; a reset costs
cost_bps * sum|w_new - w_drifted|. Total return of a capital mix = cash + excess mix, because each sleeve earns
cash on its idle capital, so the mix is computed on totals and the cash is subtracted again.
"""

from collections.abc import Callable

import numpy as np

from qlab.schedule import period_starts

SPREAD = 0.01          # borrowing cost over the T-bill, p.a.
ANN = 252
COST_BPS = 3.0


def reset_rows(dates: np.ndarray) -> np.ndarray:
    reset = np.r_[False, period_starts(dates, "M")[:-1]]
    reset[0] = True
    return np.flatnonzero(reset)


def mix(X: np.ndarray, cash: np.ndarray, dates: np.ndarray, weight_fn: Callable[[np.ndarray, int], np.ndarray],
        cost_bps: float = COST_BPS) -> tuple[np.ndarray, np.ndarray]:
    """Capital mix with monthly reset. Returns (excess returns, target weights per reset row)."""
    X = np.nan_to_num(np.asarray(X, float))
    c = np.asarray(cash, float)
    R = X + c[:, None]
    T, k = R.shape
    out, w_end, W = np.empty(T), None, []
    starts = list(reset_rows(dates)) + [T]
    for a, b in zip(starts[:-1], starts[1:]):
        w = np.asarray(weight_fn(X[:a], a), float)
        W.append(w)
        g = np.cumprod(1.0 + R[a:b], axis=0)
        pv = g @ w + (1.0 - w.sum())                       # unallocated weight (none here) would sit in cash ~ 0
        prev = np.r_[1.0, pv[:-1]]
        seg = pv / prev - 1.0
        if w_end is not None:
            seg[0] = (1.0 + seg[0]) * (1.0 - cost_bps / 1e4 * np.abs(w - w_end).sum()) - 1.0
        out[a:b] = seg
        w_end = w * g[-1] / pv[-1]
    return out - c, np.array(W)


# ------------------------------------------------------------------------------------------------ weights
def ew(k: int) -> Callable:
    return lambda past, a: np.full(k, 1.0 / k)


def static(w) -> Callable:
    w = np.asarray(w, float)
    return lambda past, a: w


def _active(past: np.ndarray, window: int) -> np.ndarray:
    """Last `window` rows; a stream that has not started yet (all zeros) is treated as absent."""
    return past[-window:]


def iv(window: int = 126, min_hist: int = 63) -> Callable:
    def fn(past, a):
        k = past.shape[1]
        if len(past) < min_hist:
            return np.full(k, 1.0 / k)
        sd = _active(past, window).std(axis=0, ddof=1)
        if not np.all(sd > 0):
            return np.full(k, 1.0 / k)
        w = 1.0 / sd
        return w / w.sum()
    return fn


def erc_weights(cov: np.ndarray, iters: int = 500, tol: float = 1e-12) -> np.ndarray:
    """Equal risk contribution (cyclical coordinate descent, Griveau-Billion et al. 2013), normalised to sum 1."""
    k = cov.shape[0]
    w = 1.0 / np.sqrt(np.diag(cov))
    w /= w.sum()
    for _ in range(iters):
        w_old = w.copy()
        for i in range(k):
            s = cov[i] @ w - cov[i, i] * w[i]
            w[i] = (-s + np.sqrt(s * s + 4.0 * cov[i, i] / k)) / (2.0 * cov[i, i])
        if np.abs(w - w_old).max() < tol:
            break
    return w / w.sum()


def shrunk_cov(x: np.ndarray, shrink: float = 0.5) -> np.ndarray:
    sd = x.std(axis=0, ddof=1)
    corr = np.corrcoef(x.T)
    corr = (1.0 - shrink) * corr + shrink * np.eye(len(sd))
    return corr * np.outer(sd, sd)


def erc(window: int = 252, min_hist: int = 126, shrink: float = 0.5) -> Callable:
    fallback = iv()

    def fn(past, a):
        if len(past) < min_hist:
            return fallback(past, a)
        x = _active(past, window)
        if not np.all(x.std(axis=0, ddof=1) > 0):
            return fallback(past, a)
        return erc_weights(shrunk_cov(x, shrink))
    return fn


def tilt(spy_above: np.ndarray, w_on=(0.3, 0.7), w_off=(0.8, 0.2)) -> Callable:
    """Regime tilt for SE = (TF_E, MR_E): `spy_above[t]` = SPY close > SMA200 at the close of t (known at t)."""
    def fn(past, a):
        return np.asarray(w_on if a > 0 and spy_above[a - 1] else w_off, float)
    return fn


# ---------------------------------------------------------------------------------------- leverage overlays
def vol_target(x: np.ndarray, dates: np.ndarray, target: float, window: int = 63, cap: float = 3.0,
               cost_bps: float = COST_BPS, spread: float = SPREAD) -> tuple[np.ndarray, np.ndarray]:
    """Lever an excess-return series monthly: L = min(cap, target / sigma_ann(last `window` days)), L = 1 until
    `window` days exist. Borrowing (L - 1)+ costs spread/ANN per day; a change of L costs cost_bps * |dL|."""
    x = np.asarray(x, float)
    T = len(x)
    L = np.ones(T)
    starts = list(reset_rows(dates)) + [T]
    prev = None
    out = np.empty(T)
    for a, b in zip(starts[:-1], starts[1:]):
        lev = 1.0
        if a >= window:
            sd = x[a - window:a].std(ddof=1) * np.sqrt(ANN)
            lev = min(cap, target / sd) if sd > 0 else 1.0
        L[a:b] = lev
        seg = lev * x[a:b] - max(lev - 1.0, 0.0) * spread / ANN
        if prev is not None:
            seg[0] -= cost_bps / 1e4 * abs(lev - prev)
        out[a:b] = seg
        prev = lev
    return out, L


def stack(X: np.ndarray, expo: np.ndarray, spread: float = SPREAD) -> np.ndarray:
    """All sleeves on the full capital at once: excess = sum of sleeve excess minus borrowing on gross > 1.
    Exposure of day t (held over day t) comes from the sleeve engines."""
    gross = np.asarray(expo, float).sum(axis=1)
    return np.asarray(X, float).sum(axis=1) - np.maximum(gross - 1.0, 0.0) * spread / ANN


def risk_contrib(w: np.ndarray, cov: np.ndarray) -> np.ndarray:
    return w * (cov @ w) / (w @ cov @ w)
