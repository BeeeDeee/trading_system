"""H-0256 mechanism test: fresh SF1 filing row of a LIQ-500 member (TTM netinc, ncfo or assets changed from t-1,
member on t and t-1) whose new accrual ratio (netinc - ncfo) / assets is at or below the leg_quantile quantile of
the accrual ratios of all LIQ-500 members with a valid ratio on t. Side +1 (long leg only). Same code as the
strategy's events (copied, this file is separate)."""
import numpy as np


def _changed(x):
    out = np.zeros(x.shape, dtype=bool)
    if x.shape[0] > 1:
        a, b = x[1:], x[:-1]
        same = (a == b) | (np.isnan(a) & np.isnan(b))
        out[1:] = ~same
    return out


def _row_quantile(a, valid, q):
    vals = np.where(valid, a, np.inf)
    s = np.sort(vals, axis=1)
    n = valid.sum(axis=1)
    pos = q * (n - 1).astype(np.float64)
    lo = np.floor(pos).astype(np.int64)
    lo = np.clip(lo, 0, None)
    hi = np.minimum(lo + 1, np.maximum(n - 1, 0))
    frac = pos - lo
    v_lo = np.take_along_axis(s, lo[:, None], axis=1)[:, 0]
    v_hi = np.take_along_axis(s, hi[:, None], axis=1)[:, 0]
    with np.errstate(invalid="ignore"):
        thr = v_lo + frac * (v_hi - v_lo)
    thr = np.where(frac == 0.0, v_lo, thr)
    return np.where(n > 0, thr, np.nan)


def events(data, params):
    uni = data.universe
    if uni is None:
        raise ValueError("H-0256 needs the LIQ-500 point-in-time universe (data.universe is None)")
    mem = np.asarray(uni, dtype=bool)
    trad = np.asarray(data.tradable, dtype=bool)
    q = float(params["leg_quantile"])
    ex = data.extras
    ni = np.asarray(ex["sf1_art_netinc"], dtype=np.float64)
    cfo = np.asarray(ex["sf1_art_ncfo"], dtype=np.float64)
    at = np.asarray(ex["sf1_art_assets"], dtype=np.float64)

    ok = np.isfinite(ni) & np.isfinite(cfo) & np.isfinite(at) & (at > 0)
    a = np.where(ok, (np.where(ok, ni, 0.0) - np.where(ok, cfo, 0.0)) / np.where(ok, at, 1.0), np.nan)

    valid = mem & np.isfinite(a)
    thr = _row_quantile(a, valid, q)
    with np.errstate(invalid="ignore"):
        low = valid & (a <= thr[:, None])

    mem_prev = np.zeros_like(mem)
    mem_prev[1:] = mem[:-1]
    fil = mem & mem_prev & (_changed(ni) | _changed(cfo) | _changed(at))

    mask = fil & low & trad
    return mask, None
