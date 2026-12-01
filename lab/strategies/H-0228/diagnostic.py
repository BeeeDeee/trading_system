"""H-0228 mechanism event: GLD / SLV marked after the close of a SPY stress session on which the metal fell.

Same event logic as strategy.marked_metals (copied so this file stands alone). Side +1 for every event.
"""
import numpy as np
from lab.framework.api import total_return_index

VOL_WINDOW = 63
VOL_MIN_VALID = 60
METAL_MIN_HISTORY = 63
METALS = ("GLD", "SLV")


def _cc_returns(data):
    idx = total_return_index(data).astype(np.float64)
    close = np.asarray(data.close, dtype=np.float64)
    has_px = np.isfinite(close)
    T, N = idx.shape
    r = np.full((T, N), np.nan)
    valid = np.zeros((T, N), dtype=bool)
    if T > 1:
        with np.errstate(divide="ignore", invalid="ignore"):
            rr = idx[1:] / idx[:-1] - 1.0
        v = has_px[1:] & has_px[:-1] & np.isfinite(rr)
        r[1:] = np.where(v, rr, np.nan)
        valid[1:] = v
    return r, valid, has_px


def _trailing_std(x, valid, window, min_valid):
    T = x.shape[0]
    xv = np.where(valid, x, 0.0)
    c = np.concatenate([[0.0], np.cumsum(valid.astype(np.float64))])
    s1 = np.concatenate([[0.0], np.cumsum(xv)])
    s2 = np.concatenate([[0.0], np.cumsum(xv * xv)])
    hi = np.arange(1, T + 1)
    lo = np.maximum(hi - window, 0)
    n = c[hi] - c[lo]
    a = s1[hi] - s1[lo]
    b = s2[hi] - s2[lo]
    out = np.full(T, np.nan)
    ok = n >= min_valid
    with np.errstate(divide="ignore", invalid="ignore"):
        var = (b - a * a / n) / (n - 1.0)
    var = np.maximum(var, 0.0)
    out[ok] = np.sqrt(var[ok])
    return out


def events(data, params):
    k = float(params["k_sigma"])
    r, valid, has_px = _cc_returns(data)
    j_spy = data.col("SPY")
    sigma = _trailing_std(r[:, j_spy], valid[:, j_spy], VOL_WINDOW, VOL_MIN_VALID)
    with np.errstate(invalid="ignore"):
        stress = valid[:, j_spy] & np.isfinite(sigma) & (r[:, j_spy] <= -k * sigma)
    T, N = r.shape
    tradable = np.asarray(data.tradable, dtype=bool)
    uni = data.universe
    mask = np.zeros((T, N), dtype=bool)
    for m in METALS:
        j = data.col(m)
        px = has_px[:, j]
        earlier = np.concatenate([[0], np.cumsum(px.astype(np.int64))[:-1]])
        eligible = px & (earlier >= METAL_MIN_HISTORY)
        with np.errstate(invalid="ignore"):
            down = valid[:, j] & (r[:, j] < 0.0)
        ev = stress & eligible & down & tradable[:, j]
        if uni is not None:
            ev = ev & np.asarray(uni, dtype=bool)[:, j]
        mask[:, j] = ev
    return mask, None
