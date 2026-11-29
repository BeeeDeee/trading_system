"""H-0216 mechanism event: on the session d+1 on which a qualifying 2-year yield
move of FRED day d becomes usable, mark UUP with the sign of the yield move.
Same qualifying logic as strategy.py (copied: diagnostic.py is a separate file)."""
import numpy as np

VOL_WINDOW = 60
VOL_MIN_OBS = 40
DY_FLOOR = 0.02
VIX_Z_MAX = 1.0


def _change_zscore(x, window=VOL_WINDOW, min_obs=VOL_MIN_OBS):
    x = np.asarray(x, dtype=np.float64)
    T = x.shape[0]
    d_out = np.full(T, np.nan)
    z_out = np.full(T, np.nan)
    idx = np.flatnonzero(np.isfinite(x))
    if idx.size < 2:
        return d_out, z_out
    dv = np.diff(x[idx])
    n = dv.size
    pad = np.concatenate([np.full(window, np.nan), dv])
    W = np.lib.stride_tricks.sliding_window_view(pad, window)[:n]
    fin = np.isfinite(W)
    cnt = fin.sum(axis=1)
    Wz = np.where(fin, W, 0.0)
    safe = np.maximum(cnt, 2)
    mean = Wz.sum(axis=1) / safe
    dev = np.where(fin, W - mean[:, None], 0.0)
    var = (dev * dev).sum(axis=1) / (safe - 1)
    sd = np.sqrt(var)
    ok = (cnt >= min_obs) & (sd > 0)
    z = np.full(n, np.nan)
    z[ok] = dv[ok] / sd[ok]
    d_out[idx[1:]] = dv
    z_out[idx[1:]] = z
    return d_out, z_out


def _qualifying_side(dgs2, vix, nrs, k_sigma):
    dy, zy = _change_zscore(dgs2)
    _, zv = _change_zscore(vix)
    nrs = np.asarray(nrs, dtype=np.float64)
    T = dy.shape[0]
    rel_ok = np.zeros(T, dtype=bool)
    if T > 3:
        a = nrs[1:T - 2]
        b = nrs[0:T - 3]
        rel_ok[3:] = np.isfinite(a) & np.isfinite(b) & (a != 1.0) & (b != 1.0)
    with np.errstate(invalid="ignore"):
        q = (np.isfinite(zy) & np.isfinite(zv)
             & (np.abs(zy) >= k_sigma)
             & (np.abs(dy) >= DY_FLOOR - 1e-9)
             & (np.abs(zv) < VIX_Z_MAX)
             & rel_ok)
    side = np.zeros(T)
    side[q] = np.sign(dy[q])
    return side


def events(data, params):
    k_sigma = float(params["k_sigma"])
    dgs2 = data.series["fred_macro.DGS2"]
    vix = data.series["fred_macro.VIXCLS"]
    nrs = data.series["macro_release_calendar_1d.next_release_sessions"]
    j = data.col("UUP")
    s = _qualifying_side(dgs2, vix, nrs, k_sigma)
    T, N = len(data.dates), len(data.instruments)
    ok = np.asarray(data.tradable[:, j], dtype=bool)
    if data.universe is not None:
        ok = ok & np.asarray(data.universe[:, j], dtype=bool)
    mask = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N))
    mask[:, j] = (s != 0) & ok
    side[:, j] = np.where(mask[:, j], s, 0.0)
    side[~mask] = 1.0
    return mask, side
