"""H-0216: UUP on the 2-year yield's side for hold_days sessions after a large,
calm-VIX, non-release-day 2-year Treasury yield move.

Row t of the aligned FRED series (clock next_morning) holds the value of the
FRED day d = the session before t, so the qualifying test is evaluated on row t
(= session d+1), and the weight of row t is executed at the open of t+1 (= d+2).
"""
import numpy as np

PARAMS = {"k_sigma": 1.25, "hold_days": 5}

VOL_WINDOW = 60        # previous valid changes in the volatility estimate (card, fixed)
VOL_MIN_OBS = 40       # at least 40 valid previous changes (card, fixed)
DY_FLOOR = 0.02        # 2 bp floor on |dy| in percentage points (card, fixed)
VIX_Z_MAX = 1.0        # calm-VIX bound |z_v| < 1.0 (card, fixed)


def change_zscore(x, window=VOL_WINDOW, min_obs=VOL_MIN_OBS):
    """Change from the previous valid value and its z-score against the sample
    standard deviation (ddof=1) of up to `window` previous valid changes
    (strictly before), requiring at least `min_obs` of them.
    Returns (d, z), both (T,) float64, NaN where undefined."""
    x = np.asarray(x, dtype=np.float64)
    T = x.shape[0]
    d_out = np.full(T, np.nan)
    z_out = np.full(T, np.nan)
    idx = np.flatnonzero(np.isfinite(x))
    if idx.size < 2:
        return d_out, z_out
    dv = np.diff(x[idx])                       # dv[j] belongs to row idx[j + 1]
    n = dv.size
    pad = np.concatenate([np.full(window, np.nan), dv])
    W = np.lib.stride_tricks.sliding_window_view(pad, window)[:n]   # W[j] = dv[j-window .. j-1]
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


def qualifying_side(dgs2, vix, nrs, k_sigma):
    """(T,) float: +1 / -1 on rows t where the FRED day d = session t-1 qualifies
    (side = sign of dy), 0 elsewhere."""
    dy, zy = change_zscore(dgs2)
    _, zv = change_zscore(vix)
    nrs = np.asarray(nrs, dtype=np.float64)
    T = dy.shape[0]
    # release filter: d = row t-1; d is a release day if nrs on the session before d
    # (row t-2) equals 1; d is the session after a release day if nrs on row t-3 equals 1.
    # Unknown calendar values (NaN) or rows without enough history do not pass.
    rel_ok = np.zeros(T, dtype=bool)
    if T > 3:
        a = nrs[1:T - 2]          # row t-2 for t = 3..T-1
        b = nrs[0:T - 3]          # row t-3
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


def hold_positions(side, hold_days):
    """Position on row t = side of the last event row e <= t with t - e < hold_days,
    else 0. Row e's weight fills at the open of e+1; row e+hold_days is 0, so the
    position is closed at the open hold_days sessions after the entry open.
    A new event resets the side and the hold count."""
    T = side.shape[0]
    rows = np.arange(T)
    ev = side != 0
    last = np.maximum.accumulate(np.where(ev, rows, -1))
    active = (last >= 0) & (rows - last < hold_days)
    pos = np.zeros(T)
    pos[active] = side[last[active]]
    return pos


def target_weights(data, params):
    k_sigma = float(params["k_sigma"])
    hold_days = int(params["hold_days"])
    dgs2 = data.series["fred_macro.DGS2"]
    vix = data.series["fred_macro.VIXCLS"]
    nrs = data.series["macro_release_calendar_1d.next_release_sessions"]
    j = data.col("UUP")
    side = qualifying_side(dgs2, vix, nrs, k_sigma)
    pos = hold_positions(side, hold_days)
    T, N = len(data.dates), len(data.instruments)
    w = np.zeros((T, N))
    w[:, j] = pos          # SHV, BIL, SHY: peer-only, always 0
    return w
