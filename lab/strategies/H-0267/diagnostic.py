"""H-0267 mechanism-test events: active sessions mark the priced credit ETFs (LQD, VCIT) with side sign(z_t)."""
import numpy as np

CREDIT = ("LQD", "VCIT")
WARMUP = 250
VOL_WIN = 250
VOL_MIN = 200
MAX_FILL = 5


def _cap_stale(x, max_fill):
    x = np.asarray(x, dtype=np.float64)
    T = x.shape[0]
    fin = np.isfinite(x)
    prev = np.full(T, np.nan)
    if T > 1:
        prev[1:] = x[:-1]
    changed = fin & ~(prev == x)
    idx = np.arange(T)
    last = np.maximum.accumulate(np.where(changed, idx, -1))
    age = idx - last
    return np.where(fin & (last >= 0) & (age <= max_fill), x, np.nan)


def _lag(x, k):
    x = np.asarray(x, dtype=np.float64)
    out = np.full(x.shape, np.nan)
    if k == 0:
        return x.copy()
    if k < x.shape[0]:
        out[k:] = x[:-k]
    return out


def _rolling_sum(a, n):
    a = np.asarray(a, dtype=np.float64)
    c = np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(a, axis=0)])
    T = a.shape[0]
    hi = np.arange(1, T + 1)
    lo = np.maximum(hi - n, 0)
    return c[hi] - c[lo]


def _rolling_std_valid(x, n, min_n):
    x = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(x)
    a = np.where(ok, x, 0.0)
    cnt = _rolling_sum(ok.astype(np.float64), n)
    s1 = _rolling_sum(a, n)
    s2 = _rolling_sum(a * a, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        var = (s2 - s1 * s1 / cnt) / (cnt - 1.0)
    var = np.maximum(var, 0.0)
    return np.where(cnt >= min_n, np.sqrt(var), np.nan)


def _signal(y_raw, v_raw, W, thr):
    y = _cap_stale(y_raw, MAX_FILL)
    v = _cap_stale(v_raw, MAX_FILL)
    T = y.shape[0]
    dy = y - _lag(y, 1)
    s = _rolling_std_valid(dy, VOL_WIN, VOL_MIN) * np.sqrt(W)
    dY = y - _lag(y, W)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(s > 0, dY / s, np.nan)
    v_start = _lag(v, W)
    gate = np.isfinite(v) & np.isfinite(v_start) & (v <= v_start)
    active = np.isfinite(z) & (np.abs(z) >= thr) & gate & (np.arange(T) >= WARMUP)
    d = np.where(active, np.sign(z), 0.0)
    return active, d


def events(data, params):
    W = int(params["move_window"])
    thr = float(params["z_threshold"])
    y_raw = np.asarray(data.series["fred_macro.DGS10"], dtype=np.float64)
    v_raw = np.asarray(data.series["fred_macro.VIXCLS"], dtype=np.float64)
    active, d = _signal(y_raw, v_raw, W, thr)

    T, N = len(data.dates), len(data.instruments)
    close = np.asarray(data.close, dtype=np.float64)
    priced = np.asarray(data.listed, dtype=bool) & np.isfinite(close)
    ok = priced & np.asarray(data.tradable, dtype=bool)
    if data.universe is not None:
        ok = ok & np.asarray(data.universe, dtype=bool)

    mask = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N), dtype=np.float64)
    for name in CREDIT:
        j = data.col(name)
        mask[:, j] = active & ok[:, j]
        side[:, j] = np.where(mask[:, j], d, 0.0)
    side = np.where(mask, side, 1.0)
    return mask, side
