"""H-0224 mechanism test: TIP is marked on session t when the oil- and rate-residual z of
its 5-session spread against IEF/IEI/SHY (data through t-1) is at or beyond z_threshold.
Same pipeline as strategy.py (copied: diagnostic.py is a separate file)."""
import numpy as np

TIPS = "TIP"
BASKET = ("IEF", "IEI", "SHY")
OIL_KEY = "fred_macro.DCOILWTICO"

SPAN = 5
REG_WINDOW = 252
REG_MIN_OBS = 200
OIL_FLOOR = 10.0
OIL_MAX_STALE = 3


def _ffill_limited(x, limit):
    x = np.asarray(x, dtype=float)
    n = x.shape[0]
    idx = np.arange(n)
    ok = np.isfinite(x)
    last = np.where(ok, idx, -1)
    last = np.maximum.accumulate(last) if n else last
    out = np.full(n, np.nan)
    have = last >= 0
    age = idx - last
    use = have & (age <= limit)
    out[use] = x[last[use]]
    return out


def _lagged_sum(a, k):
    n = a.shape[0]
    c = np.concatenate([[0.0], np.cumsum(a)])
    out = np.full(n, np.nan)
    if n > k:
        t = np.arange(k, n)
        out[k:] = c[t] - c[t - k]
    return out


def _signal_inputs(data):
    cols = [data.col(TIPS)] + [data.col(b) for b in BASKET]
    rco = np.asarray(data.ret_co, dtype=float)[:, cols]
    roc = np.asarray(data.ret_oc, dtype=float)[:, cols]
    r = (1.0 + rco) * (1.0 + roc) - 1.0
    lr = np.log1p(r)
    b = lr[:, 1:].mean(axis=1)
    y = _lagged_sum(lr[:, 0], SPAN) - _lagged_sum(b, SPAN)
    x2 = _lagged_sum(b, SPAN)
    oil = np.asarray(data.series[OIL_KEY], dtype=float)
    oil = _ffill_limited(oil, OIL_MAX_STALE)
    lo = np.log(np.maximum(oil, OIL_FLOOR))
    x1 = np.full(lo.shape[0], np.nan)
    if lo.shape[0] > SPAN:
        x1[SPAN:] = lo[SPAN:] - lo[:-SPAN]
    return y, x1, x2


def _residual_z(y, x1, x2):
    n = y.shape[0]
    z = np.full(n, np.nan)
    valid = np.isfinite(y) & np.isfinite(x1) & np.isfinite(x2)
    for t in range(n):
        if not valid[t]:
            continue
        lo = max(0, t - REG_WINDOW + 1)
        m = valid[lo:t + 1]
        if int(m.sum()) < REG_MIN_OBS:
            continue
        yy = y[lo:t + 1][m]
        X = np.column_stack([np.ones(yy.shape[0]), x1[lo:t + 1][m], x2[lo:t + 1][m]])
        beta = np.linalg.lstsq(X, yy, rcond=None)[0]
        res = yy - X @ beta
        sd = float(np.std(res))
        if not np.isfinite(sd) or sd <= 0.0:
            continue
        z[t] = res[-1] / sd
    return z


def events(data, params):
    z_threshold = float(params["z_threshold"])
    T, N = len(data.dates), len(data.instruments)
    ct = data.col(TIPS)
    y, x1, x2 = _signal_inputs(data)
    z = _residual_z(y, x1, x2)
    fin = np.isfinite(z)
    cheap = fin & (z <= -z_threshold)
    rich = fin & (z >= z_threshold)

    ok = np.asarray(data.tradable, dtype=bool)[:, ct].copy()
    if data.universe is not None:
        ok &= np.asarray(data.universe, dtype=bool)[:, ct]

    mask = np.zeros((T, N), dtype=bool)
    side = np.ones((T, N))
    mask[:, ct] = (cheap | rich) & ok
    side[:, ct] = np.where(rich, -1.0, 1.0)
    return mask, side
