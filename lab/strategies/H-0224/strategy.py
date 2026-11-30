"""H-0224: TIPS liquidity concession net of oil and rates.

Fade a 5-session TIP move against the equal-weight IEF/IEI/SHY basket that neither
WTI nor the nominal (basket) move explains. Market-neutral, held hold_days.
"""
import numpy as np

PARAMS = {"hold_days": 5, "z_threshold": 1.5}

TIPS = "TIP"
BASKET = ("IEF", "IEI", "SHY")
OIL_KEY = "fred_macro.DCOILWTICO"

SPAN = 5            # 5-session return windows
REG_WINDOW = 252    # trailing sessions of overlapping observations
REG_MIN_OBS = 200   # minimum valid observations
OIL_FLOOR = 10.0    # USD, so a non-positive print cannot break the log
OIL_MAX_STALE = 3   # carry a missing oil value forward up to 3 sessions


def _ffill_limited(x, limit):
    """Carry the last finite value forward at most `limit` rows (point-in-time)."""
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
    """Sum of a over rows t-k..t-1 (NaN for t < k)."""
    n = a.shape[0]
    c = np.concatenate([[0.0], np.cumsum(a)])
    out = np.full(n, np.nan)
    if n > k:
        t = np.arange(k, n)
        out[k:] = c[t] - c[t - k]
    return out


def signal_inputs(data):
    """y, x1, x2 per decision row t, all built from data through session t-1."""
    cols = [data.col(TIPS)] + [data.col(b) for b in BASKET]
    rco = np.asarray(data.ret_co, dtype=float)[:, cols]
    roc = np.asarray(data.ret_oc, dtype=float)[:, cols]
    r = (1.0 + rco) * (1.0 + roc) - 1.0
    lr = np.log1p(r)                                     # daily log total returns, (T, 4)
    b = lr[:, 1:].mean(axis=1)                           # basket B
    y = _lagged_sum(lr[:, 0], SPAN) - _lagged_sum(b, SPAN)
    x2 = _lagged_sum(b, SPAN)
    # Oil: the aligned series row t holds the last value known after the close of t,
    # which for the next_morning clock is the print dated t-1 (= "WTI at t-1").
    oil = np.asarray(data.series[OIL_KEY], dtype=float)
    oil = _ffill_limited(oil, OIL_MAX_STALE)
    lo = np.log(np.maximum(oil, OIL_FLOOR))              # NaN stays NaN
    x1 = np.full(lo.shape[0], np.nan)
    if lo.shape[0] > SPAN:
        x1[SPAN:] = lo[SPAN:] - lo[:-SPAN]
    return y, x1, x2


def residual_z(y, x1, x2):
    """Rolling OLS of y on [1, x1, x2] over the trailing REG_WINDOW observations
    ending at row t; z = latest residual / std of the window residuals."""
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
        z[t] = res[-1] / sd                              # row t is the last valid row
    return z


def states(z, z_threshold):
    s = np.zeros(z.shape[0])
    s[np.isfinite(z) & (z <= -z_threshold)] = 1.0       # TIPS cheap -> long TIP
    s[np.isfinite(z) & (z >= z_threshold)] = -1.0       # TIPS rich -> short TIP
    return s


def book_side(s, hold_days):
    """Most recent non-zero state within rows t-hold_days+1..t, else 0."""
    n = s.shape[0]
    idx = np.arange(n)
    last = np.where(s != 0, idx, -1)
    last = np.maximum.accumulate(last) if n else last
    side = np.zeros(n)
    on = (last >= 0) & (idx - last < hold_days)
    side[on] = s[last[on]]
    return side


def target_weights(data, params):
    hold_days = int(params["hold_days"])
    z_threshold = float(params["z_threshold"])
    T, N = len(data.dates), len(data.instruments)
    ct = data.col(TIPS)
    cb = [data.col(b) for b in BASKET]

    y, x1, x2 = signal_inputs(data)
    z = residual_z(y, x1, x2)
    side = book_side(states(z, z_threshold), hold_days)

    w = np.zeros((T, N))
    w[:, ct] = 0.5 * side
    for c in cb:
        w[:, c] = -side * 0.5 / len(cb)

    # no tradable bar for TIP or any basket ETF on row t: keep the previous weights
    trad = np.asarray(data.tradable, dtype=bool)[:, [ct] + cb]
    w[~trad.all(axis=1), :] = np.nan
    return w
