"""H-0236 mechanism test: a coin enters the long (+1) or short (-1) leg of a weekly cohort on a Sunday close.

Same signal code as strategy.py (copied: diagnostic.py is a separate file).
"""
import numpy as np

BTC = "BTCUSDT.P"
FEAT = "binance_1h_features"
FIELDS = ("ret_asia", "ret_europe", "ret_us", "vshare_us")
BETA_WIN = 90
BETA_MIN = 60
BETA_LO, BETA_HI = 0.0, 3.0
TOP_N = 30
VOL_WIN = 30
MIN_ELIG = 15
MIN_LEG = 3
LOOKBACK_COVERAGE = 0.8
WINSOR = 3.0
SUNDAY = 6


def _pair(name):
    if name.endswith(".P"):
        return name[:-2]
    return name


def _wsum(x, n):
    T = x.shape[0]
    c = np.zeros((T + 1,) + x.shape[1:], dtype=float)
    c[1:] = np.cumsum(x, axis=0)
    hi = np.arange(1, T + 1)
    lo = np.maximum(hi - int(n), 0)
    return c[hi] - c[lo]


def _weekday(dates):
    days = np.asarray(dates).astype("datetime64[D]").astype(np.int64)
    return days, (days + 3) % 7


def _members(data):
    listed = np.asarray(data.listed, dtype=bool)
    if data.universe is not None:
        return np.asarray(data.universe, dtype=bool) & listed
    T, N = listed.shape
    dv = np.asarray(data.dollar_volume, dtype=float)
    dv = np.where(np.isfinite(dv), dv, 0.0)
    vol = _wsum(dv, VOL_WIN)
    key = np.where(listed, vol, -np.inf)
    order = np.argsort(-key, axis=1, kind="stable")
    rank = np.empty((T, N), dtype=np.int64)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(N), (T, N)).copy(), axis=1)
    return (rank < TOP_N) & listed & (vol > 0)


def _load_features(data):
    T, N = len(data.dates), len(data.instruments)
    bp = _pair(BTC)
    b = [np.asarray(data.series[FEAT + "." + bp + "." + f], dtype=float).reshape(T) for f in FIELDS[:3]]
    F = {f: np.full((T, N), np.nan) for f in FIELDS}
    has = np.zeros(N, dtype=bool)
    for j, name in enumerate(data.instruments):
        p = _pair(name)
        if name == BTC:
            continue
        keys = [FEAT + "." + p + "." + f for f in FIELDS]
        if all(k in data.series for k in keys):
            has[j] = True
            for f, k in zip(FIELDS, keys):
                F[f][:, j] = np.asarray(data.series[k], dtype=float).reshape(T)
    return b, F, has


def _z(a):
    m = a.mean()
    s = a.std()
    if not np.isfinite(s) or s <= 0:
        return np.zeros_like(a)
    return np.clip((a - m) / s, -WINSOR, WINSOR)


def cohorts(data, params):
    L = int(params["lookback_days"])
    leg_frac = float(params["leg_frac"])
    T, N = len(data.dates), len(data.instruments)
    jb = data.col(BTC)

    (b_as, b_eu, b_us), F, has = _load_features(data)
    ra, re_, ru, vs = F["ret_asia"], F["ret_europe"], F["ret_us"], F["vshare_us"]
    b_non = (b_as + b_eu)[:, None]
    b_usc = b_us[:, None]

    v = (has[None, :] & np.isfinite(ra) & np.isfinite(re_) & np.isfinite(ru) & np.isfinite(vs)
         & np.isfinite(b_non) & np.isfinite(b_usc))
    vf = v.astype(float)
    coin_non = np.where(v, ra + re_, 0.0)
    coin_us = np.where(v, ru, 0.0)
    btc_non = np.where(v, b_non, 0.0)
    btc_us = np.where(v, b_usc, 0.0)
    y = coin_non + coin_us
    x = btc_non + btc_us

    n90 = _wsum(vf, BETA_WIN)
    sx, sy = _wsum(x, BETA_WIN), _wsum(y, BETA_WIN)
    sxy, sxx = _wsum(x * y, BETA_WIN), _wsum(x * x, BETA_WIN)
    with np.errstate(divide="ignore", invalid="ignore"):
        den = n90 * sxx - sx * sx
        num = n90 * sxy - sx * sy
        beta = np.where((n90 >= BETA_MIN) & (den > 0), num / den, np.nan)
        h = np.where(n90 > 0, _wsum(np.where(v, vs, 0.0), BETA_WIN) / n90, np.nan)
    beta = np.clip(beta, BETA_LO, BETA_HI)

    nL = _wsum(vf, L)
    non_res = _wsum(coin_non, L) - beta * _wsum(btc_non, L)
    us_res = _wsum(coin_us, L) - beta * _wsum(btc_us, L)
    deep_us = h >= 1.0 / 3.0
    D = np.where(deep_us, us_res, non_res)
    Th = np.where(deep_us, non_res, us_res)

    member = _members(data)
    traded = np.asarray(data.listed, dtype=bool) & np.asarray(data.tradable, dtype=bool)
    need_L = int(np.ceil(LOOKBACK_COVERAGE * L - 1e-9))
    elig = (member & traded & has[None, :] & (nL >= need_L) & (n90 >= BETA_MIN)
            & np.isfinite(beta) & np.isfinite(h) & np.isfinite(D) & np.isfinite(Th))
    elig[:, jb] = False

    _, wd = _weekday(data.dates)
    out = []
    for t in np.flatnonzero(wd == SUNDAY):
        cols = np.flatnonzero(elig[t])
        n = cols.size
        if n < MIN_ELIG:
            continue
        score = _z(D[t, cols]) - _z(Th[t, cols])
        k = max(MIN_LEG, int(np.floor(leg_frac * n + 1e-9)))
        order = np.argsort(-score, kind="stable")
        longs = cols[order[:k]]
        shorts = cols[order[::-1][:k]]
        out.append((int(t), longs, shorts, beta[t]))
    return out


def events(data, params):
    T, N = len(data.dates), len(data.instruments)
    mask = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N), dtype=float)
    for t, longs, shorts, _ in cohorts(data, params):
        mask[t, longs] = True
        side[t, longs] = 1.0
        mask[t, shorts] = True
        side[t, shorts] = -1.0
    return mask, side
