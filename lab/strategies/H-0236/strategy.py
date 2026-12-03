"""H-0236 Deep- vs thin-session price discovery (top-30 Binance perps, BTC-hedged weekly cohorts, 28-day hold).

Decision after the close of row t (00:00 UTC), executed at the next open.  Rows are UTC days (24/7 calendar).
"""
import numpy as np

PARAMS = {"leg_frac": 0.2, "lookback_days": 28}

BTC = "BTCUSDT.P"                 # market factor and hedge instrument only, never in a leg
FEAT = "binance_1h_features"
FIELDS = ("ret_asia", "ret_europe", "ret_us", "vshare_us")
BETA_WIN = 90                     # beta and volume-profile window (days)
BETA_MIN = 60                     # minimum valid days in the 90-day window
BETA_LO, BETA_HI = 0.0, 3.0
TOP_N = 30                        # universe size (fallback only, when the gate passes no universe)
VOL_WIN = 30                      # 30-day quote volume for the fallback universe
MIN_ELIG = 15
MIN_LEG = 3
LOOKBACK_COVERAGE = 0.8
WINSOR = 3.0
HOLD_DAYS = 28
COHORT_GROSS = 0.25
SUNDAY = 6                        # weekday with Monday = 0


def _pair(name):
    """Perp id XXXUSDT.P -> feature key XXXUSDT (an id without the suffix is used as is)."""
    if name.endswith(".P"):
        return name[:-2]
    return name


def _wsum(x, n):
    """Trailing sum over the last n rows ending at each row (shorter at the start). Point-in-time."""
    T = x.shape[0]
    c = np.zeros((T + 1,) + x.shape[1:], dtype=float)
    c[1:] = np.cumsum(x, axis=0)
    hi = np.arange(1, T + 1)
    lo = np.maximum(hi - int(n), 0)
    return c[hi] - c[lo]


def _weekday(dates):
    days = np.asarray(dates).astype("datetime64[D]").astype(np.int64)
    return days, (days + 3) % 7      # 1970-01-01 was a Thursday


def _members(data):
    """Point-in-time top-30 membership: the gate's universe, else top 30 listed perps by 30-day dollar volume."""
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
    # BTC factor: indexed directly so a missing series raises
    b = [np.asarray(data.series[FEAT + "." + bp + "." + f], dtype=float).reshape(T) for f in FIELDS[:3]]
    F = {f: np.full((T, N), np.nan) for f in FIELDS}
    has = np.zeros(N, dtype=bool)
    for j, name in enumerate(data.instruments):
        p = _pair(name)
        if name == BTC:
            continue
        keys = [FEAT + "." + p + "." + f for f in FIELDS]
        if all(k in data.series for k in keys):      # card: eligible only with a binance_1h_features key
            has[j] = True
            for f, k in zip(FIELDS, keys):
                F[f][:, j] = np.asarray(data.series[k], dtype=float).reshape(T)
    return b, F, has


def cohorts(data, params):
    """List of (row t, long column indices, short column indices, beta row) for every formed cohort."""
    L = int(params["lookback_days"])
    leg_frac = float(params["leg_frac"])
    T, N = len(data.dates), len(data.instruments)
    jb = data.col(BTC)

    (b_as, b_eu, b_us), F, has = _load_features(data)
    ra, re_, ru, vs = F["ret_asia"], F["ret_europe"], F["ret_us"], F["vshare_us"]
    b_non = (b_as + b_eu)[:, None]
    b_usc = b_us[:, None]

    # a valid day: the coin's three session returns and US volume share, and BTC's three session returns
    v = (has[None, :] & np.isfinite(ra) & np.isfinite(re_) & np.isfinite(ru) & np.isfinite(vs)
         & np.isfinite(b_non) & np.isfinite(b_usc))
    vf = v.astype(float)
    coin_non = np.where(v, ra + re_, 0.0)
    coin_us = np.where(v, ru, 0.0)
    btc_non = np.where(v, b_non, 0.0)
    btc_us = np.where(v, b_usc, 0.0)
    y = coin_non + coin_us                       # coin daily log return (sum of the three sessions)
    x = btc_non + btc_us                         # BTC daily log return

    # Step 1: beta = OLS slope (with intercept) over the last 90 days, >= 60 valid days, clipped to [0, 3]
    n90 = _wsum(vf, BETA_WIN)
    sx, sy = _wsum(x, BETA_WIN), _wsum(y, BETA_WIN)
    sxy, sxx = _wsum(x * y, BETA_WIN), _wsum(x * x, BETA_WIN)
    with np.errstate(divide="ignore", invalid="ignore"):
        den = n90 * sxx - sx * sx
        num = n90 * sxy - sx * sy
        beta = np.where((n90 >= BETA_MIN) & (den > 0), num / den, np.nan)
        # Step 3: h = mean US volume share over the last 90 days
        h = np.where(n90 > 0, _wsum(np.where(v, vs, 0.0), BETA_WIN) / n90, np.nan)
    beta = np.clip(beta, BETA_LO, BETA_HI)

    # Step 2 + 4: residual session sums over the lookback, beta of the formation date applied to every day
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
        zd = _z(D[t, cols])
        zt = _z(Th[t, cols])
        score = zd - zt
        k = max(MIN_LEG, int(np.floor(leg_frac * n + 1e-9)))
        order = np.argsort(-score, kind="stable")       # ties: lower column index first
        longs = cols[order[:k]]
        shorts = cols[order[::-1][:k]]
        out.append((int(t), longs, shorts, beta[t]))
    return out


def _z(a):
    m = a.mean()
    s = a.std()
    if not np.isfinite(s) or s <= 0:
        return np.zeros_like(a)
    return np.clip((a - m) / s, -WINSOR, WINSOR)


def target_weights(data, params):
    T, N = len(data.dates), len(data.instruments)
    jb = data.col(BTC)
    days, _ = _weekday(data.dates)
    hold_ok = _members(data) & np.asarray(data.listed, dtype=bool)
    W = np.zeros((T, N), dtype=float)
    for t, longs, shorts, beta in cohorts(data, params):
        w = np.zeros(N, dtype=float)
        w[longs] = 1.0 / longs.size
        w[shorts] = -1.0 / shorts.size
        net_beta = float(np.sum(w[longs] * beta[longs]) + np.sum(w[shorts] * beta[shorts]))
        w[jb] = -net_beta
        w *= COHORT_GROSS / np.abs(w).sum()
        end = int(np.searchsorted(days, days[t] + HOLD_DAYS, side="left"))
        # a coin that leaves the universe or stops being listed is closed for the rest of the hold (to cash)
        alive = np.logical_and.accumulate(hold_ok[t:end], axis=0)
        W[t:end] += np.where(alive, w[None, :], 0.0)
    gross = np.abs(W).sum(axis=1)
    over = gross > 1.0
    if over.any():                                   # floating-point rounding guard only
        W[over] /= gross[over][:, None]
    return W
