"""H-0286 mechanism diagnostic: at a monthly decision a LIQ-500 member enters the long leg (top `top`
fraction of the model score, top fifth at the primary value) having not been in it at the previous
monthly decision; side +1. Same features, model and calendar as strategy.py (copied)."""
import numpy as np

from lab.framework.api import total_return_index
from lab.framework.ml import cs_rank, cs_zscore, forward_return, score_weights, stack, walk_forward

HORIZON = 21
RETRAIN_EVERY = 63
MIN_SCORED = 100
MAX_CARRY = 5
GBM_FIXED = {"num_leaves": 7, "learning_rate": 0.05, "min_child_samples": 2000,
             "subsample": 0.8, "colsample": 1.0}
MOM_LONG, MOM_SKIP, MOM_MIN_VALID = 252, 21, 230
BETA_WIN, BETA_MIN_PAIRS = 252, 200
MKT_WIN, VOL_WIN, ANNUAL = 252, 63, 252
DCREDIT_LAG = 63
CHUNK = 256


def ymd(dates):
    d = np.asarray(dates).astype("datetime64[D]")
    mon = d.astype("datetime64[M]")
    year = mon.astype("datetime64[Y]").astype(np.int64) + 1970
    month = mon.astype(np.int64) % 12 + 1
    day = (d - mon.astype("datetime64[D]")).astype(np.int64) + 1
    return year, month, day


def date_from_ymd(year, month, day):
    year = np.asarray(year, dtype=np.int64)
    month = np.asarray(month, dtype=np.int64)
    day = np.asarray(day, dtype=np.int64)
    mon = ((year - 1970) * 12 + (month - 1)).astype("datetime64[M]")
    return mon.astype("datetime64[D]") + (day - 1).astype("timedelta64[D]")


def weekday(d):
    return (np.asarray(d).astype("datetime64[D]").astype(np.int64) + 3) % 7


def good_friday(years):
    y = np.asarray(years, dtype=np.int64)
    a = y % 19
    b = y // 100
    c = y % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    n = h + l - 7 * m + 114
    easter = date_from_ymd(y, n // 31, n % 31 + 1)
    return easter - np.timedelta64(2, "D")


def memorial_day(years):
    y = np.asarray(years, dtype=np.int64)
    may31 = date_from_ymd(y, np.full_like(y, 5), np.full_like(y, 31))
    return may31 - weekday(may31).astype("timedelta64[D]")


def month_end_holidays(years):
    return np.sort(np.concatenate([good_friday(years), memorial_day(years)]))


def month_end_decisions(dates):
    d = np.asarray(dates).astype("datetime64[D]")
    T = d.shape[0]
    out = np.zeros(T, dtype=bool)
    if T == 0:
        return out
    year, _, _ = ymd(d)
    hol = month_end_holidays(np.arange(int(year.min()), int(year.max()) + 2))
    nxt = np.busday_offset(d, 1, roll="forward", holidays=hol)
    is_hol = np.isin(d, hol)
    primary = (nxt.astype("datetime64[M]") != d.astype("datetime64[M]")) & ~is_hol
    mid = d.astype("datetime64[M]").astype(np.int64)
    cs = np.cumsum(primary.astype(np.int64))
    starts = np.searchsorted(mid, mid, side="left")
    fallback = np.zeros(T, dtype=bool)
    for t in range(1, T):
        if mid[t] != mid[t - 1]:
            s = starts[t - 1]
            n_dec = cs[t - 1] - (cs[s - 1] if s > 0 else 0)
            if n_dec == 0:
                fallback[t] = True
    return primary | fallback


def cap_carry(x, max_carry=MAX_CARRY):
    x = np.asarray(x, dtype=np.float64)
    T = x.shape[0]
    fin = np.isfinite(x)
    prev = np.full(T, np.nan)
    prev[1:] = x[:-1]
    same = np.isfinite(prev) & (x == prev)
    change = fin & ~same
    idx = np.where(change, np.arange(T), -1)
    last = np.maximum.accumulate(idx) if T else idx
    age = np.arange(T) - last
    ok = fin & (last >= 0) & (age <= max_carry)
    return np.where(ok, x, np.nan)


def lagged_diff(x, lag):
    x = np.asarray(x, dtype=np.float64)
    out = np.full_like(x, np.nan)
    if x.shape[0] > lag:
        out[lag:] = x[lag:] - x[:-lag]
    return out


def window_compound(m, n):
    m = np.asarray(m, dtype=np.float64)
    out = np.full(m.shape[0], np.nan)
    if m.shape[0] >= n:
        w = np.lib.stride_tricks.sliding_window_view(np.log1p(m), n)
        out[n - 1:] = np.expm1(w.sum(axis=1))
    return out


def window_vol(m, n, annual=ANNUAL):
    m = np.asarray(m, dtype=np.float64)
    out = np.full(m.shape[0], np.nan)
    if m.shape[0] >= n:
        w = np.lib.stride_tricks.sliding_window_view(m, n)
        out[n - 1:] = w.std(axis=1, ddof=1) * np.sqrt(annual)
    return out


def daily_returns(tri, has_price):
    tri = np.asarray(tri)
    T, N = tri.shape
    r = np.full((T, N), np.nan, dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        r[1:] = (tri[1:] / tri[:-1] - 1.0).astype(np.float32)
    valid = np.zeros((T, N), dtype=bool)
    valid[1:] = has_price[1:] & has_price[:-1]
    valid &= np.isfinite(r)
    r[~valid] = np.nan
    return r, valid


def member_mean_return(r, valid, uni):
    mask = valid & uni
    s = np.where(mask, r, 0.0).sum(axis=1, dtype=np.float64)
    c = mask.sum(axis=1)
    out = np.full(r.shape[0], np.nan)
    np.divide(s, c, out=out, where=c > 0)
    return out


def _rollsum(x, n):
    cs = np.cumsum(x, axis=0, dtype=np.float64)
    out = np.full(cs.shape, np.nan)
    if cs.shape[0] >= n:
        out[n - 1] = cs[n - 1]
        out[n:] = cs[n:] - cs[:-n]
    return out


def stock_features(tri, has_price, r, valid, m):
    T, N = r.shape
    mom = np.full((T, N), np.nan, dtype=np.float32)
    beta = np.full((T, N), np.nan, dtype=np.float32)
    mfin = np.isfinite(m)
    x = np.where(mfin, m, 0.0)[:, None]
    span = MOM_LONG - MOM_SKIP
    for j0 in range(0, N, CHUNK):
        j1 = min(N, j0 + CHUNK)
        v = valid[:, j0:j1]
        if T > MOM_LONG:
            cnt = _rollsum(v.astype(np.float64), span)
            tri_c = np.asarray(tri[:, j0:j1], dtype=np.float64)
            hp = has_price[:, j0:j1]
            a = tri_c[MOM_LONG - MOM_SKIP:T - MOM_SKIP]
            b = tri_c[:T - MOM_LONG]
            ok = (hp[MOM_LONG - MOM_SKIP:T - MOM_SKIP] & hp[:T - MOM_LONG]
                  & (cnt[MOM_LONG - MOM_SKIP:T - MOM_SKIP] >= MOM_MIN_VALID))
            with np.errstate(divide="ignore", invalid="ignore"):
                val = a / b - 1.0
            ok &= np.isfinite(val)
            mom[MOM_LONG:, j0:j1] = np.where(ok, val, np.nan)
            del cnt, tri_c, a, b, ok, val
        pv = v & mfin[:, None]
        y = np.where(pv, r[:, j0:j1], 0.0).astype(np.float64)
        pf = pv.astype(np.float64)
        n = _rollsum(pf, BETA_WIN)
        sx = _rollsum(pf * x, BETA_WIN)
        sxx = _rollsum(pf * (x * x), BETA_WIN)
        sy = _rollsum(y, BETA_WIN)
        sxy = _rollsum(y * x, BETA_WIN)
        with np.errstate(divide="ignore", invalid="ignore"):
            cov = sxy / n - sx * sy / (n * n)
            var = sxx / n - (sx / n) ** 2
            b_ = cov / var
        okb = (n >= BETA_MIN_PAIRS) & (var > 0) & np.isfinite(b_)
        beta[:, j0:j1] = np.where(okb, b_, np.nan)
        del pv, y, pf, n, sx, sxx, sy, sxy, cov, var, b_, okb
    return mom, beta


def universe_of(data):
    uni = data.universe
    if uni is None:
        raise ValueError("H-0286 needs the point-in-time LIQ-500 universe (data.universe is None)")
    return np.asarray(uni, dtype=bool)


def build_features(data, uni):
    T, N = uni.shape
    vix_raw = data.series["fred_macro.VIXCLS"]
    daaa_raw = data.series["fred_moody_yields_1d.DAAA"]
    dbaa_raw = data.series["fred_moody_yields_1d.DBAA"]

    tri = total_return_index(data)
    has_price = np.asarray(data.listed, dtype=bool) & np.isfinite(np.asarray(data.close))
    r, valid = daily_returns(tri, has_price)
    m = member_mean_return(r, valid, uni)
    mom, beta = stock_features(tri, has_price, r, valid, m)
    del r, valid, tri, has_price

    with np.errstate(divide="ignore", invalid="ignore"):
        vix = np.log(cap_carry(vix_raw))
    spread = cap_carry(dbaa_raw) - cap_carry(daaa_raw)
    dcredit = lagged_diff(spread, DCREDIT_LAG)
    mkt_252 = window_compound(m, MKT_WIN)
    mkt_vol = window_vol(m, VOL_WIN)

    def date_level(v):
        return np.broadcast_to(np.asarray(v, dtype=np.float32)[:, None], (T, N))

    return [cs_zscore(mom, uni), cs_zscore(beta, uni),
            date_level(vix), date_level(dcredit), date_level(mkt_252), date_level(mkt_vol)]


def model_score(data, params, uni):
    X = stack(*build_features(data, uni))
    gbm_params = dict(GBM_FIXED)
    gbm_params["n_estimators"] = int(params["n_estimators"])
    return walk_forward(X, cs_rank(forward_return(data, HORIZON), uni), horizon=HORIZON, model="gbm",
                        params=gbm_params, retrain_every=RETRAIN_EVERY, universe=uni, seed=0)


def entries(long_leg, dec):
    """(T, N) bool: on decision rows, in the long leg now and not at the previous decision."""
    T = long_leg.shape[0]
    out = np.zeros(long_leg.shape, dtype=bool)
    prev = np.zeros(long_leg.shape[1], dtype=bool)
    for t in np.nonzero(dec)[0]:
        out[t] = long_leg[t] & ~prev
        prev = long_leg[t]
    return out


def events(data, params):
    uni = universe_of(data)
    score = model_score(data, params, uni)
    book = np.asarray(score_weights(score, uni, top=float(params["top"]), bottom=0.0,
                                    min_names=MIN_SCORED), dtype=np.float64)
    long_leg = np.nan_to_num(book, nan=0.0) > 0
    dec = month_end_decisions(data.dates)
    mask = entries(long_leg, dec) & uni & np.asarray(data.tradable, dtype=bool)
    return mask, None
