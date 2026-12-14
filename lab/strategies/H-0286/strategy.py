"""H-0286: VIX and credit stress time momentum crashes, learned.

LIQ-500 long-only, monthly decision after the close of the last XNYS session of each month, LightGBM
(framework `gbm`, walk-forward, expanding window, refit every 63 rows) on six features:
mom_12_1 and beta_252 (z-scored across members), log VIX, 63-session change of the Baa-Aaa spread,
past-year and 63-session volatility of the equal-weight member return (raw, date level).
Book: top `top` fraction of the scored members, equal weight, flat with fewer than 100 scored members.
"""
import numpy as np

from lab.framework.api import only_on, total_return_index
from lab.framework.ml import cs_rank, cs_zscore, forward_return, score_weights, stack, walk_forward

PARAMS = {"n_estimators": 100, "top": 0.2}

# Fixed by the card (not grid parameters).
HORIZON = 21                 # label: next open to the open 21 sessions later; purge 21 rows
RETRAIN_EVERY = 63           # ml.retrain_every_days
MIN_SCORED = 100             # fewer scored members -> flat book
MAX_CARRY = 5                # FRED / Moody's values carried forward for at most 5 sessions
GBM_FIXED = {"num_leaves": 7, "learning_rate": 0.05, "min_child_samples": 2000,
             "subsample": 0.8, "colsample": 1.0}
MOM_LONG, MOM_SKIP, MOM_MIN_VALID = 252, 21, 230
BETA_WIN, BETA_MIN_PAIRS = 252, 200
MKT_WIN, VOL_WIN, ANNUAL = 252, 63, 252
DCREDIT_LAG = 63
CHUNK = 256                  # columns per block in the stock-feature loop (memory)


# ----------------------------------------------------------------------------------------------
# calendar
# ----------------------------------------------------------------------------------------------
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
    """Monday = 0 ... Sunday = 6 (day 0 of the epoch was a Thursday)."""
    return (np.asarray(d).astype("datetime64[D]").astype(np.int64) + 3) % 7


def good_friday(years):
    """Anonymous Gregorian computus: Easter Sunday minus two days."""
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
    """Last Monday of May."""
    y = np.asarray(years, dtype=np.int64)
    may31 = date_from_ymd(y, np.full_like(y, 5), np.full_like(y, 31))
    return may31 - weekday(may31).astype("timedelta64[D]")


def month_end_holidays(years):
    """The only XNYS full-day holidays that can fall on the last weekday of a month."""
    return np.sort(np.concatenate([good_friday(years), memorial_day(years)]))


def month_end_decisions(dates):
    """Bool (T,): row t is the last XNYS session of its month, from the date of row t alone.

    Primary rule: the next weekday that is not Good Friday / Memorial Day lies in another month.
    Fallback (unforeseen closures): if a month had no primary decision row, decide on the first
    session of the next month (uses only rows <= t).
    """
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


# ----------------------------------------------------------------------------------------------
# date-level inputs
# ----------------------------------------------------------------------------------------------
def cap_carry(x, max_carry=MAX_CARRY):
    """NaN where a value has been carried forward more than `max_carry` sessions.

    The series arrive carried forward without value dates, so a carried value is detected as an
    unchanged value: age = rows since the value last changed (0 on the row it first appears)."""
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
    """(T,) compounded return over the last n rows (all n values finite)."""
    m = np.asarray(m, dtype=np.float64)
    out = np.full(m.shape[0], np.nan)
    if m.shape[0] >= n:
        w = np.lib.stride_tricks.sliding_window_view(np.log1p(m), n)
        out[n - 1:] = np.expm1(w.sum(axis=1))          # NaN if any value in the window is NaN
    return out


def window_vol(m, n, annual=ANNUAL):
    """(T,) sample std (ddof=1) over the last n rows (all finite), annualized with sqrt(annual)."""
    m = np.asarray(m, dtype=np.float64)
    out = np.full(m.shape[0], np.nan)
    if m.shape[0] >= n:
        w = np.lib.stride_tricks.sliding_window_view(m, n)
        out[n - 1:] = w.std(axis=1, ddof=1) * np.sqrt(annual)
    return out


# ----------------------------------------------------------------------------------------------
# stock-level inputs
# ----------------------------------------------------------------------------------------------
def daily_returns(tri, has_price):
    """Close-to-close total return and its validity (price on both days, finite)."""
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
    """(T,) equal-weight mean daily total return of that day's members with a valid return."""
    mask = valid & uni
    s = np.where(mask, r, 0.0).sum(axis=1, dtype=np.float64)
    c = mask.sum(axis=1)
    out = np.full(r.shape[0], np.nan)
    np.divide(s, c, out=out, where=c > 0)
    return out


def _rollsum(x, n):
    """Sum over the last n rows along axis 0 (float64); NaN where fewer than n rows exist."""
    cs = np.cumsum(x, axis=0, dtype=np.float64)
    out = np.full(cs.shape, np.nan)
    if cs.shape[0] >= n:
        out[n - 1] = cs[n - 1]
        out[n:] = cs[n:] - cs[:-n]
    return out


def stock_features(tri, has_price, r, valid, m):
    """mom_12_1 and beta_252 (T, N) float32, computed in column blocks."""
    T, N = r.shape
    mom = np.full((T, N), np.nan, dtype=np.float32)
    beta = np.full((T, N), np.nan, dtype=np.float32)
    mfin = np.isfinite(m)
    x = np.where(mfin, m, 0.0)[:, None]
    span = MOM_LONG - MOM_SKIP                       # 231 returns: rows t-251 .. t-21
    for j0 in range(0, N, CHUNK):
        j1 = min(N, j0 + CHUNK)
        v = valid[:, j0:j1]
        # (1) mom_12_1 = TRI[t-21] / TRI[t-252] - 1, at least 230 valid returns in between
        if T > MOM_LONG:
            cnt = _rollsum(v.astype(np.float64), span)          # cnt[s]: valid returns s-230 .. s
            tri_c = np.asarray(tri[:, j0:j1], dtype=np.float64)
            hp = has_price[:, j0:j1]
            a = tri_c[MOM_LONG - MOM_SKIP:T - MOM_SKIP]          # row t-21 for t = 252 .. T-1
            b = tri_c[:T - MOM_LONG]                             # row t-252
            ok = (hp[MOM_LONG - MOM_SKIP:T - MOM_SKIP] & hp[:T - MOM_LONG]
                  & (cnt[MOM_LONG - MOM_SKIP:T - MOM_SKIP] >= MOM_MIN_VALID))
            with np.errstate(divide="ignore", invalid="ignore"):
                val = a / b - 1.0
            ok &= np.isfinite(val)
            mom[MOM_LONG:, j0:j1] = np.where(ok, val, np.nan)
            del cnt, tri_c, a, b, ok, val
        # (2) beta_252 = OLS slope of r_i on m over the last 252 rows, at least 200 valid pairs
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


# ----------------------------------------------------------------------------------------------
# features, model, book
# ----------------------------------------------------------------------------------------------
def universe_of(data):
    uni = data.universe
    if uni is None:
        raise ValueError("H-0286 needs the point-in-time LIQ-500 universe (data.universe is None)")
    return np.asarray(uni, dtype=bool)


def build_features(data, uni):
    """The card's six features as a list of (T, N) arrays, rows <= t only."""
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


def apply_exits(w, dec, book, gone):
    """Between decisions: a held stock (weight > 0 at the last decision) that is gone on row t
    (left the universe, not listed or no close price on row t) gets target 0; everything else
    stays NaN (keep), and a 0 stays 0 until the next decision."""
    T = w.shape[0]
    last = np.maximum.accumulate(np.where(dec, np.arange(T), -1))
    has_last = last >= 0
    held = np.zeros(w.shape, dtype=bool)
    held[has_last] = np.nan_to_num(book[last[has_last]], nan=0.0) > 0
    exit_ = held & gone & ~dec[:, None]
    w = np.array(w, dtype=np.float64, copy=True)
    w[exit_] = 0.0
    return w


def target_weights(data, params):
    uni = universe_of(data)
    score = model_score(data, params, uni)
    book = np.asarray(score_weights(score, uni, top=float(params["top"]), bottom=0.0,
                                    min_names=MIN_SCORED), dtype=np.float64)
    book = np.where(np.isfinite(book), book, 0.0)          # decision rows: no score -> not held
    dec = month_end_decisions(data.dates)
    w = np.asarray(only_on(dec, book), dtype=np.float64)
    trading = np.asarray(data.listed, dtype=bool) & np.isfinite(np.asarray(data.close))
    gone = ~uni | ~trading                                  # left the universe or no trade on row t
    return apply_exits(w, dec, book, gone)
