"""H-0270 mechanism events: on a shock-week weekly decision date (December and the first ten sessions of January
excluded, >= 100 scored stocks), the stocks entering the long leg (top fifth of the gbm score, side +1) or the short
leg (bottom fifth, side -1). Same feature and walk_forward pipeline as strategy.py (copied)."""
import numpy as np
from lab.framework.api import total_return_index
from lab.framework.ml import cs_rank, cs_zscore, forward_return, score_weights, stack, walk_forward

A2P2_KEY = "fred_cp_rates_1d.RIFSPPNA2P2D30NB"
AA_KEY = "fred_cp_rates_1d.RIFSPPNAAD30NB"
FUND_FIELDS = ("sf1_arq_debtc", "sf1_arq_debt", "sf1_arq_cashneq", "sf1_arq_assets", "sf1_arq_deposits")

WINDOW = 252
MIN_CHANGES = 200
CHANGE_LAG = 5
MIN_RETURNS = 200
MAX_FILING_AGE = 400
HORIZON = 5
RETRAIN_EVERY = 126
MIN_SCORED = 100
LEG_FRACTION = 0.2
JAN_EXCLUDED_SESSIONS = 10
GBM_FIXED = {"num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 500, "subsample": 0.8}


def _rolling_sum(x, n):
    c = np.cumsum(x, axis=0, dtype=np.float64)
    out = c.copy()
    if c.shape[0] > n:
        out[n:] = c[n:] - c[:-n]
    return out


def _easter(years):
    y = years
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
    q = h + l - 7 * m + 114
    return q // 31, (q % 31) + 1


def _ymd(d):
    months = d.astype("datetime64[M]")
    year = d.astype("datetime64[Y]").astype(np.int64) + 1970
    month = months.astype(np.int64) % 12 + 1
    day = (d - months.astype("datetime64[D]")).astype(np.int64) + 1
    return year, month, day


def calendar_flags(dates):
    d = np.asarray(dates).astype("datetime64[D]")
    T = d.shape[0]
    dn = d.astype(np.int64)
    weekday = (dn + 3) % 7
    nxt_n = dn + 1
    ny, nm, nd = _ymd(nxt_n.astype("datetime64[D]"))
    em, ed = _easter(ny)
    easter_n = ((ny - 1970) * 12 + (em - 1)).astype("datetime64[M]").astype("datetime64[D]").astype(np.int64) + ed - 1
    holiday_friday = (nxt_n == easter_n - 2) | ((nm == 7) & (nd == 4)) | ((nm == 7) & (nd == 3))
    weekly = (weekday == 4) | ((weekday == 3) & holiday_friday)

    _, month, _ = _ymd(d)
    months = d.astype("datetime64[M]").astype(np.int64)
    new_month = np.ones(T, dtype=bool)
    if T > 1:
        new_month[1:] = months[1:] != months[:-1]
    start = np.maximum.accumulate(np.where(new_month, np.arange(T), 0)) if T else np.zeros(0, dtype=np.int64)
    session_in_month = np.arange(T) - start + 1
    yearend = (month == 12) | ((month == 1) & (session_in_month <= JAN_EXCLUDED_SESSIONS))
    return weekly, yearend


def shock_state(a2p2, aa):
    s = np.asarray(a2p2, dtype=np.float64) - np.asarray(aa, dtype=np.float64)
    T = s.shape[0]
    chg = np.full(T, np.nan)
    if T > CHANGE_LAG:
        chg[CHANGE_LAG:] = s[CHANGE_LAG:] - s[:-CHANGE_LAG]
    ok = np.isfinite(chg)
    z = np.where(ok, chg, 0.0)
    n = _rolling_sum(ok.astype(np.float64), WINDOW)
    s1 = _rolling_sum(z, WINDOW)
    s2 = _rolling_sum(z * z, WINDOW)
    sd = np.full(T, np.nan)
    enough = n >= MIN_CHANGES
    var = (s2[enough] - s1[enough] * s1[enough] / n[enough]) / (n[enough] - 1.0)
    sd[enough] = np.sqrt(np.maximum(var, 0.0))
    sd[~(sd > 0)] = np.nan

    med = np.full(T, np.nan)
    if T > 0:
        padded = np.concatenate([np.full(WINDOW - 1, np.nan), s])
        win = np.lib.stride_tricks.sliding_window_view(padded, WINDOW)
        rows = np.nonzero(np.isfinite(sd) & np.isfinite(s))[0]
        if rows.size:
            med[rows] = np.nanmedian(win[rows], axis=1)
    shock_z = chg / sd
    level_z = (s - med) / sd
    return shock_z, level_z


def daily_returns(data):
    idx = np.asarray(total_return_index(data), dtype=np.float64)
    close = np.asarray(data.close, dtype=np.float64)
    T, N = idx.shape
    r = np.full((T, N), np.nan)
    if T > 1:
        prev = idx[:-1]
        ok = (np.isfinite(close[1:]) & np.isfinite(close[:-1]) & np.isfinite(idx[1:]) & np.isfinite(prev)
              & (prev > 0))
        r[1:] = np.where(ok, idx[1:] / np.where(ok, prev, 1.0) - 1.0, np.nan)
    return r


def eligibility(dates, universe, fund, r):
    T, N = universe.shape
    present = np.ones((T, N), dtype=bool)
    changed = np.zeros((T, N), dtype=bool)
    for x in fund:
        fin = np.isfinite(x)
        present &= fin
        ch = fin.copy()
        if T > 1:
            ch[1:] &= x[1:] != x[:-1]
        changed |= ch
    rows = np.arange(T, dtype=np.int32)[:, None]
    last = np.maximum.accumulate(np.where(changed, rows, np.int32(-1)), axis=0)
    dn = np.asarray(dates).astype("datetime64[D]").astype(np.int64)
    age = dn[:, None] - dn[np.maximum(last, 0)]
    fresh = (last >= 0) & (age <= MAX_FILING_AGE)
    del last, age, changed
    nret = _rolling_sum(np.isfinite(r).astype(np.float32), WINDOW)
    debtc, debt, cashneq, assets, deposits = fund
    with np.errstate(invalid="ignore"):
        elig = (np.asarray(universe, dtype=bool) & present & (assets > 0) & ~(deposits > 0) & fresh
                & (nret >= MIN_RETURNS))
    return elig


def features(fund, elig, shock_z, level_z):
    debtc, debt, cashneq, assets, deposits = fund
    with np.errstate(invalid="ignore", divide="ignore"):
        gap = np.where(elig, (debtc - cashneq) / assets, np.nan)
        sts = np.where(elig, np.where(debt == 0, 0.0, debtc / np.where(debt == 0, 1.0, debt)), np.nan)
        lev = np.where(elig, debt / assets, np.nan)
    gap_z = cs_zscore(gap.astype(np.float32), elig)
    sts_z = cs_zscore(sts.astype(np.float32), elig)
    lev_z = cs_zscore(lev.astype(np.float32), elig)
    del gap, sts, lev
    sz = np.where(elig, shock_z[:, None], np.nan).astype(np.float32)
    lz = np.where(elig, level_z[:, None], np.nan).astype(np.float32)
    prod = np.where(elig, np.asarray(gap_z, dtype=np.float64) * shock_z[:, None], np.nan).astype(np.float32)
    prod_z = cs_zscore(prod, elig)
    return stack(gap_z, sts_z, lev_z, sz, lz, prod_z)


def gbm_params(params):
    out = dict(GBM_FIXED)
    out["n_estimators"] = int(params["n_estimators"])
    return out


def model_scores(data, params):
    uni = data.universe
    if uni is None:
        raise ValueError("H-0270 needs the LIQ-500 point-in-time universe")
    uni = np.asarray(uni, dtype=bool)
    fund = [np.asarray(data.extras[k], dtype=np.float32) for k in FUND_FIELDS]
    shock_z, level_z = shock_state(data.series[A2P2_KEY], data.series[AA_KEY])
    weekly, yearend = calendar_flags(data.dates)
    r = daily_returns(data)
    elig = eligibility(data.dates, uni, fund, r)
    X = features(fund, elig, shock_z, level_z)
    del fund
    y = np.asarray(cs_rank(forward_return(data, HORIZON), elig), dtype=np.float32)
    train_rows = weekly & ~yearend
    y[~train_rows] = np.nan
    score = walk_forward(X, y, horizon=HORIZON, model="gbm", params=gbm_params(params),
                         retrain_every=RETRAIN_EVERY, universe=uni)
    del X, y
    score = np.asarray(score, dtype=np.float64)
    score[~elig] = np.nan
    n_scored = np.sum(np.isfinite(score) & elig, axis=1)
    active = active_rows(weekly, yearend, shock_z, n_scored, params["shock_z"])
    return score, elig, active, r, weekly


def active_rows(weekly, yearend, shock_z, n_scored, threshold):
    with np.errstate(invalid="ignore"):
        shock = weekly & ~yearend & np.isfinite(shock_z) & (np.abs(shock_z) >= float(threshold))
    return shock & (n_scored >= MIN_SCORED)


def legs(score, elig, active):
    sw = np.asarray(score_weights(score, elig, top=LEG_FRACTION, bottom=LEG_FRACTION, min_names=MIN_SCORED),
                    dtype=np.float64)
    side = np.sign(np.nan_to_num(sw, nan=0.0))
    side[~active] = 0.0
    return side


def events(data, params):
    score, elig, active, r, weekly = model_scores(data, params)
    side = legs(score, elig, active)
    uni = np.asarray(data.universe, dtype=bool)
    tradable = np.asarray(data.tradable, dtype=bool)
    mask = (side != 0) & uni & elig & tradable
    side_out = np.where(mask, side, 0.0)
    return mask, side_out
