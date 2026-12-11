"""H-0270: tier-2 commercial-paper spread shocks into refinancing-dependent stocks (LIQ-500 ex banks).

Learned card: gbm on six features (three balance-sheet ratios, shock_z, level_z, shock_z x gap), label = within-date
rank of the 5-session forward return, trained on weekly decision dates (outside the year-end window), expanding
window, refit every 126 rows. Book: on shock-week decision dates with >= 100 scored stocks, long the top fifth and
short the bottom fifth, equal weight within a leg, beta-balanced leg sizes, held 5 sessions.
"""
import numpy as np
from lab.framework.api import total_return_index
from lab.framework.ml import cs_rank, cs_zscore, forward_return, score_weights, stack, walk_forward

PARAMS = {"n_estimators": 100, "shock_z": 0.75}

A2P2_KEY = "fred_cp_rates_1d.RIFSPPNA2P2D30NB"
AA_KEY = "fred_cp_rates_1d.RIFSPPNAAD30NB"
FUND_FIELDS = ("sf1_arq_debtc", "sf1_arq_debt", "sf1_arq_cashneq", "sf1_arq_assets", "sf1_arq_deposits")

WINDOW = 252            # trailing sessions for the sd / median of the spread, the return count and the beta
MIN_CHANGES = 200       # valid 5-session changes needed for the sd
CHANGE_LAG = 5          # shock_z uses s_t - s_(t-5)
MIN_RETURNS = 200       # valid daily returns of the last 252 for eligibility
MAX_FILING_AGE = 400    # calendar days since the latest filing
HORIZON = 5             # label horizon = purge = holding period
RETRAIN_EVERY = 126
MIN_SCORED = 100
LEG_FRACTION = 0.2
JAN_EXCLUDED_SESSIONS = 10
GBM_FIXED = {"num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 500, "subsample": 0.8}


# ----------------------------------------------------------------------------------------------- helpers

def _rolling_sum(x, n):
    """Trailing sum over the last n rows including row t (partial window at the start), along axis 0."""
    c = np.cumsum(x, axis=0, dtype=np.float64)
    out = c.copy()
    if c.shape[0] > n:
        out[n:] = c[n:] - c[:-n]
    return out


def _easter(years):
    """Gregorian Easter Sunday (anonymous algorithm): month and day arrays for integer years."""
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
    """Year, month (1..12), day (1..31) of datetime64[D] array d."""
    months = d.astype("datetime64[M]")
    year = d.astype("datetime64[Y]").astype(np.int64) + 1970
    month = months.astype(np.int64) % 12 + 1
    day = (d - months.astype("datetime64[D]")).astype(np.int64) + 1
    return year, month, day


def calendar_flags(dates):
    """(weekly, yearend) bool arrays from the dates of rows <= t only.

    weekly: row t is the last session of its calendar week. Friday by weekday arithmetic; a Thursday counts when the
    next day is an NYSE Friday holiday computable from the date (Good Friday, July 4 on a Friday, July 3 when July 4 is
    a Saturday). Other unscheduled Friday closures cannot be known and that week has no decision date.
    yearend: December, or one of the first ten sessions (rows) of January.
    """
    d = np.asarray(dates).astype("datetime64[D]")
    T = d.shape[0]
    dn = d.astype(np.int64)
    weekday = (dn + 3) % 7                      # Monday = 0 (1970-01-01 was a Thursday)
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
    """shock_z and level_z per row from the two CP rate series (already aligned by their clock)."""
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
    """(T, N) daily total return close-to-close, NaN where the stock has no price on t or t-1."""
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
    """(T, N) bool: LIQ-500 member, five fundamentals present, assets > 0, deposits not > 0, latest filing <= 400
    calendar days old (filing = last row where any of the five fields changed), >= 200 of the last 252 returns."""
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
    """The card's six features, (T, N, 6). Ratios and the product are z-scored across the eligible stocks."""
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
    """Everything up to the gbm score. Returns (score, elig, active, r)."""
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
    """Weekly decision date, outside the year-end window, |shock_z| >= threshold (both signs), >= 100 scored."""
    with np.errstate(invalid="ignore"):
        shock = weekly & ~yearend & np.isfinite(shock_z) & (np.abs(shock_z) >= float(threshold))
    return shock & (n_scored >= MIN_SCORED)


def legs(score, elig, active):
    """(T, N) leg membership: +1 top fifth, -1 bottom fifth on active rows (score_weights, 0 elsewhere)."""
    sw = np.asarray(score_weights(score, elig, top=LEG_FRACTION, bottom=LEG_FRACTION, min_names=MIN_SCORED),
                    dtype=np.float64)
    side = np.sign(np.nan_to_num(sw, nan=0.0))
    side[~active] = 0.0
    return side


def market_return(r, elig):
    """Equal-weighted mean daily return of the eligible stocks of each row."""
    ok = elig & np.isfinite(r)
    cnt = ok.sum(axis=1)
    tot = np.where(ok, r, 0.0).sum(axis=1)
    m = np.full(r.shape[0], np.nan)
    m[cnt > 0] = tot[cnt > 0] / cnt[cnt > 0]
    return m


def betas(r, m, t, cols):
    """252-session beta of each column in cols on m, rows t-251..t, pairwise valid observations."""
    lo = max(0, t - WINDOW + 1)
    R = r[lo:t + 1][:, cols]
    M = m[lo:t + 1][:, None]
    ok = np.isfinite(R) & np.isfinite(M)
    n = ok.sum(axis=0).astype(np.float64)
    Rz = np.where(ok, R, 0.0)
    Mz = np.where(ok, M, 0.0)
    sr = Rz.sum(axis=0)
    sm = Mz.sum(axis=0)
    srm = (Rz * Mz).sum(axis=0)
    smm = (Mz * Mz).sum(axis=0)
    out = np.full(len(cols), np.nan)
    good = n >= 2
    cov = srm[good] - sr[good] * sm[good] / n[good]
    var = smm[good] - sm[good] * sm[good] / n[good]
    with np.errstate(invalid="ignore", divide="ignore"):
        out[good] = np.where(var > 0, cov / var, np.nan)
    return out


def leg_sizes(beta_long, beta_short):
    """Gross of the long and short legs: w_long = b_s / (b_l + b_s), w_short = b_l / (b_l + b_s).
    Mean betas use the available betas (missing betas = the leg mean). If a leg mean beta is missing or not
    positive the ratio is undefined and the legs fall back to 0.5 / 0.5."""
    bl = np.nanmean(beta_long) if np.any(np.isfinite(beta_long)) else np.nan
    bs = np.nanmean(beta_short) if np.any(np.isfinite(beta_short)) else np.nan
    if not (np.isfinite(bl) and np.isfinite(bs) and bl > 0 and bs > 0):
        return 0.5, 0.5
    return bs / (bl + bs), bl / (bl + bs)


def flat_rows(weekly, active):
    """Weekly decision dates that are not active and on which no position is open (no entry in the previous
    HORIZON - 1 rows): the book is flat there already, the zero row only records the decision 'cash'."""
    T = active.shape[0]
    c = np.concatenate([[0], np.cumsum(active.astype(np.int64))])
    t = np.arange(T)
    recent = c[t] - c[np.maximum(t - (HORIZON - 1), 0)]       # entries in rows t-4 .. t-1
    return weekly & ~active & (recent == 0)


def book(side, active, r, elig, weekly):
    """Target weights: legs on active rows, zero 5 rows after an entry unless a new active row came first, zero on
    weekly decision dates while flat, NaN (hold) elsewhere."""
    T, N = side.shape
    w = np.full((T, N), np.nan)
    w[flat_rows(weekly, active)] = 0.0
    act = np.nonzero(active)[0]
    if act.size == 0:
        return w
    m = market_return(r, elig)
    for j, t in enumerate(act):
        row = np.zeros(N)
        lc = np.nonzero(side[t] > 0)[0]
        sc = np.nonzero(side[t] < 0)[0]
        if lc.size and sc.size:
            wl, ws = leg_sizes(betas(r, m, t, lc), betas(r, m, t, sc))
            row[lc] = wl / lc.size
            row[sc] = -ws / sc.size
        w[t] = row
        exit_row = t + HORIZON
        nxt = act[j + 1] if j + 1 < act.size else T + HORIZON + 1
        if exit_row < T and nxt > exit_row:
            w[exit_row] = 0.0
    return w


def target_weights(data, params):
    score, elig, active, r, weekly = model_scores(data, params)
    side = legs(score, elig, active)
    return book(side, active, r, elig, weekly)
