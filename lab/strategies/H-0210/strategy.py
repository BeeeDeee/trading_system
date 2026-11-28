"""H-0210: Merton convexity in credit-news diffusion, learned (LIQ-500 ex banks).

Weekly decision rows (first trading day of each week). Date-level credit shock = 5-row change of the
Moody's Baa-Aaa spread (as aligned by the framework clock), residual to the equal-weight LIQ-500 return
over the 5 rows the aligned spread covers, scaled by the residual std over the trailing 260 weekly rows.
Stock features: z(lev), z(vol), z(cov), raw shock and the three products. gbm walk-forward score
(5-day label, refit every 126 rows, expanding window). Book only on shock weeks: long top fifth /
short bottom fifth, beta-balanced leg sizes, held to the next weekly decision row.
"""
import numpy as np
from lab.framework.api import period_starts, total_return_index
from lab.framework.ml import cs_rank, cs_zscore, forward_return, stack, walk_forward

PARAMS = {"n_estimators": 100, "shock_z": 1.0}

# fixed by the card (not grid parameters)
HORIZON = 5
RETRAIN_EVERY = 126
CS_STEP = 5            # dCS = CS[t] - CS[t-5]; M over rows t-5..t-1
SHOCK_WINDOW = 260     # trailing weekly decision rows
SHOCK_MIN = 104
VOL_WINDOW = 252
VOL_MIN = 200
BETA_WINDOW = 252
BETA_MIN = 200
COV_LO = -10.0
COV_HI = 50.0
MIN_SCORED = 100
LEG_LO = 0.3
LEG_HI = 0.7
GBM_FIXED = {"num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 200,
             "subsample": 0.8, "colsample": 0.8}
RIDGE_FIXED = {"alpha": 1.0}


# ----------------------------------------------------------------------------------------------
# helpers (pure functions, tested on hand-made inputs)

def decision_rows(dates):
    """Row indices of the first trading day of each week (point-in-time)."""
    days = np.asarray(period_starts(dates, "W"))
    if days.dtype == bool:
        return np.flatnonzero(days)
    if np.issubdtype(days.dtype, np.integer):
        return days.astype(np.int64)
    return np.flatnonzero(np.isin(dates, days))


def daily_returns(data):
    """Close-to-close total return of each row; NaN where the stock has no valid price."""
    r = (1.0 + data.ret_co.astype(np.float64)) * (1.0 + data.ret_oc.astype(np.float64)) - 1.0
    valid = np.asarray(data.listed, dtype=bool) & np.isfinite(data.close) & np.isfinite(r)
    return np.where(valid, r, np.nan)


def market_return(r, uni):
    """Equal-weight mean daily return of the point-in-time members of each row (NaN if none)."""
    ok = uni & np.isfinite(r)
    n = ok.sum(axis=1)
    s = np.where(ok, r, 0.0).sum(axis=1)
    out = np.full(r.shape[0], np.nan)
    out[n > 0] = s[n > 0] / n[n > 0]
    return out


def credit_shock(cs, m, D):
    """Date-level shock on each decision row D[k] (NaN when not computable).

    dCS[t] = CS[t] - CS[t-5]; M[t] = compounded EW member return over rows t-5..t-1 (close t-6 to close
    t-1). On decision row k: b = OLS slope (with intercept) of dCS on M over decision rows k-259..k
    (>= 104 valid pairs), e = dCS - b*M, shock = e / std(dCS - b*M over the same rows, ddof=1).
    """
    K = len(D)
    dcs = np.full(K, np.nan)
    mm = np.full(K, np.nan)
    for k in range(K):
        t = int(D[k])
        if t >= CS_STEP:
            dcs[k] = cs[t] - cs[t - CS_STEP]
            win = m[t - CS_STEP:t]
            if np.all(np.isfinite(win)):
                mm[k] = np.prod(1.0 + win) - 1.0
    shock = np.full(K, np.nan)
    ok = np.isfinite(dcs) & np.isfinite(mm)
    for k in range(K):
        if not ok[k]:
            continue
        lo = max(0, k - SHOCK_WINDOW + 1)
        sel = ok[lo:k + 1]
        if sel.sum() < SHOCK_MIN:
            continue
        y = dcs[lo:k + 1][sel]
        x = mm[lo:k + 1][sel]
        xc = x - x.mean()
        sxx = float(np.dot(xc, xc))
        if sxx <= 0.0:
            continue
        b = float(np.dot(xc, y - y.mean())) / sxx
        resid = y - b * x
        sd = float(np.std(resid, ddof=1))
        if not np.isfinite(sd) or sd <= 0.0:
            continue
        shock[k] = (dcs[k] - b * mm[k]) / sd
    return shock


def window_sums(x, D, w):
    """Sum of x over rows D[k]-w+1..D[k] (shorter at the start), for each decision row."""
    C = np.cumsum(x, axis=0)
    hi = C[D]
    lo_idx = D - w
    lo = C[np.maximum(lo_idx, 0)]
    lo[lo_idx < 0] = 0.0
    return hi - lo


def rolling_vol_beta(r, m, D):
    """252-session std of daily total returns (>= 200 valid) and beta to the EW member return."""
    valid = np.isfinite(r)
    r0 = np.where(valid, r, 0.0)
    n = window_sums(valid.astype(np.float64), D, VOL_WINDOW)
    s1 = window_sums(r0, D, VOL_WINDOW)
    s2 = window_sums(r0 * r0, D, VOL_WINDOW)
    with np.errstate(invalid="ignore", divide="ignore"):
        var = (s2 - s1 * s1 / n) / (n - 1.0)
    vol = np.where(n >= VOL_MIN, np.sqrt(np.maximum(var, 0.0)), np.nan)
    del s1, s2

    pv = valid & np.isfinite(m)[:, None]
    m2 = np.broadcast_to(np.where(np.isfinite(m), m, 0.0)[:, None], r.shape)
    x0 = np.where(pv, r, 0.0)
    y0 = np.where(pv, m2, 0.0)
    nb = window_sums(pv.astype(np.float64), D, BETA_WINDOW)
    sx = window_sums(x0, D, BETA_WINDOW)
    sy = window_sums(y0, D, BETA_WINDOW)
    syy = window_sums(y0 * y0, D, BETA_WINDOW)
    sxy = window_sums(x0 * y0, D, BETA_WINDOW)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sxy - sx * sy / nb
        vary = syy - sy * sy / nb
        beta = cov / vary
    beta = np.where((nb >= BETA_MIN) & (vary > 0), beta, np.nan)
    return vol, beta


def anchored_mcap(mc, tri, D):
    """sf1_arq_marketcap at its last change, grown by the stock's total return since the filing date.

    The value first becomes visible on row a (day after the filing); the filing-date close is row a-1.
    """
    T = mc.shape[0]
    fin = np.isfinite(mc)
    prev = np.empty_like(mc)
    prev[0] = np.nan
    prev[1:] = mc[:-1]
    changed = fin & (~np.isfinite(prev) | (mc != prev))
    rows = np.where(changed, np.arange(T, dtype=np.int32)[:, None], np.int32(-1))
    anchor = np.maximum.accumulate(rows, axis=0)[D]
    base = np.maximum(anchor - 1, 0)
    tri_base = np.take_along_axis(tri, base, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = mc[D] * tri[D] / tri_base
    return np.where((anchor >= 0) & fin[D], out, np.nan)


def leverage(debt, mcap):
    with np.errstate(invalid="ignore", divide="ignore"):
        lev = debt / (debt + mcap)
    ok = np.isfinite(debt) & np.isfinite(mcap) & (mcap > 0) & (debt >= 0)
    return np.where(ok, lev, np.nan)


def coverage(ebit, intexp, debt):
    """ebit / intexp clipped to [-10, 50]; 50 when intexp is missing / <= 0 and debt is zero;
    missing when debt > 0 and intexp is missing (also when debt itself is missing)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.clip(ebit / intexp, COV_LO, COV_HI)   # ebit/0 -> +-inf -> clipped; 0/0 -> NaN
    nodebt_flag = (debt == 0) & ~(np.isfinite(intexp) & (intexp > 0))
    out = np.where(nodebt_flag, COV_HI, ratio)
    out = np.where(np.isfinite(debt), out, np.nan)
    out = np.where((debt > 0) & ~np.isfinite(intexp), np.nan, out)
    return out


def leg_members(score_row, member_row):
    """Indices (long, short) of the top and bottom fifth of the score among scored members;
    empty when fewer than MIN_SCORED members are scored. Ties broken by column order (stable)."""
    ok = np.isfinite(score_row) & member_row
    n = int(ok.sum())
    empty = np.zeros(0, dtype=np.int64)
    if n < MIN_SCORED:
        return empty, empty
    idx = np.flatnonzero(ok)
    order = idx[np.argsort(score_row[idx], kind="stable")]
    k = n // 5
    return order[n - k:], order[:k]


def leg_sizes(beta_row, long_idx, short_idx):
    """Long gross bS/(bL+bS), short gross bL/(bL+bS), each clipped to [0.3, 0.7];
    0.5/0.5 if a leg member's beta is missing or bL+bS <= 0."""
    bl = beta_row[long_idx]
    bs = beta_row[short_idx]
    if not (np.all(np.isfinite(bl)) and np.all(np.isfinite(bs))):
        return 0.5, 0.5
    bL = float(bl.mean())
    bS = float(bs.mean())
    if bL + bS <= 0:
        return 0.5, 0.5
    gl = min(max(bS / (bL + bS), LEG_LO), LEG_HI)
    gs = min(max(bL / (bL + bS), LEG_LO), LEG_HI)
    return gl, gs


def hold_and_exit(book, D, uni):
    """(T, N) targets: book rows on decision rows; between decision rows NaN (keep) except a held
    stock that is no longer a member on row t is set to 0 (closed at the next open)."""
    T, N = uni.shape
    W = np.full((T, N), np.nan)
    if len(D) == 0:
        return W
    W[D] = book
    isdec = np.zeros(T, dtype=bool)
    isdec[D] = True
    kpos = np.full(T, -1, dtype=np.int64)
    kpos[D] = np.arange(len(D))
    last = np.maximum.accumulate(kpos)
    rows = np.flatnonzero(~isdec & (last >= 0))
    if len(rows):
        held = book[last[rows]]
        ex = (held != 0) & ~uni[rows]
        sub = W[rows]
        sub[ex] = 0.0
        W[rows] = sub
    return W


# ----------------------------------------------------------------------------------------------
# pipeline

def build_features(data):
    """Returns D, shock (K,), member (T,N), beta at D (K,N) and the seven-feature stack (T,N,7)."""
    uni = data.universe
    if uni is None:
        raise ValueError("H-0210 needs the point-in-time LIQ-500 universe")
    uni = np.asarray(uni, dtype=bool)
    T, N = uni.shape
    D = decision_rows(data.dates)

    cs = (data.series["fred_moody_yields_1d.DBAA"].astype(np.float64)
          - data.series["fred_moody_yields_1d.DAAA"].astype(np.float64))
    r = daily_returns(data)
    m = market_return(r, uni)
    shock = credit_shock(cs, m, D)

    vol, beta = rolling_vol_beta(r, m, D)
    del r
    tri = total_return_index(data).astype(np.float64)
    mcap = anchored_mcap(data.extras["sf1_arq_marketcap"].astype(np.float64), tri, D)
    del tri
    debt = data.extras["sf1_arq_debt"].astype(np.float64)[D]
    ebit = data.extras["sf1_art_ebit"].astype(np.float64)[D]
    intexp = data.extras["sf1_art_intexp"].astype(np.float64)[D]
    deposits = data.extras["sf1_arq_deposits"].astype(np.float64)[D]

    lev = leverage(debt, mcap)
    cov = coverage(ebit, intexp, debt)
    bank = np.isfinite(deposits) & (deposits > 0)
    elig = (uni[D] & ~bank & np.isfinite(lev) & np.isfinite(vol) & np.isfinite(cov)
            & np.isfinite(shock)[:, None])

    def full(x):
        out = np.full((T, N), np.nan, dtype=np.float32)
        out[D] = np.where(elig, x, np.nan)
        return out

    elig_full = np.zeros((T, N), dtype=bool)
    elig_full[D] = elig
    z_lev = cs_zscore(full(lev), elig_full)
    z_vol = cs_zscore(full(vol), elig_full)
    z_cov = cs_zscore(full(cov), elig_full)
    sh = full(np.broadcast_to(shock[:, None], elig.shape))
    X = stack(z_lev, z_vol, z_cov, sh, z_lev * sh, z_vol * sh, z_cov * sh)
    return D, shock, uni, beta, X


def label(data):
    return cs_rank(forward_return(data, HORIZON), data.universe)


def gbm_score(X, y, uni, params):
    p = dict(GBM_FIXED)
    p["n_estimators"] = int(params["n_estimators"])
    return walk_forward(X, y, horizon=HORIZON, model="gbm", params=p,
                        retrain_every=RETRAIN_EVERY, universe=uni)


def target_weights(data, params):
    D, shock, uni, beta, X = build_features(data)
    y = label(data)
    score = gbm_score(X, y, uni, params)
    del X, y
    shock_z = float(params["shock_z"])
    K = len(D)
    N = uni.shape[1]
    book = np.zeros((K, N))
    for k in range(K):
        if not (np.isfinite(shock[k]) and abs(shock[k]) >= shock_z):
            continue
        t = int(D[k])
        lg, sh = leg_members(score[t], uni[t])
        if len(lg) == 0:
            continue
        gl, gs = leg_sizes(beta[k], lg, sh)
        # (1 - 1e-12): keeps the float sum of |w| at or below 1 (gl + gs = 1 exactly in theory)
        book[k, lg] = gl * (1.0 - 1e-12) / len(lg)
        book[k, sh] = -gs * (1.0 - 1e-12) / len(sh)
    return hold_and_exit(book, D, uni)
