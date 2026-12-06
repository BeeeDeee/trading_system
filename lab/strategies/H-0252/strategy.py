"""H-0252 Overnight-daytime tug of war: LIQ-500, beta-tercile-matched long/short on the
frequency of negative daytime reversals, weekly decisions, four overlapping 4-week cohorts."""
import numpy as np

PARAMS = {"leg_frac": 0.2, "lookback_days": 21}

BETA_WINDOW = 252        # card: beta over the last 252 sessions
BETA_MIN_OBS = 200       # card: at least 200 valid sessions
VALID_FRAC = 0.8         # card: >= 80 % valid sessions in the NR window
LEG_GROSS = 0.125        # card: +0.125 long / -0.125 short per cohort
N_COHORTS = 4            # card: held until the open after the 4th following decision
EPS = 1e-12


def week_end_rows(dates):
    """Row t is the last session of its calendar week (Mon-Sun) if the next weekday
    (np.busday_offset, weekends only, exchange holidays ignored) is in a later week.
    Uses only the date of row t."""
    d = np.asarray(dates)
    nxt = np.busday_offset(d, 1, roll="backward")
    wk = (d.astype(np.int64) + 3) // 7          # 1970-01-01 is a Thursday -> Monday-based weeks
    wk_next = (nxt.astype(np.int64) + 3) // 7
    return wk_next != wk


def avg_pct_rank(v):
    """Percentile rank with average ranks for ties, scaled to (0, 1]: avg_rank / k."""
    v = np.asarray(v, dtype=np.float64)
    k = v.size
    if k == 0:
        return np.zeros(0)
    u, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
    inv = np.asarray(inv).reshape(-1)
    before = np.cumsum(cnt) - cnt
    avg = before + (cnt + 1) / 2.0
    return avg[inv] / k


def prepare(data):
    """Per-row inputs: validity, daily total return, NR flag, equal-weight member mean."""
    uni = data.universe
    if uni is None:
        raise ValueError("H-0252 needs the point-in-time LIQ-500 universe")
    uni = np.asarray(uni, dtype=bool)
    co = np.asarray(data.ret_co, dtype=np.float64)
    oc = np.asarray(data.ret_oc, dtype=np.float64)
    listed = np.asarray(data.listed, dtype=bool)
    close = np.asarray(data.close, dtype=np.float64)
    valid = listed & np.isfinite(close) & np.isfinite(co) & np.isfinite(oc)
    gross = (1.0 + np.where(valid, co, 0.0)) * (1.0 + np.where(valid, oc, 0.0))
    r = np.where(valid, gross - 1.0, np.nan)
    nr = valid & (co > 0) & (gross < 1.0)
    mv = uni & valid
    cnt = mv.sum(axis=1)
    s = np.where(mv, r, 0.0).sum(axis=1)
    m = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
    return uni, valid, r, nr, m


def select_legs(t, uni, valid, r, nr, m, lookback, leg_frac):
    """Long / short column indices of the cohort formed after the close of row t."""
    empty = np.zeros(0, dtype=np.int64)
    cols = np.flatnonzero(uni[t])
    if cols.size == 0:
        return empty, empty
    # (2) NR frequency over the last `lookback` sessions
    a = max(0, t - lookback + 1)
    v = valid[a:t + 1][:, cols]
    nv = v.sum(axis=0)
    nrc = (nr[a:t + 1][:, cols] & v).sum(axis=0)
    ok = nv >= VALID_FRAC * lookback - EPS
    freq = nrc / np.maximum(nv, 1)
    # (3) beta on the equal-weight member mean over the last 252 sessions
    b = max(0, t - BETA_WINDOW + 1)
    x = m[b:t + 1]
    mk = valid[b:t + 1][:, cols] & np.isfinite(x)[:, None]
    n = mk.sum(axis=0)
    nn = np.maximum(n, 1)
    xb = np.where(mk, x[:, None], 0.0)
    yb = np.where(mk, r[b:t + 1][:, cols], 0.0)
    mx = xb.sum(axis=0) / nn
    my = yb.sum(axis=0) / nn
    xc = np.where(mk, xb - mx, 0.0)
    yc = np.where(mk, yb - my, 0.0)
    sxx = (xc * xc).sum(axis=0)
    sxy = (xc * yc).sum(axis=0)
    ok &= (n >= BETA_MIN_OBS) & (sxx > 0)
    if not ok.any():
        return empty, empty
    ec = cols[ok]
    beta = sxy[ok] / sxx[ok]
    fe = freq[ok]
    ne = ec.size
    # (4) beta terciles by rank, NR-frequency percentile rank inside each
    order = np.argsort(beta, kind="stable")
    rank = np.empty(ne, dtype=np.int64)
    rank[order] = np.arange(ne)
    terc = (rank * 3) // ne
    is_long = np.zeros(ne, dtype=bool)
    is_short = np.zeros(ne, dtype=bool)
    for g in range(3):
        idx = np.flatnonzero(terc == g)
        if idx.size == 0:
            continue
        pr = avg_pct_rank(fe[idx])
        is_long[idx] = pr >= 1.0 - leg_frac - EPS
        is_short[idx] = pr <= leg_frac + EPS
    return ec[is_long], ec[is_short]


def target_weights(data, params):
    lookback = int(params["lookback_days"])
    leg_frac = float(params["leg_frac"])
    uni, valid, r, nr, m = prepare(data)
    listed = np.asarray(data.listed, dtype=bool)
    tradable = np.asarray(data.tradable, dtype=bool)
    delisting = np.asarray(data.delisting, dtype=bool)
    T, N = uni.shape
    W = np.full((T, N), np.nan)
    dec = np.flatnonzero(week_end_rows(data.dates))
    cohorts = []
    prev = -1
    for t in dec:
        # (6) held stocks that left LIQ-500, are delisted or not tradable -> 0 in every cohort
        bad = ~uni[t] | ~listed[t] | ~tradable[t] | delisting[prev + 1:t + 1].any(axis=0)
        # (5) cohort formed N_COHORTS decisions ago exits at the next open
        cohorts = cohorts[-(N_COHORTS - 1):]
        for c in cohorts:
            c[bad] = 0.0
        lo, sh = select_legs(t, uni, valid, r, nr, m, lookback, leg_frac)
        w = np.zeros(N)
        if lo.size:
            w[lo] += LEG_GROSS / lo.size
        if sh.size:
            w[sh] -= LEG_GROSS / sh.size
        cohorts.append(w)
        row = np.sum(cohorts, axis=0)
        g = np.abs(row).sum()
        if g > 1.0:              # float rounding only (4 x 0.25 = 1 at most)
            row = row / g
        W[t] = row
        prev = t
    return W
