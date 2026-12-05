import numpy as np
from lab.framework.api import total_return_index

PARAMS = {"habit_quarters": 3, "lead_days": 5}

HOLD = 5            # sessions per cohort (open t+1 .. open t+6)
SLOT = 0.10         # NAV per event stock
QUARTER = 63        # sessions per quarterly lag
RET_LB = 63         # price-control lookback
RECENT = 20         # skip if a release in t-20 .. t
YEAR_DAYS = 364     # predicted next same-quarter release = date(r) + 364 calendar days
P_LO, P_HI = 20.0, 80.0


def _day_ints(dates):
    return np.asarray(dates).astype("datetime64[D]").astype(np.int64)


def _shift(x, k, fill):
    """Row shift down by k >= 0 (value at t is x[t-k]); rows < k get `fill`."""
    out = np.full(x.shape, fill, dtype=x.dtype)
    if k == 0:
        out[:] = x
    elif k < x.shape[0]:
        out[k:] = x[:-k]
    return out


def compute_events(data, params):
    """(T, N) float side: +1 silent, -1 heavy, 0 no event. Rows <= t only."""
    hq = int(params["habit_quarters"])
    lead = int(params["lead_days"])
    ea = np.asarray(data.extras["ea_reaction_day"], dtype=np.float64)
    sn = np.asarray(data.extras["ins_sell_n_91d"], dtype=np.float64)
    sv91 = np.asarray(data.extras["ins_sell_value_91d"], dtype=np.float64)
    sv365 = np.asarray(data.extras["ins_sell_value_365d"], dtype=np.float64)
    uni = data.universe
    if uni is None:
        raise ValueError("H-0244 needs the LIQ-500 point-in-time universe")
    uni = np.asarray(uni, dtype=bool)
    T, N = ea.shape
    dint = _day_ints(data.dates)

    # (1) pre-release event date: first session with date >= date(r) + 364 - lead_days
    is_rel = ea == 1.0
    rr, cc = np.nonzero(is_rel)
    pre = np.zeros((T, N), dtype=bool)
    if rr.size:
        target = dint[rr] + (YEAR_DAYS - lead)
        tt = np.searchsorted(dint, target, side="left")
        ok = tt < T
        pre[tt[ok], cc[ok]] = True
    # skip if a release in sessions t-20 .. t
    cs = np.cumsum(is_rel.astype(np.int64), axis=0)
    recent = cs - _shift(cs, RECENT + 1, 0)
    pre &= recent == 0
    # insider inputs must be known at t and at all lags
    known = np.isfinite(sn) & np.isfinite(sv91) & np.isfinite(sv365)
    # (2) habitual seller: sn > 0 at t - 63k, k = 1..hq (lag before the first row = unknown)
    habit = np.ones((T, N), dtype=bool)
    for k in range(1, hq + 1):
        lag = _shift(sn, QUARTER * k, np.nan)
        known &= np.isfinite(lag)
        with np.errstate(invalid="ignore"):
            habit &= lag > 0
    cand = pre & known & habit & uni

    # (4) side
    with np.errstate(invalid="ignore"):
        silent = sn == 0
        heavy = (sn >= 1) & (sv91 >= 0.5 * sv365)
    cand &= silent | heavy

    # (3) price control: 63-session total return within the 20-80 pct band of LIQ-500 at t
    idx = np.asarray(total_return_index(data), dtype=np.float64)
    ret = np.full((T, N), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        ret[RET_LB:] = idx[RET_LB:] / idx[:-RET_LB] - 1.0
    ret[~np.isfinite(ret)] = np.nan
    rows = np.nonzero(cand.any(axis=1))[0]
    band = np.zeros((T, N), dtype=bool)
    if rows.size:
        m = np.where(uni[rows], ret[rows], np.nan)
        has = np.isfinite(m).any(axis=1)
        rows, m = rows[has], m[has]
        if rows.size:
            lo = np.nanpercentile(m, P_LO, axis=1)
            hi = np.nanpercentile(m, P_HI, axis=1)
            with np.errstate(invalid="ignore"):
                band[rows] = (m >= lo[:, None]) & (m <= hi[:, None])
    cand &= band

    side = np.zeros((T, N))
    side[cand & silent] = 1.0
    side[cand & heavy & ~silent] = -1.0
    return side


def target_weights(data, params):
    side = compute_events(data, params)
    uni = np.asarray(data.universe, dtype=bool)
    listed = np.asarray(data.listed, dtype=bool)
    member = uni & listed
    T, N = side.shape

    # cohort weights at their start row s: events SLOT*side, hedge equal weight on other members
    ev = side != 0
    net = SLOT * side.sum(axis=1)
    others = member & ~ev
    n_oth = others.sum(axis=1)
    hedge = np.where(n_oth > 0, -net / np.maximum(n_oth, 1), 0.0)
    coh = SLOT * side + others * hedge[:, None]
    coh[~ev.any(axis=1)] = 0.0

    # consecutive membership run ending at t (closed when leaving, never re-entered)
    run = np.zeros((T, N), dtype=np.int64)
    prev = np.zeros(N, dtype=np.int64)
    for t in range(T):
        prev = (prev + 1) * member[t]
        run[t] = prev

    w = np.zeros((T, N))
    for d in range(HOLD):
        w += _shift(coh, d, 0.0) * (run >= d + 1)

    gross = np.abs(w).sum(axis=1)
    scale = np.where(gross > 1.0, (1.0 - 1e-9) / np.maximum(gross, 1e-12), 1.0)
    return w * scale[:, None]
