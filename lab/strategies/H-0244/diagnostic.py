import numpy as np
from lab.framework.api import total_return_index

QUARTER = 63
RET_LB = 63
RECENT = 20
YEAR_DAYS = 364
P_LO, P_HI = 20.0, 80.0


def _shift(x, k, fill):
    out = np.full(x.shape, fill, dtype=x.dtype)
    if k == 0:
        out[:] = x
    elif k < x.shape[0]:
        out[k:] = x[:-k]
    return out


def _side(data, params):
    """Copy of strategy.compute_events: +1 silent, -1 heavy, 0 none (rows <= t only)."""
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
    dint = np.asarray(data.dates).astype("datetime64[D]").astype(np.int64)

    is_rel = ea == 1.0
    rr, cc = np.nonzero(is_rel)
    pre = np.zeros((T, N), dtype=bool)
    if rr.size:
        target = dint[rr] + (YEAR_DAYS - lead)
        tt = np.searchsorted(dint, target, side="left")
        ok = tt < T
        pre[tt[ok], cc[ok]] = True
    cs = np.cumsum(is_rel.astype(np.int64), axis=0)
    recent = cs - _shift(cs, RECENT + 1, 0)
    pre &= recent == 0
    known = np.isfinite(sn) & np.isfinite(sv91) & np.isfinite(sv365)
    habit = np.ones((T, N), dtype=bool)
    for k in range(1, hq + 1):
        lag = _shift(sn, QUARTER * k, np.nan)
        known &= np.isfinite(lag)
        with np.errstate(invalid="ignore"):
            habit &= lag > 0
    cand = pre & known & habit & uni
    with np.errstate(invalid="ignore"):
        silent = sn == 0
        heavy = (sn >= 1) & (sv91 >= 0.5 * sv365)
    cand &= silent | heavy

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


def events(data, params):
    side = _side(data, params)
    mask = (side != 0) & np.asarray(data.universe, dtype=bool) & np.asarray(data.tradable, dtype=bool)
    return mask, np.where(mask, side, 0.0)
