import numpy as np

PARAMS = {"cohorts_per_phase": 4, "leg_quantile": 0.1}

WINDOW = 252          # sessions t-251..t for R12 and beta
MIN_VALID = 200       # minimum valid daily returns in the window
DEADLINE_MONTHS = (10, 12)

PRESSURE = 1
RELEASE = 2
FLAT = 3


def _deadline_targets(dates):
    """Last weekday of October and December for every year in the data (weekday arithmetic only)."""
    years = dates.astype("datetime64[Y]").astype(np.int64)      # years since 1970
    out = []
    for y in range(int(years[0]), int(years[-1]) + 1):
        for m in DEADLINE_MONTHS:
            # first day of the month after m (months since 1970), minus one day, rolled back to a weekday
            next_month = np.array([y * 12 + m], dtype=np.int64).astype("datetime64[M]")
            last_day = (next_month.astype("datetime64[D]").astype(np.int64) - 1).astype("datetime64[D]")
            out.append(np.busday_offset(last_day, 0, roll="backward")[0])
    return out


def schedule(dates, K):
    """(T,) int array: 0 = nothing, 1 = pressure decision, 2 = release decision, 3 = go flat.

    D (deadline row) = first data row on/after the last weekday of Oct/Dec.
    Pressure decisions: first data row on/after D_target - 5k weekdays, k = K..1 (holidays ignored).
    Release decisions: rows D + 5j (j = 0..K-1) counted in data sessions; flat at D + 5K.
    Conflict: release/flat rows of a deadline at or after the first pressure row of the next deadline are dropped.
    """
    dates = np.asarray(dates).astype("datetime64[D]")
    T = len(dates)
    act = np.zeros(T, dtype=np.int64)
    if T == 0:
        return act
    targets = _deadline_targets(dates)
    per_deadline = []
    for tgt in targets:
        first_pt = np.busday_offset(tgt, -5 * K, roll="backward")
        if first_pt < dates[0]:
            continue          # window starts before the data: skip this deadline entirely
        pres_rows = []
        for k in range(K, 0, -1):
            pt = np.busday_offset(tgt, -5 * k, roll="backward")
            r = int(np.searchsorted(dates, pt, side="left"))
            pres_rows.append(r)
        d_row = int(np.searchsorted(dates, tgt, side="left"))
        rel_rows = [d_row + 5 * j for j in range(K)]
        flat_row = d_row + 5 * K
        per_deadline.append((pres_rows, rel_rows, flat_row))
    for i, (pres_rows, rel_rows, flat_row) in enumerate(per_deadline):
        cutoff = None
        if i + 1 < len(per_deadline):
            cutoff = min(per_deadline[i + 1][0])
        for r in pres_rows:
            if r < T:
                act[r] = PRESSURE
        for r in rel_rows:
            if r < T and (cutoff is None or r < cutoff) and act[r] != PRESSURE:
                act[r] = RELEASE
        if flat_row < T and (cutoff is None or flat_row < cutoff) and act[flat_row] == 0:
            act[flat_row] = FLAT
    return act


def _daily_returns(data):
    r = (1.0 + np.asarray(data.ret_co, dtype=np.float64)) * (1.0 + np.asarray(data.ret_oc, dtype=np.float64)) - 1.0
    valid = np.isfinite(r) & np.asarray(data.listed, dtype=bool) & np.asarray(data.tradable, dtype=bool)
    return np.where(valid, r, 0.0), valid


def _legs(t, r, valid, mkt, mkt_ok, listed, members, q):
    """Loser and winner masks (N,) at decision row t."""
    N = r.shape[1]
    loser = np.zeros(N, dtype=bool)
    winner = np.zeros(N, dtype=bool)
    if t < WINDOW - 1:
        return loser, winner
    s0 = t - WINDOW + 1
    rw = r[s0:t + 1]
    vw = valid[s0:t + 1] & mkt_ok[s0:t + 1, None]
    mw = np.where(mkt_ok[s0:t + 1], mkt[s0:t + 1], 0.0)
    n = vw.sum(axis=0).astype(np.float64)
    elig = members[t] & listed[s0] & listed[t] & (n >= MIN_VALID)
    if not elig.any():
        return loser, winner
    # R12: compounded total daily return over the window
    r12 = np.prod(1.0 + rw, axis=0) - 1.0
    # beta: OLS slope on the equal-weighted member mean, over the stock's valid days
    vf = vw.astype(np.float64)
    nn = np.maximum(n, 1.0)
    M = mw[:, None] * vf
    mx = M.sum(axis=0) / nn
    my = (rw * vf).sum(axis=0) / nn
    sxy = (M * rw).sum(axis=0) / nn - mx * my
    sxx = (M * M).sum(axis=0) / nn - mx * mx
    with np.errstate(divide="ignore", invalid="ignore"):
        beta = sxy / sxx
    elig &= np.isfinite(beta) & (sxx > 0) & np.isfinite(r12)
    idx = np.flatnonzero(elig)
    ne = idx.size
    if ne == 0:
        return loser, winner
    order = np.argsort(beta[idx], kind="stable")
    brank = np.empty(ne, dtype=np.int64)
    brank[order] = np.arange(ne)
    terc = (brank * 3) // ne
    for g in range(3):
        gi = idx[terc == g]
        ng = gi.size
        if ng == 0:
            continue
        o = np.argsort(r12[gi], kind="stable")
        rk = np.empty(ng, dtype=np.int64)
        rk[o] = np.arange(ng)
        lo = rk < q * ng
        hi = (ng - 1 - rk) < q * ng
        both = lo & hi
        loser[gi[lo & ~both]] = True
        winner[gi[hi & ~both]] = True
    return loser, winner


def target_weights(data, params):
    K = int(params["cohorts_per_phase"])
    q = float(params["leg_quantile"])
    T = len(data.dates)
    N = len(data.instruments)
    act = schedule(data.dates, K)
    if data.universe is None:
        raise ValueError("H-0251 needs the LIQ-500 point-in-time universe")
    members = np.asarray(data.universe, dtype=bool)
    listed = np.asarray(data.listed, dtype=bool)
    r, valid = _daily_returns(data)
    mv = valid & members
    cnt = mv.sum(axis=1)
    mkt_ok = cnt > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        mkt = np.where(mkt_ok, (r * mv).sum(axis=1) / np.maximum(cnt, 1), 0.0)

    w = np.zeros((T, N), dtype=np.float64)
    for t in np.flatnonzero(act):
        a = act[t]
        if a == FLAT:
            continue
        loser, winner = _legs(t, r, valid, mkt, mkt_ok, listed, members, q)
        nl = int(loser.sum())
        nw = int(winner.sum())
        if nl == 0 or nw == 0:
            continue
        if a == PRESSURE:
            w[t, winner] = 0.5 / nw
            w[t, loser] = -0.5 / nl
        else:
            w[t, loser] = 0.5 / nl
            w[t, winner] = -0.5 / nw
    w[act == 0] = np.nan      # no decision: keep positions
    return w
