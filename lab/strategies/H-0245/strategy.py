import numpy as np

PARAMS = {"hold_days": 5, "z_threshold": 2.0}

# Card constants (not in signal.params, so not varied by G2)
SLOT_W = 0.20          # weight per event slot
N_HEDGE = 50           # hedge basket: best-liq_rank members without an open slot
SIG_LB = 63            # sigma over sessions t-63..t-1
SIG_MIN = 40           # at least 40 valid values
EST_LO, EST_HI, EST_MIN = 300, 11, 3   # established filer: >= 3 reaction sessions in t-300..t-11
YR_LO, YR_HI = 262, 242                # unscheduled: none in t-262..t-242
DUP_LO, DUP_HI = 5, 1                  # not a duplicate: none in t-5..t-1


def _prefix(x):
    """Cumulative sum along rows with a leading zero row: c[k] = sum of rows < k."""
    c = np.zeros((x.shape[0] + 1,) + x.shape[1:], dtype=np.float64)
    np.cumsum(x, axis=0, out=c[1:])
    return c


def _window_sum(c, lo, hi):
    """Sum over rows t-lo..t-hi (inclusive, clipped at row 0) for every t; c from _prefix."""
    T = c.shape[0] - 1
    t = np.arange(T)
    b = np.clip(t - hi + 1, 0, T)
    a = np.clip(t - lo, 0, T)
    a = np.minimum(a, b)
    return c[b] - c[a]


def reaction_z(ret_co, ret_oc, valid, member):
    """Market-adjusted close-to-close return over its 63-session (t-63..t-1) std."""
    r = (1.0 + ret_co.astype(np.float64)) * (1.0 + ret_oc.astype(np.float64)) - 1.0
    ok_r = valid & np.isfinite(r)
    r = np.where(ok_r, r, np.nan)
    in_mkt = ok_r & member
    cnt = in_mkt.sum(axis=1)
    tot = np.where(in_mkt, r, 0.0).sum(axis=1)
    mkt = np.full(r.shape[0], np.nan)
    np.divide(tot, cnt, out=mkt, where=cnt > 0)
    adj = r - mkt[:, None]
    ok = np.isfinite(adj)
    x = np.where(ok, adj, 0.0)
    n = _window_sum(_prefix(ok.astype(np.float64)), SIG_LB, 1)
    s1 = _window_sum(_prefix(x), SIG_LB, 1)
    s2 = _window_sum(_prefix(x * x), SIG_LB, 1)
    enough = n >= SIG_MIN
    nn = np.where(enough, n, 2.0)
    var = (s2 - s1 * s1 / nn) / (nn - 1.0)
    sigma = np.sqrt(np.maximum(var, 0.0))
    good = enough & (sigma > 0) & ok
    z = np.full(r.shape, np.nan)
    np.divide(adj, sigma, out=z, where=good)
    return z


def event_core(ret_co, ret_oc, valid, member, tradable, ea, z_threshold):
    """(T, N) event mask and side (+1/-1) after the close of each session."""
    E = (ea == 1.0)                       # NaN compares False: NaN counts as 0
    T = E.shape[0]
    cE = _prefix(E.astype(np.float64))
    established = _window_sum(cE, EST_LO, EST_HI) >= EST_MIN
    year_ago = _window_sum(cE, YR_LO, YR_HI)
    recent = _window_sum(cE, DUP_LO, DUP_HI)
    # The year-ago window must lie inside the firm's observed Item 2.02 history:
    # the firm had a reaction session on or before row t-242 (with none in t-262..t-242
    # this means one before t-262, so pre-2004 zeros never read as "no release").
    t = np.arange(T)
    firm_hist = cE[np.clip(t - YR_HI + 1, 0, T)] > 0
    z = reaction_z(ret_co, ret_oc, valid, member)
    big = np.isfinite(z) & (np.abs(z) >= float(z_threshold))
    mask = (E & established & (year_ago == 0) & firm_hist
            & (recent == 0) & member & tradable & big)
    side = np.where(mask, np.sign(np.nan_to_num(z)), 0.0)
    return mask, side


def build_book(ev, side, member, tradable, liq_rank, hold_days):
    """Market-neutral event slots with a liquid net hedge; NaN = keep position."""
    T, N = ev.shape
    hold = int(hold_days)
    W = np.full((T, N), np.nan)
    prev = np.zeros(N)
    open_row = np.full(N, -1, dtype=np.int64)
    slot_side = np.zeros(N)
    open_set = set()
    hedge_idx = np.zeros(0, dtype=np.int64)
    ev_rows = np.flatnonzero(ev.any(axis=1))
    ev_row_set = set(ev_rows.tolist())
    for t in range(T):
        changed = False
        # 1. close slots: hold elapsed (open at t0 -> closed at the open of t0+1+hold), left LIQ-500, not tradable
        if open_set:
            for j in sorted(open_set):
                if t - open_row[j] >= hold or not member[t, j] or not tradable[t, j]:
                    open_set.discard(j)
                    slot_side[j] = 0.0
                    changed = True
        # 2. open (or restart) slots for today's events
        if t in ev_row_set:
            for j in np.flatnonzero(ev[t]):
                open_set.add(int(j))
                open_row[j] = t
                slot_side[j] = side[t, j]
                changed = True
        # 3. a hedge name that left LIQ-500 / is not tradable forces a hedge recompute
        if not changed and hedge_idx.size:
            if not np.all(member[t, hedge_idx] & tradable[t, hedge_idx]):
                changed = True
        if not changed:
            continue
        tgt = np.zeros(N)
        slots = np.array(sorted(open_set), dtype=np.int64)
        net_units = 0.0
        if slots.size:
            tgt[slots] = SLOT_W * slot_side[slots]
            net_units = float(slot_side[slots].sum())
        hedge_idx = np.zeros(0, dtype=np.int64)
        if net_units != 0.0:
            lr = liq_rank[t]
            cand = member[t] & tradable[t] & np.isfinite(lr)
            if slots.size:
                cand[slots] = False
            ci = np.flatnonzero(cand)
            if ci.size:
                order = ci[np.argsort(lr[ci], kind="stable")][:N_HEDGE]
                tgt[order] = -SLOT_W * net_units / order.size
                hedge_idx = order
        gross = np.abs(tgt).sum()
        if gross > 1.0:
            tgt = tgt / gross
        diff = tgt != prev
        if diff.any():
            W[t, diff] = tgt[diff]
            prev = tgt
    return W


def _inputs(data):
    uni = data.universe
    if uni is None:
        raise ValueError("H-0245 needs the LIQ-500 point-in-time universe")
    member = np.asarray(uni, dtype=bool)
    tradable = np.asarray(data.tradable, dtype=bool)
    listed = np.asarray(data.listed, dtype=bool)
    valid = listed & np.isfinite(data.close)
    ea = np.asarray(data.extras["ea_reaction_day"], dtype=np.float64)
    return member, tradable, valid, ea


def target_weights(data, params):
    member, tradable, valid, ea = _inputs(data)
    liq_rank = np.asarray(data.extras["liq_rank"], dtype=np.float64)
    ev, side = event_core(data.ret_co, data.ret_oc, valid, member, tradable, ea,
                          params["z_threshold"])
    return build_book(ev, side, member, tradable, liq_rank, params["hold_days"])
