"""H-0260: release-to-periodic-report lag vs the firm's own habit, LIQ-500, long EARLY / short LATE.

All computations are causal: every lookup uses forward-filled row indexes over rows <= t.
"""
import numpy as np

PARAMS = {"delay_sessions": 5, "hold_days": 5}

# fixed rules of the card (not in signal.params)
MAX_RELEASE_GAP = 40      # R at most 40 sessions before F
REF_MIN = 230             # reference filing 230..275 sessions before F
REF_MAX = 275
SIDE_GROSS_CAP = 0.5
NAME_CAP = 0.10


def _ffill_idx(mask):
    """Row index of the most recent True at or before each row (-1 if none), per column."""
    T = mask.shape[0]
    rows = np.arange(T, dtype=np.int32)[:, None]
    idx = np.where(mask, rows, np.int32(-1)).astype(np.int32)
    np.maximum.accumulate(idx, axis=0, out=idx)
    return idx


def _changed(x):
    """True where x has a finite value that differs from the previous row (incl. NaN -> value)."""
    x = np.asarray(x, dtype=np.float64)
    ch = np.zeros(x.shape, dtype=bool)
    if x.shape[0] < 2:
        return ch
    prev = x[:-1]
    cur = x[1:]
    fin_c = np.isfinite(cur)
    fin_p = np.isfinite(prev)
    with np.errstate(invalid="ignore"):
        diff = cur != prev
    ch[1:] = fin_c & (~fin_p | diff)
    return ch


def filing_events(data, params):
    """EARLY (+1) / LATE (-1) filing events after the close of the filing session F.

    Returns (early, late) boolean (T, N) arrays.
    """
    delay = int(params["delay_sessions"])
    rev = data.extras["sf1_arq_revenue"]
    assets = data.extras["sf1_arq_assets"]
    ea = np.asarray(data.extras["ea_reaction_day"], dtype=np.float64)
    uni = data.universe
    if uni is None:
        raise ValueError("H-0260 needs the LIQ-500 point-in-time universe")
    uni = np.asarray(uni, dtype=bool)
    tradable = np.asarray(data.tradable, dtype=bool)

    T, N = ea.shape
    rows = np.arange(T, dtype=np.int32)[:, None]

    # (1) filing sessions
    filing = _changed(rev) | _changed(assets)

    # (2) release-to-filing lag
    with np.errstate(invalid="ignore"):
        ea1 = ea == 1.0
    last_ea = _ffill_idx(ea1)                       # most recent release at or before t
    last_fil = _ffill_idx(filing)
    prev_fil = np.full((T, N), -1, dtype=np.int32)  # previous filing strictly before t
    if T > 1:
        prev_fil[1:] = last_fil[:-1]
    lag_ok = (filing & (last_ea >= 0) & (rows - last_ea <= MAX_RELEASE_GAP)
              & (prev_fil <= last_ea))             # no other filing in the open interval (R, F)
    lag = np.where(lag_ok, rows - last_ea, -1).astype(np.int32)

    # (3) reference lag: latest filing with a defined lag 230..275 sessions before F
    last_lag = _ffill_idx(lag_ok)
    cand = np.full((T, N), -1, dtype=np.int32)
    if T > REF_MIN:
        cand[REF_MIN:] = last_lag[:-REF_MIN]        # latest defined-lag filing at or before F-230
    ref_ok = (cand >= 0) & (rows - cand <= REF_MAX)
    lag_ref = np.take_along_axis(lag, np.maximum(cand, 0), axis=0)

    # (4) relative delay, (5) events
    d = lag - lag_ref
    ok = lag_ok & ref_ok & uni & tradable
    early = ok & (d <= -delay)
    late = ok & (d >= delay)
    return early, late


def target_weights(data, params):
    hold = int(params["hold_days"])
    early, late = filing_events(data, params)
    T, N = early.shape
    rows = np.arange(T, dtype=np.int32)[:, None]

    uni = np.asarray(data.universe, dtype=bool)
    listed = np.asarray(data.listed, dtype=bool)
    inside = uni & listed

    # (6) open event positions: rows F .. F+hold-1 (enter at open F+1, exit at open F+1+hold),
    # dropped for good once the stock leaves LIQ-500 or stops being listed.
    ev = early | late
    last_ev = _ffill_idx(ev)
    side_at = np.where(early, 1, np.where(late, -1, 0)).astype(np.int8)
    side_last = np.take_along_axis(side_at, np.maximum(last_ev, 0), axis=0)
    last_out = _ffill_idx(~inside)
    active = (last_ev >= 0) & (rows - last_ev < hold) & (last_out < last_ev)

    longs = active & (side_last > 0)
    shorts = active & (side_last < 0)
    nl = longs.sum(axis=1)
    ns = shorts.sum(axis=1)
    wl = np.where(nl > 0, np.minimum(NAME_CAP, SIDE_GROSS_CAP / np.maximum(nl, 1)), 0.0)
    ws = np.where(ns > 0, np.minimum(NAME_CAP, SIDE_GROSS_CAP / np.maximum(ns, 1)), 0.0)
    w = longs * wl[:, None] - shorts * ws[:, None]

    # missing side -> equal-weight basket of the other LIQ-500 members, same gross
    basket = inside & ~active
    cnt = basket.sum(axis=1)
    gl = nl * wl
    gs = ns * ws
    only_long = (nl > 0) & (ns == 0) & (cnt > 0)
    only_short = (ns > 0) & (nl == 0) & (cnt > 0)
    per = np.zeros(T)
    per[only_long] = -gl[only_long] / cnt[only_long]
    per[only_short] = gs[only_short] / cnt[only_short]
    w = w + basket * per[:, None]
    return w.astype(np.float64)
