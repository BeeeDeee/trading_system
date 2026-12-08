"""H-0256: cash-backed earnings at the 10-Q/10-K filing, long side only.

LIQ-500 cap-weighted core (SF1 ART marketcap anchored at its latest change and grown by the stock's
total return since) plus 1 % slots, held hold_days sessions, in fresh filers whose TTM accrual ratio
(netinc - ncfo) / assets is at or below the leg_quantile quantile of all LIQ-500 members on that session.
Total slot weight S is capped at 20 % (slots scaled down equally); w = (1 - S) * core + slot.
"""
import numpy as np
from lab.framework.api import total_return_index

PARAMS = {"hold_days": 5, "leg_quantile": 0.2}

SLOT_WEIGHT = 0.01      # fixed by the card (not a parameter)
SLOT_CAP = 0.20         # fixed by the card (not a parameter)


def _changed(x):
    """(T, N) bool: value on row t differs from row t-1 (NaN == NaN counts as equal; NaN <-> value is a change).
    Row 0 is never a change."""
    out = np.zeros(x.shape, dtype=bool)
    if x.shape[0] > 1:
        a, b = x[1:], x[:-1]
        same = (a == b) | (np.isnan(a) & np.isnan(b))
        out[1:] = ~same
    return out


def _last_true_row(cond):
    """(T, N) int32: index of the latest row <= t where cond is True, -1 if none (forward fill of row index)."""
    T = cond.shape[0]
    rows = np.arange(T, dtype=np.int32)[:, None]
    idx = np.where(cond, rows, np.int32(-1))
    return np.maximum.accumulate(idx, axis=0)


def _row_quantile(a, valid, q):
    """Per-row quantile (numpy 'linear' definition) of a over the valid entries; NaN for rows without one."""
    vals = np.where(valid, a, np.inf)
    s = np.sort(vals, axis=1)
    n = valid.sum(axis=1)
    pos = q * (n - 1).astype(np.float64)
    lo = np.floor(pos).astype(np.int64)
    lo = np.clip(lo, 0, None)
    hi = np.minimum(lo + 1, np.maximum(n - 1, 0))
    frac = pos - lo
    v_lo = np.take_along_axis(s, lo[:, None], axis=1)[:, 0]
    v_hi = np.take_along_axis(s, hi[:, None], axis=1)[:, 0]
    with np.errstate(invalid="ignore"):
        thr = v_lo + frac * (v_hi - v_lo)
    thr = np.where(frac == 0.0, v_lo, thr)
    return np.where(n > 0, thr, np.nan)


def membership(data):
    uni = data.universe
    if uni is None:
        raise ValueError("H-0256 needs the LIQ-500 point-in-time universe (data.universe is None)")
    return np.asarray(uni, dtype=bool)


def accrual_ratio(data):
    """Rule (1): A = (netinc - ncfo) / assets, NaN if any input is NaN or assets <= 0."""
    ni = np.asarray(data.extras["sf1_art_netinc"], dtype=np.float64)
    cfo = np.asarray(data.extras["sf1_art_ncfo"], dtype=np.float64)
    at = np.asarray(data.extras["sf1_art_assets"], dtype=np.float64)
    valid = np.isfinite(ni) & np.isfinite(cfo) & np.isfinite(at) & (at > 0)
    at_safe = np.where(valid, at, 1.0)
    a = np.where(valid, (np.where(valid, ni, 0.0) - np.where(valid, cfo, 0.0)) / at_safe, np.nan)
    return a


def filing_rows(data, mem):
    """Rule (2): member on t and t-1 and the triple (netinc, ncfo, assets) differs from t-1."""
    ex = data.extras
    trip = (_changed(np.asarray(ex["sf1_art_netinc"], dtype=np.float64))
            | _changed(np.asarray(ex["sf1_art_ncfo"], dtype=np.float64))
            | _changed(np.asarray(ex["sf1_art_assets"], dtype=np.float64)))
    mem_prev = np.zeros_like(mem)
    mem_prev[1:] = mem[:-1]
    return mem & mem_prev & trip


def low_accrual_events(data, params):
    """Rule (3): filing row whose A is at or below the leg_quantile quantile of A over members with a valid A."""
    q = float(params["leg_quantile"])
    mem = membership(data)
    a = accrual_ratio(data)
    valid = mem & np.isfinite(a)
    thr = _row_quantile(a, valid, q)
    fil = filing_rows(data, mem)
    with np.errstate(invalid="ignore"):
        low = valid & (a <= thr[:, None])
    return fil & low


def core_weights(data, mem=None):
    """Rule (4): cap weights over members with a valid marketcap. C = marketcap (frozen at its latest change)
    x total-return growth from the close of the first session the value was usable to the close of t."""
    if mem is None:
        mem = membership(data)
    mc = np.asarray(data.extras["sf1_art_marketcap"], dtype=np.float64)
    fin = np.isfinite(mc)
    start = fin.copy()
    if mc.shape[0] > 1:
        start[1:] = fin[1:] & _changed(mc)[1:]
    anchor = _last_true_row(start)
    tri = np.asarray(total_return_index(data), dtype=np.float64)
    tri_anchor = np.take_along_axis(tri, np.clip(anchor, 0, None).astype(np.int64), axis=0)
    ok = mem & fin & (mc > 0) & (anchor >= 0) & np.isfinite(tri) & np.isfinite(tri_anchor) & (tri_anchor > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        cap = np.where(ok, mc * tri / np.where(ok, tri_anchor, 1.0), 0.0)
    cap = np.where(np.isfinite(cap) & (cap > 0), cap, 0.0)
    tot = cap.sum(axis=1)
    core = np.where(tot[:, None] > 0, cap / np.where(tot > 0, tot, 1.0)[:, None], 0.0)
    return core


def slot_active(data, events, mem, hold_days):
    """Rule (5): slot open on weight rows t..t+hold_days-1 after an event on row t (restart on a new event);
    closed (until a new event) from the first row the stock is not a member or not tradable."""
    T = events.shape[0]
    trad = np.asarray(data.tradable, dtype=bool)
    ev_last = _last_true_row(events)
    brk_last = _last_true_row(~mem | ~trad)
    rows = np.arange(T, dtype=np.int32)[:, None]
    return (ev_last >= 0) & (ev_last > rows - hold_days) & (brk_last < ev_last)


def target_weights(data, params):
    hold = int(params["hold_days"])
    mem = membership(data)
    events = low_accrual_events(data, params)
    active = slot_active(data, events, mem, hold)
    n = active.sum(axis=1).astype(np.float64)
    s_raw = SLOT_WEIGHT * n
    per_slot = np.where(s_raw > SLOT_CAP, SLOT_CAP / np.maximum(n, 1.0), SLOT_WEIGHT)
    s = np.minimum(s_raw, SLOT_CAP)
    core = core_weights(data, mem)
    w = (1.0 - s)[:, None] * core + np.where(active, per_slot[:, None], 0.0)    # rule (6)
    return w
