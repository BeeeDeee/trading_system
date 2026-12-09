"""H-0260 mechanism-test events: filing session F with an unusually short (+1) or long (-1)
release-to-report lag relative to the same lag of the firm's filing 230-275 sessions earlier.

Same event code as strategy.py (copied: diagnostic.py is a separate file).
"""
import numpy as np

MAX_RELEASE_GAP = 40
REF_MIN = 230
REF_MAX = 275


def _ffill_idx(mask):
    T = mask.shape[0]
    rows = np.arange(T, dtype=np.int32)[:, None]
    idx = np.where(mask, rows, np.int32(-1)).astype(np.int32)
    np.maximum.accumulate(idx, axis=0, out=idx)
    return idx


def _changed(x):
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


def events(data, params):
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

    filing = _changed(rev) | _changed(assets)

    with np.errstate(invalid="ignore"):
        ea1 = ea == 1.0
    last_ea = _ffill_idx(ea1)
    last_fil = _ffill_idx(filing)
    prev_fil = np.full((T, N), -1, dtype=np.int32)
    if T > 1:
        prev_fil[1:] = last_fil[:-1]
    lag_ok = (filing & (last_ea >= 0) & (rows - last_ea <= MAX_RELEASE_GAP)
              & (prev_fil <= last_ea))
    lag = np.where(lag_ok, rows - last_ea, -1).astype(np.int32)

    last_lag = _ffill_idx(lag_ok)
    cand = np.full((T, N), -1, dtype=np.int32)
    if T > REF_MIN:
        cand[REF_MIN:] = last_lag[:-REF_MIN]
    ref_ok = (cand >= 0) & (rows - cand <= REF_MAX)
    lag_ref = np.take_along_axis(lag, np.maximum(cand, 0), axis=0)

    d = lag - lag_ref
    ok = lag_ok & ref_ok & uni & tradable
    early = ok & (d <= -delay)
    late = ok & (d >= delay)

    mask = early | late
    side = np.where(early, 1.0, np.where(late, -1.0, 0.0))
    return mask, side
