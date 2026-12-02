"""H-0232 mechanism test events: FXY marked on release sessions whose outward flow ranks in a tail.

Same signal pipeline as strategy.py (copied): new weekly MoF value, percentile rank among the last
lookback_weeks values; top tail side -1, bottom tail side +1. Only FXY is marked; the five other trusts are
unmarked peers.
"""
import numpy as np

DATASET = "mof_japan_its_weekly_1d"
YEN = "FXY"
PEERS = ("FXE", "FXB", "FXF", "FXA", "FXC")
_EPS = 1e-12


def _new_value_rows(eq, ld):
    fin = np.isfinite(eq) & np.isfinite(ld)
    new = np.zeros(eq.shape[0], dtype=bool)
    if eq.shape[0] == 0:
        return new
    new[0] = fin[0]
    changed = (eq[1:] != eq[:-1]) | (ld[1:] != ld[:-1])
    new[1:] = fin[1:] & (~fin[:-1] | changed)
    return new


def _pct_rank_newest(window):
    x = window[-1]
    n = window.shape[0]
    less = float(np.sum(window < x))
    ties = float(np.sum(window == x)) - 1.0
    return (less + 0.5 * ties) / (n - 1)


def _decision_sides(eq, ld, lookback, tail):
    T = eq.shape[0]
    side = np.full(T, np.nan)
    rows = np.flatnonzero(_new_value_rows(eq, ld))
    vals = (eq + ld)[rows]
    L = int(lookback)
    q = float(tail)
    for k, t in enumerate(rows):
        if k + 1 < L or L < 2:
            side[t] = 0.0
            continue
        r = _pct_rank_newest(vals[k + 1 - L:k + 1])
        if r >= 1.0 - q - _EPS:
            side[t] = -1.0
        elif r <= q + _EPS:
            side[t] = 1.0
        else:
            side[t] = 0.0
    return side


def events(data, params):
    eq = np.asarray(data.series[DATASET + ".out_equity"], dtype=float)
    ld = np.asarray(data.series[DATASET + ".out_ltdebt"], dtype=float)
    yen_col = data.col(YEN)
    peer_cols = [data.col(p) for p in PEERS]
    side = _decision_sides(eq, ld, params["lookback_weeks"], params["tail_fraction"])
    ok = np.asarray(data.listed, dtype=bool) & np.asarray(data.tradable, dtype=bool)
    if data.universe is not None:
        ok = ok & np.asarray(data.universe, dtype=bool)
    T, N = ok.shape
    peer_ok = np.zeros(T, dtype=bool)
    for p in peer_cols:
        peer_ok |= ok[:, p]
    fire = np.isfinite(side) & (np.nan_to_num(side) != 0.0) & ok[:, yen_col] & peer_ok
    mask = np.zeros((T, N), dtype=bool)
    mask[:, yen_col] = fire
    sides = np.zeros((T, N), dtype=float)
    sides[:, yen_col] = np.where(fire, side, 0.0)
    return mask, sides
