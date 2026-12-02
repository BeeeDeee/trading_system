"""H-0232: Japanese outward portfolio flow pressure on the yen.

On every XNYS session on which a new weekly MoF value (out_equity + out_ltdebt) first becomes available,
rank the newest weekly outward flow among the last L weekly values (including itself). Top tail: short FXY
(0.5) against an equal-weight long of the other five currency trusts (0.5 total); bottom tail: the reverse.
Held 5 sessions or until the next decision date replaces it; otherwise flat.
"""
import numpy as np

PARAMS = {"lookback_weeks": 52, "tail_fraction": 0.333}

DATASET = "mof_japan_its_weekly_1d"
YEN = "FXY"
PEERS = ("FXE", "FXB", "FXF", "FXA", "FXC")
HOLD_SESSIONS = 5          # card: held 5 sessions (open d+1 to open d+6); not a card parameter
_EPS = 1e-12


def new_value_rows(eq, ld):
    """Rows on which a new weekly value first appears.

    Works for a forward-filled series (row t = last value known after the close of t) and for a series
    stamped only on release rows: a row is new when both keys are finite and either the previous row had
    no value or the (out_equity, out_ltdebt) pair differs from the previous row.
    """
    eq = np.asarray(eq, dtype=float)
    ld = np.asarray(ld, dtype=float)
    fin = np.isfinite(eq) & np.isfinite(ld)
    new = np.zeros(eq.shape[0], dtype=bool)
    if eq.shape[0] == 0:
        return new
    new[0] = fin[0]
    changed = (eq[1:] != eq[:-1]) | (ld[1:] != ld[:-1])
    new[1:] = fin[1:] & (~fin[:-1] | changed)
    return new


def pct_rank_newest(window):
    """Percentile rank of the last element of `window` among all elements, in [0, 1].

    (number of values below + half the number of other ties) / (L - 1): the smallest value ranks 0,
    the largest 1.
    """
    x = window[-1]
    n = window.shape[0]
    less = float(np.sum(window < x))
    ties = float(np.sum(window == x)) - 1.0
    return (less + 0.5 * ties) / (n - 1)


def decision_sides(eq, ld, lookback, tail):
    """(T,) array: NaN on non-decision rows; on decision rows -1 / +1 / 0."""
    eq = np.asarray(eq, dtype=float)
    ld = np.asarray(ld, dtype=float)
    T = eq.shape[0]
    side = np.full(T, np.nan)
    new = new_value_rows(eq, ld)
    rows = np.flatnonzero(new)
    vals = (eq + ld)[rows]
    L = int(lookback)
    q = float(tail)
    for k, t in enumerate(rows):
        if k + 1 < L or L < 2:
            side[t] = 0.0                       # fewer than L weekly values: no trade
            continue
        r = pct_rank_newest(vals[k + 1 - L:k + 1])
        if r >= 1.0 - q - _EPS:
            side[t] = -1.0                      # heavy net foreign purchases: yen expected to weaken
        elif r <= q + _EPS:
            side[t] = 1.0                       # repatriation: yen expected to strengthen
        else:
            side[t] = 0.0
    return side


def build_book(side, ok, yen_col, peer_cols, hold=HOLD_SESSIONS):
    """(T, N) weights from decision sides. ok[t, j]: instrument j listed and tradable (and member) on row t."""
    T, N = ok.shape
    w = np.zeros((T, N), dtype=float)
    dec = np.flatnonzero(np.isfinite(side))
    for i, d in enumerate(dec):
        s = side[d]
        end = min(d + hold, T)
        if i + 1 < len(dec):
            end = min(end, dec[i + 1])          # the next decision date replaces the book
        if s == 0.0 or not ok[d, yen_col]:
            continue                            # flat
        live = [p for p in peer_cols if ok[d, p]]
        if not live:
            continue                            # no peer to offset: stay flat (book must be dollar-neutral)
        row = np.zeros(N, dtype=float)
        row[yen_col] = 0.5 * s
        for p in live:
            row[p] = -0.5 * s / len(live)
        w[d:end] = row
    return w


def target_weights(data, params):
    eq = np.asarray(data.series[DATASET + ".out_equity"], dtype=float)
    ld = np.asarray(data.series[DATASET + ".out_ltdebt"], dtype=float)
    yen_col = data.col(YEN)
    peer_cols = [data.col(p) for p in PEERS]
    side = decision_sides(eq, ld, params["lookback_weeks"], params["tail_fraction"])
    ok = np.asarray(data.listed, dtype=bool) & np.asarray(data.tradable, dtype=bool)
    if data.universe is not None:
        ok = ok & np.asarray(data.universe, dtype=bool)
    return build_book(side, ok, yen_col, peer_cols)
