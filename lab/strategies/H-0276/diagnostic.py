"""H-0276 mechanism test events (same event logic as strategy.py, copied).

Event after the close of t: the session trigger (sign of the summed sign(z) votes of the tenors with an
auction session on t and |z| >= z_cut; z against the previous 12 auctions of that tenor) is non-zero.
IEF and TLT are marked with the trigger's side; SHY, IEI, SHV, VGSH, SCHO are never marked (peers).
"""
import numpy as np

DATASET = "treasury_auction_results_1d"
TENORS = ("y05", "y07", "y10", "y20", "y30")
MARKED = ("IEF", "TLT")
PEERS = ("SHY", "IEI", "SHV", "VGSH", "SCHO")
WINDOW = 12


def _auction_sessions(s):
    s = np.asarray(s, dtype=float)
    fin = np.isfinite(s)
    out = np.zeros(s.shape[0], dtype=bool)
    if s.shape[0] == 0:
        return out
    out[0] = fin[0]
    prev = s[:-1]
    cur = s[1:]
    changed = ~np.isfinite(prev) | (cur != prev)
    out[1:] = fin[1:] & changed
    return out


def _tenor_votes(s, z_cut, window=WINDOW):
    s = np.asarray(s, dtype=float)
    votes = np.zeros(s.shape[0], dtype=float)
    rows = np.flatnonzero(_auction_sessions(s))
    vals = s[rows]
    for i in range(window, rows.shape[0]):
        hist = vals[i - window:i]
        sd = float(np.std(hist, ddof=1))
        if not (sd > 0.0):
            continue
        z = (vals[i] - float(np.mean(hist))) / sd
        if abs(z) >= z_cut:
            votes[rows[i]] = 1.0 if z > 0 else -1.0
    return votes


def events(data, params):
    T = len(data.dates)
    N = len(data.instruments)
    for p in PEERS:
        data.col(p)
    z_cut = float(params["z_cut"])
    total = np.zeros(T, dtype=float)
    for k in TENORS:
        total += _tenor_votes(data.series[DATASET + "." + k + ".dealer_share"], z_cut)
    trig = np.sign(total)
    mask = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N), dtype=float)
    listed = np.asarray(data.listed, dtype=bool)
    tradable = np.asarray(data.tradable, dtype=bool)
    for name in MARKED:
        j = data.col(name)
        m = (trig != 0) & listed[:, j] & tradable[:, j]
        mask[:, j] = m
        side[:, j] = np.where(m, trig, 0.0)
    if data.universe is not None:
        uni = np.asarray(data.universe, dtype=bool)
        mask &= uni
        side = np.where(mask, side, 0.0)
    return mask, side
