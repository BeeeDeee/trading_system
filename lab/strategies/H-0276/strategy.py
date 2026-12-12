"""H-0276: dealer-inventory concession at 5y-30y Treasury auctions, IEF+TLT.

After the close of day t: for each tenor k with an auction session on t, z = (share - mean of the
previous 12 auction values of k) / sample std of those 12; |z| >= z_cut votes sign(z). The session
trigger is the sign of the summed votes. A trigger on t is active for the decisions after the closes
of t .. t+hold_days-1; the net side is the sign of the sum of active triggers; +1 -> 0.5 IEF + 0.5 TLT
long, -1 -> both short, 0 -> cash. Peers (SHY, IEI, SHV, VGSH, SCHO) are never traded.
"""
import numpy as np

PARAMS = {"hold_days": 3, "z_cut": 1.0}

DATASET = "treasury_auction_results_1d"
TENORS = ("y05", "y07", "y10", "y20", "y30")
TRADED = ("IEF", "TLT")
PEERS = ("SHY", "IEI", "SHV", "VGSH", "SCHO")
WINDOW = 12          # previous auctions of the same tenor (card: fixed, not a parameter)
LEG_WEIGHT = 0.5


def auction_sessions(s):
    """Bool (T,): first finite row, plus every finite row whose value differs from the previous row.

    Carried-forward rows (equal to the previous row) are never auction sessions. A finite row after a
    NaN row counts as 'differs' (NaN != x); the loader does not produce such gaps after the first value.
    """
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


def tenor_votes(s, z_cut, window=WINDOW):
    """Float (T,) of votes in {-1, 0, +1} on the auction sessions of one tenor."""
    s = np.asarray(s, dtype=float)
    votes = np.zeros(s.shape[0], dtype=float)
    rows = np.flatnonzero(auction_sessions(s))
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


def session_triggers(data, z_cut):
    """Float (T,) session signal: sign of the summed tenor votes (0 = no trigger)."""
    total = np.zeros(len(data.dates), dtype=float)
    for k in TENORS:
        s = data.series[DATASET + "." + k + ".dealer_share"]   # fail loudly if missing
        total += tenor_votes(s, z_cut)
    return np.sign(total)


def net_side(trigger, hold_days):
    """Sign of the sum of the triggers on rows t-hold_days+1 .. t (active triggers)."""
    h = int(hold_days)
    if h < 1:
        raise ValueError("hold_days must be >= 1")
    c = np.concatenate([[0.0], np.cumsum(trigger)])
    T = trigger.shape[0]
    idx = np.arange(T)
    lo = np.maximum(idx + 1 - h, 0)
    return np.sign(c[idx + 1] - c[lo])


def target_weights(data, params):
    T = len(data.dates)
    N = len(data.instruments)
    for p in PEERS:                      # peers must exist (mechanism test); never traded
        data.col(p)
    trig = session_triggers(data, float(params["z_cut"]))
    side = net_side(trig, int(params["hold_days"]))
    w = np.zeros((T, N), dtype=float)
    close = np.asarray(data.close, dtype=float)
    listed = np.asarray(data.listed, dtype=bool)
    for name in TRADED:
        j = data.col(name)
        has_price = listed[:, j] & np.isfinite(close[:, j])   # missing price -> leg in cash that day
        w[:, j] = np.where(has_price, LEG_WEIGHT * side, 0.0)
    if data.universe is not None:
        w = np.where(np.asarray(data.universe, dtype=bool), w, 0.0)
    return w
