"""H-0241 First profit after a loss year (LIQ-500, long-only event book).

Event (after the close of row t, rows <= t only):
    member[t] & art[t] > 0 & arq[t] > 0 &
    art finite and <= 0 on every one of the rows t-loss_days .. t-1.
Book: held from the open of t+1 for hold_days sessions (decision rows t .. t+hold_days-1 carry the
weight, row t+hold_days sets it to 0), earlier exit on the first row the stock is not a LIQ-500
member or has a delisting flag. Equal weight capped at 4 %; continuing names are reset to equal
only on the first session of each month; entries on other days take min(4 %, 1/n, free capacity).
"""
import numpy as np
from lab.framework.api import period_starts

PARAMS = {"hold_days": 252, "loss_days": 252}

CAP = 0.04  # card: each name capped at 4 % of capital


def first_profit_events(art, arq, member, loss_days):
    """(T, N) bool: first session on which a profitable TTM and latest quarter are visible after
    loss_days sessions of non-missing, non-positive TTM net income."""
    art = np.asarray(art, dtype=np.float64)
    arq = np.asarray(arq, dtype=np.float64)
    member = np.asarray(member, dtype=bool)
    T, N = art.shape
    L = int(loss_days)
    fin_art = np.isfinite(art)
    loss = fin_art & (np.where(fin_art, art, 1.0) <= 0.0)
    cs = np.zeros((T + 1, N), dtype=np.int64)
    np.cumsum(loss.astype(np.int64), axis=0, out=cs[1:])
    ev = np.zeros((T, N), dtype=bool)
    if L < 1 or T <= L:
        return ev
    # rows t-L .. t-1 for t >= L: cs[t] - cs[t-L]
    cnt = cs[L:T] - cs[0:T - L]
    full = cnt == L
    fin_arq = np.isfinite(arq)
    prof = fin_art & fin_arq & (np.where(fin_art, art, 0.0) > 0.0) & (np.where(fin_arq, arq, 0.0) > 0.0)
    ev[L:] = full & prof[L:] & member[L:]
    return ev


def build_book(events, member, delisting, month_start, hold_days):
    """Stateful event book. Returns (T, N) target weights (no NaN)."""
    events = np.asarray(events, dtype=bool)
    member = np.asarray(member, dtype=bool)
    delisting = np.asarray(delisting, dtype=bool)
    month_start = np.asarray(month_start, dtype=bool)
    H = int(hold_days)
    T, N = events.shape
    W = np.zeros((T, N), dtype=np.float64)
    age = np.full(N, -1, dtype=np.int64)       # sessions since the event row; -1 = not held
    w = np.zeros(N, dtype=np.float64)
    for t in range(T):
        held_before = age >= 0
        age[held_before] += 1
        out = held_before & ((age >= H) | ~member[t] | delisting[t])
        age[out] = -1
        w[out] = 0.0
        ev = events[t]
        age[ev] = 0                             # a new event (re)starts the hold clock
        held = age >= 0
        n = int(held.sum())
        if n == 0:
            w[:] = 0.0
        else:
            eq = min(CAP, 1.0 / n)
            if month_start[t]:
                w[:] = 0.0
                w[held] = eq
            else:
                new = held & ~(held_before & ~out)
                cont = held & ~new
                k = int(new.sum())
                if k > 0:
                    free = max(0.0, 1.0 - float(w[cont].sum()))
                    w[new] = min(eq, free / k)
                w[~held] = 0.0
        W[t] = w
    return W


def target_weights(data, params):
    uni = data.universe
    if uni is None:
        raise ValueError("H-0241 needs the LIQ-500 point-in-time universe")
    member = np.asarray(uni, dtype=bool)
    art = data.extras["sf1_art_netinc"]
    arq = data.extras["sf1_arq_netinc"]
    ev = first_profit_events(art, arq, member, int(params["loss_days"]))
    T = len(data.dates)
    ms = np.zeros(T, dtype=bool)
    ps = np.asarray(period_starts(data.dates, "M"))
    if ps.dtype == bool:
        ms[:] = ps
    else:
        ms[ps.astype(np.int64)] = True
    delisting = np.asarray(data.delisting, dtype=bool)
    return build_book(ev, member, delisting, ms, int(params["hold_days"]))
