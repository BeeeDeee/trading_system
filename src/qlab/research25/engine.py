"""Event-driven 1h trade simulator with partial exits, breakeven and trailing stops (prereg §5, §6).

A trade signalled at close of bar t fills at open of bar e = t + 1 at price P. Its stop S0 is floored at
P - 0.5 ATR_t. Stops and targets are watched from bar e on; in one bar the stop comes first, a gap through the
stop fills at the open, a target (limit) fills at its level or at the open when the open is beyond it.
Breakeven and trailing updates take effect from the next bar. The last bar to hold is e + t_max - 1, exit at
its close. P&L is in units of the trade's entry notional (non-compounding within the trade): a bar's P&L is
fraction held x price change / P, minus costs on every fill (cost x filled notional / P) and funding on the
fraction held at the start of the bar (long pays a positive rate; nothing at the entry bar).

Exit schemes (E code, R): 0 FULL, 1 THIRD, 2 THIRD_BE, 3 HALF_TRAIL, 4 LADDER, 5 TIME; extension X (prereg §14,
2026-12-24): 6 REGIME, 7 TRAIL3, 8 HALF_REGIME, 9 HALF_TRAIL_LONG, 10 HALF_BE. Schemes 6 and 8 leave at open k+1
after a close k with `xoff[k]` (the HTF regime is off). Every scheme leaves at the close of a bar with
`fclose[k]` (STOCKS: last bar before an earnings day). Schemes 6-9 are run with the long holding period.
"""

import numpy as np
from numba import njit, prange

MIN_RISK_ATR = 0.5
TRAIL_ATR = 2.0
TRAIL3_ATR = 3.0
SCHEMES = {f"E{i}": i for i in range(11)}
EXIT_SCHEMES_V1 = (("E0", 1.5), ("E0", 2.0), ("E0", 3.0), ("E1", 1.5), ("E1", 2.0), ("E1", 3.0),
                   ("E2", 1.5), ("E2", 2.0), ("E2", 3.0), ("E3", 0.0), ("E4", 0.0), ("E5", 0.0))
EXIT_SCHEMES = EXIT_SCHEMES_V1 + (("E6", 0.0), ("E7", 0.0), ("E8", 0.0), ("E9", 0.0), ("E10", 2.0), ("E10", 3.0))
LONG_SCHEMES = ("E6", "E7", "E8", "E9")          # held up to the book's t_long
REGIME_SCHEMES = ("E6", "E8")
# exit reasons
R_STOP, R_TARGET, R_TIME, R_TRAIL, R_BE, R_END, R_REGIME, R_FORCED = 0, 1, 2, 3, 4, 5, 6, 7


@njit(cache=True)
def _legs(scheme: int, R: float):
    """(fractions, target multiples of risk; 0 = no target)."""
    if scheme == 0:
        return np.array([1.0]), np.array([R])
    if scheme == 1 or scheme == 2:
        return np.array([1.0 / 3.0, 2.0 / 3.0]), np.array([R / 3.0, R])
    if scheme == 3:
        return np.array([0.5, 0.5]), np.array([1.0, 0.0])
    if scheme == 4:
        return np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]), np.array([1.0, 2.0, 3.0])
    if scheme == 8 or scheme == 9:
        return np.array([0.5, 0.5]), np.array([1.0, 0.0])
    if scheme == 10:
        return np.array([0.5, 0.5]), np.array([1.0, R])
    return np.array([1.0]), np.array([0.0])


@njit(cache=True)
def sim_trade(o, h, l, c, fund, xoff, fclose, e, n_end, stop0, atr_sig, scheme, R, t_max, cost, pnl, write_pnl):
    """Simulate one trade from entry bar e; bars from n_end on do not exist (end of data or of the asset).
    Returns (net, gross, last bar, reason, risk/P). With `write_pnl` the per-bar P&L is added into `pnl`."""
    n = n_end
    P = o[e]
    stop = min(stop0, P - MIN_RISK_ATR * atr_sig)
    stop_init = stop
    risk = P - stop
    fr, mult = _legs(scheme, R)
    nl = len(fr)
    tgt = np.empty(nl)
    for i in range(nl):
        tgt[i] = P + mult[i] * risk if mult[i] > 0 else np.inf
    filled = np.zeros(nl, np.bool_)
    remaining = 1.0
    net = -cost
    gross = 0.0
    if write_pnl:
        pnl[e] -= cost
    maxc = P
    last = min(e + t_max - 1, n - 1)
    reason = R_END
    k = e
    be_moved = False
    trail_on = scheme == 3 or scheme == 7 or scheme == 9
    trail_mult = TRAIL3_ATR if scheme == 7 else TRAIL_ATR
    use_xoff = scheme == 6 or scheme == 8
    pending = False
    for k in range(e, last + 1):
        ref = P if k == e else c[k - 1]
        bar = 0.0
        if k > e:
            bar -= remaining * fund[k] * ref / P
        if pending:                                  # regime went off at the previous close: out at this open
            g = remaining * (o[k] - ref) / P
            bar += g - cost * remaining * o[k] / P
            gross += g
            net += bar
            if write_pnl:
                pnl[k] += bar
            reason = R_REGIME
            remaining = 0.0
            break
        # stop first
        if o[k] <= stop or l[k] <= stop:
            x = o[k] if o[k] <= stop else stop
            g = remaining * (x - ref) / P
            bar += g - cost * remaining * x / P
            gross += g
            net += bar
            if write_pnl:
                pnl[k] += bar
            if trail_on and stop > stop_init + 1e-12:
                reason = R_TRAIL
            elif be_moved:
                reason = R_BE
            else:
                reason = R_STOP
            remaining = 0.0
            break
        for i in range(nl):
            if filled[i] or tgt[i] == np.inf:
                continue
            if o[k] >= tgt[i] or h[k] >= tgt[i]:
                x = o[k] if o[k] >= tgt[i] else tgt[i]
                g = fr[i] * (x - ref) / P
                bar += g - cost * fr[i] * x / P
                gross += g
                remaining -= fr[i]
                filled[i] = True
                if (scheme == 2 or scheme == 10) and i == 0:
                    be_moved = True
        if remaining <= 1e-12:
            remaining = 0.0
            net += bar
            if write_pnl:
                pnl[k] += bar
            reason = R_TARGET
            break
        g = remaining * (c[k] - ref) / P
        bar += g
        gross += g
        if k == last:
            bar -= cost * remaining * c[k] / P
            reason = R_TIME if k == e + t_max - 1 else R_END
            remaining = 0.0
        elif fclose[k]:
            bar -= cost * remaining * c[k] / P
            reason = R_FORCED
            remaining = 0.0
        net += bar
        if write_pnl:
            pnl[k] += bar
        if remaining == 0.0:
            break
        # updates effective from the next bar
        if be_moved:
            stop = max(stop, P)
        if trail_on:
            maxc = max(maxc, c[k])
            stop = max(stop, maxc - trail_mult * atr_sig)
        if use_xoff and xoff[k]:
            pending = True
    return net, gross, k, reason, risk / P


@njit(cache=True)
def run_signals(o, h, l, c, fund, xoff, fclose, sig_t, sig_stop, atr, scheme, R, t_max, cost):
    """Sequential trades from sorted signal bars, one position at a time (signals while a position is open
    are ignored; a signal at the exit bar is allowed). Returns trade arrays and the per-bar P&L."""
    n = len(c)
    pnl = np.zeros(n)
    m = len(sig_t)
    te = np.empty(m, np.int64)
    tx = np.empty(m, np.int64)
    tnet = np.empty(m)
    tgross = np.empty(m)
    trisk = np.empty(m)
    trsn = np.empty(m, np.int64)
    tk = np.empty(m)
    cnt = 0
    busy_until = -1
    for j in range(m):
        t = sig_t[j]
        if t < busy_until or t + 1 >= n:
            continue
        e = t + 1
        if sig_stop[j] >= o[e]:
            continue
        net, gross, x, rsn, rk = sim_trade(o, h, l, c, fund, xoff, fclose, e, n, sig_stop[j], atr[t], scheme, R,
                                           t_max, cost, pnl, True)
        te[cnt] = e
        tx[cnt] = x
        tnet[cnt] = net
        tgross[cnt] = gross
        trisk[cnt] = rk
        trsn[cnt] = rsn
        tk[cnt] = rk * o[e] / atr[t]                 # risk in ATR units (for the random null)
        cnt += 1
        busy_until = x
    return te[:cnt], tx[:cnt], tnet[:cnt], tgross[:cnt], trisk[:cnt], trsn[:cnt], tk[:cnt], pnl


@njit(cache=True)
def regime_pnl(o, c, fund, on, entry_ok, cost):
    """B_HTF: long from open t+1 after the regime turns on at t (and entries are allowed at t), flat from open
    t+1 after it turns off. Per-bar P&L in units of the sleeve; returns (pnl, number of round trips)."""
    n = len(c)
    pnl = np.zeros(n)
    pos = False
    trips = 0
    P = 0.0
    for t in range(n - 1):
        k = t + 1
        if pos:
            # hold through bar k unless we exit at its open
            if not on[t]:
                pnl[k] += (o[k] - c[t]) / c[t] - cost * o[k] / c[t] - fund[k]
                pos = False
                continue
            pnl[k] += (c[k] - c[t]) / c[t] - fund[k]
        elif on[t] and entry_ok[t]:
            pos = True
            trips += 1
            pnl[k] += (c[k] - o[k]) / o[k] - cost
    return pnl, trips


@njit(cache=True, parallel=True)
def random_means(o, h, l, c, fund, xoff, fclose, atr, asset_end, pool, starts, lens, trade_cell, trade_k, u,
                 scheme, R, t_max, cost):
    """B_RND: for every run r and trade i, a random signal bar from the trade's (asset-month) cell pool,
    the same risk in ATR units and the same exit scheme. Random trades never block each other.

    `o..atr` are concatenated over the assets of the book (pools index into the concatenation; every pool
    `asset_end[t]` = exclusive end index of bar t's asset, so a random trade never runs into the next asset)."""
    runs, m = u.shape
    out = np.empty(runs)
    dummy = np.zeros(1)
    for r in prange(runs):
        s = 0.0
        for i in range(m):
            cell = trade_cell[i]
            t = pool[starts[cell] + int(u[r, i] * lens[cell])]
            e = t + 1
            stop0 = o[e] - trade_k[i] * atr[t]
            net, g, x, rs, rk = sim_trade(o, h, l, c, fund, xoff, fclose, e, asset_end[t], stop0, atr[t], scheme,
                                          R, t_max, cost, dummy, False)
            s += net
        out[r] = s / m
    return out
