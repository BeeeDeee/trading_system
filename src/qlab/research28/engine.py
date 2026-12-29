"""Trade simulator, daily P&L and the B_RND null of research 28 (prereg §6, §8).

A signal at row k fills at the open of k+1+delay. P&L is in units of the sleeve: side · w · price change / entry price,
minus cost on both fills and funding on rows e+1..x. A book = arrays (e, x, side, w, px_exit, reason).
"""

import numba as nb
import numpy as np

COST = 7.5e-4
NEVER = 10 ** 9


@nb.njit(cache=True)
def _sim(o, h, l, c, real, ok, sig, w, hold, delay, s0, stop, xl, xs, use_stop, use_x):
    n = len(c)
    out = []
    free = 0
    for k in range(s0, n - 1 - delay):
        e = k + 1 + delay
        if sig[k] == 0 or e < free or not ok[k] or not real[e] or np.isnan(w[k]):
            continue
        s, pe = sig[k], o[e]
        last = min(e + hold, n - 1)
        x, px, why = last, (o[last] if e + hold <= n - 1 else c[n - 1]), 0
        st = tg = 0.0
        if use_stop:
            st = stop[k]
            risk = (pe - st) * s
            if not risk > 0:
                continue
            tg = pe + 2 * risk * s
        if use_stop or use_x:
            for j in range(e, last):
                if use_stop and real[j]:
                    if (l[j] <= st) if s > 0 else (h[j] >= st):
                        x, why = j, 1
                        px = min(o[j], st) if s > 0 else max(o[j], st)
                        break
                    if (h[j] >= tg) if s > 0 else (l[j] <= tg):
                        x, why = j, 2
                        px = max(o[j], tg) if s > 0 else min(o[j], tg)
                        break
                if use_x and j - delay >= k + 1 and (xl[j - delay] if s > 0 else xs[j - delay]):
                    x, px, why = j + 1, o[j + 1], 3
                    break
        out.append((e, x, s, w[k], px, why))
        free = x + 1 if why in (1, 2) else x
    return out


@nb.njit(cache=True)
def _pnl(day, tr, E, X, S, W, PX, o, c, cf, cost, off):
    """Add each trade's daily P&L to `day` (index = grid day - off) and its total to `tr`."""
    for i in range(len(E)):
        e, x, pe = E[i], X[i], o[E[i]]
        u = S[i] * W[i] / pe
        p0, f0, tot = pe, cf[e], 0.0
        for d in range(e // 288, x // 288 + 1):
            r = min((d + 1) * 288 - 1, x)
            p1 = PX[i] if r == x else c[r]
            g = u * (p1 - p0) - u * (cf[r] - f0)
            if d == e // 288:
                g -= cost * W[i]
            if r == x:
                g -= cost * W[i] * PX[i] / pe
            day[d - off] += g
            tot += g
            p0, f0 = p1, cf[r]
        tr[i] = tot


@nb.njit(cache=True)
def _random(seed, E, X, S, month_of, pool, pstart, plen, w, o, c, occ):
    """Re-time every trade to a random pool row of its entry month with the same side and duration (hour grid)."""
    np.random.seed(seed)
    n = len(c)
    occ[:] = False
    e2, x2, w2, p2 = np.empty(len(E), np.int64), np.empty(len(E), np.int64), np.empty(len(E)), np.empty(len(E))
    for i in range(len(E)):
        m, dur = month_of[i], X[i] - E[i]
        e = x = -1
        for t in range(60):
            q = pool[pstart[m] + np.random.randint(plen[m])]
            y = q + dur
            if y > n - 1:
                continue
            e, x = q, y
            if t < 50:
                clash = False
                for j in range(q // 12, max(y - 1, q) // 12 + 1):
                    if occ[j]:
                        clash = True
                        break
                if clash:
                    continue
            break
        if e < 0:
            e, x = E[i], X[i]
        for j in range(e // 12, max(x - 1, e) // 12 + 1):
            occ[j] = True
        e2[i], x2[i], w2[i], p2[i] = e, x, w[e - 1], (c[n - 1] if x == n - 1 else o[x])
    return e2, x2, w2, p2


class Asset:
    """One symbol: prices, funding index and the volatility weight."""

    def __init__(self, d: dict, w: np.ndarray):
        self.d, self.w = d, w
        self.ok = d["member"] & d["real"]
        self.cf = np.cumsum(np.where(np.isfinite(d["o"]), d["funding"] * np.nan_to_num(d["o"]), 0.0))

    def trades(self, sg: dict, hold_h: float | None, delay: int = 0) -> dict:
        d, z = self.d, np.zeros(1)
        zb = np.zeros(1, np.bool_)
        t = _sim(d["o"], d["h"], d["l"], d["c"], d["real"], self.ok, sg["sig"], self.w,
                 NEVER if hold_h is None else int(hold_h * 12), delay, d["s0"], sg.get("stop", z), sg.get("xl", zb),
                 sg.get("xs", zb), "stop" in sg, "xl" in sg)
        a = np.array(t, dtype=float).reshape(-1, 6)
        return {"e": a[:, 0].astype(np.int64), "x": a[:, 1].astype(np.int64), "s": a[:, 2], "w": a[:, 3], "px": a[:, 4],
                "why": a[:, 5].astype(int)}

    def pnl(self, b: dict, day: np.ndarray, cost: float = COST) -> np.ndarray:
        tr = np.zeros(len(b["e"]))
        d = self.d
        _pnl(day, tr, b["e"], b["x"], b["s"], b["w"], b["px"], d["o"], d["c"], self.cf, cost, d["s0"] // 288)
        return tr

    def pool(self, months: np.ndarray):
        """Hour-start entry rows allowed for B_RND, grouped by calendar month index."""
        d = self.d
        r = np.arange(max(d["s0"], 1), len(d["c"]))
        r = r[((d["lo"] + r) % 12 == 0) & self.ok[r - 1] & d["real"][r] & np.isfinite(self.w[r - 1])]
        m = months[r // 288]
        M = int(months.max()) + 1
        return r, np.searchsorted(m, np.arange(M)), np.bincount(m, minlength=M)


def random_book(a: Asset, b: dict, months: np.ndarray, pool, seed: int, occ: np.ndarray) -> dict:
    r, ps, pl = pool
    mo = months[b["e"] // 288]
    good = pl[mo] > 0
    if not good.all():                                     # entries are member rows, so this is a one-candle edge case
        b = {k: v[good] for k, v in b.items()}
        mo = mo[good]
    e, x, w, p = _random(seed, b["e"], b["x"], b["s"], mo, r, ps, pl, a.w, a.d["o"], a.d["c"], occ)
    return {"e": e, "x": x, "s": b["s"], "w": w, "px": p}
