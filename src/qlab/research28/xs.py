"""XS family: dollar-neutral daily cross-section of the T20 perps (prereg §5.7). Decision after the close of day d,
trade at the open of d+1 (+delay days); P&L from open to open, positions drift between rebalances."""

import numpy as np

from qlab.research28.flow import lag, rsum

TIER = (7.5e-4, 10e-4)                                     # cost per side: rank 1-10, 11-20
LEG = 5


def scores(p: dict, v: dict, twin: bool = False) -> np.ndarray:
    """(T, N) score known after the close of each day; `p` = {c, qv, tbq} daily matrices, nan before listing."""
    L, (T, N) = v["params"]["L_d"], p["c"].shape
    out = np.full((T, N), np.nan)
    for j in range(N):
        ok = np.isfinite(p["c"][:, j])
        r = np.log(p["c"][:, j]) - lag(np.log(p["c"][:, j]), L)
        if twin:
            out[:, j] = r
            continue
        q = np.where(ok, np.nan_to_num(p["qv"][:, j]), 0.0)
        sq, sb = rsum(q, L), rsum(np.where(ok, np.nan_to_num(p["tbq"][:, j]), 0.0), L)
        with np.errstate(all="ignore"):
            x = np.where((sq > 0) & (rsum(ok.astype(float), L) == L), (2 * sb - sq) / sq, np.nan)
        g = np.isfinite(x)
        pad = np.zeros(180)
        n, s = (lag(rsum(np.concatenate([pad, a]), 180)[180:]) for a in (g.astype(float), np.where(g, x, 0.0)))
        with np.errstate(all="ignore"):
            out[:, j] = np.where(n >= 60, x - s / n, np.nan)
    return out


def run(p: dict, v: dict, sc: np.ndarray, member: list[np.ndarray], start: int, end: int, delay: int = 0,
        cost_mult: float = 1.0, key: np.ndarray | None = None, ret_l: np.ndarray | None = None,
        contrib: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """Daily returns of days start..end-1 and the number of rebalances. member[d] = ranked symbol ids tradable on day d.
    `key` (one random number per symbol) reassigns the scores among the members (B_RND). `contrib` (days, N) receives the net P&L per symbol."""
    R, sign = v["params"]["rebalance_d"], 1.0 if v["direction"] == "follow" else -1.0
    N = p["c"].shape[1]
    pos, out, n = np.zeros(N), np.zeros(end - start), 0
    for d in range(start, end):
        cost, cv = 0.0, np.zeros(N)
        k = d - 1 - delay                                   # day whose close the decision uses
        if (d - start) % R == 0 and k >= 0:
            m = member[d]
            s = sc[k, m]
            g = np.isfinite(s) & np.isfinite(p["o"][d, m])
            m, s = m[g], s[g]
            tgt = np.zeros(N)
            if len(m) >= 2 * LEG:
                if v["params"]["residual"] and ret_l is not None:
                    r = ret_l[k, m]
                    A = np.column_stack([np.ones(len(m)), r])
                    s = s - A @ np.linalg.lstsq(A, s, rcond=None)[0]
                if key is not None:
                    s = s[np.argsort(key[m])]
                o = np.argsort(sign * s, kind="stable")
                tgt[m[o[-LEG:]]], tgt[m[o[:LEG]]] = 0.5 / LEG, -0.5 / LEG
                n += 1
            rank = np.full(N, TIER[1])
            rank[member[d][:10]] = TIER[0]
            cost = float((np.abs(tgt - pos) * rank).sum()) * cost_mult
            cv = np.abs(tgt - pos) * rank * cost_mult
            pos = tgt
        r = p["ret_oo"][d]
        out[d - start] = float((pos * (r - p["fund"][d])).sum()) - cost
        if contrib is not None:
            contrib[d - start] = pos * (r - p["fund"][d]) - cv
        pos = pos * (1 + r)
        if d == end - 1:
            out[d - start] -= float((np.abs(pos) * TIER[0]).sum()) * cost_mult
    return out, n
