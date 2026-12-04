"""H-0241 mechanism event: first profit after loss_days sessions of trailing losses (side +1)."""
import numpy as np


def _first_profit_events(art, arq, member, loss_days):
    # copy of strategy.first_profit_events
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
    cnt = cs[L:T] - cs[0:T - L]
    full = cnt == L
    fin_arq = np.isfinite(arq)
    prof = fin_art & fin_arq & (np.where(fin_art, art, 0.0) > 0.0) & (np.where(fin_arq, arq, 0.0) > 0.0)
    ev[L:] = full & prof[L:] & member[L:]
    return ev


def events(data, params):
    uni = data.universe
    if uni is None:
        raise ValueError("H-0241 needs the LIQ-500 point-in-time universe")
    member = np.asarray(uni, dtype=bool)
    ev = _first_profit_events(data.extras["sf1_art_netinc"], data.extras["sf1_arq_netinc"],
                              member, int(params["loss_days"]))
    mask = ev & member & np.asarray(data.tradable, dtype=bool)
    return mask, None
