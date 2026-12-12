import numpy as np

# Same event logic as strategy.py (copied: diagnostic.py is a separate file).
MARKED = (("FXY", "XTKS"), ("FXA", "XASX"))
TRUSTS = ("FXY", "FXA", "FXE", "FXB", "FXC", "FXF")
MIN_PEERS = 3


def _run_ends(anchored, closed_next):
    a = np.asarray(anchored, dtype=float)
    c = np.asarray(closed_next, dtype=float)
    T = a.shape[0]
    idx = np.arange(T)
    a_fin = np.isfinite(a)
    is_anch = a_fin & (a >= 0.5)
    home_closed = a_fin & (a < 0.5)
    reopens = np.isfinite(c) & (c < 0.5)
    s0 = np.maximum.accumulate(np.where(is_anch, idx, -1))
    last_nan = np.maximum.accumulate(np.where(~a_fin, idx, -1))
    ends = home_closed & reopens & (s0 >= 0) & (last_nan < s0)
    return ends, s0


def events(data, params):
    cols = [data.col(name) for name in TRUSTS]
    ret_co = np.asarray(data.ret_co, dtype=float)[:, cols]
    ret_oc = np.asarray(data.ret_oc, dtype=float)[:, cols]
    lr = np.log1p(ret_co) + np.log1p(ret_oc)
    lr = np.where(np.isfinite(lr), lr, 0.0)
    L = np.cumsum(lr, axis=0)
    close = np.asarray(data.close, dtype=float)[:, cols]
    listed = np.asarray(data.listed, dtype=bool)[:, cols]
    tradable = np.asarray(data.tradable, dtype=bool)[:, cols]
    has_px = listed & np.isfinite(close)
    ok_now = has_px & tradable
    if data.universe is not None:
        ok_now = ok_now & np.asarray(data.universe, dtype=bool)[:, cols]
    ok_prev = has_px

    T = len(data.dates)
    K = len(TRUSTS)
    ends_list, s0_list, marked_cols = [], [], []
    for name, mic in MARKED:
        ends, s0 = _run_ends(data.series["exchange_holidays_1d." + mic + ".anchored"],
                             data.series["exchange_holidays_1d." + mic + ".closed_next"])
        ends_list.append(ends)
        s0_list.append(s0)
        marked_cols.append(TRUSTS.index(name))
    in_end = np.zeros((T, K), dtype=bool)
    for m, c in enumerate(marked_cols):
        in_end[:, c] = ends_list[m]

    mask = np.zeros((T, len(data.instruments)), dtype=bool)
    side = np.zeros((T, len(data.instruments)), dtype=float)
    for m, c in enumerate(marked_cols):
        s0 = s0_list[m]
        for d in np.flatnonzero(ends_list[m]):
            a = int(s0[d])
            if not (ok_now[d, c] and ok_prev[a, c]):
                continue
            peers = [k for k in range(K)
                     if k != c and ok_now[d, k] and ok_prev[a, k] and not in_end[d, k]]
            if len(peers) < MIN_PEERS:
                continue
            move = L[d] - L[a]
            R = move[c] - float(np.mean(move[peers]))
            if not np.isfinite(R) or R == 0.0:
                continue
            mask[d, cols[c]] = True
            side[d, cols[c]] = -float(np.sign(R))
    return mask, side
