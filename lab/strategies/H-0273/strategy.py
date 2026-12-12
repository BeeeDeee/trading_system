import numpy as np

PARAMS = {"hold_days": 5}

# card universe: marked trusts with their home exchange, then the never-marked hedge trusts
MARKED = (("FXY", "XTKS"), ("FXA", "XASX"))
TRUSTS = ("FXY", "FXA", "FXE", "FXB", "FXC", "FXF")
MIN_PEERS = 3


def run_ends(anchored, closed_next):
    """Last sessions of home-holiday runs and the session before each run.

    A session d is home-closed when anchored(d) == 0. A run's last session has
    anchored(d) == 0 and closed_next(d) == 0. s0[d] is the last row <= d with
    anchored == 1 (the close before the run). Runs that start before the first
    anchored row or that contain an unknown (NaN) flag are not events.
    """
    a = np.asarray(anchored, dtype=float)
    c = np.asarray(closed_next, dtype=float)
    T = a.shape[0]
    idx = np.arange(T)
    # 0/1 flags; read with a 0.5 cut so float noise cannot hide a flag (identical on 0/1 data)
    a_fin = np.isfinite(a)
    is_anch = a_fin & (a >= 0.5)
    home_closed = a_fin & (a < 0.5)
    reopens = np.isfinite(c) & (c < 0.5)
    s0 = np.maximum.accumulate(np.where(is_anch, idx, -1))
    last_nan = np.maximum.accumulate(np.where(~a_fin, idx, -1))
    ends = home_closed & reopens & (s0 >= 0) & (last_nan < s0)
    return ends, s0


def find_events(L, ok_now, ok_prev, ends_list, s0_list, marked_cols, min_peers=MIN_PEERS):
    """Events as (d, j, side, peers) over K card trusts.

    L: (T, K) cumulative log total return (prefix sums, close of each row).
    ok_now[d, k]: trust k has a price, is listed, tradable (and a member) on d.
    ok_prev[a, k]: trust k is listed with a price at the close a before the run.
    """
    T, K = L.shape
    in_end = np.zeros((T, K), dtype=bool)
    for m, c in enumerate(marked_cols):
        in_end[:, c] = ends_list[m]
    events = []
    for m, c in enumerate(marked_cols):
        s0 = s0_list[m]
        for d in np.flatnonzero(ends_list[m]):
            a = int(s0[d])
            if not (ok_now[d, c] and ok_prev[a, c]):
                continue
            peers = [k for k in range(K)
                     if k != c and ok_now[d, k] and ok_prev[a, k] and not in_end[d, k]]
            if len(peers) < min_peers:
                continue
            move = L[d] - L[a]
            R = move[c] - float(np.mean(move[peers]))
            if not np.isfinite(R) or R == 0.0:
                continue
            events.append((int(d), int(c), -float(np.sign(R)), peers))
    return events


def build_book(events, T, K, hold_days):
    """Each event: +0.5*s on j, -0.5*s/n on each peer, on decision rows d..d+hold-1
    (entered at open d+1, closed at open d+1+hold); overlapping events scaled 1/count."""
    h = int(hold_days)
    W = np.zeros((T, K), dtype=float)
    cnt = np.zeros(T, dtype=float)
    for d, c, s, peers in events:
        e = min(T, d + h)
        W[d:e, c] += 0.5 * s
        W[d:e, peers] -= 0.5 * s / len(peers)
        cnt[d:e] += 1.0
    return W / np.maximum(cnt, 1.0)[:, None]


def _inputs(data):
    cols = [data.col(name) for name in TRUSTS]
    ret_co = np.asarray(data.ret_co, dtype=float)[:, cols]
    ret_oc = np.asarray(data.ret_oc, dtype=float)[:, cols]
    lr = np.log1p(ret_co) + np.log1p(ret_oc)        # close-to-close log total return
    lr = np.where(np.isfinite(lr), lr, 0.0)          # 0 where there is no trading
    L = np.cumsum(lr, axis=0)
    close = np.asarray(data.close, dtype=float)[:, cols]
    listed = np.asarray(data.listed, dtype=bool)[:, cols]
    tradable = np.asarray(data.tradable, dtype=bool)[:, cols]
    has_px = listed & np.isfinite(close)
    ok_now = has_px & tradable
    if data.universe is not None:
        ok_now = ok_now & np.asarray(data.universe, dtype=bool)[:, cols]
    ok_prev = has_px
    marked_cols = []
    ends_list = []
    s0_list = []
    for name, mic in MARKED:
        anchored = data.series["exchange_holidays_1d." + mic + ".anchored"]
        closed_next = data.series["exchange_holidays_1d." + mic + ".closed_next"]
        ends, s0 = run_ends(anchored, closed_next)
        marked_cols.append(TRUSTS.index(name))
        ends_list.append(ends)
        s0_list.append(s0)
    return cols, L, ok_now, ok_prev, ends_list, s0_list, marked_cols


def target_weights(data, params):
    cols, L, ok_now, ok_prev, ends_list, s0_list, marked_cols = _inputs(data)
    T = len(data.dates)
    events = find_events(L, ok_now, ok_prev, ends_list, s0_list, marked_cols)
    Wk = build_book(events, T, len(TRUSTS), params["hold_days"])
    W = np.zeros((T, len(data.instruments)), dtype=float)
    W[:, cols] = Wk
    return W
