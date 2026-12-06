"""H-0247: fade a late announcer's move on its peers' 8-K release sessions over its own predicted release window.

Rules of card.signal.description and where they live:
  r = (1+ret_co)(1+ret_oc)-1 of members; e = r - equal-weight member mean      -> market_adjusted
  sigma[j] = std of e over t-251..t-40, >= 150 valid                            -> compute_events (sigma block)
  peers: first session of each month, top peers_k Pearson corr of e over the
         trailing 252 sessions, >= 200 common valid, among current members      -> _peers / compute_events
  due: ea==1 at t-249 and no ea==1 in t-39..t                                   -> compute_events (due block)
  W = t-39..t; peer-release sessions: >=1 peer has ea==1 and j does not         -> compute_events (window block)
  TS_peer / TS_other, event filters, side = -sign(TS_peer)                      -> compute_events
  slots of +-0.08 held 5 sessions, net hedged over other members, gross <= 1    -> build_book
"""
import numpy as np
from lab.framework.api import period_starts

PARAMS = {"peers_k": 10, "z_min": 1.0}

WIN = 40            # window W = sessions t-39..t
SIG_FAR = 251       # sigma window starts at t-251
SIG_NEAR = 40       # ... and ends at t-40
SIG_MIN = 150       # minimum valid values for sigma
CORR_LEN = 252      # trailing sessions for the peer correlation
CORR_MIN = 200      # minimum common valid values for a pair
DUE_LAG = 249       # t = R + 249 (R + 252 falls on t + 3)
N_PEER_MIN = 2
TS_OTHER_MAX = 1.0
SLOT_W = 0.08
HOLD = 5            # rows t..t+4 hold the slot (opens at t+1, closes at the open of t+6)


def _month_starts(dates):
    ps = np.asarray(period_starts(dates, "M"))
    if ps.dtype == bool:
        return np.flatnonzero(ps)
    return np.sort(ps.astype(np.int64))


def market_adjusted(data):
    """e[t, j] = r[t, j] - equal-weight mean r of all members on t; NaN where j is not a member/listed."""
    uni = np.asarray(data.universe, dtype=bool)
    r = (1.0 + np.asarray(data.ret_co, dtype=float)) * (1.0 + np.asarray(data.ret_oc, dtype=float)) - 1.0
    valid = uni & np.asarray(data.listed, dtype=bool) & np.isfinite(r)
    rv = np.where(valid, r, 0.0)
    cnt = valid.sum(axis=1)
    mkt = rv.sum(axis=1) / np.maximum(cnt, 1)
    e = np.where(valid & (cnt[:, None] > 0), r - mkt[:, None], np.nan)
    return e


def peers_matrix(E, k):
    """E: (L, M) market-adjusted returns of the current members (NaN = invalid).
    Returns P (M, M) bool, P[j, p] = p is one of j's top-k pairwise-complete Pearson correlates."""
    M = E.shape[1]
    V = np.isfinite(E)
    X = np.where(V, E, 0.0)
    Vf = V.astype(float)
    n = Vf.T @ Vf
    sx = X.T @ Vf                 # sx[i, j] = sum of x_i over rows where i and j are valid
    sxx = (X * X).T @ Vf
    sxy = X.T @ X
    sy = sx.T
    syy = sxx.T
    with np.errstate(divide="ignore", invalid="ignore"):
        nn = np.maximum(n, 1.0)
        cov = sxy - sx * sy / nn
        vx = sxx - sx * sx / nn
        vy = syy - sy * sy / nn
        corr = cov / np.sqrt(vx * vy)
    ok = (n >= CORR_MIN) & (vx > 1e-14) & (vy > 1e-14) & np.isfinite(corr)
    np.fill_diagonal(ok, False)
    c = np.where(ok, corr, -np.inf)
    kk = min(int(k), M)
    order = np.argsort(-c, axis=1, kind="stable")[:, :kk]
    rows = np.repeat(np.arange(M), kk)
    sel = order.ravel()
    good = ok[rows, sel]
    P = np.zeros((M, M), dtype=bool)
    P[rows[good], sel[good]] = True
    return P


def _wsum(A, p, q):
    """Sum of A over local rows p..q inclusive, for vectors p, q (one per output row)."""
    cs = np.concatenate([np.zeros((1,) + A.shape[1:]), np.cumsum(A, axis=0)], axis=0)
    return cs[q + 1] - cs[p]


def compute_events(data, params):
    """Returns event (T, N) bool, side (T, N) float (+1 long / -1 short), decided after the close of t."""
    k = int(params["peers_k"])
    z_min = float(params["z_min"])
    if data.universe is None:
        raise ValueError("H-0247 needs the LIQ-500 point-in-time universe")
    uni = np.asarray(data.universe, dtype=bool)
    T, N = uni.shape
    ea = np.asarray(data.extras["ea_reaction_day"], dtype=float)
    ea1 = ea == 1.0                          # NaN (no EDGAR coverage) never counts as a release
    trad = np.asarray(data.tradable, dtype=bool)
    e = market_adjusted(data)

    event = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N), dtype=float)
    starts = _month_starts(data.dates)
    for si in range(len(starts)):
        a = int(starts[si])
        b = int(starts[si + 1]) if si + 1 < len(starts) else T
        if b - 1 < SIG_FAR:
            continue                          # no row of this month has the full history
        C = np.flatnonzero(uni[a])
        if C.size < 2:
            continue
        P = peers_matrix(e[max(0, a - CORR_LEN + 1):a + 1][:, C], k)

        lo = max(0, a - SIG_FAR)
        E = e[lo:b][:, C]
        V = np.isfinite(E)
        EA = ea1[lo:b][:, C]
        prc = EA.astype(float) @ P.T.astype(float)     # number of j's peers releasing on s
        pf = (prc > 0.5) & ~EA                          # peer-release session for j

        ts = np.arange(a, b)
        ok_t = ts >= SIG_FAR
        ts = ts[ok_t]
        if ts.size == 0:
            continue
        i = ts - lo

        # window W = t-39..t
        wp, wq = i - (WIN - 1), i
        Ep = np.where(pf & V, E, 0.0)
        s_peer = _wsum(Ep, wp, wq)
        n_peer = _wsum((pf & V).astype(float), wp, wq)
        s_all = _wsum(np.where(V, E, 0.0), wp, wq)
        n_all = _wsum(V.astype(float), wp, wq)
        s_oth = s_all - s_peer
        n_oth = n_all - n_peer
        n_ea_w = _wsum(EA.astype(float), wp, wq)

        # sigma over t-251..t-40
        sp, sq = i - SIG_FAR, i - SIG_NEAR
        Ez = np.where(V, E, 0.0)
        s1 = _wsum(Ez, sp, sq)
        s2 = _wsum(Ez * Ez, sp, sq)
        ns = _wsum(V.astype(float), sp, sq)
        with np.errstate(divide="ignore", invalid="ignore"):
            var = (s2 - s1 * s1 / np.maximum(ns, 1.0)) / np.maximum(ns - 1.0, 1.0)
            sigma = np.sqrt(np.maximum(var, 0.0))
            ts_peer = s_peer / (sigma * np.sqrt(n_peer))
            ts_oth = s_oth / (sigma * np.sqrt(n_oth))

        # due: reaction session exactly 249 sessions ago, none in t-39..t, coverage at t
        due = EA[i - DUE_LAG] & (n_ea_w < 0.5) & np.isfinite(ea[ts][:, C])

        ev = (uni[ts][:, C] & trad[ts][:, C] & due
              & (n_peer >= N_PEER_MIN) & (n_oth >= 1) & (ns >= SIG_MIN) & (sigma > 0)
              & np.isfinite(ts_peer) & np.isfinite(ts_oth)
              & (np.abs(ts_peer) >= z_min) & (np.abs(ts_oth) < TS_OTHER_MAX))
        if not ev.any():
            continue
        ev_full = np.zeros((ts.size, N), dtype=bool)
        sd_full = np.zeros((ts.size, N), dtype=float)
        ev_full[:, C] = ev
        sd_full[:, C] = np.where(ev, -np.sign(ts_peer), 0.0)
        event[ts] |= ev_full
        side[ts] += sd_full
    return event, side


def build_book(event, side, uni):
    """Slots of +-SLOT_W on rows t..t+HOLD-1 after an event at t; no new slot on a stock holding one; a slot
    ends early when the stock leaves the universe (only members may be held). The net slot weight is hedged
    by an equal-weight opposite position over all other current members; gross > 1 is scaled down."""
    uni = np.asarray(uni, dtype=bool)
    T, N = event.shape
    W = np.zeros((T, N), dtype=float)
    end = np.full(N, -1, dtype=np.int64)
    sd = np.zeros(N, dtype=float)
    for t in range(T):
        u = uni[t]
        active = (end >= t) & u
        end[~u] = -1
        new = event[t] & ~active & u
        if new.any():
            end[new] = t + HOLD - 1
            sd[new] = side[t, new]
            active = active | new
        if not active.any():
            continue
        row = np.zeros(N, dtype=float)
        row[active] = SLOT_W * sd[active]
        net = row.sum()
        others = u & ~active
        m = int(others.sum())
        if m > 0 and net != 0.0:
            row[others] = -net / m
        g = np.abs(row).sum()
        if g > 1.0:
            row = row / g
        W[t] = row
    return W


def target_weights(data, params):
    event, side = compute_events(data, params)
    return build_book(event, side, data.universe)
