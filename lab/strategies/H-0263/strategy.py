"""H-0263: pre-release attention run-up of past winners.

LIQ-500 long-only core weighted by 63-session mean dollar volume (recomputed after the close of the
first session of each month) plus 4-session slots of 4 % NAV in 12-month top-quantile winners that are
lead_sessions sessions before their predicted 8-K Item 2.02 reaction session (year-ago reaction
session + 364 calendar days, rolled forward to the next weekday).
"""
import numpy as np
from lab.framework.api import period_starts, total_return_index

PARAMS = {"lead_sessions": 6, "winner_quantile": 0.1}

SLOT_WEIGHT = 0.04   # card: slot of 4 % of NAV
SLOT_CAP = 0.40      # card: open slots scaled down equally to 40 % of NAV
HOLD = 4             # card: slot held 4 sessions (decision rows t..t+3, sold at the open of t+5)
LOOKBACK = 252       # card: total return close t-252 -> close t, 252 sessions of history
GUARD = 40           # card: no reaction session in the 40 sessions up to and including t
DV_WINDOW = 63       # card: 63-session mean dollar volume for the core
YEAR_DAYS = 364      # card: date(r) + 364 days (same weekday, 52 weeks later)


def _start_rows(starts, T):
    s = np.asarray(starts)
    if s.dtype == np.bool_:
        return np.nonzero(s)[0]
    return np.unique(s.astype(np.int64))


def _event_pairs(data, params):
    """(rows, cols) of events: decided after the close of row e for instrument column j."""
    lead = int(params["lead_sessions"])
    q = float(params["winner_quantile"])
    flag = np.asarray(data.extras["ea_reaction_day"], dtype=np.float64)
    if data.universe is None:
        raise ValueError("H-0263 needs the LIQ-500 universe")
    member = np.asarray(data.universe, dtype=bool)
    tradable = np.asarray(data.tradable, dtype=bool)
    listed = np.asarray(data.listed, dtype=bool)
    dates = np.asarray(data.dates)
    T, N = flag.shape
    empty = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))

    is_r = flag == 1.0                      # NaN (no EDGAR history yet) is never a reaction session
    rr, jj = np.nonzero(is_r)
    if rr.size == 0:
        return empty
    # (1) predicted reaction session p(r): first weekday on or after date(r) + 364 days
    later = (dates[rr].astype(np.int64) + YEAR_DAYS).astype(dates.dtype)
    p = np.busday_offset(later, 0, roll="forward")
    # (2a) event row: the session lead_sessions weekdays before p; the first data row on or after
    # that date (a holiday on the exact date moves the decision to the next session)
    target = np.busday_offset(p, -lead, roll="forward")
    e = np.searchsorted(dates, target, side="left").astype(np.int64)
    ok = e < T
    e, jj, p = e[ok], jj[ok], p[ok]
    ok = (e >= LOOKBACK)
    e, jj, p = e[ok], jj[ok], p[ok]
    ok = dates[e] < p
    e, jj = e[ok], jj[ok].astype(np.int64)
    if e.size == 0:
        return empty
    # one event per (row, stock): several reaction sessions mapping to the same row count once
    key = np.unique(e * N + jj)
    e, jj = key // N, key % N

    # (2b) no reaction session in the GUARD sessions up to and including t
    c1 = np.zeros((T + 1, N), dtype=np.int32)
    np.cumsum(is_r, axis=0, out=c1[1:])
    lo = np.maximum(e - GUARD + 1, 0)
    ok = (c1[e + 1, jj] - c1[lo, jj]) == 0
    # (2c) LIQ-500 member on t (and tradable, so the slot can be opened), flag known on t
    ok &= member[e, jj] & tradable[e, jj] & np.isfinite(flag[e, jj])
    e, jj = e[ok], jj[ok]
    if e.size == 0:
        return empty
    del c1

    # (2c, 2d) 252 sessions of history and top winner_quantile of 252-session total return among
    # LIQ-500 members with full history on date t
    U = np.unique(e)
    cl = np.zeros((T + 1, N), dtype=np.int32)
    np.cumsum(listed, axis=0, out=cl[1:])
    full = (cl[U + 1] - cl[U - LOOKBACK]) == LOOKBACK + 1
    del cl
    idx = np.asarray(total_return_index(data), dtype=np.float64)
    a, b = idx[U], idx[U - LOOKBACK]
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = np.where(np.isfinite(a) & np.isfinite(b) & (b > 0), a / b - 1.0, np.nan)
    elig = member[U] & full & np.isfinite(ret)
    rv = np.where(elig, ret, -np.inf)
    order = np.argsort(-rv, axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(N), order.shape), axis=1)
    n_elig = elig.sum(axis=1)
    top = elig & (rank < q * n_elig[:, None])
    pos = np.searchsorted(U, e)
    ok = top[pos, jj]
    return e[ok], jj[ok]


def target_weights(data, params):
    e, jj = _event_pairs(data, params)
    member = np.asarray(data.universe, dtype=bool)
    tradable = np.asarray(data.tradable, dtype=bool)
    dv = np.asarray(data.dollar_volume, dtype=np.float64)
    T, N = member.shape
    W = np.full((T, N), np.nan)

    # (3) core: LIQ-500 members weighted by 63-session mean dollar volume, recomputed after the close
    # of the first session of each month; between recomputations members that leave LIQ-500 are
    # dropped and the remaining core is renormalised (hold only members, always invested)
    starts = _start_rows(period_starts(data.dates, "M"), T)
    if starts.size == 0:
        return W
    base = np.zeros((starts.size, N))
    for k, m in enumerate(starts):
        win = dv[max(0, m - DV_WINDOW + 1):m + 1]
        fin = np.isfinite(win)
        cnt = fin.sum(axis=0)
        tot = np.where(fin, win, 0.0).sum(axis=0)
        mean = np.where(cnt > 0, tot / np.maximum(cnt, 1), 0.0)
        base[k] = np.where(member[m] & (mean > 0), mean, 0.0)
    which = np.searchsorted(starts, np.arange(T), side="right") - 1
    rows = which >= 0
    B = base[which[rows]] * member[rows]
    btot = B.sum(axis=1, keepdims=True)
    C = np.divide(B, btot, out=np.zeros_like(B), where=btot > 0)
    del B

    # slots: open at the open of t+1, held on decision rows t..t+3 (sold at the open of t+5);
    # sold at the next open once the stock leaves LIQ-500 or is not tradable
    S = np.zeros((T, N))
    alive = np.ones(e.size, dtype=bool)
    for k in range(HOLD):
        s = e + k
        inb = s < T
        sc = np.minimum(s, T - 1)
        if k > 0:
            alive &= inb & member[sc, jj] & tradable[sc, jj]
        sel = alive & inb
        np.add.at(S, (s[sel], jj[sel]), SLOT_WEIGHT)
    stot = S.sum(axis=1)
    scale = np.where(stot > SLOT_CAP, SLOT_CAP / np.where(stot > 0, stot, 1.0), 1.0)
    S *= scale[:, None]
    stot = S.sum(axis=1)

    # slots funded pro rata from the core; gross exposure 1
    W[rows] = C * (1.0 - stot[rows])[:, None] + S[rows]
    g = np.abs(W[rows]).sum(axis=1)
    over = g > 1.0
    if over.any():
        sub = W[rows]
        sub[over] /= (g[over] * (1.0 + 1e-12))[:, None]
        W[rows] = sub
    return W
