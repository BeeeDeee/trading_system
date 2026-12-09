"""H-0263 mechanism-test events: the same event rule as strategy.py (copied, not imported)."""
import numpy as np
from lab.framework.api import total_return_index

LOOKBACK = 252       # card: total return close t-252 -> close t, 252 sessions of history
GUARD = 40           # card: no reaction session in the 40 sessions up to and including t
YEAR_DAYS = 364      # card: date(r) + 364 days (same weekday, 52 weeks later)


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


def events(data, params):
    e, jj = _event_pairs(data, params)
    T = len(data.dates)
    N = len(data.instruments)
    mask = np.zeros((T, N), dtype=bool)
    mask[e, jj] = True
    return mask, None
