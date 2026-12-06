"""H-0249 mechanism event: PREDICTED regular payers after the close of the last session of a month.

Same ex-dividend rule, decision calendar and PREDICTED definition as strategy.py (copied: the
diagnostic is a separate file). Side +1 for every marked stock (the long leg); quiet, irregular and
non-payers stay unmarked peers. No minimum-leg rule (that belongs to the book, not the event).
"""
import numpy as np

Q_LO = 0.90
Q_HI = 0.9995
MIN_PAYER = 2
MAX_PAYER = 6


def _ex_dividend_sessions(data):
    ret_co = np.asarray(data.ret_co, dtype=np.float64)
    ret_oc = np.asarray(data.ret_oc, dtype=np.float64)
    close = np.asarray(data.close, dtype=np.float64)
    r = (1.0 + ret_co) * (1.0 + ret_oc) - 1.0
    prev = np.full_like(close, np.nan)
    prev[1:] = close[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        q = (close / prev) / (1.0 + r)
    valid = np.isfinite(q)
    ex = valid & (q >= Q_LO) & (q <= Q_HI)
    return ex, valid


def _decision_calendar(dates):
    d = np.asarray(dates).astype("datetime64[D]")
    months = d.astype("datetime64[M]").astype(np.int64)
    nxt = np.busday_offset(d, 1, roll="forward")
    last = nxt.astype("datetime64[M]").astype(np.int64) != months
    first = np.zeros(len(d), dtype=bool)
    first[1:] = months[1:] != months[:-1]
    last_prev = np.zeros(len(d), dtype=bool)
    last_prev[1:] = last[:-1]
    fallback = first & ~last_prev & ~last
    decision = last | fallback
    target = np.where(last, months + 1, months)
    return decision, target, months


def events(data, params):
    years_back = int(params["years_back"])
    if years_back < 1:
        raise ValueError("years_back must be >= 1")
    uni = data.universe
    if uni is None:
        raise ValueError("H-0249 needs the liq_n universe (data.universe is None)")
    uni = np.asarray(uni, dtype=bool)
    tradable = np.asarray(data.tradable, dtype=bool)

    ex, valid = _ex_dividend_sessions(data)
    T, N = ex.shape
    cex = np.zeros((T + 1, N), dtype=np.int32)
    np.cumsum(ex, axis=0, out=cex[1:])
    cval = np.zeros((T + 1, N), dtype=np.int32)
    np.cumsum(valid, axis=0, out=cval[1:])
    has_close = np.isfinite(np.asarray(data.close, dtype=np.float64))
    first_close = np.where(has_close.any(axis=0), has_close.argmax(axis=0), T + 1)

    decision, target, months = _decision_calendar(data.dates)

    def start(m):
        return int(np.searchsorted(months, m, side="left"))

    mask = np.zeros((T, N), dtype=bool)
    for t in np.flatnonzero(decision):
        m = int(target[t])
        a = start(m - 12)
        b = min(t + 1, start(m))
        n12 = cex[b] - cex[a]
        regular = (n12 >= MIN_PAYER) & (n12 <= MAX_PAYER)
        all_hit = np.ones(N, dtype=bool)
        covered = np.ones(N, dtype=bool)
        for y in range(1, years_back + 1):
            mm = m - 12 * y
            a = start(mm)
            b = min(t + 1, start(mm + 1))
            covered &= (first_close < a) & ((cval[b] - cval[a]) > 0)
            all_hit &= (cex[b] - cex[a]) > 0
        mask[t] = uni[t] & tradable[t] & regular & covered & all_hit
    return mask, None
