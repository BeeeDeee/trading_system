"""H-0287: delayed FX overshooting net of carry.

Six G10 currency trusts. On the second XNYS session of every month, rank the six currencies by
their latest OECD 10-year home yield into a high and a low half (3 / 3). Inside each half, long the
currency whose yield rose most over lookback_months monthly stamps, short the one that rose least.
Cohort weights +-0.25 / hold_months, each cohort held for hold_months monthly decision dates.
SHY, SHV, BIL are peer-only (event study) and always get weight 0.
"""
import numpy as np
from lab.framework.api import only_on

PARAMS = {"hold_months": 2, "lookback_months": 3}

# alphabetical by ticker (tie-break order) -> OECD key of the home 10-year yield
TRUSTS = ("FXA", "FXB", "FXC", "FXE", "FXF", "FXY")
YIELD_KEYS = ("AU", "GB", "CA", "DE", "CH", "JP")
DATASET = "fred_oecd_10y_yields_1d"


def second_sessions(dates):
    """Bool (T,): row t is the second session of its calendar month.

    Uses rows t-2..t only: row t-1 starts a month (month differs from row t-2) and row t is in the
    same month as row t-1. Rows 0 and 1 are never marked (the month start is not observable)."""
    T = len(dates)
    out = np.zeros(T, dtype=bool)
    if T < 3:
        return out
    m = dates.astype("datetime64[M]").astype(np.int64)
    first = np.zeros(T, dtype=bool)
    first[1:] = m[1:] != m[:-1]
    out[2:] = first[1:-1] & (m[2:] == m[1:-1])
    return out


def rank_and_pick(y_now, dy):
    """Pairs for one decision date. y_now, dy: (6,) in TRUSTS order (alphabetical).

    Returns (6,) weights in {+1, -1, 0} before cohort scaling: +1 on the long of each half,
    -1 on the short of each half."""
    n = len(y_now)
    idx = list(range(n))
    # highest yield first; ties alphabetical (earlier ticker ranks higher)
    by_level = sorted(idx, key=lambda i: (-float(y_now[i]), i))
    half = n // 2
    out = np.zeros(n)
    for members in (by_level[:half], by_level[half:]):
        # largest dy first; ties alphabetical. First = long, last = short, middle = nothing.
        order = sorted(members, key=lambda i: (-float(dy[i]), i))
        out[order[0]] += 1.0
        out[order[-1]] -= 1.0
    return out


def signal_table(months, Y, ok, lookback):
    """Per decision date: the +-1 pair pattern or None if no cohort is formed.

    months: (D,) int month index of each decision row; Y: (D, 6) yield at each decision row;
    ok: (D,) bool all six trusts tradable with a price. y_past is the value held at the decision
    date lookback months earlier (= lookback monthly stamps earlier, stamps on the first session)."""
    D = len(months)
    out = [None] * D
    for i in range(D):
        if not ok[i]:
            continue
        j = int(np.searchsorted(months, months[i] - lookback))
        if j >= i or months[j] != months[i] - lookback:
            continue
        y_now = Y[i]
        y_past = Y[j]
        if not (np.all(np.isfinite(y_now)) and np.all(np.isfinite(y_past))):
            continue
        out[i] = rank_and_pick(y_now, y_now - y_past)
    return out


def cohort_book(pairs, hold):
    """(D, 6) book: sum of the cohorts formed at the last `hold` decision dates, each 0.25/hold."""
    D = len(pairs)
    new = np.zeros((D, 6))
    for i, p in enumerate(pairs):
        if p is not None:
            new[i] = 0.25 * p / hold
    book = np.zeros((D, 6))
    for k in range(hold):
        book[k:] += new[: D - k]
    return book


def decision_inputs(data, params):
    """Decision rows, their month index, yields (D, 6) and the all-six-tradable flag."""
    cols = [data.col(tk) for tk in TRUSTS]
    Yall = np.column_stack([np.asarray(data.series[DATASET + "." + k], dtype=float) for k in YIELD_KEYS])
    dec = np.flatnonzero(second_sessions(data.dates))
    months = data.dates[dec].astype("datetime64[M]").astype(np.int64)
    close = np.asarray(data.close, dtype=float)[:, cols]
    trad = np.asarray(data.tradable, dtype=bool)[:, cols]
    listed = np.asarray(data.listed, dtype=bool)[:, cols]
    okrow = np.all(trad & listed & np.isfinite(close), axis=1)
    return cols, dec, months, Yall[dec], okrow[dec]


def target_weights(data, params):
    hold = int(params["hold_months"])
    lookback = int(params["lookback_months"])
    T, N = len(data.dates), len(data.instruments)
    cols, dec, months, Y, ok = decision_inputs(data, params)
    pairs = signal_table(months, Y, ok, lookback)
    book = cohort_book(pairs, hold)
    w = np.zeros((T, N))
    if len(dec):
        w[np.ix_(dec, cols)] = book
    days = np.zeros(T, dtype=bool)
    days[dec] = True
    return only_on(days, w)
