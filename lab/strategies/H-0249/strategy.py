"""H-0249 Dividend-month premium, LIQ-500 dollar-neutral, monthly.

Long regular payers in their predicted ex-dividend month, short regular payers in a month
without a dividend in any of the last years_back years; hold one calendar month.
"""
import numpy as np
from lab.framework.api import only_on

PARAMS = {"years_back": 2}

Q_LO = 0.90          # card: 0.90 <= q <= 0.9995 marks an ex-dividend session
Q_HI = 0.9995
MIN_PAYER = 2        # card: 2..6 ex-dividend sessions in the trailing 12 calendar months
MAX_PAYER = 6
MIN_LEG = 10         # card: fewer than 10 names in either leg -> flat
LEG = 0.5            # card: +0.5 long, -0.5 short


def ex_dividend_sessions(data):
    """(ex, valid): ex[t, j] the session is an ex-dividend session; valid[t, j] q_t is computable."""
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


def decision_calendar(dates):
    """Decision rows and the calendar month (integer month index of datetime64[M]) each decision targets.

    A row is the last session of its month when the next weekday (np.busday_offset, holidays
    ignored) falls in another month: decide after its close for the next month. If a month had no
    such row (its last weekday was an exchange holiday), decide after the close of the first session
    of the new month for that month (one session late)."""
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


def classify(data, params):
    """List of (row t, target month, regular, predicted, quiet) per decision row; masks are (N,) bool."""
    years_back = int(params["years_back"])
    if years_back < 1:
        raise ValueError("years_back must be >= 1")
    ex, valid = ex_dividend_sessions(data)
    T, N = ex.shape
    cex = np.zeros((T + 1, N), dtype=np.int32)
    np.cumsum(ex, axis=0, out=cex[1:])
    cval = np.zeros((T + 1, N), dtype=np.int32)
    np.cumsum(valid, axis=0, out=cval[1:])
    has_close = np.isfinite(np.asarray(data.close, dtype=np.float64))
    first_close = np.where(has_close.any(axis=0), has_close.argmax(axis=0), T + 1)

    decision, target, months = decision_calendar(data.dates)

    def start(m):  # first row whose month is >= m
        return int(np.searchsorted(months, m, side="left"))

    rows = np.flatnonzero(decision)
    out = []
    for t in rows:
        m = int(target[t])
        # trailing 12 calendar months m-12 .. m-1, rows <= t only
        a = start(m - 12)
        b = min(t + 1, start(m))
        n12 = cex[b] - cex[a]
        regular = (n12 >= MIN_PAYER) & (n12 <= MAX_PAYER)
        all_hit = np.ones(N, dtype=bool)
        no_hit = np.ones(N, dtype=bool)
        covered = np.ones(N, dtype=bool)
        for y in range(1, years_back + 1):
            mm = m - 12 * y
            a = start(mm)
            b = min(t + 1, start(mm + 1))
            cnt = cex[b] - cex[a]
            nv = cval[b] - cval[a]
            # month mm is checkable: prices before it started and q computable inside it
            covered &= (first_close < a) & (nv > 0)
            all_hit &= cnt > 0
            no_hit &= cnt == 0
        out.append((t, m, regular, regular & covered & all_hit, regular & covered & no_hit))
    return out


def target_weights(data, params):
    uni = data.universe
    if uni is None:
        raise ValueError("H-0249 needs the liq_n universe (data.universe is None)")
    uni = np.asarray(uni, dtype=bool)
    tradable = np.asarray(data.tradable, dtype=bool)
    T = len(data.dates)
    N = len(data.instruments)
    w = np.zeros((T, N), dtype=np.float64)
    days = np.zeros(T, dtype=bool)
    for t, _m, _regular, predicted, quiet in classify(data, params):
        days[t] = True
        elig = uni[t] & tradable[t]
        long_ = elig & predicted
        short = elig & quiet
        nl = int(long_.sum())
        ns = int(short.sum())
        if nl < MIN_LEG or ns < MIN_LEG:
            continue  # flat month: row stays zeros
        w[t, long_] = LEG / nl
        w[t, short] = -LEG / ns
    return only_on(days, w)
