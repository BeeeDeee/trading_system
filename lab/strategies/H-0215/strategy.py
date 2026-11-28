"""H-0215: commodity-index roll pressure, peer-tested.

Short UNG and UGA (front-month funds that still hold the contract the commodity indices sell) against
UNL (DBE while UNL has < 21 sessions of price history) and USO, from the open of session start_bd to the
open of session start_bd + hold of every calendar month. Flat on all other days.
"""
import numpy as np

PARAMS = {"start_bd": 4, "hold": 5}

UNL_MIN_HISTORY = 21   # card: DBE replaces UNL while UNL has fewer than 21 sessions of price history
LEG = 0.25             # card: two equal pairs, gross 1.0


def session_of_month(dates):
    """s(t): number of sessions (rows) of the calendar month of row t up to and including t (first = 1).

    Uses only dates of rows <= t. The data calendar is XNYS, so every row is a session. If the first row of
    the data may not be the first session of its month (weekdays between the 1st of the month and the first
    row), the count of that first month is unknown and is set to -1 (no entry in that month).
    """
    dates = np.asarray(dates).astype("datetime64[D]")
    T = dates.shape[0]
    s = np.full(T, -1, dtype=np.int64)
    if T == 0:
        return s
    months = dates.astype("datetime64[M]")
    rows = np.arange(T)
    new_month = np.ones(T, dtype=bool)
    new_month[1:] = months[1:] != months[:-1]
    start_idx = np.maximum.accumulate(np.where(new_month, rows, 0))
    s = rows - start_idx + 1
    first_month_start = months[0].astype("datetime64[D]")
    if int(np.busday_count(first_month_start, dates[0])) > 0:
        s = s.copy()
        s[months == months[0]] = -1
    return s


def target_weights(data, params):
    start_bd = int(params["start_bd"])
    hold = int(params["hold"])
    T = len(data.dates)
    N = len(data.instruments)

    ung = data.col("UNG")
    uga = data.col("UGA")
    unl = data.col("UNL")
    uso = data.col("USO")
    dbe = data.col("DBE")

    tradable = np.asarray(data.tradable, dtype=bool)
    close = np.asarray(data.close, dtype=float)

    s = session_of_month(data.dates)
    entry = s == (start_bd - 1)                    # decision after close of session start_bd - 1
    exit_ = s == (start_bd + hold - 1)             # decision after close of session start_bd + hold - 1
    inside = (s >= start_bd) & (s <= start_bd + hold - 2)

    # UNL price history: sessions with a price up to and including t
    unl_hist = np.cumsum(np.isfinite(close[:, unl]).astype(np.int64))
    use_unl = unl_hist >= UNL_MIN_HISTORY

    w = np.zeros((T, N), dtype=float)              # flat on all other days
    w[inside, :] = np.nan                          # positions not changed inside the window

    rows = np.nonzero(entry)[0]
    for t in rows:
        hedge_a = unl if use_unl[t] else dbe
        if tradable[t, ung] and tradable[t, hedge_a]:
            w[t, ung] = -LEG
            w[t, hedge_a] = LEG
        if tradable[t, uga] and tradable[t, uso]:
            w[t, uga] = -LEG
            w[t, uso] = LEG
    w[exit_, :] = 0.0
    if data.universe is not None:
        uni = np.asarray(data.universe, dtype=bool)
        w = np.where(uni | np.isnan(w), w, 0.0)
    return w
