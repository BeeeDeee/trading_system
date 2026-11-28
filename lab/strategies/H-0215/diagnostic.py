"""H-0215 mechanism test: window entry after the close of session start_bd - 1 of each calendar month.

UNG and UGA are marked with side -1 (tradable and in the universe on the decision row). USO, USL, DBO, DBE
and UNL are never marked and form the peer set.
"""
import numpy as np


def _session_of_month(dates):
    # identical to strategy.session_of_month (separate file, copied)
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


def events(data, params):
    start_bd = int(params["start_bd"])
    T = len(data.dates)
    N = len(data.instruments)
    tradable = np.asarray(data.tradable, dtype=bool)
    s = _session_of_month(data.dates)
    entry = s == (start_bd - 1)

    mask = np.zeros((T, N), dtype=bool)
    for name in ("UNG", "UGA"):
        j = data.col(name)
        mask[:, j] = entry & tradable[:, j]
    if data.universe is not None:
        mask &= np.asarray(data.universe, dtype=bool)
    side = np.full((T, N), -1.0)              # the mechanism predicts underperformance of UNG and UGA
    return mask, side
