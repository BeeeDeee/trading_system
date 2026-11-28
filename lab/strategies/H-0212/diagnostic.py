"""H-0212 mechanism test: SPY marked +1 for the session after a purchase, -1 after a quiet programme session."""
import numpy as np

DATASET = "nyfed_tsy_operations_1d"
BUCKETS = ("b0_3", "b3_7", "b7_10", "b10_20", "b20_30", "tips")


def _states(data, params):
    # same logic as strategy.purchase_states (copied: diagnostic.py is a separate file)
    T = len(data.dates)
    w = int(params["active_window"])
    if w < 1:
        raise ValueError("active_window must be >= 1")
    cols = []
    for b in BUCKETS:
        cols.append(np.asarray(data.series[DATASET + ".buy_today_par." + b], dtype=float).reshape(T))
    vals = np.stack(cols, axis=1)
    missing = np.all(np.isnan(vals), axis=1)
    total = np.nansum(vals, axis=1)
    purchase = (total > 0) & ~missing
    c = np.cumsum(purchase.astype(np.int64))
    lagged = np.zeros(T, dtype=np.int64)
    if T > w:
        lagged[w:] = c[:-w]
    active = (c - lagged) > 0
    state = np.zeros(T, dtype=np.int64)
    state[purchase] = 1
    state[(~purchase) & active & (~missing)] = -1
    return state


def _no_bar(data, j):
    return (~np.asarray(data.listed[:, j], dtype=bool)) | np.isnan(np.asarray(data.close[:, j], dtype=float))


def events(data, params):
    T = len(data.dates)
    N = len(data.instruments)
    spy = data.col("SPY")
    ief = data.col("IEF")
    state = _states(data, params)
    # same rows as the strategy's decision rows: SPY and IEF have a bar on d, SPY tradable on d
    ok = ~(_no_bar(data, spy) | _no_bar(data, ief)) & np.asarray(data.tradable[:, spy], dtype=bool)
    if data.universe is not None:
        ok = ok & np.asarray(data.universe[:, spy], dtype=bool)
    mask = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N), dtype=float)
    mask[:, spy] = ok & (state != 0)
    side[:, spy] = np.where(mask[:, spy], state.astype(float), 0.0)
    return mask, side
