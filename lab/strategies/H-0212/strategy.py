"""H-0212: Fed purchase-settlement spillover into equities.

60/40 SPY/IEF book, tilted towards SPY the session after a NY Fed outright coupon/TIPS purchase
(SETTLE), towards IEF on quiet sessions inside a running programme (QUIET), plain 60/40 otherwise.
"""
import numpy as np

PARAMS = {"active_window": 10, "tilt": 0.3}

DATASET = "nyfed_tsy_operations_1d"
BUCKETS = ("b0_3", "b3_7", "b7_10", "b10_20", "b20_30", "tips")


def purchase_states(data, params):
    """Per row d (after the close of d): state +1 SETTLE, -1 QUIET, 0 NEUTRAL.

    Returns (state, purchase, missing) as (T,) arrays.
    """
    T = len(data.dates)
    w = int(params["active_window"])
    if w < 1:
        raise ValueError("active_window must be >= 1")
    cols = []
    for b in BUCKETS:
        # index directly: a missing series raises
        cols.append(np.asarray(data.series[DATASET + ".buy_today_par." + b], dtype=float).reshape(T))
    vals = np.stack(cols, axis=1)                      # (T, 6)
    missing = np.all(np.isnan(vals), axis=1)           # no nyfed value on this session -> NEUTRAL
    total = np.nansum(vals, axis=1)                    # a missing bucket is treated as 0
    purchase = (total > 0) & ~missing
    # rolling count of purchase sessions over d-w+1 .. d (trailing, rows <= d only)
    c = np.cumsum(purchase.astype(np.int64))
    lagged = np.zeros(T, dtype=np.int64)
    if T > w:
        lagged[w:] = c[:-w]
    active = (c - lagged) > 0
    state = np.zeros(T, dtype=np.int64)
    state[purchase] = 1
    state[(~purchase) & active & (~missing)] = -1
    return state, purchase, missing


def no_bar(data, j):
    """True on rows where instrument j has no bar (not listed or no price)."""
    return (~np.asarray(data.listed[:, j], dtype=bool)) | np.isnan(np.asarray(data.close[:, j], dtype=float))


def target_weights(data, params):
    T = len(data.dates)
    N = len(data.instruments)
    tilt = float(params["tilt"])
    spy = data.col("SPY")
    ief = data.col("IEF")
    state, _, _ = purchase_states(data, params)
    w = np.zeros((T, N), dtype=float)                  # SHY, SHV, BIL: never traded (0)
    w[:, spy] = 0.6 + tilt * state
    w[:, ief] = 0.4 - tilt * state
    # SPY or IEF without a bar on session d: keep the previous weights (no decision)
    skip = no_bar(data, spy) | no_bar(data, ief)
    w[skip, :] = np.nan
    return w
