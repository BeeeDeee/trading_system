"""H-0272: China-closure liquidity gap in metals.

60/40 SPY/IEF core; a metal ETF that fell between the last pre-closure session d0 and a
mainland-China closure session d (XSHG.anchored(d) = 0, XSHG.closed_next(d) = 1) is held
from the open of d+1 for hold_days sessions with slot_weight of NAV taken from IEF.
"""
import numpy as np
from lab.framework.api import only_on, period_starts, total_return_index

PARAMS = {"hold_days": 3, "slot_weight": 0.1}

METALS = ("GLD", "SLV", "DBB", "CPER", "PPLT", "PALL")
CORE_EQ = "SPY"
CORE_BD = "IEF"
EQ_W = 0.6
BD_W = 0.4
MIN_HISTORY = 63          # sessions with a bar strictly before d0 (card rule 3, fixed, not a grid param)
KEY_ANCH = "exchange_holidays_row_1d.XSHG.anchored"
KEY_NEXT = "exchange_holidays_row_1d.XSHG.closed_next"


def event_sides(data):
    """(T, 6) float: +1 / -1 event side per metal on each session (0 = no event), and the metal columns."""
    anch = np.asarray(data.series[KEY_ANCH], dtype=float)      # raises if the key is missing
    cnext = np.asarray(data.series[KEY_NEXT], dtype=float)
    T = anch.shape[0]
    idx = np.arange(T)

    # d0 = last session at or before t with anchored == 1 (for a closure session it is strictly before t)
    last_open = np.maximum.accumulate(np.where(anch == 1.0, idx, -1))
    # closure session with the mainland still closed through the next XNYS date; NaN flags compare False
    event = (anch == 0.0) & (cnext == 1.0) & (last_open >= 0)
    d0 = np.where(event, last_open, 0)

    cols = [data.col(m) for m in METALS]                       # raises if an instrument is missing
    tri = np.asarray(total_return_index(data), dtype=float)[:, cols]
    listed = np.asarray(data.listed, dtype=bool)[:, cols]
    close = np.asarray(data.close, dtype=float)[:, cols]
    bar = listed & np.isfinite(close)
    hist = np.cumsum(bar, axis=0) - bar                         # bars strictly before row t

    with np.errstate(divide="ignore", invalid="ignore"):
        logtri = np.log(tri)
        R = logtri - logtri[d0]                                 # log TR from close of d0 to close of d

    ok = event[:, None] & bar & bar[d0] & (hist[d0] >= MIN_HISTORY) & np.isfinite(R)
    side = np.where(ok, -np.sign(np.where(ok, R, 0.0)), 0.0)    # R == 0 -> 0 (no event)
    return side, cols


def held_mask(side, hold_days):
    """Metal held at row t (position from the open of t+1): a +1 event in the last hold_days rows
    (restart on each new +1 event) and no -1 event after that +1 event."""
    T = side.shape[0]
    idx = np.arange(T)[:, None]
    last_pos = np.maximum.accumulate(np.where(side > 0, idx, -1), axis=0)
    last_neg = np.maximum.accumulate(np.where(side < 0, idx, -1), axis=0)
    return (last_pos >= 0) & (idx - last_pos < hold_days) & (last_neg < last_pos)


def target_weights(data, params):
    hold_days = int(params["hold_days"])
    slot = float(params["slot_weight"])

    side, cols = event_sides(data)
    held = held_mask(side, hold_days)

    T = side.shape[0]
    N = len(data.instruments)
    n_held = held.sum(axis=1).astype(float)
    total = slot * n_held
    scale = np.where(total > BD_W, BD_W / np.maximum(total, 1e-12), 1.0)
    mw = held * (slot * scale)[:, None]

    w = np.zeros((T, N), dtype=float)
    w[:, cols] = mw
    w[:, data.col(CORE_EQ)] = EQ_W
    w[:, data.col(CORE_BD)] = np.maximum(BD_W - mw.sum(axis=1), 0.0)
    # EFA and TLT are event-study peers only: weight 0 always

    # decide when the target changes, and on the first session of each month (rebalance back to target)
    change = np.ones(T, dtype=bool)
    if T > 1:
        change[1:] = np.any(w[1:] != w[:-1], axis=1)
    ps = np.asarray(period_starts(data.dates, "M"))
    if ps.dtype != bool:
        m = np.zeros(T, dtype=bool)
        m[ps.astype(int)] = True
        ps = m
    return only_on(change | ps, w)
