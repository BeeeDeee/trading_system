"""H-0272 mechanism test events: each eligible metal ETF on a China-closure event session d
(XSHG.anchored(d) = 0 and XSHG.closed_next(d) = 1), side = -sign(total log return from the close
of the last pre-closure session d0 to the close of d). Same rule as strategy.event_sides."""
import numpy as np
from lab.framework.api import total_return_index

METALS = ("GLD", "SLV", "DBB", "CPER", "PPLT", "PALL")
MIN_HISTORY = 63
KEY_ANCH = "exchange_holidays_row_1d.XSHG.anchored"
KEY_NEXT = "exchange_holidays_row_1d.XSHG.closed_next"


def events(data, params):
    anch = np.asarray(data.series[KEY_ANCH], dtype=float)
    cnext = np.asarray(data.series[KEY_NEXT], dtype=float)
    T = anch.shape[0]
    N = len(data.instruments)
    idx = np.arange(T)

    last_open = np.maximum.accumulate(np.where(anch == 1.0, idx, -1))
    event = (anch == 0.0) & (cnext == 1.0) & (last_open >= 0)
    d0 = np.where(event, last_open, 0)

    cols = [data.col(m) for m in METALS]
    tri = np.asarray(total_return_index(data), dtype=float)[:, cols]
    listed = np.asarray(data.listed, dtype=bool)[:, cols]
    close = np.asarray(data.close, dtype=float)[:, cols]
    bar = listed & np.isfinite(close)
    hist = np.cumsum(bar, axis=0) - bar

    with np.errstate(divide="ignore", invalid="ignore"):
        logtri = np.log(tri)
        R = logtri - logtri[d0]

    ok = event[:, None] & bar & bar[d0] & (hist[d0] >= MIN_HISTORY) & np.isfinite(R)
    s = np.where(ok, -np.sign(np.where(ok, R, 0.0)), 0.0)
    ok = ok & (s != 0.0)

    tradable = np.asarray(data.tradable, dtype=bool)[:, cols]
    ok = ok & tradable
    if data.universe is not None:
        ok = ok & np.asarray(data.universe, dtype=bool)[:, cols]

    mask = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N), dtype=float)
    mask[:, cols] = ok
    side[:, cols] = np.where(ok, s, 0.0)
    return mask, side
