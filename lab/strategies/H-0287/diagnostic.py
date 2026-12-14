"""H-0287 mechanism event: on each monthly decision date (second session of the month), inside each
yield-level half of the six currency trusts, the largest 3-month home-yield riser is marked +1 and the
smallest riser (largest faller) -1. Same pipeline as strategy.py (copied; separate file)."""
import numpy as np

TRUSTS = ("FXA", "FXB", "FXC", "FXE", "FXF", "FXY")
YIELD_KEYS = ("AU", "GB", "CA", "DE", "CH", "JP")
DATASET = "fred_oecd_10y_yields_1d"


def _second_sessions(dates):
    T = len(dates)
    out = np.zeros(T, dtype=bool)
    if T < 3:
        return out
    m = dates.astype("datetime64[M]").astype(np.int64)
    first = np.zeros(T, dtype=bool)
    first[1:] = m[1:] != m[:-1]
    out[2:] = first[1:-1] & (m[2:] == m[1:-1])
    return out


def _rank_and_pick(y_now, dy):
    n = len(y_now)
    idx = list(range(n))
    by_level = sorted(idx, key=lambda i: (-float(y_now[i]), i))
    half = n // 2
    out = np.zeros(n)
    for members in (by_level[:half], by_level[half:]):
        order = sorted(members, key=lambda i: (-float(dy[i]), i))
        out[order[0]] += 1.0
        out[order[-1]] -= 1.0
    return out


def events(data, params):
    lookback = int(params["lookback_months"])
    T, N = len(data.dates), len(data.instruments)
    cols = [data.col(tk) for tk in TRUSTS]
    Yall = np.column_stack([np.asarray(data.series[DATASET + "." + k], dtype=float) for k in YIELD_KEYS])
    dec = np.flatnonzero(_second_sessions(data.dates))
    months = data.dates[dec].astype("datetime64[M]").astype(np.int64)
    close = np.asarray(data.close, dtype=float)[:, cols]
    trad = np.asarray(data.tradable, dtype=bool)[:, cols]
    listed = np.asarray(data.listed, dtype=bool)[:, cols]
    okrow = np.all(trad & listed & np.isfinite(close), axis=1)
    uni = data.universe
    mask = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N))
    for i, t in enumerate(dec):
        if not okrow[t]:
            continue
        j = int(np.searchsorted(months, months[i] - lookback))
        if j >= i or months[j] != months[i] - lookback:
            continue
        y_now = Yall[t]
        y_past = Yall[dec[j]]
        if not (np.all(np.isfinite(y_now)) and np.all(np.isfinite(y_past))):
            continue
        p = _rank_and_pick(y_now, y_now - y_past)
        for c, v in zip(cols, p):
            if v == 0:
                continue
            if uni is not None and not bool(uni[t, c]):
                continue
            mask[t, c] = True
            side[t, c] = v
    return mask, side
