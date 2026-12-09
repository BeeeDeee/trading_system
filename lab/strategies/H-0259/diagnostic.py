"""H-0259 mechanism event: predicted entrants (+1) and exits (-1) of the 100-stock low-volatility index,
marked after the close of each reference date R_k (same calendar and selection code as strategy.py)."""
import numpy as np

N_INDEX = 100
MIN_VALID = 0.90
REF_MONTHS = (1, 4, 7, 10)
MAX_REF_LAG_DAYS = 4


def _daily_returns(data):
    ret_co = np.asarray(data.ret_co, dtype=float)
    ret_oc = np.asarray(data.ret_oc, dtype=float)
    r = (1.0 + ret_co) * (1.0 + ret_oc) - 1.0
    close = np.asarray(data.close, dtype=float)
    has_px = np.isfinite(close)
    valid = np.zeros_like(has_px)
    valid[1:] = has_px[1:] & has_px[:-1]
    valid &= np.isfinite(r)
    return r, valid


def _reference_rows(dates):
    d = np.asarray(dates).astype("datetime64[D]")
    T = d.shape[0]
    if T == 0:
        return np.zeros(0, dtype=int)
    months = np.unique(d.astype("datetime64[M]"))
    moy = months.astype(np.int64) % 12 + 1
    refm = months[np.isin(moy, REF_MONTHS)]
    next_first = (refm.astype(np.int64) + 1).astype("datetime64[M]").astype("datetime64[D]")
    last_day = (next_first.astype(np.int64) - 1).astype("datetime64[D]")
    ref_date = np.busday_offset(last_day, 0, roll="backward")
    r_rows = np.searchsorted(d, ref_date, side="left")
    ok = r_rows < T
    r_safe = np.minimum(r_rows, T - 1)
    lag = (d[r_safe] - ref_date).astype(np.int64)
    ok &= lag <= MAX_REF_LAG_DAYS
    return r_rows[ok]


def _predicted_index(r, valid, member, row, vol_window):
    vw = int(vol_window)
    lo = row - vw + 1
    if lo < 1:
        return None
    rw = r[lo:row + 1]
    vm = valid[lo:row + 1]
    n = vm.sum(axis=0)
    x = np.where(vm, rw, 0.0)
    elig = member[row] & (n >= MIN_VALID * vw) & (n >= 2)
    nn = np.maximum(n, 2)
    mean = x.sum(axis=0) / nn
    dev = np.where(vm, rw - mean, 0.0)
    sd = np.sqrt((dev * dev).sum(axis=0) / (nn - 1))
    sd = np.where(elig, sd, np.inf)
    N = sd.shape[0]
    order = np.lexsort((np.arange(N), sd))
    k = int(min(N_INDEX, elig.sum()))
    sel = np.zeros(N, dtype=bool)
    sel[order[:k]] = True
    return sel


def events(data, params):
    uni = data.universe
    if uni is None:
        raise ValueError("H-0259 needs the point-in-time S&P 500 universe (data.universe)")
    member = np.asarray(uni, dtype=bool)
    tradable = np.asarray(data.tradable, dtype=bool)
    vol_window = int(params["vol_window"])
    T, N = member.shape
    mask = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N), dtype=float)
    r, valid = _daily_returns(data)
    prev = None
    for row in _reference_rows(data.dates):
        row = int(row)
        cur = _predicted_index(r, valid, member, row, vol_window)
        if cur is None:
            prev = None
            continue
        if prev is not None:
            ok = member[row] & tradable[row]
            ent = cur & ~prev & ok
            ext = prev & ~cur & ok
            mask[row] = ent | ext
            side[row, ent] = 1.0
            side[row, ext] = -1.0
        prev = cur
    return mask, side
