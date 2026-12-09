"""H-0259: low-volatility index reconstitution pre-positioning (S&P 500, dollar-neutral).

Reference date R_k: last session of Jan / Apr / Jul / Oct, approximated point-in-time as the first session
on or after the last weekday (Mon-Fri) of that month (np.busday_offset ignores exchange holidays).
Effective date E_k: third Friday of the following month. The book is decided after the close of R_k and
set to zero on the decision row whose next open is the open exit_offset sessions after E_k, i.e. the first
session on or after busday_offset(E_k, exit_offset - 1).
"""
import numpy as np

PARAMS = {"exit_offset": 1, "vol_window": 252}

N_INDEX = 100          # size of the low-volatility index (card: 100 members)
MIN_VALID = 0.90       # share of valid daily returns needed in the volatility window
REF_MONTHS = (1, 4, 7, 10)
MAX_REF_LAG_DAYS = 4   # the R row must be within a few calendar days of the last weekday of the month


def _daily_returns(data):
    """Total daily return r = (1 + ret_co)(1 + ret_oc) - 1 and the mask of valid returns."""
    ret_co = np.asarray(data.ret_co, dtype=float)
    ret_oc = np.asarray(data.ret_oc, dtype=float)
    r = (1.0 + ret_co) * (1.0 + ret_oc) - 1.0
    close = np.asarray(data.close, dtype=float)
    has_px = np.isfinite(close)
    valid = np.zeros_like(has_px)
    # a return is valid when the stock has a price on the day and on the previous row
    valid[1:] = has_px[1:] & has_px[:-1]
    valid &= np.isfinite(r)
    return r, valid


def calendar_rows(dates, exit_offset):
    """Rows of the reference dates and of the exit decisions, from the dates of rows alone (point-in-time)."""
    d = np.asarray(dates).astype("datetime64[D]")
    T = d.shape[0]
    if T == 0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    months = np.unique(d.astype("datetime64[M]"))
    moy = months.astype(np.int64) % 12 + 1
    refm = months[np.isin(moy, REF_MONTHS)]
    next_first = (refm.astype(np.int64) + 1).astype("datetime64[M]").astype("datetime64[D]")
    last_day = (next_first.astype(np.int64) - 1).astype("datetime64[D]")
    ref_date = np.busday_offset(last_day, 0, roll="backward")          # last weekday of the month
    third_fri = np.busday_offset(next_first, 2, roll="forward", weekmask="Fri")
    exit_target = np.busday_offset(third_fri, int(exit_offset) - 1, roll="forward")
    r_rows = np.searchsorted(d, ref_date, side="left")
    x_rows = np.searchsorted(d, exit_target, side="left")
    ok = r_rows < T
    r_safe = np.minimum(r_rows, T - 1)
    lag = (d[r_safe] - ref_date).astype(np.int64)
    ok &= lag <= MAX_REF_LAG_DAYS
    return r_rows[ok], x_rows[ok]


def predicted_index(r, valid, member, row, vol_window):
    """Boolean (N,) mask of the predicted index at reference row `row`, or None without full history."""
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
    order = np.lexsort((np.arange(N), sd))       # lowest volatility first, ties by column (id) order
    k = int(min(N_INDEX, elig.sum()))
    sel = np.zeros(N, dtype=bool)
    sel[order[:k]] = True
    return sel


def target_weights(data, params):
    uni = data.universe
    if uni is None:
        raise ValueError("H-0259 needs the point-in-time S&P 500 universe (data.universe)")
    member = np.asarray(uni, dtype=bool)
    listed = np.asarray(data.listed, dtype=bool)
    vol_window = int(params["vol_window"])
    exit_offset = int(params["exit_offset"])
    T, N = member.shape
    W = np.full((T, N), np.nan)
    r, valid = _daily_returns(data)
    r_rows, x_rows = calendar_rows(data.dates, exit_offset)
    prev = None
    for row, xrow in zip(r_rows, x_rows):
        row = int(row)
        xrow = int(xrow)
        cur = predicted_index(r, valid, member, row, vol_window)
        if cur is None:
            prev = None
            continue
        if prev is not None:
            ent = cur & ~prev
            ext = prev & ~cur & member[row]
            w = np.zeros(N)
            if ent.any() and ext.any():
                w[ent] = 0.5 / ent.sum()
                w[ext] = -0.5 / ext.sum()
            W[row] = w
            held = w != 0.0
            end = min(xrow, T)
            if held.any() and end > row + 1:
                gone = ~(member[row + 1:end] & listed[row + 1:end]) & held[None, :]
                blk = W[row + 1:end]
                blk[gone] = 0.0          # leaves the index or delists: to cash, no re-spreading
                W[row + 1:end] = blk
            if xrow < T and xrow > row:
                W[xrow] = 0.0
        prev = cur
    return W
