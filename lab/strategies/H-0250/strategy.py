"""H-0250: accruals x external financing x idiosyncratic risk, learned at the 10-Q/10-K filing.

LIQ-500, fresh-filing rows only, gbm walk-forward score, entry at the trailing-63-session
(1 - top) quantile of fresh-filer scores, +0.03 five-session slots hedged with the top-100
liquid members, netted, gross capped at 1.0.
"""
import numpy as np
from lab.framework.api import total_return_index
from lab.framework.ml import cs_rank, cs_zscore, forward_return, stack, walk_forward

PARAMS = {"n_estimators": 100, "top": 0.2}

HORIZON = 5            # ml.horizon_days
RETRAIN_EVERY = 63     # ml.retrain_every_days
MIN_TRAIN_ROWS = 3000  # first fit once at least 3000 fresh-filing training rows exist
QUIET = 20             # no SF1 change in the previous 20 sessions
RET_WIN = 21           # pre-filing return window
VOL_WIN = 63           # idiosyncratic volatility window
VOL_MIN = 50           # at least 50 valid days
THR_WIN = 63           # trailing window of fresh-filer scores for the entry threshold
THR_MIN = 50           # fewer scores -> no entries
HOLD = 5               # slot length in sessions
SLOT_W = 0.03          # long weight per slot (and hedge per slot)
HEDGE_RANK = 100       # liq_rank <= 100
GBM_PARAMS = {"num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 200,
              "subsample": 0.8, "colsample": 1.0}
MIN_TRAIN_DAYS = 60    # framework minimum; the card's binding rule is the 3000-row count

SF1_CHANGE_FIELDS = ("sf1_art_netinc", "sf1_art_ncfo", "sf1_art_assets",
                     "sf1_art_ncfcommon", "sf1_art_ncfdebt")


def _shift(x, k, fill):
    """x shifted down by k rows (row t holds x[t-k]); first k rows = fill."""
    out = np.empty_like(x)
    out[:k] = fill
    out[k:] = x[:-k] if k > 0 else x
    return out


def _fresh_rows(data):
    """(T, N) bool: a new finite SF1 ART value became usable on row t (differs from t-1)
    and no such change happened on rows t-20..t-1."""
    T, N = len(data.dates), len(data.instruments)
    change = np.zeros((T, N), dtype=bool)
    for f in SF1_CHANGE_FIELDS:
        a = np.asarray(data.extras[f], dtype=np.float64)
        prev = _shift(a, 1, np.nan)
        ch = np.isfinite(a) & ~(prev == a)
        ch[0] = False                      # nothing to compare with on the first row
        change |= ch
    c = np.cumsum(change.astype(np.int32), axis=0)
    prior = c - change.astype(np.int32)                  # changes on rows <= t-1
    prior_q = _shift(c, QUIET + 1, 0)                    # changes on rows <= t-21
    recent = prior - prior_q                             # changes on rows t-20..t-1
    return change & (recent == 0)


def _daily_ret(data):
    """(T, N) daily total return close-to-close, NaN on days without a valid price."""
    r = (1.0 + np.asarray(data.ret_co, dtype=np.float64)) * (1.0 + np.asarray(data.ret_oc, dtype=np.float64)) - 1.0
    valid = np.asarray(data.listed, dtype=bool) & np.isfinite(np.asarray(data.close, dtype=np.float64))
    return np.where(valid, r, np.nan)


def _rolling_nanstd(x, win, min_n):
    """Trailing std (ddof=1) over win rows ending at t, NaN-skipping, NaN with < min_n values."""
    ok = np.isfinite(x)
    v = np.where(ok, x, 0.0)
    T = x.shape[0]
    z = np.zeros((1,) + x.shape[1:])
    c1 = np.concatenate([z, np.cumsum(v, axis=0)])
    c2 = np.concatenate([z, np.cumsum(v * v, axis=0)])
    cn = np.concatenate([z, np.cumsum(ok.astype(np.float64), axis=0)])
    lo = np.maximum(np.arange(T) - win + 1, 0)
    hi = np.arange(T) + 1
    s1 = c1[hi] - c1[lo]
    s2 = c2[hi] - c2[lo]
    n = cn[hi] - cn[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        var = (s2 - s1 * s1 / n) / (n - 1.0)
    var = np.maximum(var, 0.0)
    return np.where(n >= min_n, np.sqrt(var), np.nan)


def _features(data):
    """Returns (X (T,N,5), fresh_elig (T,N) bool). Features z-scored across eligible members of
    each session, NaN on rows that are not eligible fresh-filing rows."""
    uni = data.universe
    if uni is None:
        raise ValueError("H-0250 needs the point-in-time LIQ-500 universe")
    uni = np.asarray(uni, dtype=bool)
    ex = data.extras
    netinc = np.asarray(ex["sf1_art_netinc"], dtype=np.float64)
    ncfo = np.asarray(ex["sf1_art_ncfo"], dtype=np.float64)
    assets = np.asarray(ex["sf1_art_assets"], dtype=np.float64)
    ncfcommon = np.asarray(ex["sf1_art_ncfcommon"], dtype=np.float64)
    ncfdebt = np.asarray(ex["sf1_art_ncfdebt"], dtype=np.float64)
    deposits = np.asarray(ex["sf1_art_deposits"], dtype=np.float64)

    pos_assets = np.isfinite(assets) & (assets > 0)
    a = np.where(pos_assets, assets, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        accruals = (netinc - ncfo) / a
        eq_fin = ncfcommon / a
        debt_fin = ncfdebt / a

    # pre-filing return: total return over the 21 sessions ending at t
    T = len(data.dates)
    tri = np.asarray(total_return_index(data), dtype=np.float64)
    listed = np.asarray(data.listed, dtype=bool)
    ret21 = np.full(tri.shape, np.nan)
    if T > RET_WIN:
        with np.errstate(invalid="ignore", divide="ignore"):
            ret21[RET_WIN:] = tri[RET_WIN:] / tri[:-RET_WIN] - 1.0
        ret21[RET_WIN:] = np.where(listed[RET_WIN:] & listed[:-RET_WIN], ret21[RET_WIN:], np.nan)

    # idiosyncratic volatility: std over 63 sessions of r - equal-weight member return
    r = _daily_ret(data)
    rm = np.where(uni, r, np.nan)
    cnt = np.isfinite(rm).sum(axis=1)
    ew = np.where(cnt > 0, np.nansum(np.where(np.isfinite(rm), rm, 0.0), axis=1) / np.maximum(cnt, 1), np.nan)
    ivol = _rolling_nanstd(r - ew[:, None], VOL_WIN, VOL_MIN)

    raw = [accruals, eq_fin, debt_fin, ret21, ivol]
    complete = np.ones(uni.shape, dtype=bool)
    for f in raw:
        complete &= np.isfinite(f)
    not_bank = ~(deposits > 0)          # NaN deposits = no deposits reported -> not a bank
    elig = uni & not_bank & pos_assets & complete

    z = [np.where(elig, cs_zscore(np.where(elig, f, np.nan), elig), np.nan) for f in raw]
    fresh_elig = _fresh_rows(data) & elig
    zf = [np.where(fresh_elig, f, np.nan) for f in z]
    return stack(*zf), fresh_elig


def _scores(data, params):
    X, fresh_elig = _features(data)
    uni = np.asarray(data.universe, dtype=bool)
    y = cs_rank(forward_return(data, HORIZON), uni)
    score = walk_forward(X, y, horizon=HORIZON, model="gbm",
                         params=dict(GBM_PARAMS, n_estimators=int(params["n_estimators"])),
                         retrain_every=RETRAIN_EVERY, universe=uni, min_train_days=MIN_TRAIN_DAYS)
    score = np.asarray(score, dtype=np.float64)
    score = np.where(_first_fit_mask(X, y, fresh_elig)[:, None], score, np.nan)
    return np.where(fresh_elig, score, np.nan)


def _first_fit_mask(X, y, fresh_elig):
    """(T,) bool: rows on or after the first refit row (walk_forward refits on rows that are
    multiples of RETRAIN_EVERY) at which >= MIN_TRAIN_ROWS fresh-filing training rows exist.
    Row r is a training row at t when its features and label are complete and its label
    (open r+1 -> open r+6) is known, i.e. r <= t - HORIZON - 1."""
    T = X.shape[0]
    usable = fresh_elig & np.all(np.isfinite(X), axis=2) & np.isfinite(np.asarray(y, dtype=np.float64))
    avail = _shift(np.cumsum(usable.sum(axis=1)), HORIZON + 1, 0)
    rows = np.arange(T)
    ok = (rows % RETRAIN_EVERY == 0) & (avail >= MIN_TRAIN_ROWS)
    if not ok.any():
        return np.zeros(T, dtype=bool)
    return rows >= int(np.argmax(ok))


def _entries(data, params):
    """(T, N) bool: fresh filer whose score is >= the (1 - top) quantile of all fresh-filer
    scores of rows t-62..t (at least 50 scores)."""
    return _threshold_entries(_scores(data, params), float(params["top"]))


def _threshold_entries(s, top):
    T, N = s.shape
    ok = np.isfinite(s)
    rows, cols = np.nonzero(ok)                 # row-major: sorted by row
    vals = s[rows, cols]
    off = np.searchsorted(rows, np.arange(T + 1), side="left")
    ent = np.zeros((T, N), dtype=bool)
    for t in range(T):
        if off[t + 1] == off[t]:
            continue
        lo = off[max(t - THR_WIN + 1, 0)]
        window = vals[lo:off[t + 1]]
        if window.size < THR_MIN:
            continue
        q = np.quantile(window, 1.0 - top)
        ent[t] = ok[t] & (s[t] >= q)
    return ent


def target_weights(data, params):
    uni = np.asarray(data.universe, dtype=bool)
    liq = np.asarray(data.extras["liq_rank"], dtype=np.float64)
    return _book(_entries(data, params), uni, liq)


def _book(ent, uni, liq):
    T, N = ent.shape

    # slot opened at row e is held on decision rows e..e+4 (open e+1 to open e+6); it is
    # closed early at the first decision row where the stock is not a LIQ-500 member
    # (no overlapping slots in one stock: fresh rows are >= 21 sessions apart)
    active_k = []
    mem_chain = np.ones((T, N), dtype=bool)          # member on rows s-k+1..s
    for k in range(HOLD):
        if k > 0:
            mem_chain = mem_chain & _shift(uni, k - 1, False)
        active_k.append(_shift(ent, k, False) & mem_chain)
    long_on = np.zeros((T, N), dtype=bool)
    for a in active_k:
        long_on |= a
    w = np.where(long_on, SLOT_W, 0.0)

    # hedge: each live slot -0.03 spread over the top-100 liquid members of its entry row,
    # excluding stocks held long now (and non-members now), netted across slots
    basket = uni & (liq <= HEDGE_RANK)
    for k, a in enumerate(active_k):
        n_slots = a.sum(axis=1).astype(np.float64)
        b = _shift(basket, k, False) & ~long_on & uni
        nb = b.sum(axis=1).astype(np.float64)
        per = np.where(nb > 0, SLOT_W * n_slots / np.maximum(nb, 1.0), 0.0)
        w = w - per[:, None] * b

    gross = np.abs(w).sum(axis=1)
    scale = np.where(gross > 1.0, 1.0 / np.maximum(gross, 1e-12), 1.0)
    return w * scale[:, None]
