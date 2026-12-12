"""H-0274: on-chain usage news not yet in perp prices (learned, gbm), dollar-neutral 5-day cohorts.

Every row t is a decision row (decided after the 00:00 UTC close of day t, executed at the open of t+1).
"""
import numpy as np
from lab.framework.ml import cs_rank, cs_zscore, forward_return, stack, walk_forward

PARAMS = {"n_estimators": 100, "top_k": 3}

# fixed by the card (not tuned, not in the grid)
GBM_FIXED = {"num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 50}
HORIZON = 5                 # label: open t+1 -> open t+6
RETRAIN_EVERY = 63          # ml.retrain_every_days
HOLD = 5                    # cohort held 5 rows (closed at the open of t+6)
COHORT_LEG = 0.1            # each cohort: +0.1 long leg, -0.1 short leg (one fifth of the book)
UNIVERSE_N = 30             # crypto_top_n n (only used if the gate hands over no universe)
UNIVERSE_VOL_DAYS = 30      # 30-day quote volume ranking of crypto_top_n (fallback only)

ADR_DATASET = "coinmetrics_adractcnt_1d."
ADR_KEYS = (
    "1INCHUSDT.P", "AAVEUSDT.P", "ADAUSDT.P", "ALGOUSDT.P", "ALPHAUSDT.P", "BALUSDT.P", "BATUSDT.P",
    "BCHUSDT.P", "BTCUSDT.P", "COMPUSDT.P", "CRVUSDT.P", "DASHUSDT.P", "DOGEUSDT.P", "DOTUSDT.P",
    "EOSUSDT.P", "ETCUSDT.P", "ETHUSDT.P", "FTTUSDT.P", "ICPUSDT.P", "KNCUSDT.P", "LINKUSDT.P",
    "LPTUSDT.P", "LTCUSDT.P", "MANAUSDT.P", "MKRUSDT.P", "NEOUSDT.P", "OMGUSDT.P", "PERPUSDT.P",
    "QNTUSDT.P", "RENUSDT.P", "SNXUSDT.P", "SRMUSDT.P",
)
BTC = "BTCUSDT.P"

ADR_WIN = 60                # baseline window of active addresses (days t-60..t-1)
ADR_MIN_VALID = 50          # at least 50 valid values in those 60 days
ADR_SHORT = 7               # shock numerator window (t-7..t-1)
PERSIST_WIN = 14            # persistence window (t-14..t-1)
PRICE_HIST = 60             # 60 days of daily returns (history requirement and beta window)
RET_WIN = 7                 # 7-day log return
VOL_SHORT, VOL_LONG = 7, 60  # exchange attention
FUND_WIN = 7                # leverage demand
RV_WIN = 30                 # risk


# ----------------------------------------------------------------------------------------------- helpers
def _rolling_sum(x, n):
    """Trailing sum over rows t-n+1..t (NaN skipped) and the count of finite values. Works for T < n."""
    x = np.asarray(x, dtype=np.float64)
    v = np.isfinite(x)
    z = np.where(v, x, 0.0)
    T = x.shape[0]
    pad = np.zeros((1,) + x.shape[1:])
    cs = np.concatenate([pad, np.cumsum(z, axis=0)], axis=0)
    cc = np.concatenate([pad, np.cumsum(v.astype(np.float64), axis=0)], axis=0)
    lo = np.maximum(np.arange(T) + 1 - n, 0)
    return cs[1:] - cs[lo], cc[1:] - cc[lo]


def _rolling_mean(x, n):
    s, c = _rolling_sum(x, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(c > 0, s / np.where(c > 0, c, 1.0), np.nan), c


def _shift(x, k, fill=np.nan):
    """Row shift down by k >= 0 (row t gets row t-k)."""
    out = np.full(x.shape, fill, dtype=np.float64 if x.dtype.kind == "f" else x.dtype)
    if k == 0:
        return x.copy()
    if k < x.shape[0]:
        out[k:] = x[:-k]
    return out


def _windows(x, n):
    """(T, K, n) trailing windows (rows t-n+1..t), NaN-padded before the first row."""
    pad = np.full((n - 1,) + x.shape[1:], np.nan)
    xp = np.concatenate([pad, x], axis=0)
    return np.lib.stride_tricks.sliding_window_view(xp, n, axis=0)


def adr_valid_values(raw):
    """The generic loader carries values forward over empty days; a day carries a new (valid) value only on
    the first finite row and on rows whose value differs from the row before. Others are 'missing'."""
    raw = np.asarray(raw, dtype=np.float64)
    prev = _shift(raw, 1)
    new = np.isfinite(raw) & ~(raw == prev)
    return np.where(new, raw, np.nan)


def onchain_features(adr):
    """adr: (T, K) active addresses with NaN for missing days, row t = UTC day t.
    Uses only days up to t-1 (publication lag). Returns shock, persistence, count of valid values in t-60..t-1."""
    lag = _shift(np.asarray(adr, dtype=np.float64), 1)           # row t holds day t-1
    m60, c60 = _rolling_mean(lag, ADR_WIN)                         # days t-60..t-1
    m7, c7 = _rolling_mean(lag, ADR_SHORT)                         # days t-7..t-1
    with np.errstate(divide="ignore", invalid="ignore"):
        shock = np.log(m7 / m60)
    shock[~np.isfinite(shock)] = np.nan
    med = np.full(lag.shape, np.nan)
    ok = c60 >= ADR_MIN_VALID
    if ok.any():
        med[ok] = np.nanmedian(_windows(lag, ADR_WIN)[ok], axis=-1)
    w14 = _windows(lag, PERSIST_WIN)                               # days t-14..t-1
    valid14 = np.isfinite(w14).sum(axis=-1)
    above = (w14 > med[..., None]).sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        persist = np.where((valid14 > 0) & np.isfinite(med), above / np.maximum(valid14, 1), np.nan)
    return shock, persist, c60


def price_features(ret_co, ret_oc, listed, dollar_volume, funding, btc):
    """Daily log returns close-to-close (valid when listed on t and t-1); returns the four price features and
    the 60-day history flag."""
    r = np.log1p(np.asarray(ret_co, dtype=np.float64)) + np.log1p(np.asarray(ret_oc, dtype=np.float64))
    lst = np.asarray(listed, dtype=bool)
    valid = lst & _shift(lst, 1, fill=False)
    r = np.where(valid, r, np.nan)
    _, n_hist = _rolling_sum(r, PRICE_HIST)
    hist_ok = n_hist >= PRICE_HIST                                 # 60 valid daily returns ending at t

    r7, c7 = _rolling_sum(r, RET_WIN)
    r7 = np.where(c7 >= RET_WIN, r7, np.nan)
    rb = r[:, btc]
    pair = np.isfinite(r) & np.isfinite(rb)[:, None]
    x = np.where(pair, r, np.nan)
    y = np.where(pair, rb[:, None], np.nan)
    sx, n = _rolling_sum(x, PRICE_HIST)
    sy, _ = _rolling_sum(y, PRICE_HIST)
    sxy, _ = _rolling_sum(x * y, PRICE_HIST)
    syy, _ = _rolling_sum(y * y, PRICE_HIST)
    with np.errstate(divide="ignore", invalid="ignore"):
        cov = sxy - sx * sy / n
        var = syy - sy * sy / n
        beta = np.where((n >= PRICE_HIST) & (var > 0), cov / var, np.nan)
    resp = r7 - beta * r7[:, btc][:, None]
    resp[:, btc] = r7[:, btc]                                      # BTC gets its own 7-day return

    dv = np.asarray(dollar_volume, dtype=np.float64)
    a7, _ = _rolling_mean(dv, VOL_SHORT)
    a60, _ = _rolling_mean(dv, VOL_LONG)
    with np.errstate(divide="ignore", invalid="ignore"):
        attention = np.log(a7 / a60)
    attention[~np.isfinite(attention)] = np.nan

    lev, _ = _rolling_mean(np.asarray(funding, dtype=np.float64), FUND_WIN)

    s1, k = _rolling_sum(r, RV_WIN)
    s2, _ = _rolling_sum(r * r, RV_WIN)
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = s1 / k
        risk = np.sqrt(np.maximum(s2 / k - mu * mu, 0.0))
    risk = np.where(k >= RV_WIN, risk, np.nan)
    return resp, attention, lev, risk, hist_ok


def membership(data):
    """The card's crypto_top_n universe: the gate's point-in-time mask. Fallback only if the gate hands over
    none (K-0131): top 30 listed perps by trailing 30-day mean quote volume, ranked on rows <= t."""
    if data.universe is not None:
        return np.asarray(data.universe, dtype=bool)
    dv, _ = _rolling_mean(np.asarray(data.dollar_volume, dtype=np.float64), UNIVERSE_VOL_DAYS)
    lst = np.asarray(data.listed, dtype=bool)
    key = np.where(lst & np.isfinite(dv), dv, -np.inf)
    order = np.argsort(-key, axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(key.shape[1])[None, :].repeat(key.shape[0], 0), axis=1)
    return (rank < UNIVERSE_N) & np.isfinite(key)


def model_score(data, params):
    """Eligibility, six z-scored features, ranked 5-day label, walk-forward gbm. Returns (score, member)."""
    T, N = len(data.dates), len(data.instruments)
    member = membership(data)
    btc = data.col(BTC)

    shock = np.full((T, N), np.nan)
    persist = np.full((T, N), np.nan)
    adr_ok = np.zeros((T, N), dtype=bool)
    cols, raws = [], []
    for key in ADR_KEYS:
        raw = np.asarray(data.series[ADR_DATASET + key], dtype=np.float64)   # missing series raises
        if key in data.instruments:
            cols.append(data.col(key))
            raws.append(raw)
    if not cols:
        raise KeyError("none of the card's Coin Metrics keys is an instrument of the view")
    adr = adr_valid_values(np.stack(raws, axis=1))
    sh, pe, c60 = onchain_features(adr)
    cols = np.asarray(cols)
    shock[:, cols] = sh
    persist[:, cols] = pe
    adr_ok[:, cols] = c60 >= ADR_MIN_VALID

    resp, attention, lev, risk, hist_ok = price_features(
        data.ret_co, data.ret_oc, data.listed, data.dollar_volume, data.extras["funding"], btc)

    feats = [shock, persist, resp, attention, lev, risk]
    elig = member & adr_ok & hist_ok
    for f in feats:
        elig &= np.isfinite(f)
    z = [cs_zscore(np.where(elig, f, np.nan), elig) for f in feats]
    X = stack(*z)
    y = cs_rank(np.where(elig, forward_return(data, HORIZON), np.nan), elig)
    hp = {"n_estimators": int(params["n_estimators"])}
    hp.update(GBM_FIXED)
    score = walk_forward(X, y, horizon=HORIZON, model="gbm", params=hp, retrain_every=RETRAIN_EVERY,
                         universe=member)
    score = np.where(elig & np.isfinite(score), score, np.nan)
    return score, member


def legs(score, top_k):
    """Long / short leg masks per row: top_k and bottom_k scored coins; no leg if fewer than 2*top_k+3."""
    s = np.asarray(score, dtype=np.float64)
    T, N = s.shape
    fin = np.isfinite(s)
    ok = fin.sum(axis=1) >= 2 * top_k + 3
    long_ = np.zeros((T, N), dtype=bool)
    short = np.zeros((T, N), dtype=bool)
    if top_k <= 0 or not ok.any():
        return long_, short
    hi = np.argsort(-np.where(fin, s, -np.inf), axis=1, kind="stable")[:, :top_k]
    lo = np.argsort(np.where(fin, s, np.inf), axis=1, kind="stable")[:, :top_k]
    np.put_along_axis(long_, hi, True, axis=1)
    np.put_along_axis(short, lo, True, axis=1)
    long_ &= ok[:, None]
    short &= ok[:, None]
    return long_, short


def cohort_book(long_, short, member, top_k):
    """Each row opens a cohort (+0.1/top_k long, -0.1/top_k short) held HOLD rows; target at row s sums the
    cohorts of rows s-HOLD+1..s. A coin is closed at the first row outside the universe (and that cohort's
    position is not reopened if it re-enters)."""
    c = (long_.astype(np.float64) - short.astype(np.float64)) * (COHORT_LEG / top_k)
    mem = np.asarray(member, dtype=bool)
    w = np.zeros(c.shape)
    still = mem.copy()
    for j in range(HOLD):
        if j > 0:
            still &= _shift(mem, j, fill=False)
        w += np.where(still, _shift(c, j, fill=0.0), 0.0)
    return w


def target_weights(data, params):
    top_k = int(params["top_k"])
    score, member = model_score(data, params)
    long_, short = legs(score, top_k)
    return cohort_book(long_, short, member, top_k)
