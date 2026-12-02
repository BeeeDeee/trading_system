"""H-0230: fiat stablecoin mint shocks re-order crypto (learned).

Spot top-20 (crypto_top_n), BTCUSDT core plus overlapping 5-day sleeves of 20 % NAV in the
top fifth of a walk-forward LightGBM score on [mint_z, mint_30, beta_btc, liq].
Row t is decided after the 00:00 UTC close of day t and executed at the open of t+1.
"""
import numpy as np
from lab.framework.ml import cs_zscore, forward_return, score_weights, stack, walk_forward

PARAMS = {"n_estimators": 100, "z_entry": 1.5}

# fixed by the card (not grid parameters)
STABLE_KEYS = (
    "coinmetrics_supply_1d.USDCUSDT.P",
    "coinmetrics_supply_1d.BUSDUSDT.P",
    "coinmetrics_supply_1d.PAXUSDT.P",
    "coinmetrics_supply_1d.TUSDUSDT.P",
    "coinmetrics_supply_1d.GUSDUSDT.P",
)
BTC = "BTCUSDT"
G_LAG = 3            # g_t = log S_t - log S_{t-3}
Z_WIN = 90           # days t-89..t
Z_MIN = 60           # valid g values needed
M30_LAG = 30         # mint_30 = log S_t - log S_{t-30}
BETA_WIN = 60
BETA_MIN = 45
LIQ_WIN = 30
LIQ_MIN = 15         # valid volume days needed for the 30-day median (approximation, see summary)
HORIZON = 5          # ml.horizon_days
RETRAIN = 63         # ml.retrain_every_days
NUM_LEAVES = 15
LEARNING_RATE = 0.05
TOP = 0.2            # top fifth
MIN_SCORED = 10
SLEEVE = 0.2         # NAV per sleeve
HOLD = 5             # sleeve held from open t+1 to open t+6


def _rolling_sum(x, n):
    """Trailing sum over rows t-n+1..t (partial at the start), x float64 with no NaN."""
    c = np.cumsum(x, axis=0)
    out = c.copy()
    if c.shape[0] > n:
        out[n:] = c[n:] - c[:-n]
    return out


def _lag(x, k):
    out = np.full_like(x, np.nan)
    if x.shape[0] > k:
        out[k:] = x[:-k]
    return out


def _ffill_zero(x):
    """Last known value; 0 before the first value."""
    x = np.asarray(x, dtype=np.float64)
    T = x.shape[0]
    ok = np.isfinite(x)
    idx = np.where(ok, np.arange(T), -1)
    idx = np.maximum.accumulate(idx)
    out = np.where(idx >= 0, x[np.maximum(idx, 0)], 0.0)
    return out


def stable_features(data):
    """Date-level mint_z_t and mint_30_t, (T,) each."""
    S = np.zeros(len(data.dates), dtype=np.float64)
    for key in STABLE_KEYS:
        S = S + _ffill_zero(data.series[key])
    with np.errstate(divide="ignore", invalid="ignore"):
        logS = np.where(S > 0, np.log(np.where(S > 0, S, 1.0)), np.nan)
    g = logS - _lag(logS, G_LAG)
    ok = np.isfinite(g)
    gz = np.where(ok, g, 0.0)
    n = _rolling_sum(ok.astype(np.float64), Z_WIN)
    s1 = _rolling_sum(gz, Z_WIN)
    s2 = _rolling_sum(gz * gz, Z_WIN)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = s1 / n
        var = np.maximum(s2 / n - mean * mean, 0.0)
        sd = np.sqrt(var)
        z = (g - mean) / sd
    z = np.where((n >= Z_MIN) & ok & (sd > 1e-12), z, np.nan)
    m30 = logS - _lag(logS, M30_LAG)
    return z, m30


def coin_returns(data):
    """Close-to-close total return of row t and its validity (price at t-1 and t)."""
    r = (1.0 + np.asarray(data.ret_co, dtype=np.float64)) * (1.0 + np.asarray(data.ret_oc, dtype=np.float64)) - 1.0
    has = np.isfinite(np.asarray(data.close, dtype=np.float64)) & np.asarray(data.listed, dtype=bool)
    valid = has.copy()
    valid[0] = False
    valid[1:] &= has[:-1]
    valid &= np.isfinite(r)
    return np.where(valid, r, 0.0), valid


def beta_btc(data, cols):
    """60-day OLS slope of the coin's close-to-close return on BTC's (>= 45 valid pairs); BTC = 1."""
    T, N = len(data.dates), len(data.instruments)
    b = data.col(BTC)
    r, valid = coin_returns(data)
    x = r[:, b][:, None]
    vx = valid[:, b][:, None]
    out = np.full((T, N), np.nan)
    if len(cols) == 0:
        return out
    y = r[:, cols]
    m = (valid[:, cols] & vx).astype(np.float64)
    xm = x * m
    ym = y * m
    n = _rolling_sum(m, BETA_WIN)
    sx = _rolling_sum(xm, BETA_WIN)
    sy = _rolling_sum(ym, BETA_WIN)
    sxx = _rolling_sum(xm * x, BETA_WIN)
    sxy = _rolling_sum(xm * y, BETA_WIN)
    den = n * sxx - sx * sx
    with np.errstate(divide="ignore", invalid="ignore"):
        beta = (n * sxy - sx * sy) / den
    beta = np.where((n >= BETA_MIN) & (den > 1e-18), beta, np.nan)
    out[:, cols] = beta
    n_btc = _rolling_sum(vx[:, 0].astype(np.float64), BETA_WIN)
    out[:, b] = np.where(n_btc >= BETA_MIN, 1.0, np.nan)      # BTC itself = 1
    return out


def liquidity(data, cols):
    """log of the trailing 30-day median daily quote volume (>= LIQ_MIN valid days)."""
    T, N = len(data.dates), len(data.instruments)
    out = np.full((T, N), np.nan)
    if len(cols) == 0 or T < LIQ_WIN:
        return out
    dv = np.asarray(data.dollar_volume, dtype=np.float64)[:, cols]
    dv = np.where(np.isfinite(dv), dv, np.nan)
    win = np.lib.stride_tricks.sliding_window_view(dv, LIQ_WIN, axis=0)   # (T-W+1, n, W), rows t-W+1..t
    srt = np.sort(win, axis=-1)                                           # NaN sort last
    cnt = np.isfinite(win).sum(axis=-1)
    lo = np.clip((cnt - 1) // 2, 0, LIQ_WIN - 1)
    hi = np.clip(cnt // 2, 0, LIQ_WIN - 1)
    med = 0.5 * (np.take_along_axis(srt, lo[..., None], axis=-1)[..., 0]
                 + np.take_along_axis(srt, hi[..., None], axis=-1)[..., 0])
    with np.errstate(divide="ignore", invalid="ignore"):
        lq = np.where((cnt >= LIQ_MIN) & (med > 0), np.log(np.where(med > 0, med, 1.0)), np.nan)
    block = np.full((T, len(cols)), np.nan)
    block[LIQ_WIN - 1:] = lq
    out[:, cols] = block
    return out


def model_scores(data, params):
    """Point-in-time walk-forward gbm scores (T, N) and the date-level mint_z (T,)."""
    uni = data.universe
    if uni is None:
        raise ValueError("H-0230 needs the card's crypto_top_n universe (data.universe is None)")
    uni = np.asarray(uni, dtype=bool)
    T, N = uni.shape
    data.col(BTC)                                   # fail loudly if BTC is missing
    # per-column features: a column's values at row t depend only on its own rows <= t, and only
    # cells where the column is a member are used, so restricting the computation to columns that
    # are ever members does not change any used value (speed only).
    cols = np.flatnonzero(uni.any(axis=0) | (np.arange(N) == data.col(BTC)))
    mint_z, mint_30 = stable_features(data)
    beta = beta_btc(data, cols)
    liq = liquidity(data, cols)
    beta = np.where(uni, beta, np.nan)
    liq = np.where(uni, liq, np.nan)
    mz = np.where(uni, mint_z[:, None], np.nan)
    m30 = np.where(uni, mint_30[:, None], np.nan)
    X = stack(mz, m30, cs_zscore(beta, uni), cs_zscore(liq, uni))
    y = forward_return(data, HORIZON)
    score = walk_forward(
        X, y, horizon=HORIZON, model="gbm",
        params={"n_estimators": int(params["n_estimators"]), "num_leaves": NUM_LEAVES,
                "learning_rate": LEARNING_RATE},
        retrain_every=RETRAIN, universe=uni, train_days=None, seed=0)
    score = np.where(uni, np.asarray(score, dtype=np.float64), np.nan)
    return score, mint_z, uni


def target_weights(data, params):
    T, N = len(data.dates), len(data.instruments)
    b = data.col(BTC)
    score, mint_z, uni = model_scores(data, params)
    n_scored = np.isfinite(score).sum(axis=1)
    shock = np.isfinite(mint_z) & (np.abs(mint_z) >= float(params["z_entry"]))
    open_row = shock & (n_scored >= MIN_SCORED)
    sw = np.asarray(score_weights(score, uni, top=TOP, bottom=0.0, min_names=MIN_SCORED), dtype=np.float64)
    sw = np.where(np.isfinite(sw), sw, 0.0)
    sw = np.maximum(sw, 0.0)
    tot = sw.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        sw = np.where(tot > 0, sw / tot, 0.0)
    vec = np.where(open_row[:, None], SLEEVE * sw, 0.0)       # sleeve opened on row t
    sleeves = np.zeros((T, N))
    for k in range(HOLD):                                      # rows t..t+4 -> held open t+1 .. open t+6
        if k == 0:
            sleeves += vec
        elif T > k:
            sleeves[k:] += vec[:-k]
    sleeves = np.where(uni, sleeves, 0.0)                      # left the universe -> back to BTC
    w = sleeves.copy()
    # BTC core = the rest of NAV; the engine refuses non-members, so on a row where BTCUSDT is not a
    # universe member (e.g. before the universe is defined) the core is held in cash instead.
    core = 1.0 - sleeves.sum(axis=1)
    w[:, b] += np.where(uni[:, b], core, 0.0)
    return w
