"""H-0230 mechanism events: on a decision date with |mint_z_t| >= z_entry, members in the top fifth of the
gbm score (side +1) and in the bottom fifth (side -1) among scored top-20 members (at least 10 scored).
Same feature and walk_forward pipeline as strategy.py (copied: this is a separate file)."""
import numpy as np
from lab.framework.ml import cs_zscore, forward_return, score_weights, stack, walk_forward

STABLE_KEYS = (
    "coinmetrics_supply_1d.USDCUSDT.P",
    "coinmetrics_supply_1d.BUSDUSDT.P",
    "coinmetrics_supply_1d.PAXUSDT.P",
    "coinmetrics_supply_1d.TUSDUSDT.P",
    "coinmetrics_supply_1d.GUSDUSDT.P",
)
BTC = "BTCUSDT"
G_LAG = 3
Z_WIN = 90
Z_MIN = 60
M30_LAG = 30
BETA_WIN = 60
BETA_MIN = 45
LIQ_WIN = 30
LIQ_MIN = 15
HORIZON = 5
RETRAIN = 63
NUM_LEAVES = 15
LEARNING_RATE = 0.05
TOP = 0.2
MIN_SCORED = 10


def _rolling_sum(x, n):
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
    x = np.asarray(x, dtype=np.float64)
    T = x.shape[0]
    ok = np.isfinite(x)
    idx = np.where(ok, np.arange(T), -1)
    idx = np.maximum.accumulate(idx)
    return np.where(idx >= 0, x[np.maximum(idx, 0)], 0.0)


def stable_features(data):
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
    r = (1.0 + np.asarray(data.ret_co, dtype=np.float64)) * (1.0 + np.asarray(data.ret_oc, dtype=np.float64)) - 1.0
    has = np.isfinite(np.asarray(data.close, dtype=np.float64)) & np.asarray(data.listed, dtype=bool)
    valid = has.copy()
    valid[0] = False
    valid[1:] &= has[:-1]
    valid &= np.isfinite(r)
    return np.where(valid, r, 0.0), valid


def beta_btc(data, cols):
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
    out[:, b] = np.where(n_btc >= BETA_MIN, 1.0, np.nan)
    return out


def liquidity(data, cols):
    T, N = len(data.dates), len(data.instruments)
    out = np.full((T, N), np.nan)
    if len(cols) == 0 or T < LIQ_WIN:
        return out
    dv = np.asarray(data.dollar_volume, dtype=np.float64)[:, cols]
    dv = np.where(np.isfinite(dv), dv, np.nan)
    win = np.lib.stride_tricks.sliding_window_view(dv, LIQ_WIN, axis=0)
    srt = np.sort(win, axis=-1)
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
    uni = data.universe
    if uni is None:
        raise ValueError("H-0230 needs the card's crypto_top_n universe (data.universe is None)")
    uni = np.asarray(uni, dtype=bool)
    T, N = uni.shape
    cols = np.flatnonzero(uni.any(axis=0) | (np.arange(N) == data.col(BTC)))
    mint_z, mint_30 = stable_features(data)
    beta = np.where(uni, beta_btc(data, cols), np.nan)
    liq = np.where(uni, liquidity(data, cols), np.nan)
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


def events(data, params):
    score, mint_z, uni = model_scores(data, params)
    n_scored = np.isfinite(score).sum(axis=1)
    shock = np.isfinite(mint_z) & (np.abs(mint_z) >= float(params["z_entry"]))
    ev_row = shock & (n_scored >= MIN_SCORED)
    sw = np.asarray(score_weights(score, uni, top=TOP, bottom=TOP, min_names=MIN_SCORED), dtype=np.float64)
    sw = np.where(np.isfinite(sw), sw, 0.0)
    tradable = np.asarray(data.tradable, dtype=bool)
    mask = ev_row[:, None] & (sw != 0.0) & uni & tradable
    side = np.where(sw > 0, 1.0, -1.0)
    side = np.where(mask, side, 0.0)
    return mask, side
