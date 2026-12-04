"""H-0239: lottery state vs coin news in crypto perps, learned (gbm), beta-balanced weekly 8-week sleeves.

Rules of the card and where they live:
- BTCUSDT.P is the market factor, never scored or traded          -> scored_universe()
- scored = universe member with 90 complete daily return bars      -> compute_features()
- features tail_max, tail_min, beta_90, liq, vol_surge, age       -> compute_features()
- each z-scored across the scored members of the date (framework) -> model_scores()
- label: 56-day forward total return, ranked across the universe   -> model_scores()
- gbm via walk_forward, expanding, refit every 56 rows             -> model_scores()
- Monday decisions, top / bottom leg_frac, >= 10 scored names      -> monday_legs()
- beta-balanced legs (betas floored at 0.3), a + b = 1             -> sleeve_vector()
- each sleeve 1/8 of gross, held 56 days, universe exits to cash  -> build_book()
"""
import numpy as np
from lab.framework.ml import cs_rank, cs_zscore, forward_return, stack, walk_forward

PARAMS = {"leg_frac": 0.2, "n_estimators": 100}

BTC = "BTCUSDT.P"
HORIZON = 56            # ml.horizon_days: label horizon = purge = sleeve hold
RETRAIN_EVERY = 56      # ml.retrain_every_days
GBM_FIXED = {"num_leaves": 8, "learning_rate": 0.05, "min_child_samples": 100,
             "subsample": 0.8, "colsample": 0.8}
BETA_DAYS = 90
TAIL_DAYS = 60
TAIL_K = 5
LIQ_DAYS = 30
SURGE_LONG_DAYS = 90
AGE_CAP = 365
MIN_NAMES = 10
N_SLEEVES = 8
HOLD_DAYS = 56
BETA_FLOOR = 0.3
FEATURE_NAMES = ("tail_max", "tail_min", "beta_90", "liq", "vol_surge", "age")


def rolling_count(ok, n):
    """Number of True values in the trailing n rows ending at row t (0 before n rows exist)."""
    ok = np.asarray(ok, dtype=np.int64)
    T = ok.shape[0]
    c = np.zeros((T + 1,) + ok.shape[1:], dtype=np.int64)
    c[1:] = np.cumsum(ok, axis=0)
    out = np.zeros(ok.shape, dtype=np.int64)
    if T >= n:
        out[n - 1:] = c[n:] - c[:T - n + 1]
    return out


def daily_returns(data):
    """Close-to-close total return r[t] and its validity (bars on t and t-1 both exist)."""
    listed = np.asarray(data.listed, dtype=bool)
    close = np.asarray(data.close, dtype=np.float64)
    bar = listed & np.isfinite(close)
    r = (1.0 + np.asarray(data.ret_co, dtype=np.float64)) * (1.0 + np.asarray(data.ret_oc, dtype=np.float64)) - 1.0
    ok = bar.copy()
    ok[0] = False
    ok[1:] &= bar[:-1]
    ok &= np.isfinite(r)
    r = np.where(ok, r, np.nan)
    return r, ok, bar


def scored_universe(data):
    uni = data.universe
    if uni is None:
        raise ValueError("H-0239 needs the crypto_top_n point-in-time universe; data.universe is None")
    uni_s = np.asarray(uni, dtype=bool).copy()
    uni_s[:, data.col(BTC)] = False          # market factor: not scored, not traded
    return uni_s


def compute_features(data, uni_s):
    """Raw features (T, N) for every scored (date, coin); NaN elsewhere. Returns (feats dict, scored mask)."""
    T, N = len(data.dates), len(data.instruments)
    b = data.col(BTC)
    r, ok, bar = daily_returns(data)
    rb = r[:, b]
    full = rolling_count(ok, BETA_DAYS) == BETA_DAYS
    full_b = rolling_count(ok[:, b], BETA_DAYS) == BETA_DAYS
    elig = uni_s & full & full_b[:, None]
    dv = np.asarray(data.dollar_volume, dtype=np.float64)
    n_bars = np.cumsum(bar, axis=0)

    feats = {name: np.full((T, N), np.nan) for name in FEATURE_NAMES}
    tt, jj = np.nonzero(elig)
    if tt.size:
        k = np.arange(BETA_DAYS)
        rows = tt[:, None] - k[None, :]              # column 0 = row t, column k = row t-k (all >= 1)
        Ri = r[rows, jj[:, None]]
        Rb = rb[rows]
        xd = Ri - Ri.mean(axis=1, keepdims=True)
        yd = Rb - Rb.mean(axis=1, keepdims=True)
        var_b = (yd * yd).sum(axis=1)
        beta = np.where(var_b > 0, (xd * yd).sum(axis=1) / np.where(var_b > 0, var_b, 1.0), np.nan)
        res = Ri[:, :TAIL_DAYS] - beta[:, None] * Rb[:, :TAIL_DAYS]
        srt = np.sort(res, axis=1)
        tail_max = srt[:, -TAIL_K:].mean(axis=1)
        tail_min = srt[:, :TAIL_K].mean(axis=1)
        V = dv[rows[:, :SURGE_LONG_DAYS], jj[:, None]]
        med30 = np.median(V[:, :LIQ_DAYS], axis=1)
        m30 = V[:, :LIQ_DAYS].mean(axis=1)
        m90 = V.mean(axis=1)
        good_med = np.isfinite(med30) & (med30 > 0)
        liq = np.where(good_med, np.log(np.where(good_med, med30, 1.0)), np.nan)
        good_s = np.isfinite(m30) & np.isfinite(m90) & (m30 > 0) & (m90 > 0)
        surge = np.where(good_s, np.log(np.where(good_s, m30, 1.0) / np.where(good_s, m90, 1.0)), np.nan)
        age = np.log(np.minimum(n_bars[tt, jj], AGE_CAP).astype(np.float64))
        for name, v in (("tail_max", tail_max), ("tail_min", tail_min), ("beta_90", beta),
                        ("liq", liq), ("vol_surge", surge), ("age", age)):
            feats[name][tt, jj] = v
    scored = elig.copy()
    for name in FEATURE_NAMES:
        scored &= np.isfinite(feats[name])
    for name in FEATURE_NAMES:
        feats[name] = np.where(scored, feats[name], np.nan)
    return feats, scored


def zscore_features(feats, scored):
    """Framework cross-sectional z-score over the scored members; a feature with no dispersion
    across the scored members on a date (e.g. every coin's age capped at 365) is set to 0, not NaN."""
    out = []
    for name in FEATURE_NAMES:
        z = np.asarray(cs_zscore(feats[name], scored), dtype=np.float64)
        z = np.where(scored & ~np.isfinite(z), 0.0, z)
        z = np.where(scored, z, np.nan)
        out.append(z)
    return out


def model_scores(data, params, uni_s, feats, scored):
    X = stack(*zscore_features(feats, scored))
    y = cs_rank(forward_return(data, HORIZON), uni_s)
    gbm_params = dict(GBM_FIXED)
    gbm_params["n_estimators"] = int(params["n_estimators"])
    score = walk_forward(X, y, horizon=HORIZON, model="gbm", params=gbm_params,
                         retrain_every=RETRAIN_EVERY, universe=data.universe)
    score = np.asarray(score, dtype=np.float64)
    return np.where(scored, score, np.nan)


def day_numbers(dates):
    return np.asarray(dates).astype("datetime64[D]").astype(np.int64)


def monday_rows(dates):
    # 1970-01-01 (day 0) was a Thursday, so (day + 3) % 7 == 0 is a Monday (UTC dates)
    return np.nonzero((day_numbers(dates) + 3) % 7 == 0)[0]


def leg_members(score_row, beta_row, scored_row, leg_frac):
    """(longs, shorts) column indices for one decision row, or None if fewer than MIN_NAMES scored."""
    ok = scored_row & np.isfinite(score_row) & np.isfinite(beta_row)
    idx = np.nonzero(ok)[0]
    n = idx.size
    if n < MIN_NAMES:
        return None
    k = max(1, int(np.floor(float(leg_frac) * n + 1e-9)))
    order = idx[np.argsort(-score_row[idx], kind="stable")]
    return order[:k], order[n - k:]


def sleeve_vector(longs, shorts, beta_row, n_cols):
    """Beta-balanced legs: a * mean beta_long = b * mean beta_short, a + b = 1, scaled to 1/N_SLEEVES."""
    bl = np.maximum(beta_row[longs], BETA_FLOOR).mean()
    bs = np.maximum(beta_row[shorts], BETA_FLOOR).mean()
    a = bs / (bl + bs)
    b = bl / (bl + bs)
    w = np.zeros(n_cols)
    w[longs] = a / len(longs)
    w[shorts] = -b / len(shorts)
    return w / N_SLEEVES


def build_book(score, beta, scored, uni_s, dates, leg_frac):
    T, N = score.shape
    W = np.zeros((T, N))
    dn = day_numbers(dates)
    for m in monday_rows(dates):
        legs = leg_members(score[m], beta[m], scored[m], leg_frac)
        if legs is None:
            continue                          # this week's sleeve stays in cash
        w = sleeve_vector(legs[0], legs[1], beta[m], N)
        end = int(np.searchsorted(dn, dn[m] + HOLD_DAYS, side="left"))
        alive = np.logical_and.accumulate(uni_s[m:end], axis=0)   # left the universe -> cash until sleeve ends
        W[m:end] += w[None, :] * alive
    return W


def entry_events(score, beta, scored, uni_s, tradable, dates, leg_frac):
    """Mechanism event (same code as diagnostic.py, kept here so the tests can reach it): at a Monday row a coin
    enters the long (+1) or short (-1) leg having not been in that leg at the previous Monday decision."""
    T, N = score.shape
    mask = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N))
    prev_long = np.zeros(N, dtype=bool)
    prev_short = np.zeros(N, dtype=bool)
    for m in monday_rows(dates):
        legs = leg_members(score[m], beta[m], scored[m], leg_frac)
        cur_long = np.zeros(N, dtype=bool)
        cur_short = np.zeros(N, dtype=bool)
        if legs is not None:
            cur_long[legs[0]] = True
            cur_short[legs[1]] = True
        ok = uni_s[m] & tradable[m]
        new_long = cur_long & ~prev_long & ok
        new_short = cur_short & ~prev_short & ok
        mask[m] = new_long | new_short
        side[m] = np.where(new_long, 1.0, np.where(new_short, -1.0, 0.0))
        prev_long, prev_short = cur_long, cur_short
    side = np.where(mask, side, 1.0)
    return mask, side


def target_weights(data, params):
    uni_s = scored_universe(data)
    feats, scored = compute_features(data, uni_s)
    score = model_scores(data, params, uni_s, feats, scored)
    return build_book(score, feats["beta_90"], scored, uni_s, data.dates, params["leg_frac"])
