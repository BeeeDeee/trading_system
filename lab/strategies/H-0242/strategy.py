"""H-0242 Credit-cycle distress premium, learned.

LIQ-500 long-only, monthly decisions, LightGBM (framework walk_forward) on four stock
characteristics (market leverage, 126-session vol, log market cap, TTM ROA; cross-sectional
percentile ranks among scored members) and two raw date-level credit inputs (Baa-Aaa spread
level and its 126-session change). Book = average of the last 3 monthly top-`top` tranches.
"""
import numpy as np
from lab.framework.ml import cs_rank, forward_return, score_weights, stack, walk_forward

PARAMS = {"n_estimators": 100, "top": 0.2}

# fixed by the card (not in signal.params)
HORIZON = 60            # label horizon and purge
RETRAIN = 252           # refit every 252 rows, expanding window
VOL_WIN = 126           # realized-vol window (sessions)
VOL_MIN = 100           # minimum valid returns in the window
DSPREAD = 126           # spread change lookback (sessions)
MIN_NAMES = 50          # fewer scored members: empty tranche
N_TRANCHES = 3          # tranches averaged (each held ~3 months)
GBM_FIXED = {"num_leaves": 8, "learning_rate": 0.05, "min_child_samples": 2000,
             "subsample": 0.5, "colsample": 1.0}
CHUNK = 512             # columns per block in the per-stock feature loops (memory)


# ----------------------------------------------------------------------------- calendar
def decision_rows(dates):
    """Rows decided after the close of the last trading session of each calendar month.

    The last session is not knowable from data.dates (no future dates), so row t is a
    decision if the next weekday after its date (np.busday_offset, weekends only, no
    exchange holidays) falls in another month. If a month's last weekday was not a
    session (e.g. Memorial Day 31 May, Good Friday at the end of March) that month has no
    such row; the decision is then taken at the first session of the next month (one
    session late), known point-in-time. Row 0 is also a decision (start the book).
    """
    d = np.asarray(dates).astype("datetime64[D]")
    T = d.shape[0]
    if T == 0:
        return np.zeros(0, dtype=np.int64)
    month = d.astype("datetime64[M]")
    nxt = np.busday_offset(d, 1, roll="backward")
    is_last = nxt.astype("datetime64[M]") != month
    flag = is_last.copy()
    flag[0] = True
    starts = np.flatnonzero(np.concatenate([[True], month[1:] != month[:-1]]))
    for i in range(1, starts.shape[0]):
        a, b = starts[i - 1], starts[i]
        if not is_last[a:b].any():
            flag[b] = True
    return np.flatnonzero(flag)


# ----------------------------------------------------------------------------- stock features
def daily_log_growth(ret_co, ret_oc):
    """log of (1 + ret_co)(1 + ret_oc); 0 where a return is missing."""
    g = (1.0 + np.asarray(ret_co, dtype=np.float64)) * (1.0 + np.asarray(ret_oc, dtype=np.float64))
    g = np.where(np.isfinite(g), g, 1.0)
    return np.log(np.maximum(g, 1e-6))


def anchored_mcap(mc, logg):
    """sf1 marketcap at its latest usable value, grown by total return from the first
    session the value is usable (that session's return included) through t; re-anchored
    whenever the field value changes. NaN where the field is NaN."""
    mc = np.asarray(mc, dtype=np.float64)
    T, n = mc.shape
    L = np.cumsum(logg, axis=0)
    Lprev = np.vstack([np.zeros((1, n)), L[:-1]])
    fin = np.isfinite(mc)
    prev = np.vstack([np.full((1, n), np.nan), mc[:-1]])
    same = np.isfinite(prev) & (prev == mc)
    chg = fin & ~same
    idx = np.where(chg, np.arange(T)[:, None], -1)
    np.maximum.accumulate(idx, axis=0, out=idx)
    has = idx >= 0
    ii = np.where(has, idx, 0)
    cols = np.arange(n)[None, :]
    out = mc[ii, cols] * np.exp(L - Lprev[ii, cols])
    out[~(has & fin)] = np.nan
    return out


def rolling_vol(r, valid, win, min_n):
    """Trailing std (ddof 1) of r over the last `win` rows, using valid entries only;
    NaN with fewer than `min_n` valid returns."""
    r = np.asarray(r, dtype=np.float64)
    T, n = r.shape
    x = np.where(valid, r, 0.0)
    v = valid.astype(np.float64)
    z = np.zeros((1, n))
    c0 = np.vstack([z, np.cumsum(v, axis=0)])
    c1 = np.vstack([z, np.cumsum(x, axis=0)])
    c2 = np.vstack([z, np.cumsum(x * x, axis=0)])
    hi = np.arange(1, T + 1)
    lo = np.maximum(hi - win, 0)
    cnt = c0[hi] - c0[lo]
    s1 = c1[hi] - c1[lo]
    s2 = c2[hi] - c2[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        var = (s2 - s1 * s1 / cnt) / (cnt - 1.0)
    var = np.maximum(var, 0.0)
    out = np.sqrt(var)
    out[cnt < min_n] = np.nan
    return out


def raw_stock_features(data):
    """(leverage, vol, log mcap, roa) as float32 (T, N), NaN = missing."""
    T, N = len(data.dates), len(data.instruments)
    debt_all = data.extras["sf1_arq_debt"]
    mc_all = data.extras["sf1_arq_marketcap"]
    roa = np.asarray(data.extras["sf1_art_roa"], dtype=np.float32)
    lev = np.full((T, N), np.nan, dtype=np.float32)
    vol = np.full((T, N), np.nan, dtype=np.float32)
    lmc = np.full((T, N), np.nan, dtype=np.float32)
    for c0 in range(0, N, CHUNK):
        sl = slice(c0, min(N, c0 + CHUNK))
        rco = np.asarray(data.ret_co[:, sl], dtype=np.float64)
        roc = np.asarray(data.ret_oc[:, sl], dtype=np.float64)
        logg = daily_log_growth(rco, roc)
        mcap = anchored_mcap(mc_all[:, sl], logg)
        debt = np.asarray(debt_all[:, sl], dtype=np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            ok_m = np.isfinite(mcap) & (mcap > 0)
            lv = debt / (debt + mcap)
            lv[~(ok_m & np.isfinite(debt) & (debt >= 0))] = np.nan
            lm = np.where(ok_m, np.log(np.where(ok_m, mcap, 1.0)), np.nan)
        lev[:, sl] = lv
        lmc[:, sl] = lm
        r = (1.0 + rco) * (1.0 + roc) - 1.0
        valid = (np.asarray(data.listed[:, sl], dtype=bool)
                 & np.isfinite(np.asarray(data.close[:, sl], dtype=np.float64))
                 & np.isfinite(rco) & np.isfinite(roc))
        vol[:, sl] = rolling_vol(r, valid, VOL_WIN, VOL_MIN)
    return lev, vol, lmc, roa


# ----------------------------------------------------------------------------- credit features
def ffill_1d(x):
    x = np.asarray(x, dtype=np.float64)
    fin = np.isfinite(x)
    idx = np.where(fin, np.arange(x.shape[0]), -1)
    np.maximum.accumulate(idx, out=idx)
    out = x[np.maximum(idx, 0)]
    out[idx < 0] = np.nan
    return out


def credit_features(data):
    """Baa-Aaa spread (pp) at row t (series already on the next_morning clock; gaps carry
    the last value) and its change over the last DSPREAD sessions."""
    baa = np.asarray(data.series["fred_moody_yields_1d.DBAA"], dtype=np.float64).reshape(-1)
    aaa = np.asarray(data.series["fred_moody_yields_1d.DAAA"], dtype=np.float64).reshape(-1)
    s = ffill_1d(baa) - ffill_1d(aaa)
    ds = np.full_like(s, np.nan)
    if s.shape[0] > DSPREAD:
        ds[DSPREAD:] = s[DSPREAD:] - s[:-DSPREAD]
    return s, ds


# ----------------------------------------------------------------------------- model
def model_scores(data, params):
    """Walk-forward gbm scores (T, N), NaN where a stock is not scored. Also returns the
    scored mask."""
    uni = data.universe
    if uni is None:
        raise ValueError("H-0242 needs the LIQ-500 point-in-time universe (data.universe)")
    uni = np.asarray(uni, dtype=bool)
    lev, vol, lmc, roa = raw_stock_features(data)
    scored = uni & np.isfinite(lev) & np.isfinite(vol) & np.isfinite(lmc) & np.isfinite(roa)
    nan32 = np.float32(np.nan)
    feats = []
    for x in (lev, vol, lmc, roa):
        feats.append(np.asarray(cs_rank(np.where(scored, x, nan32), scored), dtype=np.float32))
    del lev, vol, lmc, roa
    s, ds = credit_features(data)
    feats.append(np.where(scored, s.astype(np.float32)[:, None], nan32))
    feats.append(np.where(scored, ds.astype(np.float32)[:, None], nan32))
    X = stack(*feats)
    del feats
    h = HORIZON
    y = cs_rank(forward_return(data, h), uni)
    gbm = dict(GBM_FIXED)
    gbm["n_estimators"] = int(params["n_estimators"])
    score = walk_forward(X, y, horizon=h, model="gbm", params=gbm,
                         retrain_every=RETRAIN, universe=uni, train_days=None, seed=0)
    score = np.where(scored, np.asarray(score, dtype=np.float64), np.nan)
    return score, scored


def ok_mask(data):
    """Member, listed, tradable and not being delisted on row t."""
    ok = np.asarray(data.universe, dtype=bool) & np.asarray(data.listed, dtype=bool)
    ok &= np.asarray(data.tradable, dtype=bool)
    ok &= ~np.asarray(data.delisting, dtype=bool)
    return ok


# ----------------------------------------------------------------------------- book
def build_book(T, N, drows, sets, ok, n_tranches=N_TRANCHES):
    """Average of the non-empty tranches of the last `n_tranches` decisions.

    sets: (K, N) bool, names of the tranche formed at decision drows[k] (all False = empty).
    A name is dropped from its tranche from the first row (>= formation row) it is not ok,
    and stays dropped; each tranche is equal-weighted over its remaining names. If none of
    the last n_tranches tranches is non-empty, the ok members at the decision row are held
    equal-weighted (before the first model score). Rows before drows[0] are NaN.
    """
    W = np.zeros((T, N), dtype=np.float64)
    cnt = np.zeros(T, dtype=np.float64)
    K = len(drows)
    ends = [int(x) for x in drows[1:]] + [T]
    for k in range(K):
        a, b = int(drows[k]), ends[k]
        if b <= a:
            continue
        live = [j for j in range(max(0, k - n_tranches + 1), k + 1) if sets[j].any()]
        if live:
            segs = [(int(drows[j]), sets[j]) for j in live]
        else:
            segs = [(a, ok[a])]
        for f, S in segs:
            alive = S[None, :] & np.logical_and.accumulate(ok[f:b], axis=0)
            alive = alive[a - f:]
            n = alive.sum(axis=1)
            W[a:b] += alive / np.maximum(n, 1)[:, None]
            cnt[a:b] += (n > 0)
    W /= np.maximum(cnt, 1.0)[:, None]
    if K:
        W[:int(drows[0])] = np.nan
    else:
        W[:] = np.nan
    return W


def tranche_sets(score, uni, drows, top):
    """(K, N) bool: top `top` fraction of scored members at each decision row (empty with
    fewer than MIN_NAMES scored members), via the framework's score_weights."""
    if len(drows) == 0:
        return np.zeros((0, score.shape[1]), dtype=bool)
    tw = score_weights(score[drows], uni[drows], top=float(top), bottom=0.0, min_names=MIN_NAMES)
    tw = np.asarray(tw, dtype=np.float64)
    return np.isfinite(tw) & (tw > 0)


def target_weights(data, params):
    T, N = len(data.dates), len(data.instruments)
    score, scored = model_scores(data, params)
    uni = np.asarray(data.universe, dtype=bool)
    drows = decision_rows(data.dates)
    sets = tranche_sets(score, uni, drows, params["top"])
    return build_book(T, N, drows, sets, ok_mask(data))
