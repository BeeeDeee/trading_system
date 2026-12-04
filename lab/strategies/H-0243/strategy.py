"""H-0243 Currency value net of carry - 10 country equity ETFs, beta-neutral monthly sleeves.

Each first XNYS session of a month (decision after the close of row t, fill at the open of t+1):
  value  v_i = ln(USD per foreign unit at the latest usable fixing) - mean ln(S) over the trailing
               lookback_years * 252 rows (needs >= 90 % finite fixings inside the view);
  carry  c_i = OECD 10y yield of the country - US 10y yield (latest stamp, at most 6 months old);
  eligible: v, c defined, ETF priced on t and >= 252 return sessions; >= 7 eligible or no sleeve;
  carry halves: top ceil(n/2) by carry = high group (ties by ticker); in each group long min v,
  short max v; weights +-k/beta (beta vs EW mean of eligible ETFs, 252 sessions, clipped
  [0.5, 2]), k so the sleeve gross is 1. Book = mean of the sleeves formed in the last
  hold_months months; ETFs without a price / not tradable on t get 0 (cash).
"""
import math

import numpy as np

from lab.framework.api import only_on, period_starts

PARAMS = {"hold_months": 12, "lookback_years": 5}

# (ETF, FRED FX key, True if the FRED quote is foreign units per USD, OECD yield key)
COUNTRIES = (
    ("EWA", "DEXUSAL", False, "AU"),
    ("ENZL", "DEXUSNZ", False, "NZ"),
    ("EWG", "DEXUSEU", False, "DE"),
    ("EWU", "DEXUSUK", False, "GB"),
    ("EWC", "DEXCAUS", True, "CA"),
    ("EWL", "DEXSZUS", True, "CH"),
    ("EWJ", "DEXJPUS", True, "JP"),
    ("EWD", "DEXSDUS", True, "SE"),
    ("EWY", "DEXKOUS", True, "KR"),
    ("EWW", "DEXMXUS", True, "MX"),
)
FX_DATASET = "fred_macro."
YIELD_DATASET = "fred_oecd_10y_yields_1d."
US_KEY = "US"
DAYS_PER_YEAR = 252
COVERAGE = 0.9
MAX_YIELD_AGE_MONTHS = 6
MIN_ELIGIBLE = 7
MIN_RETURN_SESSIONS = 252
BETA_WINDOW = 252
BETA_LO = 0.5
BETA_HI = 2.0


def _decision_rows(dates):
    starts = np.asarray(period_starts(dates, "M"))
    if starts.dtype == bool:
        return starts, np.flatnonzero(starts)
    mask = np.zeros(len(dates), dtype=bool)
    mask[starts.astype(np.int64)] = True
    return mask, np.flatnonzero(mask)


def _month_index(dates):
    return np.asarray(dates).astype("datetime64[M]").astype(np.int64)


def _log_fx(data):
    """(T, K) ln(USD per unit of foreign currency); NaN where no usable fixing."""
    T = len(data.dates)
    out = np.full((T, len(COUNTRIES)), np.nan)
    for k, (_, key, invert, _) in enumerate(COUNTRIES):
        s = np.asarray(data.series[FX_DATASET + key], dtype=float)
        pos = np.isfinite(s) & (s > 0)
        ls = np.full(T, np.nan)
        ls[pos] = np.log(s[pos])
        out[:, k] = -ls if invert else ls
    return out


def _fresh_yield(data, key, month_idx):
    """Latest stamped yield, NaN when the last stamp is more than 6 months old.

    Stamp rows = the first finite row and every row whose value differs from the row before
    (the series is carried forward between monthly stamps)."""
    y = np.asarray(data.series[YIELD_DATASET + key], dtype=float)
    T = len(y)
    fin = np.isfinite(y)
    prev = np.empty(T)
    prev[0] = np.nan
    prev[1:] = y[:-1]
    same = np.isfinite(prev) & fin & (y == prev)
    stamp = fin & ~same
    last = np.maximum.accumulate(np.where(stamp, np.arange(T), -1))
    age = month_idx - month_idx[np.maximum(last, 0)]
    ok = fin & (last >= 0) & (age <= MAX_YIELD_AGE_MONTHS)
    return np.where(ok, y, np.nan)


def _carry(data, month_idx):
    """(T, K) local 10y yield minus US 10y yield."""
    us = _fresh_yield(data, US_KEY, month_idx)
    out = np.full((len(data.dates), len(COUNTRIES)), np.nan)
    for k, (_, _, _, ykey) in enumerate(COUNTRIES):
        out[:, k] = _fresh_yield(data, ykey, month_idx) - us
    return out


def _daily_returns(data):
    """(T, N) close-to-close total return, NaN unless the ETF has a price on t and t-1."""
    close = np.asarray(data.close, dtype=float)
    priced = np.isfinite(close)
    prev = np.zeros_like(priced)
    prev[1:] = priced[:-1]
    valid = priced & prev
    r = (1.0 + np.nan_to_num(np.asarray(data.ret_co, dtype=float))) * \
        (1.0 + np.nan_to_num(np.asarray(data.ret_oc, dtype=float))) - 1.0
    return np.where(valid, r, np.nan), priced, np.cumsum(valid, axis=0)


def _value_scores(logs, t, window):
    """v_k at row t: ln S_t minus the mean of ln S over the trailing `window` rows (rows <= t)."""
    lo = max(0, t - window + 1)
    win = logs[lo:t + 1]
    cnt = np.isfinite(win).sum(axis=0)
    need = math.ceil(COVERAGE * window)
    out = np.full(logs.shape[1], np.nan)
    for k in range(logs.shape[1]):
        if cnt[k] >= need and np.isfinite(logs[t, k]):
            out[k] = logs[t, k] - np.nanmean(win[:, k])
    return out


def select(carry, value):
    """Carry-halves selection over eligible countries.

    carry, value: dicts ticker -> float (eligible countries only).
    Returns (high_long, high_short, low_long, low_short) or None when fewer than 7 eligible."""
    names = sorted(carry)
    n = len(names)
    if n < MIN_ELIGIBLE:
        return None
    by_carry = sorted(names, key=lambda s: (-carry[s], s))
    n_high = int(math.ceil(n / 2.0))
    high, low = by_carry[:n_high], by_carry[n_high:]
    out = []
    for grp in (high, low):
        cheap = sorted(grp, key=lambda s: (value[s], s))[0]
        rich = sorted([s for s in grp if s != cheap], key=lambda s: (-value[s], s))[0]
        out.extend([cheap, rich])
    return tuple(out)


def _beta(R, t, col, elig_cols):
    lo = max(0, t - BETA_WINDOW + 1)
    win = R[lo:t + 1]
    sub = win[:, elig_cols]
    cnt = np.isfinite(sub).sum(axis=1)
    mkt = np.where(cnt > 0, np.nansum(sub, axis=1) / np.maximum(cnt, 1), np.nan)
    y = win[:, col]
    m = np.isfinite(mkt) & np.isfinite(y)
    if m.sum() < 2:
        return np.nan
    x = mkt[m]
    y = y[m]
    xd = x - x.mean()
    var = float(np.dot(xd, xd))
    if var <= 0.0:
        return np.nan
    b = float(np.dot(xd, y - y.mean())) / var
    return min(max(b, BETA_LO), BETA_HI)


def sleeves(data, params):
    """List of (row t, month index, {col: weight}) for every month a sleeve is formed."""
    window = int(params["lookback_years"]) * DAYS_PER_YEAR
    dates = data.dates
    month_idx = _month_index(dates)
    _, rows = _decision_rows(dates)
    logs = _log_fx(data)
    carry = _carry(data, month_idx)
    R, priced, nret = _daily_returns(data)
    cols = [data.col(etf) for etf, _, _, _ in COUNTRIES]
    uni = data.universe
    out = []
    for t in rows:
        v = _value_scores(logs, t, window)
        c_dict, v_dict, col_of = {}, {}, {}
        for k, (etf, _, _, _) in enumerate(COUNTRIES):
            j = cols[k]
            if not (np.isfinite(v[k]) and np.isfinite(carry[t, k])):
                continue
            if not priced[t, j] or nret[t, j] < MIN_RETURN_SESSIONS:
                continue
            if uni is not None and not bool(uni[t, j]):
                continue
            c_dict[etf] = float(carry[t, k])
            v_dict[etf] = float(v[k])
            col_of[etf] = j
        pick = select(c_dict, v_dict)
        if pick is None:
            continue
        elig_cols = np.array(sorted(col_of.values()), dtype=np.int64)
        betas = [_beta(R, t, col_of[s], elig_cols) for s in pick]
        if not all(np.isfinite(b) for b in betas):
            continue
        inv = [1.0 / b for b in betas]
        k_scale = 1.0 / sum(inv)
        signs = (1.0, -1.0, 1.0, -1.0)
        w = {}
        for s, sg, iv in zip(pick, signs, inv):
            w[col_of[s]] = w.get(col_of[s], 0.0) + sg * k_scale * iv
        out.append((int(t), int(month_idx[t]), w))
    return out


def target_weights(data, params):
    hold = int(params["hold_months"])
    T = len(data.dates)
    N = len(data.instruments)
    month_idx = _month_index(data.dates)
    mask, rows = _decision_rows(data.dates)
    sl = sleeves(data, params)
    close = np.asarray(data.close, dtype=float)
    trad = np.asarray(data.tradable, dtype=bool)
    W = np.zeros((T, N))
    for t in rows:
        m = month_idx[t]
        active = [w for (ts, ms, w) in sl if ts <= t and 0 <= m - ms < hold]
        if not active:
            continue
        book = np.zeros(N)
        for w in active:
            for j, x in w.items():
                book[j] += x
        book /= len(active)
        dead = ~(np.isfinite(close[t]) & trad[t])
        book[dead] = 0.0
        W[t] = book
    return only_on(mask, W)
