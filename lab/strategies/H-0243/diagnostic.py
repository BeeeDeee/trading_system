"""H-0243 mechanism events: on the first XNYS session of each month, among >= 7 eligible country ETFs,
the cheapest-currency ETF of each carry half is marked +1 and the richest -1 (same selection as the
strategy; copied here because the diagnostic is a separate file)."""
import math

import numpy as np

from lab.framework.api import period_starts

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


def _decision_rows(dates):
    starts = np.asarray(period_starts(dates, "M"))
    if starts.dtype == bool:
        return np.flatnonzero(starts)
    return np.unique(starts.astype(np.int64))


def _month_index(dates):
    return np.asarray(dates).astype("datetime64[M]").astype(np.int64)


def _log_fx(data):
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
    us = _fresh_yield(data, US_KEY, month_idx)
    out = np.full((len(data.dates), len(COUNTRIES)), np.nan)
    for k, (_, _, _, ykey) in enumerate(COUNTRIES):
        out[:, k] = _fresh_yield(data, ykey, month_idx) - us
    return out


def _value_scores(logs, t, window):
    lo = max(0, t - window + 1)
    win = logs[lo:t + 1]
    cnt = np.isfinite(win).sum(axis=0)
    need = math.ceil(COVERAGE * window)
    out = np.full(logs.shape[1], np.nan)
    for k in range(logs.shape[1]):
        if cnt[k] >= need and np.isfinite(logs[t, k]):
            out[k] = logs[t, k] - np.nanmean(win[:, k])
    return out


def _select(carry, value):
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


def events(data, params):
    window = int(params["lookback_years"]) * DAYS_PER_YEAR
    T = len(data.dates)
    N = len(data.instruments)
    month_idx = _month_index(data.dates)
    rows = _decision_rows(data.dates)
    logs = _log_fx(data)
    carry = _carry(data, month_idx)
    close = np.asarray(data.close, dtype=float)
    priced = np.isfinite(close)
    prev = np.zeros_like(priced)
    prev[1:] = priced[:-1]
    nret = np.cumsum(priced & prev, axis=0)
    trad = np.asarray(data.tradable, dtype=bool)
    uni = data.universe
    cols = [data.col(etf) for etf, _, _, _ in COUNTRIES]
    mask = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N), dtype=float)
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
        pick = _select(c_dict, v_dict)
        if pick is None:
            continue
        for s, sg in zip(pick, (1.0, -1.0, 1.0, -1.0)):
            j = col_of[s]
            if not trad[t, j]:
                continue
            mask[t, j] = True
            side[t, j] = sg
    return mask, side
