"""H-0237 mechanism test: at each month-end decision, mark DBC/DBB/DBA/DBO with |z_j| >= z_entry,
side = sign(z_j). Same score code as strategy.py (copied: diagnostic.py is a separate file).
SPY, EFA, IEF, SHY are never marked (peers)."""
import numpy as np

TRADED = ("DBC", "DBB", "DBA", "DBO")
PEERS = ("SPY", "EFA", "IEF", "SHY")

COMMODITY_FX = (("DEXUSAL", True), ("DEXCAUS", False), ("DEXUSNZ", True), ("DEXNOUS", False))
MAJOR_FX = (("DEXUSEU", True), ("DEXJPUS", False), ("DEXUSUK", True), ("DEXSZUS", False))

BETA_WINDOW = 504
BETA_MIN_OBS = 252
MAX_CARRY = 5


def _xnys_month_end_holidays(dates):
    yrs = dates.astype("datetime64[Y]").astype(np.int64) + 1970
    years = np.arange(int(yrs.min()), int(yrs.max()) + 2, dtype=np.int64)
    a = years % 19
    b = years // 100
    c = years % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    em = (h + l_ - 7 * m + 114) // 31
    ed = (h + l_ - 7 * m + 114) % 31 + 1
    month_idx = (years - 1970) * 12 + (em - 1)
    easter = month_idx.astype("datetime64[M]").astype("datetime64[D]").astype(np.int64) + (ed - 1)
    good_friday = (easter - 2).astype("datetime64[D]")
    june1 = ((years - 1970) * 12 + 5).astype("datetime64[M]").astype("datetime64[D]").astype(np.int64)
    memorial = np.busday_offset((june1 - 1).astype("datetime64[D]"), 0, roll="backward", weekmask="Mon")
    return np.sort(np.concatenate([good_friday, memorial]))


def month_end_days(dates):
    dates = np.asarray(dates).astype("datetime64[D]")
    if dates.size == 0:
        return np.zeros(0, dtype=bool)
    hol = _xnys_month_end_holidays(dates)
    nxt = np.busday_offset(dates, 1, roll="forward", holidays=hol)
    return nxt.astype("datetime64[M]") != dates.astype("datetime64[M]")


def _log_usd_per_unit(x, usd_per_unit):
    x = np.asarray(x, dtype=np.float64)
    T = x.shape[0]
    good = np.isfinite(x) & (x > 0)
    idx = np.arange(T)
    last_good = np.maximum.accumulate(np.where(good, idx, -1))
    ff = np.where(last_good >= 0, x[np.maximum(last_good, 0)], np.nan)
    prev = np.concatenate([[np.nan], ff[:-1]])
    new = good & ~(np.isfinite(prev) & (x == prev))
    last_new = np.maximum.accumulate(np.where(new, idx, -1))
    age = idx - last_new
    ok = (last_new >= 0) & (age <= MAX_CARRY)
    lvl = np.log(np.where(ok, ff, np.nan))
    return lvl if usd_per_unit else -lvl


def fx_factor(data):
    def mean_change(spec):
        ch = []
        for key, usd_per_unit in spec:
            lvl = _log_usd_per_unit(data.series["fred_macro." + key], usd_per_unit)
            ch.append(np.concatenate([[np.nan], np.diff(lvl)]))
        ch = np.vstack(ch)
        bad = ~np.all(np.isfinite(ch), axis=0)
        return np.where(bad, np.nan, np.mean(np.where(np.isfinite(ch), ch, 0.0), axis=0))
    return mean_change(COMMODITY_FX) - mean_change(MAJOR_FX)


def etf_returns(data, cols):
    rco = np.asarray(data.ret_co, dtype=np.float64)[:, cols]
    roc = np.asarray(data.ret_oc, dtype=np.float64)[:, cols]
    listed = np.asarray(data.listed, dtype=bool)[:, cols]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.log1p(rco) + np.log1p(roc)
    r = np.where(listed & np.isfinite(r), r, np.nan)
    out = np.full_like(r, np.nan)
    out[1:] = r[:-1]
    return out


def scores(data, params, rows):
    L = int(params["lookback_days"])
    cols = [data.col(name) for name in TRADED]
    F = fx_factor(data)
    R = etf_returns(data, cols)
    z = np.full((len(rows), len(cols)), np.nan)
    for a, t in enumerate(rows):
        lo = max(0, t - BETA_WINDOW + 1)
        f_w = F[lo:t + 1]
        for j in range(len(cols)):
            r_w = R[lo:t + 1, j]
            ok = np.isfinite(f_w) & np.isfinite(r_w)
            n = int(ok.sum())
            if n < BETA_MIN_OBS or t + 1 < L:
                continue
            fy = f_w[ok]
            rx = r_w[ok]
            rxm = rx - rx.mean()
            sxx = float(np.dot(rxm, rxm))
            if sxx <= 0:
                continue
            b = float(np.dot(rxm, fy - fy.mean())) / sxx
            alpha = fy.mean() - b * rx.mean()
            resid = fy - alpha - b * rx
            s = float(np.sqrt(np.dot(resid, resid) / (n - 2)))
            if not s > 0:
                continue
            f_l = F[t - L + 1:t + 1]
            r_l = R[t - L + 1:t + 1, j]
            if not (np.all(np.isfinite(f_l)) and np.all(np.isfinite(r_l))):
                continue
            S = float(np.sum(f_l - b * r_l))
            z[a, j] = S / (s * np.sqrt(L))
    return z


def events(data, params):
    T = len(data.dates)
    N = len(data.instruments)
    cols = [data.col(name) for name in TRADED]
    for name in PEERS:
        data.col(name)
    z_entry = float(params["z_entry"])
    dec = month_end_days(data.dates)
    rows = np.flatnonzero(dec)
    z = scores(data, params, rows)

    listed = np.asarray(data.listed, dtype=bool)
    tradable = np.asarray(data.tradable, dtype=bool)
    uni = data.universe
    mask = np.zeros((T, N), dtype=bool)
    side = np.ones((T, N), dtype=np.float64)
    for a, t in enumerate(rows):
        for j, c in enumerate(cols):
            zz = z[a, j]
            if not (np.isfinite(zz) and abs(zz) >= z_entry):
                continue
            if not (listed[t, c] and tradable[t, c]):
                continue
            if uni is not None and not bool(uni[t, c]):
                continue
            mask[t, c] = True
            side[t, c] = 1.0 if zz > 0 else -1.0
    return mask, side
