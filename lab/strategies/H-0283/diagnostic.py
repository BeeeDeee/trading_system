import numpy as np

FOREIGN = ("EWA", "EWC", "EWD", "EWG", "EWH", "EWI", "EWJ", "EWL", "EWN", "EWP", "EWQ", "EWU")
VOL_DAYS = 252


def month_end_days(dates):
    """Same calendar rule as strategy.py: next weekday in a later month; holiday fallback to first session."""
    d = np.asarray(dates).astype("datetime64[D]")
    T = d.shape[0]
    flag = np.zeros(T, dtype=bool)
    if T == 0:
        return flag
    nxt = np.busday_offset(d, 1, roll="forward")
    month = d.astype("datetime64[M]")
    flag[:] = nxt.astype("datetime64[M]") != month
    if T > 1:
        new_month = month[1:] != month[:-1]
        late = new_month & ~flag[:-1]
        flag[1:] = flag[1:] | late
    return flag


def has_bar(data):
    close = np.asarray(data.close, dtype=float)
    listed = np.asarray(data.listed, dtype=bool)
    tradable = np.asarray(data.tradable, dtype=bool)
    return listed & tradable & np.isfinite(close)


def us_move_z(data, params):
    w = int(params["us_window_days"])
    j = data.col("SPY")
    rco = np.asarray(data.ret_co, dtype=float)[:, j]
    roc = np.asarray(data.ret_oc, dtype=float)[:, j]
    ok = np.asarray(data.listed, dtype=bool)[:, j]
    r = (1.0 + rco) * (1.0 + roc) - 1.0
    r = np.where(ok & np.isfinite(r), r, np.nan)
    T = r.shape[0]
    z = np.full(T, np.nan)
    if T < VOL_DAYS:
        return z
    valid = np.isfinite(r).astype(float)
    r0 = np.where(np.isfinite(r), r, 0.0)
    lg = np.log1p(r0)

    def wsum(x, n):
        c = np.concatenate([[0.0], np.cumsum(x)])
        out = np.full(T, np.nan)
        out[n - 1:] = c[n:] - c[:-n]
        return out

    cnt = wsum(valid, VOL_DAYS)
    s1 = wsum(r0, VOL_DAYS)
    s2 = wsum(r0 * r0, VOL_DAYS)
    n = float(VOL_DAYS)
    var = (s2 - s1 * s1 / n) / (n - 1.0)
    var = np.where(var > 0, var, np.nan)
    sigma_d = np.sqrt(var)
    sigma_d[~(cnt >= VOL_DAYS - 0.5)] = np.nan
    cnt_w = wsum(valid, w)
    r_us = np.expm1(wsum(lg, w))
    r_us[~(cnt_w >= w - 0.5)] = np.nan
    return r_us / (sigma_d * np.sqrt(float(w)))


def events(data, params):
    T = len(data.dates)
    N = len(data.instruments)
    z_entry = float(params["z_entry"])
    jf = np.array([data.col(s) for s in FOREIGN], dtype=int)
    for s in ("SPY", "IVV", "DIA", "IWB"):
        data.col(s)

    z = us_move_z(data, params)
    zf = np.where(np.isfinite(z), z, 0.0)
    dec = month_end_days(data.dates) & np.isfinite(z)
    big = dec & (np.abs(zf) >= z_entry)
    sgn = np.where(zf >= z_entry, 1.0, -1.0)

    bar = has_bar(data)
    if data.universe is not None:
        bar = bar & np.asarray(data.universe, dtype=bool)

    mask = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N), dtype=float)
    mf = big[:, None] & bar[:, jf]
    mask[:, jf] = mf
    side[:, jf] = np.where(mf, sgn[:, None], 0.0)
    return mask, side
