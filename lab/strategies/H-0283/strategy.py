import numpy as np

PARAMS = {"us_window_days": 21, "z_entry": 0.5}

FOREIGN = ("EWA", "EWC", "EWD", "EWG", "EWH", "EWI", "EWJ", "EWL", "EWN", "EWP", "EWQ", "EWU")
PEERS = ("IVV", "DIA", "IWB")
VOL_DAYS = 252


def month_end_days(dates):
    """Last session of each calendar month, from the date of row t alone.

    Row t is a decision date if the next weekday after t falls in a later month
    (weekday arithmetic, exchange holidays ignored). Fallback when the last
    weekday of a month is an exchange holiday (e.g. Good Friday on the last
    weekday of March, Memorial Day on May 31): then no row of that month was
    flagged, and the first session of the new month (row t whose previous row
    is in an earlier month and was not flagged) becomes the decision date.
    """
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
    """(T, N) bool: the instrument has a price bar on row t."""
    close = np.asarray(data.close, dtype=float)
    listed = np.asarray(data.listed, dtype=bool)
    tradable = np.asarray(data.tradable, dtype=bool)
    return listed & tradable & np.isfinite(close)


def us_move_z(data, params):
    """z = compounded SPY total return over the last w sessions / (252-session daily std * sqrt(w))."""
    w = int(params["us_window_days"])
    j = data.col("SPY")
    rco = np.asarray(data.ret_co, dtype=float)[:, j]
    roc = np.asarray(data.ret_oc, dtype=float)[:, j]
    # sessions of SPY data = listed rows; returns are 0 on a listed row without trading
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

    # volatility: sample std of daily total returns over the last 252 sessions (all must have data)
    cnt = wsum(valid, VOL_DAYS)
    s1 = wsum(r0, VOL_DAYS)
    s2 = wsum(r0 * r0, VOL_DAYS)
    n = float(VOL_DAYS)
    var = (s2 - s1 * s1 / n) / (n - 1.0)
    var = np.where(var > 0, var, np.nan)
    sigma_d = np.sqrt(var)
    sigma_d[~(cnt >= VOL_DAYS - 0.5)] = np.nan

    # US move: compounded return over the last w sessions (all must have data)
    cnt_w = wsum(valid, w)
    r_us = np.expm1(wsum(lg, w))
    r_us[~(cnt_w >= w - 0.5)] = np.nan

    z = r_us / (sigma_d * np.sqrt(float(w)))
    return z


def target_weights(data, params):
    T = len(data.dates)
    N = len(data.instruments)
    z_entry = float(params["z_entry"])
    j_spy = data.col("SPY")
    jf = np.array([data.col(s) for s in FOREIGN], dtype=int)
    for s in PEERS:
        data.col(s)  # peers must exist (never traded)

    z = us_move_z(data, params)
    dec = month_end_days(data.dates) & np.isfinite(z)

    bar = has_bar(data)[:, jf]                     # (T, 12)
    nb = bar.sum(axis=1).astype(float)
    side = np.where(z >= z_entry, 1.0, np.where(z <= -z_entry, -1.0, 0.0))
    side = np.where(np.isfinite(z), side, 0.0)
    side = np.where(nb > 0, side, 0.0)             # no foreign fund with a bar: no book

    w = np.full((T, N), np.nan)
    rows = np.where(dec)[0]
    if rows.size:
        w[rows, :] = 0.0
        per = np.where(nb[rows] > 0, 0.5 / np.maximum(nb[rows], 1.0), 0.0)
        fw = bar[rows].astype(float) * per[:, None] * side[rows][:, None]
        w[np.ix_(rows, jf)] = fw
        w[rows, j_spy] = -0.5 * side[rows]
    return w
