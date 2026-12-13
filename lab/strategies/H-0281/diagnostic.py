"""H-0281 mechanism event: a muni ETF enters (or renews) the long leg at an in-season month start.

Same calendar and eligibility logic as strategy.py (copied: this is a separate file).
"""
import numpy as np

MUNI = ("MUB", "TFI", "SHM", "ITM", "PZA", "SUB", "VTEB")
TSY = ("SHY", "IEI", "IEF", "VGIT")
MIN_HISTORY = 21


def _month_number(d):
    return (d.astype("datetime64[M]").astype(np.int64) % 12) + 1


def _day_of_month(d):
    return (d - d.astype("datetime64[M]").astype("datetime64[D]")).astype(np.int64) + 1


def _weekday(d):
    return (d.astype(np.int64) + 3) % 7


def _next_session_estimate(d):
    nd = np.busday_offset(d, 1, roll="forward")
    memorial = (_weekday(nd) == 0) & (_month_number(nd) == 5) & (_day_of_month(nd) >= 25)
    nd2 = np.busday_offset(nd, 1, roll="forward")
    return np.where(memorial, nd2, nd)


def _decision_rows(dates):
    d = dates.astype("datetime64[D]")
    T = d.shape[0]
    m_now = _month_number(d)
    nd = _next_session_estimate(d)
    is_me = _month_number(nd) != m_now
    first = np.zeros(T, dtype=bool)
    if T > 1:
        first[1:] = m_now[1:] != m_now[:-1]
    prev_me = np.zeros(T, dtype=bool)
    if T > 1:
        prev_me[1:] = is_me[:-1]
    fallback = first & ~prev_me & ~is_me
    target = np.zeros(T, dtype=np.int64)
    next_month = (m_now % 12) + 1
    target[is_me] = next_month[is_me]
    target[fallback] = m_now[fallback]
    return is_me | fallback, target


def _in_season(month, season_months):
    m = int(season_months)
    month = np.asarray(month, dtype=np.int64)
    a = (month - 6) % 12 < m
    b = (month - 12) % 12 < m
    return (a | b) & (month >= 1)


def _eligibility(data, names):
    cols = [data.col(n) for n in names]
    close = np.asarray(data.close, dtype=float)[:, cols]
    listed = np.asarray(data.listed, dtype=bool)[:, cols]
    valid = np.isfinite(close) & listed
    hist = np.cumsum(np.isfinite(close), axis=0)
    return valid & (hist >= MIN_HISTORY), cols


def events(data, params):
    m = int(params["season_months"])
    T = len(data.dates)
    N = len(data.instruments)
    is_dec, target_month = _decision_rows(data.dates)
    season = _in_season(target_month, m) & is_dec
    el_mu, c_mu = _eligibility(data, MUNI)
    el_ts, _ = _eligibility(data, TSY)
    book_on = season & (el_mu.sum(axis=1) > 0) & (el_ts.sum(axis=1) > 0)

    mask = np.zeros((T, N), dtype=bool)
    sub = el_mu & book_on[:, None]
    sub &= np.asarray(data.tradable, dtype=bool)[:, c_mu]
    if data.universe is not None:
        sub &= np.asarray(data.universe, dtype=bool)[:, c_mu]
    mask[:, c_mu] = sub
    side = np.ones((T, N), dtype=float)
    return mask, side
