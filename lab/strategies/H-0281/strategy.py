"""H-0281: muni reinvestment-season demand.

Long the national muni ETFs (+0.50 NAV) and short the Treasury ETFs (-0.50 NAV)
for the in-season months (season_months consecutive months starting with June
and with December), flat otherwise. Decided after the close of the last session
of each calendar month, executed at the open of the first session of the month.
"""
import numpy as np

PARAMS = {"season_months": 2}

MUNI = ("MUB", "TFI", "SHM", "ITM", "PZA", "SUB", "VTEB")
TSY = ("SHY", "IEI", "IEF", "VGIT")
MIN_HISTORY = 21


def _month_number(d):
    """Calendar month 1..12 of a datetime64[D] array."""
    return (d.astype("datetime64[M]").astype(np.int64) % 12) + 1


def _day_of_month(d):
    return (d - d.astype("datetime64[M]").astype("datetime64[D]")).astype(np.int64) + 1


def _weekday(d):
    """0 = Monday ... 6 = Sunday (day 0 of the epoch was a Thursday)."""
    return (d.astype(np.int64) + 3) % 7


def _next_session_estimate(d):
    """Next weekday after d, skipping Memorial Day (last Monday of May).

    Point-in-time: uses only the date of the row itself. Other exchange
    holidays do not fall on the last weekday of a month in the relevant way;
    any miss is caught by the first-session fallback in decision_rows().
    """
    nd = np.busday_offset(d, 1, roll="forward")
    memorial = (_weekday(nd) == 0) & (_month_number(nd) == 5) & (_day_of_month(nd) >= 25)
    nd2 = np.busday_offset(nd, 1, roll="forward")
    return np.where(memorial, nd2, nd)


def decision_rows(dates):
    """Return (is_decision (T,) bool, target_month (T,) int 1..12, 0 elsewhere).

    A row is a decision row if it is the (estimated) last session of its month:
    the next weekday (Memorial Day skipped) lies in another month; the target
    month is the next calendar month. Fallback: if the previous row was not
    flagged as a month end (an unforeseen closure), the first session of the
    new month is the decision row and the target month is its own month.
    """
    d = dates.astype("datetime64[D]")
    T = d.shape[0]
    m_now = _month_number(d)
    nd = _next_session_estimate(d)
    is_me = _month_number(nd) != m_now
    first = np.zeros(T, dtype=bool)
    if T > 1:
        first[1:] = m_now[1:] != m_now[:-1]   # first session of a month (same as period_starts "M")
    prev_me = np.zeros(T, dtype=bool)
    if T > 1:
        prev_me[1:] = is_me[:-1]
    fallback = first & ~prev_me & ~is_me
    target = np.zeros(T, dtype=np.int64)
    next_month = (m_now % 12) + 1
    target[is_me] = next_month[is_me]
    target[fallback] = m_now[fallback]
    return is_me | fallback, target


def in_season(month, season_months):
    m = int(season_months)
    month = np.asarray(month, dtype=np.int64)
    a = (month - 6) % 12 < m
    b = (month - 12) % 12 < m
    return (a | b) & (month >= 1)


def eligibility(data, names):
    """(T, k) bool: valid price on row t and at least MIN_HISTORY sessions of price history."""
    cols = [data.col(n) for n in names]
    close = np.asarray(data.close, dtype=float)[:, cols]
    listed = np.asarray(data.listed, dtype=bool)[:, cols]
    valid = np.isfinite(close) & listed
    hist = np.cumsum(np.isfinite(close), axis=0)
    return valid & (hist >= MIN_HISTORY), cols


def target_weights(data, params):
    m = int(params["season_months"])
    T = len(data.dates)
    N = len(data.instruments)
    is_dec, target_month = decision_rows(data.dates)
    season = in_season(target_month, m) & is_dec

    el_mu, c_mu = eligibility(data, MUNI)
    el_ts, c_ts = eligibility(data, TSY)
    n_mu = el_mu.sum(axis=1)
    n_ts = el_ts.sum(axis=1)
    book_on = season & (n_mu > 0) & (n_ts > 0)

    w = np.zeros((T, N), dtype=float)
    w_mu = np.where(el_mu, 0.5 / np.maximum(n_mu, 1)[:, None], 0.0)
    w_ts = np.where(el_ts, -0.5 / np.maximum(n_ts, 1)[:, None], 0.0)
    w[:, c_mu] = np.where(book_on[:, None], w_mu, 0.0)
    w[:, c_ts] = np.where(book_on[:, None], w_ts, 0.0)
    w[~is_dec, :] = np.nan
    return w
