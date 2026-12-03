"""H-0233: 60/40 SPY/IEF book tilted toward SPY in the monthly index-option expiration window and away
from SPY in the window after it.

Calendar (point-in-time, no date literals):
- F = third Friday of a calendar month (np.busday_offset with a Friday weekmask).
- The expiration day E of a month is the last SPY session of the panel on or before F. It is resolved
  from the panel only once F <= date of row t (so it is fully known); before that the upcoming
  expiration is assumed to be F itself (an exchange holiday on F, e.g. Good Friday, is not knowable
  in advance from the data).
- Post window: session t+1 is the (k+1)-th session after the latest resolved E, where k = number of
  SPY sessions in (E, t] counted on the panel. In the post window iff k + 1 <= w.
- Expiration window: session t+1 is assumed to be the next weekday; c = number of weekdays in
  (date_t, F_upcoming]. In the expiration window iff 1 <= c <= w (weekday arithmetic, future exchange
  holidays ignored).
"""
import numpy as np
from lab.framework.api import only_on  # noqa: F401  (contract import; weights are set on every row)

PARAMS = {"tilt": 0.3, "window_sessions": 5}

BASE_SPY = 0.60
BASE_IEF = 0.40
ONE_DAY = np.timedelta64(1, "D")
ONE_MONTH = np.timedelta64(1, "M")


def _month_third_friday(month_start):
    """Third Friday of the months given by their first day (datetime64[D])."""
    return np.busday_offset(month_start, 2, roll="forward", weekmask="Fri")


def calendar_state(data, w):
    """Returns (in_exp, in_post, k, c, session) for every row t, describing session t+1.

    in_exp[t]  : session t+1 lies in an expiration window (w sessions ending on E)
    in_post[t] : session t+1 lies in a post window (w sessions starting after E)
    k[t]       : SPY sessions in (E_latest_resolved, t]  (k == 0 means t is E)
    c[t]       : weekdays in (date_t, F_upcoming]          (c == w means t+1 opens the window)
    session[t] : SPY has a bar on row t
    """
    dates = np.asarray(data.dates).astype("datetime64[D]")
    T = dates.shape[0]
    spy = data.col("SPY")
    close_spy = np.asarray(data.close, dtype=float)[:, spy]
    session = np.asarray(data.listed, dtype=bool)[:, spy] & np.isfinite(close_spy)

    month = dates.astype("datetime64[M]")
    f_cur = _month_third_friday(month.astype("datetime64[D]"))
    f_prev = _month_third_friday((month - ONE_MONTH).astype("datetime64[D]"))
    f_next = _month_third_friday((month + ONE_MONTH).astype("datetime64[D]"))

    # ---- post window: latest third Friday already passed (or today) -> resolve E on the panel
    passed = f_cur <= dates
    f_ref = np.where(passed, f_cur, f_prev)
    cum = np.cumsum(session.astype(np.int64))
    sess_rows = np.nonzero(session)[0]
    sess_dates = dates[sess_rows]
    j = np.searchsorted(sess_dates, f_ref, side="right") - 1
    known = j >= 0
    if len(sess_rows) > 0:
        row_e = sess_rows[np.clip(j, 0, len(sess_rows) - 1)]
        k_panel = cum - cum[row_e]
    else:
        k_panel = np.zeros(T, dtype=np.int64)
    # E before the first row of the panel: count weekdays instead (only the first weeks of the panel)
    k_wd = np.busday_count(f_ref + ONE_DAY, dates + ONE_DAY)
    k = np.where(known, k_panel, k_wd).astype(np.int64)
    in_post = (k >= 0) & (k + 1 <= w)

    # ---- expiration window: upcoming third Friday, next session = next weekday
    f_up = np.where(passed, f_next, f_cur)
    c = np.busday_count(dates + ONE_DAY, f_up + ONE_DAY).astype(np.int64)
    in_exp = (c >= 1) & (c <= w) & ~in_post

    return in_exp, in_post, k, c, session


def target_weights(data, params):
    tilt = float(params["tilt"])
    w = int(params["window_sessions"])
    spy = data.col("SPY")
    ief = data.col("IEF")
    T = len(data.dates)
    N = len(data.instruments)

    in_exp, in_post, _, _, session = calendar_state(data, w)

    close = np.asarray(data.close, dtype=float)
    listed = np.asarray(data.listed, dtype=bool)
    ief_bar = listed[:, ief] & np.isfinite(close[:, ief])
    valid = session & ief_bar

    side = in_exp.astype(float) - in_post.astype(float)
    weights = np.zeros((T, N), dtype=float)       # TLT, SHY, IEI: peer-only, always 0
    weights[:, spy] = BASE_SPY + tilt * side
    weights[:, ief] = BASE_IEF - tilt * side
    weights[~valid, :] = np.nan                    # SPY or IEF without a bar: keep previous weights
    return weights
