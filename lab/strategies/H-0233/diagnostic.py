"""H-0233 mechanism events (SPY only; IEF, TLT, SHY, IEI are unmarked peers).

(a) side +1 after the close of the session immediately before the first session of the expiration
    window (the w sessions ending on E): rows where c == w (next weekday is the w-th weekday before F).
(b) side -1 after the close of the expiration day E: rows where t is the latest resolved E (k == 0),
    i.e. the third Friday when it is a session. When the third Friday is an exchange holiday
    (Good Friday) the Thursday is E, but that is not knowable at the Thursday close from the data,
    so that event (b) is not marked.
The calendar code is a copy of strategy.calendar_state.
"""
import numpy as np

ONE_DAY = np.timedelta64(1, "D")
ONE_MONTH = np.timedelta64(1, "M")


def _month_third_friday(month_start):
    return np.busday_offset(month_start, 2, roll="forward", weekmask="Fri")


def _calendar_state(data, w):
    dates = np.asarray(data.dates).astype("datetime64[D]")
    T = dates.shape[0]
    spy = data.col("SPY")
    close_spy = np.asarray(data.close, dtype=float)[:, spy]
    session = np.asarray(data.listed, dtype=bool)[:, spy] & np.isfinite(close_spy)

    month = dates.astype("datetime64[M]")
    f_cur = _month_third_friday(month.astype("datetime64[D]"))
    f_prev = _month_third_friday((month - ONE_MONTH).astype("datetime64[D]"))
    f_next = _month_third_friday((month + ONE_MONTH).astype("datetime64[D]"))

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
    k_wd = np.busday_count(f_ref + ONE_DAY, dates + ONE_DAY)
    k = np.where(known, k_panel, k_wd).astype(np.int64)
    in_post = (k >= 0) & (k + 1 <= w)

    f_up = np.where(passed, f_next, f_cur)
    c = np.busday_count(dates + ONE_DAY, f_up + ONE_DAY).astype(np.int64)
    in_exp = (c >= 1) & (c <= w) & ~in_post
    return in_exp, in_post, k, c, session


def events(data, params):
    w = int(params["window_sessions"])
    spy = data.col("SPY")
    T = len(data.dates)
    N = len(data.instruments)
    _, _, k, c, session = _calendar_state(data, w)

    ok = session & np.asarray(data.tradable, dtype=bool)[:, spy]
    if data.universe is not None:
        ok = ok & np.asarray(data.universe, dtype=bool)[:, spy]

    ev_a = ok & (c == w)
    ev_b = ok & (k == 0) & ~ev_a

    mask = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N), dtype=float)
    mask[:, spy] = ev_a | ev_b
    side[:, spy] = np.where(ev_a, 1.0, np.where(ev_b, -1.0, 0.0))
    return mask, side
