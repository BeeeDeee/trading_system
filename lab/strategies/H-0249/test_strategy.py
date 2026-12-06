import numpy as np
import pytest

from lab.framework.data import DataView
from strategy import target_weights, PARAMS, ex_dividend_sessions, decision_calendar

N = 30
GROUP_A = list(range(0, 12))    # quarterly payers: Jan, Apr, Jul, Oct
GROUP_B = list(range(12, 24))   # quarterly payers: Feb, May, Aug, Nov
MONTHLY = [24, 25, 26]          # pay every month: never a regular payer
NONPAY = [27, 28, 29]
JAN_1998 = 336                  # months since 1970-01


def weekday_dates():
    days = np.arange(10227, 10227 + 1461)          # 1998-01-01 .. 2001-12-31
    d = days.astype("datetime64[D]")
    return d[np.is_busday(d)]


def make_arrays(dates, skip=()):
    """skip: (stock, month) pairs whose dividend is not paid."""
    T = len(dates)
    months = dates.astype("datetime64[M]").astype(np.int64)
    q = np.ones((T, N))
    month_rows = {}
    for t, m in enumerate(months):
        month_rows.setdefault(int(m), []).append(t)
    for m, rows in month_rows.items():
        row = rows[min(4, len(rows) - 1)]          # 5th session of the month
        moy = (m - JAN_1998) % 12                  # 0 = Jan
        for j in range(N):
            pays = (j in GROUP_A and moy % 3 == 0) or (j in GROUP_B and moy % 3 == 1) or (j in MONTHLY)
            if pays and (j, m) not in skip:
                q[row, j] = 0.99
    close = 100.0 * np.cumprod(q, axis=0)          # total return 0, price drops by the dividend
    return dict(
        dates=dates,
        ret_co=np.zeros((T, N)),
        ret_oc=np.zeros((T, N)),
        close=close,
        tradable=np.ones((T, N), dtype=bool),
        listed=np.ones((T, N), dtype=bool),
        delisting=np.zeros((T, N), dtype=bool),
        dollar_volume=np.full((T, N), 1e8),
        universe=np.ones((T, N), dtype=bool),
    )


def build(a, upto=None):
    T = len(a["dates"]) if upto is None else upto
    return DataView(
        dates=a["dates"][:T],
        instruments=tuple("S%02d" % j for j in range(N)),
        asset_class=tuple("us_equity" for _ in range(N)),
        ret_co=a["ret_co"][:T],
        ret_oc=a["ret_oc"][:T],
        tradable=a["tradable"][:T],
        listed=a["listed"][:T],
        delisting=a["delisting"][:T],
        close=a["close"][:T],
        dollar_volume=a["dollar_volume"][:T],
        universe=None if a["universe"] is None else a["universe"][:T],
        extras={},
        series={},
        cash_ret=np.zeros(T),
    )


def last_row_of(dates, month):
    months = dates.astype("datetime64[M]").astype(np.int64)
    return int(np.flatnonzero(months == month)[-1])


DEC_2000 = JAN_1998 + 35
JAN_2001 = JAN_1998 + 36
JAN_1999 = JAN_1998 + 12


def test_ex_dividend_rule():
    dates = weekday_dates()[:5]
    a = make_arrays(weekday_dates())
    for k in a:
        if k != "dates":
            a[k] = a[k][:5]
    a["dates"] = dates
    close = np.full((5, N), 100.0)
    close[1, 0] = 95.0       # q = 0.95 -> ex
    close[1, 1] = 99.99      # q = 0.9999 -> no
    close[1, 2] = 50.0       # split q = 0.5 -> no
    close[1, 3] = 85.0       # q = 0.85 -> no
    close[1, 4] = np.nan     # missing -> no
    close[2, 4] = 99.0       # previous close missing -> no
    a["close"] = close
    a["ret_co"][1, 5] = 0.01  # total return +1 %, price flat -> q = 1/1.01 = 0.990 -> ex
    ex, valid = ex_dividend_sessions(build(a))
    assert ex[1, 0] and ex[1, 5]
    assert not ex[1, 1] and not ex[1, 2] and not ex[1, 3]
    assert not ex[1, 4] and not ex[2, 4] and not valid[1, 4]
    assert not ex[0].any()   # first row has no previous close


def test_decision_calendar_last_weekday_and_fallback():
    dates = weekday_dates()
    dec, target, months = decision_calendar(dates)
    t = last_row_of(dates, DEC_2000)
    assert dec[t] and target[t] == JAN_2001
    assert dec.sum() == 48   # one decision per month (no holidays in a weekday calendar)
    # holiday on the last weekday: the first session of the new month decides for that month
    keep = np.ones(len(dates), dtype=bool)
    keep[t] = False
    d2 = dates[keep]
    dec2, target2, _ = decision_calendar(d2)
    assert not dec2[t - 1]
    assert dec2[t] and target2[t] == JAN_2001     # row t of d2 is the first session of Jan 2001


def test_book_on_january_2001():
    a = make_arrays(weekday_dates())
    w = target_weights(build(a), PARAMS)
    t = last_row_of(a["dates"], DEC_2000)
    np.testing.assert_allclose(w[t, GROUP_A], 0.5 / 12)
    np.testing.assert_allclose(w[t, GROUP_B], -0.5 / 12)
    assert (w[t, MONTHLY + NONPAY] == 0).all()
    assert abs(w[t].sum()) < 1e-12 and abs(np.abs(w[t]).sum() - 1) < 1e-12
    # February: B long, A short
    tf = last_row_of(a["dates"], JAN_2001)
    np.testing.assert_allclose(w[tf, GROUP_B], 0.5 / 12)
    np.testing.assert_allclose(w[tf, GROUP_A], -0.5 / 12)
    # March: nobody is predicted -> flat month (zeros, not NaN)
    tm = last_row_of(a["dates"], JAN_2001 + 1)
    assert (w[tm] == 0).all()
    # non-decision rows are NaN, decision rows are finite
    dec, _, _ = decision_calendar(a["dates"])
    assert np.isnan(w[~dec]).all() and np.isfinite(w[dec]).all()
    assert (np.nansum(np.abs(w), axis=1) <= 1 + 1e-12).all()


def test_history_coverage_and_years_back():
    a = make_arrays(weekday_dates())
    t = last_row_of(a["dates"], DEC_2000)
    # years_back = 3 needs Jan 1998, the first month of data: not checkable -> nobody qualifies
    w3 = target_weights(build(a), {"years_back": 3})
    assert (w3[t] == 0).all()
    # in the first year nothing is decided as a book (no history yet)
    w = target_weights(build(a), PARAMS)
    t0 = last_row_of(a["dates"], JAN_1998 + 11)
    assert (w[:t0 + 1][np.isfinite(w[:t0 + 1])] == 0).all()


def test_mixed_history_years_back():
    a = make_arrays(weekday_dates(), skip={(0, JAN_1999)})
    t = last_row_of(a["dates"], DEC_2000)
    w2 = target_weights(build(a), {"years_back": 2})
    assert w2[t, 0] == 0                         # mixed history: in no leg
    np.testing.assert_allclose(w2[t, GROUP_A[1:]], 0.5 / 11)
    w1 = target_weights(build(a), {"years_back": 1})
    np.testing.assert_allclose(w1[t, GROUP_A], 0.5 / 12)


def test_late_listing_not_enough_history():
    a = make_arrays(weekday_dates())
    start = last_row_of(a["dates"], JAN_1999 + 2)   # prices only from April 1999
    a["close"][:start, 11] = np.nan
    t = last_row_of(a["dates"], DEC_2000)
    w = target_weights(build(a), PARAMS)
    assert w[t, 11] == 0
    np.testing.assert_allclose(w[t, GROUP_A[:11]], 0.5 / 11)


def test_universe_tradable_and_min_leg():
    a = make_arrays(weekday_dates())
    t = last_row_of(a["dates"], DEC_2000)
    a["universe"][t, 1] = False
    a["tradable"][t, 13] = False
    w = target_weights(build(a), PARAMS)
    assert w[t, 1] == 0 and w[t, 13] == 0
    np.testing.assert_allclose(w[t, [j for j in GROUP_A if j != 1]], 0.5 / 11)
    np.testing.assert_allclose(w[t, [j for j in GROUP_B if j != 13]], -0.5 / 11)
    a["universe"][t, [2, 3]] = False             # long leg 9 names -> flat
    w = target_weights(build(a), PARAMS)
    assert (w[t] == 0).all()


def test_point_in_time_truncation():
    a = make_arrays(weekday_dates(), skip={(0, JAN_1999)})
    full = target_weights(build(a), PARAMS)
    for k in (300, 520, 523, 780, 900):
        part = target_weights(build(a, upto=k), PARAMS)
        np.testing.assert_array_equal(np.isnan(part), np.isnan(full[:k]))
        np.testing.assert_allclose(np.nan_to_num(part), np.nan_to_num(full[:k]))


def test_missing_universe_raises():
    a = make_arrays(weekday_dates())
    a["universe"] = None
    with pytest.raises(ValueError):
        target_weights(build(a), PARAMS)
