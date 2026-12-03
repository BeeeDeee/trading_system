import numpy as np
import pytest

from lab.framework.data import DataView
from strategy import PARAMS, events, target_weights

NAMES = ("SPY", "IEF", "TLT", "SHY", "IEI")


def _weekdays(n_days=120):
    # day 0 is 1970-01-01 (a Thursday); keep weekdays only
    days = np.arange(0, n_days).astype("datetime64[D]")
    return days[np.is_busday(days)]


def _view(dates, close_nan=None):
    T, N = len(dates), len(NAMES)
    close = np.full((T, N), 100.0)
    if close_nan is not None:
        for (r, c) in close_nan:
            close[r, c] = np.nan
    listed = np.isfinite(close)
    return DataView(
        dates=dates,
        instruments=NAMES,
        asset_class=tuple("us_etf" for _ in NAMES),
        ret_co=np.zeros((T, N)),
        ret_oc=np.zeros((T, N)),
        tradable=listed.copy(),
        listed=listed,
        delisting=np.zeros((T, N), dtype=bool),
        close=close,
        dollar_volume=np.full((T, N), 1e9),
        universe=None,
        extras={},
        series={},
        cash_ret=np.zeros(T),
    )


def _row(dates, day_of_jan):
    # row of the given day of January 1970 (day index = day_of_jan - 1)
    target = (np.arange(day_of_jan - 1, day_of_jan).astype("datetime64[D]"))[0]
    idx = np.nonzero(dates == target)[0]
    assert len(idx) == 1
    return int(idx[0])


def _spy(w, dates, d):
    return w[_row(dates, d), 0]


def test_january_1970_windows():
    # third Friday of Jan 1970 is the 16th; w = 5: expiration sessions 12..16, post sessions 19..23
    dates = _weekdays()
    w = target_weights(_view(dates), PARAMS)
    t = PARAMS["tilt"]
    for d in (2, 5, 6, 7, 8, 23, 26):
        assert _spy(w, dates, d) == pytest.approx(0.6)
    for d in (9, 12, 13, 14, 15):          # decided the day before each expiration-window session
        assert _spy(w, dates, d) == pytest.approx(0.6 + t)
    for d in (16, 19, 20, 21, 22):          # decided the day before each post-window session
        assert _spy(w, dates, d) == pytest.approx(0.6 - t)
    assert np.allclose(w[:, 0] + w[:, 1], 1.0)
    assert np.all(w[:, 2:] == 0.0)
    assert np.all(w >= 0)


def test_holiday_on_third_friday():
    dates = _weekdays()
    dates = dates[dates != dates[_row(dates, 16)]]   # 16th is not a session -> E is the 15th
    w = target_weights(_view(dates), PARAMS)
    t = PARAMS["tilt"]
    assert _spy(w, dates, 15) == pytest.approx(0.6 + t)   # holiday not knowable at the close of the 15th
    for d in (19, 20, 21, 22):                             # post sessions 2..5 after E = 15th
        assert _spy(w, dates, d) == pytest.approx(0.6 - t)
    assert _spy(w, dates, 23) == pytest.approx(0.6)


def test_holiday_in_post_window_counts_sessions():
    dates = _weekdays()
    dates = dates[dates != dates[_row(dates, 19)]]   # Monday 19th closed: post = 20, 21, 22, 23, 26
    w = target_weights(_view(dates), PARAMS)
    t = PARAMS["tilt"]
    for d in (16, 20, 21, 22, 23):
        assert _spy(w, dates, d) == pytest.approx(0.6 - t)
    assert _spy(w, dates, 26) == pytest.approx(0.6)


def test_params_change_output():
    dates = _weekdays()
    base = target_weights(_view(dates), PARAMS)
    w4 = target_weights(_view(dates), dict(PARAMS, window_sessions=4))
    assert _spy(w4, dates, 9) == pytest.approx(0.6)
    assert _spy(w4, dates, 12) == pytest.approx(0.6 + PARAMS["tilt"])
    assert _spy(w4, dates, 22) == pytest.approx(0.6)
    w6 = target_weights(_view(dates), dict(PARAMS, window_sessions=6))
    assert _spy(w6, dates, 8) == pytest.approx(0.6 + PARAMS["tilt"])
    assert _spy(w6, dates, 23) == pytest.approx(0.6 - PARAMS["tilt"])
    wt = target_weights(_view(dates), dict(PARAMS, tilt=0.4))
    assert _spy(wt, dates, 12) == pytest.approx(1.0)
    assert wt[_row(dates, 12), 1] == pytest.approx(0.0)
    assert not np.allclose(base, wt)


def test_missing_bar_keeps_previous():
    dates = _weekdays()
    r = _row(dates, 13)
    w = target_weights(_view(dates, close_nan=[(r, 1)]), PARAMS)
    assert np.all(np.isnan(w[r]))
    assert np.all(np.isfinite(np.delete(w, r, axis=0)))


def test_missing_instrument_raises():
    dates = _weekdays()
    v = _view(dates)
    bad = DataView(
        dates=dates, instruments=("SPY", "TLT", "SHY", "IEI", "XXX"), asset_class=v.asset_class,
        ret_co=v.ret_co, ret_oc=v.ret_oc, tradable=v.tradable, listed=v.listed, delisting=v.delisting,
        close=v.close, dollar_volume=v.dollar_volume, universe=None, extras={}, series={}, cash_ret=v.cash_ret,
    )
    with pytest.raises(Exception):
        target_weights(bad, PARAMS)


def test_point_in_time_truncation():
    dates = _weekdays(400)
    full = target_weights(_view(dates), PARAMS)
    for cut in (10, 50, 120, 200):
        part = target_weights(_view(dates[:cut]), PARAMS)
        assert np.array_equal(part, full[:cut], equal_nan=True)


def test_events():
    dates = _weekdays()
    mask, side = events(_view(dates), PARAMS)
    assert mask[:, 1:].sum() == 0
    assert mask[_row(dates, 9), 0] and side[_row(dates, 9), 0] == 1.0
    assert mask[_row(dates, 16), 0] and side[_row(dates, 16), 0] == -1.0
    jan = dates < (np.arange(31, 32).astype("datetime64[D]"))[0]
    assert mask[jan, 0].sum() == 2
