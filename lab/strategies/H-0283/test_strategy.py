import math

import numpy as np
import pytest

from strategy import FOREIGN, PARAMS, month_end_days, target_weights, us_move_z

NAMES = ("SPY", "IVV", "DIA", "IWB") + FOREIGN


class FakeView:
    """Minimal duck-typed view with the fields the strategy reads."""

    def __init__(self, dates, ret, close=None, listed=None, tradable=None):
        self.dates = dates
        self.instruments = NAMES
        T, N = len(dates), len(NAMES)
        self.ret_co = np.zeros((T, N))
        self.ret_oc = ret
        self.close = np.full((T, N), 10.0) if close is None else close
        self.listed = np.ones((T, N), bool) if listed is None else listed
        self.tradable = np.ones((T, N), bool) if tradable is None else tradable
        self.universe = None

    def col(self, name):
        return self.instruments.index(name)


def weekdays(n):
    allday = (np.arange(2 * n + 10) + 11000).astype("datetime64[D]")
    return allday[np.is_busday(allday)][:n]


def make(n=400, seed=0):
    rng = np.random.default_rng(seed)
    d = weekdays(n)
    ret = rng.normal(0.0, 0.01, size=(n, len(NAMES)))
    return d, ret


def test_month_end_weekday_rule():
    d = weekdays(70)
    f = month_end_days(d)
    m = d.astype("datetime64[M]")
    # exactly one flagged row per complete month, and it is the last weekday of that month
    for i in np.where(f)[0]:
        assert i + 1 >= len(d) or m[i + 1] != m[i]
    for i in range(len(d) - 1):
        if m[i + 1] != m[i]:
            assert f[i]


def test_month_end_holiday_fallback():
    d = weekdays(70)
    m = d.astype("datetime64[M]")
    last = [i for i in range(len(d) - 1) if m[i + 1] != m[i]]
    i0 = last[0]
    d2 = np.delete(d, i0)  # last weekday of the month is a "holiday"
    f = month_end_days(d2)
    # the row before the gap is not flagged, the first session of the new month is
    assert not f[i0 - 1]
    assert f[i0]


def test_z_by_hand():
    n = 300
    d = weekdays(n)
    ret = np.zeros((n, len(NAMES)))
    rng = np.random.default_rng(1)
    ret[:, 0] = rng.normal(0, 0.01, n)
    v = FakeView(d, ret)
    z = us_move_z(v, PARAMS)
    w = PARAMS["us_window_days"]
    assert np.all(np.isnan(z[:251]))
    t = 280
    r_us = np.prod(1 + ret[t - w + 1:t + 1, 0]) - 1
    sig = np.std(ret[t - 251:t + 1, 0], ddof=1) * math.sqrt(w)
    assert z[t] == pytest.approx(r_us / sig, rel=1e-9)


def test_book_up_down_flat():
    n = 400
    d, ret = make(n)
    v = FakeView(d, ret)
    z = us_move_z(v, PARAMS)
    W = target_weights(v, PARAMS)
    dec = month_end_days(d) & np.isfinite(z)
    assert np.all(np.isnan(W[~dec]))
    assert dec.sum() > 3
    for t in np.where(dec)[0]:
        row = W[t]
        assert np.all(row[1:4] == 0.0)
        if z[t] >= PARAMS["z_entry"]:
            assert row[0] == pytest.approx(-0.5)
            assert np.allclose(row[4:], 0.5 / 12)
        elif z[t] <= -PARAMS["z_entry"]:
            assert row[0] == pytest.approx(0.5)
            assert np.allclose(row[4:], -0.5 / 12)
        else:
            assert np.all(row == 0.0)
        assert np.abs(row).sum() <= 1.0 + 1e-12
        assert abs(row.sum()) < 1e-12


def test_missing_bar_reweights():
    n = 400
    d, ret = make(n)
    ret[:, 0] = 0.003  # steady US rally -> UP on every decision date
    ret[::7, 0] = -0.002
    close = np.full((n, len(NAMES)), 10.0)
    close[:, 5] = np.nan  # EWA never has a bar
    v = FakeView(d, ret, close=close)
    W = target_weights(v, PARAMS)
    rows = np.where(~np.isnan(W[:, 0]))[0]
    assert rows.size > 0
    for t in rows:
        assert W[t, 0] == pytest.approx(-0.5)
        assert W[t, 5] == 0.0
        assert np.allclose(W[t, 4], 0.5 / 11)
        assert np.allclose(W[t, 6:], 0.5 / 11)


def test_params_change_output():
    d, ret = make(600, seed=3)
    v = FakeView(d, ret)
    base = target_weights(v, PARAMS)
    for k, alt in (("us_window_days", 42), ("z_entry", 0.25)):
        p = dict(PARAMS)
        p[k] = alt
        other = target_weights(v, p)
        assert not np.array_equal(np.nan_to_num(base, nan=9.0), np.nan_to_num(other, nan=9.0))


def test_point_in_time_truncation():
    d, ret = make(500, seed=5)
    full = target_weights(FakeView(d, ret), PARAMS)
    for cut in (300, 377, 450):
        part = target_weights(FakeView(d[:cut], ret[:cut]), PARAMS)
        assert np.array_equal(np.nan_to_num(part, nan=9.0), np.nan_to_num(full[:cut], nan=9.0))


def test_missing_instrument_raises():
    d, ret = make(300)
    v = FakeView(d, ret)
    v.instruments = tuple(x for x in NAMES if x != "EWJ") + ("XXX",)
    with pytest.raises(Exception):
        target_weights(v, PARAMS)
