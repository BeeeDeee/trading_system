import numpy as np
import pytest

from strategy import (PARAMS, apply_exits, cap_carry, daily_returns, date_from_ymd, good_friday,
                      member_mean_return, memorial_day, month_end_decisions, stock_features,
                      target_weights, weekday, window_compound, window_vol, ymd)


def weekdays(y0, m0, d0, y1, m1, d1, drop=()):
    a = date_from_ymd(np.array([y0]), np.array([m0]), np.array([d0]))[0]
    b = date_from_ymd(np.array([y1]), np.array([m1]), np.array([d1]))[0]
    d = np.arange(a.astype(np.int64), b.astype(np.int64) + 1).astype("datetime64[D]")
    d = d[weekday(d) < 5]
    for x in drop:
        d = d[d != x]
    return d


def one(y, m, dd):
    return date_from_ymd(np.array([y]), np.array([m]), np.array([dd]))[0]


# ------------------------------------------------------------------ calendar
def test_ymd_roundtrip_and_weekday():
    d = date_from_ymd(np.array([2019, 2020, 2021]), np.array([1, 2, 12]), np.array([31, 29, 31]))
    y, m, dd = ymd(d)
    assert list(y) == [2019, 2020, 2021] and list(m) == [1, 2, 12] and list(dd) == [31, 29, 31]
    assert list(weekday(d)) == [3, 5, 4]          # Thu, Sat, Fri


def test_good_friday_and_memorial_day():
    gf = good_friday(np.array([2013, 2018, 2024, 2019]))
    assert list(gf) == [one(2013, 3, 29), one(2018, 3, 30), one(2024, 3, 29), one(2019, 4, 19)]
    md = memorial_day(np.array([2021, 2019]))
    assert list(md) == [one(2021, 5, 31), one(2019, 5, 27)]


def test_month_end_plain_months():
    gf18 = one(2018, 3, 30)
    d = weekdays(2019, 1, 2, 2019, 3, 29)
    dec = month_end_decisions(d)
    assert list(d[dec]) == [one(2019, 1, 31), one(2019, 2, 28), one(2019, 3, 29)]
    # a real XNYS calendar has no Good Friday row: the decision is the Thursday before
    d = weekdays(2018, 3, 1, 2018, 4, 30, drop=(gf18,))
    dec = month_end_decisions(d)
    assert list(d[dec]) == [one(2018, 3, 29), one(2018, 4, 30)]


def test_month_end_memorial_day_and_good_friday_row_present():
    d = weekdays(2021, 5, 3, 2021, 6, 30, drop=(one(2021, 5, 31),))
    dec = month_end_decisions(d)
    assert list(d[dec]) == [one(2021, 5, 28), one(2021, 6, 30)]
    # weekday-only calendar that still has the Good Friday row: one decision in March, the Thursday
    d = weekdays(2018, 3, 1, 2018, 4, 30)
    dec = month_end_decisions(d)
    assert list(d[dec]) == [one(2018, 3, 29), one(2018, 4, 30)]


def test_month_end_fallback_on_unforeseen_closure():
    d = weekdays(2019, 1, 2, 2019, 2, 28, drop=(one(2019, 1, 31),))
    dec = month_end_decisions(d)
    assert list(d[dec]) == [one(2019, 2, 1), one(2019, 2, 28)]


def test_month_end_point_in_time():
    d = weekdays(2010, 1, 4, 2014, 12, 31, drop=(one(2013, 3, 29), one(2010, 5, 31)))
    full = month_end_decisions(d)
    for cut in (5, 100, 333, 600, 1000, len(d) - 1):
        assert np.array_equal(month_end_decisions(d[:cut + 1]), full[:cut + 1])
    assert full.sum() == 60


# ------------------------------------------------------------------ date-level inputs
def test_cap_carry():
    x = np.array([np.nan, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3], dtype=float)
    out = cap_carry(x, 5)
    exp = np.array([np.nan, 1, 1, 1, 1, 1, 1, np.nan, np.nan, 2, 2, 3])
    assert np.array_equal(np.isnan(out), np.isnan(exp))
    assert np.allclose(out[~np.isnan(out)], exp[~np.isnan(exp)])
    assert np.isnan(cap_carry(x, 2)[4]) and cap_carry(x, 2)[3] == 1


def test_window_compound_and_vol():
    m = np.array([np.nan, 0.1, -0.1, 0.2, 0.0])
    c = window_compound(m, 3)
    assert np.isnan(c[:3]).all()
    assert c[3] == pytest.approx(1.1 * 0.9 * 1.2 - 1)
    assert c[4] == pytest.approx(0.9 * 1.2 * 1.0 - 1)
    v = window_vol(m, 3, annual=4)
    assert v[3] == pytest.approx(np.std([0.1, -0.1, 0.2], ddof=1) * 2)


# ------------------------------------------------------------------ stock-level inputs
def make_panel(T=300, seed=1):
    rng = np.random.default_rng(seed)
    m = rng.normal(0, 0.01, T)
    m[0] = np.nan
    r = np.zeros((T, 3))
    r[:, 0] = 2.0 * np.nan_to_num(m) + 0.001          # beta 2
    r[:, 1] = -0.5 * np.nan_to_num(m)                 # beta -0.5
    r[:, 2] = rng.normal(0, 0.01, T)
    r[0] = 0.0
    tri = np.cumprod(1 + r, axis=0)
    return tri, m


def test_beta_and_momentum_exact():
    tri, m = make_panel()
    T = tri.shape[0]
    has = np.ones(tri.shape, dtype=bool)
    r, valid = daily_returns(tri, has)
    assert not valid[0].any() and valid[1:].all()
    mom, beta = stock_features(tri, has, r, valid, m)
    assert np.isnan(beta[:251]).all() and np.isnan(mom[:252]).all()
    assert beta[260, 0] == pytest.approx(2.0, abs=1e-3)
    assert beta[299, 1] == pytest.approx(-0.5, abs=1e-3)
    for t in (252, 280, T - 1):
        assert mom[t, 2] == pytest.approx(tri[t - 21, 2] / tri[t - 252, 2] - 1, rel=1e-5)


def test_validity_thresholds():
    tri, m = make_panel()
    has = np.ones(tri.shape, dtype=bool)
    has[100, 0] = False          # kills returns at rows 100 and 101 of stock 0 (2 of 231 in the mom window)
    has[100:152, 1] = False      # returns 100..152 invalid: 53 of 252 in the beta window -> 199 pairs
    has[100:150, 2] = False      # returns 100..150 invalid: 51 of 252 -> 201 pairs
    r, valid = daily_returns(tri, has)
    mom, beta = stock_features(tri, has, r, valid, m)
    t = 280                      # mom window rows 29..259 contains rows 100, 101 -> 229 valid
    assert np.isnan(mom[t, 0])
    assert np.isnan(beta[299, 1])
    assert np.isfinite(beta[299, 2]) and np.isfinite(beta[299, 0])


def test_member_mean_return_uses_members_only():
    r = np.array([[np.nan, np.nan, np.nan], [0.1, 0.3, 0.5], [0.2, np.nan, 0.4]], dtype=np.float32)
    valid = np.isfinite(r)
    uni = np.array([[1, 1, 1], [1, 1, 0], [1, 1, 1]], dtype=bool)
    m = member_mean_return(r, valid, uni)
    assert np.isnan(m[0]) and m[1] == pytest.approx(0.2) and m[2] == pytest.approx(0.3)


# ------------------------------------------------------------------ book
def test_apply_exits():
    T, N = 6, 3
    dec = np.array([0, 1, 0, 0, 1, 0], dtype=bool)
    book = np.zeros((T, N))
    book[1] = [0.5, 0.5, 0.0]
    book[4] = [0.0, 0.5, 0.5]
    w = np.full((T, N), np.nan)
    w[dec] = book[dec]
    gone = np.zeros((T, N), dtype=bool)
    gone[0, 0] = True            # before any decision: nothing held
    gone[2, 0] = True            # held stock 0 leaves -> sold
    gone[3, 2] = True            # stock 2 not held -> untouched
    gone[4, 1] = True            # decision row: untouched
    gone[5, 0] = True            # no longer held after row 4
    out = apply_exits(w, dec, book, gone)
    assert np.isnan(out[0]).all()
    assert out[2, 0] == 0 and np.isnan(out[2, 1:]).all()
    assert np.isnan(out[3]).all()
    assert np.allclose(out[4], book[4])
    assert np.isnan(out[5]).all()


def test_params_present():
    assert set(PARAMS) == {"n_estimators", "top"}
    assert PARAMS["n_estimators"] == 100 and PARAMS["top"] == 0.2
