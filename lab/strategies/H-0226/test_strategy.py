import numpy as np
import pytest

from strategy import (PARAMS, book, fallback_universe, lag, leg_masks, rolling_beta, rolling_sum, target_weights,
                      weekday)


def _dates(start_days, n):
    # epoch day + start_days, consecutive UTC days (built from integers, no date literals)
    return (np.arange(n) + start_days).astype("datetime64[D]")


def test_weekday_known_days():
    d = _dates(0, 7)                       # epoch day 0 is a Thursday
    assert list(weekday(d)) == [3, 4, 5, 6, 0, 1, 2]


def test_rolling_sum_short_view_and_window():
    x = np.arange(1.0, 6.0)[:, None]
    out = rolling_sum(x, 3)[:, 0]
    assert list(out) == [1.0, 3.0, 6.0, 9.0, 12.0]
    # window longer than the view
    assert list(rolling_sum(x, 60)[:, 0]) == [1.0, 3.0, 6.0, 10.0, 15.0]


def test_lag():
    x = np.arange(4.0)[:, None]
    out = lag(x, 2)[:, 0]
    assert np.isnan(out[:2]).all() and list(out[2:]) == [0.0, 1.0]
    assert np.isnan(lag(x, 9)).all()


def test_rolling_beta_exact_and_min_pairs():
    rng = np.random.default_rng(0)
    x = rng.normal(size=80)
    y = np.stack([2.0 * x + 0.1, -0.5 * x], axis=1)
    y[:30, 1] = np.nan                     # second coin lists late
    b = rolling_beta(y, x, 60, 45)
    assert np.isnan(b[:44, 0]).all()       # fewer than 45 pairs
    assert np.allclose(b[44:, 0], 2.0)
    assert np.isnan(b[:74, 1]).all()       # 45 valid pairs only from row 74
    assert np.allclose(b[74:, 1], -0.5)


def test_fallback_universe_top_n_pit():
    T, N = 12, 4
    dv = np.tile(np.array([4.0, 3.0, 2.0, 1.0]), (T, 1))
    listed = np.ones((T, N), dtype=bool)
    listed[:3, 0] = False                  # coin 0 lists on row 3
    dv[:3, 0] = np.nan
    u = fallback_universe(dv, listed, 2, 30)
    assert u[0].tolist() == [False, True, True, False]
    assert u[4].tolist() == [False, True, True, False]     # coin 0: 8 < coin 2: 10
    assert u[11].tolist() == [True, True, False, False]    # coin 0: 36 > coin 2: 24


def test_leg_masks_and_min_names():
    score = np.array([np.arange(14.0), np.r_[np.arange(11.0), np.nan, np.nan, np.nan]])
    lo, sh = leg_masks(score, 3, 12)
    assert np.nonzero(lo[0])[0].tolist() == [11, 12, 13]
    assert np.nonzero(sh[0])[0].tolist() == [0, 1, 2]
    assert not lo[1].any() and not sh[1].any()   # 11 scored < 12: flat


def test_book_calendar_and_exit():
    # epoch day 3 is a Sunday; 14 days, 14 coins
    dates = _dates(0, 14)
    T, N = 14, 14
    score = np.tile(np.arange(N, dtype=float), (T, 1))
    member = np.ones((T, N), dtype=bool)
    member[4, 13] = False                  # long coin 13 leaves the universe on the Monday row
    w = book(dates, score, member, 4, 12)
    wd = weekday(dates)
    sun = np.nonzero(wd == 6)[0]
    wed = np.nonzero(wd == 2)[0]
    for t in sun:
        assert np.isclose(w[t].sum(), 0.0) and np.isclose(np.abs(w[t]).sum(), 1.0)
        assert np.allclose(w[t, 10:], 0.125) and np.allclose(w[t, :4], -0.125)
    for t in wed:
        assert np.all(w[t] == 0.0)
    assert w[4, 13] == 0.0 and np.isnan(w[4, :13]).all()
    others = [t for t in range(T) if t not in set(sun) | set(wed) | {4}]
    assert np.isnan(w[others]).all()


def test_legs_k_changes_book():
    dates = _dates(0, 7)
    score = np.tile(np.arange(14.0), (7, 1))
    member = np.ones((7, 14), dtype=bool)
    w3 = book(dates, score, member, 3, 12)
    w5 = book(dates, score, member, 5, 12)
    assert (w3[3] != 0).sum() == 6 and (w5[3] != 0).sum() == 10
    assert np.isclose(np.abs(w5[3]).sum(), 1.0)


class _View:
    def __init__(self, T):
        self.dates = _dates(0, T)
        self.instruments = ("BTCUSDT.P", "AAAUSDT.P")
        rng = np.random.default_rng(1)
        self.ret_co = np.zeros((T, 2))
        self.ret_oc = rng.normal(0, 0.02, size=(T, 2))
        self.listed = np.ones((T, 2), dtype=bool)
        self.close = np.ones((T, 2))
        dv = np.ones((T, 2))
        dv[T - 1, 1] = 3.0                 # last day volume 3, others 1
        self.dollar_volume = dv
        f = np.zeros((T, 2))
        f[T - 2:, 1] = 0.01                # funding jumps on the last two days
        self.extras = {"funding": f}

    def col(self, name):
        return self.instruments.index(name)


def test_raw_features_by_hand():
    from strategy import raw_features
    T = 70
    v = _View(T)
    resid2, weekend, vol_s, fund_s, resid5, depth = raw_features(v)
    t = T - 1
    assert np.isclose(vol_s[t, 1], np.log(4.0 / 2.0))       # (3 + 1) vs mean of four 2-day windows of 2
    assert np.isclose(fund_s[t, 1], 0.01)                   # 2-day mean 0.01 minus prior-week mean 0
    assert np.isclose(depth[t, 1], 0.0)                     # log median volume 1
    assert np.isnan(depth[28, 1]) and np.isfinite(depth[29, 1])
    wd = weekday(v.dates)
    for r in range(1, T):
        assert weekend[r, 0] == 0.5 * (int(wd[r] >= 5) + int(wd[r - 1] >= 5))
    assert np.allclose(resid2[60:, 0], 0.0)                 # BTC on itself: beta 1, residual 0
    assert np.isnan(resid2[:45, 1]).all()                   # fewer than 45 pairs (row 0 has no return)
    assert np.isnan(vol_s[21, 1]) and np.isfinite(vol_s[22, 1])  # 3 of 4 earlier weeks suffice


def test_params_shape():
    assert set(PARAMS) == {"legs_k", "n_estimators"}
