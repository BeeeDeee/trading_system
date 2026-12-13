import numpy as np
import pytest

from strategy import (PARAMS, target_weights, _book, _eve_flag, _gbm_params, _ols_beta_resid,
                      _rolling_median, _rsum, _session_demean_log, _trailing_return, _weekday)


def _days(first_int, n):
    # epoch day 0 is a Thursday; day 4 is a Monday
    return (np.arange(n) + first_int).astype("datetime64[D]")


def test_params_and_entry_point():
    assert PARAMS == {"num_leaves": 15, "tilt": 0.5}
    assert callable(target_weights)


def test_weekday():
    wd = _weekday(_days(4, 7))
    assert list(wd) == [0, 1, 2, 3, 4, 5, 6]


def test_eve_flag_mon_to_thu_only():
    dates = _days(4, 14)                      # Mon..Sun, Mon..Sun
    ones = np.ones(14)
    assert list(_eve_flag(dates, ones)) == [True] * 4 + [False] * 3 + [True] * 4 + [False] * 3
    nrs = np.array([2, 1, 3, 1, 1, 1, 1, np.nan, 1, 5, 2, 1, 1, 1], float)
    # Mon..Sun: 2,1,3,1 | Fri 1 not an eve | Sat, Sun ; Mon NaN, Tue 1, Wed 5, Thu 2, Fri 1, Sat, Sun
    exp = [False, True, False, True, False, False, False, False, True, False, False, False, False, False]
    assert list(_eve_flag(dates, nrs)) == exp


def test_rsum_and_short_input():
    x = np.arange(1, 7, dtype=float)[:, None]
    s = _rsum(x, 3)
    assert np.all(np.isnan(s[:2]))
    assert s[2:, 0].tolist() == [6.0, 9.0, 12.0, 15.0]
    s2 = _rsum(np.ones((2, 1)), 5)            # view shorter than the window
    assert np.all(np.isnan(s2))


def test_ols_beta_exact_and_history():
    rng = np.random.default_rng(0)
    T, n = 80, 60
    rb = rng.normal(0, 0.03, T)
    rb[0] = np.nan
    r = np.empty((T, 2))
    r[:, 0] = 2.0 * rb + 0.001              # exact line: beta 2, residual vol 0
    e = rng.normal(0, 0.02, T)
    r[:, 1] = 0.5 * rb + e
    valid = np.ones((T, 2), bool)
    valid[0] = False
    valid[70, 1] = False                    # a gap in coin 1
    beta, rvol, ok = _ols_beta_resid(r, rb, valid, n)
    assert np.all(np.isnan(beta[:n, 0]))    # rows 0..59: fewer than 60 valid returns
    assert np.allclose(beta[n:, 0], 2.0, atol=1e-8)
    assert np.allclose(rvol[n:, 0], 0.0, atol=1e-6)
    # coin 1 on row 69: hand OLS over rows 10..69
    sl = slice(10, 70)
    x, y = rb[sl], r[sl, 1]
    b_hand = np.cov(x, y, bias=True)[0, 1] / np.var(x)
    res = y - (y.mean() - b_hand * x.mean()) - b_hand * x
    assert beta[69, 1] == pytest.approx(b_hand, rel=1e-8)
    assert rvol[69, 1] == pytest.approx(np.sqrt(np.sum(res ** 2) / (n - 2)), rel=1e-6)
    assert np.all(np.isnan(beta[70:, 1]))   # gap inside every later window


def test_trailing_return():
    idx = np.array([1.0, 1.1, 1.21, 1.331])[:, None]
    r = _trailing_return(idx, 2)
    assert np.isnan(r[0, 0]) and np.isnan(r[1, 0])
    assert r[2, 0] == pytest.approx(0.21) and r[3, 0] == pytest.approx(0.21)


def test_rolling_median():
    x = np.array([[1, 5], [3, 1], [2, 9], [10, np.nan], [4, 2]], float)
    m = _rolling_median(x, 3, [0, 1])
    assert np.isnan(m[0, 0]) and np.isnan(m[1, 0])
    assert m[2:, 0].tolist() == [2.0, 3.0, 4.0]
    assert m[2, 1] == 5.0 and np.isnan(m[3, 1]) and np.isnan(m[4, 1])
    m2 = _rolling_median(x, 3, [0])
    assert np.all(np.isnan(m2[:, 1]))       # columns never in the universe are skipped


def test_session_demean_log_counts_sessions_not_rows():
    # sessions (new values) 10, 20, 40, 80; carried forward over non-session rows
    lv = np.array([np.nan, 10, 10, 20, 20, 20, 40, 80, 80], float)
    out = _session_demean_log(lv, 3)
    l = np.log
    assert np.all(np.isnan(out[:3]))         # fewer than 3 sessions before row 3
    m3 = (l(10) + l(20) + l(20 * 2)) / 3
    # row 3: only 2 sessions (10, 20) -> NaN
    assert np.isnan(out[3]) and np.isnan(out[5])
    assert out[6] == pytest.approx(l(40) - m3)
    m4 = (l(20) + l(40) + l(80)) / 3
    assert out[7] == pytest.approx(l(80) - m4) and out[8] == pytest.approx(l(80) - m4)


def _toy_book_inputs(n_members=12):
    T, N = 3, 14
    btc = 2
    uni = np.zeros((T, N), bool)
    uni[:, :n_members] = True
    score = np.tile(np.arange(N, dtype=float), (T, 1))   # higher column = higher score
    score[:, 13] = 100.0                                 # non-member with top score: ignored
    eve = np.array([False, True, False])
    return score, uni, eve, btc


def test_book_tilt_into_top4():
    score, uni, eve, btc = _toy_book_inputs()
    w = _book(score, uni, eve, btc, 0.5)
    assert w[0].tolist() == [1.0 if j == btc else 0.0 for j in range(14)]
    assert w[2].tolist() == w[0].tolist()                # back to 100 % BTC the day after
    exp = np.zeros(14)
    exp[btc] = 0.5
    exp[[11, 10, 9, 8]] = 0.125
    assert np.allclose(w[1], exp)
    assert np.all(w >= 0) and np.all(w.sum(axis=1) <= 1 + 1e-12)
    w7 = _book(score, uni, eve, btc, 0.7)
    assert w7[1, btc] == pytest.approx(0.3) and w7[1, 11] == pytest.approx(0.175)


def test_book_btc_in_top4_keeps_its_slot():
    score, uni, eve, btc = _toy_book_inputs()
    score[1, btc] = 50.0
    w = _book(score, uni, eve, btc, 0.5)
    assert w[1, btc] == pytest.approx(0.5 + 0.125)
    assert np.allclose(w[1, [11, 10, 9]], 0.125) and w[1, 8] == 0.0
    assert w[1].sum() == pytest.approx(1.0)


def test_book_needs_ten_scored_members():
    score, uni, eve, btc = _toy_book_inputs()
    score[1, :3] = np.nan                                 # 9 scored members left (BTC unscored too)
    w = _book(score, uni, eve, btc, 0.5)
    assert w[1, btc] == 1.0 and w[1].sum() == 1.0
    score2, uni2, eve2, btc2 = _toy_book_inputs()
    score2[1, :2] = np.nan                                # 10 scored -> tilt
    w2 = _book(score2, uni2, eve2, btc2, 0.5)
    assert w2[1, btc2] == pytest.approx(0.5)


def test_gbm_params_follow_num_leaves():
    p = _gbm_params({"num_leaves": 8, "tilt": 0.5})
    assert p == {"n_estimators": 100, "learning_rate": 0.05, "min_child_samples": 200, "num_leaves": 8}
    assert _gbm_params({"num_leaves": 31, "tilt": 0.5})["num_leaves"] == 31
