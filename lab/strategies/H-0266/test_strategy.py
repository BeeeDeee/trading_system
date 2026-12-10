import numpy as np
import pytest

from strategy import (PARAMS, target_weights, daily_returns, member_mean, ols_slope, decision_rows,
                      release_rows, nowcast_series, stock_features, first_fit_gate, make_book)


def test_params_match_card():
    assert PARAMS == {"n_estimators": 100, "top": 0.2}
    assert callable(target_weights)


def test_daily_returns_validity():
    ret_co = np.array([[0.0], [0.01], [0.02], [0.0]])
    ret_oc = np.array([[0.0], [0.02], [-0.01], [0.0]])
    listed = np.array([[False], [True], [True], [True]])
    close = np.array([[np.nan], [10.0], [11.0], [np.nan]])
    r = daily_returns(ret_co, ret_oc, listed, close)
    assert np.isnan(r[0, 0]) and np.isnan(r[1, 0])      # not listed / first listed day
    assert r[2, 0] == pytest.approx(1.02 * 0.99 - 1)
    assert np.isnan(r[3, 0])                              # no price


def test_member_mean_uses_members_only():
    r = np.array([[0.01, 0.03, 0.5], [np.nan, 0.02, 0.5]])
    uni = np.array([[True, True, False], [True, True, False]])
    m = member_mean(r, uni)
    assert m[0] == pytest.approx(0.02)
    assert m[1] == pytest.approx(0.02)


def test_ols_slope_and_min_count():
    x = np.arange(10, dtype=float)
    y = np.stack([2 * x + 1, -0.5 * x, np.where(x < 5, x, np.nan)], axis=1)
    b = ols_slope(x, y, 6)
    assert b[0] == pytest.approx(2.0)
    assert b[1] == pytest.approx(-0.5)
    assert np.isnan(b[2])                                 # only 5 valid < 6
    assert np.isnan(ols_slope(np.ones(10), y, 2)).all()   # no variance in x


def test_decision_and_release_rows():
    nes = np.array([np.nan, 7, 6, 5, 4, 3, 2, 1, 20, 19, 5])
    dec = decision_rows(nes)
    rel = release_rows(nes)
    assert list(np.flatnonzero(dec)) == [3, 10]
    assert list(np.flatnonzero(rel)) == [8]               # previous session had 1


def test_nowcast_constant_flow_is_zero_and_warmup():
    c = np.cumsum(np.full(500, 7.0))
    nc = nowcast_series(c)
    # g valid from row 272; trend window g[t-126..t-21] all valid from t = 398
    assert np.isnan(nc[:398]).all()
    assert nc[398] == pytest.approx(0.0)
    assert np.allclose(nc[398:], 0.0)


def test_nowcast_known_value():
    flow = np.full(700, 1.0)
    flow[600:] = 2.0                                      # deposits double from row 600
    c = np.cumsum(flow)
    nc = nowcast_series(c)
    # at t = 619: last 20 deposits all 2, year-ago 1 -> g = log 2; g in t-126..t-21 (493..598) all 0
    assert nc[619] == pytest.approx(np.log(2.0))
    # a missing input makes it NaN
    c2 = c.copy()
    c2[619 - 272] = np.nan
    assert np.isnan(nowcast_series(c2)[619])


def test_stock_features_alignment():
    rng = np.random.default_rng(0)
    T, N = 400, 3
    m = rng.normal(0, 0.01, T)
    dgs2 = np.cumsum(rng.normal(0, 0.05, T)) + 2.0
    dchg = np.full(T, np.nan)
    dchg[1:] = np.diff(dgs2)
    r = np.zeros((T, N))
    r[:, 0] = 1.5 * m                                     # beta 1.5
    r[:-1, 1] = 3.0 * dchg[1:]                            # r[s] = 3 * change dated s (series row s+1)
    r[:, 2] = np.nan
    dec = np.zeros(T, dtype=bool)
    dec[[100, 350, 399]] = True
    rel = np.zeros(T, dtype=bool)
    rel[np.arange(5, 400, 15)] = True
    rel_r = np.flatnonzero(rel)
    r[rel_r, 2] = -2.0 * m[rel_r]                         # stock 2 only moves on release sessions
    beta, payday, rate = stock_features(r, m, dgs2, dec, rel)
    assert np.isnan(beta[100]).all() and np.isnan(rate[100]).all()   # < 189 sessions
    assert beta[350, 0] == pytest.approx(1.5)
    assert rate[350, 1] == pytest.approx(3.0)
    assert np.isnan(beta[350, 2])                         # too few valid daily returns
    assert payday[350, 2] == pytest.approx(-2.0)
    assert payday[350, 0] == pytest.approx(1.5)
    assert np.isnan(payday[349]).all()                    # non-decision row
    # only rows <= d used: changing the future leaves row 350 unchanged
    r2 = r.copy()
    r2[351:] = 9.0
    b2, p2, q2 = stock_features(r2, m, dgs2, dec, rel)
    assert np.allclose(b2[350], beta[350], equal_nan=True)
    assert np.allclose(q2[350], rate[350], equal_nan=True)
    assert np.allclose(p2[350], payday[350], equal_nan=True)


def test_first_fit_gate():
    T = 30 * 21
    dec = np.zeros(T, dtype=bool)
    dec[np.arange(10, T, 21)] = True
    complete = np.ones(T, dtype=bool)
    score = np.ones((T, 4))
    out = first_fit_gate(score, dec, complete, 5)
    d = np.flatnonzero(dec)
    assert np.isnan(out[d[23]]).all()                     # only 23 earlier realized dates
    assert np.isfinite(out[d[24]]).all()                  # 24 realized decision dates before it
    complete[d[:3]] = False
    out2 = first_fit_gate(score, dec, complete, 5)
    assert np.isnan(out2[d[24]]).all() and np.isfinite(out2[d[27]]).all()


def test_book_hold_and_close():
    T, N = 40, 200
    rng = np.random.default_rng(1)
    uni = np.ones((T, N), dtype=bool)
    dec = np.zeros(T, dtype=bool)
    dec[[5, 26]] = True
    score = np.where(dec[:, None], rng.normal(size=(T, N)), np.nan)
    w = make_book(score, uni, dec, 0.2, 5)
    assert np.isnan(w[:5]).all()
    assert (w[5] > 0).sum() == 40 and (w[5] < 0).sum() == 40
    assert np.abs(w[5]).sum() == pytest.approx(1.0)
    assert w[5].sum() == pytest.approx(0.0)
    assert np.isnan(w[6:10]).all()                        # held
    assert (w[10] == 0).all()                             # closed at the open of t+6
    assert np.isnan(w[11:26]).all()
    w1 = make_book(score, uni, dec, 0.1, 5)
    assert (w1[5] > 0).sum() == 20                        # top parameter changes the book
    # fewer than 100 scored members -> flat
    sparse = score.copy()
    sparse[5, 99:] = np.nan
    w3 = make_book(sparse, uni, dec, 0.2, 5)
    assert (w3[5] == 0).all()
    # the top scores are long, bottom short
    order = np.argsort(score[5])
    assert (w[5, order[-40:]] > 0).all() and (w[5, order[:40]] < 0).all()
