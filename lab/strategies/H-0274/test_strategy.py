import numpy as np
import pytest

from strategy import (
    PARAMS, target_weights, _rolling_sum, adr_valid_values, onchain_features, price_features, legs,
    cohort_book, HOLD,
)


def test_params_match_card():
    assert PARAMS == {"n_estimators": 100, "top_k": 3}


def test_rolling_sum_short_view_and_nan():
    x = np.array([[1.0], [np.nan], [3.0]])
    s, c = _rolling_sum(x, 60)            # window longer than the view must not crash
    assert np.allclose(s[:, 0], [1, 1, 4]) and np.allclose(c[:, 0], [1, 1, 2])
    s, c = _rolling_sum(x, 2)
    assert np.allclose(s[:, 0], [1, 1, 3]) and np.allclose(c[:, 0], [1, 1, 1])


def test_adr_valid_values_drops_carried_forward_rows():
    raw = np.array([[np.nan], [5.0], [5.0], [7.0], [7.0], [7.0], [6.0]])
    out = adr_valid_values(raw)[:, 0]
    assert np.isnan(out[0]) and out[1] == 5 and np.isnan(out[2]) and out[3] == 7
    assert np.isnan(out[4]) and np.isnan(out[5]) and out[6] == 6


def test_onchain_features_use_only_t_minus_1_and_hand_values():
    T = 80
    a = np.full((T, 1), 100.0)
    a[np.arange(T) % 2 == 1] = 200.0         # alternating 100 / 200
    shock, persist, c60 = onchain_features(a)
    t = 70
    # days t-7..t-1 = 63..69: odd days 63,65,67,69 -> 200, even 64,66,68 -> 100
    m7 = (4 * 200 + 3 * 100) / 7
    m60 = 150.0
    assert shock[t, 0] == pytest.approx(np.log(m7 / m60))
    assert c60[t, 0] == 60 and c60[59, 0] == 59 and c60[60, 0] == 60
    assert np.isnan(shock[0, 0])
    # median of 60 days = 150; share of t-14..t-1 above it = 7/14
    assert persist[t, 0] == pytest.approx(0.5)
    # a change of day t itself must not move the features of row t
    b = a.copy()
    b[t] = 1e9
    s2, p2, _ = onchain_features(b)
    assert s2[t, 0] == shock[t, 0] and p2[t, 0] == persist[t, 0]
    assert s2[t + 1, 0] != shock[t + 1, 0]


def test_persistence_skips_missing_days():
    T = 80
    a = np.full((T, 1), 100.0)
    a[60:, 0] = 300.0
    a[65, 0] = np.nan
    _, persist, c60 = onchain_features(a)
    t = 75   # days 61..74 in the 14-day window; day 65 missing -> 13 valid, all 300 > median 100
    assert c60[t, 0] == 59
    assert persist[t, 0] == pytest.approx(1.0)


def test_price_features_beta_and_btc():
    T, N = 120, 3
    rng = np.random.default_rng(0)
    rb = rng.normal(0, 0.02, T)
    ret_co = np.zeros((T, N))
    ret_oc = np.zeros((T, N))
    ret_oc[:, 0] = np.expm1(rb)                    # BTC
    ret_oc[:, 1] = np.expm1(2.0 * rb)              # beta 2 exactly -> residual 0
    ret_oc[:, 2] = np.expm1(rb + 0.001)
    listed = np.ones((T, N), dtype=bool)
    listed[:50, 2] = False                         # late listing
    dv = np.ones((T, N)) * 1e6
    fund = np.full((T, N), 1e-4)
    resp, att, lev, risk, hist = price_features(ret_co, ret_oc, listed, dv, fund, 0)
    assert not hist[59, 0] and hist[60, 0]         # 60 returns need 61 listed rows
    assert resp[100, 1] == pytest.approx(0.0, abs=1e-9)
    assert resp[100, 0] == pytest.approx(rb[94:101].sum())
    assert not hist[109, 2] and hist[110, 2]
    assert att[100, 0] == pytest.approx(0.0) and lev[100, 0] == pytest.approx(1e-4)
    assert risk[100, 1] == pytest.approx(2 * risk[100, 0])


def test_legs_counts_and_min_names():
    s = np.array([[5, 4, 3, 2, 1, 0, -1, -2, -3.0],
                  [5, 4, 3, 2, 1, 0, -1, -2, np.nan]])
    lg, sh = legs(s, 3)
    assert lg[0].tolist() == [True, True, True] + [False] * 6
    assert sh[0].tolist() == [False] * 6 + [True, True, True]
    assert not lg[1].any() and not sh[1].any()     # 8 < 2*3+3
    lg2, sh2 = legs(s, 2)
    assert lg2[1, :2].all() and lg2[1].sum() == 2 and sh2[1, 6:8].all() and sh2[1].sum() == 2


def test_cohort_book_holding_and_universe_exit():
    T, N = 12, 2
    lg = np.zeros((T, N), dtype=bool)
    sh = np.zeros((T, N), dtype=bool)
    lg[2, 0] = True
    sh[2, 1] = True
    lg[3, 0] = True
    mem = np.ones((T, N), dtype=bool)
    w = cohort_book(lg, sh, mem, 1)
    assert np.allclose(w[:2], 0)
    assert w[2, 0] == pytest.approx(0.1) and w[3, 0] == pytest.approx(0.2)
    assert w[6, 0] == pytest.approx(0.2) and w[7, 0] == pytest.approx(0.1) and w[8, 0] == 0
    assert w[2 + HOLD - 1, 1] == pytest.approx(-0.1) and w[2 + HOLD, 1] == 0
    mem[4, 1] = False                             # leaves at 4, back at 5: closed, not reopened
    w = cohort_book(lg, sh, mem, 1)
    assert w[3, 1] == pytest.approx(-0.1) and w[4, 1] == 0 and w[5, 1] == 0


def test_full_book_gross_at_most_one():
    rng = np.random.default_rng(1)
    T, N, k = 40, 12, 3
    s = rng.normal(size=(T, N))
    lg, sh = legs(s, k)
    w = cohort_book(lg, sh, np.ones((T, N), dtype=bool), k)
    g = np.abs(w).sum(axis=1)
    assert g.max() <= 1.0 + 1e-12
    assert np.allclose(w.sum(axis=1), 0)
    # constant ranking: the same coins sit in all five cohorts -> full gross 1 after HOLD rows
    s = np.tile(np.arange(N, dtype=float), (T, 1))
    lg, sh = legs(s, k)
    w = cohort_book(lg, sh, np.ones((T, N), dtype=bool), k)
    g = np.abs(w).sum(axis=1)
    assert g[HOLD - 2] == pytest.approx(0.8) and g[HOLD - 1:].max() <= 1.0 + 1e-12
    assert g[HOLD - 1] == pytest.approx(1.0) and w[10, N - 1] == pytest.approx(0.5 / k)
