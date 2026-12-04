import numpy as np
import pytest

from lab.framework.data import DataView
from strategy import (PARAMS, BTC, build_book, compute_features, entry_events, leg_members, monday_rows,
                      rolling_count, scored_universe, sleeve_vector, target_weights)


def make_view(rets, dv, listed, universe="all"):
    """rets / dv / listed: (T, N) arrays; column 0 is the BTC perp. Day 0 of the epoch is a Thursday."""
    T, N = rets.shape
    names = (BTC,) + tuple("C%02dUSDT.P" % j for j in range(1, N))
    ret_oc = np.where(listed, rets, 0.0)
    close = np.where(listed, np.cumprod(1.0 + ret_oc, axis=0), np.nan)
    if universe == "all":
        uni = listed.copy()
    else:
        uni = universe
    return DataView(
        dates=np.arange(T).astype("datetime64[D]"),
        instruments=names,
        asset_class=tuple("crypto_perp" for _ in names),
        ret_co=np.zeros((T, N)),
        ret_oc=ret_oc,
        tradable=listed.copy(),
        listed=listed.copy(),
        delisting=np.zeros((T, N), dtype=bool),
        close=close,
        dollar_volume=np.where(listed, dv, np.nan),
        universe=uni,
        extras={},
        series={},
        cash_ret=np.zeros(T),
    )


def base_market(T=400):
    rng = np.random.default_rng(1)
    rb = rng.normal(0, 0.03, T)
    a = 2.0 * rb                                     # coin A: exactly 2 x BTC
    c = 0.5 * rb + rng.normal(0, 0.02, T)            # coin C: noisy
    b = rng.normal(0, 0.04, T)                       # coin B: listed late
    rets = np.stack([rb, a, b, c], axis=1)
    listed = np.ones((T, 4), dtype=bool)
    listed[:50, 2] = False
    dv = np.full((T, 4), 1e6)
    dv[300:, 2] = 2e6
    return rets, dv, listed


def test_rolling_count():
    ok = np.array([1, 1, 0, 1, 1, 1], dtype=bool)
    assert list(rolling_count(ok, 3)) == [0, 0, 2, 2, 2, 3]
    assert list(rolling_count(ok[:2], 3)) == [0, 0]        # shorter than the window


def test_mondays():
    dates = np.arange(30).astype("datetime64[D]")             # day 0 = Thursday
    assert list(monday_rows(dates)) == [4, 11, 18, 25]


def test_universe_required_and_btc_not_scored():
    rets, dv, listed = base_market(120)
    with pytest.raises(ValueError):
        target_weights(make_view(rets, dv, listed, universe=None), PARAMS)
    uni_s = scored_universe(make_view(rets, dv, listed))
    assert not uni_s[:, 0].any() and uni_s[:, 1].all()


def test_features_known_values():
    rets, dv, listed = base_market(400)
    v = make_view(rets, dv, listed)
    feats, scored = compute_features(v, scored_universe(v))
    # 90 complete return bars: row 0 has no return, so the first scored row is 90
    assert not scored[89, 1] and scored[90, 1]
    assert not scored[:, 0].any()                             # BTC never scored
    # coin A = 2 x BTC: beta 2, residuals 0
    assert feats["beta_90"][200, 1] == pytest.approx(2.0)
    assert feats["tail_max"][200, 1] == pytest.approx(0.0, abs=1e-12)
    assert feats["tail_min"][200, 1] == pytest.approx(0.0, abs=1e-12)
    assert feats["liq"][200, 1] == pytest.approx(np.log(1e6))
    assert feats["vol_surge"][200, 1] == pytest.approx(0.0, abs=1e-12)
    assert feats["age"][200, 1] == pytest.approx(np.log(201))
    assert feats["age"][399, 1] == pytest.approx(np.log(365))  # capped
    # late listing at row 50: bars from 50, first complete 90-return window ends at row 140
    assert not scored[139, 2] and scored[140, 2]
    assert feats["age"][140, 2] == pytest.approx(np.log(91))
    # coin C: beta by OLS, tails of the BTC residual over the last 60 days
    t = 250
    x, y = rets[t - 89:t + 1, 0], rets[t - 89:t + 1, 3]
    beta = np.polyfit(x, y, 1)[0]
    res = np.sort(rets[t - 59:t + 1, 3] - beta * rets[t - 59:t + 1, 0])
    assert feats["beta_90"][t, 3] == pytest.approx(beta)
    assert feats["tail_max"][t, 3] == pytest.approx(res[-5:].mean())
    assert feats["tail_min"][t, 3] == pytest.approx(res[:5].mean())
    # volume step on coin B at row 300: at row 310, 11 rows of 2e6
    assert feats["liq"][310, 2] == pytest.approx(np.log(1e6))
    assert feats["vol_surge"][310, 2] == pytest.approx(np.log((41 / 30) / (101 / 90)))
    # point-in-time: truncation does not change earlier rows
    v2 = make_view(rets[:260], dv[:260], listed[:260])
    f2, s2 = compute_features(v2, scored_universe(v2))
    for name in feats:
        np.testing.assert_array_equal(f2[name], feats[name][:260])


def test_missing_bar_unscores():
    rets, dv, listed = base_market(300)
    listed[150, 3] = False
    v = make_view(rets, dv, listed)
    _, scored = compute_features(v, scored_universe(v))
    # missing bar at 150 removes returns 150 and 151 -> scored again from 151 + 90 = 241
    assert scored[149, 3] and not scored[150, 3] and not scored[240, 3] and scored[241, 3]


def test_legs_and_beta_balance():
    n = 12
    score = np.arange(n, dtype=float)
    beta = np.ones(n)
    scored = np.ones(n, dtype=bool)
    longs, shorts = leg_members(score, beta, scored, 0.2)      # floor(0.2 * 12) = 2
    assert sorted(longs) == [10, 11] and sorted(shorts) == [0, 1]
    longs3, _ = leg_members(score, beta, scored, 0.3)          # floor(3.6) = 3
    assert len(longs3) == 3
    scored9 = scored.copy()
    scored9[:3] = False
    assert leg_members(score, beta, scored9, 0.2) is None      # 9 < 10 names -> cash
    beta2 = np.ones(n)
    beta2[[10, 11]] = 2.0
    beta2[[0, 1]] = 0.1                                         # floored at 0.3
    w = sleeve_vector(np.array([10, 11]), np.array([0, 1]), beta2, n) * 8
    a, b = w[[10, 11]].sum(), -w[[0, 1]].sum()
    assert a + b == pytest.approx(1.0)
    assert a * 2.0 == pytest.approx(b * 0.3)


def test_book_sleeves():
    T, n = 90, 12
    dates = np.arange(T).astype("datetime64[D]")
    score = np.tile(np.arange(n, dtype=float), (T, 1))
    beta = np.ones((T, n))
    scored = np.zeros((T, n), dtype=bool)
    scored[4] = True                                            # only the first Monday is scored
    uni = np.ones((T, n), dtype=bool)
    W = build_book(score, beta, scored, uni, dates, 0.2)
    assert W[3].sum() == 0 and W[4, 11] == pytest.approx(0.25 / 8) and W[4, 0] == pytest.approx(-0.25 / 8)
    assert W[59, 11] == pytest.approx(0.25 / 8) and np.all(W[60] == 0)   # held 56 days
    # leaving the universe: cash until the sleeve ends, even if it comes back
    uni2 = uni.copy()
    uni2[20, 11] = False
    W2 = build_book(score, beta, scored, uni2, dates, 0.2)
    assert W2[19, 11] > 0 and np.all(W2[20:, 11] == 0) and W2[30, 10] > 0
    # all Mondays scored: 8 overlapping sleeves, gross <= 1
    W3 = build_book(score, beta, np.ones((T, n), dtype=bool), uni, dates, 0.2)
    gross = np.abs(W3).sum(axis=1)
    assert gross.max() <= 1.0 + 1e-12
    assert gross[60] == pytest.approx(1.0)
    assert gross[4] == pytest.approx(1.0 / 8)
    # leg_frac changes the book
    W4 = build_book(score, beta, np.ones((T, n), dtype=bool), uni, dates, 0.3)
    assert not np.allclose(W3, W4)


def test_entry_events():
    T, n = 20, 12
    dates = np.arange(T).astype("datetime64[D]")
    score = np.tile(np.arange(n, dtype=float), (T, 1))
    score[11] = score[11][::-1]                                 # legs swap at the second Monday
    beta = np.ones((T, n))
    scored = np.ones((T, n), dtype=bool)
    uni = np.ones((T, n), dtype=bool)
    mask, side = entry_events(score, beta, scored, uni, uni, dates, 0.2)
    assert sorted(np.nonzero(mask[4])[0]) == [0, 1, 10, 11]
    assert side[4, 11] == 1 and side[4, 0] == -1
    assert side[11, 0] == 1 and side[11, 11] == -1 and mask[11].sum() == 4
    assert mask[18].sum() == 4                                  # swapped back
    assert mask.sum() == 12
