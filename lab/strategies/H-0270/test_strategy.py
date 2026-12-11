import numpy as np
import pytest

from strategy import (PARAMS, active_rows, betas, book, calendar_flags, eligibility, gbm_params, leg_sizes,
                      market_return, shock_state, target_weights)

D2020 = 18262  # days since 1970-01-01 of 2020-01-01


def _sessions(first, last, holidays=()):
    d = np.arange(first, last + 1)
    wd = (d + 3) % 7
    keep = (wd < 5) & ~np.isin(d, np.asarray(holidays, dtype=np.int64))
    return d[keep].astype("datetime64[D]")


def test_weekly_is_friday_and_thursday_before_good_friday():
    apr1 = D2020 + 91                      # 2020-04-01, a Wednesday
    good_friday = apr1 + 9                 # 2020-04-10
    dates = _sessions(apr1, apr1 + 20, holidays=[good_friday])
    weekly, _ = calendar_flags(dates)
    dn = dates.astype(np.int64)
    flagged = set(dn[weekly].tolist())
    assert apr1 + 2 in flagged             # Fri 04-03
    assert apr1 + 8 in flagged             # Thu 04-09, Good Friday next day
    assert apr1 + 1 not in flagged         # Thu 04-02
    assert apr1 + 16 in flagged            # Fri 04-17
    assert apr1 + 15 not in flagged        # Thu 04-16
    assert len(flagged) == 3


def test_weekly_thursday_before_july3_observed_holiday():
    jul1 = D2020 + 182                     # 2020-07-01 (Wed); 07-04 is a Saturday, 07-03 closed
    dates = _sessions(jul1, jul1 + 9, holidays=[jul1 + 2])
    weekly, _ = calendar_flags(dates)
    dn = dates.astype(np.int64)
    assert set(dn[weekly].tolist()) == {jul1 + 1, jul1 + 9}   # Thu 07-02, Fri 07-10


def test_yearend_december_and_first_ten_january_sessions():
    dec1 = D2020 + 335                     # 2020-12-01
    jan1 = D2020 + 366                     # 2021-01-01, holiday; MLK 2021-01-18
    dates = _sessions(dec1 - 5, jan1 + 30, holidays=[D2020 + 359, jan1, jan1 + 17])
    _, yearend = calendar_flags(dates)
    dn = dates.astype(np.int64)
    assert not yearend[dn == dec1 - 1].any()                  # 2020-11-30
    assert yearend[(dn >= dec1) & (dn < jan1)].all()
    jan = dn[dn > jan1]
    jan_flags = yearend[dn > jan1]
    assert jan_flags[:10].all() and not jan_flags[10:].any()
    assert jan[9] == jan1 + 14                                 # 10th session = 2021-01-15
    assert jan[10] == jan1 + 18                                # 11th session = 2021-01-19


def _reference_shock(s, t):
    chg = np.full(s.shape, np.nan)
    chg[5:] = s[5:] - s[:-5]
    w = chg[max(0, t - 251):t + 1]
    w = w[np.isfinite(w)]
    if w.size < 200:
        return np.nan, np.nan
    sd = np.std(w, ddof=1)
    sw = s[max(0, t - 251):t + 1]
    med = np.median(sw[np.isfinite(sw)])
    return chg[t] / sd, (s[t] - med) / sd


def test_shock_state_matches_bruteforce_and_needs_200_changes():
    rng = np.random.default_rng(1)
    T = 600
    aa = 1.0 + np.cumsum(rng.normal(0, 0.01, T))
    a2 = aa + 0.3 + np.cumsum(rng.normal(0, 0.02, T))
    sz, lz = shock_state(a2, aa)
    s = a2 - aa
    assert np.isnan(sz[203]) and np.isfinite(sz[204])         # first change at row 5: 200 changes at row 204
    for t in (204, 251, 300, 599):
        rz, rl = _reference_shock(s, t)
        assert sz[t] == pytest.approx(rz, rel=1e-9)
        assert lz[t] == pytest.approx(rl, rel=1e-9)


def test_shock_state_point_in_time_and_nan_gaps():
    rng = np.random.default_rng(2)
    T = 500
    aa = 1.0 + np.cumsum(rng.normal(0, 0.01, T))
    a2 = aa + 0.3 + np.cumsum(rng.normal(0, 0.02, T))
    a2[300:310] = np.nan
    sz, lz = shock_state(a2, aa)
    assert np.isnan(sz[300:315]).all()                        # s or s_(t-5) missing
    a2b = a2.copy()
    a2b[400:] += 5.0
    sz2, lz2 = shock_state(a2b, aa)
    np.testing.assert_array_equal(sz[:400], sz2[:400])
    np.testing.assert_array_equal(lz[:400], lz2[:400])
    rz, rl = _reference_shock(a2 - aa, 350)
    assert sz[350] == pytest.approx(rz, rel=1e-9)


def test_eligibility_rules():
    T, N = 260, 6
    dates = (np.arange(T) * 2).astype("datetime64[D]")        # two calendar days per row
    uni = np.ones((T, N), dtype=bool)
    uni[220:, 4] = False
    debtc = np.full((T, N), 10.0, dtype=np.float32)
    debt = np.full((T, N), 50.0, dtype=np.float32)
    cash = np.full((T, N), 5.0, dtype=np.float32)
    assets = np.full((T, N), 100.0, dtype=np.float32)
    deposits = np.zeros((T, N), dtype=np.float32)
    for c in (0, 1, 2, 4, 5):
        assets[150:, c] = 110.0                                 # a new filing at row 150
    deposits[:, 1] = 7.0                                        # a bank
    assets[:, 2] = np.nan                                       # missing field
    r = np.full((T, N), 0.001)
    r[0] = np.nan
    r[:120, 5] = np.nan                                         # short history: first return at row 120
    elig = eligibility(dates, uni, [debtc, debt, cash, assets, deposits], r)
    assert not elig[199, 0] and elig[200, 0] and elig[259, 0]   # 200 valid returns from row 200
    assert not elig[:, 1].any()
    assert not elig[:, 2].any()
    assert elig[200, 3] and not elig[201, 3]                    # no filing since row 0: 402 days at row 201
    assert elig[219, 4] and not elig[220, 4]                    # leaves the universe
    assert not elig[:, 5].any()                                 # 140 returns by row 259
    neg = assets.copy()
    neg[:, 0] = -1.0
    assert not eligibility(dates, uni, [debtc, debt, cash, neg, deposits], r)[:, 0].any()


def test_betas_and_leg_sizes():
    rng = np.random.default_rng(3)
    T = 300
    f = rng.normal(0, 0.01, T)
    r = np.stack([1.0 * f, 2.0 * f, 0.5 * f], axis=1)
    r[:10, 2] = np.nan
    b = betas(r, f, 299, np.array([0, 1, 2]))
    np.testing.assert_allclose(b, [1.0, 2.0, 0.5], rtol=1e-9)
    wl, ws = leg_sizes(np.array([1.2, np.nan, 1.2]), np.array([0.8]))
    assert wl == pytest.approx(0.4) and ws == pytest.approx(0.6)
    assert leg_sizes(np.array([-0.1]), np.array([1.0])) == (0.5, 0.5)
    assert leg_sizes(np.array([np.nan]), np.array([1.0])) == (0.5, 0.5)


def test_market_return_uses_eligible_only():
    r = np.array([[0.01, 0.03, 1.0], [np.nan, 0.02, 0.04]])
    elig = np.array([[True, True, False], [True, True, True]])
    np.testing.assert_allclose(market_return(r, elig), [0.02, 0.03])


def test_book_entries_exits_and_beta_balance():
    rng = np.random.default_rng(4)
    T, N = 400, 6
    f = rng.normal(0, 0.01, T)
    bvec = np.array([1.0, 1.0, 1.0, 1.0, 3.0, 3.0])
    r = f[:, None] * bvec[None, :]
    elig = np.ones((T, N), dtype=bool)
    side = np.zeros((T, N))
    active = np.zeros(T, dtype=bool)
    for t in (300, 304, 320):
        active[t] = True
        side[t] = [1, 1, 0, 0, -1, -1]
    weekly = np.zeros(T, dtype=bool)
    weekly[[296, 300, 302, 304, 306, 312, 320, 324, 330]] = True
    w = book(side, active, r, elig, weekly)
    # market = mean(b) * f, betas long = 0.6, short = 1.8 -> w_long = 0.75, w_short = 0.25
    np.testing.assert_allclose(w[300], [0.375, 0.375, 0, 0, -0.125, -0.125], atol=1e-9)
    np.testing.assert_allclose(w[304], w[300], atol=1e-9)
    assert np.isnan(w[305]).all()                               # exit of row 300 cancelled by the entry at 304
    np.testing.assert_array_equal(w[309], np.zeros(N))          # 5 sessions after 304
    np.testing.assert_array_equal(w[325], np.zeros(N))
    for t in (296, 312, 330):                                   # weekly dates while flat: explicit cash rows
        np.testing.assert_array_equal(w[t], np.zeros(N))
    held = np.ones(T, dtype=bool)
    held[[296, 300, 304, 309, 312, 320, 325, 330]] = False
    assert np.isnan(w[held]).all()                              # incl. weekly 302, 306, 324 while a position is open
    assert np.nanmax(np.nansum(np.abs(w), axis=1)) <= 1.0 + 1e-12
    # an entry near the end has no exit row yet
    active2 = np.zeros(T, dtype=bool)
    active2[397] = True
    side2 = np.zeros((T, N))
    side2[397] = [1, 0, 0, 0, 0, -1]
    w2 = book(side2, active2, r, elig, np.zeros(T, dtype=bool))
    assert np.isfinite(w2[397]).all() and np.isnan(w2[398:]).all()


def test_active_rows_threshold_and_exclusions():
    weekly = np.array([True, True, True, True, False, True])
    yearend = np.array([False, False, True, False, False, False])
    sz = np.array([0.8, -0.6, 2.0, np.nan, 3.0, 0.8])
    n_scored = np.array([150, 150, 150, 150, 150, 99])
    a = active_rows(weekly, yearend, sz, n_scored, 0.75)
    np.testing.assert_array_equal(a, [True, False, False, False, False, False])
    b = active_rows(weekly, yearend, sz, n_scored, 0.5)
    np.testing.assert_array_equal(b, [True, True, False, False, False, False])
    c = active_rows(weekly, yearend, sz, n_scored, 1.0)
    assert not c.any()


def test_params_reach_the_model():
    assert PARAMS == {"n_estimators": 100, "shock_z": 0.75}
    p = gbm_params({"n_estimators": 50, "shock_z": 0.75})
    assert p == {"num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 500, "subsample": 0.8,
                 "n_estimators": 50}
    assert gbm_params(PARAMS)["n_estimators"] == 100
    assert callable(target_weights)
