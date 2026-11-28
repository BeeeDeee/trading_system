import numpy as np
import pytest

from strategy import (PARAMS, target_weights, credit_shock, window_sums, rolling_vol_beta,
                      anchored_mcap, leverage, coverage, leg_members, leg_sizes, hold_and_exit,
                      market_return, decision_rows)


def test_params_match_card():
    assert PARAMS == {"n_estimators": 100, "shock_z": 1.0}


def test_window_sums_short_view_and_full_window():
    x = np.arange(10, dtype=float)[:, None] * np.ones((1, 2))
    D = np.array([0, 2, 9])
    s = window_sums(x, D, 3)
    # row 0: 0; row 2: 0+1+2; row 9: 7+8+9
    assert np.allclose(s[:, 0], [0, 3, 24])
    # window longer than the view (G0 cuts can be short)
    s = window_sums(x, D, 500)
    assert np.allclose(s[:, 1], [0, 3, 45])


def test_market_return_members_only():
    r = np.array([[0.01, 0.03, np.nan], [0.02, np.nan, 0.5]])
    uni = np.array([[True, True, True], [True, True, False]])
    m = market_return(r, uni)
    assert np.allclose(m, [0.02, 0.02])
    assert np.isnan(market_return(r, np.zeros_like(uni)))[0]


def test_credit_shock_needs_104_weekly_rows_and_residualizes():
    rng = np.random.default_rng(1)
    T = 5 * 140
    m = rng.normal(0, 0.01, T)
    D = np.arange(10, T, 5)
    # spread whose 5-row change is exactly -2 x the 5-row compounded market return + noise
    cs = np.zeros(T)
    shock_true = rng.normal(0, 1, len(D))
    for k, t in enumerate(D):
        M = np.prod(1 + m[t - 5:t]) - 1
        cs[t] = cs[t - 5] + (-2.0 * M + 0.1 * shock_true[k])
        cs[t - 4:t] = cs[t - 5]
    s = credit_shock(cs, m, D)
    assert np.all(np.isnan(s[:103]))
    assert np.isfinite(s[103])
    # once fitted, the shock is the noise scaled (high correlation with the true innovation)
    ok = np.isfinite(s)
    assert np.corrcoef(s[ok], shock_true[ok])[0, 1] > 0.9


def test_credit_shock_point_in_time():
    rng = np.random.default_rng(2)
    T = 1500
    m = rng.normal(0, 0.01, T)
    cs = np.cumsum(rng.normal(0, 0.02, T))
    D = np.arange(3, T, 5)
    full = credit_shock(cs, m, D)
    cut = 1000
    Dc = D[D <= cut]
    part = credit_shock(cs[:cut + 1], m[:cut + 1], Dc)
    assert np.allclose(full[:len(Dc)], part, equal_nan=True)


def test_vol_beta_min_200_and_values():
    rng = np.random.default_rng(3)
    T = 300
    m = rng.normal(0, 0.01, T)
    r = np.column_stack([2.0 * m, m + rng.normal(0, 0.01, T), m])
    r[:150, 2] = np.nan           # third stock: only 150 valid rows -> missing
    D = np.array([150, 260, 299])
    vol, beta = rolling_vol_beta(r, m, D)
    assert np.isnan(vol[0]).all()          # 151 rows < 200
    assert np.isclose(beta[2, 0], 2.0)
    w = r[299 - 251:300, 0]
    assert np.isclose(vol[2, 0], np.std(w, ddof=1))
    assert np.isnan(vol[2, 2]) and np.isnan(beta[2, 2])


def test_anchored_mcap_grows_by_total_return_since_filing():
    tri = np.array([[1.0], [1.1], [1.21], [1.331], [1.4641]])
    mc = np.array([[np.nan], [np.nan], [100.0], [100.0], [100.0]])   # visible from row 2: filed on row 1
    out = anchored_mcap(mc, tri, np.array([1, 2, 4]))
    assert np.isnan(out[0, 0])
    assert np.isclose(out[1, 0], 100.0 * 1.21 / 1.1)
    assert np.isclose(out[2, 0], 100.0 * 1.4641 / 1.1)
    # a new filing re-anchors
    mc2 = np.array([[50.0], [50.0], [50.0], [80.0], [80.0]])
    out2 = anchored_mcap(mc2, tri, np.array([2, 4]))
    assert np.isclose(out2[0, 0], 50.0 * 1.21 / 1.0)
    assert np.isclose(out2[1, 0], 80.0 * 1.4641 / 1.21)


def test_leverage_and_coverage_rules():
    debt = np.array([10.0, 0.0, 10.0, np.nan, 0.0, 10.0])
    mcap = np.array([30.0, 50.0, 0.0, 10.0, 10.0, 10.0])
    lev = leverage(debt, mcap)
    assert np.isclose(lev[0], 0.25) and lev[1] == 0.0
    assert np.isnan(lev[2]) and np.isnan(lev[3])

    ebit = np.array([100.0, 5.0, 5.0, 5.0, -50.0, 5.0, 5.0])
    intexp = np.array([1.0, np.nan, 0.0, -1.0, 1.0, np.nan, 2.0])
    d = np.array([10.0, 0.0, 0.0, 0.0, 10.0, 10.0, np.nan])
    cov = coverage(ebit, intexp, d)
    assert cov[0] == 50.0                  # clipped high
    assert cov[1] == 50.0 and cov[2] == 50.0 and cov[3] == 50.0   # no debt, no interest
    assert cov[4] == -10.0                 # clipped low
    assert np.isnan(cov[5])                # debt > 0, intexp missing
    assert np.isnan(cov[6])                # debt missing
    assert np.isclose(coverage(np.array([6.0]), np.array([2.0]), np.array([0.0]))[0], 3.0)


def test_leg_members_fifths_and_minimum():
    s = np.arange(120, dtype=float)
    mem = np.ones(120, dtype=bool)
    lg, sh = leg_members(s, mem)
    assert sorted(lg) == list(range(96, 120)) and sorted(sh) == list(range(24))
    mem[:30] = False                       # 90 scored members -> flat
    lg, sh = leg_members(s, mem)
    assert len(lg) == 0 and len(sh) == 0
    s2 = s.copy()
    s2[:5] = np.nan                        # non-scored names are skipped
    lg, sh = leg_members(s2, np.ones(120, dtype=bool))
    assert len(lg) == 23 and min(sh) == 5


def test_leg_sizes_beta_balance_and_clip():
    beta = np.array([1.5, 1.5, 0.5, 0.5, np.nan])
    gl, gs = leg_sizes(beta, np.array([0, 1]), np.array([2, 3]))
    assert np.isclose(gl, 0.3) and np.isclose(gs, 0.7)   # 0.25/0.75 clipped
    beta = np.array([1.2, 1.2, 0.8, 0.8, np.nan])
    gl, gs = leg_sizes(beta, np.array([0, 1]), np.array([2, 3]))
    assert np.isclose(gl, 0.4) and np.isclose(gs, 0.6)
    assert np.isclose(gl * 1.2 - gs * 0.8, 0.0)
    assert leg_sizes(beta, np.array([0, 4]), np.array([2, 3])) == (0.5, 0.5)
    assert leg_sizes(np.array([-1.0, -1.0]), np.array([0]), np.array([1])) == (0.5, 0.5)


def test_hold_and_exit_closes_leavers():
    T, N = 8, 3
    uni = np.ones((T, N), dtype=bool)
    uni[3:, 1] = False                     # stock 1 leaves the universe on row 3
    D = np.array([1, 6])
    book = np.array([[0.5, -0.5, 0.0], [0.0, 0.0, 0.0]])
    W = hold_and_exit(book, D, uni)
    assert np.isnan(W[0]).all()
    assert np.allclose(W[1], [0.5, -0.5, 0.0])
    assert np.isnan(W[2]).all()
    assert W[3, 1] == 0.0 and np.isnan(W[3, 0]) and np.isnan(W[3, 2])
    assert np.allclose(W[6], 0.0)          # non-shock decision row: flat
    assert np.isnan(W[7]).all()


# ----------------------------------------------------------------------------------------------
# integration on a hand-made 150-stock market (the lab try market has < 100 members, so the
# card's minimum of 100 scored names keeps it flat there)

from lab.framework.data import DataView, synthetic
from strategy import build_features, decision_rows


def make_view(T=2000, N=150, seed=0):
    rng = np.random.default_rng(seed)
    dates = synthetic().dates[:T]
    mkt = rng.normal(0, 0.01, T)
    beta = rng.uniform(0.5, 1.5, N)
    ret = mkt[:, None] * beta[None, :] + rng.normal(0, 0.015, (T, N))
    ret_co = ret * 0.3
    ret_oc = (1 + ret) / (1 + ret_co) - 1
    listed = np.ones((T, N), dtype=bool)
    # late listing: stock 149 lists on row 1200
    listed[:1200, 149] = False
    ret_co[:1200, 149] = 0.0
    ret_oc[:1200, 149] = 0.0
    close = 10 * np.cumprod(1 + ret, axis=0)
    close[:1200, 149] = np.nan
    uni = listed.copy()
    uni[:1300, 149] = False
    deposits = np.zeros((T, N), dtype=np.float32)
    deposits[:, :5] = 1000.0                       # five banks: never scored or held
    debt = np.repeat(rng.uniform(0, 100, (1, N)), T, 0).astype(np.float32)
    debt[:, 10] = np.nan                           # missing debt: never scored
    ex = {
        "sf1_arq_debt": debt,
        "sf1_arq_marketcap": np.repeat(rng.uniform(50, 500, (1, N)), T, 0).astype(np.float32),
        "sf1_art_ebit": np.repeat(rng.uniform(-5, 50, (1, N)), T, 0).astype(np.float32),
        "sf1_art_intexp": np.repeat(rng.uniform(0.5, 5, (1, N)), T, 0).astype(np.float32),
        "sf1_arq_deposits": deposits,
    }
    aaa = 5 + np.cumsum(rng.normal(0, 0.02, T))
    baa = aaa + 1 + np.cumsum(rng.normal(0, 0.02, T))
    series = {"fred_moody_yields_1d.DAAA": aaa, "fred_moody_yields_1d.DBAA": baa}
    return DataView(dates=dates, instruments=tuple(f"S{i:03d}" for i in range(N)),
                    asset_class=tuple(["us_equity"] * N), ret_co=ret_co, ret_oc=ret_oc,
                    tradable=listed.copy(), listed=listed, delisting=np.zeros((T, N), dtype=bool),
                    close=close, dollar_volume=np.ones((T, N)), universe=uni,
                    extras=ex, series=series, cash_ret=None)


def truncate(v, n):
    return DataView(dates=v.dates[:n], instruments=v.instruments, asset_class=v.asset_class,
                    ret_co=v.ret_co[:n], ret_oc=v.ret_oc[:n], tradable=v.tradable[:n],
                    listed=v.listed[:n], delisting=v.delisting[:n], close=v.close[:n],
                    dollar_volume=v.dollar_volume[:n], universe=v.universe[:n],
                    extras={k: x[:n] for k, x in v.extras.items()},
                    series={k: x[:n] for k, x in v.series.items()}, cash_ret=None)


@pytest.fixture(scope="module")
def view():
    return make_view()


@pytest.fixture(scope="module")
def primary(view):
    return target_weights(view, PARAMS)


def _shock_rows(view, z):
    D, shock, uni, beta, X = build_features(view)
    return set(int(t) for t, s in zip(D, shock) if np.isfinite(s) and abs(s) >= z)


def test_book_structure(view, primary):
    W = primary
    D = decision_rows(view.dates)
    isdec = np.zeros(len(W), dtype=bool)
    isdec[D] = True
    # decision rows always carry a full row (zeros = flat), other rows only NaN or exits (0)
    assert np.isfinite(W[D]).all()
    off = W[~isdec]
    assert np.all(np.isnan(off) | (off == 0))
    gross = np.abs(W[D]).sum(axis=1)
    assert gross.max() <= 1.0
    active = gross > 0
    assert active.sum() > 20
    assert np.allclose(gross[active], 1.0, atol=1e-9)
    # long and short legs of equal size (n // 5 names), sizes within [0.3, 0.7]
    for row in W[D][active]:
        lg, sh = row > 0, row < 0
        assert lg.sum() == sh.sum() > 0
        assert 0.3 - 1e-9 <= row[lg].sum() <= 0.7 + 1e-9
    # books only on shock weeks
    shock_rows = _shock_rows(view, PARAMS["shock_z"])
    for t in np.asarray(D)[active]:
        assert int(t) in shock_rows
    # banks, missing-debt and not-yet-member stocks never held
    assert np.all(np.nan_to_num(W[:, :5]) == 0)
    assert np.all(np.nan_to_num(W[:, 10]) == 0)
    assert np.all(np.nan_to_num(W[:1300, 149]) == 0)


def test_no_book_before_shock_and_model_warmup(view, primary):
    D, shock, uni, beta, X = build_features(view)
    first_shock = int(D[np.flatnonzero(np.isfinite(shock))[0]])
    held = np.flatnonzero(np.abs(np.nan_to_num(primary)).sum(axis=1) > 0)
    assert held[0] > first_shock
    # shock needs 104 weekly rows: none before about two years of decision rows
    assert np.flatnonzero(np.isfinite(shock))[0] >= 103


def test_point_in_time_truncation(view, primary):
    cut = 1500
    Wc = target_weights(truncate(view, cut + 1), PARAMS)
    assert np.allclose(Wc, primary[:cut + 1], equal_nan=True)


def test_shock_z_changes_the_book(view, primary):
    W2 = target_weights(view, {"n_estimators": 100, "shock_z": 1.25})
    a1 = np.abs(np.nan_to_num(primary)).sum(axis=1) > 0
    a2 = np.abs(np.nan_to_num(W2)).sum(axis=1) > 0
    assert a2.sum() < a1.sum()
    assert np.all(a1[a2])                 # higher threshold: a subset of the shock weeks


def test_n_estimators_changes_the_score(view, primary):
    W2 = target_weights(view, {"n_estimators": 50, "shock_z": 1.0})
    assert not np.allclose(np.nan_to_num(W2), np.nan_to_num(primary))


def test_decision_rows_first_day_of_week():
    from lab.framework.data import synthetic
    v = synthetic()
    D = decision_rows(v.dates)
    wk = (v.dates.astype("datetime64[D]").astype(np.int64) - 4) // 7   # weeks starting Monday
    first = np.flatnonzero(np.r_[True, wk[1:] != wk[:-1]])
    assert np.array_equal(D, first)
