from dataclasses import replace

import numpy as np
import pytest

from strategy import target_weights, PARAMS
from strategy import _ffill, _change, _rolling_std, _shock_z, _resid_z, _winsorize_row, _top_set, _book, _pipeline


def test_params_match_card():
    assert PARAMS == {"alpha": 10.0, "shock_z": 1.5, "top": 0.2}


def test_ffill_and_change():
    x = np.array([np.nan, 1.0, np.nan, 3.0, 4.0, np.nan, 6.0])
    f = _ffill(x)
    assert np.isnan(f[0])
    assert np.allclose(f[1:], [1, 1, 3, 4, 4, 6])
    d = _change(np.arange(10.0), 5)
    assert np.all(np.isnan(d[:5])) and np.allclose(d[5:], 5.0)
    assert np.all(np.isnan(_change(np.arange(3.0), 5)))      # view shorter than the change


def test_rolling_std_full_window_only():
    rng = np.random.default_rng(0)
    x = rng.normal(size=40)
    s = _rolling_std(x, 10)
    assert np.all(np.isnan(s[:9]))
    for t in range(9, 40):
        assert s[t] == pytest.approx(np.std(x[t - 9:t + 1], ddof=1), rel=1e-9)
    x[20] = np.nan
    s = _rolling_std(x, 10)
    assert np.all(np.isnan(s[20:30])) and np.isfinite(s[30])


def test_shock_z_matches_definition():
    rng = np.random.default_rng(1)
    x = np.cumsum(rng.normal(size=300))
    z = _shock_z(x, 252)
    d = x[5:] - x[:-5]          # d[j] is the change ending at row j+5
    t = 299
    win = d[t - 5 - 251:t - 5 + 1]
    assert z[t] == pytest.approx((x[t] - x[t - 5]) / np.std(win, ddof=1), rel=1e-9)
    assert np.all(np.isnan(z[:5 + 251]))


def test_resid_z_matches_ols():
    rng = np.random.default_rng(2)
    n = 30
    xm = rng.normal(size=80)
    y = 0.5 - 2.0 * xm + rng.normal(scale=0.3, size=80)
    z = _resid_z(y, xm, n)
    assert np.all(np.isnan(z[:n - 1]))
    for t in (n - 1, 50, 79):
        xs, ys = xm[t - n + 1:t + 1], y[t - n + 1:t + 1]
        b, a = np.polyfit(xs, ys, 1)
        res = ys - (a + b * xs)
        sd = np.sqrt((res ** 2).sum() / (n - 2))
        assert z[t] == pytest.approx(res[-1] / sd, rel=1e-7)
    # point-in-time: changing the future does not change the past
    y2 = y.copy()
    y2[60:] = 99.0
    assert np.allclose(_resid_z(y2, xm, n)[:60], z[:60], equal_nan=True)


def test_winsorize_row():
    e = np.arange(101.0)
    m = np.ones(101, bool)
    m[100] = False
    e[100] = 1e6
    w = _winsorize_row(e, m)
    lo, hi = np.percentile(e[:100], [1, 99])
    assert w[0] == pytest.approx(lo) and w[99] == pytest.approx(hi)
    assert w[100] == 1e6                       # non-member untouched


def test_top_set_and_ties():
    score = np.array([0.1, 0.9, 0.5, 0.9, np.nan, 0.3, 0.2, 0.8, 0.0, 0.4])
    has = np.isfinite(score)
    s = _top_set(has, score, 0.2)              # 9 names -> floor(1.8) = 1
    assert np.flatnonzero(s).tolist() == [1]   # tie 0.9 broken by column index
    s = _top_set(has, score, 0.3)              # floor(2.7) = 2
    assert np.flatnonzero(s).tolist() == [1, 3]
    assert _top_set(np.zeros(10, bool), score, 0.2).sum() == 0


def test_book_rules():
    N = 120
    scored = np.ones(N, bool)
    scored[:10] = False                        # 110 scored members
    score = np.linspace(0, 1, N)
    # non-shock week: core = all scored, equal weight
    w = _book(scored, score, False, 0.2)
    assert np.allclose(w[scored], 1 / 110) and np.all(w[~scored] == 0)
    assert w.sum() == pytest.approx(1.0)
    # shock week: top 20% of 110 = 22 names with the highest score
    w = _book(scored, score, True, 0.2)
    assert (w > 0).sum() == 22 and np.allclose(w[-22:], 1 / 22) and w.sum() == pytest.approx(1.0)
    # top parameter changes the book
    w3 = _book(scored, score, True, 0.3)
    assert (w3 > 0).sum() == 33
    # before the first fit (no score): core
    w = _book(scored, np.full(N, np.nan), True, 0.2)
    assert np.allclose(w[scored], 1 / 110)
    # fewer than 50 scored members: core
    small = np.zeros(N, bool)
    small[:40] = True
    w = _book(small, score, True, 0.2)
    assert np.allclose(w[small], 1 / 40) and np.all(w[~small] == 0)
    # nobody scored: flat
    assert np.all(_book(np.zeros(N, bool), score, True, 0.2) == 0)


# ----------------------------------------------------------------------------- integration
def _view():
    from lab.framework.data import synthetic
    base = synthetic()
    T, N = len(base.dates), len(base.instruments)
    rng = np.random.default_rng(7)
    listed = np.asarray(base.listed, bool)
    uni = listed.copy()
    uni[:, 0] = False                          # never a member
    uni[T // 2:, 1] = False                    # leaves the universe halfway
    # quarterly-changing balance sheets
    q = np.arange(T) // 63
    lvl = rng.uniform(0.5, 2.0, size=(q.max() + 1, N))
    assets = (1e4 * lvl[q]).astype(np.float32)
    debt = (assets * rng.uniform(0.0, 0.6, size=(1, N))).astype(np.float32)
    debtc = (assets * rng.uniform(0.0, 0.2, size=(1, N))).astype(np.float32)
    cashneq = (assets * rng.uniform(0.0, 0.3, size=(1, N))).astype(np.float32)
    deposits = np.full((T, N), np.nan, np.float32)
    deposits[:, 2:6] = assets[:, 2:6] * 0.7    # a few banks; the rest missing -> 0
    debtc[:, 6] = np.nan                       # missing debtc -> 0, still scored
    assets[:, 7] = np.nan                      # missing assets -> never scored
    extras = dict(base.extras or {})
    extras.update(sf1_arq_debt=debt, sf1_arq_debtc=debtc, sf1_arq_cashneq=cashneq,
                  sf1_arq_assets=assets, sf1_arq_deposits=deposits)
    walk = lambda s, l: l + np.cumsum(rng.normal(scale=s, size=T))
    baa = walk(0.03, 7.0)
    aaa = walk(0.02, 6.0)
    baa[:40] = np.nan                          # leading NaN
    series = dict(base.series or {})
    series.update({"fred_moody_yields_1d.DBAA": baa, "fred_moody_yields_1d.DAAA": aaa,
                   "fred_macro.T10Y3M": walk(0.05, 1.5), "fred_macro.DGS2": walk(0.05, 3.0)})
    return replace(base, universe=uni, extras=extras, series=series)


@pytest.fixture(scope="module")
def view():
    return _view()


def test_weights_contract(view):
    data = view
    w = target_weights(data, PARAMS)
    T, N = len(data.dates), len(data.instruments)
    assert w.shape == (T, N)
    dec = ~np.all(np.isnan(w), axis=1)
    assert dec.sum() > 100
    wd = w[dec]
    assert np.all(np.isfinite(wd)) and np.all(wd >= 0)
    assert np.all(wd.sum(axis=1) <= 1.0 + 1e-9)
    uni = np.asarray(data.universe, bool)
    assert np.all(wd[~uni[dec]] == 0)                     # only members held, leavers sold
    assert np.all(w[dec][:, 0] == 0) and np.all(w[dec][:, 7] == 0)   # non-member, missing assets
    assert (w[dec][:, 6] > 0).any()                       # missing debtc -> 0, still held
    wk = (data.dates.astype("datetime64[D]").astype(np.int64) + 3) // 7    # Monday-based weeks
    first = np.r_[True, wk[1:] != wk[:-1]]
    assert np.array_equal(dec, first)                     # a decision on every first session of the week
    # with fewer than 50 scored members (31 synthetic stocks) the book is always the core
    full = wd.sum(axis=1) > 0
    for row in wd[full]:
        nz = row[row > 0]
        assert np.allclose(nz, nz[0]) and row.sum() == pytest.approx(1.0)


def test_pipeline_scores_and_params(view):
    rows, scored, score, shock, uni = _pipeline(view, PARAMS)
    assert scored.shape == score.shape == (rows.size, len(view.instruments))
    assert not scored[:, 7].any() and not scored[:, 0].any()
    fitted = np.isfinite(score) & scored
    assert fitted[-50:].any()                             # the ridge scores later decision rows
    assert not fitted[:10].any()                          # no score before the first fit
    assert not (np.isfinite(score) & ~scored).any()      # non-scored names get no score
    assert 0 < shock.mean() < 1
    _, _, _, shock_lo, _ = _pipeline(view, dict(PARAMS, shock_z=1.0))
    _, _, _, shock_hi, _ = _pipeline(view, dict(PARAMS, shock_z=2.0))
    assert shock_lo.sum() > shock.sum() > shock_hi.sum()
    _, _, score_a, _, _ = _pipeline(view, dict(PARAMS, alpha=1000.0))
    both = np.isfinite(score) & np.isfinite(score_a)
    assert both.any() and not np.allclose(score[both], score_a[both])
