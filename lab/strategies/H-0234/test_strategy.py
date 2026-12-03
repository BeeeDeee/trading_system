import numpy as np
import pytest

import strategy as S
from strategy import PARAMS, target_weights
from lab.framework.data import DataView

MONDAY = 12058          # a Monday, in days since the epoch


# ---------------------------------------------------------------- helpers
def _weekdays(n, start_days=MONDAY):
    """n consecutive weekday dates as datetime64[D]; start_days is a Monday (days since the epoch)."""
    out = []
    d = start_days
    while len(out) < n:
        if (d + 3) % 7 < 5:
            out.append(d)
        d += 1
    return np.array(out, dtype=np.int64).astype("M8[D]")


def _market(n_weeks, n_stocks, seed=0, noise=0.0):
    """Weekly ETF and stock returns, realised on Fridays only (other sessions return 0), so weekly and
    5-session returns are exact. Stock j = beta_j * SPY + a_j * EFA + c_j * EEM + noise."""
    rng = np.random.default_rng(seed)
    s = rng.normal(0.0, 0.02, n_weeks)
    e = 0.8 * s + rng.normal(0.0, 0.015, n_weeks)
    m = 1.1 * s + rng.normal(0.0, 0.02, n_weeks)
    beta = rng.uniform(0.5, 1.5, n_stocks)
    a = rng.normal(0.0, 0.5, n_stocks)
    c = rng.normal(0.0, 0.5, n_stocks)
    r = beta[None] * s[:, None] + a[None] * e[:, None] + c[None] * m[:, None]
    r = r + noise * rng.normal(size=r.shape)
    return s, e, m, r, beta, a, c


def make_view(n_weeks=110, n_stocks=4, seed=0, noise=0.0, late=None, nonmember=None):
    s, e, m, r, beta, a, c = _market(n_weeks, n_stocks, seed, noise)
    dates = _weekdays(5 * n_weeks)
    T = len(dates)
    N = n_stocks + 3
    names = tuple("X%03d" % j for j in range(n_stocks)) + ("SPY", "EFA", "EEM")
    weekly = np.concatenate([r, s[:, None], e[:, None], m[:, None]], axis=1)   # (n_weeks, N)
    ret_oc = np.zeros((T, N))
    ret_oc[4::5] = weekly                                                         # Fridays
    listed = np.ones((T, N), dtype=bool)
    universe = np.zeros((T, N), dtype=bool)
    universe[:, :n_stocks] = True
    if late is not None:
        col, row = late
        listed[:row, col] = False
        universe[:row, col] = False
        ret_oc[:row, col] = 0.0
    if nonmember is not None:
        universe[:, nonmember] = False
    close = np.where(listed, 10.0, np.nan)
    view = DataView(
        dates=dates, instruments=names,
        asset_class=tuple(["us_equity"] * n_stocks + ["us_etf"] * 3),
        ret_co=np.zeros((T, N)), ret_oc=ret_oc, tradable=listed.copy(), listed=listed,
        delisting=np.zeros((T, N), dtype=bool), close=close, dollar_volume=np.where(listed, 1e8, np.nan),
        universe=universe, extras={}, series={}, cash_ret=np.zeros(T))
    return view, dict(s=s, e=e, m=m, r=r, beta=beta, a=a, c=c)


def truncate(view, k):
    return DataView(
        dates=view.dates[:k], instruments=view.instruments, asset_class=view.asset_class,
        ret_co=view.ret_co[:k], ret_oc=view.ret_oc[:k], tradable=view.tradable[:k], listed=view.listed[:k],
        delisting=view.delisting[:k], close=view.close[:k], dollar_volume=view.dollar_volume[:k],
        universe=view.universe[:k], extras={}, series={}, cash_ret=view.cash_ret[:k])


def _ols(x, y):
    xc = x - x.mean()
    return float((xc * (y - y.mean())).sum() / (xc * xc).sum())


# ---------------------------------------------------------------- calendar
def test_calendar_fridays_and_week_ends():
    dates = _weekdays(12)                       # Mon..Fri, Mon..Fri, Mon, Tue
    _, wday, dec, wend = S._calendar(dates)
    assert list(wday[:5]) == [0, 1, 2, 3, 4]
    assert list(np.flatnonzero(dec)) == [4, 9]
    assert list(np.flatnonzero(wend)) == [4, 9]     # the last row (Tue) does not end its week yet
    # holiday Friday: drop row 9 -> that week's last session is the Thursday (known in hindsight), no decision
    d2 = np.delete(dates, 9)
    _, _, dec2, wend2 = S._calendar(d2)
    assert list(np.flatnonzero(dec2)) == [4]
    assert list(np.flatnonzero(wend2)) == [4, 8]
    _, _, _, wend3 = S._calendar(d2[:9])            # truncated right after that Thursday: not known yet
    assert list(np.flatnonzero(wend3)) == [4]


# ---------------------------------------------------------------- estimation
def test_slope_needs_78_weeks():
    rng = np.random.default_rng(1)
    x = rng.normal(size=104)
    y = 2.0 * x + 0.5
    assert S._slope(x, y) == pytest.approx(2.0)
    y2 = y.copy()
    y2[:27] = np.nan                                # 77 valid weeks
    assert np.isnan(S._slope(x, y2))
    y2[26] = 1.0                                    # 78 valid weeks
    assert np.isfinite(S._slope(x, y2))


def test_stock_fit_matches_lstsq_with_missing_weeks():
    rng = np.random.default_rng(2)
    W, n = 104, 5
    s = rng.normal(size=W)
    x1, x2 = rng.normal(size=W), rng.normal(size=W)
    base = np.ones(W, dtype=bool)
    base[3] = False
    R = rng.normal(size=(W, n))
    R[:10, 1] = np.nan
    R[:30, 4] = np.nan                              # 74 valid weeks -> not scored
    beta, fd, fe, ivol = S._stock_fit(R, s, x1, x2, base)
    for j in range(4):
        ok = base & np.isfinite(R[:, j])
        b = _ols(s[ok], R[ok, j])
        sres = R[ok, j] - b * s[ok]
        A = np.column_stack([np.ones(ok.sum()), x1[ok], x2[ok]])
        coef = np.linalg.lstsq(A, sres, rcond=None)[0]
        assert beta[j] == pytest.approx(b, abs=1e-10)
        assert fd[j] == pytest.approx(coef[1], abs=1e-10)
        assert fe[j] == pytest.approx(coef[2], abs=1e-10)
        assert ivol[j] == pytest.approx(np.std(sres, ddof=1), abs=1e-10)
    assert np.isnan(beta[4]) and np.isnan(fd[4]) and np.isnan(fe[4]) and np.isnan(ivol[4])


def test_features_on_known_market():
    view, k = make_view(n_weeks=110, n_stocks=4, late=(2, 5 * 40), nonmember=3)
    dec_rows, feats, beta = S.compute_features(view)
    assert len(dec_rows) == 110 and np.all(dec_rows == np.arange(4, 550, 5))
    i = 109                                          # last Friday: weekly returns of weeks 6..109
    t = dec_rows[i]
    s, e, m = k["s"][6:110], k["e"][6:110], k["m"][6:110]
    b_e, b_m = _ols(s, e), _ols(s, m)
    for j in (0, 1):
        assert feats[i, j, 0] == pytest.approx(k["a"][j], abs=1e-8)          # f1 = fd
        assert feats[i, j, 1] == pytest.approx(k["c"][j], abs=1e-8)          # f2 = fe
        exp_beta = k["beta"][j] + k["a"][j] * b_e + k["c"][j] * b_m
        assert beta[i, j] == pytest.approx(exp_beta, abs=1e-8)
        x1, x2 = e - b_e * s, m - b_m * s
        assert feats[i, j, 5] == pytest.approx(np.std(k["a"][j] * x1 + k["c"][j] * x2, ddof=1), abs=1e-8)
        f3 = k["a"][j] * (k["e"][109] - b_e * k["s"][109]) + k["c"][j] * (k["m"][109] - b_m * k["s"][109])
        assert feats[i, j, 2] == pytest.approx(f3, abs=1e-8)
        g = lambda w: np.prod(1.0 + w[105:109]) - 1.0                      # sessions t-24..t-5 = weeks 105..108
        f4 = k["a"][j] * (g(k["e"]) - b_e * g(k["s"])) + k["c"][j] * (g(k["m"]) - b_m * g(k["s"]))
        assert feats[i, j, 3] == pytest.approx(f4, abs=1e-8)
        f5 = k["r"][109, j] - beta[i, j] * k["s"][109]
        assert feats[i, j, 4] == pytest.approx(f5, abs=1e-8)
    assert np.isnan(feats[i, 2]).all()              # listed at week 40: 69 valid weeks < 78
    assert np.isnan(feats[i, 3]).all()              # not a member
    assert np.isnan(feats[i, 4:]).all()             # ETFs are never scored
    assert np.isnan(feats[:78]).all()               # fewer than 78 weekly returns before week 78
    assert np.isfinite(feats[78, 0]).all()
    assert t == 549


def test_features_point_in_time():
    view, _ = make_view(n_weeks=100, n_stocks=4, seed=3)
    d_full, f_full, b_full = S.compute_features(view)
    for k in (433, 437, 440, 452):
        d_cut, f_cut, b_cut = S.compute_features(truncate(view, k))
        n = len(d_cut)
        assert np.array_equal(d_full[:n], d_cut)
        assert np.array_equal(f_full[:n], f_cut, equal_nan=True)
        assert np.array_equal(b_full[:n], b_cut, equal_nan=True)


def test_missing_signal_etf_raises():
    view, _ = make_view(n_weeks=10, n_stocks=2)
    bad = DataView(
        dates=view.dates, instruments=view.instruments[:-1] + ("XYZ",), asset_class=view.asset_class,
        ret_co=view.ret_co, ret_oc=view.ret_oc, tradable=view.tradable, listed=view.listed,
        delisting=view.delisting, close=view.close, dollar_volume=view.dollar_volume,
        universe=view.universe, extras={}, series={}, cash_ret=view.cash_ret)
    with pytest.raises(Exception):
        S.compute_features(bad)


# ---------------------------------------------------------------- book mechanics
def test_beta_balanced_legs():
    row = np.array([0.1, 0.1, -0.1, -0.1, 0.0])
    beta = np.array([1.0, 0.1, 2.0, 1.0, np.nan])   # 0.1 is floored at 0.3
    w = S.beta_balanced(row, beta)
    b_l, b_s = (1.0 + 0.3) / 2, (2.0 + 1.0) / 2
    assert w[0] == pytest.approx(b_s / (b_l + b_s) / 2)
    assert w[2] == pytest.approx(-b_l / (b_l + b_s) / 2)
    assert np.abs(w).sum() == pytest.approx(1.0)
    floored = np.maximum(np.nan_to_num(beta), 0.3)
    assert (w * floored)[:4].sum() == pytest.approx(0.0, abs=1e-12)
    assert w[4] == 0.0
    assert np.all(S.beta_balanced(np.array([0.2, 0.0, 0.0]), np.ones(3)) == 0.0)   # one leg only -> flat


def test_close_universe_exits():
    T, N = 8, 3
    w = np.full((T, N), np.nan)
    dec = np.array([1, 5])
    w[1] = [0.5, -0.5, 0.0]
    w[5] = [0.0, -0.5, 0.5]
    uni = np.ones((T, N), dtype=bool)
    uni[3:, 0] = False                               # held long leaves at row 3
    uni[2, 2] = False                                # not held: nothing to do
    uni[6:, 1] = False                               # held short leaves at row 6
    out = S.close_universe_exits(w.copy(), dec, uni)
    assert np.isnan(out[0]).all() and np.isnan(out[2]).all()
    assert out[3, 0] == 0.0 and out[4, 0] == 0.0 and np.isnan(out[3, 1]) and np.isnan(out[3, 2])
    assert np.array_equal(out[5], w[5])
    assert out[6, 1] == 0.0 and np.isnan(out[6, 2])


def test_first_fit_row_counts_realized_decision_dates():
    T = 1200
    dec = np.arange(4, T, 5)
    feats = np.full((len(dec), 3, 6), np.nan)
    feats[40:, 0] = 1.0                              # first complete date: row 204
    # 52nd complete date is row 204 + 51*5 = 459, label realized at 465 -> first refit >= 465 is 504
    assert S.first_fit_row(dec, feats, T) == 504
    feats[40:91, 0] = np.nan                         # first complete date row 459 -> 52nd at 714, realized 720
    assert S.first_fit_row(dec, feats, T) == 756
    assert S.first_fit_row(dec, np.full_like(feats, np.nan), T) == T


def test_f3_fifths():
    f3 = np.array([5.0, np.nan, 1.0, 2.0, 3.0, 4.0, 0.0, 9.0, 8.0, 7.0, 6.0])
    top, bot = S.f3_fifths(f3)                       # 10 finite values -> 2 top, 2 bottom
    assert list(np.flatnonzero(top)) == [7, 8]
    assert list(np.flatnonzero(bot)) == [2, 6]


# ---------------------------------------------------------------- end to end
@pytest.fixture(scope="module")
def e2e():
    view, _ = make_view(n_weeks=230, n_stocks=60, seed=5, noise=0.03)
    w = target_weights(view, PARAMS)
    return view, w


def test_e2e_book(e2e):
    view, w = e2e
    T = len(view.dates)
    dec_rows, feats, _ = S.compute_features(view)
    first = S.first_fit_row(dec_rows, feats, T)
    assert w.shape == (T, len(view.instruments))
    on_dec = np.zeros(T, dtype=bool)
    on_dec[dec_rows] = True
    assert np.isnan(w[~on_dec]).all()                # no universe exits here: NaN off the decision rows
    assert np.all(w[dec_rows[dec_rows < first]] == 0.0)
    live = dec_rows[dec_rows >= first]
    assert len(live) > 20
    for t in live:
        row = w[t]
        assert np.abs(row).sum() == pytest.approx(1.0)
        assert (row > 0).sum() == 12 and (row < 0).sum() == 12        # top / bottom 20 % of 60
        assert np.all(row[-3:] == 0.0)                                # ETFs are never held


def test_e2e_params_change_output(e2e, monkeypatch):
    view, w = e2e
    w_top = target_weights(view, {"n_estimators": PARAMS["n_estimators"], "top": 0.1})
    live = np.flatnonzero(np.nansum(np.abs(w_top), axis=1) > 0)
    assert len(live) > 0
    assert all((w_top[t] > 0).sum() == 6 for t in live)
    assert np.array_equal(w, target_weights(view, PARAMS), equal_nan=True)      # deterministic
    seen = []
    real = S.walk_forward

    def spy(*args, **kwargs):
        seen.append(dict(kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(S, "walk_forward", spy)
    target_weights(view, {"n_estimators": 200, "top": PARAMS["top"]})
    kw = seen[-1]
    assert kw["params"] == {"num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 500,
                            "subsample": 0.8, "n_estimators": 200}
    assert kw["model"] == "gbm" and kw["horizon"] == 5 and kw["retrain_every"] == 126
    assert "train_days" not in kw                    # expanding window (framework default None)


def test_e2e_fewer_than_50_scored_is_flat():
    view, _ = make_view(n_weeks=230, n_stocks=45, seed=6, noise=0.03)
    w = target_weights(view, PARAMS)
    assert np.all(np.nan_to_num(w) == 0.0)
