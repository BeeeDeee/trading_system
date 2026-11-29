import numpy as np
import pytest

import strategy
from strategy import PARAMS, target_weights
from lab.framework.data import DataView, synthetic

SECTORS = strategy.SECTORS


# ----------------------------------------------------------------------------- hand-made market
def _view(T=520, n_stocks=24, seed=3, present_funds=("UWM", "TNA", "UYG", "SSO", "TQQQ"), late_stock=None,
          tna_gap_row=None):
    rng = np.random.default_rng(seed)
    dates = synthetic().dates[:T]
    rm = rng.normal(0, 0.01, T)
    fac = rng.normal(0, 0.01, (T, len(SECTORS)))
    stocks = ["E%d" % (100 + i) for i in range(n_stocks)]
    etfs = list(SECTORS) + ["SPY", "QQQ"] + list(present_funds)
    names = stocks + etfs
    N = len(names)
    ret = np.zeros((T, N))
    dv = np.zeros((T, N))
    for i in range(n_stocks):
        k = i % 3
        ret[:, i] = rm + 1.2 * fac[:, k] + rng.normal(0, 0.003, T)
        dv[:, i] = 1e6 * (i + 1)
    for k, s in enumerate(SECTORS):
        c = names.index(s)
        ret[:, c] = 0.9 * rm + fac[:, k]
        dv[:, c] = 1e8
    ret[:, names.index("SPY")] = rm
    dv[:, names.index("SPY")] = 2e8
    ret[:, names.index("QQQ")] = rm + rng.normal(0, 0.002, T)
    dv[:, names.index("QQQ")] = 1e8
    lev = {"UWM": ("IWM", 2, 1e7), "TNA": ("IWM", 3, 1e7), "UYG": ("XLF", 2, 3e7),
           "SSO": ("SPY", 2, 2e7), "TQQQ": ("QQQ", 3, 1e7)}
    for f in present_funds:
        base, L, d = lev[f]
        ret[:, names.index(f)] = L * ret[:, names.index(base)]
        dv[:, names.index(f)] = d
    close = 50.0 * np.cumprod(1.0 + ret, axis=0)
    listed = np.ones((T, N), dtype=bool)
    if late_stock is not None:
        j, start = late_stock
        close[:start, j] = np.nan
        ret[:start, j] = 0.0
        dv[:start, j] = np.nan
        listed[:start, j] = False
    if tna_gap_row is not None:
        c = names.index("TNA")
        close[tna_gap_row, c] = np.nan
        dv[tna_gap_row, c] = np.nan
    uni = np.zeros((T, N), dtype=bool)
    uni[:, :n_stocks] = listed[:, :n_stocks]
    tradable = np.isfinite(close)
    vix = 20.0 + rng.normal(0, 1, T)
    return DataView(
        dates=dates, instruments=tuple(names),
        asset_class=tuple(["us_equity"] * n_stocks + ["us_etf"] * len(etfs)),
        ret_co=np.zeros((T, N)), ret_oc=ret, tradable=tradable, listed=listed,
        delisting=np.zeros((T, N), dtype=bool), close=close, dollar_volume=dv, universe=uni,
        extras={}, series={strategy.VIX_KEY: vix}, cash_ret=np.zeros(T))


def _truncate(d, t):
    return DataView(
        dates=d.dates[:t], instruments=d.instruments, asset_class=d.asset_class, ret_co=d.ret_co[:t],
        ret_oc=d.ret_oc[:t], tradable=d.tradable[:t], listed=d.listed[:t], delisting=d.delisting[:t],
        close=d.close[:t], dollar_volume=d.dollar_volume[:t], universe=d.universe[:t], extras={},
        series={k: v[:t] for k, v in d.series.items()}, cash_ret=d.cash_ret[:t])


def _fake_walk_forward(record):
    def wf(X, y, horizon, model, params, retrain_every, universe, **kw):
        record.append(dict(horizon=horizon, model=model, params=dict(params), retrain_every=retrain_every))
        s = np.where(universe, X[:, :, 2], np.nan).astype(np.float64)   # idiosyncratic-return z-score
        s[:300] = np.nan                                                   # "before the first fit"
        return s
    return wf


# ----------------------------------------------------------------------------- helpers
def test_rolling_sum_partial_and_full_windows():
    x = np.arange(1.0, 8.0)
    out = strategy._rolling_sum(x, 3)
    assert np.allclose(out, [1, 3, 6, 9, 12, 15, 18])


def test_median_at_min_count_and_nan():
    x = np.array([[1.0], [np.nan], [3.0], [10.0], [2.0]])
    ti = np.array([0, 2, 3, 4])
    ji = np.zeros(4, dtype=np.int64)
    out = strategy._median_at(x, 3, 2, ti, ji)
    # row0: one value < 2 -> NaN; row2: {1,3} -> 2; row3: {3,10} -> 6.5; row4: {3,10,2} -> 3
    assert np.isnan(out[0])
    assert np.allclose(out[1:], [2.0, 6.5, 3.0])


def test_trailing_quantile_excludes_today_and_matches_numpy():
    rng = np.random.default_rng(0)
    a = rng.normal(size=60)
    a[7] = np.nan
    out = strategy._trailing_quantile(a, 20, 15, 0.8)
    assert np.all(np.isnan(out[:16]))           # < 15 valid values before t
    for t in range(25, 60):
        w = a[t - 20:t]
        assert np.isclose(out[t], np.nanquantile(w, 0.8))
    b = a.copy()
    b[40] = 1e6                                  # today's value must not move today's threshold
    assert np.isclose(strategy._trailing_quantile(b, 20, 15, 0.8)[40], out[40])


def test_partial_corr_matches_explicit_residual_regression():
    rng = np.random.default_rng(1)
    T = 300
    rm = rng.normal(0, 0.01, T)
    ry = 0.8 * rm + rng.normal(0, 0.01, T)
    rx = (1.1 * rm + 1.7 * (ry - 0.8 * rm) + rng.normal(0, 0.004, T))[:, None]
    v = np.ones((T, 1), dtype=bool)
    vv = np.ones(T, dtype=bool)
    corr, gamma = strategy._partial_corr(rx, v, ry, vv, rm, vv)
    assert np.all(np.isnan(corr[:199])) and np.isfinite(corr[199])
    t = T - 1
    w = slice(t - 251, t + 1)
    A = np.column_stack([np.ones(252), rm[w]])
    ex = rx[w, 0] - A @ np.linalg.lstsq(A, rx[w, 0], rcond=None)[0]
    ey = ry[w] - A @ np.linalg.lstsq(A, ry[w], rcond=None)[0]
    assert np.isclose(corr[t, 0], np.corrcoef(ex, ey)[0, 1])
    assert np.isclose(gamma[t, 0], (ex @ ey) / (ey @ ey))
    assert 1.5 < gamma[t, 0] < 1.9


def test_market_residual_uses_trailing_ols():
    rng = np.random.default_rng(2)
    T = 260
    rm = rng.normal(0, 0.01, T)
    r = (0.001 + 1.5 * rm + rng.normal(0, 0.002, T))[:, None]
    v = np.ones((T, 1), dtype=bool)
    e = strategy._market_residual(r, v, rm, np.ones(T, dtype=bool))
    assert np.all(np.isnan(e[:199]))
    t = T - 1
    w = slice(t - 251, t + 1)
    A = np.column_stack([np.ones(252), rm[w]])
    coef = np.linalg.lstsq(A, r[w, 0], rcond=None)[0]
    assert np.isclose(e[t, 0], r[t, 0] - coef[0] - coef[1] * rm[t])


# ----------------------------------------------------------------------------- card steps
def test_sector_assignment_finds_the_true_sector_and_is_point_in_time():
    d = _view()
    r, valid, _ = strategy._returns(d)
    stock_cols = np.arange(24)
    spy = d.col("SPY")
    sec = [d.col(s) for s in SECTORS]
    best_s, best_c, gamma, e = strategy._sector_assignment(r, valid, stock_cols, spy, sec)
    assert np.all(best_s[:200, :24] == -1)       # fewer than 200 valid days (row 0 has no return)
    t = 400
    assert np.all(best_s[t, :24] == np.arange(24) % 3)
    assert np.all(best_c[t, :24] > 0.4)
    assert np.all(np.abs(gamma[t, :24] - 1.2) < 0.25)
    dt = _truncate(d, 300)
    r2, v2, _ = strategy._returns(dt)
    b2, c2, g2, e2 = strategy._sector_assignment(r2, v2, stock_cols, spy, sec)
    assert np.array_equal(b2, best_s[:300])
    assert np.allclose(c2, best_c[:300], equal_nan=True)
    assert np.allclose(e2, e[:300], equal_nan=True)


def test_pressure_formula_missing_funds_and_no_bar_day():
    d = _view(tna_gap_row=450)
    r, valid, bar = strategy._returns(d)
    P, Pm = strategy._pressure(d, r, valid, bar)
    assert np.all(np.isnan(P[:39]))              # DV63 needs 40 valid sessions
    iwm, xlf, xle = d.col("IWM"), d.col("XLF"), d.col("XLE")
    t = 300
    # IWM: UWM 2*1*1e7 + TNA 3*2*1e7 = 8e7 over 1e8; TWM, TZA are missing from the data -> 0
    assert np.isclose(P[t, 0], r[t, iwm] * 0.8)
    # TNA has no bar on row 450 -> contributes zero that day
    assert np.isclose(P[450, 0], r[450, iwm] * 0.2)
    assert np.isclose(P[t, 1], r[t, xlf] * 2 * 3e7 / 1e8)
    assert P[t, 2] == 0.0 and np.isfinite(P[t, 2])          # XLE has no fund in the data
    spy, qqq = d.col("SPY"), d.col("QQQ")
    assert np.isclose(Pm[t], (r[t, spy] * 2 * 2e7 + r[t, qqq] * 6 * 1e7) / 3e8)


def test_flow_days_depend_on_flow_pct():
    rng = np.random.default_rng(5)
    P = rng.normal(size=(400, 2))
    f7 = strategy._flow_days(P, 0.7)
    f9 = strategy._flow_days(P, 0.9)
    assert not f7[:200].any()
    assert np.all(f9 <= f7) and f9.sum() < f7.sum()
    assert 0.2 < f7[200:].mean() < 0.4


def test_legs_top_and_bottom_thirty_percent():
    score = np.array([[5.0, 1.0, 3.0, np.nan, 4.0, 2.0, 0.0, 6.0, 7.0, 8.0, 9.0]])
    scored = np.isfinite(score)
    top, bot = strategy._legs(score, scored)
    # 10 scored -> k = 3
    assert set(np.flatnonzero(top[0])) == {8, 9, 10}
    assert set(np.flatnonzero(bot[0])) == {6, 1, 5}
    t2, b2 = strategy._legs(score[:, :3], np.isfinite(score[:, :3]))
    assert not t2.any() and not b2.any()          # 3 scored -> k = 0


def test_cohort_weights_cap_and_hedge():
    N = 10
    top = np.zeros((3, N), dtype=bool)
    bot = np.zeros((3, N), dtype=bool)
    elig = np.zeros((3, N), dtype=bool)
    scored = np.ones((3, N), dtype=bool)
    # row 0: 2 long events, 1 short event, eligible also col 3 (not in a leg); hedge = cols 4..9
    elig[0, :4] = True
    top[0, [0, 1]] = True
    bot[0, 2] = True
    # row 1: no eligible names; row 2: 10 eligible names, 6 long / 4 short ... leaves no hedge basket
    top[1, 0] = True
    elig[2, :] = True
    top[2, :6] = True
    bot[2, 6:] = True
    c = strategy._cohorts(top, bot, elig, scored)
    w = 0.02                                       # min(0.1 / 3, 0.02): cap binds, excess in cash
    assert np.allclose(c[0, :4], [w, w, -w, 0.0])
    assert np.allclose(c[0, 4:], -w * (2 - 1) / 6)
    assert np.isclose(c[0].sum(), 0.0)
    assert np.all(c[1] == 0)
    assert np.all(c[2] == 0)


def test_cohort_balanced_legs_need_no_hedge():
    N = 30
    top = np.zeros((1, N), dtype=bool)
    bot = np.zeros((1, N), dtype=bool)
    elig = np.zeros((1, N), dtype=bool)
    elig[0, :20] = True
    top[0, :10] = True
    bot[0, 10:20] = True
    c = strategy._cohorts(top, bot, elig, np.ones((1, N), dtype=bool))
    assert np.allclose(c[0, :10], 0.005) and np.allclose(c[0, 10:20], -0.005)
    assert np.all(c[0, 20:] == 0)
    assert np.isclose(np.abs(c).sum(), 0.1)


def test_book_holds_five_rows_and_drops_non_members():
    T, N = 12, 3
    coh = np.zeros((T, N))
    coh[2] = [0.1, -0.1, 0.0]
    uni = np.ones((T, N), dtype=bool)
    uni[5, 1] = False
    W = strategy._book(coh, uni)
    assert np.allclose(W[2:7, 0], 0.1) and np.all(W[7:, 0] == 0) and np.all(W[:2] == 0)
    assert W[5, 1] == 0 and np.isclose(W[4, 1], -0.1)
    big = np.full((T, N), 0.5)
    assert np.all(np.abs(strategy._book(big, uni)).sum(axis=1) <= 1 + 1e-12)


# ----------------------------------------------------------------------------- end to end (model replaced)
def test_end_to_end_with_fake_model(monkeypatch):
    record = []
    monkeypatch.setattr(strategy, "walk_forward", _fake_walk_forward(record))
    d = _view(late_stock=(5, 150))
    W = target_weights(d, PARAMS)
    T, N = W.shape
    assert W.shape == (len(d.dates), len(d.instruments))
    assert record[-1]["horizon"] == 5 and record[-1]["model"] == "gbm" and record[-1]["retrain_every"] == 63
    assert record[-1]["params"] == {"num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 200,
                                    "n_estimators": 100}
    assert np.all(np.abs(W).sum(axis=1) <= 1 + 1e-9)
    assert np.all(W[~d.universe] == 0)            # never ETFs, never non-members
    assert np.all(W[:300] == 0)                   # nothing before the first score
    assert np.abs(W).sum() > 0
    assert np.all(np.abs(W).max(axis=1) <= 5 * 0.02 + 1e-12)
    # every cohort is dollar-neutral, so the book is too
    assert np.allclose(W.sum(axis=1), 0.0, atol=1e-12)

    target_weights(d, dict(PARAMS, n_estimators=200))
    assert record[-1]["params"]["n_estimators"] == 200
    W9 = target_weights(d, dict(PARAMS, flow_pct=0.9))
    W7 = target_weights(d, dict(PARAMS, flow_pct=0.7))
    assert not np.allclose(W9, W) and not np.allclose(W7, W)
    assert (np.abs(W9) > 0).sum() < (np.abs(W7) > 0).sum()


def test_end_to_end_point_in_time_under_truncation(monkeypatch):
    monkeypatch.setattr(strategy, "walk_forward", _fake_walk_forward([]))
    d = _view()
    W = target_weights(d, PARAMS)
    for t in (330, 410, 470):
        Wt = target_weights(_truncate(d, t), PARAMS)
        assert np.allclose(Wt, W[:t])


def test_missing_base_etf_or_vix_fails_loudly():
    d = _view()
    bad = DataView(dates=d.dates, instruments=d.instruments, asset_class=d.asset_class, ret_co=d.ret_co,
                   ret_oc=d.ret_oc, tradable=d.tradable, listed=d.listed, delisting=d.delisting, close=d.close,
                   dollar_volume=d.dollar_volume, universe=d.universe, extras={}, series={},
                   cash_ret=d.cash_ret)
    with pytest.raises(Exception):
        target_weights(bad, PARAMS)
