import numpy as np
import pytest

from lab.framework.data import DataView
from strategy import (
    PARAMS,
    target_weights,
    release_days,
    fallback_universe,
    daily_returns,
    cohort_zscores,
    build_book,
)


# ---------- (1) release-visible days ----------

def test_release_day_reset_from_one():
    cpi = np.array([3, 2, 1, 1, 20, 19, 18], dtype=float)  # weekend carry of the 1 does not trigger
    emp = np.array([5, 4, 3, 2, 1, 22, 21], dtype=float)
    fomc = np.array([np.nan, 9, 8, 7, 6, 5, 4], dtype=float)
    evt = release_days([cpi, emp, fomc])
    assert evt.tolist() == [False, False, False, False, True, True, False]


def test_release_day_nan_means_no_event():
    cpi = np.array([1, np.nan, 1, 20], dtype=float)
    evt = release_days([cpi])
    assert evt.tolist() == [False, False, False, True]
    cpi2 = np.array([np.nan, 20], dtype=float)
    assert not release_days([cpi2]).any()
    assert release_days([np.array([1.0])]).tolist() == [False]


def test_release_day_no_trigger_without_one():
    x = np.array([3, 2, 2, 20, 19], dtype=float)
    assert not release_days([x]).any()


# ---------- fallback universe ----------

def test_fallback_universe_top_n_and_min_bars():
    T, N = 70, 4
    close = np.ones((T, N))
    close[:65, 3] = np.nan                      # late listing: only 5 bars by the end
    dv = np.tile(np.array([1.0, 3.0, 2.0, 100.0]), (T, 1))
    listed = np.isfinite(close)
    uni = fallback_universe(close, dv, listed, n=2, window=30, min_bars=60)
    assert not uni[:59].any()                    # fewer than 60 bars
    assert uni[59].tolist() == [False, True, True, False]
    assert uni[-1].tolist() == [False, True, True, False]


def test_fallback_universe_short_view():
    close = np.ones((5, 3))
    dv = np.ones((5, 3))
    uni = fallback_universe(close, dv, np.ones((5, 3), bool), n=2, window=30, min_bars=3)
    assert uni.shape == (5, 3)
    assert not uni[:2].any()
    assert uni[2:].sum(axis=1).tolist() == [2, 2, 2]


# ---------- (2) release reaction ----------

def _panel(T, N, seed=0):
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0, 0.02, size=(T, N))
    r[0] = 0.0
    tri = np.cumprod(1.0 + r, axis=0)
    close = tri.copy()
    return tri, close


def test_zscore_matches_hand_formula():
    T, N = 80, 6
    tri, close = _panel(T, N)
    r = daily_returns(tri, close)
    t = 75
    btc = 0
    uni_row = np.ones(N, bool)
    z = cohort_zscores(t, r, tri, close, uni_row, btc)
    assert np.isnan(z[btc])
    j = 3
    x = r[t - 61:t - 1, btc]
    y = r[t - 61:t - 1, j]
    assert x.size == 60
    beta = np.polyfit(x, y, 1)[0]
    s = np.std(y - beta * x, ddof=1)
    R = close[t, j] / close[t - 2, j] - 1
    Rb = close[t, btc] / close[t - 2, btc] - 1
    expect = (R - beta * Rb) / (s * np.sqrt(2))
    assert z[j] == pytest.approx(expect, rel=1e-9)


def test_zscore_eligibility():
    T, N = 80, 6
    tri, close = _panel(T, N, seed=1)
    t = 75
    close[20, 2] = np.nan                       # gap inside the beta window
    close[t - 1, 4] = np.nan                    # gap at t-1 is outside the beta window and not needed
    close[t - 2, 5] = np.nan                    # no close at t-2
    r = daily_returns(tri, close)
    uni_row = np.ones(N, bool)
    uni_row[1] = False                          # not a member
    z = cohort_zscores(t, r, tri, close, uni_row, 0)
    assert np.isnan(z[0]) and np.isnan(z[1]) and np.isnan(z[2]) and np.isnan(z[5])
    assert np.isfinite(z[3]) and np.isfinite(z[4])
    # not enough history: window starts before row 1
    z2 = cohort_zscores(61, r, tri, close, np.ones(N, bool), 0)
    assert np.all(np.isnan(z2))
    tri3, close3 = _panel(70, N)
    z3 = cohort_zscores(62, daily_returns(tri3, close3), tri3, close3, np.ones(N, bool), 0)
    assert np.isfinite(z3[1:]).all()            # first row with a full 60-return window


def test_zscore_uses_no_future_rows():
    T, N = 90, 6
    tri, close = _panel(T, N, seed=2)
    r = daily_returns(tri, close)
    z = cohort_zscores(70, r, tri, close, np.ones(N, bool), 0)
    tri2, close2 = tri.copy(), close.copy()
    tri2[71:] *= 3.0
    close2[71:] = np.nan
    z2 = cohort_zscores(70, daily_returns(tri2, close2), tri2, close2, np.ones(N, bool), 0)
    np.testing.assert_allclose(z, z2)


# ---------- (3)/(4) book ----------

def test_single_cohort_weights_and_hold():
    T, N = 20, 12
    ok = np.ones((T, N), bool)
    cl = [(5, np.array([10, 11]), np.array([1, 2]))]
    w = build_book(cl, ok, hold_days=5, top_k=2)
    assert np.all(w[:5] == 0) and np.all(w[10:] == 0)
    for s in range(5, 10):
        assert w[s, 10] == pytest.approx(0.25) and w[s, 11] == pytest.approx(0.25)
        assert w[s, 1] == pytest.approx(-0.25) and w[s, 2] == pytest.approx(-0.25)
        assert np.abs(w[s]).sum() == pytest.approx(1.0)
        assert w[s].sum() == pytest.approx(0.0)
    w3 = build_book(cl, ok, hold_days=3, top_k=2)
    assert np.abs(w3[8]).sum() == 0 and np.abs(w3[7]).sum() > 0


def test_overlapping_cohorts_equal_share():
    T, N = 20, 12
    ok = np.ones((T, N), bool)
    cl = [(2, np.array([10]), np.array([1])), (4, np.array([11]), np.array([1]))]
    w = build_book(cl, ok, hold_days=5, top_k=1)
    assert w[3, 10] == pytest.approx(0.5) and w[3, 1] == pytest.approx(-0.5)
    assert w[4, 10] == pytest.approx(0.25) and w[4, 11] == pytest.approx(0.25)
    assert w[4, 1] == pytest.approx(-0.5)
    assert w[7, 11] == pytest.approx(0.5) and w[7, 10] == 0
    assert np.all(np.abs(w).sum(axis=1) <= 1 + 1e-12)


def test_dropped_coin_not_replaced_or_reentered():
    T, N = 20, 12
    ok = np.ones((T, N), bool)
    ok[7, 10] = False                           # leaves the universe on row 7, back on row 8
    cl = [(5, np.array([10, 11]), np.array([1, 2]))]
    w = build_book(cl, ok, hold_days=5, top_k=2)
    assert w[6, 10] == pytest.approx(0.25)
    assert np.all(w[7:, 10] == 0)
    assert w[8, 11] == pytest.approx(0.25)


def test_cohort_at_end_of_view_truncated():
    ok = np.ones((8, 12), bool)
    w = build_book([(6, np.array([10]), np.array([1]))], ok, hold_days=5, top_k=1)
    assert w.shape == (8, 12)
    assert w[7, 10] == pytest.approx(0.5)


# ---------- integration on the synthetic market ----------

def test_params_names():
    assert set(PARAMS) == {"hold_days", "top_k"}


KEYS = (
    "macro_release_calendar_1d.next_cpi_sessions",
    "macro_release_calendar_1d.next_empsit_sessions",
    "macro_release_calendar_1d.next_fomc_sessions",
)


def _view(T=120, N=25, event_row=80, series=None, seed=3):
    rng = np.random.default_rng(seed)
    names = tuple(["BTCUSDT.P"] + ["C%02dUSDT.P" % i for i in range(1, N)])
    ret_co = rng.normal(0, 0.005, size=(T, N))
    ret_oc = rng.normal(0, 0.02, size=(T, N))
    ret_oc[:, 1:] += 0.8 * ret_oc[:, :1]
    ret_co[0] = 0.0
    ret_oc[0] = 0.0
    ret_oc[event_row, 5] += 0.30                 # strong positive residual on the reaction days
    ret_oc[event_row, 6] -= 0.25                 # strong negative residual
    tri = np.cumprod((1 + ret_co) * (1 + ret_oc), axis=0)
    close = tri * 10.0
    dv = np.tile(np.arange(N, 0, -1, dtype=float), (T, 1)) * 1e6   # columns 20..24 least liquid
    dv[:, 0] = 1e9
    if series is None:
        cpi = np.full(T, 10.0)
        cpi[:event_row] = np.arange(event_row, 0, -1)               # ... 3, 2, 1 then reset
        cpi[event_row:] = 21.0
        series = {KEYS[0]: cpi, KEYS[1]: np.full(T, 7.0), KEYS[2]: np.full(T, np.nan)}
    return DataView(
        dates=np.arange(18262, 18262 + T).astype("datetime64[D]"),
        instruments=names,
        asset_class=tuple(["crypto_perp"] * N),
        ret_co=ret_co, ret_oc=ret_oc,
        tradable=np.ones((T, N), bool), listed=np.ones((T, N), bool), delisting=np.zeros((T, N), bool),
        close=close, dollar_volume=dv, universe=None, extras={}, series=series, cash_ret=np.zeros(T),
    )


def test_integration_cohort():
    d = _view()
    w = target_weights(d, PARAMS)
    assert w.shape == (120, 25)
    assert np.all(w[:80] == 0) and np.all(w[85:] == 0)
    for s in range(80, 85):
        assert np.sum(w[s] > 0) == 4 and np.sum(w[s] < 0) == 4
        assert np.abs(w[s]).sum() == pytest.approx(1.0)
        assert w[s].sum() == pytest.approx(0.0)
    assert w[80, 5] == pytest.approx(0.125) and w[80, 6] == pytest.approx(-0.125)
    assert np.all(w[:, 0] == 0)                  # BTC never traded
    assert np.all(w[:, 20:] == 0)                # outside the fallback top 20
    w2 = target_weights(d, {"hold_days": 3, "top_k": 4})
    assert np.all(w2[83:] == 0) and np.abs(w2[82]).sum() > 0
    w3 = target_weights(d, {"hold_days": 5, "top_k": 3})
    assert np.sum(w3[80] > 0) == 3 and w3[80, 5] == pytest.approx(0.5 / 3)


def test_integration_truncation():
    d = _view()
    w = target_weights(d, PARAMS)
    for cut in (60, 79, 80, 82, 84):
        d2 = DataView(
            dates=d.dates[:cut], instruments=d.instruments, asset_class=d.asset_class,
            ret_co=d.ret_co[:cut], ret_oc=d.ret_oc[:cut], tradable=d.tradable[:cut], listed=d.listed[:cut],
            delisting=d.delisting[:cut], close=d.close[:cut], dollar_volume=d.dollar_volume[:cut],
            universe=None, extras={}, series={k: v[:cut] for k, v in d.series.items()}, cash_ret=d.cash_ret[:cut],
        )
        w2 = target_weights(d2, PARAMS)
        np.testing.assert_allclose(w[:cut], w2)


def test_integration_no_event_without_history_or_reset():
    d = _view(event_row=50)                      # fewer than 60 returns before t-2
    assert np.all(target_weights(d, PARAMS) == 0)
    T = 120
    s = {KEYS[0]: np.full(T, 1.0), KEYS[1]: np.full(T, 7.0), KEYS[2]: np.full(T, 3.0)}
    assert np.all(target_weights(_view(series=s), PARAMS) == 0)


def test_too_few_eligible_no_cohort():
    d = _view(N=11)                              # 10 coins ex BTC < 2*4+3
    assert np.all(target_weights(d, PARAMS) == 0)
    d = _view(N=12)                              # 11 coins = 2*4+3
    assert np.abs(target_weights(d, PARAMS)[80]).sum() == pytest.approx(1.0)


def test_missing_series_raises():
    T = 120
    s = {KEYS[0]: np.full(T, 1.0), KEYS[1]: np.full(T, 7.0)}
    with pytest.raises(KeyError):
        target_weights(_view(series=s), PARAMS)
