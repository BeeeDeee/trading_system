import math

import numpy as np
import pytest
from lab.framework.data import DataView

from strategy import PARAMS, target_weights
from strategy import PAIRS, UNDERLYINGS, lean, own_z, pair_sums, select, vol63, week_last_rows
from strategy import events

TWINS = tuple(x for _, pairs in PAIRS for p in pairs for x in p)
INSTR = UNDERLYINGS + TWINS


# ---------------------------------------------------------------- helpers

def test_pair_sums_only_active_pairs():
    b1 = np.array([1.0, 1.0, np.nan, 2.0])
    s1 = np.array([3.0, 0.0, 5.0, 4.0])
    b2 = np.array([10.0, 10.0, 10.0, np.nan])
    s2 = np.array([20.0, 20.0, 20.0, 1.0])
    bull, bear, act = pair_sums([b1, b2], [s1, s2])
    # day0 both pairs; day1 pair1 inactive (zero bear); day2 pair1 inactive (nan bull); day3 pair2 inactive
    assert bull.tolist() == [11.0, 10.0, 10.0, 2.0]
    assert bear.tolist() == [23.0, 20.0, 20.0, 4.0]
    assert act.tolist() == [True, True, True, True]
    bull, bear, act = pair_sums([np.array([np.nan, 1.0])], [np.array([1.0, 1.0])])
    assert act.tolist() == [False, True]


def test_lean_window_and_undefined_days():
    bull = np.array([1.0, 2.0, 1.0, 1.0, 1.0])
    bear = np.array([2.0, 2.0, 4.0, 1.0, 3.0])
    act = np.array([True, True, True, False, True])
    out = lean(bull, bear, act, 2)
    assert np.isnan(out[0])
    assert out[1] == pytest.approx(math.log(4.0 / 3.0))
    assert out[2] == pytest.approx(math.log(6.0 / 3.0))
    assert np.isnan(out[3]) and np.isnan(out[4])      # a day without an active pair in the window


def test_own_z_window_and_min_count():
    rng = np.random.default_rng(1)
    L = 5
    x = rng.normal(size=400)
    z = own_z(x, L)
    t = 300
    hist = x[t - 252:t - L + 1]
    assert hist.size == 248
    assert z[t] == pytest.approx((x[t] - hist.mean()) / hist.std(ddof=1))
    # clipped window at the start: row t uses rows 0..t-L, needs >= 200 values
    assert np.isnan(z[203])           # rows 0..198 = 199 values
    hist = x[0:200]
    assert z[204] == pytest.approx((x[204] - hist.mean()) / hist.std(ddof=1))
    # NaNs in history reduce the count
    y = x.copy()
    y[100:160] = np.nan
    zy = own_z(y, L)
    assert np.isnan(zy[300])          # 248 - 60 = 188 < 200 (window rows 48..295)
    assert np.isfinite(zy[399])       # window rows 147..394: 13 NaN -> 235


def test_own_z_truncation_invariant():
    rng = np.random.default_rng(2)
    x = rng.normal(size=500)
    z = own_z(x, 3)
    z2 = own_z(x[:350], 3)
    np.testing.assert_array_equal(z[:350], z2)


def test_vol63_own_bars():
    rng = np.random.default_rng(3)
    r = rng.normal(scale=0.01, size=200)
    bar = np.ones(200, dtype=bool)
    bar[:10] = False
    bar[50] = False
    v = vol63(r, bar)
    idx = np.flatnonzero(bar)[1:]        # first bar (row 10) has no return
    assert np.isnan(v[idx[61]]) and np.isfinite(v[idx[62]])
    assert v[idx[62]] == pytest.approx(r[idx[:63]].std(ddof=1))
    assert np.isnan(v[50])


def test_week_last_rows_fridays():
    d = np.arange(19723, 19723 + 14).astype("datetime64[D]")   # 2024-01-01 (Mon) ..
    m = week_last_rows(d)
    assert np.flatnonzero(m).tolist() == [4, 11]


def test_select_halves_and_eligibility():
    U = 14
    Z = np.arange(U, dtype=float)
    M = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13], dtype=float)
    M = M[::-1].copy()                  # low-move half = underlyings 7..13
    sig = np.ones(U)
    price = np.ones(U, dtype=bool)
    lo, sh = select(Z, M, sig, price, 2)
    assert sorted(lo.tolist()) == [5, 6, 12, 13]
    assert sorted(sh.tolist()) == [0, 1, 7, 8]
    lo, sh = select(Z, M, sig, price, 1)
    assert sorted(lo.tolist()) == [6, 13] and sorted(sh.tolist()) == [0, 7]
    price[:3] = False                   # 11 eligible -> hold nothing
    assert select(Z, M, sig, price, 2) is None
    price[:] = True
    Z[0] = np.nan
    Z[1] = np.nan
    lo, sh = select(Z, M, sig, price, 2)   # 12 eligible: halves {2..6}+{7} ... by M
    assert 0 not in lo.tolist() + sh.tolist() and 1 not in lo.tolist() + sh.tolist()


# ---------------------------------------------------------------- full pipeline on a hand-made view

def make_view(T=420, seed=0, spike_bear="SPY", spike_bull="QQQ", missing_price=()):
    rng = np.random.default_rng(seed)
    N = len(INSTR)
    start = np.array(19723 - 7 * 80, dtype=np.int64).astype("datetime64[D]")   # a Monday
    dates = np.busday_offset(start, np.arange(T), roll="forward").astype("datetime64[D]")
    ret_co = rng.normal(scale=0.003, size=(T, N))
    ret_oc = rng.normal(scale=0.008, size=(T, N))
    close = 100.0 * np.cumprod((1 + ret_co) * (1 + ret_oc), axis=0)
    dv = np.exp(rng.normal(size=(T, N))) * 1e6
    col = {n: i for i, n in enumerate(INSTR)}
    for name in missing_price:
        close[:, col[name]] = np.nan
        ret_co[:, col[name]] = 0.0
        ret_oc[:, col[name]] = 0.0
    # make the last 10 rows' lean extreme
    for name, pairs in PAIRS:
        for b, s in pairs:
            if name == spike_bear:
                dv[-10:, col[s]] *= 50.0
            if name == spike_bull:
                dv[-10:, col[b]] *= 50.0
    listed = np.isfinite(close)
    view = DataView(
        dates=dates, instruments=INSTR, asset_class=tuple("us_etf" for _ in INSTR),
        ret_co=ret_co, ret_oc=ret_oc, tradable=listed.copy(), listed=listed,
        delisting=np.zeros((T, N), dtype=bool), close=close, dollar_volume=dv,
        universe=None, extras={}, series={}, cash_ret=np.zeros(T),
    )
    return view


def last_friday(view):
    return int(np.flatnonzero(week_last_rows(view.dates))[-1])


def test_pipeline_weights():
    v = make_view()
    w = target_weights(v, PARAMS)
    T, N = w.shape
    fr = week_last_rows(v.dates)
    assert np.all(np.isnan(w[~fr]))
    assert np.all(np.isfinite(w[fr]))
    ncol = len(UNDERLYINGS)
    assert np.all(w[fr][:, ncol:] == 0.0)            # twins never held
    gross = np.abs(w[fr]).sum(axis=1)
    assert np.all(gross <= 1.0 + 1e-9)
    t = last_friday(v)
    row = w[t]
    assert row.sum() == pytest.approx(0.0, abs=1e-12)
    assert row[row > 0].sum() == pytest.approx(0.5)
    assert (row > 0).sum() == 4 and (row < 0).sum() == 4
    assert row[v.col("SPY")] > 0                     # excess bear-twin trading -> long
    assert row[v.col("QQQ")] < 0                     # excess bull-twin trading -> short
    # early Fridays (no 200 values of lean history) are flat
    assert np.all(w[fr][:30] == 0.0)


def test_pipeline_inverse_vol_weights():
    v = make_view()
    w = target_weights(v, PARAMS)
    t = last_friday(v)
    row = w[t]
    longs = np.flatnonzero(row > 0)
    r = (1 + v.ret_co) * (1 + v.ret_oc) - 1
    sd = np.array([r[t - 62:t + 1, j].std(ddof=1) for j in longs])
    expect = 0.5 * (1 / sd) / (1 / sd).sum()
    np.testing.assert_allclose(row[longs], expect, rtol=1e-9)


def test_pipeline_few_eligible_is_flat():
    v = make_view(missing_price=UNDERLYINGS[:19])
    w = target_weights(v, PARAMS)
    fr = week_last_rows(v.dates)
    assert np.all(w[fr] == 0.0)


def test_params_change_output():
    v = make_view()
    w = target_weights(v, PARAMS)
    t = last_friday(v)
    w1 = target_weights(v, {**PARAMS, "top_k": 1})
    w3 = target_weights(v, {**PARAMS, "top_k": 3})
    assert (w1[t] > 0).sum() == 2 and (w3[t] > 0).sum() == 6
    wl = target_weights(v, {**PARAMS, "lean_days": 3})
    fr = week_last_rows(v.dates)
    assert not np.array_equal(w[fr], wl[fr])


def test_truncation_point_in_time():
    v = make_view()
    w = target_weights(v, PARAMS)
    cut = 350
    vt = DataView(
        dates=v.dates[:cut], instruments=v.instruments, asset_class=v.asset_class,
        ret_co=v.ret_co[:cut], ret_oc=v.ret_oc[:cut], tradable=v.tradable[:cut], listed=v.listed[:cut],
        delisting=v.delisting[:cut], close=v.close[:cut], dollar_volume=v.dollar_volume[:cut],
        universe=None, extras={}, series={}, cash_ret=v.cash_ret[:cut],
    )
    wt = target_weights(vt, PARAMS)
    np.testing.assert_array_equal(np.nan_to_num(w[:cut], nan=-9), np.nan_to_num(wt, nan=-9))


def test_diagnostic_matches_book():
    v = make_view()
    w = target_weights(v, PARAMS)
    mask, side = events(v, PARAMS)
    fr = week_last_rows(v.dates)
    held = np.nan_to_num(w) != 0
    np.testing.assert_array_equal(mask, held & fr[:, None])
    np.testing.assert_array_equal(side[mask], np.sign(w[mask]))
