import numpy as np
import pytest

from lab.framework.data import DataView
from strategy import target_weights, PARAMS

INSTR = ("SPY", "IEF", "SHY", "SHV", "BIL")
BUCKETS = ("b0_3", "b3_7", "b7_10", "b10_20", "b20_30", "tips")


def make_view(par, missing_rows=(), nobar=None):
    """par: (T,) total purchase par placed in b3_7; missing_rows: all buckets NaN; nobar: (row, col) list."""
    T = len(par)
    N = len(INSTR)
    dates = (14600 + np.arange(T)).astype("M8[D]")   # consecutive days; the logic counts rows, not dates
    close = np.full((T, N), 100.0)
    listed = np.ones((T, N), dtype=bool)
    tradable = np.ones((T, N), dtype=bool)
    for (r, c) in (nobar or []):
        close[r, c] = np.nan
        listed[r, c] = False
        tradable[r, c] = False
    series = {}
    for b in BUCKETS:
        x = np.zeros(T)
        if b == "b3_7":
            x = np.asarray(par, dtype=float).copy()
        x[list(missing_rows)] = np.nan
        series["nyfed_tsy_operations_1d.buy_today_par." + b] = x
    return DataView(
        dates=dates,
        instruments=INSTR,
        asset_class=tuple("us_etf" for _ in INSTR),
        ret_co=np.zeros((T, N)),
        ret_oc=np.zeros((T, N)),
        tradable=tradable,
        listed=listed,
        delisting=np.zeros((T, N), dtype=bool),
        close=close,
        dollar_volume=np.full((T, N), 1e9),
        universe=None,
        extras={},
        series=series,
        cash_ret=np.zeros(T),
    )


def spy_ief(w):
    return w[:, 0], w[:, 1]


def test_states_and_weights_by_hand():
    # rows: 0 none (before programme) -> NEUTRAL; 1 purchase -> SETTLE; 2..3 quiet within window 3 -> QUIET;
    # 4 quiet, last purchase at 1 is outside window 3 (rows 2..4) -> NEUTRAL
    par = [0, 5e9, 0, 0, 0, 2e9]
    v = make_view(par)
    p = {"active_window": 3, "tilt": 0.3}
    w = target_weights(v, p)
    s, i = spy_ief(w)
    np.testing.assert_allclose(s, [0.6, 0.9, 0.3, 0.3, 0.6, 0.9])
    np.testing.assert_allclose(i, [0.4, 0.1, 0.7, 0.7, 0.4, 0.1])
    assert np.all(w[:, 2:] == 0)


def test_gross_one_long_only_all_grid():
    rng = np.random.default_rng(0)
    par = (rng.random(300) < 0.4) * 1e9
    v = make_view(par, missing_rows=(7, 8), nobar=[(20, 0), (30, 1)])
    for aw in (5, 10, 20):
        for tilt in (0.2, 0.3, 0.4):
            w = target_weights(v, {"active_window": aw, "tilt": tilt})
            rows = ~np.isnan(w).any(axis=1)
            assert np.all(w[rows] >= -1e-12)
            np.testing.assert_allclose(np.abs(w[rows]).sum(axis=1), 1.0)


def test_missing_series_row_is_neutral_and_partial_nan_is_zero():
    par = [5e9, 0, 0, 0]
    v = make_view(par, missing_rows=(2,))
    w = target_weights(v, {"active_window": 10, "tilt": 0.3})
    s, _ = spy_ief(w)
    # row 1 quiet; row 2 missing -> NEUTRAL; row 3 quiet again (purchase at 0 within window)
    np.testing.assert_allclose(s, [0.9, 0.3, 0.6, 0.3])
    # partial NaN: one bucket NaN, another positive -> purchase
    v2 = make_view([0, 0, 0])
    v2.series["nyfed_tsy_operations_1d.buy_today_par.b0_3"][1] = np.nan
    v2.series["nyfed_tsy_operations_1d.buy_today_par.tips"][1] = 1e8
    s2, _ = spy_ief(target_weights(v2, PARAMS))
    np.testing.assert_allclose(s2, [0.6, 0.9, 0.3])


def test_leading_nan_neutral():
    v = make_view([0, 0, 1e9, 0], missing_rows=(0, 1))
    s, _ = spy_ief(target_weights(v, PARAMS))
    np.testing.assert_allclose(s, [0.6, 0.6, 0.9, 0.3])


def test_no_bar_keeps_previous():
    v = make_view([1e9, 0, 0, 0], nobar=[(1, 0), (2, 1)])
    w = target_weights(v, PARAMS)
    assert np.isnan(w[1]).all() and np.isnan(w[2]).all()
    np.testing.assert_allclose(w[3, :2], [0.3, 0.7])


def test_params_change_output():
    par = [1e9] + [0] * 15
    v = make_view(par)
    a = target_weights(v, {"active_window": 5, "tilt": 0.3})
    b = target_weights(v, {"active_window": 10, "tilt": 0.3})
    c = target_weights(v, {"active_window": 5, "tilt": 0.2})
    # window 5: quiet rows 1..4, neutral from 5; window 10: quiet rows 1..9
    np.testing.assert_allclose(a[1:5, 0], 0.3)
    np.testing.assert_allclose(a[5:, 0], 0.6)
    np.testing.assert_allclose(b[1:10, 0], 0.3)
    np.testing.assert_allclose(b[10:, 0], 0.6)
    np.testing.assert_allclose(c[0, :2], [0.8, 0.2])
    np.testing.assert_allclose(c[1, :2], [0.4, 0.6])


def test_point_in_time_truncation():
    rng = np.random.default_rng(1)
    par = (rng.random(200) < 0.3) * 1e9
    v = make_view(par)
    full = target_weights(v, PARAMS)
    vt = make_view(par[:120])
    trunc = target_weights(vt, PARAMS)
    np.testing.assert_array_equal(full[:120], trunc)


def test_missing_series_raises():
    v = make_view([0, 1e9])
    del v.series["nyfed_tsy_operations_1d.buy_today_par.tips"]
    with pytest.raises(KeyError):
        target_weights(v, PARAMS)
