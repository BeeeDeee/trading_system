import numpy as np
import pytest

from lab.framework.data import DataView
from strategy import target_weights, PARAMS, marked_metals

NAMES = ("SPY", "IEF", "GLD", "SLV", "SHY", "TIP", "AGG")
T = 150
DAY0 = 18262  # 2020-01-01 as days since epoch: month starts at rows 0, 31, 60, 91, 121


def make_view(spy_shocks=None, metal_rets=None, slv_first=0, T=T):
    N = len(NAMES)
    dates = (np.arange(T) + DAY0).astype("datetime64[D]")
    base = np.where(np.arange(T) % 2 == 0, 0.001, -0.001)
    ret_oc = np.tile(base[:, None], (1, N)) * 0.5
    ret_oc[:, 0] = base
    for t, v in (spy_shocks or {}).items():
        ret_oc[t, 0] = v
    for (t, name), v in (metal_rets or {}).items():
        ret_oc[t, NAMES.index(name)] = v
    ret_co = np.zeros((T, N))
    listed = np.ones((T, N), dtype=bool)
    listed[:slv_first, NAMES.index("SLV")] = False
    ret_oc[~listed] = 0.0
    close = np.where(listed, 100.0, np.nan)
    tradable = listed.copy()
    return DataView(
        dates=dates, instruments=NAMES, asset_class=tuple("us_etf" for _ in NAMES),
        ret_co=ret_co, ret_oc=ret_oc, tradable=tradable, listed=listed,
        delisting=np.zeros((T, N), dtype=bool), close=close,
        dollar_volume=np.where(listed, 1e8, np.nan), universe=None, extras={}, series={},
        cash_ret=np.zeros(T),
    )


def col(name):
    return NAMES.index(name)


def core_row():
    r = np.zeros(len(NAMES))
    r[col("SPY")] = 0.6
    r[col("IEF")] = 0.4
    return r


def test_core_on_month_starts_only():
    w = target_weights(make_view(), PARAMS)
    dec = np.where(~np.isnan(w).all(axis=1))[0]
    assert list(dec) == [0, 31, 60, 91, 121]
    for t in dec:
        np.testing.assert_allclose(w[t], core_row())


def test_gld_only_event_and_exit_timing():
    v = make_view(spy_shocks={100: -0.05}, metal_rets={(100, "GLD"): -0.01, (100, "SLV"): 0.01})
    w = target_weights(v, PARAMS)
    exp = core_row()
    exp[col("IEF")] = 0.1
    exp[col("GLD")] = 0.3
    np.testing.assert_allclose(w[100], exp)
    assert np.isnan(w[101:105]).all()
    np.testing.assert_allclose(w[105], core_row())   # back to IEF at open of t + hold + 1
    assert np.isnan(w[106:121]).all()


def test_both_metals_split_equally():
    v = make_view(spy_shocks={100: -0.05}, metal_rets={(100, "GLD"): -0.01, (100, "SLV"): -0.02})
    w = target_weights(v, PARAMS)
    assert w[100, col("GLD")] == pytest.approx(0.15)
    assert w[100, col("SLV")] == pytest.approx(0.15)
    assert w[100, col("IEF")] == pytest.approx(0.1)
    assert w[100, col("SPY")] == pytest.approx(0.6)


def test_metal_up_not_marked():
    v = make_view(spy_shocks={100: -0.05}, metal_rets={(100, "GLD"): 0.01, (100, "SLV"): 0.01})
    w = target_weights(v, PARAMS)
    assert np.isnan(w[100]).all()


def test_late_listed_slv_not_eligible():
    # SLV priced from row 50: only 50 earlier priced sessions on row 100 (< 63)
    v = make_view(spy_shocks={100: -0.05}, metal_rets={(100, "GLD"): -0.01, (100, "SLV"): -0.02}, slv_first=50)
    w = target_weights(v, PARAMS)
    assert w[100, col("GLD")] == pytest.approx(0.3)
    assert w[100, col("SLV")] == 0.0
    # 63 earlier priced sessions: eligible on row 113 with slv_first=50
    v2 = make_view(spy_shocks={113: -0.05}, metal_rets={(113, "SLV"): -0.02, (113, "GLD"): 0.01}, slv_first=50)
    assert target_weights(v2, PARAMS)[113, col("SLV")] == pytest.approx(0.3)
    v3 = make_view(spy_shocks={112: -0.05}, metal_rets={(112, "SLV"): -0.02, (112, "GLD"): 0.01}, slv_first=50)
    assert np.isnan(target_weights(v3, PARAMS)[112]).all()


def test_restart_resplits_and_never_stacks():
    v = make_view(spy_shocks={100: -0.05, 103: -0.05},
                  metal_rets={(100, "GLD"): -0.01, (100, "SLV"): 0.01, (103, "GLD"): 0.01, (103, "SLV"): -0.01})
    w = target_weights(v, PARAMS)
    assert w[103, col("SLV")] == pytest.approx(0.3)
    assert w[103, col("GLD")] == 0.0
    assert w[103, col("IEF")] == pytest.approx(0.1)
    assert np.isnan(w[105]).all()           # old exit cancelled
    np.testing.assert_allclose(w[108], core_row())


def test_tilt_kept_through_month_start():
    v = make_view(spy_shocks={88: -0.05}, metal_rets={(88, "GLD"): -0.01, (88, "SLV"): 0.01})
    w = target_weights(v, PARAMS)
    assert w[91, col("GLD")] == pytest.approx(0.3)   # monthly rebalance keeps the open tilt
    assert w[91, col("IEF")] == pytest.approx(0.1)
    np.testing.assert_allclose(w[93], core_row())


def test_vol_needs_60_valid_returns():
    # row 55 has only 55 returns in its window: no event
    v = make_view(spy_shocks={55: -0.05}, metal_rets={(55, "GLD"): -0.01})
    w = target_weights(v, PARAMS)
    assert np.isnan(w[55]).all()
    v = make_view(spy_shocks={70: -0.05}, metal_rets={(70, "GLD"): -0.01})
    assert target_weights(v, PARAMS)[70, col("GLD")] == pytest.approx(0.3)


def test_k_sigma_changes_events():
    v = make_view(spy_shocks={100: -0.0018}, metal_rets={(100, "GLD"): -0.01})
    assert target_weights(v, {**PARAMS, "k_sigma": 1.5})[100, col("GLD")] == pytest.approx(0.3)
    assert np.isnan(target_weights(v, {**PARAMS, "k_sigma": 2.0})[100]).all()


def test_hold_days_changes_exit():
    v = make_view(spy_shocks={100: -0.05}, metal_rets={(100, "GLD"): -0.01})
    w3 = target_weights(v, {**PARAMS, "hold_days": 3})
    w8 = target_weights(v, {**PARAMS, "hold_days": 8})
    np.testing.assert_allclose(w3[103], core_row())
    assert np.isnan(w8[103]).all()
    np.testing.assert_allclose(w8[108], core_row())


def test_gross_long_only_peers_zero():
    v = make_view(spy_shocks={70: -0.05, 100: -0.05, 103: -0.04},
                  metal_rets={(70, "GLD"): -0.01, (70, "SLV"): -0.01, (100, "GLD"): -0.01, (103, "SLV"): -0.01})
    w = target_weights(v, PARAMS)
    dec = ~np.isnan(w).all(axis=1)
    assert np.allclose(np.abs(w[dec]).sum(axis=1), 1.0)
    assert (w[dec] >= 0).all()
    for p in ("SHY", "TIP", "AGG"):
        assert (w[dec, col(p)] == 0).all()
    assert (w[dec, col("IEF")] >= 0.1 - 1e-12).all()


def test_event_marks():
    # diagnostic.py carries a copy of this event logic
    v = make_view(spy_shocks={100: -0.05, 120: -0.05},
                  metal_rets={(100, "GLD"): -0.01, (100, "SLV"): -0.01, (120, "SLV"): -0.01})
    marks = marked_metals(v, PARAMS)
    assert marks.shape == (T, 2)
    assert marks.sum() == 3
    assert marks[100, 0] and marks[100, 1] and marks[120, 1] and not marks[120, 0]


def test_truncation_invariance():
    v = make_view(spy_shocks={70: -0.05, 100: -0.05}, metal_rets={(70, "GLD"): -0.01, (100, "SLV"): -0.01})
    full = target_weights(v, PARAMS)
    for cut in (65, 72, 101, 104):
        vt = make_view(spy_shocks={k: x for k, x in {70: -0.05, 100: -0.05}.items() if k < cut},
                       metal_rets={k: x for k, x in {(70, "GLD"): -0.01, (100, "SLV"): -0.01}.items() if k[0] < cut},
                       T=cut)
        np.testing.assert_array_equal(np.isnan(target_weights(vt, PARAMS)), np.isnan(full[:cut]))
