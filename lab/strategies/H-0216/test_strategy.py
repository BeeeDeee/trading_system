import numpy as np
import pytest

from strategy import PARAMS, target_weights, change_zscore, hold_positions, qualifying_side


def _base(T=120, seed=0):
    rng = np.random.default_rng(seed)
    # DGS2 with alternating +-0.01 changes -> std of changes ~0.01
    dy = np.where(np.arange(T) % 2 == 0, 0.01, -0.01)
    dgs2 = 2.0 + np.cumsum(dy)
    vix = 20.0 + np.cumsum(np.where(np.arange(T) % 2 == 0, 0.5, -0.5))
    vix[100:] -= 0.5              # VIX change on row 100 is 0 -> z_v = 0 (calm)
    nrs = np.full(T, 5.0)
    return dgs2, vix, nrs


def test_change_zscore_basic():
    x = np.array([1.0, 1.1, np.nan, 1.3, 1.2])
    d, z = change_zscore(x, window=3, min_obs=2)
    assert np.isnan(d[0]) and np.isnan(d[2])
    assert d[1] == pytest.approx(0.1)
    assert d[3] == pytest.approx(0.2)        # vs previous valid value (row 1)
    assert d[4] == pytest.approx(-0.1)
    assert np.isnan(z[1]) and np.isnan(z[3])  # fewer than 2 previous changes
    sd = np.std([0.1, 0.2], ddof=1)
    assert z[4] == pytest.approx(-0.1 / sd)


def test_change_zscore_strictly_past_window():
    x = np.cumsum(np.r_[0.0, np.tile([1.0, -1.0], 50)])
    d, z = change_zscore(x)
    # rows 1..40: fewer than 40 previous changes -> NaN
    assert np.all(np.isnan(z[:41]))
    assert np.isfinite(z[41])
    # changing a future value does not change the past
    y = x.copy()
    y[80:] += 10.0
    _, z2 = change_zscore(y)
    assert np.array_equal(z[:80], z2[:80], equal_nan=True)


def test_qualifying_and_sides():
    dgs2, vix, nrs = _base()
    dgs2 = dgs2.copy()
    dgs2[100:] += 0.05            # +5 bp jump on row 100 (z ~ 5)
    side = qualifying_side(dgs2, vix, nrs, 1.25)
    assert side[100] == 1.0
    assert np.count_nonzero(side) == 1
    dgs2b, _, _ = _base()
    dgs2b = dgs2b.copy()
    dgs2b[100:] -= 0.05
    side = qualifying_side(dgs2b, vix, nrs, 1.25)
    assert side[100] == -1.0


def test_k_sigma_and_floor():
    dgs2, vix, nrs = _base()
    dgs2 = dgs2.copy()
    dgs2[101:] -= 0.009           # row 101 change -1.9 bp: z ~ 1.9 but below the 2 bp floor
    _, z = change_zscore(dgs2)
    assert abs(z[101]) > 1.0
    assert np.count_nonzero(qualifying_side(dgs2, vix, nrs, 1.0)) == 0
    dgs2, vix, nrs = _base()
    # scale everything up so the floor is not binding: std of changes 0.04
    dgs2 = 2.0 + 4 * (dgs2 - 2.0)
    dgs2[100:] += 0.055           # change ~ 0.095 or 0.015 total; check via z
    _, z = change_zscore(dgs2)
    zz = abs(z[100])
    lo = qualifying_side(dgs2, vix, nrs, zz - 0.01)
    hi = qualifying_side(dgs2, vix, nrs, zz + 0.01)
    assert lo[100] != 0 and hi[100] == 0


def test_vix_filter():
    dgs2, vix, nrs = _base()
    dgs2 = dgs2.copy()
    vix = vix.copy()
    dgs2[100:] += 0.05
    vix[100:] += 2.0               # large VIX move on the same day -> excluded
    assert qualifying_side(dgs2, vix, nrs, 1.25)[100] == 0
    vix2 = _base()[1].copy()
    vix2[100] = np.nan             # VIX missing on d -> no signal
    assert qualifying_side(dgs2, vix2, nrs, 1.25)[100] == 0


def test_release_filter():
    dgs2, vix, nrs = _base()
    dgs2 = dgs2.copy()
    dgs2[100:] += 0.05
    # row 100 holds FRED day d = session 99; release day if nrs[98] == 1
    n1 = nrs.copy(); n1[98] = 1.0
    assert qualifying_side(dgs2, vix, n1, 1.25)[100] == 0
    # session after a release day: nrs[97] == 1
    n2 = nrs.copy(); n2[97] = 1.0
    assert qualifying_side(dgs2, vix, n2, 1.25)[100] == 0
    # release two sessions after d: allowed
    n3 = nrs.copy(); n3[99] = 1.0; n3[96] = 1.0
    assert qualifying_side(dgs2, vix, n3, 1.25)[100] == 1.0
    n4 = nrs.copy(); n4[98] = np.nan
    assert qualifying_side(dgs2, vix, n4, 1.25)[100] == 0


def test_hold_positions():
    side = np.zeros(20)
    side[2] = 1.0
    pos = hold_positions(side, 5)
    assert np.array_equal(pos[:2], [0, 0])
    assert np.all(pos[2:7] == 1.0)
    assert np.all(pos[7:] == 0.0)
    # new event while open restarts the count and sets the new side
    side[5] = -1.0
    pos = hold_positions(side, 3)
    assert np.array_equal(pos[2:5], [1, 1, 1])
    assert np.array_equal(pos[5:8], [-1, -1, -1])
    assert np.all(pos[8:] == 0)
    assert np.all(np.abs(pos) <= 1)


def test_params_change_output():
    dgs2, vix, nrs = _base()
    side = np.zeros(30); side[3] = 1.0
    assert not np.array_equal(hold_positions(side, 3), hold_positions(side, 8))
    assert set(PARAMS) == {"k_sigma", "hold_days"}
