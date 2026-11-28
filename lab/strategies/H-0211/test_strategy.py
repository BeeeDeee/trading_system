import numpy as np
import pytest

from lab.framework.data import DataView
from strategy import PARAMS, events, target_weights

EM = ("EWZ", "EWW", "EWT", "EWY", "EZA", "EWM", "FXI", "ECH", "TUR", "THD", "EIDO", "INDA")
DM = ("EWJ", "EWG", "EWU", "EWC", "EWA", "EWL", "EWQ", "EWI", "EWP", "EWN", "EWD", "EWH", "EWS")
NAMES = EM + DM
T = 400


def base_x():
    # DGS2 as delivered (row r = DGS2 of session r-1): alternating +-0.01 changes, sigma ~ 0.01
    return 2.0 + 0.01 * (np.arange(T) % 2)


def make_view(x, nrs, listed=None):
    N = len(NAMES)
    if listed is None:
        listed = np.ones((T, N), dtype=bool)
    z = np.zeros((T, N))
    dates = np.arange(10957, 10957 + T).astype("datetime64[D]")
    return DataView(
        dates=dates,
        instruments=NAMES,
        asset_class=tuple("us_etf" for _ in NAMES),
        ret_co=z.copy(),
        ret_oc=z.copy(),
        tradable=listed.copy(),
        listed=listed.copy(),
        delisting=np.zeros((T, N), dtype=bool),
        close=np.where(listed, 10.0, np.nan),
        dollar_volume=np.where(listed, 1e7, np.nan),
        universe=None,
        extras={},
        series={"fred_macro.DGS2": np.asarray(x, dtype=np.float64),
                "macro_release_calendar_1d.next_release_sessions": np.asarray(nrs, dtype=np.float64)},
        cash_ret=np.zeros(T),
    )


def shock(x, d, size):
    x = x.copy()
    x[d:] += size
    return x


def release_for_decision(nrs, d):
    # release day t = d-1  <=>  next_release_sessions on session t-1 = d-2 equals 1
    nrs = nrs.copy()
    nrs[d - 2] = 1
    return nrs


def em_idx():
    return [NAMES.index(n) for n in EM]


def dm_idx():
    return [NAMES.index(n) for n in DM]


def test_hawkish_event_weights_and_timing():
    d = 300  # even: x[d-1]=2.01, x[d]=2.03 -> dy=+0.02, z~2
    x = shock(base_x(), d, 0.03)
    nrs = release_for_decision(np.full(T, 5.0), d)
    w = target_weights(make_view(x, nrs), PARAMS)
    assert w.shape == (T, 25)
    assert np.all(w[:d] == 0)
    for r in range(d, d + PARAMS["hold_days"]):
        assert np.allclose(w[r, em_idx()], -0.5 / 12)
        assert np.allclose(w[r, dm_idx()], 0.5 / 13)
        assert np.isclose(np.abs(w[r]).sum(), 1.0)
        assert np.isclose(w[r].sum(), 0.0)
    assert np.all(w[d + PARAMS["hold_days"]:] == 0)


def test_dovish_side_positive():
    d = 301  # odd: x[d-1]=2.00, x[d]=2.01-0.03=1.98 -> dy=-0.02
    x = shock(base_x(), d, -0.03)
    nrs = release_for_decision(np.full(T, 5.0), d)
    w = target_weights(make_view(x, nrs), PARAMS)
    assert np.allclose(w[d, em_idx()], 0.5 / 12)
    assert np.allclose(w[d, dm_idx()], -0.5 / 13)


def test_no_release_day_no_position_and_wrong_alignment():
    d = 300
    x = shock(base_x(), d, 0.03)
    w = target_weights(make_view(x, np.full(T, 5.0)), PARAMS)
    assert np.all(w == 0)
    # release flagged so that the release day is d (not d-1): shock at d belongs to session d-1 -> no event
    nrs = np.full(T, 5.0)
    nrs[d - 1] = 1
    w = target_weights(make_view(x, nrs), PARAMS)
    assert np.all(w[d] == 0)


def test_threshold_param():
    d = 300
    x = shock(base_x(), d, 0.03)  # z ~ 2.0
    nrs = release_for_decision(np.full(T, 5.0), d)
    v = make_view(x, nrs)
    assert np.abs(target_weights(v, {**PARAMS, "z_threshold": 1.5})[d]).sum() > 0
    assert np.all(target_weights(v, {**PARAMS, "z_threshold": 2.5}) == 0)
    # a 0.015 change (z ~ 0.5..1.0 after parity) passes 0.5 but not 1.5
    x2 = shock(base_x(), d, 0.0)
    x2[d:] = x2[d:] - x2[d] + x2[d - 1] + 0.008  # dy = +0.008 -> z ~ 0.8
    v2 = make_view(x2, nrs)
    assert np.abs(target_weights(v2, {**PARAMS, "z_threshold": 0.5})[d]).sum() > 0
    assert np.all(target_weights(v2, {**PARAMS, "z_threshold": 1.0})[d] == 0)


@pytest.mark.parametrize("hold", [3, 5, 7])
def test_hold_days_param(hold):
    d = 300
    x = shock(base_x(), d, 0.03)
    nrs = release_for_decision(np.full(T, 5.0), d)
    w = target_weights(make_view(x, nrs), {**PARAMS, "hold_days": hold})
    active = np.abs(w).sum(axis=1) > 0
    assert active.sum() == hold
    assert active[d] and active[d + hold - 1] and not active[d + hold]


def test_overlap_replaces_and_restarts():
    d1, d2 = 300, 303  # d2 odd -> dovish shock
    x = shock(base_x(), d1, 0.03)
    x = shock(x, d2, -0.03)
    # check dy at d2: x[d2-1] = 2.00+0.03, x[d2] = 2.01+0.03-0.03 -> dy = -0.02
    nrs = release_for_decision(release_for_decision(np.full(T, 5.0), d1), d2)
    w = target_weights(make_view(x, nrs), PARAMS)
    assert np.all(w[d1:d2, em_idx()] < 0)
    assert np.all(w[d2:d2 + 5, em_idx()] > 0)
    assert np.all(w[d2 + 5:] == 0)


def test_volatility_history_required():
    d = 150  # fewer than 252 rows of changes before d -> no signal
    x = shock(base_x(), d, 0.03)
    nrs = release_for_decision(np.full(T, 5.0), d)
    assert np.all(target_weights(make_view(x, nrs), PARAMS) == 0)


def test_missing_dgs2_no_shock_and_gap_uses_last_valid():
    d = 300
    x = shock(base_x(), d, 0.03)
    nrs = release_for_decision(np.full(T, 5.0), d)
    xm = x.copy()
    xm[d] = np.nan
    assert np.all(target_weights(make_view(xm, nrs), PARAMS)[d] == 0)
    # missing value before the shock: dy is taken against the last valid value (x[d-2] = 2.00)
    xg = x.copy()
    xg[d - 1] = np.nan
    w = target_weights(make_view(xg, nrs), PARAMS)
    assert np.allclose(w[d, em_idx()], -0.5 / 12)


def test_late_listing_and_min_leg():
    d = 300
    x = shock(base_x(), d, 0.03)
    nrs = release_for_decision(np.full(T, 5.0), d)
    listed = np.ones((T, 25), dtype=bool)
    listed[:100, NAMES.index("INDA")] = False  # only 201 sessions of history at d -> not eligible
    w = target_weights(make_view(x, nrs, listed), PARAMS)
    assert w[d, NAMES.index("INDA")] == 0
    em_other = [i for i in em_idx() if NAMES[i] != "INDA"]
    assert np.allclose(w[d, em_other], -0.5 / 11)
    assert np.isclose(np.abs(w[d]).sum(), 1.0)
    # only 2 EM ETFs eligible -> no position
    listed2 = np.ones((T, 25), dtype=bool)
    for i in em_idx()[2:]:
        listed2[:200, i] = False
    w2 = target_weights(make_view(x, nrs, listed2), PARAMS)
    assert np.all(w2 == 0)


def test_delisted_during_hold_goes_to_cash():
    d = 300
    x = shock(base_x(), d, 0.03)
    nrs = release_for_decision(np.full(T, 5.0), d)
    listed = np.ones((T, 25), dtype=bool)
    j = NAMES.index("TUR")
    listed[d + 2:, j] = False
    w = target_weights(make_view(x, nrs, listed), PARAMS)
    assert np.isclose(w[d + 1, j], -0.5 / 12)
    assert w[d + 2, j] == 0
    assert np.allclose(w[d + 2, [i for i in em_idx() if i != j]], -0.5 / 12)  # no reallocation


def test_truncation_invariance():
    d = 300
    x = shock(base_x(), d, 0.03)
    nrs = release_for_decision(np.full(T, 5.0), d)
    full = target_weights(make_view(x, nrs), PARAMS)
    x2 = x.copy()
    x2[d + 1:] = 9.0
    nrs2 = nrs.copy()
    nrs2[d - 1:] = 1
    pert = target_weights(make_view(x2, nrs2), PARAMS)
    assert np.array_equal(full[:d + 1], pert[:d + 1])


def test_diagnostic_marks_em_only():
    d = 300
    x = shock(base_x(), d, 0.03)
    nrs = release_for_decision(np.full(T, 5.0), d)
    mask, side = events(make_view(x, nrs), PARAMS)
    assert mask.sum() == 12
    assert np.all(mask[d, em_idx()])
    assert not mask[:, dm_idx()].any()
    assert np.all(side[d, em_idx()] == -1)
