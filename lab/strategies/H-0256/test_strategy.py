import numpy as np
import pytest

from lab.framework.data import DataView
from strategy import target_weights, PARAMS
from strategy import (_row_quantile, accrual_ratio, core_weights, filing_rows, low_accrual_events,
                      membership, SLOT_WEIGHT, SLOT_CAP)

NAN = np.nan


def make_view(T, N, ni=None, cfo=None, at=None, mc=None, uni=None, ret=None, tradable=None):
    names = tuple("E%d" % (100 + j) for j in range(N))
    dates = (np.arange(T) + 10957).astype("datetime64[D]")
    ret_oc = np.zeros((T, N)) if ret is None else np.asarray(ret, dtype=float)
    ret_co = np.zeros((T, N))
    one = np.ones((T, N))
    extras = {
        "sf1_art_netinc": (one * 10.0 if ni is None else np.asarray(ni, dtype=float)).astype(np.float32),
        "sf1_art_ncfo": (one * 10.0 if cfo is None else np.asarray(cfo, dtype=float)).astype(np.float32),
        "sf1_art_assets": (one * 100.0 if at is None else np.asarray(at, dtype=float)).astype(np.float32),
        "sf1_art_marketcap": (one * 50.0 if mc is None else np.asarray(mc, dtype=float)).astype(np.float32),
        "liq_rank": np.tile(np.arange(1, N + 1, dtype=np.float32), (T, 1)),
    }
    return DataView(
        dates=dates,
        instruments=names,
        asset_class=tuple("us_equity" for _ in names),
        ret_co=ret_co,
        ret_oc=ret_oc,
        tradable=np.ones((T, N), bool) if tradable is None else np.asarray(tradable, bool),
        listed=np.ones((T, N), bool),
        delisting=np.zeros((T, N), bool),
        close=np.ones((T, N)) * 20.0,
        dollar_volume=np.ones((T, N)) * 1e8,
        universe=np.ones((T, N), bool) if uni is None else np.asarray(uni, bool),
        extras=extras,
        series={},
        cash_ret=np.zeros(T),
    )


# ---------------------------------------------------------------- quantile, accruals, filings

def test_row_quantile_matches_numpy():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(30, 17))
    valid = rng.random((30, 17)) > 0.3
    valid[3] = False
    valid[4] = False
    valid[4, 5] = True
    for q in (0.1, 0.2, 0.3):
        thr = _row_quantile(a, valid, q)
        for t in range(30):
            if valid[t].sum() == 0:
                assert np.isnan(thr[t])
            else:
                assert thr[t] == pytest.approx(np.quantile(a[t, valid[t]], q), abs=1e-12)


def test_accrual_ratio_nan_and_nonpositive_assets():
    T, N = 3, 4
    ni = np.full((T, N), 10.0)
    cfo = np.full((T, N), 4.0)
    at = np.full((T, N), 100.0)
    ni[0, 1] = NAN
    at[1, 2] = 0.0
    at[2, 3] = -5.0
    d = make_view(T, N, ni=ni, cfo=cfo, at=at)
    a = accrual_ratio(d)
    assert a[0, 0] == pytest.approx(0.06)
    assert np.isnan(a[0, 1]) and np.isnan(a[1, 2]) and np.isnan(a[2, 3])


def test_filing_rows_need_membership_on_both_days_and_a_change():
    T, N = 6, 3
    ni = np.full((T, N), 10.0)
    ni[2:, 0] = 12.0                 # stock 0 files on row 2 (member throughout): filing
    ni[:3, 1] = NAN                  # stock 1: NaN -> value on row 3 while member: filing
    ni[4:, 2] = 9.0                  # stock 2 files on row 4 but enters the universe on row 4: not a filing
    uni = np.ones((T, N), bool)
    uni[:4, 2] = False
    d = make_view(T, N, ni=ni, uni=uni)
    f = filing_rows(d, membership(d))
    expect = np.zeros((T, N), bool)
    expect[2, 0] = True
    expect[3, 1] = True
    assert (f == expect).all()


def test_entrant_with_old_filing_is_not_an_event():
    T, N = 5, 6
    cfo = np.full((T, N), 10.0)
    cfo[:, 0] = 30.0                 # lowest accrual, but its filing value is old when it enters
    uni = np.ones((T, N), bool)
    uni[:3, 0] = False
    d = make_view(T, N, cfo=cfo, uni=uni)
    ev = low_accrual_events(d, PARAMS)
    assert not ev.any()


def _event_view():
    # 10 stocks, accruals (ni - cfo)/100: stock j has ni = 10, cfo = 10 + j until row 3, then stocks file.
    T, N = 12, 10
    ni = np.full((T, N), 10.0)
    cfo = np.tile(10.0 - np.arange(N, dtype=float), (T, 1))       # A_j = j / 100 (stock 0 lowest)
    # row 3: stock 0 files with an even lower accrual -> event; stock 9 files with a high accrual -> no event
    cfo[3:, 0] = 15.0
    cfo[3:, 9] = 0.0
    # row 5: stock 1 files with an accrual that stays low -> event
    ni[5:, 1] = 10.5
    return T, N, ni, cfo


def test_events_bottom_quantile_and_quantile_param():
    T, N, ni, cfo = _event_view()
    d = make_view(T, N, ni=ni, cfo=cfo)
    ev = low_accrual_events(d, PARAMS)
    expect = np.zeros((T, N), bool)
    expect[3, 0] = True
    expect[5, 1] = True
    assert (ev == expect).all()
    # stock 3 files a slightly higher accrual on row 7: rank 3 of 10 -> event only with leg_quantile 0.3
    cfo2 = cfo.copy()
    cfo2[7:, 3] = 8.2                # A = 0.018, between stock 1 (0.015) and stock 2 (0.02)
    d2 = make_view(T, N, ni=ni, cfo=cfo2)
    assert not low_accrual_events(d2, {"hold_days": 5, "leg_quantile": 0.2})[7, 3]
    assert low_accrual_events(d2, {"hold_days": 5, "leg_quantile": 0.3})[7, 3]


def test_event_on_untradable_row_opens_no_slot():
    # the diagnostic marks events only where tradable; the strategy closes such a slot at once (same event set)
    T, N, ni, cfo = _event_view()
    trad = np.ones((T, N), bool)
    trad[5, 1] = False
    d = make_view(T, N, ni=ni, cfo=cfo, tradable=trad)
    w = target_weights(d, PARAMS)
    assert w[5, 1] == pytest.approx(w[5, 2])
    assert w[6, 1] == pytest.approx(w[6, 2])
    assert w[5, 0] > w[5, 2]


# ---------------------------------------------------------------- core

def test_core_cap_weights_anchor_and_growth():
    T, N = 6, 3
    mc = np.full((T, N), 100.0)
    mc[:, 1] = 300.0
    mc[:2, 2] = NAN                  # stock 2 has no marketcap before row 2
    mc[2:, 2] = 100.0
    ret = np.zeros((T, N))
    ret[1, 0] = 1.0                  # stock 0 doubles on row 1 (anchored on row 0)
    ret[3, 2] = 1.0                  # stock 2 doubles on row 3 (anchored on row 2)
    d = make_view(T, N, mc=mc, ret=ret)
    core = core_weights(d)
    assert core[0] == pytest.approx([0.25, 0.75, 0.0])
    assert core[1] == pytest.approx([0.4, 0.6, 0.0])
    assert core[2] == pytest.approx([200 / 600, 300 / 600, 100 / 600])
    assert core[3] == pytest.approx([200 / 700, 300 / 700, 200 / 700])
    # new marketcap on row 4 re-anchors stock 0: cap = 100 again, its earlier growth is dropped
    mc2 = mc.copy()
    mc2[4:, 0] = 100.0 + 1e-3
    d2 = make_view(T, N, mc=mc2, ret=ret)
    c2 = core_weights(d2)
    tot = 100.001 + 300 + 200
    assert c2[4] == pytest.approx([100.001 / tot, 300 / tot, 200 / tot])
    assert np.allclose(core.sum(1), 1.0)


def test_core_excludes_non_members():
    T, N = 3, 3
    uni = np.ones((T, N), bool)
    uni[1, 1] = False
    d = make_view(T, N, uni=uni)
    core = core_weights(d)
    assert core[1] == pytest.approx([0.5, 0.0, 0.5])


# ---------------------------------------------------------------- book

def test_slot_hold_restart_and_weights():
    T, N, ni, cfo = _event_view()
    d = make_view(T, N, ni=ni, cfo=cfo)
    w = target_weights(d, PARAMS)
    core = np.full(N, 0.1)           # equal marketcaps, no returns
    # stock 0: event row 3 -> slot on rows 3..7; stock 1: event row 5 -> rows 5..9
    for t in range(T):
        n = int(3 <= t <= 7) + int(5 <= t <= 9)
        s = SLOT_WEIGHT * n
        exp = (1 - s) * core
        if 3 <= t <= 7:
            exp[0] += SLOT_WEIGHT
        if 5 <= t <= 9:
            exp[1] += SLOT_WEIGHT
        assert w[t] == pytest.approx(exp), t
        assert w[t].sum() == pytest.approx(1.0)
        assert (w[t] >= 0).all()
    # hold_days changes the window
    w3 = target_weights(d, {"hold_days": 3, "leg_quantile": 0.2})
    assert w3[6, 0] == pytest.approx(w3[6, 2])     # stock 0 slot over after rows 3..5
    assert w[6, 0] > w[6, 2]
    # restart: a second event for stock 0 on row 6 extends its slot to row 10, single slot
    cfo2 = cfo.copy()
    cfo2[6:, 0] = 16.0
    w2 = target_weights(make_view(T, N, ni=ni, cfo=cfo2), PARAMS)
    assert w2[10, 0] > w2[10, 2]
    assert w2[11, 0] == pytest.approx(w2[11, 2])
    assert w2[6, 0] - w2[6, 2] == pytest.approx(SLOT_WEIGHT)


def test_slot_closed_on_leaving_universe_or_untradable():
    T, N, ni, cfo = _event_view()
    uni = np.ones((T, N), bool)
    uni[5, 0] = False                # stock 0 leaves on row 5 and comes back on row 6: slot stays closed
    trad = np.ones((T, N), bool)
    trad[7, 1] = False               # stock 1 not tradable on row 7
    d = make_view(T, N, ni=ni, cfo=cfo, uni=uni, tradable=trad)
    w = target_weights(d, PARAMS)
    assert w[4, 0] > w[4, 2]
    assert w[5, 0] == 0.0
    assert w[6, 0] == pytest.approx(w[6, 2])
    assert w[6, 1] > w[6, 2]
    assert w[7, 1] == pytest.approx(w[7, 2])
    assert w[8, 1] == pytest.approx(w[8, 2])


def test_slot_cap_scales_slots_to_twenty_percent():
    T, N = 4, 100
    ni = np.full((T, N), 10.0)
    cfo = np.tile(10.0 - np.arange(N, dtype=float) / 10.0, (T, 1))
    cfo[2:, :25] += 1.0              # the 25 lowest-accrual stocks file on row 2 with lower accruals
    d = make_view(T, N, ni=ni, cfo=cfo)
    ev = low_accrual_events(d, PARAMS)
    k = int(ev[2].sum())
    assert k == 20                    # bottom 20 % of 100 (quantile at the 20th lowest value, inclusive)
    w = target_weights(d, {"hold_days": 5, "leg_quantile": 0.3})
    k3 = int(low_accrual_events(d, {"hold_days": 5, "leg_quantile": 0.3})[2].sum())
    assert k3 == 25
    slot = w[2] - (1 - SLOT_CAP) * 0.01
    assert slot[:25] == pytest.approx(np.full(25, SLOT_CAP / 25))
    assert w[2].sum() == pytest.approx(1.0)


def test_point_in_time_truncation():
    T, N, ni, cfo = _event_view()
    rng = np.random.default_rng(1)
    ret = rng.normal(0, 0.01, size=(T, N))
    full = target_weights(make_view(T, N, ni=ni, cfo=cfo, ret=ret), PARAMS)
    for cut in (1, 2, 4, 6, 9):
        part = target_weights(make_view(cut, N, ni=ni[:cut], cfo=cfo[:cut], ret=ret[:cut]), PARAMS)
        assert np.allclose(part, full[:cut])


def test_missing_input_raises():
    T, N, ni, cfo = _event_view()
    d = make_view(T, N, ni=ni, cfo=cfo)
    del d.extras["sf1_art_ncfo"]
    with pytest.raises(KeyError):
        target_weights(d, PARAMS)
