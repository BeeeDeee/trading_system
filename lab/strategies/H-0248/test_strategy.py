import numpy as np
import pytest
from lab.framework.api import period_starts
from lab.framework.data import DataView, synthetic

from strategy import PARAMS, market_value, release_events, target_weights


def make_view(T=160, N=6, seed=1, dv=None, mcap=None, ea=None, uni=None, tradable=None, ret_oc=None):
    dates = synthetic().dates[:T]
    rng = np.random.default_rng(seed)
    if ret_oc is None:
        ret_oc = rng.normal(0.0, 0.01, (T, N))
    ret_co = np.zeros((T, N))
    if dv is None:
        dv = np.tile((np.arange(N) + 1.0) * 1e6, (T, 1))
    if mcap is None:
        mcap = np.full((T, N), 1e9)
    if ea is None:
        ea = np.zeros((T, N))
    if uni is None:
        uni = np.ones((T, N), dtype=bool)
    if tradable is None:
        tradable = np.ones((T, N), dtype=bool)
    return DataView(
        dates=dates,
        instruments=tuple("E%d" % (j + 1) for j in range(N)),
        asset_class=tuple("us_equity" for _ in range(N)),
        ret_co=ret_co.astype(np.float32),
        ret_oc=np.asarray(ret_oc, dtype=np.float32),
        tradable=tradable,
        listed=np.ones((T, N), dtype=bool),
        delisting=np.zeros((T, N), dtype=bool),
        close=np.ones((T, N), dtype=np.float32),
        dollar_volume=np.asarray(dv, dtype=np.float32),
        universe=uni,
        extras={"sf1_arq_marketcap": np.asarray(mcap, dtype=np.float32),
                "ea_reaction_day": np.asarray(ea, dtype=np.float32)},
        series={},
        cash_ret=np.zeros(T),
    )


def quiet_event_row(dates, start, span):
    ms = np.asarray(period_starts(dates, "M"))
    if ms.dtype != bool:
        m = np.zeros(len(dates), dtype=bool)
        m[ms] = True
        ms = m
    t = start
    while ms[t:t + span + 2].any():
        t += 1
    return t


def naive_z(view, t, j):
    d = (1.0 + view.ret_co.astype(np.float64)) * (1.0 + view.ret_oc.astype(np.float64)) - 1.0
    adj = d - d.mean(axis=1, keepdims=True)
    hist = adj[t - 63:t, j]
    return adj[t, j] / np.std(hist, ddof=1)


# ---------------------------------------------------------------- market value


def test_market_value_anchor_and_growth():
    T, N = 10, 2
    mc = np.full((T, N), np.nan)
    mc[2:5, 0] = 100.0
    mc[5:, 0] = 200.0
    mc[3:, 1] = -5.0                         # non-positive -> NaN
    oc = np.full((T, N), 0.01)
    v = make_view(T=T, N=N, mcap=mc, ret_oc=oc)
    m = market_value(v)
    assert np.isnan(m[:2, 0]).all()
    assert m[2, 0] == pytest.approx(100.0 * 1.01, rel=1e-5)          # return of the first usable session included
    assert m[4, 0] == pytest.approx(100.0 * 1.01 ** 3, rel=1e-5)
    assert m[5, 0] == pytest.approx(200.0 * 1.01, rel=1e-5)          # new filing re-anchors
    assert m[9, 0] == pytest.approx(200.0 * 1.01 ** 5, rel=1e-5)
    assert np.isnan(m[:, 1]).all()


# ---------------------------------------------------------------- events


def test_event_only_in_low_turnover_half_with_hand_z():
    T, N, t = 160, 6, 120
    oc = np.random.default_rng(3).normal(0.0, 0.01, (T, N))
    oc[t, 0] = 0.08
    oc[t, 5] = 0.08                          # stock 5 is in the high-turnover half
    ea = np.zeros((T, N))
    ea[t, 0] = ea[t, 5] = 1.0
    v = make_view(T=T, N=N, ret_oc=oc, ea=ea)
    rows, cols, z = release_events(v, PARAMS)
    assert rows.tolist() == [t] and cols.tolist() == [0]
    assert z[0] == pytest.approx(naive_z(v, t, 0), rel=1e-4)
    assert z[0] > 2.0


def test_rank_uses_previous_session_and_threshold():
    T, N, t = 160, 6, 120
    oc = np.random.default_rng(3).normal(0.0, 0.01, (T, N))
    oc[t, 0] = 0.08
    ea = np.zeros((T, N))
    ea[t, 0] = 1.0
    dv = np.tile((np.arange(N) + 1.0) * 1e6, (T, 1))
    dv[t, 0] = 1e12                          # release-session volume must not enter the rank
    v = make_view(T=T, N=N, ret_oc=oc, ea=ea, dv=dv)
    rows, cols, z = release_events(v, PARAMS)
    assert cols.tolist() == [0]
    hi = dict(PARAMS, z_threshold=float(z[0]) + 0.01)
    assert release_events(v, hi)[0].size == 0
    dv2 = dv.copy()
    dv2[t - 1, 0] = 1e12                     # ... but the window up to t-1 does (median moves only if many rows)
    dv2[t - 40:t, 0] = 1e12
    v2 = make_view(T=T, N=N, ret_oc=oc, ea=ea, dv=dv2)
    assert release_events(v2, PARAMS)[0].size == 0


def test_negative_event_and_short_history():
    T, N, t = 160, 6, 120
    oc = np.random.default_rng(3).normal(0.0, 0.01, (T, N))
    oc[t, 1] = -0.08
    oc[30, 2] = 0.08
    ea = np.zeros((T, N))
    ea[t, 1] = 1.0
    ea[30, 2] = 1.0                          # only 30 past returns -> no sigma -> no event
    v = make_view(T=T, N=N, ret_oc=oc, ea=ea)
    rows, cols, z = release_events(v, PARAMS)
    assert rows.tolist() == [t] and cols.tolist() == [1] and z[0] < -2.0


def test_missing_mcap_and_nonmember_skip_event():
    T, N, t = 160, 6, 120
    oc = np.random.default_rng(3).normal(0.0, 0.01, (T, N))
    oc[t, 0] = 0.08
    ea = np.zeros((T, N))
    ea[t, 0] = 1.0
    mc = np.full((T, N), 1e9)
    mc[:, 0] = np.nan
    assert release_events(make_view(T=T, N=N, ret_oc=oc, ea=ea, mcap=mc), PARAMS)[0].size == 0
    uni = np.ones((T, N), dtype=bool)
    uni[t - 1, 0] = False                    # no rank on t-1
    assert release_events(make_view(T=T, N=N, ret_oc=oc, ea=ea, uni=uni), PARAMS)[0].size == 0


def test_missing_input_raises():
    v = make_view(T=80, N=4)
    v.extras.pop("ea_reaction_day")
    with pytest.raises(KeyError):
        target_weights(v, PARAMS)


# ---------------------------------------------------------------- book


def _book_view(t, N=6, extra_ea=()):
    T = 200
    oc = np.random.default_rng(3).normal(0.0, 0.01, (T, N))
    oc[t, 0] = 0.08
    ea = np.zeros((T, N))
    ea[t, 0] = 1.0
    for r in extra_ea:
        ea[r, 0] = 1.0
        oc[r, 0] = 0.08
    return make_view(T=T, N=N, ret_oc=oc, ea=ea)


def _core_at(v, t):
    ms = np.asarray(period_starts(v.dates, "M"))
    if ms.dtype != bool:
        m = np.zeros(len(v.dates), dtype=bool)
        m[ms] = True
        ms = m
    last = np.nonzero(ms[:t + 1])[0][-1]
    mc = market_value(v)[last]
    return mc / mc.sum()


@pytest.mark.parametrize("h", [3, 5, 7])
def test_slot_window_and_weights(h):
    dates = synthetic().dates[:200]
    t = quiet_event_row(dates, 120, 8)
    v = _book_view(t)
    w = target_weights(v, dict(PARAMS, hold_days=h))
    core = _core_at(v, t)
    assert np.isnan(w[t - 1]).all()          # no change before the event
    for s in range(t, t + h):
        exp = core * 0.97
        exp[0] += 0.03
        if s == t:
            np.testing.assert_allclose(w[s], exp, rtol=1e-9)
        else:
            assert np.isnan(w[s]).all()      # repeated targets
    np.testing.assert_allclose(w[t + h], core, rtol=1e-9)   # exit at the open after hold_days sessions
    assert np.nanmax(np.nansum(w, axis=1)) <= 1.0 + 1e-12
    assert np.nanmin(w) >= 0.0


def test_month_start_rows_are_full_core_and_gross_one():
    v = _book_view(150)
    w = target_weights(v, PARAMS)
    dec = ~np.isnan(w).all(axis=1)
    assert dec.sum() >= 5
    np.testing.assert_allclose(np.nansum(w[dec], axis=1), 1.0, rtol=1e-9)


def test_second_release_does_not_extend():
    dates = synthetic().dates[:200]
    t = quiet_event_row(dates, 120, 10)
    v_one = _book_view(t)
    v_two = _book_view(t, extra_ea=(t + 2,))
    assert release_events(v_two, PARAMS)[0].tolist() == [t, t + 2]
    h = PARAMS["hold_days"]
    w_two = target_weights(v_two, PARAMS)
    # rows up to the exit of the first slot are identical (the second release's return moves later market values)
    np.testing.assert_array_equal(target_weights(v_one, PARAMS)[:t + h + 1], w_two[:t + h + 1])
    assert np.isnan(w_two[t + 1:t + h]).all()


def test_leaving_universe_closes_slot():
    dates = synthetic().dates[:200]
    t = quiet_event_row(dates, 120, 8)
    T, N = 200, 6
    oc = np.random.default_rng(3).normal(0.0, 0.01, (T, N))
    oc[t, 0] = 0.08
    ea = np.zeros((T, N))
    ea[t, 0] = 1.0
    uni = np.ones((T, N), dtype=bool)
    uni[t + 2:, 0] = False
    v = make_view(T=T, N=N, ret_oc=oc, ea=ea, uni=uni)
    w = target_weights(v, PARAMS)
    assert w[t, 0] > 0.03
    assert w[t + 2, 0] == 0.0
    assert np.nansum(w[t + 2]) == pytest.approx(1.0)
    assert np.all(np.nan_to_num(w[t + 2:, 0]) == 0.0)


def test_slot_cap_scales_to_thirty_percent():
    dates = synthetic().dates[:200]
    t = quiet_event_row(dates, 120, 8)
    T, N = 200, 30
    oc = np.random.default_rng(5).normal(0.0, 0.01, (T, N))
    ea = np.zeros((T, N))
    oc[t, :12] = 0.09                        # 12 low-turnover names with large positive reactions
    ea[t, :12] = 1.0
    v = make_view(T=T, N=N, ret_oc=oc, ea=ea)
    assert release_events(v, PARAMS)[1].tolist() == list(range(12))
    w = target_weights(v, PARAMS)
    core = _core_at(v, t)
    exp = core * 0.70
    exp[:12] += 0.30 / 12
    np.testing.assert_allclose(w[t], exp, rtol=1e-9)
    assert np.nansum(w[t]) <= 1.0 + 1e-12


def test_weights_on_synthetic_market_are_valid():
    v = make_view(T=400, N=12, seed=9,
                  ea=(np.random.default_rng(2).random((400, 12)) < 0.05).astype(float))
    w = target_weights(v, PARAMS)
    assert w.shape == (400, 12)
    assert np.nanmin(w) >= 0.0
    assert np.nanmax(np.nansum(w, axis=1)) <= 1.0 + 1e-12
