import numpy as np
import pytest

from strategy import target_weights, PARAMS, event_core, build_book, reaction_z


# ---------------------------------------------------------------- helpers
def _ffill(W):
    out = np.zeros(W.shape)
    cur = np.zeros(W.shape[1])
    for t in range(W.shape[0]):
        m = np.isfinite(W[t])
        cur = cur.copy()
        cur[m] = W[t, m]
        out[t] = cur
    return out


T_EV = 400
T0 = 350


def _event_inputs():
    rng = np.random.default_rng(7)
    N = 7
    ret_co = np.zeros((T_EV, N))
    ret_oc = rng.normal(0.0, 0.01, (T_EV, N))
    valid = np.ones((T_EV, N), dtype=bool)
    member = np.ones((T_EV, N), dtype=bool)
    tradable = np.ones((T_EV, N), dtype=bool)
    ea = np.zeros((T_EV, N))
    rel = {
        0: [60, 161, 224, 287, T0],        # unscheduled, established, history ok -> event +1
        1: [98, 161, 224, 287, T0],        # release a year earlier (98 in 88..108) -> scheduled
        2: [60, 161, 224, 287, T0],        # unscheduled, down move -> event -1
        3: [60, 161, 224, 287, T0 - 3, T0],  # duplicate (release at t-3) -> no event
        4: [161, 224, 287, T0],            # no 2.02 history before t-242 -> no event
        5: [60, 224, T0],                  # only 2 releases in t-300..t-11 -> not established
        6: [],                             # never files
    }
    for j, rows in rel.items():
        ea[rows, j] = 1.0
    move = {0: 0.10, 1: 0.10, 2: -0.10, 3: 0.10, 4: 0.10, 5: 0.10}
    for j, m in move.items():
        ret_oc[T0, j] = m
    ret_oc[T0 - 3, 3] = 0.0                      # the duplicate's own release is a quiet session
    return ret_co, ret_oc, valid, member, tradable, ea


# ---------------------------------------------------------------- reaction z
def test_reaction_z_matches_direct_computation():
    ret_co, ret_oc, valid, member, tradable, ea = _event_inputs()
    z = reaction_z(ret_co, ret_oc, valid, member)
    r = (1 + ret_co) * (1 + ret_oc) - 1
    adj = r - r.mean(axis=1, keepdims=True)
    for t in (100, 200, T0):
        for j in (0, 2, 6):
            sig = np.std(adj[t - 63:t, j], ddof=1)
            assert z[t, j] == pytest.approx(adj[t, j] / sig, rel=1e-9)
    # fewer than 40 valid values in t-63..t-1 -> NaN
    assert np.all(np.isnan(z[:40]))
    assert np.isfinite(z[40, 0])


def test_reaction_z_needs_40_valid_values():
    ret_co, ret_oc, valid, member, tradable, ea = _event_inputs()
    valid[T0 - 30:T0, 0] = False                 # only 33 valid values remain in the window
    z = reaction_z(ret_co, ret_oc, valid, member)
    assert np.isnan(z[T0, 0])
    valid[T0 - 23:T0, 0] = True                  # 63 - 7 = 56 valid -> ok
    valid[T0 - 30:T0 - 23, 0] = False
    z = reaction_z(ret_co, ret_oc, valid, member)
    assert np.isfinite(z[T0, 0])


def test_market_mean_uses_members_only():
    ret_co, ret_oc, valid, member, tradable, ea = _event_inputs()
    member2 = member.copy()
    member2[:, 6] = False
    ret_oc2 = ret_oc.copy()
    ret_oc2[:, 6] = 5.0                          # absurd non-member returns must not move the mean
    z1 = reaction_z(ret_co, ret_oc, valid, member2)
    z2 = reaction_z(ret_co, ret_oc2, valid, member2)
    assert np.allclose(z1[:, :6], z2[:, :6], equal_nan=True)


# ---------------------------------------------------------------- events
def test_event_conditions():
    ret_co, ret_oc, valid, member, tradable, ea = _event_inputs()
    mask, side = event_core(ret_co, ret_oc, valid, member, tradable, ea, 2.0)
    rows, cols = np.nonzero(mask)
    assert set(zip(rows.tolist(), cols.tolist())) == {(T0, 0), (T0, 2)}
    assert side[T0, 0] == 1.0 and side[T0, 2] == -1.0


def test_nan_flag_counts_as_zero():
    ret_co, ret_oc, valid, member, tradable, ea = _event_inputs()
    ea2 = ea.copy()
    ea2[ea2 == 0] = np.nan
    m1, _ = event_core(ret_co, ret_oc, valid, member, tradable, ea, 2.0)
    m2, _ = event_core(ret_co, ret_oc, valid, member, tradable, ea2, 2.0)
    assert np.array_equal(m1, m2)


def test_event_requires_member_and_tradable():
    ret_co, ret_oc, valid, member, tradable, ea = _event_inputs()
    member[T0, 0] = False
    tradable[T0, 2] = False
    mask, _ = event_core(ret_co, ret_oc, valid, member, tradable, ea, 2.0)
    assert not mask.any()


def test_year_ago_window_bounds():
    ret_co, ret_oc, valid, member, tradable, ea = _event_inputs()
    # a release exactly at t-242 or t-262 makes it scheduled; at t-241 / t-263 it does not
    for row, expect in ((T0 - 242, False), (T0 - 262, False), (T0 - 241, True), (T0 - 263, True)):
        e = ea.copy()
        e[row, 0] = 1.0
        mask, _ = event_core(ret_co, ret_oc, valid, member, tradable, e, 2.0)
        assert bool(mask[T0, 0]) is expect, row


def test_firm_history_must_cover_year_ago_window():
    ret_co, ret_oc, valid, member, tradable, ea = _event_inputs()
    e = ea.copy()
    e[60, 0] = 0.0                       # first release now at 161 > t-242: window not observable
    e[150, 0] = 1.0                      # keep it established (150, 161, 224, 287)
    mask, _ = event_core(ret_co, ret_oc, valid, member, tradable, e, 2.0)
    assert not mask[T0, 0]
    e[87, 0] = 1.0                       # a release before the window -> observable, unscheduled
    mask, _ = event_core(ret_co, ret_oc, valid, member, tradable, e, 2.0)
    assert mask[T0, 0]


def test_z_threshold_param_changes_events():
    ret_co, ret_oc, valid, member, tradable, ea = _event_inputs()
    m_lo, _ = event_core(ret_co, ret_oc, valid, member, tradable, ea, 2.0)
    m_hi, _ = event_core(ret_co, ret_oc, valid, member, tradable, ea, 1000.0)
    assert m_lo.sum() == 2 and m_hi.sum() == 0


def test_events_point_in_time():
    ret_co, ret_oc, valid, member, tradable, ea = _event_inputs()
    m_full, s_full = event_core(ret_co, ret_oc, valid, member, tradable, ea, 2.0)
    cut = T0 + 1
    m_cut, s_cut = event_core(ret_co[:cut], ret_oc[:cut], valid[:cut], member[:cut],
                              tradable[:cut], ea[:cut], 2.0)
    assert np.array_equal(m_full[:cut], m_cut)
    assert np.array_equal(s_full[:cut], s_cut)


# ---------------------------------------------------------------- book
def _book_inputs(T=30, N=60):
    ev = np.zeros((T, N), dtype=bool)
    side = np.zeros((T, N))
    member = np.ones((T, N), dtype=bool)
    tradable = np.ones((T, N), dtype=bool)
    liq = np.tile(np.arange(1, N + 1, dtype=float), (T, 1))   # column 0 most liquid
    return ev, side, member, tradable, liq


def test_single_slot_and_hedge():
    ev, side, member, tradable, liq = _book_inputs()
    ev[5, 0] = True
    side[5, 0] = 1.0
    W = build_book(ev, side, member, tradable, liq, 5)
    assert np.all(np.isnan(W[:5]))
    assert W[5, 0] == pytest.approx(0.2)
    assert np.allclose(W[5, 1:51], -0.2 / 50)
    assert np.all(np.isnan(W[5, 51:]))          # unchanged zeros are not re-sent
    assert np.all(np.isnan(W[6:10]))            # held, not re-equalised
    E = _ffill(W)
    assert np.allclose(E[10], 0.0)              # closed at the open of t+1+hold
    assert np.allclose(E[9].sum(), 0.0)         # net zero while open
    assert np.all(np.isnan(W[11:]))


def test_hold_days_param():
    ev, side, member, tradable, liq = _book_inputs()
    ev[5, 0] = True
    side[5, 0] = -1.0
    E3 = _ffill(build_book(ev, side, member, tradable, liq, 3))
    E7 = _ffill(build_book(ev, side, member, tradable, liq, 7))
    assert E3[7, 0] == pytest.approx(-0.2) and E3[8, 0] == 0.0
    assert E7[11, 0] == pytest.approx(-0.2) and E7[12, 0] == 0.0
    assert np.allclose(E3[5, 1:51], 0.2 / 50)


def test_gross_cap_scales_everything():
    ev, side, member, tradable, liq = _book_inputs()
    ev[5, :5] = True
    side[5, :5] = 1.0
    W = build_book(ev, side, member, tradable, liq, 5)
    # nominal: 5 x 0.2 long + 1.0 hedge = 2.0 gross -> scale 0.5
    assert np.allclose(W[5, :5], 0.1)
    assert np.allclose(W[5, 5:55], -0.5 / 50)
    assert np.abs(W[5, np.isfinite(W[5])]).sum() == pytest.approx(1.0)


def test_opposite_slots_need_no_hedge():
    ev, side, member, tradable, liq = _book_inputs()
    ev[5, 0] = ev[5, 1] = True
    side[5, 0], side[5, 1] = 1.0, -1.0
    E = _ffill(build_book(ev, side, member, tradable, liq, 5))
    assert E[5, 0] == pytest.approx(0.2) and E[5, 1] == pytest.approx(-0.2)
    assert np.allclose(E[5, 2:], 0.0)


def test_leaving_universe_closes_and_rehedges():
    ev, side, member, tradable, liq = _book_inputs()
    ev[5, 3] = True
    side[5, 3] = 1.0
    member[7, 3] = False
    E = _ffill(build_book(ev, side, member, tradable, liq, 5))
    assert E[6, 3] == pytest.approx(0.2)
    assert np.allclose(E[7], 0.0)


def test_untradable_hedge_name_triggers_recompute():
    ev, side, member, tradable, liq = _book_inputs()
    ev[5, 0] = True
    side[5, 0] = 1.0
    tradable[7, 1] = False
    W = build_book(ev, side, member, tradable, liq, 5)
    E = _ffill(W)
    assert E[7, 1] == 0.0
    assert np.allclose(E[7, 2:52], -0.2 / 50)
    assert E[7].sum() == pytest.approx(0.0)


def test_new_event_restarts_clock_with_new_side():
    ev, side, member, tradable, liq = _book_inputs()
    ev[5, 0] = True
    side[5, 0] = 1.0
    ev[8, 0] = True
    side[8, 0] = -1.0
    E = _ffill(build_book(ev, side, member, tradable, liq, 5))
    assert E[8, 0] == pytest.approx(-0.2)
    assert np.allclose(E[8, 1:51], 0.2 / 50)
    assert E[12, 0] == pytest.approx(-0.2)
    assert np.allclose(E[13], 0.0)


def test_hedge_skips_unranked_and_slot_names():
    ev, side, member, tradable, liq = _book_inputs()
    liq[:, 2] = np.nan
    ev[5, 1] = True
    side[5, 1] = -1.0
    E = _ffill(build_book(ev, side, member, tradable, liq, 5))
    hedge = np.flatnonzero(E[5] > 0)
    assert 1 not in hedge and 2 not in hedge and hedge.size == 50
    assert hedge.max() == 51


# ---------------------------------------------------------------- full pipeline
def test_missing_universe_fails_loudly():
    from lab.framework.data import synthetic
    data = synthetic()                     # no point-in-time universe in this helper market
    assert data.universe is None
    with pytest.raises(ValueError):
        target_weights(data, PARAMS)


def test_book_gross_never_above_one():
    rng = np.random.default_rng(3)
    ev, side, member, tradable, liq = _book_inputs(T=200, N=80)
    ev = rng.random(ev.shape) < 0.03
    side = np.where(rng.random(ev.shape) < 0.6, -1.0, 1.0)
    member = rng.random(member.shape) < 0.95
    ev &= member
    W = build_book(ev, side, member, tradable, liq, 5)
    E = _ffill(W)
    assert np.all(np.abs(E).sum(axis=1) <= 1.0 + 1e-9)
    assert np.allclose(E.sum(axis=1), 0.0, atol=1e-12)     # market-neutral
    assert np.all(E[~member] == 0.0)                       # only members held
