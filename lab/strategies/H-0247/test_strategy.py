import numpy as np
import pytest
from lab.framework.data import DataView

from strategy import target_weights, PARAMS
from strategy import compute_events, build_book, market_adjusted, peers_matrix, SLOT_W

T = 420
N = 12
T0 = 400                     # event row of instrument 0
R0 = T0 - 249                # its last-year reaction session
PEER_SESS = (T0 - 30, T0 - 20, T0 - 10)


def make_view(ea=None, r_extra=None, uni=None, ret_seed=1):
    rng = np.random.default_rng(ret_seed)
    f = rng.normal(0, 0.01, size=(T, 3))
    noise = rng.normal(0, 0.004, size=(T, N))
    grp = np.arange(N) // 4                       # groups {0..3}, {4..7}, {8..11}
    r = f[:, grp] + noise
    # inside W of T0: every session except the peer-release ones has the same return for all
    # stocks, so e = 0 there and TS_other = 0
    for s in range(T0 - 39, T0 + 1):
        if s not in PEER_SESS:
            r[s, :] = 0.001
    for s in PEER_SESS:
        r[s, 0] += 0.05                           # instrument 0 rises on its peers' releases
    if r_extra is not None:
        r = r + r_extra
    if ea is None:
        ea = np.zeros((T, N), dtype=np.float32)
        ea[R0, 0] = 1.0
        ea[PEER_SESS[0], 1] = 1.0
        ea[PEER_SESS[1], 2] = 1.0
        ea[PEER_SESS[2], 3] = 1.0
    if uni is None:
        uni = np.ones((T, N), dtype=bool)
    dates = np.arange(10957, 10957 + T).astype("datetime64[D]")
    names = tuple("E%d" % (i + 1) for i in range(N))
    ones = np.ones((T, N), dtype=bool)
    return DataView(
        dates=dates, instruments=names, asset_class=tuple("us_equity" for _ in names),
        ret_co=np.zeros((T, N)), ret_oc=r, tradable=ones.copy(), listed=ones.copy(),
        delisting=np.zeros((T, N), dtype=bool), close=np.full((T, N), 10.0),
        dollar_volume=np.full((T, N), 1e8), universe=uni, extras={"ea_reaction_day": ea},
        series={}, cash_ret=np.zeros(T),
    )


def default_params(**kw):
    p = dict(PARAMS)
    p.update(kw)
    return p


def test_peers_are_the_return_group():
    d = make_view()
    e = market_adjusted(d)
    P = peers_matrix(e[T0 - 251:T0 + 1], 3)
    assert set(np.flatnonzero(P[0])) == {1, 2, 3}
    assert set(np.flatnonzero(P[5])) == {4, 6, 7}
    assert not P.diagonal().any()


def test_event_and_book_on_known_rows():
    d = make_view()
    ev, side = compute_events(d, default_params(peers_k=3))
    assert ev[T0, 0] and side[T0, 0] == -1.0          # rose on peers' releases -> short
    assert ev.sum() == 1                               # nobody else is due
    w = target_weights(d, default_params(peers_k=3))
    assert np.all(w[:T0] == 0)
    for t in range(T0, T0 + 5):
        assert w[t, 0] == pytest.approx(-SLOT_W)
        assert np.allclose(w[t, 1:], SLOT_W / 11)     # hedge over the other 11 members
        assert w[t].sum() == pytest.approx(0.0)
    assert np.all(w[T0 + 5:] == 0)                    # closes at the open of T0 + 6


def test_falling_stock_is_long():
    extra = np.zeros((T, N))
    for s in PEER_SESS:
        extra[s, 0] = -0.10
    ev, side = compute_events(make_view(r_extra=extra), default_params(peers_k=3))
    assert ev[T0, 0] and side[T0, 0] == 1.0


def test_own_release_in_window_blocks():
    ea = np.zeros((T, N), dtype=np.float32)
    ea[R0, 0] = 1.0
    ea[PEER_SESS[0], 1] = 1.0
    ea[PEER_SESS[1], 2] = 1.0
    ea[PEER_SESS[2], 3] = 1.0
    ea[T0 - 5, 0] = 1.0
    ev, _ = compute_events(make_view(ea=ea), default_params(peers_k=3))
    assert not ev[T0, 0]


def test_no_coverage_is_never_an_event():
    ea = np.zeros((T, N), dtype=np.float32)
    ea[R0, 0] = 1.0
    ea[PEER_SESS[0], 1] = 1.0
    ea[PEER_SESS[1], 2] = 1.0
    ea[PEER_SESS[2], 3] = 1.0
    ea[R0 + 1:, 0] = np.nan
    ev, _ = compute_events(make_view(ea=ea), default_params(peers_k=3))
    assert not ev.any()


def test_large_other_session_move_blocks():
    extra = np.zeros((T, N))
    extra[T0 - 5, 0] = 0.2
    ev, _ = compute_events(make_view(r_extra=extra), default_params(peers_k=3))
    assert not ev[T0, 0]


def test_params_change_output():
    d = make_view()
    base = target_weights(d, default_params(peers_k=3))
    # one peer releases on only one session -> n_peer = 1 < 2
    assert not np.array_equal(base, target_weights(d, default_params(peers_k=1)))
    assert np.all(target_weights(d, default_params(peers_k=1)) == 0)
    assert np.all(target_weights(d, default_params(peers_k=3, z_min=1e6)) == 0)


def test_universe_exit_and_no_reopen_and_gross():
    Tn, Nn = 12, 30
    uni = np.ones((Tn, Nn), dtype=bool)
    event = np.zeros((Tn, Nn), dtype=bool)
    side = np.zeros((Tn, Nn))
    event[1, 0] = True; side[1, 0] = 1.0
    event[3, 0] = True; side[3, 0] = -1.0       # already holding: ignored
    uni[4, 0] = False                            # leaves the universe: slot ends
    W = build_book(event, side, uni)
    assert W[1, 0] == pytest.approx(SLOT_W) and W[3, 0] == pytest.approx(SLOT_W)
    assert W[4, 0] == 0 and W[5, 0] == 0
    # many slots at once: gross scaled to 1
    event2 = np.zeros((Tn, Nn), dtype=bool)
    event2[2, :20] = True
    side2 = np.ones((Tn, Nn))
    W2 = build_book(event2, side2, uni)
    assert np.abs(W2[2]).sum() == pytest.approx(1.0)
    assert W2[2, 0] > 0 and W2[2, 25] < 0
    assert np.all(np.abs(W2).sum(axis=1) <= 1.0 + 1e-12)


def test_point_in_time_truncation():
    d = make_view()
    full = target_weights(d, default_params(peers_k=3))
    cut = T0 + 2
    dc = DataView(
        dates=d.dates[:cut], instruments=d.instruments, asset_class=d.asset_class,
        ret_co=d.ret_co[:cut], ret_oc=d.ret_oc[:cut], tradable=d.tradable[:cut], listed=d.listed[:cut],
        delisting=d.delisting[:cut], close=d.close[:cut], dollar_volume=d.dollar_volume[:cut],
        universe=d.universe[:cut], extras={"ea_reaction_day": d.extras["ea_reaction_day"][:cut]},
        series={}, cash_ret=d.cash_ret[:cut],
    )
    part = target_weights(dc, default_params(peers_k=3))
    assert np.array_equal(full[:cut], part)
