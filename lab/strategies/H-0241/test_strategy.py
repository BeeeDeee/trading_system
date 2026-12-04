import numpy as np
import pytest

from strategy import target_weights, PARAMS, first_profit_events, build_book

nan = np.nan


def _ev(art_col, arq_col, mem_col=None, L=3):
    art = np.array(art_col, dtype=float)[:, None]
    arq = np.array(arq_col, dtype=float)[:, None]
    mem = np.ones_like(art, dtype=bool) if mem_col is None else np.array(mem_col, dtype=bool)[:, None]
    return first_profit_events(art, arq, mem, L)[:, 0]


def test_event_basic():
    # 3 loss rows then profit: event on row 3 only (carried forward value does not re-fire)
    ev = _ev([-1, -1, -1, 2, 2, 2], [1, 1, 1, 1, 1, 1])
    assert ev.tolist() == [False, False, False, True, False, False]


def test_event_needs_full_window():
    # only 2 loss rows before the profit with L = 3: no event
    ev = _ev([5, -1, -1, 2, 2], [1, 1, 1, 1, 1])
    assert not ev.any()
    # zero counts as a loss (<= 0)
    ev = _ev([0, 0, -1, 2], [1, 1, 1, 1])
    assert ev.tolist() == [False, False, False, True]


def test_event_missing_in_window_blocks():
    ev = _ev([-1, nan, -1, 2], [1, 1, 1, 1])
    assert not ev.any()
    # first rows before lookback full
    ev = _ev([-1, 2], [1, 1])
    assert not ev.any()


def test_event_needs_positive_quarter_and_membership():
    assert not _ev([-1, -1, -1, 2], [1, 1, 1, -1]).any()
    assert not _ev([-1, -1, -1, 2], [1, 1, 1, nan]).any()
    assert not _ev([-1, -1, -1, 2], [1, 1, 1, 1], mem_col=[1, 1, 1, 0]).any()
    # membership in the loss window is not required, only on t
    assert _ev([-1, -1, -1, 2], [1, 1, 1, 1], mem_col=[0, 0, 0, 1])[3]


def test_event_loss_days_param():
    art = [-1, -1, 2, 2]
    assert _ev(art, [1] * 4, L=2)[2]
    assert not _ev(art, [1] * 4, L=3).any()


def _book(events, member=None, delist=None, ms=None, H=3):
    events = np.array(events, dtype=bool)
    T, N = events.shape
    member = np.ones((T, N), bool) if member is None else np.array(member, bool)
    delist = np.zeros((T, N), bool) if delist is None else np.array(delist, bool)
    ms = np.zeros(T, bool) if ms is None else np.array(ms, bool)
    return build_book(events, member, delist, ms, H)


def test_hold_days():
    ev = np.zeros((7, 1), bool)
    ev[1, 0] = True
    W = _book(ev, H=3)
    # held on decision rows 1, 2, 3 (sessions 2, 3, 4), sold at row 4
    assert W[:, 0].tolist() == [0, 0.04, 0.04, 0.04, 0, 0, 0]
    W = _book(ev, H=2)
    assert W[:, 0].tolist() == [0, 0.04, 0.04, 0, 0, 0, 0]


def test_universe_exit_and_delisting():
    ev = np.zeros((6, 2), bool)
    ev[0, :] = True
    mem = np.ones((6, 2), bool)
    mem[2, 0] = False
    mem[3:, 0] = True       # rejoins, but no re-entry for the same event
    dl = np.zeros((6, 2), bool)
    dl[1, 1] = True
    W = _book(ev, member=mem, delist=dl, H=10)
    assert W[:, 0].tolist() == [0.04, 0.04, 0, 0, 0, 0]
    assert W[:, 1].tolist() == [0.04, 0, 0, 0, 0, 0]


def test_cap_and_equal_weights_month_reset():
    T, N = 4, 40
    ev = np.zeros((T, N), bool)
    ev[0, :10] = True          # 10 names: capped at 4 %
    ev[1, 10:40] = True        # 30 more names, mid-month: free capacity 0.6 / 30 = 0.02 < 1/40
    ms = np.array([0, 0, 1, 0], bool)
    W = _book(ev, ms=ms, H=10)
    assert np.allclose(W[0, :10], 0.04) and np.allclose(W[0, 10:], 0)
    assert np.allclose(W[1, :10], 0.04)          # continuing names unchanged
    assert np.allclose(W[1, 10:], 0.02)
    assert np.allclose(W[2], 1 / 40)             # month start: reset to equal
    assert np.allclose(W[3], 1 / 40)
    assert (np.abs(W).sum(1) <= 1 + 1e-12).all()
    assert (W >= 0).all()


def test_exit_without_month_start_keeps_others():
    ev = np.zeros((4, 30), bool)
    ev[0, :] = True
    mem = np.ones((4, 30), bool)
    mem[1, 0] = False
    W = _book(ev, member=mem, H=10)
    assert np.allclose(W[0], 1 / 30)
    assert W[1, 0] == 0 and np.allclose(W[1, 1:], 1 / 30)


def test_new_event_restarts_clock():
    ev = np.zeros((6, 1), bool)
    ev[0, 0] = True
    ev[2, 0] = True
    W = _book(ev, H=2)
    assert W[:, 0].tolist() == [0.04, 0.04, 0.04, 0.04, 0, 0]


def test_params_and_gross_on_random():
    rng = np.random.default_rng(0)
    T, N = 400, 50
    art = rng.normal(0, 1, (T, N))
    # regimes of persistent loss / profit
    sign = np.where(rng.random((T // 50, N)) < 0.5, -1.0, 1.0)
    art = np.abs(art) * np.repeat(sign, 50, axis=0)
    arq = np.abs(rng.normal(0, 1, (T, N)))
    mem = rng.random((T, N)) < 0.95
    ev1 = first_profit_events(art, arq, mem, 20)
    ev2 = first_profit_events(art, arq, mem, 60)
    assert ev1.sum() > ev2.sum() > 0
    ms = np.zeros(T, bool)
    ms[::21] = True
    W1 = build_book(ev1, mem, np.zeros((T, N), bool), ms, 30)
    W2 = build_book(ev1, mem, np.zeros((T, N), bool), ms, 60)
    assert not np.allclose(W1, W2)
    for W in (W1, W2):
        assert (W >= 0).all() and (W.sum(1) <= 1 + 1e-9).all()
    # point-in-time: truncation leaves earlier rows unchanged
    cut = 250
    e_c = first_profit_events(art[:cut], arq[:cut], mem[:cut], 20)
    assert (e_c == ev1[:cut]).all()
    Wc = build_book(e_c, mem[:cut], np.zeros((cut, N), bool), ms[:cut], 30)
    assert np.allclose(Wc, W1[:cut])


def test_end_to_end_on_synthetic_view():
    from lab.framework.data import synthetic
    import dataclasses
    d = synthetic()
    T, N = len(d.dates), len(d.instruments)
    uni = np.ones((T, N), bool) if d.universe is None else np.asarray(d.universe, bool)
    mem = uni
    art = np.full((T, N), -1.0)
    j = int(np.argmax(mem[400]))          # a member on row 400
    art[400:, j] = 3.0
    arq = np.ones((T, N))
    extras = dict(d.extras or {})
    extras["sf1_art_netinc"] = art.astype(np.float32)
    extras["sf1_arq_netinc"] = arq.astype(np.float32)
    d = dataclasses.replace(d, universe=uni, extras=extras)
    p = dict(PARAMS, loss_days=252, hold_days=126)
    W = target_weights(d, p)
    assert W.shape == (T, N)
    assert W[400, j] > 0 and W[399, j] == 0
    assert (W[:, [k for k in range(N) if k != j]] == 0).all()
    assert (W >= 0).all() and (np.nansum(np.abs(W), 1) <= 1 + 1e-9).all()


def test_params_names():
    assert set(PARAMS) == {"hold_days", "loss_days"}
    assert PARAMS["hold_days"] == 252 and PARAMS["loss_days"] == 252
