import numpy as np
import pytest

from strategy import target_weights, PARAMS, run_ends, find_events, build_book, TRUSTS


NAN = float("nan")


def test_run_ends_single_and_multi_day_runs():
    #            0  1  2  3  4  5  6  7  8
    anch = np.array([1, 1, 0, 1, 0, 0, 0, 1, 1], dtype=float)
    cnext = np.array([0, 1, 0, 1, 1, 1, 0, 0, 0], dtype=float)
    ends, s0 = run_ends(anch, cnext)
    assert list(np.flatnonzero(ends)) == [2, 6]
    assert s0[2] == 1       # run [2], session before is 1
    assert s0[6] == 3       # run [4,5,6], session before is 3


def test_run_ends_no_anchor_before_and_nan():
    anch = np.array([0, 1, 0, NAN, 0, 1, 1], dtype=float)
    cnext = np.array([0, 0, 1, 1, 0, 0, 0], dtype=float)
    ends, _ = run_ends(anch, cnext)
    # row 0: no session before the run; row 4: run contains a NaN flag
    assert not ends.any()


def _setup(T=8, K=6):
    L = np.zeros((T, K))
    ok = np.ones((T, K), dtype=bool)
    return L, ok


def test_find_events_residual_and_side():
    L, ok = _setup()
    # FXY (col 0) run ends on d=3, s0=1; move of FXY +3%, peers +1%,+1%,+1%,+1%,+1%
    L[3] = [0.03, 0.01, 0.01, 0.01, 0.01, 0.01]
    ends0 = np.zeros(8, dtype=bool)
    ends0[3] = True
    s00 = np.full(8, 1)
    ends1 = np.zeros(8, dtype=bool)
    ev = find_events(L, ok, ok, [ends0, ends1], [s00, s00], [0, 1])
    assert len(ev) == 1
    d, c, s, peers = ev[0]
    assert (d, c, s) == (3, 0, -1.0)
    assert peers == [1, 2, 3, 4, 5]


def test_find_events_excludes_other_marked_and_min_peers():
    L, ok = _setup()
    L[3] = [0.03, -0.02, 0.01, 0.01, 0.01, 0.01]
    ends = np.zeros(8, dtype=bool)
    ends[3] = True
    s0 = np.full(8, 1)
    ev = find_events(L, ok, ok, [ends, ends], [s0, s0], [0, 1])
    assert len(ev) == 2
    assert ev[0][3] == [2, 3, 4, 5] and ev[0][2] == -1.0
    assert ev[1][3] == [2, 3, 4, 5] and ev[1][2] == 1.0
    # only two eligible hedges -> skipped
    ok2 = ok.copy()
    ok2[3, 2] = False
    ok2[3, 3] = False
    ev = find_events(L, ok2, ok2, [ends, ends], [s0, s0], [0, 1])
    assert ev == []
    # j not tradable -> skipped; residual zero -> skipped
    ok3 = ok.copy()
    ok3[3, 0] = False
    assert len(find_events(L, ok3, ok3, [ends, np.zeros(8, bool)], [s0, s0], [0, 1])) == 0
    L0 = np.zeros((8, 6))
    assert find_events(L0, ok, ok, [ends, np.zeros(8, bool)], [s0, s0], [0, 1]) == []


def test_find_events_late_listing_peer_ignored():
    L, ok = _setup()
    L[3] = [0.03, 0.01, 0.01, 0.01, 0.01, 0.5]
    ok_prev = ok.copy()
    ok_prev[1, 5] = False   # FXF not listed at the close before the run
    ends = np.zeros(8, dtype=bool)
    ends[3] = True
    s0 = np.full(8, 1)
    ev = find_events(L, ok, ok_prev, [ends, np.zeros(8, bool)], [s0, s0], [0, 1])
    assert ev[0][3] == [1, 2, 3, 4]
    assert ev[0][2] == -1.0


def test_build_book_hold_and_scaling():
    ev = [(2, 0, -1.0, [1, 2, 3, 4, 5]), (4, 1, 1.0, [2, 3, 4, 5])]
    W = build_book(ev, 10, 6, 3)
    assert np.allclose(W[:2], 0)
    assert np.allclose(W[2], [-0.5, 0.1, 0.1, 0.1, 0.1, 0.1])
    assert np.allclose(W[3], W[2])
    # row 4: both active, each scaled 1/2
    exp = 0.5 * np.array([-0.5, 0.1, 0.1, 0.1, 0.1, 0.1]) + 0.5 * np.array([0, 0.5, -0.125, -0.125, -0.125, -0.125])
    assert np.allclose(W[4], exp)
    assert np.allclose(W[5], [0, 0.5, -0.125, -0.125, -0.125, -0.125])
    assert np.allclose(W[6], W[5])
    assert np.allclose(W[7:], 0)
    assert np.all(np.abs(W).sum(axis=1) <= 1 + 1e-12)
    assert np.allclose(W.sum(axis=1), 0)
    # hold_days changes the length
    W5 = build_book(ev, 10, 6, 5)
    assert np.count_nonzero(np.abs(W5).sum(axis=1)) > np.count_nonzero(np.abs(W).sum(axis=1))


def test_params():
    assert PARAMS == {"hold_days": 5}
    assert TRUSTS == ("FXY", "FXA", "FXE", "FXB", "FXC", "FXF")
