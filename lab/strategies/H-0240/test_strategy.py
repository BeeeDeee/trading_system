import numpy as np
import pytest

from strategy import target_weights, PARAMS, reclaim_events, build_book, trailing_quote_volume
from strategy import _rolling_max_prev


def _ev(c, uni=None, dd=0.4, lb=5):
    c = np.asarray(c, dtype=float).reshape(-1, 1)
    if uni is None:
        uni = np.ones_like(c, dtype=bool)
    return reclaim_events(c, uni, dd, lookback=lb)[:, 0]


def test_params_match_card():
    assert PARAMS == {"drawdown_min": 0.4, "hold_days": 182}


def test_rolling_max_prev_matches_brute_force():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(800, 3))
    for n in (5, 30, 365):
        m = _rolling_max_prev(x, n)
        for t in range(n, 800, 37):
            assert np.allclose(m[t], x[t - n:t].max(axis=0))


def test_basic_reclaim_after_drawdown():
    # window rows 1..5 at t=6: H=10 (row 1), L=5 <= 6, close 11 > 10 -> event
    c = [5, 10, 7, 5, 8, 9, 11, 12]
    e = _ev(c)
    assert e.tolist() == [False] * 6 + [True, False]   # t=7: own high 11, no drawdown since


def test_drawdown_param_changes_event():
    c = [5, 10, 7, 5, 8, 9, 11, 12]
    assert _ev(c, dd=0.4)[6]
    assert not _ev(c, dd=0.6)[6]      # needs L <= 4


def test_drawdown_measured_from_last_high():
    # H=10 occurs at rows 1 and 3; the dip to 5 lies before the last occurrence -> no event
    assert not _ev([1, 10, 5, 10, 8, 9, 11])[6]
    # only one high at row 1, dip after it -> event
    assert _ev([1, 10, 5, 7, 8, 9, 11])[6]


def test_gap_or_outside_universe_blocks_event():
    c = [5, 10, 7, np.nan, 8, 9, 11]
    assert not _ev(c)[6]
    c = [5, 10, 7, 5, 8, 9, 11]
    u = np.ones((7, 1), dtype=bool)
    u[6] = False
    assert not _ev(c, uni=u)[6]
    c = [5, 10, 7, 5, 8, 9, np.nan]
    assert not _ev(c).any()


def test_short_history_has_no_events():
    assert not _ev([5, 10, 5, 11], lb=5).any()
    c = np.ones((100, 2))
    assert not reclaim_events(c, np.ones((100, 2), bool), 0.4).any()   # 365 default lookback


def test_trailing_quote_volume():
    q = np.array([[1.0], [2.0], [np.nan], [4.0]])
    assert trailing_quote_volume(q, n=2)[:, 0].tolist() == [1.0, 3.0, 2.0, 4.0]


def _book(ev, uni=None, close=None, qv=None, hold=3, start=5):
    T, N = ev.shape
    if uni is None:
        uni = np.ones((T, N), bool)
    if close is None:
        close = np.ones((T, N))
    if qv is None:
        qv = np.ones((T, N))
    days = np.arange(T) + start          # day 5 = 1970-01-06, a Tuesday; row 6 is a Monday
    return build_book(ev, uni, close, qv, days, 0, hold)


def test_book_entry_exit_and_weekly_reset():
    ev = np.zeros((10, 3), bool)
    ev[1, 1] = True
    W = _book(ev, hold=3)
    assert W[0].tolist() == [1.0, 0.0, 0.0]
    assert np.allclose(W[1], [0.95, 0.05, 0.0])
    assert np.isnan(W[2]).all() and np.isnan(W[3]).all()
    assert W[4].tolist() == [1.0, 0.0, 0.0]               # age 3 days reached
    assert np.isnan(W[5]).all()
    assert W[6].tolist() == [1.0, 0.0, 0.0]               # Monday reset row
    W2 = _book(ev, hold=4)                                 # hold param moves the exit
    assert np.isnan(W2[4]).all() and W2[5].tolist() == [1.0, 0.0, 0.0]


def test_repeat_event_ignored_and_core_event_ignored():
    ev = np.zeros((10, 3), bool)
    ev[1, 1] = True
    ev[2, 1] = True      # already held: ignored, does not extend
    ev[2, 0] = True      # core: no slot
    W = _book(ev, hold=3)
    assert np.isnan(W[2]).all()
    assert W[4].tolist() == [1.0, 0.0, 0.0]


def test_early_exit_on_universe_or_missing_close():
    ev = np.zeros((10, 3), bool)
    ev[1, 1] = True
    ev[1, 2] = True
    uni = np.ones((10, 3), bool)
    uni[3, 1] = False
    close = np.ones((10, 3))
    close[2, 2] = np.nan
    W = _book(ev, uni=uni, close=close, hold=50)
    assert np.allclose(W[1], [0.9, 0.05, 0.05])
    assert np.allclose(W[2], [0.95, 0.05, 0.0])
    assert np.allclose(W[3], [1.0, 0.0, 0.0])


def test_slot_cap_and_liquidity_priority():
    T, N = 5, 21
    ev = np.zeros((T, N), bool)
    ev[1, 1:] = True                                    # 20 events, 16 slots
    qv = np.tile(np.arange(N, dtype=float), (T, 1))     # higher column = more liquid
    W = _book(ev, qv=qv, hold=50)
    assert np.isclose(W[1, 0], 0.2)
    assert (W[1, 5:] == 0.05).all() and (W[1, 1:5] == 0).all()
    assert np.isclose(W[1].sum(), 1.0)
    ev2 = ev.copy()
    ev2[2, 1] = True                                    # no free slot
    W2 = _book(ev2, qv=qv, hold=50)
    assert np.isnan(W2[2]).all()


def test_core_outside_universe_is_cash():
    ev = np.zeros((4, 2), bool)
    uni = np.ones((4, 2), bool)
    uni[:2, 0] = False
    W = _book(ev, uni=uni)
    assert W[0].tolist() == [0.0, 0.0]
    assert W[2].tolist() == [1.0, 0.0]


def test_gross_and_long_only_random():
    rng = np.random.default_rng(1)
    ev = rng.random((300, 40)) < 0.05
    uni = rng.random((300, 40)) < 0.9
    ev &= uni                                   # reclaim_events only fires on members
    W = _book(ev, uni=uni, qv=rng.random((300, 40)), hold=20)
    d = ~np.isnan(W).all(axis=1)
    assert (W[d] >= 0).all()
    assert (W[d].sum(axis=1) <= 1.0 + 1e-12).all()
    assert (W[d][uni[d] == False] == 0).all()   # only members held
