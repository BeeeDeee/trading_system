import numpy as np
import pytest

from lab.framework.data import DataView
from strategy import PARAMS, target_weights, filing_events

T = 600


def _view(rev, assets, ea, uni, listed=None, tradable=None, n_rows=None):
    n_rows = T if n_rows is None else n_rows
    N = rev.shape[1]
    if listed is None:
        listed = np.ones((T, N), dtype=bool)
    if tradable is None:
        tradable = np.ones((T, N), dtype=bool)
    s = slice(0, n_rows)
    return DataView(
        dates=(np.arange(T) + 12000).astype("datetime64[D]")[s],
        instruments=tuple("E%d" % (i + 1) for i in range(N)),
        asset_class=tuple("us_equity" for _ in range(N)),
        ret_co=np.zeros((T, N))[s],
        ret_oc=np.zeros((T, N))[s],
        tradable=tradable[s],
        listed=listed[s],
        delisting=np.zeros((T, N), dtype=bool)[s],
        close=np.ones((T, N))[s],
        dollar_volume=np.ones((T, N))[s],
        universe=uni[s],
        extras={"sf1_arq_revenue": rev[s].astype(np.float32),
                "sf1_arq_assets": assets[s].astype(np.float32),
                "ea_reaction_day": ea[s].astype(np.float32)},
        series={},
        cash_ret=np.zeros(T)[s],
    )


def _set_filing(rev, j, row):
    """New as-reported revenue value from `row` on (a filing session at `row`)."""
    rev[row:, j] = row + 1.0


def _scenario(N=10):
    rev = np.full((T, N), np.nan)
    assets = np.full((T, N), np.nan)
    ea = np.zeros((T, N))
    ea[:5] = np.nan                                     # before first EDGAR filing
    uni = np.ones((T, N), dtype=bool)
    # stock 0: lag 10 then lag 15 (F 258 rows later) -> D = +5 -> LATE at 278
    ea[10, 0] = 1; _set_filing(rev, 0, 20)
    ea[263, 0] = 1; _set_filing(rev, 0, 278)
    # stock 1: lag 20 then lag 7 -> D = -13 -> EARLY at 270
    ea[10, 1] = 1; _set_filing(rev, 1, 30)
    ea[263, 1] = 1; _set_filing(rev, 1, 270)
    # stock 2: as stock 1, plus an assets change at 268: 268 has lag 5 (D = -15, EARLY), 270 has no lag
    ea[10, 2] = 1; _set_filing(rev, 2, 30)
    ea[263, 2] = 1; _set_filing(rev, 2, 270)
    assets[268:, 2] = 5.0
    # stock 3: release 50 sessions before the filing -> no lag
    ea[10, 3] = 1; _set_filing(rev, 3, 30)
    ea[220, 3] = 1; _set_filing(rev, 3, 270)
    # stock 4: previous filing 285 sessions earlier -> no reference
    ea[10, 4] = 1; _set_filing(rev, 4, 20)
    ea[290, 4] = 1; _set_filing(rev, 4, 305)
    # stock 5: as stock 1 but not a LIQ-500 member on F
    ea[10, 5] = 1; _set_filing(rev, 5, 30)
    ea[263, 5] = 1; _set_filing(rev, 5, 270)
    uni[270, 5] = False
    return rev, assets, ea, uni


def test_events_by_hand():
    rev, assets, ea, uni = _scenario()
    early, late = filing_events(_view(rev, assets, ea, uni), PARAMS)
    assert list(zip(*np.nonzero(early))) == [(268, 2), (270, 1)]
    assert list(zip(*np.nonzero(late))) == [(278, 0)]


def test_delay_param():
    rev, assets, ea, uni = _scenario()
    v = _view(rev, assets, ea, uni)
    early, late = filing_events(v, dict(PARAMS, delay_sessions=8))
    assert not late.any()                               # D = 5 < 8
    assert early.sum() == 2
    early, late = filing_events(v, dict(PARAMS, delay_sessions=3))
    assert late[278, 0]
    early, late = filing_events(v, dict(PARAMS, delay_sessions=14))
    assert list(zip(*np.nonzero(early))) == [(268, 2)]  # D = -15 only


def test_value_to_nan_is_not_a_filing_and_untradable_blocks():
    rev, assets, ea, uni = _scenario()
    rev[400:, 1] = np.nan                               # stale-out is not a filing
    trad = np.ones((T, rev.shape[1]), dtype=bool)
    trad[278, 0] = False
    early, late = filing_events(_view(rev, assets, ea, uni, tradable=trad), PARAMS)
    assert not late.any()
    assert early.sum() == 2


def test_book_weights_by_hand():
    rev, assets, ea, uni = _scenario()
    w = target_weights(_view(rev, assets, ea, uni), PARAMS)
    others = lambda excl: [j for j in range(10) if j not in excl]
    # row 268: long stock 2 (0.1), basket of the 9 others
    assert w[268, 2] == pytest.approx(0.1)
    assert np.allclose(w[268, others([2])], -0.1 / 9)
    # row 270: long 1 and 2, stock 5 not a member: basket of 7
    assert w[270, 1] == pytest.approx(0.1) and w[270, 2] == pytest.approx(0.1)
    assert w[270, 5] == 0
    assert np.allclose(w[270, others([1, 2, 5])], -0.2 / 7)
    # row 273: stock 2 exited after 5 rows (268..272), stock 1 still held
    assert w[273, 1] == pytest.approx(0.1)
    assert np.allclose(w[273, others([1])], -0.1 / 9)
    # rows 275..277 flat, 278: short stock 0, long basket
    assert np.all(w[275:278] == 0)
    assert w[278, 0] == pytest.approx(-0.1)
    assert np.allclose(w[278, 1:], 0.1 / 9)
    assert np.all(w[283:] == 0) and np.all(w[:268] == 0)
    assert np.abs(w).sum(axis=1).max() <= 1.0 + 1e-9
    assert np.allclose(w.sum(axis=1), 0.0)              # dollar-neutral with one side + basket


def test_hold_param():
    rev, assets, ea, uni = _scenario()
    w = target_weights(_view(rev, assets, ea, uni), dict(PARAMS, hold_days=3))
    assert w[280, 0] == pytest.approx(-0.1)
    assert np.all(w[281:] == 0)
    w7 = target_weights(_view(rev, assets, ea, uni), dict(PARAMS, hold_days=7))
    assert w7[284, 0] == pytest.approx(-0.1) and np.all(w7[285:] == 0)


def test_universe_exit_closes_and_does_not_reopen():
    rev, assets, ea, uni = _scenario()
    uni[272, 1] = False
    w = target_weights(_view(rev, assets, ea, uni), PARAMS)
    assert w[271, 1] == pytest.approx(0.1)
    assert w[272, 1] == 0 and w[273, 1] == 0 and w[274, 1] == 0


def test_caps_and_both_sides():
    N = 20
    rev = np.full((T, N), np.nan)
    assets = np.full((T, N), np.nan)
    ea = np.zeros((T, N))
    uni = np.ones((T, N), dtype=bool)
    for j in range(7):                                  # 7 EARLY on row 270
        ea[10, j] = 1; _set_filing(rev, j, 30)
        ea[263, j] = 1; _set_filing(rev, j, 270)
    w = target_weights(_view(rev, assets, ea, uni), PARAMS)
    assert np.allclose(w[270, :7], 0.5 / 7)             # side gross cap 0.5
    assert np.allclose(w[270, 7:], -0.5 / 13)
    assert np.abs(w[270]).sum() == pytest.approx(1.0)
    # add one LATE on the same row: both sides present, no basket
    ea[10, 7] = 1; _set_filing(rev, 7, 20)
    ea[263, 7] = 1; _set_filing(rev, 7, 278 - 8)        # F = 270, lag 7 vs ref 10 -> D = -3: not an event
    ea[255, 8] = 1; ea[10, 8] = 1; _set_filing(rev, 8, 20); _set_filing(rev, 8, 270)  # lag 15 vs 10 -> LATE
    w = target_weights(_view(rev, assets, ea, uni), PARAMS)
    assert w[270, 8] == pytest.approx(-0.1)             # name cap 0.10 (1/1 capped)
    assert np.allclose(w[270, :7], 0.5 / 7)
    assert np.all(w[270, 9:] == 0) and w[270, 7] == 0


def test_point_in_time_truncation():
    rev, assets, ea, uni = _scenario()
    full = target_weights(_view(rev, assets, ea, uni), PARAMS)
    for cut in (25, 269, 270, 271, 279, 300):
        part = target_weights(_view(rev, assets, ea, uni, n_rows=cut), PARAMS)
        assert np.array_equal(part, full[:cut])


def test_missing_input_raises():
    rev, assets, ea, uni = _scenario()
    v = _view(rev, assets, ea, uni)
    del v.extras["sf1_arq_assets"]
    with pytest.raises(KeyError):
        target_weights(v, PARAMS)
