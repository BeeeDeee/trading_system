import dataclasses

import numpy as np
import pytest

from strategy import target_weights, PARAMS
from strategy import week_end_rows, avg_pct_rank, select_legs, prepare


@dataclasses.dataclass
class FakeView:
    dates: np.ndarray
    instruments: tuple
    universe: np.ndarray
    ret_co: np.ndarray
    ret_oc: np.ndarray
    listed: np.ndarray
    close: np.ndarray
    tradable: np.ndarray
    delisting: np.ndarray


def weekdays(n):
    """n weekday dates starting on the first Monday after the epoch."""
    d = np.arange(4, 4 + 2 * n)
    d = d[(d + 3) % 7 < 5][:n]
    return d.astype("datetime64[D]")


def stationary_view(T=300):
    """15 stocks, three beta terciles (j // 5), position p = j % 5 inside the tercile:
    p=0 never an NR session, p=1,2 NR on rows t % 4 == 1, p=3,4 NR on every down row."""
    N = 15
    t = np.arange(T)
    sign = np.where(t % 2 == 0, 1.0, -1.0)
    x = 0.01 * sign * (1.0 + 0.3 * ((t * 7) % 5) / 5.0)
    beta = 0.5 + 0.05 * np.arange(N)
    r = x[:, None] * beta[None, :]
    pos = np.arange(N) % 5
    nrflag = np.zeros((T, N), dtype=bool)
    nrflag[:, pos >= 3] = True
    nrflag[np.ix_(t % 4 == 1, (pos == 1) | (pos == 2))] = True
    co = np.where(nrflag, 0.002, -0.002)
    oc = (1.0 + r) / (1.0 + co) - 1.0
    ones = np.ones((T, N), dtype=bool)
    return FakeView(
        dates=weekdays(T),
        instruments=tuple("S%02d" % j for j in range(N)),
        universe=ones.copy(),
        ret_co=co,
        ret_oc=oc,
        listed=ones.copy(),
        close=np.full((T, N), 10.0),
        tradable=ones.copy(),
        delisting=np.zeros((T, N), dtype=bool),
    )


def test_week_end_rows_are_fridays():
    d = weekdays(30)
    we = week_end_rows(d)
    days = d.astype(np.int64)
    assert np.array_equal(we, (days + 3) % 7 == 4)
    assert we.sum() == 6


def test_avg_pct_rank_ties():
    pr = avg_pct_rank(np.array([1.0, 2.0, 2.0, 3.0]))
    assert np.allclose(pr, [0.25, 0.625, 0.625, 1.0])
    assert avg_pct_rank(np.zeros(0)).size == 0


def test_selection_by_tercile():
    v = stationary_view()
    uni, valid, r, nr, m = prepare(v)
    t = 299
    lo, sh = select_legs(t, uni, valid, r, nr, m, 21, 0.2)
    assert sorted(lo.tolist()) == [3, 4, 8, 9, 13, 14]
    assert sorted(sh.tolist()) == [0, 5, 10]
    lo, sh = select_legs(t, uni, valid, r, nr, m, 21, 0.15)
    assert sorted(lo.tolist()) == [3, 4, 8, 9, 13, 14]
    assert sh.size == 0


def test_lookback_changes_selection():
    v = stationary_view()
    uni, valid, r, nr, m = prepare(v)
    t = 299
    nr2 = nr.copy()
    # stock 0 gets many NR sessions 22..30 rows back: visible with lookback 30, not with 21
    nr2[t - 29:t - 20, 0] = True
    lo21, sh21 = select_legs(t, uni, valid, r, nr2, m, 21, 0.2)
    lo30, sh30 = select_legs(t, uni, valid, r, nr2, m, 30, 0.2)
    assert 0 in sh21 and 0 not in sh30
    # lookback 30: stock 0 has 9 NR, stocks 1, 2 have 7 each (pr 0.3) -> no short in tercile 0
    assert sorted(sh30.tolist()) == [5, 10]


def test_eligibility_rules():
    v = stationary_view()
    uni, valid, r, nr, m = prepare(v)
    # before 200 valid beta sessions nobody is eligible
    lo, sh = select_legs(150, uni, valid, r, nr, m, 21, 0.2)
    assert lo.size == 0 and sh.size == 0
    # stock 3 with 5 invalid sessions out of 21 (< 80 % valid) is ineligible
    valid2 = valid.copy()
    valid2[290:295, 3] = False
    lo, sh = select_legs(299, uni, valid2, r, nr, m, 21, 0.2)
    assert 3 not in lo and 3 not in sh
    # non-members are never selected
    uni2 = uni.copy()
    uni2[299, 4] = False
    lo, sh = select_legs(299, uni2, valid, r, nr, m, 21, 0.2)
    assert 4 not in lo


def test_cohorts_accumulate_and_book_shape():
    v = stationary_view()
    W = target_weights(v, PARAMS)
    dec = week_end_rows(v.dates)
    assert np.isnan(W[~dec]).all()
    assert np.isfinite(W[dec]).all()
    gross = np.abs(W[dec]).sum(axis=1)
    assert (gross <= 1.0 + 1e-9).all()
    drows = np.flatnonzero(dec)
    active = [t for t in drows if np.abs(W[t]).sum() > 0]
    assert active[0] >= 199
    unit = np.zeros(15)
    unit[[3, 4, 8, 9, 13, 14]] = 0.125 / 6
    unit[[0, 5, 10]] = -0.125 / 3
    for k, t in enumerate(active):
        assert np.allclose(W[t], min(k + 1, 4) * unit)
    assert np.isclose(np.abs(W[active[-1]]).sum(), 1.0)
    assert np.isclose(W[active[-1]].sum(), 0.0)


def test_exit_rules_zero_in_all_cohorts():
    v = stationary_view()
    W0 = target_weights(v, PARAMS)
    drows = np.flatnonzero(week_end_rows(v.dates))
    active = [t for t in drows if np.abs(W0[t]).sum() > 0]
    t_prev, t_next = active[4], active[5]
    # stock 4 leaves the universe, stock 0 is not tradable, stock 13 is delisted mid-week
    v.universe[t_prev + 1:, 4] = False
    v.tradable[t_next, 0] = False
    v.delisting[t_prev + 2, 13] = True
    W = target_weights(v, PARAMS)
    assert W[t_prev, 4] != 0 and W[t_prev, 0] != 0 and W[t_prev, 13] != 0
    assert W[t_next, 4] == 0
    # expected: three old cohorts with the exits zeroed (not replaced) + the new cohort
    unit = np.zeros(15)
    unit[[3, 4, 8, 9, 13, 14]] = 0.125 / 6
    unit[[0, 5, 10]] = -0.125 / 3
    unit[[4, 0, 13]] = 0.0
    uni, valid, r, nr, m = prepare(v)
    lo, sh = select_legs(t_next, uni, valid, r, nr, m, PARAMS["lookback_days"], PARAMS["leg_frac"])
    new = np.zeros(15)
    new[lo] += 0.125 / lo.size
    new[sh] -= 0.125 / sh.size
    assert 4 not in lo
    assert np.allclose(W[t_next], 3 * unit + new)
    assert np.abs(W[t_next]).sum() <= 1.0 + 1e-9
    # rows before the change are identical
    assert np.array_equal(np.nan_to_num(W[:t_next], nan=9.0), np.nan_to_num(W0[:t_next], nan=9.0))


def test_universe_required():
    v = stationary_view()
    v.universe = None
    with pytest.raises(ValueError):
        target_weights(v, PARAMS)
