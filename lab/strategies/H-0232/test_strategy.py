from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest

from strategy import target_weights, PARAMS, new_value_rows, pct_rank_newest, decision_sides, build_book

NAMES = ("FXY", "FXE", "FXB", "FXF", "FXA", "FXC")


@dataclass
class FakeView:
    dates: Any
    instruments: tuple
    listed: Any
    tradable: Any
    series: dict
    universe: Any = None

    def col(self, name):
        return self.instruments.index(name)


def weekly_series(values, gap=5, start=2, T=None, ffill=True):
    """Stamp weekly values every `gap` rows starting at `start`; forward-fill if asked."""
    n = len(values)
    if T is None:
        T = start + gap * n + 10
    eq = np.full(T, np.nan)
    ld = np.full(T, np.nan)
    stamps = []
    for k, v in enumerate(values):
        t = start + gap * k
        eq[t] = v
        ld[t] = 1000.0 + k            # varies, so the pair always changes
        stamps.append(t)
    if ffill:
        for t in range(1, T):
            if not np.isfinite(eq[t]) and np.isfinite(eq[t - 1]):
                eq[t] = eq[t - 1]
                ld[t] = ld[t - 1]
    return eq, ld, stamps


def make_view(eq, ld, listed=None, tradable=None):
    T = eq.shape[0]
    N = len(NAMES)
    dates = np.arange(T).astype("datetime64[D]")
    if listed is None:
        listed = np.ones((T, N), dtype=bool)
    if tradable is None:
        tradable = np.ones((T, N), dtype=bool)
    series = {"mof_japan_its_weekly_1d.out_equity": eq, "mof_japan_its_weekly_1d.out_ltdebt": ld}
    return FakeView(dates, NAMES, listed, tradable, series)


def test_new_value_rows_ffilled_and_stamped():
    vals = [5.0, 3.0, 8.0]
    eq, ld, stamps = weekly_series(vals, ffill=True)
    assert list(np.flatnonzero(new_value_rows(eq, ld))) == stamps
    eq2, ld2, stamps2 = weekly_series(vals, ffill=False)
    assert list(np.flatnonzero(new_value_rows(eq2, ld2))) == stamps2


def test_new_value_consecutive_rows():
    # combined release: the later week is stamped on the next session
    eq = np.array([np.nan, 1.0, 1.0, 2.0, 3.0, 3.0])
    ld = np.array([np.nan, 1.0, 1.0, 1.0, 1.0, 1.0])
    assert list(np.flatnonzero(new_value_rows(eq, ld))) == [1, 3, 4]


def test_pct_rank():
    assert pct_rank_newest(np.array([1.0, 2.0, 3.0, 4.0, 5.0])) == 1.0
    assert pct_rank_newest(np.array([2.0, 3.0, 4.0, 5.0, 1.0])) == 0.0
    assert pct_rank_newest(np.array([1.0, 2.0, 4.0, 5.0, 3.0])) == 0.5
    assert pct_rank_newest(np.array([1.0, 3.0, 3.0])) == 0.75


def test_sides_tails_and_warmup():
    # L = 4 values, q = 0.333; sums are eq + ld, ld = 1000 + k
    vals = [0.0, 0.0, 0.0, 10.0, -20.0, 0.0]
    eq, ld, stamps = weekly_series(vals)
    side = decision_sides(eq, ld, 4, 0.333)
    s = side[stamps]
    o = np.array(vals) + 1000.0 + np.arange(len(vals))
    assert list(s[:3]) == [0.0, 0.0, 0.0]          # fewer than L values: no trade
    assert s[3] == -1.0                              # newest is the max of its window
    assert s[4] == 1.0                               # newest is the min of its window
    # window [o2, o3, o4, o5] = [1002, 1013, 984, 1005]: rank of 1005 = 2/3 = 0.6667 < 1 - 0.333 -> middle
    assert o[5] > o[2] and o[5] < o[3]
    assert s[5] == 0.0
    # with q = 0.34 the same rank is in the top tail
    assert decision_sides(eq, ld, 4, 0.34)[stamps[5]] == -1.0
    nondec = np.ones(eq.shape[0], dtype=bool)
    nondec[stamps] = False
    assert np.all(np.isnan(side[nondec]))


def test_book_weights_hold_and_replace():
    T, N = 20, 6
    side = np.full(T, np.nan)
    side[2] = -1.0
    side[10] = 1.0
    side[12] = 0.0
    ok = np.ones((T, N), dtype=bool)
    w = build_book(side, ok, 0, [1, 2, 3, 4, 5])
    assert np.allclose(w[2:7, 0], -0.5)
    assert np.allclose(w[2:7, 1:], 0.1)
    assert np.all(w[7:10] == 0.0)                    # held 5 sessions only
    assert np.allclose(w[10:12, 0], 0.5)
    assert np.allclose(w[10:12, 1:], -0.1)
    assert np.all(w[12:] == 0.0)                     # replaced by a flat decision
    assert np.all(w[:2] == 0.0)
    assert np.all(np.abs(w).sum(axis=1) <= 1.0 + 1e-12)
    assert np.allclose(w.sum(axis=1), 0.0)


def test_book_peer_untradable_and_fxy_untradable():
    T, N = 12, 6
    side = np.full(T, np.nan)
    side[1] = 1.0
    side[7] = -1.0
    ok = np.ones((T, N), dtype=bool)
    ok[1, 3] = False                                 # FXF untradable on decision day
    ok[7, 0] = False                                 # FXY untradable: flat
    w = build_book(side, ok, 0, [1, 2, 3, 4, 5])
    assert np.isclose(w[1, 0], 0.5)
    assert w[1, 3] == 0.0
    assert np.allclose(w[1, [1, 2, 4, 5]], -0.125)
    assert np.all(w[7:] == 0.0)


def test_target_weights_end_to_end_and_params():
    rng = np.random.default_rng(0)
    vals = list(rng.normal(0, 100, 150))
    eq, ld, stamps = weekly_series(vals, gap=5)
    view = make_view(eq, ld)
    w = target_weights(view, PARAMS)
    T = eq.shape[0]
    assert w.shape == (T, 6)
    assert np.all(np.abs(w).sum(axis=1) <= 1.0 + 1e-9)
    assert np.allclose(w.sum(axis=1), 0.0)
    assert np.all(w[: stamps[PARAMS["lookback_weeks"] - 1]] == 0.0)   # warm-up
    assert np.any(w != 0.0)
    p2 = dict(PARAMS, lookback_weeks=26)
    assert not np.array_equal(target_weights(view, p2), w)
    p3 = dict(PARAMS, tail_fraction=0.25)
    w3 = target_weights(view, p3)
    assert not np.array_equal(w3, w)
    assert np.count_nonzero(np.abs(w3).sum(axis=1)) <= np.count_nonzero(np.abs(w).sum(axis=1))


def test_point_in_time_truncation():
    rng = np.random.default_rng(1)
    vals = list(rng.normal(0, 100, 120))
    eq, ld, _ = weekly_series(vals, gap=5)
    w = target_weights(make_view(eq, ld), PARAMS)
    for cut in (300, 401, 555):
        wt = target_weights(make_view(eq[:cut], ld[:cut]), PARAMS)
        assert np.array_equal(wt, w[:cut])


def test_missing_series_raises():
    eq, ld, _ = weekly_series([1.0, 2.0])
    view = make_view(eq, ld)
    del view.series["mof_japan_its_weekly_1d.out_ltdebt"]
    with pytest.raises(KeyError):
        target_weights(view, PARAMS)
