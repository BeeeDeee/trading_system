import math
from dataclasses import dataclass, field

import numpy as np
import pytest

from strategy import target_weights, PARAMS
from strategy import auction_sessions, tenor_votes, net_side, TENORS, DATASET
from strategy import events

NAMES = ("IEF", "TLT", "SHY", "IEI", "SHV", "VGSH", "SCHO")


@dataclass
class FakeView:
    dates: np.ndarray
    instruments: tuple
    series: dict
    close: np.ndarray
    listed: np.ndarray
    tradable: np.ndarray
    universe: object = None
    extras: dict = field(default_factory=dict)

    def col(self, name):
        return self.instruments.index(name)


def carried(auction_rows, values, T):
    """Carry each auction value forward like the loader does (NaN before the first)."""
    s = np.full(T, np.nan)
    for r, v in zip(auction_rows, values):
        s[r:] = v
    return s


def make_view(y10, T, others=None, close=None):
    series = {}
    for k in TENORS:
        series[DATASET + "." + k + ".dealer_share"] = np.full(T, np.nan)
    series[DATASET + ".y10.dealer_share"] = y10
    if others:
        for k, v in others.items():
            series[DATASET + "." + k + ".dealer_share"] = v
    N = len(NAMES)
    if close is None:
        close = np.full((T, N), 100.0)
    return FakeView(
        dates=np.arange(T).astype("datetime64[D]"),
        instruments=NAMES,
        series=series,
        close=close,
        listed=np.ones((T, N), dtype=bool),
        tradable=np.ones((T, N), dtype=bool),
    )


# 12 alternating auctions (1, 2, ...) every 3 rows, then a high one (2.2) and a low one (0.9)
BASE = [1.0, 2.0] * 6
ROWS = [5 + 3 * i for i in range(14)]          # 5, 8, ..., 44
VALS = BASE + [2.2, 0.9]
T0 = 60


def test_auction_sessions_change_detection():
    s = np.array([np.nan, np.nan, 1, 1, 2, 2, 2, 3, 3], dtype=float)
    got = auction_sessions(s)
    assert got.tolist() == [False, False, True, False, True, False, False, True, False]


def test_votes_window_counts_auctions_not_sessions():
    s = carried(ROWS, VALS, T0)
    v = tenor_votes(s, 1.0)
    # z of 2.2 vs 12 values alternating 1/2: mean 1.5, sd sqrt(3/11)
    z13 = (2.2 - 1.5) / math.sqrt(3.0 / 11.0)
    assert z13 == pytest.approx(1.3404, abs=1e-3)
    assert v[ROWS[12]] == 1.0
    assert v[ROWS[13]] == -1.0           # 0.9 is far below the window [2,1,...,2,2.2]
    nz = np.flatnonzero(v)
    assert nz.tolist() == [ROWS[12], ROWS[13]]
    # z_cut above z13 removes the high vote
    v2 = tenor_votes(s, 1.5)
    assert v2[ROWS[12]] == 0.0


def test_no_vote_before_12_prior_auctions():
    s = carried(ROWS[:12], [1.0, 2.0] * 5 + [1.0, 5.0], T0)
    assert np.all(tenor_votes(s, 0.1) == 0.0)


def test_zero_std_gives_no_vote():
    # a series whose 12 previous auction values are all equal cannot arise from change detection,
    # so check the guard via a window whose values would make sd 0 if counted by sessions:
    s = carried([0, 1], [1.0, 1.5], 30)         # only 2 auctions; the rest carried forward
    assert np.all(tenor_votes(s, 0.0) == 0.0)


def test_net_side_hold():
    trig = np.array([0, 1, 0, 0, 0, -1, 1, 0, 0], dtype=float)
    assert net_side(trig, 3).tolist() == [0, 1, 1, 1, 0, -1, 0, 0, 1]
    assert net_side(trig, 1).tolist() == trig.tolist()
    assert net_side(trig, 2).tolist() == [0, 1, 1, 0, 0, -1, 0, 1, 0]


def test_weights_full_pipeline():
    data = make_view(carried(ROWS, VALS, T0), T0)
    w = target_weights(data, PARAMS)
    assert w.shape == (T0, len(NAMES))
    ief, tlt = data.col("IEF"), data.col("TLT")
    hi, lo = ROWS[12], ROWS[13]                  # 41 and 44, hold 3
    exp = np.zeros(T0)
    exp[hi:hi + 3] = 0.5                         # rows 41, 42, 43
    exp[lo:lo + 3] = -0.5                        # rows 44, 45, 46
    assert np.allclose(w[:, ief], exp)
    assert np.allclose(w[:, tlt], exp)
    others = [j for j in range(len(NAMES)) if j not in (ief, tlt)]
    assert np.all(w[:, others] == 0.0)
    assert np.all(np.abs(w).sum(axis=1) <= 1.0 + 1e-12)


def test_votes_summed_across_tenors():
    T = T0
    y10 = carried(ROWS, VALS, T)
    # y30 votes -1 on the same session as y10's +1 -> sum 0 -> no trigger at ROWS[12]
    y30 = carried(ROWS, BASE + [0.5, 1.5], T)
    data = make_view(y10, T, others={"y30": y30})
    w = target_weights(data, PARAMS)
    ief = data.col("IEF")
    assert np.all(w[ROWS[12]:ROWS[13], ief] == 0.0)
    # at ROWS[13] y10 votes -1, y30 (1.5 vs window) no vote -> -1
    assert w[ROWS[13], ief] == -0.5


def test_missing_price_puts_leg_in_cash():
    close = np.full((T0, len(NAMES)), 100.0)
    close[42, NAMES.index("TLT")] = np.nan
    data = make_view(carried(ROWS, VALS, T0), T0, close=close)
    w = target_weights(data, PARAMS)
    assert w[42, data.col("TLT")] == 0.0
    assert w[42, data.col("IEF")] == 0.5


def test_params_change_output():
    data = make_view(carried(ROWS, VALS, T0), T0)
    base = target_weights(data, PARAMS)
    assert not np.array_equal(base, target_weights(data, {**PARAMS, "hold_days": 5}))
    assert not np.array_equal(base, target_weights(data, {**PARAMS, "z_cut": 1.5}))


def test_point_in_time_truncation():
    data = make_view(carried(ROWS, VALS, T0), T0)
    full = target_weights(data, PARAMS)
    for cut in (20, 42, 45, 50):
        sub = FakeView(
            dates=data.dates[:cut], instruments=NAMES,
            series={k: v[:cut] for k, v in data.series.items()},
            close=data.close[:cut], listed=data.listed[:cut], tradable=data.tradable[:cut],
        )
        assert np.array_equal(target_weights(sub, PARAMS), full[:cut])


def test_missing_series_raises():
    data = make_view(carried(ROWS, VALS, T0), T0)
    del data.series[DATASET + ".y07.dealer_share"]
    with pytest.raises(KeyError):
        target_weights(data, PARAMS)


def test_diagnostic_events():
    data = make_view(carried(ROWS, VALS, T0), T0)
    mask, side = events(data, PARAMS)
    ief, tlt = data.col("IEF"), data.col("TLT")
    assert np.flatnonzero(mask[:, ief]).tolist() == [ROWS[12], ROWS[13]]
    assert np.array_equal(mask[:, ief], mask[:, tlt])
    assert side[ROWS[12], ief] == 1.0 and side[ROWS[13], tlt] == -1.0
    others = [j for j in range(len(NAMES)) if j not in (ief, tlt)]
    assert not mask[:, others].any()
