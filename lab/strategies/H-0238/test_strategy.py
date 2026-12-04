import math
from dataclasses import dataclass, field

import numpy as np
import pytest

from strategy import target_weights, PARAMS
from strategy import auction_flags, tenor_z, session_score, held_side, event_sides

NAMES = ("LQD", "VCIT", "IEF", "IEI", "TLH")
KEY = "treasury_auction_results_1d.{}.dealer_share"
SD12 = math.sqrt(12 * 0.01 / 11)   # sample sd of six 0.4 and six 0.6


@dataclass
class FakeView:
    dates: np.ndarray
    instruments: tuple
    close: np.ndarray
    listed: np.ndarray
    tradable: np.ndarray
    series: dict
    universe: object = None
    extras: dict = field(default_factory=dict)

    def col(self, name):
        return self.instruments.index(name)


def carried(T, rows, vals):
    """carried-forward series: value vals[i] from row rows[i] on, NaN before the first."""
    s = np.full(T, np.nan)
    for r, v in zip(rows, vals):
        s[r:] = v
    return s


def make_view(T=60, last=0.7, vcit_from=0, y07=None):
    rows = list(range(0, 39, 3))                      # 13 auctions: rows 0,3,...,36
    vals = [0.4, 0.6] * 6 + [last]
    series = {KEY.format(t): np.full(T, np.nan) for t in ("y05", "y07", "y10", "y30")}
    series[KEY.format("y05")] = carried(T, rows, vals)
    if y07 is not None:
        series[KEY.format("y07")] = y07
    close = np.full((T, len(NAMES)), 100.0)
    close[:vcit_from, 1] = np.nan
    listed = np.isfinite(close)
    dates = np.arange(T).astype("datetime64[D]")
    return FakeView(dates, NAMES, close, listed, listed.copy(), series)


def test_auction_flags_change_and_first_finite():
    s = np.array([np.nan, np.nan, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0])
    assert list(np.flatnonzero(auction_flags(s))) == [2, 4, 7]


def test_tenor_z_counts_auctions_not_sessions():
    v = make_view()
    z = tenor_z(v.series[KEY.format("y05")])
    assert np.isfinite(z).sum() == 1                  # only the 13th auction has 12 earlier ones
    assert z[36] == pytest.approx(0.2 / SD12)
    assert np.isnan(z[37]) and np.isnan(z[35])        # stale carried rows are not auctions


def test_zero_std_undefined():
    s = carried(50, list(range(0, 39, 3)), [0.5] * 12 + [0.7])
    # identical consecutive values are not seen as auctions; only first finite + last change
    assert np.isfinite(tenor_z(s)).sum() == 0
    s2 = np.array([0.5 if i % 2 == 0 else np.nan for i in range(30)])   # value reappears after NaN
    assert np.isfinite(tenor_z(s2)).sum() == 0                          # all equal -> sd 0


def test_session_score_mean_over_tenors():
    T = 60
    y07 = carried(T, list(range(0, 39, 3)), [0.4, 0.6] * 6 + [0.5])   # z = 0 on row 36
    v = make_view(T, y07=y07)
    S = session_score(v)
    assert S[36] == pytest.approx(0.5 * (0.2 / SD12))
    assert np.isfinite(S).sum() == 1


def test_held_side_restart_and_flip():
    e = np.zeros(20)
    e[2] = -1.0
    out = held_side(e, 5)
    assert list(out[2:7]) == [-1.0] * 5 and out[7] == 0.0 and out[1] == 0.0
    e[4] = 1.0
    out = held_side(e, 5)
    assert list(out[2:4]) == [-1.0, -1.0] and list(out[4:9]) == [1.0] * 5 and out[9] == 0.0
    e[4] = -1.0
    out = held_side(e, 3)
    assert list(out[2:7]) == [-1.0] * 5 and out[7] == 0.0


def test_event_sides_threshold():
    S = np.array([np.nan, 1.0, 0.99, -1.0, -0.5, 2.0])
    assert list(event_sides(S, 1.0)) == [0.0, -1.0, 0.0, 1.0, 0.0, -1.0]


def test_weights_high_takedown_and_hold():
    v = make_view()
    w = target_weights(v, PARAMS)
    assert w.shape == (60, 5)
    assert np.all(w[:36] == 0) and np.all(w[41:] == 0)
    for t in range(36, 41):
        assert w[t, 0] == pytest.approx(-0.25) and w[t, 1] == pytest.approx(-0.25)
        assert np.allclose(w[t, 2:], 0.5 / 3)
    assert np.all(np.abs(w).sum(axis=1) <= 1.0 + 1e-12)
    assert np.allclose(w.sum(axis=1), 0.0)


def test_weights_low_takedown_side():
    w = target_weights(make_view(last=0.3), PARAMS)
    assert w[36, 0] == pytest.approx(0.25) and np.allclose(w[36, 2:], -0.5 / 3)


def test_vcit_missing_redistributed_within_leg():
    v = make_view(vcit_from=38)
    w = target_weights(v, PARAMS)
    assert w[36, 0] == pytest.approx(-0.5) and w[36, 1] == 0.0
    assert w[38, 0] == pytest.approx(-0.25) and w[38, 1] == pytest.approx(-0.25)
    v.close[37, 3] = np.nan
    v.listed[37, 3] = False
    w = target_weights(v, PARAMS)
    assert w[37, 3] == 0.0 and w[37, 2] == pytest.approx(0.25) and w[37, 4] == pytest.approx(0.25)


def test_params_change_output():
    v = make_view()
    base = target_weights(v, PARAMS)
    assert not np.array_equal(base, target_weights(v, dict(PARAMS, hold_days=3)))
    assert np.all(target_weights(v, dict(PARAMS, k=2.0)) == 0)       # z = 1.915 < 2
    assert not np.array_equal(base, target_weights(v, dict(PARAMS, k=2.0)))


def test_point_in_time_truncation():
    v = make_view()
    full = target_weights(v, PARAMS)
    for cut in (20, 36, 38, 45):
        tv = FakeView(v.dates[:cut], NAMES, v.close[:cut], v.listed[:cut], v.tradable[:cut],
                      {kk: s[:cut] for kk, s in v.series.items()})
        assert np.array_equal(target_weights(tv, PARAMS), full[:cut])


def test_missing_series_raises():
    v = make_view()
    del v.series[KEY.format("y30")]
    with pytest.raises(KeyError):
        target_weights(v, PARAMS)

