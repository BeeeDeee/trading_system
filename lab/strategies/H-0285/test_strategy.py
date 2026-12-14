import math
from dataclasses import dataclass, field

import numpy as np
import pytest

from strategy import target_weights, PARAMS, decision_days, gp_zscore, events

INSTR = ("SPY", "IEF", "SHY", "TLT", "LQD", "AGG")
G = "gold_platinum_monthly_1d.GOLD"
P = "gold_platinum_monthly_1d.PLATINUM"


@dataclass
class FakeView:
    dates: np.ndarray
    instruments: tuple
    series: dict
    tradable: np.ndarray
    listed: np.ndarray
    universe: object = None
    extras: dict = field(default_factory=dict)

    def col(self, name):
        return self.instruments.index(name)


def weekdays(start_day, n_days):
    d = np.arange(start_day, start_day + n_days)
    d = d[(d + 3) % 7 < 5]
    return d.astype("datetime64[D]")


def monthly_series(dates, gp_values, stop_after=None):
    """GOLD/PLATINUM carried forward; month k's value stamped on the first row of month k (index into gp_values)."""
    month = dates.astype("datetime64[M]").astype(np.int64)
    first = np.ones(len(dates), dtype=bool)
    first[1:] = month[1:] != month[:-1]
    g = np.full(len(dates), np.nan)
    p = np.full(len(dates), np.nan)
    k = -1
    for t in range(len(dates)):
        if first[t] and (stop_after is None or k + 1 < stop_after):
            k += 1
            p[t] = 1000.0 + 7.0 * k
            g[t] = p[t] * math.exp(gp_values[k])
        elif t > 0:
            g[t] = g[t - 1]
            p[t] = p[t - 1]
    return g, p


def make_view(n_days=365 * 12, gp_fn=None, stop_after=None, start=10957):
    dates = weekdays(start, n_days)
    n_months = 200
    if gp_fn is None:
        gp = np.array([math.sin(0.37 * k) + 0.01 * k for k in range(n_months)])
    else:
        gp = np.array([gp_fn(k) for k in range(n_months)])
    g, p = monthly_series(dates, gp, stop_after)
    T, N = len(dates), len(INSTR)
    return FakeView(dates=dates, instruments=INSTR, series={G: g, P: p},
                    tradable=np.ones((T, N), bool), listed=np.ones((T, N), bool)), gp


def test_decision_days_fridays_and_holiday_catch_up():
    dates = weekdays(10957, 60)  # 2000-01-03 is a Monday (day 10959)
    d = dates.astype(np.int64)
    dec = decision_days(dates)
    assert np.all(((d + 3) % 7 == 4) == dec)
    # drop one Friday: the next Monday becomes the decision row
    fri = np.flatnonzero((d + 3) % 7 == 4)[2]
    dates2 = np.delete(dates, fri)
    dec2 = decision_days(dates2)
    assert dec2[fri]                    # the row after the removed Friday (Monday) is a decision
    assert (dates2[fri].astype(np.int64) + 3) % 7 == 0
    assert not dec2[fri - 1]            # Thursday is not knowable as the last session


def test_z_matches_hand_computation_and_window():
    view, gp = make_view()
    z = gp_zscore(view, PARAMS)
    month = view.dates.astype("datetime64[M]").astype(np.int64)
    m0 = month[0]
    # row in month index 130 (131 stamps): z over the last 120 values
    t = int(np.flatnonzero(month == m0 + 130)[5])
    vals = gp[130 - 120 + 1:131]
    expect = (vals[-1] - vals.mean()) / vals.std(ddof=1)
    assert abs(z[t] - expect) < 1e-9
    # row in month index 80 (81 stamps < 120): all available values
    t = int(np.flatnonzero(month == m0 + 80)[3])
    vals = gp[:81]
    expect = (vals[-1] - vals.mean()) / vals.std(ddof=1)
    assert abs(z[t] - expect) < 1e-9
    # 59 stamps: undefined; 60 stamps: defined
    assert np.all(np.isnan(z[month == m0 + 58]))
    assert np.all(np.isfinite(z[month == m0 + 59]))
    # window 60 differs from 120 once more than 60 values exist
    z60 = gp_zscore(view, {"tilt": 0.25, "window_months": 60})
    t = int(np.flatnonzero(month == m0 + 130)[5])
    vals = gp[130 - 60 + 1:131]
    assert abs(z60[t] - (vals[-1] - vals.mean()) / vals.std(ddof=1)) < 1e-9
    assert abs(z60[t] - z[t]) > 1e-6


def test_weights_formula_gross_and_peers():
    view, gp = make_view()
    w = target_weights(view, PARAMS)
    z = gp_zscore(view, PARAMS)
    dec = decision_days(view.dates)
    assert np.all(np.isnan(w[~dec]))
    wd = w[dec]
    assert np.allclose(wd.sum(axis=1), 1.0)
    assert np.all(wd >= 0)
    assert np.all(wd[:, 2:] == 0)
    zd = z[dec]
    exp = np.where(np.isfinite(zd), 0.60 + 0.25 * np.clip(np.nan_to_num(zd), -1, 1), 0.60)
    assert np.allclose(wd[:, 0], exp)
    assert np.allclose(wd[:, 1], 1 - exp)
    assert wd[:, 0].min() >= 0.35 - 1e-12 and wd[:, 0].max() <= 0.85 + 1e-12
    # early rows (z undefined) hold 60/40
    assert np.allclose(wd[0], [0.6, 0.4, 0, 0, 0, 0])
    # tilt parameter changes the weights where z is defined
    w2 = target_weights(view, {"tilt": 0.35, "window_months": 120})
    zz = np.isfinite(z) & dec & (np.abs(np.nan_to_num(z)) > 0.01)
    assert np.any(zz)
    assert not np.allclose(w2[zz, 0], w[zz, 0])
    w3 = target_weights(view, {"tilt": 0.25, "window_months": 180})
    assert not np.allclose(np.nan_to_num(w3[dec]), np.nan_to_num(w[dec]))


def test_stale_data_falls_back_to_60_40():
    view, gp = make_view(stop_after=100)   # last stamp in month index 99 (data month 97)
    z = gp_zscore(view, PARAMS)
    month = view.dates.astype("datetime64[M]").astype(np.int64)
    m0 = month[0]
    # stamp month 99 -> data month 97; stale when 97 < M - 5, i.e. from M = 103
    assert np.all(np.isfinite(z[month == m0 + 102]))
    assert np.all(np.isnan(z[month == m0 + 103]))
    w = target_weights(view, PARAMS)
    dec = decision_days(view.dates)
    rows = dec & (month >= m0 + 103)
    assert np.allclose(w[rows, 0], 0.6)


def test_point_in_time_truncation():
    view, _ = make_view()
    w = target_weights(view, PARAMS)
    for cut in (1500, 2100, 2800):
        v2 = FakeView(dates=view.dates[:cut], instruments=INSTR,
                      series={k: v[:cut] for k, v in view.series.items()},
                      tradable=view.tradable[:cut], listed=view.listed[:cut])
        w2 = target_weights(v2, PARAMS)
        assert np.array_equal(np.nan_to_num(w2, nan=-9), np.nan_to_num(w[:cut], nan=-9))


def test_late_series_start_and_missing_series():
    view, _ = make_view()
    g = view.series[G].copy()
    g[:400] = np.nan
    view.series[G] = g
    w = target_weights(view, PARAMS)
    dec = decision_days(view.dates)
    assert np.allclose(w[dec][:5, 0], 0.6)
    del view.series[P]
    with pytest.raises(KeyError):
        target_weights(view, PARAMS)


def test_events_side_and_only_spy():
    view, _ = make_view()
    mask, side = events(view, PARAMS)
    z = gp_zscore(view, PARAMS)
    dec = decision_days(view.dates)
    assert not mask[:, 1:].any()
    exp_hi = dec & np.isfinite(z) & (np.nan_to_num(z) >= 0.5)
    exp_lo = dec & np.isfinite(z) & (np.nan_to_num(z) <= -0.5)
    assert np.array_equal(mask[:, 0], exp_hi | exp_lo)
    assert np.all(side[exp_hi, 0] == 1) and np.all(side[exp_lo, 0] == -1)
    assert exp_hi.any() and exp_lo.any()
