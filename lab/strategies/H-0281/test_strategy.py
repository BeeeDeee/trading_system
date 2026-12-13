import numpy as np
import pytest

from lab.framework.data import DataView
from strategy import target_weights, PARAMS, decision_rows, in_season, MUNI, TSY

NAMES = MUNI + TSY
D_2018_01_01 = 17532
D_2019_01_01 = 17897
D_2021_01_01 = 18628


def weekdays(start, stop):
    d = np.arange(start, stop).astype("datetime64[D]")
    wd = (d.astype(np.int64) + 3) % 7
    return d[wd < 5]


def make_view(dates, late=None, missing=None):
    T, N = len(dates), len(NAMES)
    close = np.full((T, N), 100.0)
    listed = np.ones((T, N), dtype=bool)
    for name, row in (late or {}).items():
        j = NAMES.index(name)
        close[:row, j] = np.nan
        listed[:row, j] = False
    for name, row in (missing or []):
        close[row, NAMES.index(name)] = np.nan
    tradable = np.isfinite(close)
    z = np.zeros((T, N))
    return DataView(
        dates=dates,
        instruments=tuple(NAMES),
        asset_class=tuple(["us_etf"] * N),
        ret_co=z.copy(),
        ret_oc=z.copy(),
        tradable=tradable,
        listed=listed,
        delisting=np.zeros((T, N), dtype=bool),
        close=close,
        dollar_volume=np.where(np.isfinite(close), 1e8, np.nan),
        universe=None,
        extras={},
        series={},
        cash_ret=np.zeros(T),
    )


def idx_of(dates, day_number):
    return int(np.nonzero(dates.astype(np.int64) == day_number)[0][0])


def test_season_months():
    months = np.arange(1, 13)
    assert list(months[in_season(months, 1)]) == [6, 12]
    assert list(months[in_season(months, 2)]) == [1, 6, 7, 12]
    assert list(months[in_season(months, 3)]) == [1, 2, 6, 7, 8, 12]


def test_month_end_rows_2019():
    # 2019-05-01 .. 2019-08-31 (weekdays)
    d = weekdays(D_2019_01_01 + 120, D_2019_01_01 + 243)
    dec, tgt = decision_rows(d)
    rows = np.nonzero(dec)[0]
    got = [int(x) - D_2019_01_01 for x in d[rows].astype(np.int64)]
    # May 31 (day 150), Jun 28 (178, Fri), Jul 31 (211), Aug 30 (241, Fri)
    assert got == [150, 178, 211, 241]
    assert list(tgt[rows]) == [6, 7, 8, 9]


def test_memorial_day_month_end():
    # 2021: May 31 is Memorial Day (Monday) -> Friday May 28 is the last session
    d = weekdays(D_2021_01_01 + 120, D_2021_01_01 + 181)
    d = d[d.astype(np.int64) != D_2021_01_01 + 150]
    dec, tgt = decision_rows(d)
    i = idx_of(d, D_2021_01_01 + 147)   # May 28
    assert dec[i] and tgt[i] == 6
    assert dec.sum() == 2               # May 28 and June 30
    assert not dec[i + 1]               # June 1 not a second decision


def test_fallback_after_unforeseen_closure():
    # 2018-03-30 (Good Friday, last weekday of March) has no session
    d = weekdays(D_2018_01_01 + 59, D_2018_01_01 + 120)
    d = d[d.astype(np.int64) != D_2018_01_01 + 88]
    dec, tgt = decision_rows(d)
    i = idx_of(d, D_2018_01_01 + 91)    # Monday April 2, first April session
    assert dec[i] and tgt[i] == 4
    assert not dec[i - 1]


def test_weights_late_listing_and_flat():
    # 2019-01-01 .. 2019-12-31
    d = weekdays(D_2019_01_01, D_2019_01_01 + 365)
    late_vteb = idx_of(d, D_2019_01_01 + 150) - 5   # VTEB listed 5 rows before May 31: < 21 sessions
    v = make_view(d, late={"VTEB": late_vteb})
    w = target_weights(v, PARAMS)
    assert w.shape == (len(d), len(NAMES))
    i_may = idx_of(d, D_2019_01_01 + 150)
    i_jun = idx_of(d, D_2019_01_01 + 178)
    i_jul = idx_of(d, D_2019_01_01 + 211)
    # end of May -> June in season; VTEB has only 5 sessions -> excluded
    exp = np.array([0.5 / 6] * 6 + [0.0] + [-0.125] * 4)
    assert np.allclose(w[i_may], exp)
    # end of June -> July in season; VTEB now has > 21 sessions
    exp2 = np.array([0.5 / 7] * 7 + [-0.125] * 4)
    assert np.allclose(w[i_jun], exp2)
    # end of July -> August not in season: flat
    assert np.allclose(w[i_jul], 0.0)
    # non-decision rows are NaN
    assert np.all(np.isnan(w[i_may + 1]))
    dec = ~np.isnan(w).all(axis=1)
    assert np.all(np.abs(w[dec]).sum(axis=1) <= 1.0 + 1e-12)
    assert np.allclose(np.nansum(w[dec], axis=1), 0.0)
    assert np.all(w[dec][:, :7] >= 0) and np.all(w[dec][:, 7:] <= 0)


def test_first_rows_before_history_are_flat():
    d = weekdays(D_2019_01_01, D_2019_01_01 + 60)
    v = make_view(d)
    w = target_weights(v, PARAMS)
    i_jan = idx_of(d, D_2019_01_01 + 30)   # Jan 31: Feb not in season (m = 2)
    assert np.allclose(w[i_jan], 0.0)
    # with m = 3 February is in season, and Jan 31 has 23 sessions of history
    w3 = target_weights(v, {"season_months": 3})
    assert np.allclose(w3[i_jan, :7], 0.5 / 7) and np.allclose(w3[i_jan, 7:], -0.125)
    # history below 21 rows: the whole book is flat
    v2 = make_view(d, late={n: 15 for n in NAMES})
    w4 = target_weights(v2, {"season_months": 3})
    assert np.allclose(w4[i_jan], 0.0)


def test_missing_price_on_decision_row_and_empty_leg():
    d = weekdays(D_2019_01_01, D_2019_01_01 + 365)
    i_may = idx_of(d, D_2019_01_01 + 150)
    v = make_view(d, missing=[("IEF", i_may)])
    w = target_weights(v, PARAMS)
    assert w[i_may, NAMES.index("IEF")] == 0.0
    assert np.isclose(w[i_may, NAMES.index("SHY")], -0.5 / 3)
    v2 = make_view(d, missing=[(n, i_may) for n in TSY])
    w2 = target_weights(v2, PARAMS)
    assert np.allclose(w2[i_may], 0.0)


def test_param_changes_output():
    d = weekdays(D_2019_01_01, D_2019_01_01 + 365)
    v = make_view(d)
    i_jun = idx_of(d, D_2019_01_01 + 178)   # June 28 -> July
    i_jul = idx_of(d, D_2019_01_01 + 211)   # July 31 -> August
    w1 = target_weights(v, {"season_months": 1})
    w2 = target_weights(v, {"season_months": 2})
    w3 = target_weights(v, {"season_months": 3})
    assert np.allclose(w1[i_jun], 0.0) and not np.allclose(w2[i_jun], 0.0)
    assert np.allclose(w2[i_jul], 0.0) and not np.allclose(w3[i_jul], 0.0)


def test_in_season_decision_count_2019():
    # m = 2 in 2019: May 31 (-> Jun), Jun 28 (-> Jul), Nov 29 (-> Dec), Dec 31 (-> Jan 2020)
    d = weekdays(D_2019_01_01, D_2019_01_01 + 365)
    w = target_weights(make_view(d), PARAMS)
    long_rows = (np.nan_to_num(w) > 0).any(axis=1)
    assert long_rows.sum() == 4
    assert (~np.isnan(w).all(axis=1)).sum() == 12
