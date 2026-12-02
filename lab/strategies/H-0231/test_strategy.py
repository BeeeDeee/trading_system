import numpy as np
import pytest

from lab.framework.data import DataView
from strategy import PARAMS, calendar, gaps, target_weights

TRUSTS = ("FXA", "FXB", "FXC", "FXE", "FXF", "FXY")
ETFS = ("EWA", "EWU", "EWC", "EZU", "EWL", "EWJ")
INSTR = TRUSTS + ETFS + ("SPY",)
D_2021_01_01 = 18628  # day number of Friday 2021-01-01


def weekdays(start_day, n_calendar_days):
    d = np.arange(start_day, start_day + n_calendar_days).astype("datetime64[D]")
    wd = (d.astype(np.int64) + 3) % 7
    return d[wd < 5]


def make_view(dates, rets=None, listed=None):
    T, N = len(dates), len(INSTR)
    r = np.zeros((T, N)) if rets is None else rets
    lst = np.ones((T, N), dtype=bool) if listed is None else listed
    zeros = np.zeros((T, N))
    return DataView(
        dates=dates,
        instruments=INSTR,
        asset_class=tuple("us_etf" for _ in INSTR),
        ret_co=zeros.copy(),
        ret_oc=np.where(lst, r, 0.0),
        tradable=lst.copy(),
        listed=lst,
        delisting=np.zeros((T, N), dtype=bool),
        close=np.where(lst, 10.0, np.nan),
        dollar_volume=np.where(lst, 1e6, np.nan),
        universe=None,
        extras={},
        series={},
        cash_ret=np.zeros(T),
    )


def col(name):
    return INSTR.index(name)


def test_calendar_fridays_and_month_end_skip():
    dates = weekdays(D_2021_01_01, 59)  # 2021-01-01 .. 2021-02-28
    decision, skip = calendar(dates)
    days = dates.astype(np.int64) - D_2021_01_01 + 1  # day of January (32 = Feb 1)
    assert set(days[decision]) == {1, 8, 15, 22, 29, 36, 43, 50, 57}  # every Friday
    # Jan: last 5 weekdays 25..29; Feb: last 5 weekdays 22..26 (days 53..57)
    skipped = set(days[decision & skip])
    # Fri Jan 22 holds Jan 25-29 -> skip; Fri Feb 19 (day 50) holds Feb 22-26 -> skip
    assert skipped == {22, 50}


def test_month_end_window_partial_overlap():
    # March 2021 ends Wednesday 31; last 5 weekdays: Mar 25,26,29,30,31
    dates = weekdays(D_2021_01_01 + 59, 35)  # 2021-03-01 .. 2021-04-04
    decision, skip = calendar(dates)
    dom = dates.astype(np.int64) - (D_2021_01_01 + 59) + 1
    assert set(dom[decision]) == {5, 12, 19, 26, 33}
    # Fri Mar 19 holds Mar 22-26 (touches 25, 26) -> skip; Fri Mar 26 holds Mar 29-Apr 2 -> skip
    # Fri Mar 12 holds Mar 15-19 -> trade; Fri Apr 2 holds Apr 5-9 -> trade
    assert set(dom[decision & skip]) == {19, 26}


def test_gap_hand_computed():
    dates = weekdays(D_2021_01_01, 14)
    T = len(dates)
    r = np.zeros((T, len(INSTR)))
    r[:, col("EWA")] = 0.02
    r[:, col("FXA")] = 0.01
    r[:, col("SPY")] = 0.005
    G = gaps(make_view(dates, r), 3)
    loc = (1.02 / 1.01) ** 3 - 1
    us = 1.005 ** 3 - 1
    assert np.all(np.isnan(G[:3]))  # needs L + 1 listed rows
    assert G[5, 0] == pytest.approx(loc - us)
    assert G[5, 1] == pytest.approx(-us)


def _ranked_returns(dates):
    T = len(dates)
    r = np.zeros((T, len(INSTR)))
    r[:, col("EWA")] = 0.003   # Australia outran -> short FXA
    r[:, col("EWJ")] = -0.003  # Japan lagged -> long FXY
    r[:, col("EWU")] = 0.001
    r[:, col("SPY")] = 0.0005
    return r


def test_weights_on_known_rows():
    dates = weekdays(D_2021_01_01 - 70, 130)
    view = make_view(dates, _ranked_returns(dates))
    W = target_weights(view, PARAMS)
    decision, skip = calendar(dates)
    L = PARAMS["lookback_days"]
    rows = np.nonzero(decision & ~skip & (np.arange(len(dates)) >= L))[0]
    assert len(rows) > 3
    for t in rows:
        assert W[t, col("FXY")] == 0.5
        assert W[t, col("FXA")] == -0.5
        assert np.all(W[t, [col(x) for x in ("FXB", "FXC", "FXE", "FXF")]] == 0)
        assert np.all(W[t, [col(x) for x in ETFS + ("SPY",)]] == 0)
    # skipped decisions are flat, non-decision rows are NaN (hold)
    assert np.all(W[decision & skip] == 0)
    nondec = ~decision
    assert np.all(np.isnan(W[nondec]))
    # early decisions before the window is full: flat
    early = np.nonzero(decision & (np.arange(len(dates)) < L))[0]
    assert np.all(W[early] == 0)
    dec = W[~np.isnan(W).all(axis=1)]
    assert np.all(np.nansum(np.abs(dec), axis=1) <= 1.0 + 1e-12)
    assert np.all(np.abs(np.nansum(dec, axis=1)) < 1e-12)


def test_exit_after_five_sessions_when_next_friday_missing():
    dates = weekdays(D_2021_01_01 - 70, 130)
    # drop a Friday that follows an active decision (holiday): book must exit at the 5th row
    decision, skip = calendar(dates)
    L = PARAMS["lookback_days"]
    act = np.nonzero(decision & ~skip & (np.arange(len(dates)) >= L))[0]
    d0 = act[0]
    nxt_fri = d0 + 5
    assert decision[nxt_fri]
    dates2 = np.delete(dates, nxt_fri)
    W = target_weights(make_view(dates2, _ranked_returns(dates2)), PARAMS)
    assert W[d0, col("FXY")] == 0.5
    assert np.all(np.isnan(W[d0 + 1:d0 + 5]))
    assert np.all(W[d0 + 5] == 0)  # decided after the close of the 5th session (the Monday)


def test_eligibility_min_five():
    dates = weekdays(D_2021_01_01 - 70, 130)
    T = len(dates)
    lst = np.ones((T, len(INSTR)), dtype=bool)
    lst[:, col("EWU")] = False  # FXB ineligible: 5 remain -> trade
    W = target_weights(make_view(dates, _ranked_returns(dates), lst), PARAMS)
    decision, skip = calendar(dates)
    rows = np.nonzero(decision & ~skip & (np.arange(T) >= PARAMS["lookback_days"]))[0]
    assert np.all(W[rows, col("FXY")] == 0.5)
    lst[:, col("FXC")] = False  # 4 eligible -> no position
    W = target_weights(make_view(dates, _ranked_returns(dates), lst), PARAMS)
    assert np.all(np.nan_to_num(W) == 0)
    lst[:] = True
    lst[:, col("SPY")] = False  # no US benchmark -> nobody eligible
    W = target_weights(make_view(dates, _ranked_returns(dates), lst), PARAMS)
    assert np.all(np.nan_to_num(W) == 0)


def test_late_listing_waits_for_full_window():
    dates = weekdays(D_2021_01_01 - 70, 130)
    T = len(dates)
    lst = np.ones((T, len(INSTR)), dtype=bool)
    lst[:30, col("FXY")] = False
    lst[:30, col("FXB")] = False
    W = target_weights(make_view(dates, _ranked_returns(dates), lst), PARAMS)
    L = PARAMS["lookback_days"]
    assert np.all(np.nan_to_num(W[:30 + L]) == 0)
    assert np.nanmax(W[30 + L:, col("FXY")]) == 0.5


def test_lookback_param_changes_selection():
    dates = weekdays(D_2021_01_01 - 70, 130)
    T = len(dates)
    r = _ranked_returns(dates)
    # last 30 rows: Canada rallies -> short FXC with L=10, not enough to beat Australia over 42
    r[-30:, col("EWC")] = 0.0035
    W10 = target_weights(make_view(dates, r), {"lookback_days": 10})
    W42 = target_weights(make_view(dates, r), {"lookback_days": 42})
    decision, skip = calendar(dates)
    rows = np.nonzero(decision & ~skip & (np.arange(T) >= T - 20))[0]
    assert len(rows) > 0
    assert np.all(W10[rows, col("FXC")] == -0.5)
    assert np.all(W42[rows, col("FXA")] == -0.5)
    W21 = target_weights(make_view(dates, r), {"lookback_days": 21})
    assert not np.array_equal(np.nan_to_num(W10, nan=9), np.nan_to_num(W21, nan=9))


def test_ties_alphabetical():
    dates = weekdays(D_2021_01_01 - 70, 130)
    W = target_weights(make_view(dates), PARAMS)  # all gaps equal
    decision, skip = calendar(dates)
    rows = np.nonzero(decision & ~skip & (np.arange(len(dates)) >= PARAMS["lookback_days"]))[0]
    assert np.all(W[rows, col("FXA")] == 0.5)
    assert np.all(W[rows, col("FXB")] == -0.5)


def test_point_in_time_truncation():
    dates = weekdays(D_2021_01_01 - 70, 200)
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.01, (len(dates), len(INSTR)))
    W = target_weights(make_view(dates, r), PARAMS)
    for cut in (40, 77, 100):
        Wc = target_weights(make_view(dates[:cut], r[:cut]), PARAMS)
        assert np.array_equal(np.nan_to_num(Wc, nan=9), np.nan_to_num(W[:cut], nan=9))
