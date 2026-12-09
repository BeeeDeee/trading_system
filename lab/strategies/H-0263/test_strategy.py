import dataclasses

import numpy as np
import pytest

from lab.framework.data import DataView, synthetic
from strategy import PARAMS, target_weights, _event_pairs


def events(view, params):
    """Event mask from the strategy's event rule (diagnostic.py holds a verbatim copy)."""
    e, j = _event_pairs(view, params)
    mask = np.zeros((T, N), bool)
    mask[e, j] = True
    return mask, None

T, N = 600, 12
R = 50                      # year-ago reaction row; weekday calendar -> p = R + 260 = 310
P_ROW = R + 260


def make_view(flag=None, universe=None, listed=None, tradable=None, holiday=None):
    d0 = synthetic().dates[0]
    dates = np.busday_offset(d0, np.arange(T + 1), roll="forward")   # pure weekday calendar
    dates = dates[:T] if holiday is None else np.delete(dates, holiday)
    ret_oc = np.tile(0.0001 * np.arange(N), (T, 1))              # stock 11 is the biggest winner
    ret_co = np.zeros((T, N))
    lst = np.ones((T, N), bool) if listed is None else listed
    ret_oc = np.where(lst, ret_oc, 0.0)
    trd = lst.copy() if tradable is None else tradable
    uni = lst.copy() if universe is None else universe
    dv = np.where(lst, np.tile(np.arange(1, N + 1, dtype=float), (T, 1)), np.nan)
    fl = np.zeros((T, N), dtype=np.float32) if flag is None else flag
    return DataView(
        dates=dates,
        instruments=tuple("E%d" % (k + 1) for k in range(N)),
        asset_class=tuple("us_equity" for _ in range(N)),
        ret_co=ret_co, ret_oc=ret_oc, tradable=trd, listed=lst,
        delisting=np.zeros((T, N), bool), close=np.where(lst, 10.0, np.nan),
        dollar_volume=dv, universe=uni, extras={"ea_reaction_day": fl}, series={},
        cash_ret=np.zeros(T),
    )


def flags(*pairs):
    f = np.zeros((T, N), dtype=np.float32)
    for r, j in pairs:
        f[r, j] = 1.0
    return f


def slot_rows(w, j, view):
    """Rows where stock j weighs more than its dollar-volume core share (all members, dv = k + 1)."""
    ratio = w / (np.arange(1, N + 1) / 78.0)       # non-slot stocks: 1 - slot total
    return [t for t in range(T) if ratio[t, j] > ratio[t].min() + 1e-9]


def test_dates_are_weekdays_and_p_row():
    v = make_view()
    assert np.busday_count(v.dates[R], v.dates[P_ROW]) == 260
    assert v.dates[P_ROW].astype(np.int64) == v.dates[R].astype(np.int64) + 364


def test_core_weights_dollar_volume():
    w = target_weights(make_view(), PARAMS)
    assert np.all(np.isfinite(w))
    np.testing.assert_allclose(w[400], np.arange(1, N + 1) / 78.0)
    np.testing.assert_allclose(np.abs(w).sum(axis=1), 1.0)
    assert (w >= 0).all()


def test_event_and_slot_rows_primary():
    v = make_view(flag=flags((R, 11)))
    e = PARAMS["lead_sessions"]
    w = target_weights(v, PARAMS)
    ev = P_ROW - e                      # 304
    assert slot_rows(w, 11, v) == [ev, ev + 1, ev + 2, ev + 3]
    S = 0.04
    np.testing.assert_allclose(w[ev, 11], 12 / 78.0 * (1 - S) + S)
    np.testing.assert_allclose(w[ev, 0], 1 / 78.0 * (1 - S))
    np.testing.assert_allclose(w[ev + 4], np.arange(1, N + 1) / 78.0)
    assert np.abs(w).sum(axis=1).max() <= 1.0 + 1e-12
    mask, side = events(v, PARAMS)
    assert side is None
    assert list(zip(*np.nonzero(mask))) == [(ev, 11)]


def test_lead_param_moves_event():
    v = make_view(flag=flags((R, 11)))
    for lead in (5, 6, 7):
        p = dict(PARAMS, lead_sessions=lead)
        mask, _ = events(v, p)
        assert list(zip(*np.nonzero(mask))) == [(P_ROW - lead, 11)]


def test_holiday_on_target_date_moves_event_to_next_session():
    # weekday 304 (6 weekdays before p) is a holiday: rows from 304 on are the weekdays 305, 306, ...
    v = make_view(flag=flags((R, 11)), holiday=P_ROW - 6)
    mask, _ = events(v, PARAMS)
    assert list(zip(*np.nonzero(mask))) == [(P_ROW - 6, 11)]
    assert np.busday_count(v.dates[P_ROW - 6], v.dates[P_ROW - 1]) == 5   # p now sits at row 309


def test_winner_quantile():
    v = make_view(flag=flags((R, 11), (R, 10), (R, 9), (R, 5)))
    ev = P_ROW - 6
    m1, _ = events(v, dict(PARAMS, winner_quantile=0.1))     # 12 * 0.1 = 1.2 -> ranks 0, 1
    assert sorted(np.nonzero(m1[ev])[0].tolist()) == [10, 11]
    m2, _ = events(v, dict(PARAMS, winner_quantile=0.2))     # 2.4 -> ranks 0, 1, 2
    assert sorted(np.nonzero(m2[ev])[0].tolist()) == [9, 10, 11]
    assert m1.sum() == 2 and m2.sum() == 3


def test_guard_recent_release():
    ev = P_ROW - 6
    v = make_view(flag=flags((R, 11), (ev - 39, 11), (R, 10), (ev - 40, 10)))
    mask, _ = events(v, PARAMS)
    assert not mask[ev, 11]             # release inside the 40 sessions up to t
    assert mask[ev, 10]                 # release 40 sessions back is outside the window


def test_nan_flag_and_no_history():
    f = flags((R, 11))
    f[:, 10] = np.nan
    v = make_view(flag=f)
    mask, _ = events(v, PARAMS)
    assert mask.sum() == 1
    # no reaction a year earlier -> nothing
    v2 = make_view(flag=flags((R + 300, 11)))
    m2, _ = events(v2, PARAMS)
    assert m2.sum() == 0


def test_late_listing_excluded_from_history_and_ranking():
    listed = np.ones((T, N), bool)
    listed[:150, 11] = False            # 252-session history at row 364 needs row 112
    v = make_view(flag=flags((R + 60, 11), (R, 10), (R, 9)), listed=listed)
    mask, _ = events(v, PARAMS)
    ev = P_ROW - 6
    # stock 11 is excluded: 11 eligible, 1.1 -> ranks 0, 1 = stocks 10, 9
    assert sorted(np.nonzero(mask[ev])[0].tolist()) == [9, 10]
    assert not mask[:, 11].any()


def test_leaving_universe_closes_slot():
    uni = np.ones((T, N), bool)
    ev = P_ROW - 6
    uni[ev + 2:, 11] = False
    v = make_view(flag=flags((R, 11)), universe=uni)
    w = target_weights(v, PARAMS)
    assert w[ev, 11] > 12 / 78.0 and w[ev + 1, 11] > 12 / 78.0
    assert w[ev + 2, 11] == 0.0 and w[ev + 3, 11] == 0.0
    np.testing.assert_allclose(np.abs(w[ev + 2]).sum(), 1.0)


def test_untradable_closes_slot():
    trd = np.ones((T, N), bool)
    ev = P_ROW - 6
    trd[ev + 1, 11] = False
    v = make_view(flag=flags((R, 11)), tradable=trd)
    w = target_weights(v, PARAMS)
    assert w[ev, 11] > 12 / 78.0
    np.testing.assert_allclose(w[ev + 1:ev + 4, 11], 12 / 78.0)   # back to core only


def test_slot_cap():
    v = make_view(flag=flags(*[(R, j) for j in range(N)]))
    w = target_weights(v, dict(PARAMS, winner_quantile=1.0))
    ev = P_ROW - 6
    S = 0.40 / N                        # 12 slots * 4 % = 48 % > 40 % -> scaled to 40 %
    np.testing.assert_allclose(w[ev], np.arange(1, N + 1) / 78.0 * 0.6 + S)
    np.testing.assert_allclose(w[ev].sum(), 1.0)


def test_point_in_time_truncation():
    v = make_view(flag=flags((R, 11), (R + 3, 10), (R + 7, 9)))
    full = target_weights(v, PARAMS)
    for cut in (300, 304, 305, 309, 320):
        vt = dataclasses.replace(
            v, dates=v.dates[:cut], ret_co=v.ret_co[:cut], ret_oc=v.ret_oc[:cut],
            tradable=v.tradable[:cut], listed=v.listed[:cut], delisting=v.delisting[:cut],
            close=v.close[:cut], dollar_volume=v.dollar_volume[:cut], universe=v.universe[:cut],
            extras={"ea_reaction_day": v.extras["ea_reaction_day"][:cut]}, cash_ret=v.cash_ret[:cut])
        np.testing.assert_array_equal(target_weights(vt, PARAMS), full[:cut])


def test_missing_flag_raises():
    v = make_view()
    v2 = dataclasses.replace(v, extras={})
    with pytest.raises(KeyError):
        target_weights(v2, PARAMS)
