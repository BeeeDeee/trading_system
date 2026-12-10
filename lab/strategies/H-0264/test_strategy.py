import numpy as np
import pytest
from lab.framework.data import DataView

from strategy import target_weights, PARAMS
from strategy import release_rows, event_sides, tilt_path, HOLD_DAYS, SERIES_KEY
from strategy import events

INSTR = ("SPY", "IEF", "TLT", "SHY", "SHV", "BIL")
SPY, IEF, TLT, SHY, SHV, BIL = range(6)


def make_view(T, series, close=None, with_series=True):
    N = len(INSTR)
    dates = (np.arange(T) + 0).astype("datetime64[D]")     # day 0 = first of a month; next month at row 31
    if close is None:
        close = np.full((T, N), 100.0)
    listed = np.isfinite(close)
    sers = {SERIES_KEY: np.asarray(series, dtype=np.float64)} if with_series else {}
    return DataView(
        dates=dates,
        instruments=INSTR,
        asset_class=tuple("us_etf" for _ in INSTR),
        ret_co=np.zeros((T, N)),
        ret_oc=np.zeros((T, N)),
        tradable=listed.copy(),
        listed=listed,
        delisting=np.zeros((T, N), dtype=bool),
        close=close,
        dollar_volume=np.where(listed, 1e9, np.nan),
        universe=None,
        extras={},
        series=sers,
        cash_ret=np.zeros(T),
    )


def carried(T, rows, vals):
    x = np.full(T, np.nan)
    for r, v in zip(rows, vals):
        x[r:] = v
    return x


# releases every 2 rows: +1 event at row 8, non-extreme release at row 10, -1 event at row 12 (lookback 3)
T = 40
REL_ROWS = [2, 4, 6, 8, 10, 12]
REL_VALS = [10.0, 20.0, 30.0, 40.0, 31.0, 0.0]
P = {"lookback_weeks": 3, "z_cut": 1.0}


def test_release_rows_carried_forward():
    x = carried(T, REL_ROWS, REL_VALS)
    assert list(np.flatnonzero(release_rows(x))) == REL_ROWS
    # an unchanged carried value is not a release; first finite row counts
    y = np.array([np.nan, 5.0, 5.0, 6.0, 6.0, 6.0, 4.0])
    assert list(np.flatnonzero(release_rows(y))) == [1, 3, 6]
    z = np.array([7.0, 7.0, 8.0])
    assert list(np.flatnonzero(release_rows(z))) == [0, 2]


def test_event_sides_by_hand():
    x = carried(T, REL_ROWS, REL_VALS)
    s = event_sides(x, 3, 1.0)
    # row 8: prev 10,20,30 mean 20 sd 10 -> z = 2 -> +1
    # row 10: prev 20,30,40 mean 30 sd 10 -> z = 0.1 -> none
    # row 12: prev 30,40,31 -> z ~ -6.1 -> -1
    assert list(np.flatnonzero(s)) == [8, 12]
    assert s[8] == 1.0 and s[12] == -1.0
    # fewer than lookback previous releases -> no event; z_cut raises the bar
    s5 = event_sides(x, 5, 1.0)                       # only row 12 has 5 previous releases
    assert np.all(s5[:12] == 0) and np.all(s5[13:] == 0)
    vals = np.array(REL_VALS[:5])
    z = (0.0 - vals.mean()) / vals.std(ddof=1)
    assert (z <= -1.0) == (s5[12] == -1.0)
    assert event_sides(x, 3, 2.5)[8] == 0.0           # z = 2 < 2.5


def test_tilt_path_replacement():
    s = np.zeros(30)
    s[8] = 1.0
    s[12] = -1.0
    t = tilt_path(s, 5)
    assert np.all(t[8:12] == 1.0)
    assert np.all(t[12:17] == -1.0)
    assert t[17] == 0.0 and t[7] == 0.0


def test_weights_known_rows():
    x = carried(T, REL_ROWS, REL_VALS)
    w = target_weights(make_view(T, x), P)
    assert w.shape == (T, 6)
    # expected sleeve per row
    exp = np.full(T, IEF)
    exp[8:12] = TLT
    exp[12:12 + HOLD_DAYS] = SHY
    decide = np.zeros(T, dtype=bool)
    decide[0] = True
    decide[31] = True                                  # first session of the next month
    decide[1:] |= exp[1:] != exp[:-1]
    assert list(np.flatnonzero(decide)) == [0, 8, 12, 17, 31]
    for t in range(T):
        if decide[t]:
            row = np.zeros(6)
            row[SPY] = 0.6
            row[exp[t]] = 0.4
            assert np.allclose(w[t], row), t
        else:
            assert np.all(np.isnan(w[t])), t
    dec = w[~np.isnan(w).any(axis=1)]
    assert np.all(np.abs(dec).sum(axis=1) <= 1.0 + 1e-12)
    assert np.all(dec >= 0)
    assert np.all(dec[:, [SHV, BIL]] == 0)


def test_tlt_missing_bar_keeps_ief():
    x = carried(T, REL_ROWS, REL_VALS)
    close = np.full((T, 6), 100.0)
    close[8:10, TLT] = np.nan
    w = target_weights(make_view(T, x, close=close), P)
    assert np.all(np.isnan(w[1:8]))
    assert np.isnan(w[8]).all()                        # sleeve stays IEF on row 8 (no change)
    assert w[10, TLT] == 0.4 and w[10, IEF] == 0.0     # TLT has a bar again inside the tilt


def test_params_change_output():
    x = carried(T, REL_ROWS, REL_VALS)
    v = make_view(T, x)
    base = target_weights(v, P)
    w_cut = target_weights(v, {"lookback_weeks": 3, "z_cut": 2.5})
    w_lb = target_weights(v, {"lookback_weeks": 4, "z_cut": 1.0})
    assert not np.array_equal(np.nan_to_num(base, nan=-1), np.nan_to_num(w_cut, nan=-1))
    assert not np.array_equal(np.nan_to_num(base, nan=-1), np.nan_to_num(w_lb, nan=-1))


def test_warmup_no_events_before_lookback():
    x = carried(T, REL_ROWS, REL_VALS)
    w = target_weights(make_view(T, x), {"lookback_weeks": 52, "z_cut": 1.0})
    dec = np.flatnonzero(~np.isnan(w).any(axis=1))
    assert list(dec) == [0, 31]
    assert np.allclose(w[dec][:, IEF], 0.4) and np.allclose(w[dec][:, SPY], 0.6)


def test_missing_series_raises():
    x = carried(T, REL_ROWS, REL_VALS)
    with pytest.raises(Exception):
        target_weights(make_view(T, x, with_series=False), P)


def test_point_in_time_truncation():
    x = carried(T, REL_ROWS, REL_VALS)
    full = target_weights(make_view(T, x), P)
    for cut in (5, 9, 13, 20):
        part = target_weights(make_view(cut, x[:cut]), P)
        assert np.array_equal(np.nan_to_num(full[:cut], nan=-1), np.nan_to_num(part, nan=-1))


def test_diagnostic_events():
    x = carried(T, REL_ROWS, REL_VALS)
    mask, side = events(make_view(T, x), P)
    assert list(np.flatnonzero(mask.any(axis=1))) == [8, 12]
    assert mask[8, TLT] and mask[8, IEF] and mask[12, TLT] and mask[12, IEF]
    assert mask.sum() == 4
    assert side[8, TLT] == 1.0 and side[8, IEF] == 1.0
    assert side[12, TLT] == -1.0 and side[12, IEF] == -1.0
    assert not mask[:, [SPY, SHY, SHV, BIL]].any()


def test_primary_params():
    assert PARAMS == {"lookback_weeks": 52, "z_cut": 1.0}
