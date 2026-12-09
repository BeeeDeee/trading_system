import numpy as np
import pytest

from lab.framework.data import DataView
from strategy import target_weights, PARAMS, calendar_rows as _calendar

EPOCH_2009_10_01 = 14518   # days since 1970-01-01


def weekdays(n_days=850):
    d = (np.arange(n_days) + EPOCH_2009_10_01).astype("datetime64[D]")
    return d[np.is_busday(d)]


def make_view(sig_fn, n=105, n_days=850, universe=None, listed=None, close=None):
    """Returns r[t, j] = sigma_j(t) * (+1/-1 alternating): the window std is sigma_j."""
    dates = weekdays(n_days)
    T = dates.shape[0]
    s = np.where(np.arange(T) % 2 == 0, 1.0, -1.0)
    sig = sig_fn(T, n)
    ret_oc = sig * s[:, None]
    ret_co = np.zeros((T, n))
    if close is None:
        close = np.full((T, n), 10.0)
    if universe is None:
        universe = np.ones((T, n), dtype=bool)
    if listed is None:
        listed = np.ones((T, n), dtype=bool)
    delisting = np.zeros((T, n), dtype=bool)
    return DataView(
        dates=dates,
        instruments=tuple("E%d" % (j + 1) for j in range(n)),
        asset_class=tuple("us_equity" for _ in range(n)),
        ret_co=ret_co,
        ret_oc=ret_oc,
        tradable=listed.copy(),
        listed=listed,
        delisting=delisting,
        close=close,
        dollar_volume=np.full((T, n), 1e8),
        universe=universe,
        extras={},
        series={},
        cash_ret=np.zeros(T),
    )


def base_sig(T, n):
    return np.tile(0.01 + 0.0001 * np.arange(n), (T, 1))


def swap_sig_after(row):
    """Stock 0 (lowest vol) becomes the most volatile and stock n-1 the least volatile from `row` on."""
    def f(T, n):
        sig = base_sig(T, n)
        sig[row:, 0] = 0.05
        sig[row:, n - 1] = 0.001
        return sig
    return f


def rows_of(dates, ymd_list):
    out = []
    for y, m, dd in ymd_list:
        first = np.array([(y - 1970) * 12 + m - 1]).astype("datetime64[M]").astype("datetime64[D]")
        mm = (first.astype(np.int64) + (dd - 1)).astype("datetime64[D]")
        out.append(int(np.searchsorted(dates, mm[0])))
    return out


def test_calendar_reference_and_exit_rows():
    d = weekdays()
    r_rows, x_rows = _calendar(d, 1)
    exp_r = rows_of(d, [(2010, 1, 29), (2010, 4, 30), (2010, 7, 30), (2010, 10, 29), (2011, 1, 31)])
    exp_x = rows_of(d, [(2010, 2, 19), (2010, 5, 21), (2010, 8, 20), (2010, 11, 19), (2011, 2, 18)])
    assert r_rows[0] == rows_of(d, [(2009, 10, 30)])[0]
    assert list(r_rows[1:6]) == exp_r
    assert list(x_rows[1:6]) == exp_x
    _, x0 = _calendar(d, 0)
    _, x2 = _calendar(d, 2)
    assert list(x0[1:3]) == rows_of(d, [(2010, 2, 18), (2010, 5, 20)])     # the Thursday before
    assert list(x2[1:3]) == rows_of(d, [(2010, 2, 22), (2010, 5, 24)])     # the Monday after


def test_calendar_is_point_in_time():
    d = weekdays()
    r_full, x_full = _calendar(d, 1)
    for cut in (30, 200, 400, len(d) - 1):
        r_c, x_c = _calendar(d[:cut + 1], 1)
        for a, b in zip(r_c, x_c):
            if a <= cut:
                i = list(r_full).index(a)
                if b <= cut:
                    assert b == x_full[i]


def test_entrant_and_exit_weights_and_hold():
    p = {"exit_offset": 1, "vol_window": 20}
    d = weekdays()
    r1, r2 = rows_of(d, [(2010, 1, 29), (2010, 4, 30)])
    x2 = rows_of(d, [(2010, 5, 21)])[0]
    data = make_view(swap_sig_after(r2 - 10))
    W = target_weights(data, p)
    # first reference date: no previous index, no trade
    assert np.all(np.isnan(W[:r2]) | (W[:r2] == 0.0))
    row = W[r2]
    assert row[104] == pytest.approx(0.5)      # entrant
    assert row[0] == pytest.approx(-0.5)       # exit
    assert np.nansum(np.abs(row)) == pytest.approx(1.0)
    assert np.all(row[1:104] == 0.0)
    assert np.all(np.isnan(W[r2 + 1:x2]))      # held without rebalancing
    assert np.all(W[x2] == 0.0)                # flat at the open after the effective date
    gross = np.nansum(np.abs(W), axis=1)
    assert np.all(gross <= 1.0 + 1e-12)


def test_exit_offset_moves_exit_row():
    d = weekdays()
    r2 = rows_of(d, [(2010, 4, 30)])[0]
    data = make_view(swap_sig_after(r2 - 10))
    for off, ymd in ((0, (2010, 5, 20)), (2, (2010, 5, 24))):
        W = target_weights(data, {"exit_offset": off, "vol_window": 20})
        x = rows_of(d, [ymd])[0]
        assert np.all(W[x] == 0.0)
        assert np.all(np.isnan(W[r2 + 1:x]))


def test_vol_window_changes_selection():
    d = weekdays()
    r2 = rows_of(d, [(2010, 4, 30)])[0]
    T = d.shape[0]
    close = np.full((T, 105), 10.0)
    close[r2 - 35:r2 - 29, 104] = np.nan        # 7 invalid returns, inside the 40-row window only
    data = make_view(swap_sig_after(r2 - 10), close=close)
    W20 = target_weights(data, {"exit_offset": 1, "vol_window": 20})
    W40 = target_weights(data, {"exit_offset": 1, "vol_window": 40})
    # with a 40-row window stock 104 has 33 of 40 valid returns (< 90 %): not eligible, no entry
    assert W20[r2, 104] > 0
    assert not (W40[r2, 104] > 0)


def test_full_history_required():
    d = weekdays()
    r1 = rows_of(d, [(2010, 1, 29)])[0]
    data = make_view(swap_sig_after(r1 - 5))
    W = target_weights(data, {"exit_offset": 1, "vol_window": r1 + 1})
    # window would include row 0: no index at r1, so no trade at the next reference date either
    r2 = rows_of(d, [(2010, 4, 30)])[0]
    assert np.all(np.isnan(W[:r2 + 1]) | (W[:r2 + 1] == 0.0))


def test_missing_returns_exclude_stock():
    d = weekdays()
    r2 = rows_of(d, [(2010, 4, 30)])[0]
    T = d.shape[0]
    close = np.full((T, 105), 10.0)
    close[r2 - 5:r2 - 2, 104] = np.nan          # 3 missing prices -> 4 invalid returns of 20 (< 90 % valid)
    data = make_view(swap_sig_after(r2 - 10), close=close)
    W = target_weights(data, {"exit_offset": 1, "vol_window": 20})
    assert W[r2, 104] == 0.0
    # stock 0 still exits; the entrant is the next eligible name (stock 100 was outside before)
    assert W[r2, 0] < 0
    assert W[r2, 100] > 0


def test_leaving_index_goes_to_cash_without_respreading():
    d = weekdays()
    r2 = rows_of(d, [(2010, 4, 30)])[0]
    x2 = rows_of(d, [(2010, 5, 21)])[0]
    T = d.shape[0]
    uni = np.ones((T, 105), dtype=bool)
    uni[r2 + 3:, 104] = False
    data = make_view(swap_sig_after(r2 - 10), universe=uni)
    W = target_weights(data, {"exit_offset": 1, "vol_window": 20})
    assert W[r2, 104] == pytest.approx(0.5)
    assert W[r2 + 3, 104] == 0.0
    assert np.isnan(W[r2 + 3, 0])                 # other leg untouched
    assert np.all(np.isnan(W[r2 + 1:r2 + 3]))
    assert np.all(W[x2] == 0.0)


def test_exit_must_be_member_on_reference_date():
    d = weekdays()
    r2 = rows_of(d, [(2010, 4, 30)])[0]
    T = d.shape[0]
    uni = np.ones((T, 105), dtype=bool)
    uni[r2 - 2:, 0] = False                        # stock 0 left the S&P 500 before R
    data = make_view(base_sig, universe=uni)
    W = target_weights(data, {"exit_offset": 1, "vol_window": 20})
    # stock 0 drops out of P (not a member) and is replaced by stock 100, but it is not an exit: skip (flat)
    assert np.all(W[r2] == 0.0)


def test_primary_params_and_gross():
    assert PARAMS == {"exit_offset": 1, "vol_window": 252}
    data = make_view(swap_sig_after(500))
    W = target_weights(data, PARAMS)
    assert np.all(np.nansum(np.abs(W), axis=1) <= 1.0 + 1e-12)
