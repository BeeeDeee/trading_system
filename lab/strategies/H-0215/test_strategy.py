import numpy as np
import pytest

from lab.framework.data import DataView
from strategy import target_weights, PARAMS

NAMES = ("UNG", "UGA", "UNL", "USO", "USL", "DBO", "DBE")


def _dates(month_offset=456, n_days=120, skip_first=0):
    # month 456 after 1970-01 is 2008-01; weekdays only (holidays ignored for the test)
    start = np.array([month_offset]).astype("datetime64[M]").astype("datetime64[D]")[0]
    d = start + np.arange(n_days)
    d = d[np.is_busday(d)]
    return d[skip_first:]


def _view(dates, tradable=None, close=None):
    T, N = len(dates), len(NAMES)
    if tradable is None:
        tradable = np.ones((T, N), dtype=bool)
    if close is None:
        close = np.full((T, N), 10.0)
    z = np.zeros((T, N))
    return DataView(
        dates=dates,
        instruments=NAMES,
        asset_class=tuple("us_etf" for _ in NAMES),
        ret_co=z.copy(),
        ret_oc=z.copy(),
        tradable=tradable,
        listed=np.isfinite(close),
        delisting=np.zeros((T, N), dtype=bool),
        close=close,
        dollar_volume=np.full((T, N), 1e6),
        universe=None,
        extras={},
        series={},
        cash_ret=np.zeros(T),
    )


def _s(dates):
    m = dates.astype("datetime64[M]")
    s = np.zeros(len(dates), dtype=int)
    for i in range(len(dates)):
        s[i] = 1 if i == 0 or m[i] != m[i - 1] else s[i - 1] + 1
    return s


def c(name):
    return NAMES.index(name)


def test_primary_book_and_window():
    d = _dates()
    v = _view(d)
    w = target_weights(v, PARAMS)
    s = _s(d)
    assert w.shape == (len(d), len(NAMES))
    for t in range(len(d)):
        if s[t] == 3:
            exp = np.zeros(len(NAMES))
            exp[c("UNG")] = -0.25
            exp[c("UNL") if t + 1 >= 21 else c("DBE")] = 0.25   # UNL price history incl. row t
            exp[c("UGA")] = -0.25
            exp[c("USO")] = 0.25
            np.testing.assert_allclose(w[t], exp)
        elif 4 <= s[t] <= 7:
            assert np.all(np.isnan(w[t]))
        else:
            assert np.all(w[t] == 0.0)
    gross = np.nansum(np.abs(w), axis=1)
    assert np.all(gross <= 1.0 + 1e-12)
    assert np.all(np.nan_to_num(w[:, [c("USL"), c("DBO")]]) == 0.0)
    # entries in each of the months covered
    assert (s == 3).sum() == len(np.unique(d.astype("datetime64[M]")))


def test_unl_short_history_uses_dbe():
    d = _dates()
    close = np.full((len(d), len(NAMES)), 10.0)
    close[:, c("UNL")] = np.nan
    close[30:, c("UNL")] = 10.0           # UNL lists at row 30
    trad = np.isfinite(close)
    v = _view(d, tradable=trad, close=close)
    w = target_weights(v, PARAMS)
    s = _s(d)
    for t in np.nonzero(s == 3)[0]:
        hist = np.isfinite(close[: t + 1, c("UNL")]).sum()
        if hist >= 21:
            assert w[t, c("UNL")] == 0.25 and w[t, c("DBE")] == 0.0
        else:
            assert w[t, c("DBE")] == 0.25 and w[t, c("UNL")] == 0.0
        assert w[t, c("UNG")] == -0.25
    entries = np.nonzero(s == 3)[0]
    assert w[entries[0], c("DBE")] == 0.25        # row 2: UNL not listed
    assert w[entries[-1], c("UNL")] == 0.25       # later months: UNL has history


def test_pair_dropped_without_rescaling():
    d = _dates()
    s = _s(d)
    trad = np.ones((len(d), len(NAMES)), dtype=bool)
    e = np.nonzero(s == 3)[0][1:]         # skip month 1 (UNL history < 21 -> DBE hedge)
    trad[e[0], c("UGA")] = False          # pair B dropped in month 1
    trad[e[1], c("UNL")] = False          # pair A dropped in month 2
    trad[e[2], c("UNG")] = False          # pair A dropped in month 3
    trad[e[2], c("USO")] = False          # and pair B -> flat
    w = target_weights(_view(d, tradable=trad), PARAMS)
    assert w[e[0], c("UGA")] == 0 and w[e[0], c("USO")] == 0
    assert w[e[0], c("UNG")] == -0.25 and w[e[0], c("UNL")] == 0.25
    assert w[e[1], c("UNG")] == 0 and w[e[1], c("UNL")] == 0 and w[e[1], c("DBE")] == 0
    assert w[e[1], c("UGA")] == -0.25 and w[e[1], c("USO")] == 0.25
    assert np.all(w[e[2]] == 0.0)


def test_params_shift_window():
    d = _dates()
    s = _s(d)
    for start_bd in (3, 4, 5):
        for hold in (4, 5, 6):
            w = target_weights(_view(d), {"start_bd": start_bd, "hold": hold})
            entry = np.nonzero(w[:, c("UNG")] == -0.25)[0]
            assert np.all(s[entry] == start_bd - 1)
            nan_rows = np.all(np.isnan(w), axis=1)
            assert np.all((s[nan_rows] >= start_bd) & (s[nan_rows] <= start_bd + hold - 2))
            assert nan_rows.sum() == (hold - 1) * len(entry)


def test_partial_first_month_skipped():
    d = _dates(skip_first=5)              # data starts in the middle of the first month
    w = target_weights(_view(d), PARAMS)
    m = d.astype("datetime64[M]")
    first = m == m[0]
    assert np.all(w[first] == 0.0)
    assert np.any(w[~first, c("UNG")] == -0.25)


def test_point_in_time_truncation():
    d = _dates(n_days=200)
    full = target_weights(_view(d), PARAMS)
    for cut in (5, 17, 40, 77, 100):
        part = target_weights(_view(d[:cut]), PARAMS)
        np.testing.assert_array_equal(part, full[:cut])


def test_missing_instrument_raises():
    d = _dates()
    T = len(d)
    names = ("UNG", "UGA", "USO", "DBE")
    z = np.zeros((T, len(names)))
    v = DataView(dates=d, instruments=names, asset_class=tuple("us_etf" for _ in names),
                 ret_co=z, ret_oc=z, tradable=np.ones_like(z, dtype=bool), listed=np.ones_like(z, dtype=bool),
                 delisting=np.zeros_like(z, dtype=bool), close=z + 10, dollar_volume=z + 1e6,
                 universe=None, extras={}, series={}, cash_ret=np.zeros(T))
    with pytest.raises(Exception):
        target_weights(v, PARAMS)
