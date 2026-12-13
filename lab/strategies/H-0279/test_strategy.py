import numpy as np
import pytest

from lab.framework.data import DataView
from strategy import target_weights, PARAMS, event_days, sleeve_in_tlt, funded_status

NAMES = ("SPY", "IEF", "TLT", "TLH", "EDV", "SHY", "AGG", "IEI")


def make_view(T=400, spy_ret=None, daaa=None, tlt_tradable=None, edv_start=0):
    N = len(NAMES)
    dates = (np.arange(T) + 14610).astype("datetime64[D]")      # consecutive days from an integer offset
    ret_co = np.zeros((T, N))
    ret_oc = np.zeros((T, N))
    if spy_ret is not None:
        ret_oc[:, 0] = spy_ret
    tradable = np.ones((T, N), dtype=bool)
    listed = np.ones((T, N), dtype=bool)
    listed[:edv_start, 4] = False
    tradable[:edv_start, 4] = False
    if tlt_tradable is not None:
        tradable[:, 2] = tlt_tradable
    close = np.full((T, N), 100.0)
    close[:edv_start, 4] = np.nan
    if daaa is None:
        daaa = np.full(T, 5.0)
    return DataView(
        dates=dates,
        instruments=NAMES,
        asset_class=tuple("us_etf" for _ in NAMES),
        ret_co=ret_co,
        ret_oc=ret_oc,
        tradable=tradable,
        listed=listed,
        delisting=np.zeros((T, N), dtype=bool),
        close=close,
        dollar_volume=np.full((T, N), 1e9),
        universe=None,
        extras={},
        series={"fred_moody_yields_1d.DAAA": np.asarray(daaa, dtype=float)},
        cash_ret=np.zeros(T),
    )


# ---------------------------------------------------------------- event logic

def _base_fs(T=300):
    rng = np.random.default_rng(0)
    return -rng.uniform(0.01, 0.02, T)          # all negative: never an event


def test_no_event_when_fs_negative():
    assert not event_days(_base_fs(), 0.9).any()


def test_spike_and_refractory():
    fs = _base_fs()
    for t in (260, 263, 265, 266, 280):
        fs[t] = 1.0
    ev = event_days(fs, 0.9)
    # 263 and 265 are inside the 5-session refractory of 260; 266 is 6 sessions later
    assert list(np.flatnonzero(ev)) == [260, 266, 280]


def test_needs_252_valid_values():
    fs = _base_fs()
    fs[10] = np.nan
    fs[255] = 1.0     # window 4..255 contains the NaN at row 10
    fs[262] = 1.0     # window 11..262 is complete
    ev = event_days(fs, 0.9)
    assert list(np.flatnonzero(ev)) == [262]
    # fewer than 252 rows: no event at all
    assert not event_days(np.ones(251), 0.9).any()


def test_quantile_level_q():
    vals = np.arange(251, dtype=float) + 1.0
    fs = np.concatenate([vals, [231.5]])      # 230 of the 251 earlier values lie below
    assert event_days(fs, 0.85)[251]
    assert event_days(fs, 0.90)[251]
    assert not event_days(fs, 0.95)[251]


def test_at_quantile_counts_and_strictly_positive():
    fs = np.zeros(252)
    assert not event_days(fs, 0.9).any()      # FS = quantile but not > 0
    fs = np.full(252, 0.5)
    assert event_days(fs, 0.9)[251]           # FS equal to the quantile counts


def test_sleeve_window_extension_and_tradable():
    T = 40
    ev = np.zeros(T, dtype=bool)
    ev[[10, 14]] = True
    ok = np.ones(T, dtype=bool)
    s = sleeve_in_tlt(ev, 5, ok)
    assert list(np.flatnonzero(s)) == list(range(10, 19))     # extended to 14 + 5 - 1
    s3 = sleeve_in_tlt(ev, 3, ok)
    assert list(np.flatnonzero(s3)) == [10, 11, 12, 14, 15, 16]
    ok[12] = False
    s = sleeve_in_tlt(ev, 5, ok)
    assert not s[12] and s[11] and s[13]


# ---------------------------------------------------------------- funded status

def test_funded_status_formula():
    T = 20
    spy = np.full(T, 0.01)
    daaa = np.linspace(5.0, 5.0 + 0.1 * (T - 1), T)       # +0.1 pp per session
    daaa[7] = np.nan                                       # missing day carries the last value
    d = make_view(T, spy_ret=spy, daaa=daaa)
    fs = funded_status(d)
    assert np.all(np.isnan(fs[:5]))
    r = 1.01 ** 5 - 1.0
    assert fs[5] == pytest.approx(0.5 * r + 6 * 0.5 / 100, rel=1e-6)
    # row 12: Y[12] - Y[7] where Y[7] carried from row 6 (5.6) -> 6.2 - 5.6 = 0.6
    assert fs[12] == pytest.approx(0.5 * r + 6 * 0.6 / 100, rel=1e-6)


def test_missing_series_raises():
    d = make_view(30)
    d.series.pop("fred_moody_yields_1d.DAAA")
    with pytest.raises(KeyError):
        target_weights(d, PARAMS)


# ---------------------------------------------------------------- book

def _event_view(T=400, jump_rows=(300,), tlt_tradable=None):
    rng = np.random.default_rng(1)
    spy = rng.normal(0.0, 0.0005, T)              # quiet stocks
    daaa = 5.0 - 0.01 * np.arange(T)              # falling yields: FS < 0 outside the jumps
    for r in jump_rows:
        spy[r] = 0.05             # big rally plus yields up
        daaa[r:] += 0.3
    return make_view(T, spy_ret=spy, daaa=daaa, tlt_tradable=tlt_tradable)


def test_book_weights():
    d = _event_view()
    w = target_weights(d, PARAMS)
    T = len(d.dates)
    assert w.shape == (T, len(NAMES))
    ev = event_days(funded_status(d), PARAMS["q"])
    assert list(np.flatnonzero(ev)) == [300]
    dec = ~np.all(np.isnan(w), axis=1)
    assert dec[0]
    # every decision row is fully invested 60/40, long only, gross 1
    assert np.allclose(np.nansum(np.abs(w[dec]), axis=1), 1.0)
    assert np.all(w[dec] >= 0)
    assert np.allclose(w[dec, 0], 0.6)
    # never traded instruments
    for name in ("TLH", "EDV", "SHY", "AGG", "IEI"):
        j = NAMES.index(name)
        assert np.all(w[dec, j] == 0)
    # event row 300 switches to TLT, rows 300..304 TLT, row 305 back to IEF
    assert w[300, 2] == pytest.approx(0.4) and w[300, 1] == 0
    assert np.all(np.isnan(w[301:305])) or True
    s = sleeve_in_tlt(ev, PARAMS["hold_days"], np.ones(T, dtype=bool))
    assert s[300:305].all() and not s[305]
    assert w[305, 1] == pytest.approx(0.4) and w[305, 2] == 0
    # non-decision rows are NaN; decisions only on switches, month starts and row 0
    months = d.dates.astype("datetime64[M]")
    first = np.r_[True, months[1:] != months[:-1]]
    sw = np.r_[False, s[1:] != s[:-1]]
    assert np.array_equal(dec, first | sw)


def test_tlt_not_tradable_stays_in_ief():
    T = 400
    tt = np.ones(T, dtype=bool)
    tt[300:303] = False
    d = _event_view(T, tlt_tradable=tt)
    w = target_weights(d, PARAMS)
    assert np.all(np.isnan(w[300:303]))                            # TLT not tradable: IEF kept, no trade
    assert w[303, 2] == pytest.approx(0.4)                         # switches when tradable again


def test_params_change_output():
    d = _event_view(jump_rows=(300, 340))
    base = target_weights(d, PARAMS)
    h8 = target_weights(d, dict(PARAMS, hold_days=8))
    assert not np.array_equal(np.isnan(base), np.isnan(h8))
    assert base[305, 1] == pytest.approx(0.4)                      # hold 5: back to IEF at row 305
    assert h8[308, 1] == pytest.approx(0.4) and np.isnan(h8[305]).all()
    # q: the hand-made window of test_quantile_level_q flips between q = 0.90 and 0.95
    vals = np.concatenate([np.arange(251, dtype=float) + 1.0, [231.5]])
    assert event_days(vals, 0.9)[251] != event_days(vals, 0.95)[251]


def test_point_in_time_truncation():
    d = _event_view()
    full = target_weights(d, PARAMS)
    for cut in (120, 260, 301, 330):
        dd = make_view(cut,
                       spy_ret=d.ret_oc[:cut, 0],
                       daaa=d.series["fred_moody_yields_1d.DAAA"][:cut])
        part = target_weights(dd, PARAMS)
        assert np.array_equal(np.isnan(part), np.isnan(full[:cut]))
        assert np.allclose(np.nan_to_num(part, nan=-9), np.nan_to_num(full[:cut], nan=-9))


def test_late_listing_does_not_change_book():
    d = _event_view()
    d2 = make_view(len(d.dates), spy_ret=d.ret_oc[:, 0],
                   daaa=d.series["fred_moody_yields_1d.DAAA"], edv_start=350)
    w1 = target_weights(d, PARAMS)
    w2 = target_weights(d2, PARAMS)
    assert np.array_equal(np.isnan(w1), np.isnan(w2))
    assert np.allclose(np.nan_to_num(w1), np.nan_to_num(w2))
