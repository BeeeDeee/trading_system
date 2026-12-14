import numpy as np
import pytest

from strategy import target_weights, PARAMS, second_sessions, rank_and_pick, signal_table, cohort_book
from lab.framework.data import DataView

TRUSTS = ("FXA", "FXB", "FXC", "FXE", "FXF", "FXY")
KEYS = ("AU", "GB", "CA", "DE", "CH", "JP")
INSTR = TRUSTS + ("SHY", "SHV", "BIL")


def _bdays(n):
    start = (np.zeros(1, dtype="datetime64[D]") + np.timedelta64(14610, "D"))[0]   # first day of 2010 (a Friday)
    return np.busday_offset(start, np.arange(n), roll="forward")


def test_second_sessions():
    d = _bdays(70)
    s = second_sessions(d)
    m = d.astype("datetime64[M]").astype(np.int64)
    for t in np.flatnonzero(s):
        assert m[t] == m[t - 1] and m[t - 1] != m[t - 2]
    # first month: data starts on its first session -> its second is not observable (rows 0, 1 never marked)
    months_marked = set(int(x) for x in m[s])
    assert int(m[0]) not in months_marked
    assert {int(m[0]) + 1, int(m[0]) + 2} <= months_marked
    assert s.sum() == len(months_marked)
    # second session of month 2 is the row after its first session
    t1 = int(np.flatnonzero(m == m[0] + 1)[0])
    assert s[t1 + 1] and not s[t1]


def test_rank_and_pick_halves_and_ties():
    y_now = np.array([4.0, 3.0, 2.0, 1.0, 0.5, 0.1])   # high half: FXA FXB FXC, low: FXE FXF FXY
    dy = np.array([0.1, 0.5, -0.2, 0.0, -0.3, 0.3])
    p = rank_and_pick(y_now, dy)
    assert list(p) == [0, 1, -1, 0, -1, 1]
    # level ties: alphabetical earlier ranks higher -> FXA..FXC high half
    p2 = rank_and_pick(np.ones(6), np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
    assert list(p2) == [-1, 0, 1, -1, 0, 1]
    # dy ties: long = alphabetically first of the top, short = last in order, never the same trust
    p3 = rank_and_pick(y_now, np.zeros(6))
    assert list(p3) == [1, 0, -1, 1, 0, -1]
    assert p.sum() == 0 and np.abs(p).sum() == 4


def test_signal_table_lookback_and_missing():
    months = np.arange(10)
    Y = np.tile(np.array([4.0, 3.0, 2.0, 1.0, 0.5, 0.1]), (10, 1))
    Y[:, 1] += np.arange(10) * 0.1       # FXB rises
    ok = np.ones(10, dtype=bool)
    out = signal_table(months, Y, ok, 3)
    assert all(o is None for o in out[:3])
    assert out[3] is not None and out[3][1] == 1
    ok2 = ok.copy(); ok2[5] = False
    assert signal_table(months, Y, ok2, 3)[5] is None
    Y2 = Y.copy(); Y2[2, 4] = np.nan      # y_past missing for month 5
    out2 = signal_table(months, Y2, ok, 3)
    assert out2[5] is None and out2[6] is not None
    # missing month in the decision list: no y_past -> no cohort
    months_gap = np.array([0, 1, 2, 4, 5, 6, 7, 8, 9, 10])
    out3 = signal_table(months_gap, Y, ok, 3)
    assert out3[3] is not None        # month 4 needs month 1 -> present
    assert out3[5] is None            # month 6 needs month 3 -> absent, no cohort
    assert out3[6] is not None        # month 7 needs month 4 -> present


def test_cohort_book():
    p = np.array([1.0, -1.0, 0, 0, 1.0, -1.0])
    q = -p
    pairs = [p, q, None, p]
    b = cohort_book(pairs, 2)
    assert np.allclose(b[0], 0.125 * p)
    assert np.allclose(b[1], 0.0)              # p + q cancel
    assert np.allclose(b[2], 0.125 * q)        # only q alive
    assert np.allclose(b[3], 0.125 * p)        # None formed nothing
    b1 = cohort_book(pairs, 1)
    assert np.allclose(b1[2], 0.0)
    b3 = cohort_book([p, p, p, p], 3)
    assert np.allclose(np.abs(b3[2]).sum(), 1.0)
    assert np.all(np.abs(b3).sum(axis=1) <= 1.0 + 1e-12)


def _view(T=300, seed=0, late_col=None, late_row=0):
    rng = np.random.default_rng(seed)
    d = _bdays(T)
    N = len(INSTR)
    listed = np.ones((T, N), dtype=bool)
    if late_col is not None:
        listed[:late_row, late_col] = False
    close = np.where(listed, 50.0, np.nan)
    ret = np.where(listed, rng.normal(0, 0.005, (T, N)), 0.0)
    # monthly stamps on the first session of every month
    m = d.astype("datetime64[M]").astype(np.int64)
    series = {}
    for k, key in enumerate(KEYS):
        vals = rng.normal(2.0 + k * 0.3, 0.5, m.max() - m.min() + 1)
        series["fred_oecd_10y_yields_1d." + key] = vals[m - m.min()]
    return DataView(
        dates=d, instruments=INSTR, asset_class=("us_etf",) * N,
        ret_co=ret * 0.3, ret_oc=ret, tradable=listed.copy(), listed=listed,
        delisting=np.zeros((T, N), dtype=bool), close=close,
        dollar_volume=np.where(listed, 1e8, np.nan), universe=None,
        extras={}, series=series, cash_ret=np.zeros(T),
    )


def test_end_to_end_weights():
    v = _view()
    w = target_weights(v, PARAMS)
    assert w.shape == (len(v.dates), len(INSTR))
    s = second_sessions(v.dates)
    assert np.all(np.isnan(w[~s]))
    dec = w[s]
    assert np.all(np.isfinite(dec))
    assert np.all(np.abs(dec).sum(axis=1) <= 1.0 + 1e-9)
    assert np.allclose(dec[:, 6:], 0.0)                 # peers never weighted
    assert np.allclose(dec.sum(axis=1), 0.0)            # dollar neutral
    assert np.abs(dec).sum() > 0
    # first lookback decision dates form no cohort
    assert np.allclose(dec[:PARAMS["lookback_months"]], 0.0)


def test_late_listing_blocks_cohorts():
    v = _view(T=500, late_col=2, late_row=200)
    w = target_weights(v, PARAMS)
    s = second_sessions(v.dates)
    rows = np.flatnonzero(s)
    assert np.allclose(w[rows[rows < 200]], 0.0)
    # yields are independent of the listing: the first decision after the listing forms a cohort
    assert np.abs(w[rows[rows >= 200][0]]).sum() > 0


def test_params_change_output():
    v = _view(seed=3)
    base = target_weights(v, PARAMS)
    for k, alt in (("hold_months", 3), ("lookback_months", 2)):
        p = dict(PARAMS); p[k] = alt
        w = target_weights(v, p)
        assert not np.allclose(np.nan_to_num(w, nan=9.0), np.nan_to_num(base, nan=9.0))


def test_missing_series_raises():
    v = _view()
    del v.series["fred_oecd_10y_yields_1d.JP"]
    with pytest.raises(KeyError):
        target_weights(v, PARAMS)
