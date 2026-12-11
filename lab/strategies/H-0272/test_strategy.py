import numpy as np
import pytest
from lab.framework.data import DataView
from strategy import target_weights, PARAMS, event_sides

INSTR = ("GLD", "SLV", "DBB", "CPER", "PPLT", "PALL", "SPY", "IEF", "EFA", "TLT")
T = 120
KA = "exchange_holidays_row_1d.XSHG.anchored"
KN = "exchange_holidays_row_1d.XSHG.closed_next"


def make_view(T=T, oc=None, anch=None, cnext=None, listed=None):
    N = len(INSTR)
    days = np.arange(2 * T + 10).astype("datetime64[D]")
    dates = days[np.is_busday(days)][:T]
    ret_co = np.zeros((T, N))
    ret_oc = np.zeros((T, N)) if oc is None else oc
    lst = np.ones((T, N), dtype=bool) if listed is None else listed
    close = np.where(lst, 100.0, np.nan)
    a = np.ones(T) if anch is None else anch
    c = np.zeros(T) if cnext is None else cnext
    return DataView(
        dates=dates, instruments=INSTR, asset_class=tuple("us_etf" for _ in INSTR),
        ret_co=ret_co, ret_oc=np.where(lst, ret_oc, 0.0), tradable=lst.copy(), listed=lst,
        delisting=np.zeros((T, N), dtype=bool), close=close, dollar_volume=np.where(lst, 1e8, np.nan),
        universe=None, extras={}, series={KA: a, KN: c}, cash_ret=np.zeros(T),
    )


def col(name):
    return INSTR.index(name)


def ffill(w):
    out = w.copy()
    for t in range(1, out.shape[0]):
        if np.all(np.isnan(out[t])):
            out[t] = out[t - 1]
    return out


def scenario():
    oc = np.zeros((T, len(INSTR)))
    anch = np.ones(T)
    cnext = np.zeros(T)
    # single-session closure at row 50: never an event
    anch[50] = 0.0
    oc[50, col("GLD")] = -0.05
    # missing flag at row 60: never an event
    anch[60] = np.nan
    cnext[60] = 1.0
    oc[60, col("GLD")] = -0.05
    # closure run rows 80..83, d0 = 79; events at 80, 81, 82 (83 is the last closure session)
    cnext[79] = 1.0
    anch[80:84] = 0.0
    cnext[80:83] = 1.0
    oc[80, col("GLD")] = -0.01
    oc[81, col("GLD")] = 0.005
    oc[82, col("GLD")] = 0.02      # GLD now above d0: -1 event ends the hold
    oc[80, col("SLV")] = -0.01     # SLV +1 on 80, 81, 82
    oc[80, col("CPER")] = -0.01    # CPER too young (listed from row 40)
    oc[80, col("DBB")] = 0.01      # DBB rose: -1, never held
    listed = np.ones((T, len(INSTR)), dtype=bool)
    listed[:40, col("CPER")] = False
    return oc, anch, cnext, listed


def test_event_holds_and_weights():
    oc, anch, cnext, listed = scenario()
    d = make_view(oc=oc, anch=anch, cnext=cnext, listed=listed)
    w = ffill(target_weights(d, PARAMS))
    g, s, i, sp = col("GLD"), col("SLV"), col("IEF"), col("SPY")
    assert np.all(w[:80, g] == 0) and np.all(w[:80, s] == 0)
    assert w[79, i] == pytest.approx(0.4) and w[79, sp] == pytest.approx(0.6)
    assert w[80, g] == pytest.approx(0.1) and w[80, s] == pytest.approx(0.1)
    assert w[80, i] == pytest.approx(0.2)
    assert w[81, g] == pytest.approx(0.1)
    assert w[82, g] == 0.0                 # -1 event ends the hold
    assert w[82, s] == pytest.approx(0.1)
    assert w[84, s] == pytest.approx(0.1)  # restarted at 82, held rows 82..84
    assert w[85, s] == 0.0
    assert w[85, i] == pytest.approx(0.4)
    for name in ("CPER", "DBB", "PPLT", "PALL", "EFA", "TLT"):
        assert np.all(w[:, col(name)] == 0.0)
    assert np.all(np.abs(w).sum(axis=1) <= 1.0 + 1e-12)
    assert np.all(w >= 0)


def test_nan_rows_only_off_decision_days():
    oc, anch, cnext, listed = scenario()
    d = make_view(oc=oc, anch=anch, cnext=cnext, listed=listed)
    w = target_weights(d, PARAMS)
    assert not np.any(np.isnan(w[0]))
    assert not np.any(np.isnan(w[80])) and not np.any(np.isnan(w[82])) and not np.any(np.isnan(w[85]))
    assert np.all(np.isnan(w[30]))           # no change, row 30 is not a month start (Feb 12 1970)
    months = d.dates.astype("datetime64[M]")
    first = np.r_[True, months[1:] != months[:-1]]
    assert not np.any(np.isnan(w[first]))


def test_params_change_output():
    oc, anch, cnext, listed = scenario()
    d = make_view(oc=oc, anch=anch, cnext=cnext, listed=listed)
    w3 = ffill(target_weights(d, PARAMS))
    w2 = ffill(target_weights(d, {**PARAMS, "hold_days": 2}))
    assert w3[84, col("SLV")] == pytest.approx(0.1) and w2[84, col("SLV")] == 0.0
    w5 = ffill(target_weights(d, {**PARAMS, "slot_weight": 0.05}))
    assert w5[80, col("GLD")] == pytest.approx(0.05) and w5[80, col("IEF")] == pytest.approx(0.3)


def test_slots_scaled_pro_rata():
    oc = np.zeros((T, len(INSTR)))
    anch = np.ones(T)
    cnext = np.zeros(T)
    anch[80:83] = 0.0
    cnext[80:82] = 1.0
    for name in ("GLD", "SLV", "DBB"):
        oc[80, col(name)] = -0.01
    d = make_view(oc=oc, anch=anch, cnext=cnext)
    w = ffill(target_weights(d, {**PARAMS, "slot_weight": 0.15}))
    for name in ("GLD", "SLV", "DBB"):
        assert w[80, col(name)] == pytest.approx(0.4 / 3)
    assert w[80, col("IEF")] == pytest.approx(0.0, abs=1e-12)
    assert np.abs(w[80]).sum() == pytest.approx(1.0)


def test_point_in_time_truncation():
    oc, anch, cnext, listed = scenario()
    full = target_weights(make_view(oc=oc, anch=anch, cnext=cnext, listed=listed), PARAMS)
    for cut in (70, 80, 81, 82, 84, 100):
        tr = target_weights(make_view(T=cut, oc=oc[:cut], anch=anch[:cut], cnext=cnext[:cut],
                                      listed=listed[:cut]), PARAMS)
        np.testing.assert_array_equal(np.isnan(tr), np.isnan(full[:cut]))
        np.testing.assert_allclose(np.nan_to_num(tr), np.nan_to_num(full[:cut]))


def test_missing_series_raises():
    d = make_view()
    d2 = make_view()
    d2.series.pop(KN)
    target_weights(d, PARAMS)
    with pytest.raises(KeyError):
        target_weights(d2, PARAMS)


def test_event_sides():
    # the same event rule is copied into diagnostic.py
    oc, anch, cnext, listed = scenario()
    d = make_view(oc=oc, anch=anch, cnext=cnext, listed=listed)
    side, cols = event_sides(d)
    metals = ("GLD", "SLV", "DBB", "CPER", "PPLT", "PALL")
    rows, js = np.nonzero(side != 0)
    got = sorted(zip(rows.tolist(), [metals[j] for j in js.tolist()]))
    exp = sorted([(r, m) for r in (80, 81, 82) for m in ("GLD", "SLV", "DBB")])
    assert got == exp
    assert side[80, 0] == 1.0 and side[81, 0] == 1.0 and side[82, 0] == -1.0
    assert side[81, 2] == -1.0 and side[82, 1] == 1.0
