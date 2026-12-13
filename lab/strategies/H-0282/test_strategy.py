import numpy as np
import pytest

from strategy import PARAMS, target_weights
from strategy import (build_book, carry_matrix, credit_state, daily_returns, legs, month_end_rows,
                      vix_beta, vix_state, vol63, UNIVERSE)


def _weekdays(n_days, start=0):
    d = np.arange(start, start + n_days).astype("datetime64[D]")   # day 0 = 1970-01-01 (Thursday)
    return d[np.is_busday(d)]


class _Fake:
    def __init__(self, T, series):
        self.dates = np.arange(T).astype("datetime64[D]")
        self.instruments = UNIVERSE + ("XTRA",)
        self.series = series

    def col(self, name):
        return self.instruments.index(name)


def test_params_match_card():
    assert PARAMS == {"n_estimators": 100, "top_n": 4}


# ------------------------------------------------------------------ calendar
def test_month_end_rows_full_weekday_calendar():
    d = _weekdays(400)
    dec = month_end_rows(d)
    m = d.astype("datetime64[M]")
    expected = np.zeros(len(d), dtype=bool)
    expected[:-1] = m[1:] != m[:-1]
    expected[-1] = np.busday_offset(d[-1], 1).astype("datetime64[M]") != m[-1]
    assert np.array_equal(dec, expected)
    # January 1970 ends on Saturday the 31st: Friday Jan 30 (day 29) is the decision
    assert d[dec][0] == np.arange(29, 30).astype("datetime64[D]")[0]
    assert dec.sum() == 13


def test_month_end_holiday_fallback_is_next_row():
    d = _weekdays(60)
    jan30 = np.arange(29, 30).astype("datetime64[D]")[0]
    d = d[d != jan30]                                  # Jan 30 is a holiday
    dec = month_end_rows(d)
    chosen = d[dec]
    feb2 = np.arange(32, 33).astype("datetime64[D]")[0]   # Monday Feb 2 1970
    jan29 = np.arange(28, 29).astype("datetime64[D]")[0]
    assert feb2 in chosen and jan29 not in chosen
    assert dec.sum() == 2                              # late January decision + end of February


def test_month_end_point_in_time():
    d = _weekdays(300)
    full = month_end_rows(d)
    for cut in (5, 21, 22, 100, 150):
        assert np.array_equal(month_end_rows(d[:cut]), full[:cut])


# ------------------------------------------------------------------ carry
def _series(T):
    s = {}
    const = {"fred_macro.DGS2": 2.0, "fred_macro.DGS10": 4.0, "fred_dtb3.DTB3": 1.0,
             "fred_moody_yields_1d.DAAA": 5.0, "fred_moody_yields_1d.DBAA": 6.0,
             "fred_macro.VIXCLS": 20.0}
    for k, v in const.items():
        s[k] = np.full(T, v)
    oecd = {"US": 4.0, "DE": 3.0, "JP": 1.0, "GB": 5.0, "AU": 6.0, "CA": 4.5, "CH": 2.0, "SE": 3.5}
    for k, v in oecd.items():
        s["fred_oecd_10y_yields_1d." + k] = np.full(T, v)
    return s


def test_carry_hand_values():
    T = 3
    data = _Fake(T, _series(T))
    c = carry_matrix(data)
    # slope 2, ylong 5, tbill 1
    exp = {"SHY": 1.0, "IEI": 2.0 + 0.75 - 1.0, "IEF": 3.0, "TLH": 4.5 - 1.0, "TLT": 4.0,
           "LQD": 4.0 + (5.5 - 5.0) - 1.0, "GLD": -1.0,
           "FXE": -1.0, "FXY": -3.0, "FXB": 1.0, "FXA": 2.0, "FXC": 0.5, "FXF": -2.0}
    for k, v in exp.items():
        assert np.allclose(c[:, data.col(k)], v), k
    foreign = 0.576 * 3 + 0.136 * 1 + 0.119 * 5 + 0.091 * 4.5 + 0.042 * 3.5 + 0.036 * 2
    assert np.allclose(c[:, data.col("UUP")], 4.0 - foreign)
    assert np.all(np.isnan(c[:, data.col("XTRA")]))


def test_carry_nan_propagates_and_missing_series_raises():
    T = 4
    s = _series(T)
    s["fred_oecd_10y_yields_1d.JP"][:2] = np.nan
    data = _Fake(T, s)
    c = carry_matrix(data)
    assert np.all(np.isnan(c[:2, data.col("FXY")])) and np.all(np.isnan(c[:2, data.col("UUP")]))
    assert np.all(np.isfinite(c[2:, data.col("FXY")]))
    del s["fred_dtb3.DTB3"]
    with pytest.raises(KeyError):
        carry_matrix(_Fake(T, s))


# ------------------------------------------------------------------ features
def test_daily_returns_compound_and_validity():
    ret_co = np.array([[0.0], [0.01], [0.0], [0.02]])
    ret_oc = np.array([[0.0], [0.02], [0.0], [-0.01]])
    listed = np.array([[True], [True], [True], [True]])
    close = np.array([[1.0], [1.0], [np.nan], [1.0]])
    r, v = daily_returns(ret_co, ret_oc, listed, close)
    assert np.isclose(r[1, 0], 1.01 * 1.02 - 1)
    assert list(v[:, 0]) == [False, True, False, False]


def test_vol63_known_value_and_min_days():
    T = 80
    r = np.where(np.arange(T) % 2 == 0, 0.01, -0.01)[:, None]
    valid = np.ones((T, 1), dtype=bool)
    v = vol63(r, valid)
    assert np.all(np.isnan(v[:49]))                     # fewer than 50 valid days
    win = r[T - 63:, 0]
    assert np.isclose(v[-1, 0], np.std(win, ddof=1) * np.sqrt(252))
    valid2 = valid.copy()
    valid2[40:70] = False                               # only 33 valid in last 63 at row 79... -> NaN
    assert np.isnan(vol63(r, valid2)[-1, 0])


def test_vix_beta_exact_slope_and_alignment():
    rng = np.random.default_rng(1)
    T = 300
    lv = np.cumsum(rng.normal(0, 0.05, T)) + 3.0
    vix = np.exp(lv)
    dlv = np.r_[np.nan, np.diff(lv)]
    r = np.zeros((T, 2))
    r[:-1, 0] = -0.5 * dlv[1:]                          # return on session t-1 vs VIX change arriving at row t
    r[:-1, 1] = 0.3 * dlv[1:] + 0.001
    valid = np.ones((T, 2), dtype=bool)
    b = vix_beta(r, valid, vix)
    assert np.all(np.isnan(b[:200]))
    assert np.allclose(b[260:, 0], -0.5) and np.allclose(b[260:, 1], 0.3)


def test_vix_state_and_credit_state():
    T = 300
    vix = np.arange(1, T + 1, dtype=float)
    f4 = vix_state(vix)
    assert np.all(np.isnan(f4[:251]))
    assert np.isclose(f4[251], np.log(252.0 / np.median(np.arange(1, 253))))
    vix2 = vix.copy()
    vix2[10] = np.nan
    assert np.isnan(vix_state(vix2)[255]) and np.isfinite(vix_state(vix2)[262])
    aaa = np.full(100, 5.0)
    baa = 6.0 + 0.01 * np.arange(100)
    f5 = credit_state(aaa, baa)
    assert np.all(np.isnan(f5[:63])) and np.allclose(f5[63:], 0.63)


# ------------------------------------------------------------------ book
def test_legs_ties_and_order():
    s = np.array([5.0, 1.0, 3.0, 3.0, 0.0, 9.0])
    e = np.array([True, True, True, True, True, False])
    lo, sh = legs(s, e, 2)
    assert list(lo) == [0, 2] and sorted(sh) == [1, 4]


def _book_inputs(T=200, N=14, seed=0):
    rng = np.random.default_rng(seed)
    score = rng.normal(size=(T, N))
    scored = np.ones((T, N), dtype=bool)
    day_ok = np.ones(T, dtype=bool)
    listed = np.ones((T, N), dtype=bool)
    decision = np.zeros(T, dtype=bool)
    decision[[10, 31, 52, 73, 94]] = True
    return score, scored, day_ok, listed, decision


def test_book_two_overlapping_sleeves():
    score, scored, day_ok, listed, decision = _book_inputs()
    w = build_book(score, scored, day_ok, decision, listed, 4)
    assert np.all(np.isnan(w[~decision]))
    s0 = np.zeros(14)
    lo, sh = legs(score[10], scored[10], 4)
    s0[lo], s0[sh] = 0.0625, -0.0625
    assert np.allclose(w[10], s0)                       # first sleeve alone, other half cash
    s1 = np.zeros(14)
    lo, sh = legs(score[31], scored[31], 4)
    s1[lo], s1[sh] = 0.0625, -0.0625
    assert np.allclose(w[31], s0 + s1)
    s2 = np.zeros(14)
    lo, sh = legs(score[52], scored[52], 4)
    s2[lo], s2[sh] = 0.0625, -0.0625
    assert np.allclose(w[52], s1 + s2)                  # sleeve 0 closed at the second following decision
    rows = w[decision]
    assert np.all(np.abs(rows).sum(axis=1) <= 1.0 + 1e-12)
    assert np.all(np.abs(rows) <= 0.125 + 1e-12)


def test_book_no_decision_slot_is_cash_and_fewer_than_12():
    score, scored, day_ok, listed, decision = _book_inputs()
    day_ok[31] = False                                  # f4/f5 missing on the second decision
    scored[52, :3] = False                              # only 11 scored on the third decision
    w = build_book(score, scored, day_ok, decision, listed, 4)
    w10 = w[10].copy()
    assert np.allclose(w[31], w10)                      # slot 1 stays cash, slot 0 continues
    assert np.allclose(w[52], 0.0)                      # slot 0 ended, no new sleeve, slot 1 is cash
    score[73] = np.nan                                  # before first refit: no scores
    w2 = build_book(score, scored, day_ok, decision, listed, 4)
    assert np.allclose(w2[73], 0.0)                     # slot 0 cash since 52, slot 1 unscored -> cash
    assert np.abs(w2[94]).sum() == pytest.approx(0.5)


def test_book_top_n_changes_weights_and_delisting():
    score, scored, day_ok, listed, decision = _book_inputs()
    w3 = build_book(score, scored, day_ok, decision, listed, 3)
    w5 = build_book(score, scored, day_ok, decision, listed, 5)
    assert (np.abs(w3[10]) > 0).sum() == 6 and (np.abs(w5[10]) > 0).sum() == 10
    assert np.isclose(np.abs(w3[10]).sum(), 0.5) and np.isclose(np.abs(w5[10]).sum(), 0.5)
    assert not np.allclose(w3[31], w5[31])
    lo, _ = legs(score[10], scored[10], 4)
    listed[20:, lo[0]] = False
    scored[20:, lo[0]] = False
    w = build_book(score, scored, day_ok, decision, listed, 4)
    assert w[31, lo[0]] == 0.0                          # delisted name's slot stays in cash


def test_book_point_in_time():
    score, scored, day_ok, listed, decision = _book_inputs()
    full = build_book(score, scored, day_ok, decision, listed, 4)
    for cut in (30, 53, 90):
        part = build_book(score[:cut], scored[:cut], day_ok[:cut], decision[:cut], listed[:cut], 4)
        assert np.array_equal(np.isnan(part), np.isnan(full[:cut]))
        assert np.allclose(np.nan_to_num(part), np.nan_to_num(full[:cut]))
