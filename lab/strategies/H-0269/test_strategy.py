import numpy as np
import pytest

from strategy import target_weights, PARAMS
from strategy import (civil_to_days, days_to_civil, weekday, xnys_sessions, xnys_holidays,
                      k_of_next_session, k_of_own_session)

INSTR = ("SPY", "IEF", "SHY", "TLT", "SHV", "BIL")


class FakeData:
    def __init__(self, day_numbers, universe=None):
        self.dates = np.asarray(day_numbers, dtype=np.int64).astype("datetime64[D]")
        self.instruments = INSTR
        T, N = len(self.dates), len(INSTR)
        self.tradable = np.ones((T, N), dtype=bool)
        self.listed = np.ones((T, N), dtype=bool)
        self.universe = universe

    def col(self, name):
        return self.instruments.index(name)


def D(y, m, d):
    return int(civil_to_days(y, m, d))


def sessions_between(a, b):
    S = xnys_sessions(1999, 2023)
    return S[(S >= a) & (S <= b)]


# ---------------------------------------------------------------- calendar

def test_epoch_and_roundtrip():
    assert D(1970, 1, 1) == 0
    assert D(2020, 1, 1) == 18262
    assert int(weekday(0)) == 3                        # Thursday
    z = np.arange(D(1999, 1, 1), D(2024, 1, 1))
    y, m, d = days_to_civil(z)
    assert np.array_equal(civil_to_days(y, m, d), z)


@pytest.mark.parametrize("year,n", [(2010, 252), (2019, 252), (2020, 253), (2021, 252), (2022, 251)])
def test_session_counts(year, n):
    S = xnys_sessions(year, year)
    assert S.size == n


def test_specific_holidays():
    S = set(xnys_sessions(2018, 2023).tolist())
    assert D(2020, 4, 10) not in S          # Good Friday 2020
    assert D(2019, 4, 19) not in S          # Good Friday 2019
    assert D(2020, 7, 3) not in S           # July 4 on Saturday -> Friday
    assert D(2021, 12, 24) not in S         # Christmas Saturday -> Friday
    assert D(2021, 12, 31) in S             # New Year Saturday: no Friday closure
    assert D(2022, 6, 20) not in S          # Juneteenth Sunday -> Monday (from 2022)
    assert D(2021, 6, 18) in S              # no Juneteenth before 2022
    assert D(2020, 11, 26) not in S         # Thanksgiving
    assert D(2020, 11, 27) in S
    assert len(xnys_holidays(2020)) == 9


def test_k_november_2020():
    # Nov 2020: last session Mon 30, Thanksgiving Thu 26
    own = {D(2020, 11, 30): 0, D(2020, 11, 27): 1, D(2020, 11, 25): 2, D(2020, 11, 24): 3,
           D(2020, 11, 23): 4, D(2020, 11, 20): 5, D(2020, 11, 19): 6, D(2020, 11, 18): 7,
           D(2020, 11, 17): 8}
    days = sorted(own)
    k = k_of_own_session(np.asarray(days).astype("datetime64[D]"))
    assert list(k) == [own[d] for d in days]
    # next session of Fri Nov 20 is Mon Nov 23 (k=4); of Wed Nov 25 is Fri Nov 27 (k=1)
    kn = k_of_next_session(np.asarray([D(2020, 11, 20), D(2020, 11, 25), D(2020, 11, 30)]).astype("datetime64[D]"))
    # Dec 2020: 23 weekdays minus Dec 25 = 22 sessions; Dec 1 has k = 21
    assert list(kn) == [4, 1, 21]


def test_non_session_row_maps_to_next_session():
    # a row on Thanksgiving (not a session) decides for Fri Nov 27 (k=1); own k = -1
    d = np.asarray([D(2020, 11, 26)]).astype("datetime64[D]")
    assert k_of_next_session(d)[0] == 1
    assert k_of_own_session(d)[0] == -1


# ---------------------------------------------------------------- weights

def _book(params=PARAMS, a=D(2020, 10, 1), b=D(2020, 12, 31)):
    days = sessions_between(a, b)
    data = FakeData(days)
    return days, data, target_weights(data, params)


def test_weights_november_2020_primary():
    days, data, W = _book()
    row = {int(d): i for i, d in enumerate(days)}
    spy, ief, shy = data.col("SPY"), data.col("IEF"), data.col("SHY")
    # decision after close of Nov 16 -> held on Nov 17 (k=8): benchmark
    assert np.allclose(W[row[D(2020, 11, 16)]], [0.6, 0.4, 0, 0, 0, 0])
    # after close of Nov 17 -> held Nov 18 (k=7): dash
    for d in (D(2020, 11, 17), D(2020, 11, 18), D(2020, 11, 19), D(2020, 11, 20)):
        assert np.allclose(W[row[d]], [0.3, 0.4, 0.3, 0, 0, 0])
    # after close of Nov 23 -> Nov 24 (k=3) and Nov 24 -> Nov 25 (k=2): offset
    for d in (D(2020, 11, 23), D(2020, 11, 24)):
        assert np.allclose(W[row[d]], [0.9, 0.1, 0, 0, 0, 0])
    # after close of Nov 25 -> Nov 27 (k=1): benchmark
    assert np.allclose(W[row[D(2020, 11, 25)]], [0.6, 0.4, 0, 0, 0, 0])
    assert np.allclose(np.abs(W).sum(1), 1.0)
    assert (W >= 0).all()
    assert np.all(W[:, [data.col("TLT"), data.col("SHV"), data.col("BIL")]] == 0)
    # three phase changes per month
    changes = np.any(np.diff(W, axis=0) != 0, axis=1).sum()
    assert changes == 9  # Oct, Nov, Dec 2020: three changes each


def test_phase_counts_per_month():
    days, data, W = _book(a=D(2010, 1, 1), b=D(2019, 12, 31))
    spy = data.col("SPY")
    n_dash = np.isclose(W[:, spy], 0.3).sum()
    n_off = np.isclose(W[:, spy], 0.9).sum()
    assert n_dash == 4 * 120
    assert n_off == 2 * 120


@pytest.mark.parametrize("w", [3, 4, 5])
def test_dash_len_changes_window(w):
    p = dict(PARAMS, dash_len=w)
    days, data, W = _book(p, a=D(2010, 1, 1), b=D(2010, 12, 31))
    assert np.isclose(W[:, data.col("SHY")], 0.3).sum() == w * 12


@pytest.mark.parametrize("x", [0.2, 0.3, 0.4])
def test_tilt_changes_weights(x):
    p = dict(PARAMS, tilt=x)
    days, data, W = _book(p)
    assert np.isclose(W[:, data.col("SHY")].max(), x)
    assert np.isclose(W[:, data.col("SPY")].max(), 0.6 + x)
    assert np.isclose(W[:, data.col("IEF")].min(), 0.4 - x)
    assert np.allclose(np.abs(W).sum(1), 1.0)


def test_truncation_invariance():
    days = sessions_between(D(2015, 1, 1), D(2016, 12, 31))
    W_full = target_weights(FakeData(days), PARAMS)
    for cut in (5, 200, 251, 252, 300):
        W_cut = target_weights(FakeData(days[:cut]), PARAMS)
        assert np.array_equal(W_cut, W_full[:cut])


def test_missing_instrument_raises():
    class Missing(FakeData):
        def col(self, name):
            if name == "SHY":
                raise KeyError(name)
            return super().col(name)
    with pytest.raises(KeyError):
        target_weights(Missing(sessions_between(D(2020, 1, 1), D(2020, 3, 1))), PARAMS)


# ---------------------------------------------------------------- event day (the diagnostic uses a copy of this calendar)

def test_t_minus_4_rows():
    days = sessions_between(D(2020, 1, 1), D(2020, 12, 31))
    data = FakeData(days)
    k_own = k_of_own_session(data.dates)
    ev_rows = np.where(k_own == 4)[0]
    assert ev_rows.size == 12
    assert D(2020, 11, 23) in set(int(days[i]) for i in ev_rows)
    # after the close of T-4 the book enters the offset phase (held over T-3, T-2)
    W = target_weights(data, PARAMS)
    assert np.allclose(W[ev_rows, data.col("SPY")], 0.9)
    assert np.allclose(W[ev_rows + 1, data.col("SPY")], 0.9)
    assert np.allclose(W[ev_rows + 2, data.col("SPY")], 0.6)
