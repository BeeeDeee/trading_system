import numpy as np
import pytest

from strategy import target_weights, PARAMS

INSTR = ("FXA", "FXB", "FXC", "FXE", "FXF", "FXY", "SHY", "SHV", "BIL")
YKEYS = ("AU", "GB", "CA", "DE", "CH", "JP")


class FakeView:
    def __init__(self, T, cpi=None, emp=None, fomc=None, yields=None, tradable=None):
        self.dates = np.arange(T).astype("datetime64[D]")
        self.instruments = INSTR
        self.asset_class = tuple("us_etf" for _ in INSTR)
        self.universe = None
        self.tradable = np.ones((T, len(INSTR)), dtype=bool) if tradable is None else tradable
        far = np.full(T, 30.0)
        self.series = {
            "macro_release_calendar_1d.next_cpi_sessions": far.copy() if cpi is None else cpi,
            "macro_release_calendar_1d.next_empsit_sessions": far.copy() if emp is None else emp,
            "macro_release_calendar_1d.next_fomc_sessions": far.copy() if fomc is None else fomc,
        }
        # default yields: AU 5, GB 4, CA 3, DE 2, CH 1, JP 0.5
        base = {"AU": 5.0, "GB": 4.0, "CA": 3.0, "DE": 2.0, "CH": 1.0, "JP": 0.5}
        for k in YKEYS:
            v = np.full(T, base[k]) if yields is None or k not in yields else yields[k]
            self.series["fred_oecd_10y_yields_1d." + k] = v

    def col(self, name):
        return self.instruments.index(name)


def countdown(T, release_rows):
    """Sessions from d to the next release strictly after d."""
    x = np.full(T, np.nan)
    rel = sorted(release_rows)
    for d in range(T):
        nxt = [r for r in rel if r > d]
        if nxt:
            x[d] = nxt[0] - d
    return x


def c(name):
    return INSTR.index(name)


def test_single_window_primary():
    T = 20
    v = FakeView(T, cpi=countdown(T, [10]))
    W = target_weights(v, PARAMS)
    # start d = 8 (release R = 10); rows 8, 9 held (exit at open of R+1 = row 11 -> row 10 zero)
    active = np.nonzero(np.abs(W).sum(axis=1) > 0)[0]
    assert list(active) == [8, 9]
    for r in (8, 9):
        assert W[r, c("FXA")] == pytest.approx(0.25)
        assert W[r, c("FXB")] == pytest.approx(0.25)
        assert W[r, c("FXF")] == pytest.approx(-0.25)
        assert W[r, c("FXY")] == pytest.approx(-0.25)
        assert W[r, c("FXC")] == 0 and W[r, c("FXE")] == 0
        assert W[r, 6:].sum() == 0
        assert np.abs(W[r]).sum() == pytest.approx(1.0)
        assert W[r].sum() == pytest.approx(0.0)


def test_exit_lag_changes_hold():
    T = 20
    v = FakeView(T, fomc=countdown(T, [10]))
    for lag, rows in ((0, [8]), (1, [8, 9]), (2, [8, 9, 10])):
        W = target_weights(v, {**PARAMS, "exit_lag": lag})
        assert list(np.nonzero(np.abs(W).sum(axis=1) > 0)[0]) == rows


def test_n_legs_changes_book():
    T = 20
    v = FakeView(T, emp=countdown(T, [10]))
    W1 = target_weights(v, {**PARAMS, "n_legs": 1})
    assert W1[8, c("FXA")] == pytest.approx(0.5) and W1[8, c("FXY")] == pytest.approx(-0.5)
    assert np.count_nonzero(W1[8]) == 2
    W3 = target_weights(v, {**PARAMS, "n_legs": 3})
    assert np.allclose(W3[8, :6], [1 / 6, 1 / 6, 1 / 6, -1 / 6, -1 / 6, -1 / 6])


def test_merge_and_rerank():
    T = 30
    # releases on rows 10 (cpi) and 11 (fomc): starts at 8 and 9 -> merged, active 8..10
    yields = {"AU": np.full(T, 5.0), "JP": np.full(T, 0.5)}
    yields["JP"][9:] = 9.0                       # JP becomes highest from row 9 on
    v = FakeView(T, cpi=countdown(T, [10]), fomc=countdown(T, [11]), yields=yields)
    W = target_weights(v, PARAMS)
    assert list(np.nonzero(np.abs(W).sum(axis=1) > 0)[0]) == [8, 9, 10]
    # row 8: frozen ranking of the first window
    assert W[8, c("FXY")] == pytest.approx(-0.25) and W[8, c("FXA")] == pytest.approx(0.25)
    # row 9: re-ranked at start of second window: JP, AU long; CH, DE short
    assert W[9, c("FXY")] == pytest.approx(0.25) and W[9, c("FXA")] == pytest.approx(0.25)
    assert W[9, c("FXF")] == pytest.approx(-0.25) and W[9, c("FXE")] == pytest.approx(-0.25)
    assert np.allclose(W[10], W[9])
    # ranking frozen inside a window: change yields during the window does not move it
    y2 = {"AU": np.full(T, 5.0)}
    y2["AU"][9:] = 0.0
    v2 = FakeView(T, cpi=countdown(T, [10]), yields=y2)
    W2 = target_weights(v2, PARAMS)
    assert np.allclose(W2[9], W2[8]) and W2[9, c("FXA")] == pytest.approx(0.25)


def test_missing_yield_and_tradability_and_skip():
    T = 20
    y = {"AU": np.full(T, np.nan)}
    v = FakeView(T, cpi=countdown(T, [10]), yields=y)
    W = target_weights(v, PARAMS)
    # AU ineligible: long GB, CA; short CH, JP
    assert W[8, c("FXA")] == 0
    assert W[8, c("FXB")] == pytest.approx(0.25) and W[8, c("FXC")] == pytest.approx(0.25)
    tr = np.ones((T, 9), dtype=bool)
    tr[8, [0, 1, 2]] = False                     # only 3 trusts tradable at d -> skip window
    v2 = FakeView(T, cpi=countdown(T, [10]), tradable=tr)
    assert np.abs(target_weights(v2, PARAMS)).sum() == 0
    # n_legs = 3 needs 6 eligible: AU missing -> skipped
    assert np.abs(target_weights(v, {**PARAMS, "n_legs": 3})).sum() == 0


def test_no_window_before_first_stamp():
    T = 30
    y = {k: np.full(T, np.nan) for k in YKEYS}
    for i, k in enumerate(YKEYS):
        y[k][12:] = 6.0 - i
    v = FakeView(T, cpi=countdown(T, [10, 20]), yields=y)
    W = target_weights(v, PARAMS)
    assert list(np.nonzero(np.abs(W).sum(axis=1) > 0)[0]) == [18, 19]


def test_point_in_time_truncation():
    T = 60
    rng = np.random.default_rng(0)
    y = {k: rng.normal(3, 1, T) for k in YKEYS}
    rel = [5, 9, 10, 17, 30, 31, 33, 45, 52]
    v = FakeView(T, cpi=countdown(T, rel), yields=y)
    W = target_weights(v, PARAMS)
    for cut in (12, 31, 40):
        vt = FakeView(cut, cpi=v.series["macro_release_calendar_1d.next_cpi_sessions"][:cut].copy(),
                      yields={k: y[k][:cut].copy() for k in YKEYS})
        Wt = target_weights(vt, PARAMS)
        assert np.allclose(Wt, W[:cut])
    gross = np.abs(W).sum(axis=1)
    assert np.all(gross <= 1.0 + 1e-12)
    assert np.allclose(W.sum(axis=1), 0.0)


def test_missing_series_raises():
    T = 10
    v = FakeView(T)
    del v.series["macro_release_calendar_1d.next_fomc_sessions"]
    with pytest.raises(KeyError):
        target_weights(v, PARAMS)
