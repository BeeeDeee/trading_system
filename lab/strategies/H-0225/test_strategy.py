import numpy as np
import pytest
from dataclasses import dataclass, field
from typing import Any

from strategy import target_weights, PARAMS, tenor_z, auction_score, book_side

INSTR = ("LQD", "VCIT", "IEF", "IEI", "TLH")
KEY = "treasury_auction_results_1d.%s.dealer_share"


@dataclass
class Fake:
    dates: Any
    instruments: tuple
    close: Any
    listed: Any
    tradable: Any
    series: dict
    universe: Any = None

    def col(self, name):
        return self.instruments.index(name)


def make(T, series, close=None):
    dates = np.arange(T).astype("datetime64[D]")
    if close is None:
        close = np.ones((T, len(INSTR)))
    listed = np.isfinite(close)
    full = {KEY % t: np.full(T, np.nan) for t in ("y05", "y07", "y10", "y30")}
    full.update(series)
    return Fake(dates, INSTR, close, listed, listed.copy(), full)


def test_tenor_z_needs_12_previous_and_uses_strict_past():
    s = np.full(40, np.nan)
    vals = np.array([1.0, 2.0] * 6 + [5.0, 1.5])
    pos = np.arange(0, 28, 2)
    s[pos] = vals
    z = tenor_z(s)
    assert np.all(np.isnan(z[pos[:12]]))
    win = vals[:12]
    assert z[pos[12]] == pytest.approx((5.0 - win.mean()) / win.std(ddof=1))
    win2 = vals[1:13]
    assert z[pos[13]] == pytest.approx((1.5 - win2.mean()) / win2.std(ddof=1))
    assert np.all(np.isnan(np.delete(z, pos)))


def test_tenor_z_zero_std_gives_nan():
    s = np.full(20, np.nan)
    s[:13] = 0.3
    assert np.all(np.isnan(tenor_z(s)))


def test_auction_score_mean_of_valid():
    a = np.array([np.nan, 1.0, 2.0, np.nan])
    b = np.array([np.nan, np.nan, 0.0, np.nan])
    S = auction_score([a, b])
    assert np.isnan(S[0]) and np.isnan(S[3])
    assert S[1] == 1.0 and S[2] == 1.0


def test_book_side_hold_restart_and_ignore_small():
    S = np.full(20, np.nan)
    S[2] = 0.6     # HIGH -> short credit rows 2..6
    S[4] = 0.1     # small, no change
    S[5] = -0.7    # LOW -> long credit, restart rows 5..9
    S[15] = -0.5   # boundary LOW (<= -k)
    side = book_side(S, 0.5, 5)
    exp = np.zeros(20)
    exp[2:5] = -1
    exp[5:10] = 1
    exp[15:20] = 1
    assert np.array_equal(side, exp)
    side3 = book_side(S, 0.5, 3)
    assert side3[7] == 1 and side3[8] == 0
    side_k = book_side(S, 0.75, 5)
    assert np.all(side_k == 0)


def _series_with_event(T, row, high=True):
    s = np.full(T, np.nan)
    s[:12] = np.array([0.4, 0.5] * 6)
    s[row] = 0.9 if high else 0.0
    return {KEY % "y05": s}


def test_weights_legs_and_late_listing():
    T = 30
    close = np.ones((T, 5))
    close[:16, 1] = np.nan        # VCIT not listed before row 16
    close[17, 3] = np.nan          # IEI missing price on row 17
    d = make(T, _series_with_event(T, 14, high=True), close)
    w = target_weights(d, PARAMS)
    assert w.shape == (T, 5)
    assert np.all(w[:14] == 0)
    assert np.all(w[19:] == 0)
    # row 14, 15: LQD only on credit leg, short
    assert w[14, 0] == pytest.approx(-0.5) and w[14, 1] == 0
    assert np.allclose(w[14, 2:], 0.5 / 3)
    # row 16: VCIT listed
    assert np.allclose(w[16, :2], -0.25)
    # row 17: IEI missing, others re-weighted
    assert w[17, 3] == 0 and np.allclose(w[17, [2, 4]], 0.25)
    gross = np.abs(w).sum(axis=1)
    assert np.all(gross <= 1 + 1e-12)
    assert np.allclose(w[14:19].sum(axis=1), 0.0)


def test_low_event_long_credit_and_params():
    T = 30
    d = make(T, _series_with_event(T, 14, high=False))
    w = target_weights(d, PARAMS)
    assert np.allclose(w[14, :2], 0.25) and np.allclose(w[14, 2:], -0.5 / 3)
    w3 = target_weights(d, {"hold_days": 3, "k": 0.5})
    assert np.abs(w3[17]).sum() == 0 and np.abs(w[17]).sum() > 0
    wk = target_weights(d, {"hold_days": 5, "k": 1e9})
    assert np.all(wk == 0)


def test_missing_series_raises():
    d = make(20, {})
    del d.series[KEY % "y30"]
    with pytest.raises(KeyError):
        target_weights(d, PARAMS)


def test_multi_tenor_mean_on_same_session():
    T = 30
    a = np.full(T, np.nan)
    b = np.full(T, np.nan)
    a[:12] = np.array([0.4, 0.5] * 6)
    b[:12] = np.array([0.4, 0.5] * 6)
    a[14] = 0.45 + 0.6 * np.array([0.4, 0.5] * 6).std(ddof=1)    # z = +0.6
    b[14] = 0.45 - 0.2 * np.array([0.4, 0.5] * 6).std(ddof=1)    # z = -0.2 -> S = 0.2 < k
    d = make(T, {KEY % "y10": a, KEY % "y30": b})
    assert np.all(target_weights(d, PARAMS) == 0)
    w = target_weights(d, {"hold_days": 5, "k": 0.2 - 1e-9})
    assert w[14, 0] < 0 and w[14, 2] > 0
