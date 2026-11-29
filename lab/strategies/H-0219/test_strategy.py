import numpy as np
import pytest

from strategy import target_weights, PARAMS
from strategy import vix_change, trailing_std, book_state, trigger_side, CREDIT, TREASURY

NAMES = CREDIT + TREASURY
T = 400
JUMP = 300


class FakeView:
    def __init__(self, close, vix, tradable=None, universe=None):
        self.instruments = NAMES
        self.dates = np.arange(close.shape[0]).astype("datetime64[D]")
        self.close = close
        self.series = {"fred_macro.VIXCLS": vix}
        self.tradable = np.isfinite(close) if tradable is None else tradable
        self.universe = universe

    def col(self, name):
        return self.instruments.index(name)


def make_vix(n=T, jump_at=JUMP, size=0.5, sign=1.0):
    t = np.arange(n)
    lv = 3.0 + 0.01 * (-1.0) ** t
    lv[jump_at:] += sign * size
    return np.exp(lv)


def make_close(n=T):
    return np.full((n, len(NAMES)), 100.0)


def test_vix_change_and_missing():
    v = np.exp(np.array([1.0, 2.0, 4.0, np.nan, 7.0]))
    x = vix_change(v, 2)
    assert np.isnan(x[0]) and np.isnan(x[1])
    assert x[2] == pytest.approx(3.0)
    assert np.isnan(x[3])            # missing VIX is skipped, not filled
    assert x[4] == pytest.approx(3.0)


def test_trailing_std_matches_numpy_and_min_valid():
    rng = np.random.default_rng(0)
    x = rng.normal(size=600)
    x[50:60] = np.nan
    s = trailing_std(x, 252, 200)
    assert np.all(np.isnan(s[:199]))
    for t in (260, 400, 599):
        w = x[t - 251:t + 1]
        assert s[t] == pytest.approx(np.std(w[np.isfinite(w)], ddof=1))
    # fewer than 200 valid values in the window -> NaN
    y = x.copy()
    y[300:360] = np.nan
    assert np.isnan(trailing_std(y, 252, 200)[400])


def test_book_state_hold_and_most_recent_wins():
    trig = np.zeros(20)
    trig[2] = -1
    trig[9] = 1
    trig[11] = -1
    st = book_state(trig)
    assert np.all(st[:2] == 0)
    assert np.all(st[2:7] == -1) and st[7] == 0 and st[8] == 0
    assert st[9] == 1 and st[10] == 1
    assert np.all(st[11:16] == -1) and st[16] == 0


def test_trigger_dates():
    trig = trigger_side(make_vix(), 1.5, 5)
    assert np.all(trig[:JUMP] == 0)
    assert np.all(trig[JUMP:JUMP + 5] == -1)
    assert np.all(trig[JUMP + 5:] == 0)
    trig_on = trigger_side(make_vix(sign=-1.0), 1.5, 5)
    assert np.all(trig_on[JUMP:JUMP + 5] == 1)


def test_weights_risk_off_and_late_listing():
    close = make_close()
    b = NAMES.index("BKLN")
    close[:280, b] = np.nan          # BKLN eligible from row 301 (21 priced sessions before t)
    w = target_weights(FakeView(close, make_vix()), PARAMS)
    ci = [NAMES.index(n) for n in CREDIT]
    ti = [NAMES.index(n) for n in TREASURY]
    assert np.all(w[0] == 0)
    assert np.all(np.isnan(w[1:JUMP]))
    r = w[JUMP]
    assert r[b] == 0
    others = [i for i in ci if i != b]
    assert np.allclose(r[others], -0.5 / 5)
    assert np.allclose(r[ti], 0.5 / 5)
    r1 = w[JUMP + 1]                 # eligible set changed
    assert np.allclose(r1[ci], -0.5 / 6)
    assert np.allclose(r1[ti], 0.5 / 5)
    # held, not re-equalized, through t+8 (trigger t+4 extends the hold)
    assert np.all(np.isnan(w[JUMP + 2:JUMP + 9]))
    assert np.all(w[JUMP + 9] == 0)
    assert np.all(np.isnan(w[JUMP + 10:]))
    dec = w[np.isfinite(w).all(axis=1)]
    assert np.all(np.abs(dec).sum(axis=1) <= 1.0 + 1e-12)
    assert np.allclose(np.nansum(dec, axis=1), 0.0)


def test_risk_on_sign():
    w = target_weights(FakeView(make_close(), make_vix(sign=-1.0)), PARAMS)
    ci = [NAMES.index(n) for n in CREDIT]
    ti = [NAMES.index(n) for n in TREASURY]
    assert np.allclose(w[JUMP][ci], 0.5 / 6)
    assert np.allclose(w[JUMP][ti], -0.5 / 5)


def test_empty_leg_is_flat():
    close = make_close()
    for n in TREASURY:
        close[:, NAMES.index(n)] = np.nan
    w = target_weights(FakeView(close, make_vix()), PARAMS)
    assert np.all(np.nan_to_num(w) == 0)


def test_params_change_output():
    v = make_vix()
    base = target_weights(FakeView(make_close(), v), PARAMS)
    hi_k = target_weights(FakeView(make_close(), v), {"k_sigma": 1e6, "vix_window": 5})
    assert np.all(np.nan_to_num(hi_k) == 0)
    w3 = target_weights(FakeView(make_close(), v), {"k_sigma": 1.5, "vix_window": 3})
    assert np.all(w3[JUMP + 7] == 0)              # triggers JUMP..JUMP+2 only -> flat at JUMP+7
    assert np.isnan(base[JUMP + 7]).all()
    assert not np.array_equal(np.nan_to_num(base, nan=9), np.nan_to_num(w3, nan=9))


def test_point_in_time_truncation():
    rng = np.random.default_rng(1)
    v = np.exp(3.0 + np.cumsum(rng.normal(0, 0.06, T)))
    close = make_close()
    full = target_weights(FakeView(close, v), PARAMS)
    for cut in (260, 320, 380):
        part = target_weights(FakeView(close[:cut], v[:cut]), PARAMS)
        assert np.array_equal(np.nan_to_num(full[:cut], nan=9), np.nan_to_num(part, nan=9))

