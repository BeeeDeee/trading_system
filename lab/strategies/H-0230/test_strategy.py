import numpy as np
import pytest

import strategy as S
from strategy import PARAMS, target_weights

KEYS = S.STABLE_KEYS


class Fake:
    """Minimal stand-in exposing the DataView fields the helpers read."""

    def __init__(self, T, names, series=None, universe=None):
        self.dates = np.arange(T)
        self.instruments = tuple(names)
        N = len(names)
        self.ret_co = np.zeros((T, N))
        self.ret_oc = np.zeros((T, N))
        self.close = np.ones((T, N))
        self.listed = np.ones((T, N), dtype=bool)
        self.tradable = np.ones((T, N), dtype=bool)
        self.dollar_volume = np.ones((T, N))
        self.series = series if series is not None else {}
        self.universe = universe

    def col(self, name):
        return self.instruments.index(name)


# ---------------------------------------------------------------- stablecoin features

def test_ffill_zero():
    out = S._ffill_zero(np.array([np.nan, 1.0, np.nan, 3.0, np.nan]))
    assert np.allclose(out, [0, 1, 1, 3, 3])


def _supply_series(T, seed=0):
    rng = np.random.default_rng(seed)
    usdc = np.exp(np.cumsum(rng.normal(0, 0.01, T))) * 100.0
    usdc[:20] = np.nan                              # not yet issued: contributes 0
    tusd = np.full(T, 50.0)
    tusd[40] = np.nan                               # gap: last value
    ser = {k: np.full(T, np.nan) for k in KEYS}
    ser[KEYS[0]] = usdc
    ser[KEYS[3]] = tusd
    return ser


def test_stable_features_match_definition():
    T = 200
    ser = _supply_series(T)
    d = Fake(T, ["BTCUSDT"], ser)
    z, m30 = S.stable_features(d)
    tot = np.where(np.isfinite(ser[KEYS[0]]), ser[KEYS[0]], 0.0) + 50.0
    logS = np.log(tot)
    g = np.full(T, np.nan)
    g[3:] = logS[3:] - logS[:-3]
    assert np.isclose(m30[100], logS[100] - logS[70])
    assert np.isnan(m30[29]) and np.isfinite(m30[30])
    for t in (62, 100, 150, 199):
        w = g[max(0, t - 89): t + 1]
        w = w[np.isfinite(w)]
        assert np.isclose(z[t], (g[t] - w.mean()) / w.std())
    # g valid from row 3 -> 60 valid values first at row 62
    assert np.all(np.isnan(z[:62])) and np.isfinite(z[62])


def test_missing_stable_key_raises():
    T = 50
    ser = _supply_series(T)
    del ser[KEYS[2]]
    with pytest.raises(KeyError):
        S.stable_features(Fake(T, ["BTCUSDT"], ser))


def test_stable_features_point_in_time():
    T = 200
    ser = _supply_series(T)
    z, m30 = S.stable_features(Fake(T, ["BTCUSDT"], ser))
    cut = {k: v[:120] for k, v in ser.items()}
    z2, m302 = S.stable_features(Fake(120, ["BTCUSDT"], cut))
    assert np.allclose(z[:120], z2, equal_nan=True)
    assert np.allclose(m30[:120], m302, equal_nan=True)


# ---------------------------------------------------------------- coin features

def test_beta_and_min_pairs():
    T = 120
    rng = np.random.default_rng(1)
    d = Fake(T, ["BTCUSDT", "AAAUSDT", "BBBUSDT"])
    x = rng.normal(0, 0.03, T)
    d.ret_oc[:, 0] = x
    d.ret_oc[:, 1] = (1 + 2.0 * x) - 1.0            # close-to-close return = 2 x
    d.close[:, 2] = np.nan                           # late listing at row 50
    d.close[50:, 2] = 1.0
    d.listed[:50, 2] = False
    d.ret_oc[:, 2] = -0.5 * x
    b = S.beta_btc(d, np.array([0, 1, 2]))
    assert np.all(np.isnan(b[:45, 1])) and np.isclose(b[45, 1], 2.0)   # pairs from row 1: 45 at row 45
    assert np.allclose(b[45:, 1], 2.0)
    assert np.allclose(b[45:, 0], 1.0)
    # late coin: first valid pair at row 51 -> 45 pairs at row 95
    assert np.all(np.isnan(b[:95, 2])) and np.isclose(b[95, 2], -0.5)


def test_beta_window_is_60_rows():
    T = 200
    rng = np.random.default_rng(2)
    d = Fake(T, ["BTCUSDT", "AAAUSDT"])
    x = rng.normal(0, 0.03, T)
    d.ret_oc[:, 0] = x
    y = np.where(np.arange(T) < 100, 3.0 * x, 1.0 * x)
    d.ret_oc[:, 1] = y
    b = S.beta_btc(d, np.array([0, 1]))
    assert np.isclose(b[99, 1], 3.0)
    assert np.isclose(b[159, 1], 1.0)               # window 100..159 is all slope 1
    assert 1.0 < b[130, 1] < 3.0


def test_liquidity_median():
    T = 60
    d = Fake(T, ["BTCUSDT", "AAAUSDT"])
    v = np.arange(1, T + 1, dtype=float)
    d.dollar_volume[:, 1] = v
    d.dollar_volume[:, 0] = np.nan
    d.dollar_volume[45:, 0] = 7.0                    # 15 valid days at row 59
    lq = S.liquidity(d, np.array([0, 1]))
    assert np.all(np.isnan(lq[:29, 1]))
    assert np.isclose(lq[29, 1], np.log(15.5))       # median of 1..30
    assert np.isclose(lq[59, 1], np.log(45.5))       # median of 31..60
    assert np.isnan(lq[58, 0]) and np.isclose(lq[59, 0], np.log(7.0))


def test_liquidity_short_view():
    d = Fake(10, ["BTCUSDT"])
    assert np.all(np.isnan(S.liquidity(d, np.array([0]))))


# ---------------------------------------------------------------- book

NAMES = ["BTCUSDT"] + ["C%02dUSDT" % i for i in range(1, 20)]


def _book_setup(monkeypatch, mod, T=30, shock_rows=(10,), n_scored=20, uni=None):
    N = len(NAMES)
    if uni is None:
        uni = np.ones((T, N), dtype=bool)
    score = np.tile(np.arange(N, dtype=float), (T, 1))      # C19 best, C18, C17, C16 = top fifth
    score[:, n_scored:] = np.nan
    score = np.where(uni, score, np.nan)
    mz = np.zeros(T)
    for r in shock_rows:
        mz[r] = 2.0
    monkeypatch.setattr(mod, "model_scores", lambda data, params: (score, mz, uni))
    return Fake(T, NAMES, universe=uni)


def test_single_sleeve(monkeypatch):
    d = _book_setup(monkeypatch, S)
    w = target_weights(d, PARAMS)
    top = [16, 17, 18, 19]
    assert np.allclose(w[:10, 0], 1.0) and np.allclose(w[:10, 1:], 0.0)
    for t in range(10, 15):                         # held open 11 .. open 16
        assert np.allclose(w[t, top], 0.05)
        assert np.isclose(w[t, 0], 0.8)
        assert np.isclose(w[t].sum(), 1.0)
    assert np.allclose(w[15, 0], 1.0) and np.allclose(w[15, 1:], 0.0)


def test_overlapping_sleeves_and_cap(monkeypatch):
    d = _book_setup(monkeypatch, S, shock_rows=(10, 12, 13, 14, 15, 16))
    w = target_weights(d, PARAMS)
    assert np.allclose(w[12, [16, 17, 18, 19]], 0.10)
    assert np.isclose(w[12, 0], 0.6)
    assert np.isclose(w[14, 0], 0.2)                # sleeves of rows 10, 12, 13, 14
    assert np.isclose(w[15, 0], 0.2)                # row-10 sleeve closed, row-15 opened
    assert np.isclose(w[16, 0], 0.0)                # 12..16: 5 open sleeves -> 100 % sleeve
    assert np.allclose(w[16, [16, 17, 18, 19]], 0.25)
    assert np.isclose(w[17, 0], 0.2)
    assert np.all(w >= -1e-12) and np.all(np.abs(w).sum(axis=1) <= 1 + 1e-9)


def test_btc_in_top_fifth(monkeypatch):
    T, N = 30, len(NAMES)
    d = _book_setup(monkeypatch, S)
    score = np.tile(np.arange(N, dtype=float), (T, 1))
    score[:, 0] = 100.0                             # BTC ranks first
    uni = np.ones((T, N), dtype=bool)
    mz = np.zeros(T)
    mz[10] = -3.0                                   # burn shock counts too (|mint_z|)
    monkeypatch.setattr(S, "model_scores", lambda data, params: (score, mz, uni))
    w = target_weights(d, PARAMS)
    assert np.allclose(w[10, [17, 18, 19]], 0.05)
    assert np.isclose(w[10, 0], 0.85)


def test_too_few_scored_no_sleeve(monkeypatch):
    d = _book_setup(monkeypatch, S, n_scored=9)
    w = target_weights(d, PARAMS)
    assert np.allclose(w[:, 0], 1.0)
    d = _book_setup(monkeypatch, S, n_scored=10)    # 10 scored -> top fifth = 2 coins
    w = target_weights(d, PARAMS)
    assert np.isclose(w[10, 0], 0.8)
    assert np.allclose(w[10, [8, 9]], 0.1)


def test_leaving_universe_goes_to_btc(monkeypatch):
    T, N = 30, len(NAMES)
    uni = np.ones((T, N), dtype=bool)
    uni[12:, 19] = False
    d = _book_setup(monkeypatch, S, uni=uni)
    w = target_weights(d, PARAMS)
    assert np.isclose(w[11, 19], 0.05) and np.isclose(w[12, 19], 0.0)
    assert np.isclose(w[12, 0], 0.85)
    assert np.allclose(w[12:15, [16, 17, 18]], 0.05)


def test_btc_not_member_is_cash(monkeypatch):
    T, N = 30, len(NAMES)
    uni = np.ones((T, N), dtype=bool)
    uni[:5, 0] = False
    d = _book_setup(monkeypatch, S, uni=uni)
    w = target_weights(d, PARAMS)
    assert np.allclose(w[:5], 0.0)
    assert np.isclose(w[5, 0], 1.0)


def test_z_entry_changes_output(monkeypatch):
    d = _book_setup(monkeypatch, S)
    w1 = target_weights(d, {"n_estimators": 100, "z_entry": 1.5})
    w2 = target_weights(d, {"n_estimators": 100, "z_entry": 2.5})   # mint_z = 2 below threshold
    assert not np.allclose(w1, w2)
    assert np.allclose(w2[:, 0], 1.0)


def test_n_estimators_passed_to_model(monkeypatch):
    seen = {}

    def fake_wf(X, y, horizon, model, params, retrain_every, universe, train_days=None, seed=0):
        seen.update(dict(horizon=horizon, model=model, params=params, retrain_every=retrain_every,
                         shape=X.shape))
        return np.zeros(universe.shape)

    T = 120
    d = Fake(T, NAMES, series=_supply_series(T), universe=np.ones((T, len(NAMES)), dtype=bool))
    monkeypatch.setattr(S, "walk_forward", fake_wf)
    monkeypatch.setattr(S, "forward_return", lambda data, h: np.zeros(data.universe.shape))
    S.model_scores(d, {"n_estimators": 50, "z_entry": 1.5})
    assert seen["params"] == {"n_estimators": 50, "num_leaves": 15, "learning_rate": 0.05}
    assert seen["horizon"] == 5 and seen["model"] == "gbm" and seen["retrain_every"] == 63
    assert seen["shape"] == (T, len(NAMES), 4)


def test_no_universe_raises():
    d = Fake(50, NAMES, series=_supply_series(50), universe=None)
    with pytest.raises(ValueError):
        S.model_scores(d, PARAMS)


def test_score_weights_bottom_fifth_sign():
    # the diagnostic marks the bottom fifth through score_weights(bottom=0.2): check its sign convention
    T, N = 3, len(NAMES)
    score = np.tile(np.arange(N, dtype=float), (T, 1))
    uni = np.ones((T, N), dtype=bool)
    sw = np.asarray(S.score_weights(score, uni, top=0.2, bottom=0.2, min_names=10))
    assert np.all(sw[0, [16, 17, 18, 19]] > 0) and np.all(sw[0, [0, 1, 2, 3]] < 0)
    assert np.allclose(sw[0, 4:16], 0.0)
