import numpy as np

from qlab.research19 import combine as C19
from qlab.research26 import combine as CB, evaluate as E, sleeves as SL


def _cal(n=600):
    d = np.arange(np.datetime64("2015-01-01"), np.datetime64("2015-01-01") + 2 * n)
    return d[np.is_busday(d)][:n]


def test_erc_equal_risk_contributions():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(4, 4))
    cov = A @ A.T + np.diag([0.5, 1, 2, 4])
    w = CB.erc_weights(cov)
    rc = CB.risk_contrib(w, cov)
    assert abs(w.sum() - 1) < 1e-12 and np.all(w > 0)
    assert np.allclose(rc, 0.25, atol=1e-8)


def test_static_mix_matches_research19():
    rng = np.random.default_rng(1)
    d = _cal()
    cash = np.full(len(d), 1e-4)
    X = rng.normal(2e-4, 0.01, (len(d), 3))
    x, _ = CB.mix(X, cash, d, CB.static([0.5, 0.3, 0.2]))
    ref = C19.mix(X + cash[:, None], d, np.array([0.5, 0.3, 0.2]))
    assert np.allclose(x + cash, ref, atol=1e-15)


def test_weights_are_point_in_time():
    rng = np.random.default_rng(2)
    d = _cal()
    cash = np.zeros(len(d))
    X = rng.normal(0, 0.01, (len(d), 3))
    for fn in (CB.iv(), CB.erc()):
        _, W = CB.mix(X, cash, d, fn)
        cut = 400
        Y = X.copy()
        Y[cut:] = rng.normal(0, 0.05, Y[cut:].shape)
        _, W2 = CB.mix(Y, cash, d, fn)
        starts = CB.reset_rows(d)
        k = int((starts <= cut).sum())          # segments that start at or before the cut use rows < cut only
        assert np.allclose(W[:k], W2[:k])
        assert not np.allclose(W[k:], W2[k:])


def test_vol_target_and_stack():
    rng = np.random.default_rng(3)
    d = _cal()
    x = rng.normal(0, 0.002, len(d))
    y, L = CB.vol_target(x, d, 0.10)
    assert np.all(L[:63] == 1.0) and L.max() <= 3.0
    assert L[200] > 1.5                                  # vol ~3 % -> levered
    X = np.column_stack([x, x])
    expo = np.column_stack([np.full(len(d), 0.7), np.full(len(d), 0.6)])
    s = CB.stack(X, expo)
    assert np.allclose(s, 2 * x - 0.3 * CB.SPREAD / CB.ANN)


def test_to_us_compounds_weekends():
    cd = np.arange(np.datetime64("2024-01-05"), np.datetime64("2024-01-10"))   # Fri..Tue
    s = SL.Stream("X", cd, np.array([0.01, 0.02, 0.03, 0.04, 0.05]))
    us = np.array(["2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09"], dtype="datetime64[D]")
    out = SL.to_us(s, us)
    assert out[0] == 0.0 and np.isclose(out[1], 0.01)
    assert np.isclose(out[2], 1.02 * 1.03 * 1.04 - 1) and np.isclose(out[3], 0.05)


def test_plan_counts_and_smoke():
    plan = E.plan()
    assert len(plan) == 15 and {p["primary"] for p in plan} == {None, "P1", "P2"}
    out = E.evaluate(E.synthetic(), reps=200, n_random=50, n_future=100)
    assert set(out["primary"]) == {"P1", "P2"} and len(out["primary"]["P1"]["swaps"]) == 16
    assert len(out["primary"]["P2"]["swaps"]) == 7
