import dataclasses

import numpy as np

from lab.framework.data import synthetic
from strategy import target_weights, PARAMS, week_end_rows


def test_synthetic_full_universe_trades():
    v = synthetic()
    T, N = np.asarray(v.ret_co).shape
    v = dataclasses.replace(v, universe=np.ones((T, N), dtype=bool))
    W = target_weights(v, PARAMS)
    dec = week_end_rows(v.dates)
    assert np.isnan(W[~dec]).all()
    g = np.abs(W[dec]).sum(axis=1)
    assert (g <= 1.0).all()
    assert g.max() > 0.9
    W2 = target_weights(v, {"leg_frac": 0.15, "lookback_days": 30})
    assert not np.allclose(np.nan_to_num(W), np.nan_to_num(W2))


def test_truncation_invariance_on_trading_market():
    v = synthetic()
    T, N = np.asarray(v.ret_co).shape
    v = dataclasses.replace(v, universe=np.ones((T, N), dtype=bool))
    W = target_weights(v, PARAMS)
    for cut in (400, 1234, 3001):
        k = cut + 1
        vt = dataclasses.replace(
            v, dates=v.dates[:k], ret_co=v.ret_co[:k], ret_oc=v.ret_oc[:k], tradable=v.tradable[:k],
            listed=v.listed[:k], delisting=v.delisting[:k], close=v.close[:k],
            dollar_volume=v.dollar_volume[:k], universe=v.universe[:k], extras={}, series={})
        Wt = target_weights(vt, PARAMS)
        assert np.array_equal(np.nan_to_num(Wt, nan=9.0), np.nan_to_num(W[:k], nan=9.0))
