"""End-to-end mechanics of H-0242 on the framework synthetic market with fake SF1 fields and
fake Moody's yields (29 members: below MIN_NAMES = 50, so every tranche is empty and the book
stays equal-weighted; score_weights is checked separately with a lower min_names)."""
import dataclasses

import numpy as np

from lab.framework.data import synthetic
from lab.framework.ml import score_weights
from strategy import model_scores, ok_mask, decision_rows, tranche_sets, target_weights


def _market():
    data = synthetic()
    T, N = len(data.dates), len(data.instruments)
    rng = np.random.default_rng(0)
    ex = dict(data.extras)
    blocks = T // 60 + 1
    ex["sf1_arq_debt"] = np.repeat(rng.uniform(0, 100, (blocks, N)), 60, axis=0)[:T].astype(np.float32)
    ex["sf1_arq_marketcap"] = np.repeat(rng.uniform(50, 500, (blocks, N)), 60, axis=0)[:T].astype(np.float32)
    ex["sf1_art_roa"] = np.repeat(rng.normal(0, 0.1, (blocks, N)), 60, axis=0)[:T].astype(np.float32)
    ex["sf1_art_roa"][:300, 0] = np.nan          # a stock with missing roa is not scored
    se = dict(data.series)
    se["fred_moody_yields_1d.DBAA"] = 7 + rng.normal(0, 0.1, T).cumsum() * 0.05
    se["fred_moody_yields_1d.DAAA"] = 6 + rng.normal(0, 0.1, T).cumsum() * 0.05
    uni = np.asarray(data.listed, dtype=bool).copy()
    return dataclasses.replace(data, extras=ex, series=se, universe=uni)


def test_end_to_end_mechanics():
    data = _market()
    params = {"n_estimators": 20, "top": 0.2}
    score, scored = model_scores(data, params)
    uni = np.asarray(data.universe, dtype=bool)
    # no score for non-scored stocks, none before features (126 sessions) + label (60) exist
    assert not np.isfinite(score[~scored]).any()
    assert not np.isfinite(score[:300, 0]).any()
    first = int(np.flatnonzero(np.isfinite(score).any(axis=1))[0])
    assert first >= 126 + 60
    drows = decision_rows(data.dates)
    # tranche formation works with enough names
    tw = np.asarray(score_weights(score[drows], uni[drows], top=0.2, bottom=0.0, min_names=10))
    assert (tw > 0).any(axis=1).sum() > 0.8 * len(drows)
    # 29 members < 50: every tranche empty, book = equal-weighted ok members
    sets = tranche_sets(score, uni, drows, 0.2)
    assert not sets.any()
    W = target_weights(data, params)
    ok = ok_mask(data)
    assert W.shape == uni.shape
    assert (W >= 0).all()
    assert (W.sum(axis=1) <= 1 + 1e-9).all()
    assert not (W[~uni] > 0).any()
    np.testing.assert_allclose(W[0][ok[0]], 1.0 / ok[0].sum())
