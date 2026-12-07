import dataclasses

import numpy as np
import pytest
from lab.framework.data import synthetic

import strategy as S
from strategy import target_weights, PARAMS


def _flags(T, N, rows_by_col):
    f = np.zeros((T, N), dtype=bool)
    for j, rows in rows_by_col.items():
        for r in rows:
            f[r, j] = True
    return f


def test_entrant_rule_hand_case():
    T, N = 400, 5
    f = _flags(T, N, {
        0: [10, 190],          # entrant on 259 (a: row 10, c: L = 190, b: nothing in 219..259)
        1: [10, 190, 230],     # release inside the quiet window -> not an entrant
        2: [10, 190],          # not a member on 259
        3: [10, 170, 200],     # two releases in t-100..t-41 -> latest, L = 200
        4: [10, 150],          # release only before t-100 -> (c) fails
    })
    uni = np.ones((T, N), dtype=bool)
    uni[259, 2] = False
    ent, L = S._entrants(f, uni)
    assert ent[259, 0] and L[259, 0] == 190
    assert not ent[259, 1]
    assert not ent[259, 2]
    assert ent[259, 3] and L[259, 3] == 200
    assert not ent[259, 4]
    # (a) holds only on row 259 (flag on row 10), so no other row is an entrant
    assert ent[:, 0].sum() == 1
    # before t-249 exists nothing can be an entrant
    assert not ent[:LAG_SAFE].any()


LAG_SAFE = 249


def test_entrant_rule_is_point_in_time():
    rng = np.random.default_rng(1)
    T, N = 600, 20
    f = rng.random((T, N)) < 0.02
    uni = rng.random((T, N)) < 0.9
    ent, L = S._entrants(f, uni)
    for cut in (300, 451, 599):
        e2, L2 = S._entrants(f[:cut], uni[:cut])
        assert np.array_equal(e2, ent[:cut])
        assert np.array_equal(L2, L[:cut])


def test_rolling_std_full():
    rng = np.random.default_rng(2)
    r = rng.normal(size=(100, 3))
    r[50, 1] = np.nan
    sd = S._rolling_std_full(r, 63)
    assert np.isnan(sd[61]).all()
    assert sd[62, 0] == pytest.approx(np.std(r[0:63, 0], ddof=1))
    assert sd[99, 2] == pytest.approx(np.std(r[37:100, 2], ddof=1))
    assert np.isnan(sd[62:113, 1]).all() if sd.shape[0] > 112 else np.isnan(sd[62:, 1]).all()
    # short view (G0 cuts can be shorter than the window)
    assert np.isnan(S._rolling_std_full(r[:10], 63)).all()


def test_change_age():
    x = np.full((8, 1), np.nan)
    x[2:] = 5.0
    x[5:] = 6.0
    y = np.full((8, 1), np.nan)
    y[2:] = 1.0
    age = S._change_age([x, y])
    assert list(age[:, 0]) == [-1, -1, 0, 1, 2, 0, 1, 2]


def test_pool_sides_ranking():
    T, N = 70, 10
    score = np.full((T, N), np.nan)
    scored = np.zeros((T, N), dtype=bool)
    # row 0: 10 entrants with scores 0..9
    score[0] = np.arange(10.0)
    scored[0] = True
    e = S._pool_sides(score, scored, 0.2)
    assert list(e[0]) == [-1, -1, 0, 0, 0, 0, 0, 0, 1, 1]
    # row 5: one entrant with score 8.5, pooled with row 0 (11 scores, top 20 % = 2.2 -> 2 above allowed)
    score[5, 3] = 8.5
    scored[5, 3] = True
    e = S._pool_sides(score, scored, 0.2)
    assert e[5, 3] == 1.0
    # row 63: row 0 leaves the pool (window t-62..t); row 5 and today's score are pooled
    score[63, 4] = 1.0
    scored[63, 4] = True
    e = S._pool_sides(score, scored, 0.2)
    assert e[63, 4] == -1.0
    # a lone score on a row (pool of one) is both top and bottom -> no slot
    score2 = np.full((T, N), np.nan)
    scored2 = np.zeros((T, N), dtype=bool)
    score2[0, 0] = 1.0
    scored2[0, 0] = True
    assert S._pool_sides(score2, scored2, 0.2)[0, 0] == 0.0


def test_pool_sides_top_param_changes_output():
    rng = np.random.default_rng(3)
    T, N = 120, 30
    score = rng.normal(size=(T, N))
    scored = rng.random((T, N)) < 0.1
    a = S._pool_sides(score, scored, 0.15)
    b = S._pool_sides(score, scored, 0.25)
    assert (np.abs(b) >= np.abs(a)).all()
    assert np.abs(b).sum() > np.abs(a).sum()
    # point-in-time: truncation does not change earlier rows
    for cut in (40, 77, 119):
        c = S._pool_sides(score[:cut], scored[:cut], 0.2)
        assert np.array_equal(c, S._pool_sides(score, scored, 0.2)[:cut])


def test_slot_book_holding_and_exit():
    T, N = 12, 3
    e = np.zeros((T, N))
    uni = np.ones((T, N), dtype=bool)
    e[2, 0] = 1.0
    e[2, 1] = -1.0
    e[3, 0] = 1.0             # overlapping slot on the same stock adds up
    e[1, 2] = 1.0
    uni[4, 2] = False          # leaves the universe on row 4 -> slot closed, not reopened on row 5
    w = S._slot_book(e, uni)
    assert np.allclose(w[2:7, 1], -0.03) and w[7, 1] == 0 and w[1, 1] == 0
    assert w[2, 0] == pytest.approx(0.03)
    assert np.allclose(w[3:7, 0], 0.06)
    assert w[7, 0] == pytest.approx(0.03)
    assert w[8, 0] == 0
    assert np.allclose(w[1:4, 2], 0.03) and (w[4:, 2] == 0).all()


def test_slot_book_gross_cap():
    T, N = 6, 50
    e = np.zeros((T, N))
    e[0, :40] = 1.0            # 40 slots x 0.03 = 1.2 > 1
    uni = np.ones((T, N), dtype=bool)
    w = S._slot_book(e, uni)
    assert np.abs(w[0]).sum() == pytest.approx(1.0)
    assert np.allclose(w[0, :40], 1.0 / 40)
    assert (np.abs(w).sum(axis=1) <= 1.0 + 1e-12).all()


def _slice_rows(v, T, n):
    if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == T:
        return v[:n].copy()
    if isinstance(v, dict):
        return {k: _slice_rows(x, T, n) for k, x in v.items()}
    return v


def _cut(d, n):
    """The same view truncated after row n-1 (every row-indexed field)."""
    T = len(d.dates)
    vals = dataclasses.asdict(d)
    return dataclasses.replace(d, **{k: _slice_rows(v, T, n) for k, v in vals.items()})


def _view(T, seed=0):
    """Synthetic market with a universe, a dense quarterly 8-K flag (every 63 rows, staggered by stock)
    and stepwise quarterly fundamentals, so that entrants, the model and the book are exercised."""
    d = _cut(synthetic(), T)
    N = len(d.instruments)
    rng = np.random.default_rng(seed)
    rows = np.arange(T)[:, None]
    cols = np.arange(N)[None, :]
    ea = (((rows + 3 * cols) % 63) == 0).astype(np.float64)
    ea[:, N - 1] = np.nan                                     # one stock without 8-K data
    q = (rows + 3 * cols + 20) // 63                          # filing count, files 20 rows after the release
    ni = np.sin(q * 1.3 + cols) * 50.0 + rng.normal(size=(1, N)) * 10
    cf = np.cos(q * 0.7 + cols) * 50.0
    at = 1000.0 + 10.0 * cols + 0.0 * rows
    ni = ni.astype(np.float64)
    ni[:200, 0] = np.nan                                      # fundamentals start late for one stock
    uni = np.asarray(d.listed, dtype=bool).copy()
    uni[T - 900:T - 840, 1] = False                           # a stock leaves and re-enters
    extras = dict(d.extras)
    extras["ea_reaction_day"] = ea.astype(np.float32)
    extras["sf1_arq_netinc"] = ni.astype(np.float32)
    extras["sf1_arq_ncfo"] = cf.astype(np.float32)
    extras["sf1_arq_assets"] = at.astype(np.float32)
    return dataclasses.replace(d, extras=extras, universe=uni)


_CACHE = {}
FULL = len(synthetic().dates)       # the framework's minimum training sample needs the long history


def _run(T, params=None):
    key = (T, tuple(sorted((params or PARAMS).items())))
    if key not in _CACHE:
        d = _view(FULL)
        if T < FULL:
            d = _cut(d, T)
        _CACHE[key] = (d, target_weights(d, dict(params or PARAMS)))
    return _CACHE[key]


def test_integration_book_on_dense_flag():
    d, w = _run(FULL)
    assert w.shape == (len(d.dates), len(d.instruments))
    assert np.isfinite(w).all()
    gross = np.abs(w).sum(axis=1)
    assert (gross <= 1.0 + 1e-9).all()
    assert (w > 0).any() and (w < 0).any()
    assert (w[~d.universe] == 0).all()                       # only members are held
    # nothing before a year of history (rule (a) needs row t-249), and nothing before the first score
    assert (w[:249] == 0).all()
    score, scored, _ = S._scores(d, dict(PARAMS))
    first = int(np.nonzero(scored.any(axis=1))[0][0])
    assert (w[:first] == 0).all()
    first_w = int(np.nonzero((w != 0).any(axis=1))[0][0])
    assert first_w >= first and scored[first_w].any()
    # every non-zero weight is a multiple of 0.03 on rows that are not scaled down
    small = gross < 1.0 - 1e-9
    k = w[small] / 0.03
    assert np.allclose(k, np.round(k), atol=1e-6)


def test_integration_point_in_time_truncation():
    d, w = _run(FULL)
    cut = FULL - 500
    _, wc = _run(cut)
    assert (wc != 0).any()
    assert np.allclose(wc, w[:cut], equal_nan=True)


def test_integration_num_leaves_changes_scores():
    _, a = _run(FULL)
    p = dict(PARAMS)
    p["num_leaves"] = 4
    _, b = _run(FULL, p)
    assert not np.array_equal(a, b)


def _feat_inputs():
    d = _view(1200)
    uni = np.asarray(d.universe, dtype=bool)
    ea = np.asarray(d.extras["ea_reaction_day"], dtype=np.float64)
    ent, L = S._entrants(np.isfinite(ea) & (ea == 1.0), uni)
    return d, uni, ent, L


def test_features_block_size_invariant():
    d, uni, ent, L = _feat_inputs()
    a = S._features(d, uni, L)
    old = S.BLOCK
    try:
        S.BLOCK = 7
        b = S._features(d, uni, L)
    finally:
        S.BLOCK = old
    for x, y in zip(a, b):
        assert np.array_equal(np.isnan(x), np.isnan(y))
        assert np.allclose(x[np.isfinite(x)], y[np.isfinite(y)])


def test_features_by_hand():
    d, uni, ent, L = _feat_inputs()
    feats = S._features(d, uni, L)
    from lab.framework.api import total_return_index
    idx = np.asarray(total_return_index(d), dtype=np.float64)
    r = (1 + d.ret_co) * (1 + d.ret_oc) - 1
    tt, jj = np.nonzero(ent & np.isfinite(feats[0]) & np.isfinite(feats[1]))
    t, j = int(tt[-1]), int(jj[-1])
    Lr = int(L[t, j])
    assert t - 100 <= Lr <= t - 41
    ret2 = idx[Lr + 1] / idx[Lr - 1] - 1
    mem = uni[Lr + 1] & np.isfinite(ret2)
    ab = ret2[j] - ret2[mem].mean()
    sd = np.std(r[Lr - 63:Lr, j], ddof=1)                    # 63 sessions ending at L-1
    assert feats[0][t, j] == pytest.approx(ab / sd, rel=1e-4)
    vol = np.std(r[t - 62:t + 1, j], ddof=1)
    assert feats[4][t, j] == pytest.approx(vol, rel=1e-4)
    ni = d.extras["sf1_arq_netinc"].astype(np.float64)
    cf = d.extras["sf1_arq_ncfo"].astype(np.float64)
    at = d.extras["sf1_arq_assets"].astype(np.float64)
    assert feats[1][t, j] == pytest.approx((ni[t, j] - cf[t, j]) / at[t, j], rel=1e-4)
    assert feats[2][t, j] == pytest.approx((ni[t, j] - ni[t - 252, j]) / at[t, j], rel=1e-4, abs=1e-7)
    # accruals are NaN once the filing value is older than 130 sessions
    ni2 = np.full_like(d.extras["sf1_arq_netinc"], 1.0)
    extras = dict(d.extras)
    extras["sf1_arq_netinc"] = ni2
    extras["sf1_arq_ncfo"] = np.zeros_like(ni2)
    extras["sf1_arq_assets"] = np.full_like(ni2, 10.0)
    d2 = dataclasses.replace(d, extras=extras)
    f2 = S._features(d2, uni, L)
    assert np.allclose(f2[1][:131], 0.1) and np.isnan(f2[1][131:]).all()


def test_integration_entries_are_entrants_only():
    d, w = _run(FULL)
    e, uni = S.entries(d, dict(PARAMS))
    assert (e != 0).sum() > 50
    ea = np.asarray(d.extras["ea_reaction_day"], dtype=np.float64)
    flag = np.isfinite(ea) & (ea == 1.0)
    ent, _ = S._entrants(flag, uni)
    assert not ((e != 0) & ~ent).any()
    # the stock without 8-K data never trades
    assert (w[:, -1] == 0).all()


def test_params():
    assert set(PARAMS) == {"num_leaves", "top"}
    assert PARAMS["num_leaves"] == 8 and PARAMS["top"] == 0.2
