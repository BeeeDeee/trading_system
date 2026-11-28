import numpy as np
import pytest

import strategy as S
from strategy import PARAMS, target_weights


# ------------------------------------------------------------------ decision dates
def test_decision_rows_two_sessions_after_countdown_one():
    nrs = np.array([3, 2, 1, 5, 4, 3, 2, 1, np.nan, 1], dtype=float)
    dec = S.decision_rows(nrs)
    # nrs[t-2] == 1 at t = 4 (from row 2) and t = 9 (from row 7); row 9's own value is irrelevant
    assert np.flatnonzero(dec).tolist() == [4, 9]


def test_decision_rows_short_view():
    assert S.decision_rows(np.array([1.0])).tolist() == [False]
    assert S.decision_rows(np.array([1.0, 1.0])).tolist() == [False, False]


# ------------------------------------------------------------------ rate news
def _dgs2_path(n, seed=0):
    rng = np.random.default_rng(seed)
    return 2.0 + np.cumsum(rng.normal(0, 0.05, n))


def test_rate_news_value_by_hand():
    g = _dgs2_path(400)
    dec = np.zeros(400, dtype=bool)
    dec[300] = True
    rn = S.rate_news(g, dec)
    dg = np.diff(g)                       # dg[i] = g[i+1] - g[i]  -> change at row i+1
    ch = g[300] - g[299]
    sd = np.std(dg[300 - 252 - 1:300 - 1], ddof=1)   # change rows 48..299
    assert rn[300] == pytest.approx(ch / sd)
    assert np.isnan(rn[np.arange(400) != 300]).all()


def test_rate_news_window_excludes_release_change():
    g = _dgs2_path(400)
    dec = np.zeros(400, dtype=bool)
    dec[300] = True
    base = S.rate_news(g, dec)[300]
    g2 = g.copy()
    g2[300:] += 5.0                        # huge release-day move: numerator changes, scale does not
    rn2 = S.rate_news(g2, dec)[300]
    sd = (g[300] - g[299]) / base
    assert rn2 == pytest.approx((g2[300] - g2[299]) / sd)


def test_rate_news_missing_and_min_count():
    g = _dgs2_path(400)
    dec = np.zeros(400, dtype=bool)
    dec[[100, 150, 300, 350]] = True
    g[299] = np.nan                        # DGS2(d-1) missing for the decision at 300
    g[350] = np.nan                        # DGS2(d) missing for 350
    rn = S.rate_news(g, dec)
    assert np.isnan(rn[100])               # only 99 changes before
    assert np.isnan(rn[150])               # 149 < 200
    assert np.isnan(rn[300]) and np.isnan(rn[350])
    g3 = _dgs2_path(400)
    g3[40:110] = np.nan                    # leaves < 200 valid changes in rows 48..299
    dec3 = np.zeros(400, dtype=bool)
    dec3[300] = True
    assert np.isnan(S.rate_news(g3, dec3)[300])


# ------------------------------------------------------------------ stock features
def test_beta_window_and_values():
    rng = np.random.default_rng(1)
    T = 300
    m = rng.normal(0, 0.01, T)
    r = np.empty((T, 3), dtype=np.float32)
    r[:, 0] = 2.0 * m
    r[:, 1] = 0.5 * m + 0.001
    r[:, 2] = m
    r[:250, 2] = np.nan                    # too short a history
    t = 280
    b = S.beta_at(r, m, t)
    assert b[0] == pytest.approx(2.0, rel=1e-4)
    assert b[1] == pytest.approx(0.5, rel=1e-3)
    assert np.isnan(b[2])
    # rows t-1 and t are outside the window: changing them leaves beta unchanged
    r2 = r.copy()
    r2[t - 1:] = 0.3
    m2 = m.copy()
    m2[t - 1:] = -0.2
    assert np.allclose(S.beta_at(r2, m2, t)[:2], b[:2])
    # first row in the window is t-253
    r3 = r.copy()
    r3[t - 253, 0] += 0.5
    assert S.beta_at(r3, m, t)[0] != pytest.approx(b[0])
    r4 = r.copy()
    r4[t - 254, 0] += 0.5
    assert S.beta_at(r4, m, t)[0] == pytest.approx(b[0])


def test_vol63_needs_full_window():
    rng = np.random.default_rng(2)
    r = rng.normal(0, 0.02, (100, 2)).astype(np.float32)
    r[50, 1] = np.nan
    v = S.vol63_at(r, 99)
    assert v[0] == pytest.approx(np.std(r[37:100, 0].astype(float), ddof=1), rel=1e-6)
    assert np.isnan(v[1])
    assert np.isnan(S.vol63_at(r, 61)).all()


def test_reaction_two_sessions():
    r = np.array([[0.0], [0.02], [0.03]], dtype=np.float32)
    m = np.array([0.0, 0.01, -0.01])
    beta = np.array([1.5])
    x = S.reaction_at(r, m, beta, 2)
    rs = 1.02 * 1.03 - 1
    rm = 1.01 * 0.99 - 1
    assert x[0] == pytest.approx(rs - 1.5 * rm, rel=1e-6)


def test_member_ew_return_masks_non_members():
    r = np.array([[0.01, 0.03, np.nan], [0.02, 0.5, 0.04]], dtype=np.float32)
    uni = np.array([[True, True, True], [True, False, True]])
    m = S.member_ew_return(r, uni)
    assert m[0] == pytest.approx(0.02)
    assert m[1] == pytest.approx(0.03)


# ------------------------------------------------------------------ book
def test_leg_gross_beta_neutral_and_caps():
    gl = S.leg_gross(1.0, 1.0)
    assert gl == pytest.approx(0.5)
    gl = S.leg_gross(1.0, 1.2)             # 1.2 / 2.2 = 0.545
    assert gl == pytest.approx(1.2 / 2.2)
    assert gl * 1.0 - (1 - gl) * 1.2 == pytest.approx(0.0)
    assert S.leg_gross(0.5, 1.5) == pytest.approx(0.6)   # needs 0.75 -> cap
    assert S.leg_gross(1.5, 0.5) == pytest.approx(0.4)
    assert S.leg_gross(np.nan, 1.0) == 0.5


def test_balanced_book_equal_weight_and_beta_zero():
    sw = np.array([0.25, 0.25, 0, 0, -0.25, -0.25, 0.0])
    beta = np.array([1.0, 1.0, 9, 9, 1.1, 1.3, 9])
    w = S.balanced_book(sw, beta)
    gl = 1.2 / 2.2
    assert w[0] == pytest.approx(gl / 2) and w[1] == pytest.approx(gl / 2)
    assert w[4] == pytest.approx(-(1 - gl) / 2) and w[5] == pytest.approx(-(1 - gl) / 2)
    assert w[2] == 0 and w[3] == 0 and w[6] == 0
    assert np.abs(w).sum() <= 1 + 1e-12
    assert (w * beta).sum() == pytest.approx(0.0, abs=1e-12)
    assert S.balanced_book(np.array([0.5, 0.0]), beta[:2]) is None


def test_hold_books_exit_replace_and_universe_drop():
    T, N = 20, 3
    uni = np.ones((T, N), dtype=bool)
    uni[4:, 2] = False                     # name 2 leaves the universe on row 4
    b1 = np.array([0.5, 0.0, -0.5])
    b2 = np.array([-0.5, 0.5, 0.0])
    out = S.hold_books(T, N, [2, 12, 14], [b1, b2, b1 * 0 + np.array([0.5, -0.5, 0.0])], uni)
    assert np.all(out[0] == 0)
    assert np.allclose(out[2], b1)
    assert np.isnan(out[3]).all()
    assert out[4, 2] == 0 and np.isnan(out[4, :2]).all()      # forced sale of the non-member
    assert np.isnan(out[5:7]).all()
    assert np.all(out[7] == 0)                                 # 2 + 5: exit at the open of row 8
    assert np.isnan(out[8:12]).all()
    assert np.allclose(out[12], b2)
    assert np.isnan(out[13]).all()                             # no exit: replaced at 14
    assert np.allclose(out[14], [0.5, -0.5, 0.0])
    assert np.isnan(out[15:19]).all()
    assert np.all(out[19] == 0)


def test_hold_books_exit_beyond_end():
    out = S.hold_books(6, 2, [3], [np.array([0.5, -0.5])], np.ones((6, 2), dtype=bool))
    assert np.allclose(out[3], [0.5, -0.5])
    assert np.isnan(out[4:]).all()


def test_top_param_changes_leg_size():
    T, N = 1, 200
    score = np.arange(N, dtype=float)[None, :]
    uni = np.ones((T, N), dtype=bool)
    from lab.framework.ml import score_weights
    a = score_weights(score, uni, top=0.1, bottom=0.1, min_names=S.MIN_SCORED)
    b = score_weights(score, uni, top=0.2, bottom=0.2, min_names=S.MIN_SCORED)
    assert (a[0] > 0).sum() < (b[0] > 0).sum()
    assert (a[0] < 0).sum() < (b[0] < 0).sum()
    assert (b[0] > 0)[-1] and (b[0] < 0)[0]
    c = score_weights(score[:, :50], uni[:, :50], top=0.2, bottom=0.2, min_names=100)
    assert np.nan_to_num(c[0]).sum() == 0 and np.abs(np.nan_to_num(c[0])).sum() == 0


class _Fake:
    def __init__(self, uni):
        self.universe = uni


def test_model_receives_card_hyperparameters(monkeypatch):
    seen = {}

    def fake_wf(X, y, horizon, model, params, retrain_every, universe, **kw):
        seen.update(horizon=horizon, model=model, params=dict(params), retrain_every=retrain_every)
        return np.zeros(X.shape[:2])

    monkeypatch.setattr(S, "walk_forward", fake_wf)
    monkeypatch.setattr(S, "forward_return", lambda data, h: np.zeros(data.universe.shape))
    uni = np.ones((4, 3), dtype=bool)
    X = np.zeros((4, 3, 7), dtype=np.float32)
    scored = np.ones((4, 3), dtype=bool)
    for n in (50, 100, 200):
        S.model_scores(_Fake(uni), {"n_estimators": n, "top": 0.2}, X, scored)
        assert seen["params"]["n_estimators"] == n
    assert seen["horizon"] == 5 and seen["model"] == "gbm" and seen["retrain_every"] == 63
    assert seen["params"]["num_leaves"] == 15 and seen["params"]["min_child_samples"] == 500


def test_params_match_card():
    assert PARAMS == {"n_estimators": 100, "top": 0.2}
    assert callable(target_weights)
