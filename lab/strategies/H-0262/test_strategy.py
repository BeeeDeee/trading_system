import numpy as np
import pytest

from strategy import target_weights, PARAMS
from strategy import cboe_date_features, stock_features, cohort_book, _roll_mean_strict, _roll_apply_strict
from lab.framework.ml import score_weights
from lab.framework.data import DataView


def test_params():
    assert PARAMS == {"n_estimators": 100, "top": 0.1}
    assert callable(target_weights)


# ------------------------------------------------------------------ rolling helpers
def test_roll_mean_strict():
    x = np.array([1.0, 2.0, 3.0, np.nan, 5.0, 6.0, 7.0])
    m = _roll_mean_strict(x, 3)
    assert np.isnan(m[:2]).all()
    assert m[2] == pytest.approx(2.0)
    assert np.isnan(m[3]) and np.isnan(m[4]) and np.isnan(m[5])     # windows touching the NaN
    assert m[6] == pytest.approx(6.0)
    assert np.isnan(_roll_mean_strict(np.ones(2), 3)).all()          # view shorter than window


def test_roll_apply_strict():
    x = np.arange(10, dtype=float)[:, None] * np.array([[1.0, 2.0]])
    s = _roll_apply_strict(x, 4, "std")
    md = _roll_apply_strict(x, 4, "median")
    assert np.isnan(s[:3]).all()
    assert s[5, 0] == pytest.approx(np.std([2, 3, 4, 5], ddof=1))
    assert md[5, 1] == pytest.approx(np.median([4, 6, 8, 10]))
    assert np.isnan(_roll_apply_strict(np.ones((3, 2)), 4, "median")).all()


# ------------------------------------------------------------------ Cboe date features
def _pub_series(n_pub, rng):
    call = np.exp(rng.normal(13.0, 0.2, n_pub))
    put = np.exp(rng.normal(12.5, 0.2, n_pub))
    return call, put


def test_cboe_windows_over_publications_and_staleness():
    rng = np.random.default_rng(1)
    call_p, put_p = _pub_series(300, rng)
    # rows: leading NaNs, then each publication, some carried for 1-2 extra rows (missing Cboe sessions)
    rows_c, rows_p, pub_row = [np.nan] * 3, [np.nan] * 3, []
    for i in range(300):
        pub_row.append(len(rows_c))
        rep = 1 + (i % 3 == 0) + (i % 7 == 0)
        rows_c += [call_p[i]] * rep
        rows_p += [put_p[i]] * rep
    # finally carry the last publication for 8 more rows (data stop)
    rows_c += [call_p[-1]] * 8
    rows_p += [put_p[-1]] * 8
    call, put = np.array(rows_c), np.array(rows_p)
    ns, cs = cboe_date_features(call, put)
    assert np.isnan(ns[:3]).all()
    x = np.log(call_p / put_p)
    lc = np.log(call_p)
    # first valid z at the 252nd publication
    assert np.isnan(ns[pub_row[250]])
    assert np.isfinite(ns[pub_row[251]])
    for i in (251, 270, 299):
        w = x[i - 251:i + 1]
        exp_z = (x[i] - w.mean()) / w.std(ddof=1)
        assert ns[pub_row[i]] == pytest.approx(exp_z)
        assert cs[pub_row[i]] == pytest.approx(lc[i] - lc[i - 62:i + 1].mean())
    # carried rows keep the value up to MAX_STALE rows, then NaN
    last = pub_row[299]
    assert ns[last + 5] == pytest.approx(ns[last])
    assert np.isnan(ns[last + 6])
    # call_surge needs only 63 publications
    assert np.isnan(cs[pub_row[61]]) and np.isfinite(cs[pub_row[62]])


def test_cboe_point_in_time():
    rng = np.random.default_rng(2)
    call, put = _pub_series(400, rng)
    ns, cs = cboe_date_features(call, put)
    ns2, cs2 = cboe_date_features(call[:320], put[:320])
    np.testing.assert_allclose(ns[:320], ns2, equal_nan=True)
    np.testing.assert_allclose(cs[:320], cs2, equal_nan=True)


# ------------------------------------------------------------------ stock features
def test_stock_features_and_late_listing():
    rng = np.random.default_rng(3)
    T, N = 300, 2
    ret_co = rng.normal(0, 0.005, (T, N))
    ret_oc = rng.normal(0, 0.01, (T, N))
    dv = np.exp(rng.normal(17, 0.5, (T, N)))
    listed = np.ones((T, N), bool)
    listed[:40, 1] = False          # late listing
    dv[:40, 1] = np.nan
    ret_co[:40, 1] = 0.0
    ret_oc[:40, 1] = 0.0
    vol, attn, size, r63 = stock_features(ret_co, ret_oc, dv, listed)
    r = (1 + ret_co) * (1 + ret_oc) - 1
    t = 280
    assert vol[t, 0] == pytest.approx(np.std(r[t - 20:t + 1, 0], ddof=1))
    assert attn[t, 0] == pytest.approx(dv[t - 20:t + 1, 0].mean() / dv[t - 251:t + 1, 0].mean())
    assert size[t, 0] == pytest.approx(np.log(np.median(dv[t - 62:t + 1, 0])))
    assert r63[t, 0] == pytest.approx(np.prod(1 + r[t - 62:t + 1, 0]) - 1)
    # 252 rows of history needed for the attention ratio
    assert np.isnan(attn[250, 0]) and np.isfinite(attn[251, 0])
    # late listing: vol needs 21 listed rows, attention 252 rows of dollar volume
    assert np.isnan(vol[59, 1]) and np.isfinite(vol[60, 1])
    assert np.isnan(attn[290, 1]) and np.isfinite(attn[291, 1])
    assert np.isnan(size[101, 1]) and np.isfinite(size[102, 1])


# ------------------------------------------------------------------ cohort book
def test_cohort_book_schedule_and_gross():
    T, N = 12, 4
    sw = np.zeros((T, N))
    sw[:, 0] = 0.5
    sw[:, 3] = -0.5
    sw[2, :] = [0.0, 0.5, -0.5, 0.0]
    shock = np.zeros(T, bool)
    shock[[2, 3]] = True
    W = cohort_book(sw, shock, None)
    assert np.allclose(W[:2], 0)
    assert np.allclose(W[2], [0, 0.1, -0.1, 0])                 # cohort of row 2 only
    assert np.allclose(W[3], [0.1, 0.1, -0.1, -0.1])            # rows 2 and 3 alive
    assert np.allclose(W[6], [0.1, 0.1, -0.1, -0.1])            # last row of cohort 2
    assert np.allclose(W[7], [0.1, 0, 0, -0.1])                 # cohort 2 closed at open of 8
    assert np.allclose(W[8], 0)
    # five consecutive shock days with full books: gross exactly 1
    W2 = cohort_book(np.tile(np.array([[0.5, 0.0, 0.0, -0.5]]), (T, 1)), np.ones(T, bool), None)
    assert np.abs(W2).sum(axis=1).max() == pytest.approx(1.0)
    assert np.abs(W2[4:]).sum(axis=1) == pytest.approx(np.ones(T - 4))
    # non-members are closed
    uni = np.ones((T, N), bool)
    uni[5:, 0] = False
    W3 = cohort_book(sw, shock, uni)
    assert np.allclose(W3[5:, 0], 0) and W3[4, 0] == pytest.approx(0.1)


def test_top_param_and_min_names():
    rng = np.random.default_rng(4)
    T, N = 3, 120
    score = rng.normal(size=(T, N))
    uni = np.ones((T, N), bool)
    shock = np.ones(T, bool)
    a = cohort_book(score_weights(score, uni, top=0.1, bottom=0.1, min_names=50), shock, uni)
    b = cohort_book(score_weights(score, uni, top=0.2, bottom=0.2, min_names=50), shock, uni)
    assert (a[0] > 0).sum() < (b[0] > 0).sum()
    assert a[0, a[0] > 0].sum() == pytest.approx(0.1) and a[0, a[0] < 0].sum() == pytest.approx(-0.1)
    assert b[0, b[0] > 0].sum() == pytest.approx(0.1)
    # long leg holds the highest scores
    assert score[0, a[0] > 0].min() > score[0, a[0] == 0].max()
    # fewer than 50 scored members: no cohort
    s2 = score.copy()
    s2[:, 45:] = np.nan
    c = cohort_book(score_weights(s2, uni, top=0.1, bottom=0.1, min_names=50), shock, uni)
    assert np.allclose(c, 0)


# ------------------------------------------------------------------ diagnostic: leg entrants
def test_leg_entries():
    from strategy import leg_entries
    sw = np.array([[0.5, -0.5, 0.0],      # row 0 scored
                   [0.0, 0.0, 0.0],       # row 1 not scored (flat)
                   [0.5, 0.0, -0.5],      # row 2: S0 stays long, S2 enters short
                   [-0.5, 0.5, 0.0]])     # row 3: S0 enters short, S1 enters long
    shock = np.array([True, True, True, False])
    el, es = leg_entries(sw, shock)
    assert el[0].tolist() == [True, False, False] and es[0].tolist() == [False, True, False]
    assert not el[1].any() and not es[1].any()
    assert el[2].tolist() == [False, False, False] and es[2].tolist() == [False, False, True]
    assert not el[3].any() and not es[3].any()       # not a shock day
    el2, es2 = leg_entries(sw, np.ones(4, bool))
    assert el2[3].tolist() == [False, True, False] and es2[3].tolist() == [True, False, False]


# ------------------------------------------------------------------ full pipeline on a hand-built view
def _view(T=1000, N=80, seed=5):
    rng = np.random.default_rng(seed)
    days = np.arange(12000, 12000 + int(T * 1.5)).astype("datetime64[D]")
    days = days[np.is_busday(days)][:T]
    beta = rng.normal(1, 0.3, N)
    ret_co = rng.normal(0, 0.004, (T, N))
    ret_oc = rng.normal(0, 0.015, (T, N)) * beta
    dv = np.exp(rng.normal(16, 1.0, N)) * np.exp(rng.normal(0, 0.4, (T, N)))
    call = np.exp(13 + 0.3 * rng.normal(size=T))
    put = np.exp(12.5 + 0.3 * rng.normal(size=T))
    miss = np.concatenate([[False], rng.random(T - 1) < 0.05])
    for t in range(1, T):              # missing Cboe sessions carried forward, as the loader does
        if miss[t]:
            call[t], put[t] = call[t - 1], put[t - 1]
    call[:2] = np.nan
    put[:2] = np.nan
    uni = np.ones((T, N), bool)
    uni[600:, 3] = False               # a member that leaves the universe
    listed = np.ones((T, N), bool)
    listed[:300, 4] = False            # a late listing
    dv[:300, 4] = np.nan
    ret_co[:300, 4] = 0.0
    ret_oc[:300, 4] = 0.0
    return DataView(dates=days, instruments=tuple("S%02d" % i for i in range(N)),
                    asset_class=tuple("us_equity" for _ in range(N)), ret_co=ret_co, ret_oc=ret_oc,
                    tradable=listed.copy(), listed=listed, delisting=np.zeros((T, N), bool),
                    close=np.where(listed, 50.0, np.nan), dollar_volume=dv, universe=uni, extras={},
                    series={"cboe_putcall_1d.equity_call": call, "cboe_putcall_1d.equity_put": put},
                    cash_ret=np.zeros(T))


def _cut(d, t):
    return DataView(dates=d.dates[:t], instruments=d.instruments, asset_class=d.asset_class,
                    ret_co=d.ret_co[:t], ret_oc=d.ret_oc[:t], tradable=d.tradable[:t], listed=d.listed[:t],
                    delisting=d.delisting[:t], close=d.close[:t], dollar_volume=d.dollar_volume[:t],
                    universe=d.universe[:t], extras={}, series={k: v[:t] for k, v in d.series.items()},
                    cash_ret=d.cash_ret[:t])


@pytest.fixture(scope="module")
def run():
    from strategy import model_scores
    d = _view()
    score, ns = model_scores(d, PARAMS)
    w = target_weights(d, PARAMS)
    return d, score, ns, w


def test_pipeline_book(run):
    d, score, ns, w = run
    T = w.shape[0]
    gross = np.abs(w).sum(axis=1)
    assert gross.max() <= 1.0 + 1e-9
    scored = np.isfinite(score).any(axis=1)
    first = np.flatnonzero(scored)[0]
    assert first >= 252                              # needs the 252-session z-score and the first refit
    assert np.allclose(w[:first], 0)
    shock = np.isfinite(ns) & (np.abs(np.nan_to_num(ns)) >= 1.0)
    opened = shock & scored
    assert opened.sum() > 20
    alive = np.zeros(T, bool)
    for k in range(5):
        alive[k:] |= opened[:T - k]
    assert np.allclose(w[~alive], 0)                 # positions only within 5 rows of a shock-day cohort
    # a shock row with no other cohort alive: exactly 0.1 long / 0.1 short
    lone = [t for t in np.flatnonzero(opened) if not opened[max(0, t - 4):t].any()]
    assert lone
    t = lone[0]
    assert w[t][w[t] > 0].sum() == pytest.approx(0.1) and w[t][w[t] < 0].sum() == pytest.approx(-0.1)
    assert np.allclose(w[600:, 3], 0)                # left the universe
    assert np.allclose(w[:300, 4], 0)                # not yet listed


def test_pipeline_point_in_time(run):
    d, score, ns, w = run
    for t in (700, 850):
        w2 = target_weights(_cut(d, t), PARAMS)
        np.testing.assert_allclose(w2, w[:t], atol=1e-12)


def test_params_change_output(run):
    d, score, ns, w = run
    w_top = target_weights(d, dict(PARAMS, top=0.2))
    assert (w_top > 0).sum() > (w > 0).sum()
    from strategy import model_scores
    s50, _ = model_scores(d, dict(PARAMS, n_estimators=50))
    f = np.isfinite(score) & np.isfinite(s50)
    assert f.any() and not np.allclose(score[f], s50[f])


def test_event_entrants_on_pipeline(run):
    # same logic as diagnostic.events (diagnostic.py cannot be imported by the tests)
    from strategy import leg_entries
    d, score, ns, w = run
    sw = score_weights(score, d.universe, top=PARAMS["top"], bottom=PARAMS["top"], min_names=50)
    shock = np.isfinite(ns) & (np.abs(np.nan_to_num(ns)) >= 1.0)
    el, es = leg_entries(sw, shock)
    mask = (el | es) & d.tradable & d.universe
    assert mask.sum() > 50
    assert not mask[~shock].any()
    assert not mask[600:, 3].any()
    assert el.any() and es.any() and not (el & es).any()
    # entrants are a subset of the legs of the cohort opened that row
    assert np.all(sw[el] > 0) and np.all(sw[es] < 0)
    # on shock rows the entrants are fewer than the leg members (legs persist between sessions)
    assert mask.sum() < (shock[:, None] & (sw != 0)).sum()
