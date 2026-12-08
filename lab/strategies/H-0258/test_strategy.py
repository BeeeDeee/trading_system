import dataclasses

import numpy as np
import pytest

from lab.framework.data import DataView, synthetic

from strategy import target_weights, PARAMS
from strategy import decision_days, rolling_sum_full, raw_features, member_pct, event_mask


class FakeView:
    def __init__(self, ret_co, ret_oc, dollar_volume, listed, universe, f13d, f13io):
        T = ret_co.shape[0]
        self.dates = np.arange(T).astype("datetime64[D]")
        self.ret_co = ret_co
        self.ret_oc = ret_oc
        self.dollar_volume = dollar_volume
        self.listed = listed
        self.universe = universe
        self.extras = {"f13_d_io": f13d, "f13_io": f13io}


def make_view(T=80, N=4, seed=1):
    rng = np.random.default_rng(seed)
    ret_co = rng.normal(0, 0.005, (T, N))
    ret_oc = rng.normal(0, 0.01, (T, N))
    dv = rng.uniform(1e6, 2e6, (T, N))
    listed = np.ones((T, N), dtype=bool)
    uni = np.ones((T, N), dtype=bool)
    f13d = rng.normal(0, 0.02, (T, N))
    f13io = rng.uniform(0.3, 0.9, (T, N))
    return FakeView(ret_co, ret_oc, dv, listed, uni, f13d, f13io)


def test_params_match_card():
    assert PARAMS == {"n_estimators": 100, "top": 0.2}


def test_decision_days_are_fridays():
    dates = np.arange(0, 15).astype("datetime64[D]")   # day 0 = Thursday 1970-01-01
    d = decision_days(dates)
    assert list(np.flatnonzero(d)) == [1, 8]


def test_rolling_sum_full():
    x = np.array([[1.0], [2.0], [3.0], [np.nan], [5.0], [6.0], [7.0]])
    s = rolling_sum_full(x, 3)[:, 0]
    assert np.all(np.isnan(s[:2]))
    assert s[2] == 6.0
    assert np.all(np.isnan(s[3:6]))     # window contains the NaN
    assert s[6] == 18.0
    # view shorter than the window
    assert np.all(np.isnan(rolling_sum_full(x[:2], 3)))


def test_features_by_hand():
    v = make_view()
    f = raw_features(v)
    r = (1 + v.ret_co) * (1 + v.ret_oc) - 1
    t, j = 70, 2
    assert f["ret_5d"][t, j] == pytest.approx(np.prod(1 + r[t - 4:t + 1, j]) - 1, rel=1e-9)
    assert np.isnan(f["ret_5d"][3, j]) and np.isfinite(f["ret_5d"][4, j])
    dv = v.dollar_volume
    assert f["dvol_ratio"][t, j] == pytest.approx(np.log(dv[t - 4:t + 1, j].mean() / dv[t - 62:t + 1, j].mean()), rel=1e-9)
    assert np.isnan(f["dvol_ratio"][61, j]) and np.isfinite(f["dvol_ratio"][62, j])
    assert f["vol_63"][t, j] == pytest.approx(np.std(r[t - 62:t + 1, j], ddof=1), rel=1e-6)
    assert np.isnan(f["vol_63"][61, j])
    assert f["mkt_5d"][t, 0] == pytest.approx(f["ret_5d"][t].mean(), rel=1e-12)
    assert np.all(f["mkt_5d"][t] == f["mkt_5d"][t, 0])
    assert np.array_equal(f["f13_d_io"], v.extras["f13_d_io"])


def test_late_listing_nonmember_and_missing_13f():
    v = make_view()
    v.listed[:30, 1] = False
    v.ret_co[:30, 1] = 0.0
    v.ret_oc[:30, 1] = 0.0
    v.dollar_volume[:30, 1] = np.nan
    v.universe[:, 3] = False             # never a member
    v.extras["f13_d_io"][:, 0] = np.nan  # no 13F value
    f = raw_features(v)
    assert np.all(np.isnan(f["ret_5d"][:34, 1])) and np.isfinite(f["ret_5d"][34, 1])
    assert np.all(np.isnan(f["vol_63"][:, 1]))       # 63 listed sessions never reached in 80 rows
    assert np.isfinite(f["vol_63"][70, 0])
    assert np.all(np.isnan(f["dvol_ratio"][:, 1]))   # 63 listed sessions never reached in 80 rows
    assert np.all(np.isnan(f["f13_d_io"][:, 0]))     # NaN stays NaN (not filled with 0)
    t = 70
    members = np.array([True, True, True, False])
    assert f["mkt_5d"][t, 0] == pytest.approx(f["ret_5d"][t, members].mean(), rel=1e-12)


def test_truncation_point_in_time():
    v = make_view(T=120)
    f_full = raw_features(v)
    cut = 75
    w = FakeView(v.ret_co[:cut], v.ret_oc[:cut], v.dollar_volume[:cut], v.listed[:cut], v.universe[:cut],
                 v.extras["f13_d_io"][:cut], v.extras["f13_io"][:cut])
    f_cut = raw_features(w)
    for k in f_full:
        assert np.allclose(f_full[k][:cut], f_cut[k], equal_nan=True, rtol=1e-9, atol=1e-12)


def test_missing_universe_raises():
    v = make_view()
    v.universe = None
    with pytest.raises(ValueError):
        raw_features(v)


def wide_view(rows=700, copies=3, seed=7):
    """Synthetic market (S00..S29, MKT) widened to copies x 31 columns with a PIT universe, dense 13F fields and
    dollar volume with cross-sectional dispersion (the plain synthetic volume is identical across stocks)."""
    d = dataclasses.asdict(synthetic())
    T = d["dates"].shape[0]
    N = len(d["instruments"])
    keep = slice(T - rows, T)
    rng = np.random.default_rng(seed)
    kw = {"dates": d["dates"][keep],
          "instruments": tuple("E" + str(1000 + i) for i in range(N * copies)),
          "asset_class": tuple(d["asset_class"]) * copies,
          "cash_ret": None,
          "series": {k: np.asarray(v)[keep] for k, v in d["series"].items()}}
    for k in ("ret_co", "ret_oc", "tradable", "listed", "delisting", "close", "dollar_volume"):
        kw[k] = np.concatenate([np.asarray(d[k])[keep]] * copies, axis=1)
    NN = N * copies
    kw["ret_co"] = kw["ret_co"] + rng.normal(0, 0.003, (rows, NN)) * kw["listed"]
    kw["dollar_volume"] = kw["dollar_volume"] * rng.lognormal(0, 0.5, (rows, NN))
    uni = kw["listed"].copy()
    uni[:, 0] = False                    # never a member
    uni[: rows // 2, 1] = False          # joins the universe halfway
    kw["universe"] = uni
    kw["extras"] = {"f13_d_io": rng.normal(0, 0.02, (rows, NN)).astype(np.float32),
                    "f13_io": rng.uniform(0.2, 0.9, (rows, NN)).astype(np.float32)}
    kw["extras"]["f13_d_io"][:, 2] = np.nan     # no 13F value -> never scored
    return DataView(**kw)


_CACHE = {}


def book(top=None, n_estimators=None, copies=3):
    p = dict(PARAMS)
    if top is not None:
        p["top"] = top
    if n_estimators is not None:
        p["n_estimators"] = n_estimators
    key = (p["top"], p["n_estimators"], copies)
    if key not in _CACHE:
        v = wide_view(copies=copies)
        _CACHE[key] = (v, target_weights(v, p))
    return _CACHE[key]


def test_book_end_to_end():
    v, w = book()
    dec = decision_days(v.dates)
    assert w.shape == (len(v.dates), len(v.instruments))
    assert np.all(np.isnan(w[~dec]))                        # weekly decisions only
    wd = w[dec]
    traded = np.isfinite(wd).all(axis=1) & (np.nansum(wd, axis=1) > 0)
    assert traded.sum() > 10
    assert np.all(np.nan_to_num(wd) >= 0)                   # long only
    assert np.all(np.nansum(np.abs(wd), axis=1) <= 1 + 1e-9)
    assert np.allclose(np.nansum(wd[traded], axis=1), 1.0)  # fully invested when trading
    assert np.all(np.nan_to_num(w[:, 0]) == 0)              # non-member
    assert np.all(np.nan_to_num(w[:, 2]) == 0)              # no 13F value
    half = len(v.dates) // 2
    assert np.all(np.nan_to_num(w[:half, 1]) == 0)          # not before it joins
    names = (np.nan_to_num(wd[traded]) > 0).sum(axis=1)
    scored = v.universe[dec][traded].sum(axis=1) - 1        # minus the stock without 13F
    assert np.all(np.abs(names - 0.2 * scored) <= 2)


def test_top_param_changes_book():
    _, w2 = book()
    _, w3 = book(top=0.3)
    n2 = (np.nan_to_num(w2) > 0).sum(axis=1)
    n3 = (np.nan_to_num(w3) > 0).sum(axis=1)
    assert n3.max() > n2.max()


def test_n_estimators_changes_book():
    _, w2 = book()
    _, w5 = book(n_estimators=50)
    assert not np.array_equal(np.nan_to_num(w2), np.nan_to_num(w5))


def test_fewer_than_50_members_is_flat():
    v, w = book(copies=1)                 # 31 columns -> at most 29 scored members
    assert np.nansum(np.abs(w)) == 0


def test_member_pct():
    x = np.array([[3.0, 1.0, np.nan, 2.0, 0.0]])
    mem = np.array([[True, True, True, True, False]])
    p = member_pct(x, mem)[0]
    assert p[1] == pytest.approx(1 / 3) and p[3] == pytest.approx(2 / 3) and p[0] == pytest.approx(1.0)
    assert np.isnan(p[2]) and np.isnan(p[4])


def test_event_mask_entry_logic():
    T, N = 3, 3
    dec = np.array([True, False, True])
    in_top = np.array([[True, False, False], [False, False, False], [True, True, True]])
    sold = np.array([[0.1, 0.1, 0.1], [0.5, 0.5, 0.5], [0.1, 0.1, 0.9]])
    crowd = np.array([[0.9, 0.9, 0.9], [0.5, 0.5, 0.5], [0.9, 0.9, 0.9]])
    mem = np.ones((T, N), dtype=bool)
    trad = np.ones((T, N), dtype=bool)
    m = event_mask(in_top, sold, crowd, dec, mem, trad)
    assert m[0].tolist() == [True, False, False]
    assert not m[1].any()
    # col 0 was in the top at the previous decision -> no entry; col 2 not sold -> no event
    assert m[2].tolist() == [False, True, False]
    trad[2, 1] = False
    assert not event_mask(in_top, sold, crowd, dec, mem, trad)[2].any()
    mem2 = mem.copy()
    mem2[2, 1] = False
    assert not event_mask(in_top, sold, crowd, dec, mem2, np.ones((T, N), dtype=bool))[2].any()
