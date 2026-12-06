import dataclasses

import numpy as np
from lab.framework.data import synthetic
from strategy import (PARAMS, _book, _features, _first_fit_mask, _fresh_rows, _rolling_nanstd,
                      _scores, _threshold_entries, target_weights)

FIELDS = ("sf1_art_netinc", "sf1_art_ncfo", "sf1_art_assets", "sf1_art_ncfcommon", "sf1_art_ncfdebt")


@dataclasses.dataclass
class Tiny:
    dates: np.ndarray
    instruments: tuple
    extras: dict


def _tiny(T, N, fields):
    ex = {f: np.full((T, N), np.nan, dtype=np.float32) for f in FIELDS}
    ex.update(fields)
    return Tiny(dates=np.arange(T), instruments=tuple("S%02d" % j for j in range(N)), extras=ex)


def test_params():
    assert PARAMS == {"n_estimators": 100, "top": 0.2}


# ---------------------------------------------------------------- fresh-filing rows
def test_fresh_rows_by_hand():
    T = 80
    a = np.full((T, 2), np.nan, dtype=np.float32)
    a[3:, 0] = 1.0          # first value appears on row 3 -> fresh
    a[10:, 0] = 2.0         # amendment 7 rows later -> change, not fresh
    a[40:, 0] = 3.0         # 30 rows after the last change -> fresh
    a[61:, 0] = 4.0         # 21 rows after -> fresh (rows 41..60 quiet)
    a[70:, 0] = np.nan      # value goes stale -> not a change
    a[:, 1] = 5.0           # never changes (row 0 has no predecessor)
    d = _tiny(T, 2, {"sf1_art_assets": a})
    fr = _fresh_rows(d)
    assert sorted(np.nonzero(fr[:, 0])[0].tolist()) == [3, 40, 61]
    assert not fr[:, 1].any()


def test_fresh_rows_any_field_counts_and_blocks():
    T = 60
    a = np.full((T, 1), 1.0, dtype=np.float32)
    b = np.full((T, 1), 1.0, dtype=np.float32)
    a[30:] = 2.0            # change in assets at 30 -> fresh
    b[45:] = 2.0            # change in ncfdebt 15 rows later -> blocked
    d = _tiny(T, 1, {"sf1_art_assets": a, "sf1_art_ncfdebt": b})
    assert np.nonzero(_fresh_rows(d)[:, 0])[0].tolist() == [30]


# ---------------------------------------------------------------- rolling std
def test_rolling_nanstd():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(100, 2))
    x[10:20, 1] = np.nan
    s = _rolling_nanstd(x, 63, 50)
    assert np.isnan(s[48, 0]) and np.isfinite(s[49, 0])
    assert np.isclose(s[99, 0], np.std(x[37:100, 0], ddof=1))
    assert np.isclose(s[70, 1], np.nanstd(x[8:71, 1], ddof=1))
    assert np.isnan(s[58, 1])                     # 59 rows, 10 missing -> 49 valid
    assert np.isfinite(s[59, 1])


# ---------------------------------------------------------------- entry threshold
def test_threshold_entries():
    T, N = 70, 60
    s = np.full((T, N), np.nan)
    s[0, :40] = np.arange(40)                      # 40 scores: below the 50 minimum
    assert not _threshold_entries(s, 0.2)[0].any()
    s[1, :20] = np.arange(40, 60)                  # 60 scores in rows 0..1
    e = _threshold_entries(s, 0.2)
    q = np.quantile(np.arange(60), 0.8)            # 47.2
    assert np.nonzero(e[1])[0].tolist() == [j for j in range(20) if 40 + j >= q]
    assert not e[0].any()                          # row 0 decided with its own window only
    # row 64: rows 2..64 in window -> the 60 scores of rows 0-1 dropped
    s[64, :5] = 100.0
    assert not _threshold_entries(s, 0.2)[64].any()
    e3 = _threshold_entries(s, 0.3)
    assert e3[1].sum() > e[1].sum()


# ---------------------------------------------------------------- book
def test_book_by_hand():
    T, N = 10, 6
    ent = np.zeros((T, N), dtype=bool)
    ent[1, 4] = ent[1, 5] = ent[2, 0] = True
    uni = np.ones((T, N), dtype=bool)
    uni[3:, 5] = False                              # col 5 leaves LIQ-500 on row 3
    liq = np.tile(np.array([1, 2, 3, 4, 200, 300], dtype=float), (T, 1))
    w = _book(ent, uni, liq)
    assert np.allclose(w[:, 4], [0, .03, .03, .03, .03, .03, 0, 0, 0, 0])
    assert np.allclose(w[:, 5], [0, .03, .03, 0, 0, 0, 0, 0, 0, 0])
    assert np.allclose(w[:, 0], [0, -.015, .03, .03, .03, .03, .03, 0, 0, 0])
    assert np.allclose(w[1, 1:4], -0.015)
    assert np.allclose(w[2, 1:4], -0.03)            # 0.06/3 (slots of row 1) + 0.03/3 (row 2)
    assert np.allclose(w[3, 1:4], -0.02)            # one slot of row 1 left + slot of row 2
    assert np.allclose(w[6, 1:4], -0.01)            # only the slot of row 2 is live
    assert np.allclose(w[7], 0.0)
    assert np.allclose(w[1:7].sum(axis=1), 0.0)     # market neutral


def test_book_gross_cap():
    T, N = 8, 40
    ent = np.zeros((T, N), dtype=bool)
    ent[0, :30] = True
    uni = np.ones((T, N), dtype=bool)
    liq = np.tile(np.r_[np.full(30, 500.0), np.arange(1, 11, dtype=float)], (T, 1))
    w = _book(ent, uni, liq)
    g = np.abs(w).sum(axis=1)
    assert np.isclose(g[0], 1.0)                    # 1.8 scaled to 1.0
    assert np.allclose(w[0, :30], 0.03 / 1.8)
    assert np.allclose(w[0, 30:], -0.09 / 1.8)
    assert np.all(g <= 1.0 + 1e-12)
    assert np.allclose(w[5:], 0.0)


# ---------------------------------------------------------------- full pipeline on synthetic data
def _market(n_bank_col=0):
    d = synthetic()
    T, N = len(d.dates), len(d.instruments)
    names = d.instruments
    stock = np.array([n.startswith("S") for n in names])
    listed = np.asarray(d.listed, dtype=bool)
    uni = listed & stock[None, :]
    rng = np.random.default_rng(7)
    rows = np.arange(T)[:, None]
    cols = np.arange(N)[None, :]
    fil = (rows + 3 * cols) % 21 == 0
    k = np.cumsum(fil, axis=0)
    ex = dict(d.extras)
    for f in FIELDS:
        tab = rng.normal(size=(int(k.max()) + 1, N))
        if f == "sf1_art_assets":
            tab = np.abs(tab) + 0.5
        v = tab[k, np.arange(N)[None, :]]
        ex[f] = np.where(k > 0, v, np.nan).astype(np.float32)
    dep = np.zeros((T, N), dtype=np.float32)
    dep[:, n_bank_col] = 1.0                       # one bank
    dep[:, n_bank_col + 1] = np.nan                # deposits unknown -> not a bank
    ex["sf1_art_deposits"] = dep
    ex["liq_rank"] = np.tile(np.arange(1, N + 1, dtype=np.float32), (T, 1))
    return dataclasses.replace(d, universe=uni, extras=ex)


FAST = {"n_estimators": 10, "top": 0.2}


def test_pipeline_synthetic():
    d = _market()
    names = d.instruments
    bank = names.index("S00") if "S00" in names else 0
    X, fe = _features(d)
    assert X.shape == (len(d.dates), len(names), 5)
    assert not fe[:, bank].any()                   # bank excluded
    assert np.isfinite(X[fe]).all() and np.isnan(X[~fe]).all()
    w = target_weights(d, FAST)
    uni = np.asarray(d.universe)
    g = np.abs(w).sum(axis=1)
    assert np.all(g <= 1.0 + 1e-9)
    assert (w > 0).any() and (w < 0).any()
    assert not (w[~uni] != 0).any()                # only members held
    assert not (w[:, bank] > 0).any()
    first_long = int(np.argmax((w > 0).any(axis=1)))
    s = _scores(d, FAST)
    first_score = int(np.argmax(np.isfinite(s).any(axis=1)))
    assert first_score % 63 == 0 and first_long >= first_score
    w2 = target_weights(d, {"n_estimators": 10, "top": 0.3})
    assert (w2 > 0).sum() > (w > 0).sum()
    w3 = target_weights(d, {"n_estimators": 20, "top": 0.2})
    assert not np.array_equal(w, w3)


def test_point_in_time_truncation():
    d = _market()
    w = target_weights(d, FAST)
    cut = 4000
    dt = dataclasses.replace(
        d, dates=d.dates[:cut], ret_co=d.ret_co[:cut], ret_oc=d.ret_oc[:cut], tradable=d.tradable[:cut],
        listed=d.listed[:cut], delisting=d.delisting[:cut], close=d.close[:cut],
        dollar_volume=d.dollar_volume[:cut], universe=d.universe[:cut],
        extras={k: v[:cut] for k, v in d.extras.items()},
        cash_ret=None if d.cash_ret is None else d.cash_ret[:cut])
    wt = target_weights(dt, FAST)
    assert np.allclose(w[:cut], wt, equal_nan=True)


def test_first_fit_mask():
    T, N = 400, 50
    X = np.ones((T, N, 5), dtype=np.float32)
    fe = np.zeros((T, N), dtype=bool)
    fe[:, :10] = True                               # 10 training rows per session
    y = np.zeros((T, N))
    m = _first_fit_mask(X, y, fe)
    # 3000 rows need rows 0..299 known -> t >= 305; first multiple of 63 is 315
    assert not m[314] and m[315] and m[-1]
