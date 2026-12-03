import numpy as np
import pytest

from lab.framework.data import DataView
from strategy import target_weights, PARAMS
from strategy import strategy as S
from strategy import diagnostic as D

NAMES = ("DBC", "DBB", "DBA", "DBO", "SPY", "EFA", "IEF", "SHY")
FX_KEYS = ("DEXUSAL", "DEXCAUS", "DEXUSNZ", "DEXNOUS", "DEXUSEU", "DEXJPUS", "DEXUSUK", "DEXSZUS")


def _day(year, month, day):
    first = np.array((year - 1970) * 12 + month - 1).astype("datetime64[M]").astype("datetime64[D]")
    return (first.astype(np.int64) + (day - 1)).astype("datetime64[D]")


def _weekdays(start, n):
    return np.busday_offset(start, np.arange(n), roll="forward")


def _view(T=1100, seed=1, fx=None, listed=None, start=None):
    rng = np.random.default_rng(seed)
    N = len(NAMES)
    dates = _weekdays(start if start is not None else _day(2010, 1, 4), T)
    ret_co = rng.normal(0, 0.004, (T, N))
    ret_oc = rng.normal(0, 0.01, (T, N))
    if listed is None:
        listed = np.ones((T, N), dtype=bool)
    ret_co = np.where(listed, ret_co, 0.0)
    ret_oc = np.where(listed, ret_oc, 0.0)
    close = np.where(listed, 100.0 * np.cumprod((1 + ret_co) * (1 + ret_oc), axis=0), np.nan)
    if fx is None:
        fx = {k: np.exp(np.cumsum(rng.normal(0, 0.005, T))) for k in FX_KEYS}
    series = {"fred_macro." + k: np.asarray(v, dtype=np.float64) for k, v in fx.items()}
    return DataView(
        dates=dates,
        instruments=NAMES,
        asset_class=tuple("us_etf" for _ in NAMES),
        ret_co=ret_co,
        ret_oc=ret_oc,
        tradable=listed.copy(),
        listed=listed.copy(),
        delisting=np.zeros((T, N), dtype=bool),
        close=close,
        dollar_volume=np.where(listed, 1e7, np.nan),
        universe=None,
        extras={},
        series=series,
        cash_ret=np.zeros(T),
    )


# ---------------------------------------------------------------- calendar
def test_month_end_plain_and_holidays():
    # Jan 2020: last weekday Fri 31
    d = _weekdays(_day(2020, 1, 27), 6)  # Mon 27 .. Mon Feb 3
    me = S.month_end_days(d)
    assert list(me) == [False, False, False, False, True, False]
    # March 2024: Good Friday 29th -> Thursday 28th is the last session
    d = np.array([_day(2024, 3, 27), _day(2024, 3, 28), _day(2024, 4, 1)])
    assert list(S.month_end_days(d)) == [False, True, False]
    # May 2021: Memorial Day Mon 31st -> Fri 28th is the last session
    d = np.array([_day(2021, 5, 27), _day(2021, 5, 28), _day(2021, 6, 1)])
    assert list(S.month_end_days(d)) == [False, True, False]
    # May 2022: Memorial Day 30th, Tue 31st is the last session (30th is not a row)
    d = np.array([_day(2022, 5, 27), _day(2022, 5, 31)])
    assert list(S.month_end_days(d)) == [False, True]


# ---------------------------------------------------------------- FX inputs
def test_carry_forward_limit():
    x = np.array([np.nan, 1.0, 1.1, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 1.2, 1.2])
    lvl = S._log_usd_per_unit(x, True)
    assert np.isnan(lvl[0])
    assert lvl[2] == pytest.approx(np.log(1.1))
    # carried over 5 missing sessions (rows 3..7), invalid on the 6th (row 8)
    assert np.all(np.isfinite(lvl[3:8])) and lvl[7] == pytest.approx(np.log(1.1))
    assert np.isnan(lvl[8])
    assert lvl[9] == pytest.approx(np.log(1.2))
    # a loader that already carries values forward: 6 identical values in a row = gap
    y = np.array([1.0, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1])
    ly = S._log_usd_per_unit(y, False)
    assert ly[6] == pytest.approx(-np.log(1.1))
    assert np.isnan(ly[7])


def test_fx_factor_by_hand():
    T = 4
    one = np.ones(T)
    fx = {k: one.copy() for k in FX_KEYS}
    fx["DEXUSAL"] = np.array([1.0, 1.0, np.e ** 0.04, np.e ** 0.04])     # AUD +4% at row 2
    fx["DEXJPUS"] = np.array([1.0, 1.0, 1.0, np.e ** 0.08])              # JPY per USD up 8% = JPY -8% at row 3
    v = _view(T=T, fx=fx)
    f = S.fx_factor(v)
    assert np.isnan(f[0])
    assert f[1] == pytest.approx(0.0)
    assert f[2] == pytest.approx(0.04 / 4)
    assert f[3] == pytest.approx(0.0 - (-0.08 / 4))


def test_missing_fred_series_raises():
    v = _view(T=300, seed=2)
    v.series.pop("fred_macro.DEXNOUS")
    with pytest.raises(KeyError):
        target_weights(v, PARAMS)


def test_nonpositive_fixing_is_missing():
    x = np.array([1.0, 1.1, -0.5, 1.2])
    lvl = S._log_usd_per_unit(x, True)
    assert lvl[2] == pytest.approx(np.log(1.1))   # not a fixing: last level carried forward
    assert lvl[3] == pytest.approx(np.log(1.2))


def test_etf_returns_are_lagged_one_row():
    v = _view(T=10)
    R = S.etf_returns(v, [v.col("DBC")])
    exp = np.log1p(v.ret_co[:, 0]) + np.log1p(v.ret_oc[:, 0])
    assert np.isnan(R[0, 0])
    assert np.allclose(R[1:, 0], exp[:-1])


# ---------------------------------------------------------------- score vs a direct computation
def _reference_z(v, t, L):
    F = S.fx_factor(v)
    out = []
    for name in S.TRADED:
        c = v.col(name)
        r = np.log1p(v.ret_co[:, c]) + np.log1p(v.ret_oc[:, c])
        R = np.concatenate([[np.nan], r[:-1]])
        lo = max(0, t - 503)
        y, x = F[lo:t + 1], R[lo:t + 1]
        ok = np.isfinite(y) & np.isfinite(x)
        if ok.sum() < 252:
            out.append(np.nan)
            continue
        A = np.column_stack([np.ones(ok.sum()), x[ok]])
        coef, *_ = np.linalg.lstsq(A, y[ok], rcond=None)
        res = y[ok] - A @ coef
        s = np.sqrt(res @ res / (ok.sum() - 2))
        Ssum = np.sum(F[t - L + 1:t + 1] - coef[1] * R[t - L + 1:t + 1])
        out.append(Ssum / (s * np.sqrt(L)))
    return np.array(out)


def test_scores_match_reference_and_min_obs():
    v = _view(T=700, seed=3)
    rows = np.array([200, 251, 252, 600, 699])
    z = S.scores(v, PARAMS, rows)
    # F and R are both valid from row 1, so row t has t valid pairs in its window (t < 504)
    assert np.all(np.isnan(z[0]))        # 200 pairs < 252
    assert np.all(np.isnan(z[1]))        # 251 pairs < 252
    assert np.all(np.isfinite(z[2]))     # 252 pairs: first score
    for a, t in enumerate(rows[2:], start=2):
        assert np.allclose(z[a], _reference_z(v, t, PARAMS["lookback_days"]))
    z42 = S.scores(v, {"lookback_days": 42, "z_entry": 0.5}, rows)
    assert not np.allclose(z42[2], z[2])


# ---------------------------------------------------------------- book
def test_book_cohorts_and_gross(monkeypatch):
    v = _view(T=300, seed=5)
    rows = np.flatnonzero(S.month_end_days(v.dates))
    K = len(rows)
    zfake = np.zeros((K, 4))
    zfake[0] = [1.0, -1.0, 0.1, np.nan]
    zfake[1] = [1.0, 1.0, -0.6, 0.6]
    zfake[2] = [0.2, -2.0, -0.6, 0.6]
    # later decisions: no signal
    monkeypatch.setattr(S, "scores", lambda data, params, r: zfake)
    w = target_weights(v, PARAMS)
    dbc, dbb, dba, dbo = (v.col(n) for n in S.TRADED)
    peers = [v.col(n) for n in S.PEERS]
    # non-decision rows are NaN, decision rows are numbers
    nondec = np.setdiff1d(np.arange(len(v.dates)), rows)
    assert np.all(np.isnan(w[nondec]))
    assert np.all(np.isfinite(w[rows]))
    assert np.all(w[rows][:, peers] == 0)
    r0, r1, r2, r3, r4, r5 = rows[:6]
    assert np.allclose(w[r0, [dbc, dbb, dba, dbo]], np.array([1, -1, 0, 0]) / 12)
    assert np.allclose(w[r1, [dbc, dbb, dba, dbo]], np.array([2, 0, -1, 1]) / 12)
    assert np.allclose(w[r2, [dbc, dbb, dba, dbo]], np.array([2, -1, -2, 2]) / 12)
    # cohort 0 closes at the third following decision
    assert np.allclose(w[r3, [dbc, dbb, dba, dbo]], np.array([1, 0, -2, 2]) / 12)
    assert np.allclose(w[r4, [dbc, dbb, dba, dbo]], np.array([0, -1, -1, 1]) / 12)
    assert np.allclose(w[r5], 0)
    # z_entry changes the book
    w2 = target_weights(v, {"lookback_days": 63, "z_entry": 0.05})
    assert np.allclose(w2[r0, [dbc, dbb, dba, dbo]], np.array([1, -1, 1, 0]) / 12)


def test_full_gross_is_at_most_one(monkeypatch):
    v = _view(T=300, seed=6)
    rows = np.flatnonzero(S.month_end_days(v.dates))
    monkeypatch.setattr(S, "scores", lambda data, params, r: np.full((len(r), 4), 3.0))
    w = target_weights(v, PARAMS)
    gross = np.nansum(np.abs(w), axis=1)
    assert gross.max() <= 1.0
    assert gross[rows[2]] == 1.0


def test_unlisted_etf_gets_no_weight(monkeypatch):
    T = 300
    listed = np.ones((T, len(NAMES)), dtype=bool)
    listed[:150, 1] = False   # DBB lists late
    v = _view(T=T, seed=7, listed=listed)
    rows = np.flatnonzero(S.month_end_days(v.dates))
    monkeypatch.setattr(S, "scores", lambda data, params, r: np.full((len(r), 4), 1.0))
    w = target_weights(v, PARAMS)
    dbb = v.col("DBB")
    for t in rows:
        if t < 150:
            assert w[t, dbb] == 0
        else:
            assert w[t, dbb] > 0


def test_end_to_end_deterministic_and_point_in_time():
    v = _view(T=1100, seed=9)
    w = target_weights(v, PARAMS)
    w_again = target_weights(v, PARAMS)
    assert np.array_equal(np.nan_to_num(w, nan=9.0), np.nan_to_num(w_again, nan=9.0))
    rows = np.flatnonzero(S.month_end_days(v.dates))
    gross = np.abs(w[rows]).sum(axis=1)
    assert gross.max() <= 1.0
    # early decisions (fewer than 252 pairs) are flat
    assert np.all(w[rows[rows < 250]] == 0)
    # some positions later
    assert np.any(w[rows] != 0)
    # truncation: weights up to a cut do not change
    cut = 800
    vt = _view(T=1100, seed=9)
    vt.ret_co[cut + 1:] = 0.05
    vt.ret_oc[cut + 1:] = -0.03
    for k in vt.series:
        vt.series[k][cut + 1:] = 7.0
    wt = target_weights(vt, PARAMS)
    assert np.array_equal(np.nan_to_num(w[:cut + 1], nan=9.0), np.nan_to_num(wt[:cut + 1], nan=9.0))


def test_diagnostic_matches_strategy_book():
    v = _view(T=1100, seed=11)
    mask, side = D.events(v, PARAMS)
    rows = np.flatnonzero(S.month_end_days(v.dates))
    z = S.scores(v, PARAMS, rows)
    peers = [v.col(n) for n in S.PEERS]
    assert not mask[:, peers].any()
    for a, t in enumerate(rows):
        for j, n in enumerate(S.TRADED):
            c = v.col(n)
            hit = np.isfinite(z[a, j]) and abs(z[a, j]) >= PARAMS["z_entry"]
            assert mask[t, c] == hit
            if hit:
                assert side[t, c] == np.sign(z[a, j])
    nondec = np.setdiff1d(np.arange(len(v.dates)), rows)
    assert not mask[nondec].any()
