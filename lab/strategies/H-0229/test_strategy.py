import numpy as np
import pytest
from lab.framework.data import DataView

from strategy import target_weights, PARAMS
from strategy import strategy as S
from strategy import diagnostic as D

TRADE = ["SPY", "QQQ", "IWM", "IEF", "TLT", "AGG", "SHY"]
TWINS = [t for p in S.PAIRS for t in p]


def make_view(T=900, seed=0, drop=(), z_force=None):
    rng = np.random.default_rng(seed)
    names = TRADE + [t for t in TWINS if t not in drop]
    N = len(names)
    dates = (np.arange(T) + np.arange(T) // 5 * 2 + 13000).astype("datetime64[D]")  # increasing, gaps like weekends
    ret_co = rng.normal(0, 0.003, (T, N))
    ret_oc = rng.normal(0, 0.008, (T, N))
    close = 100 * np.cumprod(1 + ret_co + ret_oc, axis=0)
    dv = np.exp(rng.normal(18, 0.5, (T, N)))
    ones = np.ones((T, N), dtype=bool)
    return DataView(
        dates=dates,
        instruments=tuple(names),
        asset_class=tuple("us_etf" for _ in names),
        ret_co=ret_co,
        ret_oc=ret_oc,
        tradable=ones.copy(),
        listed=ones.copy(),
        delisting=np.zeros((T, N), dtype=bool),
        close=close,
        dollar_volume=dv,
        universe=None,
        extras={},
        series={},
        cash_ret=np.zeros(T),
    )


# ---------- helpers ----------

def test_rolling_sum():
    x = np.arange(6, dtype=float)
    r = S._rolling_sum(x, 3)
    assert np.all(np.isnan(r[:2]))
    assert np.allclose(r[2:], [3, 6, 9, 12])


def test_bear_lean_constant_ratio_is_zero_and_eligibility():
    T = 300
    bull = np.full((T, 2), 1e6)
    bear = np.full((T, 2), 2e6)
    bear[200, 0] = 4e6                       # spike in pair 0 on row 200
    bb = S.bear_lean(bull, bear)
    assert np.all(np.isnan(bb[:125]))        # 126-session baseline not full yet
    assert np.allclose(bb[130:199], 0.0)
    # row 200: pair0 x = log2 - mean over window (125 rows at 0, 1 at log2) ; pair1 0
    x0 = np.log(2) * (1 - 1 / 126)
    B200 = x0 / 2
    assert bb[200] == pytest.approx(np.mean([0, 0, 0, 0, B200]))
    # a fund missing 7 sessions in the window makes the pair ineligible
    bull2 = bull.copy()
    bull2[150:157, 1] = np.nan
    bear2 = np.full((T, 2), 2e6)
    bear2[160, 1] = 4e6                       # spike in the ineligible pair has no effect
    bb2 = S.bear_lean(bull2, bear2)
    assert np.allclose(bb2[160:170], 0.0)
    # 6 missing sessions keep it eligible
    bull3 = bull.copy()
    bull3[150:156, 1] = np.nan
    bb3 = S.bear_lean(bull3, bear2)
    assert bb3[164] > 0


def test_bbar_needs_three_valid_B():
    T = 200
    bull = np.full((T, 1), 1e6)
    bear = np.full((T, 1), 1e6)
    bull[150:153, 0] = np.nan                # rows 150..152 have no B (pair still eligible: 3 missing)
    bb = S.bear_lean(bull, bear)
    assert np.isfinite(bb[151])               # window 147..151: 3 valid B
    assert np.isnan(bb[152])                  # window 148..152: 2 valid B
    assert np.isfinite(bb[155])               # window 151..155: 153..155 valid


def test_market_controls():
    idx = np.cumprod(np.r_[1.0, np.full(40, 1.01)])
    c = S.market_controls(idx)
    assert np.isnan(c[4, 0]) and c[5, 0] == pytest.approx(1.01 ** 5 - 1)
    assert np.isnan(c[20, 1]) and c[21, 1] == pytest.approx(1.01 ** 21 - 1)
    assert np.all(np.isnan(c[:, 2]))          # constant returns: zero vol -> no log vol
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.01, 60)
    idx = np.cumprod(np.r_[1.0, 1 + r])
    c = S.market_controls(idx)
    assert c[30, 2] == pytest.approx(np.log(np.std(r[9:30], ddof=1)))


def test_residual_z_detects_unexplained_shock_and_min_rows():
    rng = np.random.default_rng(2)
    T = 700
    ctrl = rng.normal(0, 1, (T, 3))
    noise = rng.normal(0, 0.1, T)
    y = 0.5 + ctrl @ np.array([1.0, -2.0, 0.5]) + noise
    y[600] += 1.0
    z = S.residual_z(y, ctrl)
    assert np.all(np.isnan(z[:251]))
    assert np.isfinite(z[251])
    assert z[600] > 5
    # a shock explained by the controls is not a signal
    y2 = 0.5 + ctrl @ np.array([1.0, -2.0, 0.5]) + noise
    ctrl2 = ctrl.copy()
    ctrl2[600, 0] += 3.0
    y2[600] += 3.0
    z2 = S.residual_z(y2, ctrl2)
    assert abs(z2[600]) < 4
    # point in time: rows <= t unchanged after truncation
    zt = S.residual_z(y[:450], ctrl[:450])
    assert np.array_equal(np.isnan(zt), np.isnan(z[:450]))
    assert np.allclose(zt[np.isfinite(zt)], z[:450][np.isfinite(zt)], rtol=0, atol=0)


def test_tilt_path_rules():
    z = np.zeros(30)
    z[2] = 1.2       # bear start
    z[3] = 1.5       # same side within 4 sessions: no restart
    z[7] = 1.1       # same side 5 sessions after start: restart
    z[9] = -1.0      # bull start (boundary counts)
    z[11] = 1.0      # bear started at 7 (4 sessions ago): blocked, bull stays
    side, start, end, ev = S.tilt_path(z, 1.0)
    assert list(np.nonzero(start)[0]) == [2, 7, 9]
    assert list(ev[[2, 7, 9]]) == [1, 1, -1]
    assert np.all(side[2:7] == 1) and np.all(side[7:9] == 1)
    assert np.all(side[9:14] == -1)
    assert side[14] == 0 and end[14]
    assert side[1] == 0 and end[7]            # end of the first clock and restart coincide at 7
    # NaN z is no state
    side2, start2, _, _ = S.tilt_path(np.full(10, np.nan), 1.0)
    assert not start2.any() and not side2.any()
    # diagnostic uses the same start rule
    assert np.array_equal(D.tilt_starts(z, 1.0), ev)
    # z_entry changes the starts
    _, start3, _, _ = S.tilt_path(z, 1.3)
    assert list(np.nonzero(start3)[0]) == [3]


# ---------- full strategy on a hand-made view ----------

def test_weights_core_and_tilts():
    v = make_view()
    w = target_weights(v, PARAMS)
    T, N = w.shape
    assert (T, N) == (len(v.dates), len(v.instruments))
    rows = np.all(np.isfinite(w), axis=1)
    assert rows[0]
    assert np.all(np.isnan(w[~rows]))
    ww = w[rows]
    assert np.all(ww >= -1e-12)
    assert np.allclose(ww.sum(axis=1), 1.0)
    spy, qqq, iwm, ief = (v.col(n) for n in ("SPY", "QQQ", "IWM", "IEF"))
    others = [j for j in range(N) if j not in (spy, qqq, iwm, ief)]
    assert np.all(ww[:, others] == 0)
    t = PARAMS["tilt"]
    core = np.isclose(ww[:, spy], 0.6) & np.isclose(ww[:, ief], 0.4)
    bear = np.isclose(ww[:, spy], 0.6 + t / 3) & np.isclose(ww[:, qqq], t / 3) & np.isclose(ww[:, iwm], t / 3) & np.isclose(ww[:, ief], 0.4 - t)
    bull = np.isclose(ww[:, spy], 0.6 - t) & np.isclose(ww[:, ief], 0.4 + t) & (ww[:, qqq] == 0)
    assert np.all(core | bear | bull)
    assert bear.any() and bull.any()
    # first rows before any signal are core only
    z = S.signal_z(v)
    first = np.argmax(np.isfinite(z))
    assert np.all(np.isnan(z[:first]))
    assert first >= 125 + 251


def test_parameters_change_output():
    v = make_view()
    w0 = target_weights(v, PARAMS)
    w1 = target_weights(v, dict(PARAMS, tilt=0.4))
    w2 = target_weights(v, dict(PARAMS, z_entry=1.5))
    assert not np.array_equal(np.nan_to_num(w0, nan=-9), np.nan_to_num(w1, nan=-9))
    assert not np.array_equal(np.nan_to_num(w0, nan=-9), np.nan_to_num(w2, nan=-9))


def test_missing_pair_dropped_and_missing_price_defers():
    v = make_view(drop=("TQQQ",))
    cols = S.pair_columns(v)
    assert len(cols) == 7
    w = target_weights(v, PARAMS)
    assert np.isfinite(w[0]).all()
    # a missing SPY price on a decision row defers the decision to the next priced row
    v2 = make_view()
    w_ref = target_weights(v2, PARAMS)
    dec = np.nonzero(np.all(np.isfinite(w_ref), axis=1))[0]
    t = dec[5]
    v2.close[t, v2.col("SPY")] = np.nan
    w_new = target_weights(v2, PARAMS)
    assert np.all(np.isnan(w_new[t]))
    if t + 1 not in dec:
        assert np.isfinite(w_new[t + 1]).all()


def test_all_pairs_missing_raises():
    v = make_view(drop=tuple(TWINS))
    with pytest.raises(ValueError):
        target_weights(v, PARAMS)


def test_diagnostic_marks_equities_only():
    v = make_view()
    mask, side = D.events(v, PARAMS)
    assert mask.shape == (len(v.dates), len(v.instruments))
    eq = [v.col(n) for n in ("SPY", "QQQ", "IWM")]
    other = [j for j in range(mask.shape[1]) if j not in eq]
    assert not mask[:, other].any()
    assert mask[:, eq].any()
    assert np.all(mask[:, eq[0]] == mask[:, eq[1]])
    assert set(np.unique(side[mask])) <= {1.0, -1.0}
    _, start, _, ev = S.tilt_path(S.signal_z(v), PARAMS["z_entry"])
    assert np.array_equal(mask[:, eq[0]], start)
    assert np.array_equal(side[:, eq[0]], ev)
