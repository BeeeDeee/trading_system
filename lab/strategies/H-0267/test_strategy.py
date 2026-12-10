import math

import numpy as np
import pytest

from strategy import target_weights, PARAMS
from strategy import (
    cap_stale, rolling_std_valid, rolling_beta, signal, book, leg_returns, HOLD, WARMUP,
)

NAN = float("nan")


def test_params_match_card():
    assert PARAMS == {"move_window": 10, "z_threshold": 0.75}


def test_cap_stale_limits_forward_fill_to_five_sessions():
    x = np.array([NAN, 1, 1, 1, 1, 1, 1, 1, 2, 2], dtype=float)
    out = cap_stale(x, 5)
    exp = np.array([NAN, 1, 1, 1, 1, 1, 1, NAN, 2, 2])
    assert np.array_equal(np.isnan(out), np.isnan(exp))
    assert np.allclose(out[~np.isnan(out)], exp[~np.isnan(exp)])


def test_rolling_std_matches_reference_and_min_count():
    rng = np.random.default_rng(1)
    x = rng.normal(size=60)
    x[[3, 10, 11, 40]] = np.nan
    out = rolling_std_valid(x, 20, 15)
    for t in range(60):
        w = x[max(0, t - 19): t + 1]
        w = w[np.isfinite(w)]
        if len(w) >= 15:
            assert out[t] == pytest.approx(np.std(w, ddof=1), rel=1e-9)
        else:
            assert np.isnan(out[t])


def test_rolling_beta_recovers_slope():
    rng = np.random.default_rng(2)
    x = rng.normal(size=300) * 0.01
    y = 0.002 + 1.3 * x
    y[5] = np.nan
    b = rolling_beta(y, x, 250, 120)
    assert np.all(np.isnan(b[:120]))          # fewer than 120 joint observations
    assert b[200] == pytest.approx(1.3, rel=1e-6)
    assert b[299] == pytest.approx(1.3, rel=1e-6)


def _yield_path(T=420, jump_at=400, step=0.06):
    t = np.arange(T)
    y = 2.0 + 0.01 * (-1.0) ** t
    y[jump_at:] += step * (np.arange(T - jump_at) + 1)
    return y


def _calm_vix(T=420):
    return 30.0 - 0.01 * np.arange(T)        # slowly falling: gate always holds, never stale


def _reference_z(y, W, t):
    dy = np.diff(y)                       # dy[k] is the change into row k+1
    win = dy[t - 250: t]                  # the 250 changes ending at row t
    s = np.std(win, ddof=1) * math.sqrt(W)
    return (y[t] - y[t - W]) / s


def test_signal_matches_reference_and_respects_gate_and_warmup():
    y = _yield_path()
    v = _calm_vix()
    active, d, z = signal(y, v, 10, 0.75)
    for t in (300, 399, 400, 405, 419):
        assert z[t] == pytest.approx(_reference_z(y, 10, t), rel=1e-9, abs=1e-12)
    assert not active[:400].any()          # calm alternating path: dY = 0 on even W
    assert active[400:].all() and (d[400:] == 1).all()
    # rising VIX blocks the signal
    v2 = v.copy()
    v2[395:] += 10.0
    a2, _, _ = signal(y, v2, 10, 0.75)
    assert not a2[400:405].any()          # v_t > v_{t-10}
    assert a2[405:].all()                 # VIX falling again over the window
    # yields falling -> side -1
    a3, d3, _ = signal(4.0 - y, v, 10, 0.75)
    assert a3[400:].all() and (d3[400:] == -1).all()
    # warm-up: a move before row 250 never fires
    y4 = _yield_path(T=300, jump_at=240)
    a4, _, _ = signal(y4, _calm_vix(300), 10, 0.75)
    assert not a4[:WARMUP].any()
    # a VIX value carried more than 5 sessions is unusable -> gate fails
    a5, _, _ = signal(y, np.full(len(y), 20.0), 10, 0.75)
    assert not a5.any()


def test_params_change_signal():
    y = _yield_path(step=0.004)
    v = _calm_vix()
    a_lo, _, _ = signal(y, v, 10, 0.5)
    a_hi, _, _ = signal(y, v, 10, 1.0)
    assert a_lo.sum() > a_hi.sum()
    a_w5, _, _ = signal(y, v, 5, 0.5)
    assert not np.array_equal(a_lo, a_w5)


def _market(T=420, vcit_from=0, n_tsy=4):
    rng = np.random.default_rng(3)
    x = rng.normal(size=T) * 0.003
    ret = np.tile(x[:, None], (1, 6))     # cols: LQD, VCIT, IEF, IEI, TLH, SHY; credit beta = 1
    priced = np.ones((T, 6), dtype=bool)
    priced[:vcit_from, 1] = False
    if n_tsy < 4:
        priced[:, 2 + n_tsy:] = False
    return ret, priced


BASE = np.array([0.25, 0.25, -0.125, -0.125, -0.125, -0.125])


def test_single_cohort_weights_and_holding():
    y = _yield_path(T=420, jump_at=400)
    v = _calm_vix()
    v[401:] = 80.0 + np.arange(19)          # VIX keeps rising: only row 400 is active
    ret, priced = _market()
    w = book(y, v, priced, ret, [0, 1], [2, 3, 4, 5], 10, 0.75)
    a, _, _ = signal(y, v, 10, 0.75)
    assert a[400] and a.sum() == 1
    # beta = 1: credit 0.5 split in 2, Treasuries -0.5 split in 4, each /5
    for t in range(400, 400 + HOLD):
        assert np.allclose(w[t], BASE / HOLD)
    assert np.allclose(w[:400], 0.0)
    assert np.allclose(w[400 + HOLD:], 0.0)


def test_overlapping_cohorts_sum_and_gross():
    y = _yield_path()
    v = _calm_vix()
    ret, priced = _market()
    w = book(y, v, priced, ret, [0, 1], [2, 3, 4, 5], 10, 0.75)
    assert np.allclose(w[404], BASE)                   # 5 cohorts open
    assert np.allclose(w[402], BASE * 3 / 5)
    assert np.all(np.abs(w).sum(axis=1) <= 1 + 1e-12)


def test_late_vcit_and_missing_treasuries():
    y = _yield_path()
    v = _calm_vix()
    ret, priced = _market(vcit_from=1000)
    w = book(y, v, priced, ret, [0, 1], [2, 3, 4, 5], 10, 0.75)
    assert np.allclose(w[404, :2], [0.5, 0.0])        # C = LQD alone before VCIT lists
    ret, priced = _market(n_tsy=2)
    w = book(y, v, priced, ret, [0, 1], [2, 3, 4, 5], 10, 0.75)
    assert np.allclose(w, 0.0)                         # fewer than 3 Treasury ETFs: no cohort


def test_beta_clip_and_hedge_ratio():
    T = 420
    rng = np.random.default_rng(4)
    x = rng.normal(size=T) * 0.003
    ret = np.tile(x[:, None], (1, 6))
    ret[:, :2] *= 3.0                                  # credit beta 3 -> clipped to 1.5
    priced = np.ones((T, 6), dtype=bool)
    y = _yield_path()
    w = book(y, _calm_vix(T), priced, ret, [0, 1], [2, 3, 4, 5], 10, 0.75)
    assert w[404, :2].sum() == pytest.approx(1 / 2.5)
    assert w[404, 2:].sum() == pytest.approx(-1.5 / 2.5)
    rc = leg_returns(ret, priced, [0, 1], 1)
    assert rc[1] == pytest.approx(3 * x[1])


def test_target_weights_on_synthetic_market_fails_loudly_without_series():
    from lab.framework.data import synthetic
    data = synthetic()
    with pytest.raises(Exception):
        target_weights(data, PARAMS)
