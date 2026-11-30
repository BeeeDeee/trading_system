import numpy as np
import pytest

from lab.framework.data import DataView
from strategy import target_weights, PARAMS
from strategy import (_ffill_limited, _lagged_sum, book_side, states, residual_z,
                      signal_inputs, OIL_KEY)

NAMES = ("TIP", "IEF", "IEI", "SHY")


def make_view(T=400, seed=0, tip_shock=None, oil=None, tradable=None):
    rng = np.random.default_rng(seed)
    N = len(NAMES)
    dates = np.arange(T).astype("datetime64[D]") + np.timedelta64(13000, "D")
    ret_co = rng.normal(0, 0.001, (T, N))
    ret_oc = rng.normal(0, 0.002, (T, N))
    if tip_shock is not None:
        row, size = tip_shock
        ret_oc[row, 0] = size
    if oil is None:
        oil = 60.0 * np.exp(np.cumsum(rng.normal(0, 0.02, T)))
    if tradable is None:
        tradable = np.ones((T, N), dtype=bool)
    return DataView(
        dates=dates, instruments=NAMES, asset_class=("us_etf",) * N,
        ret_co=ret_co, ret_oc=ret_oc, tradable=tradable,
        listed=np.ones((T, N), dtype=bool), delisting=np.zeros((T, N), dtype=bool),
        close=np.full((T, N), 100.0), dollar_volume=np.full((T, N), 1e8),
        universe=None, extras={}, series={OIL_KEY: np.asarray(oil, dtype=float)},
        cash_ret=np.zeros(T),
    )


def test_ffill_limited_up_to_three():
    x = np.array([np.nan, 1.0, np.nan, np.nan, np.nan, np.nan, 2.0])
    out = _ffill_limited(x, 3)
    assert np.isnan(out[0])
    assert out[1:5].tolist() == [1.0, 1.0, 1.0, 1.0]
    assert np.isnan(out[5])
    assert out[6] == 2.0


def test_lagged_sum_uses_rows_before_t():
    a = np.arange(10, dtype=float)
    out = _lagged_sum(a, 5)
    assert np.all(np.isnan(out[:5]))
    assert out[5] == 0 + 1 + 2 + 3 + 4
    assert out[9] == 4 + 5 + 6 + 7 + 8


def test_states_inclusive_threshold():
    z = np.array([np.nan, -1.5, -1.49, 0.0, 1.49, 1.5, 3.0])
    assert states(z, 1.5).tolist() == [0, 1, 0, 0, 0, -1, -1]


def test_book_side_hold_and_flip():
    s = np.array([0, 1, 0, 0, 0, 0, 0, -1, 0, 1, 0], dtype=float)
    assert book_side(s, 3).tolist() == [0, 1, 1, 1, 0, 0, 0, -1, -1, 1, 1]
    assert book_side(s, 1).tolist() == s.tolist()


def test_residual_z_exact_fit_plus_outlier():
    rng = np.random.default_rng(1)
    n = 300
    x1 = rng.normal(0, 0.05, n)
    x2 = rng.normal(0, 0.01, n)
    y = 0.001 + 0.02 * x1 - 0.3 * x2 + rng.normal(0, 0.002, n)
    y[-1] -= 0.02
    z = residual_z(y, x1, x2)
    assert np.all(np.isnan(z[:199]))        # fewer than 200 observations
    assert np.isfinite(z[199])
    assert z[-1] < -3


def test_residual_z_needs_200_valid_in_window():
    rng = np.random.default_rng(2)
    n = 400
    x1, x2, y = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
    x1[100:160] = np.nan                     # 60 invalid rows
    z = residual_z(y, x1, x2)
    assert np.isnan(z[99])                   # rows 0..99: only 100 obs
    assert np.isnan(z[150])                  # row itself invalid
    assert np.isnan(z[299])                  # window 48..299: 252 - 60 = 192 < 200
    assert np.isnan(z[358])                  # window 107..358: 252 - 53 = 199 < 200
    assert np.isfinite(z[359])               # window 108..359: 252 - 52 = 200


def test_signal_inputs_window_alignment():
    v = make_view(T=50, seed=3)
    y, x1, x2 = signal_inputs(v)
    lr = np.log1p((1 + v.ret_co) * (1 + v.ret_oc) - 1)
    b = lr[:, 1:].mean(axis=1)
    t = 20
    assert y[t] == pytest.approx(lr[t - 5:t, 0].sum() - b[t - 5:t].sum())
    assert x2[t] == pytest.approx(b[t - 5:t].sum())
    oil = v.series[OIL_KEY]
    assert x1[t] == pytest.approx(np.log(oil[t]) - np.log(oil[t - 5]))


def test_oil_floor_and_stale_oil():
    T = 60
    oil = np.full(T, 50.0)
    oil[30] = -5.0                            # negative print floored at 10
    oil[40:45] = np.nan                       # 5 missing rows
    v = make_view(T=T, oil=oil)
    _, x1, _ = signal_inputs(v)
    assert x1[30] == pytest.approx(np.log(10.0) - np.log(50.0))
    assert np.isfinite(x1[42])                # carried 3 rows
    assert np.isnan(x1[43]) and np.isnan(x1[44])
    assert np.isnan(x1[48])                   # 5 rows earlier is stale
    assert np.isfinite(x1[50])


def test_weights_flat_before_warmup_and_book_shape():
    v = make_view(T=400, seed=4, tip_shock=(350, -0.03))
    w = target_weights(v, PARAMS)
    assert w.shape == (400, 4)
    assert np.all(w[:204] == 0)               # needs 200 obs; first obs at row 5 -> row 204
    gross = np.abs(w).sum(axis=1)
    assert np.all(gross <= 1.0 + 1e-12)
    on = gross > 0
    assert on.any()
    assert np.allclose(np.abs(w[on, 0]), 0.5)
    assert np.allclose(w[on, 1:], -w[on, 0:1] / 3.0)
    assert np.allclose(w.sum(axis=1), 0.0)
    # TIP cheapened sharply in session 350 -> long TIP from the decision after 351
    assert w[351, 0] == pytest.approx(0.5)
    assert w[351, 1] == pytest.approx(-0.5 / 3)


def test_shock_on_row_t_not_used_before_t_plus_1():
    v = make_view(T=400, seed=4, tip_shock=(350, -0.03))
    y, _, _ = signal_inputs(v)
    v0 = make_view(T=400, seed=4)
    y0, _, _ = signal_inputs(v0)
    assert np.allclose(y[:351], y0[:351], equal_nan=True)
    assert not np.isclose(y[351], y0[351])


def test_not_tradable_keeps_previous_weights():
    trad = np.ones((400, 4), dtype=bool)
    trad[360, 2] = False
    v = make_view(T=400, seed=4, tip_shock=(350, -0.03), tradable=trad)
    w = target_weights(v, PARAMS)
    assert np.all(np.isnan(w[360]))
    assert np.all(np.isfinite(w[359])) and np.all(np.isfinite(w[361]))


def test_truncation_point_in_time():
    v = make_view(T=400, seed=5, tip_shock=(330, 0.03))
    w = target_weights(v, PARAMS)
    cut = 340
    vt = make_view(T=400, seed=5, tip_shock=(330, 0.03))
    vt = DataView(
        dates=vt.dates[:cut], instruments=vt.instruments, asset_class=vt.asset_class,
        ret_co=vt.ret_co[:cut], ret_oc=vt.ret_oc[:cut], tradable=vt.tradable[:cut],
        listed=vt.listed[:cut], delisting=vt.delisting[:cut], close=vt.close[:cut],
        dollar_volume=vt.dollar_volume[:cut], universe=None, extras={},
        series={OIL_KEY: vt.series[OIL_KEY][:cut]}, cash_ret=vt.cash_ret[:cut])
    wt = target_weights(vt, PARAMS)
    assert np.array_equal(w[:cut], wt, equal_nan=True)


def test_params_change_output():
    v = make_view(T=600, seed=6, tip_shock=(450, -0.03))
    base = target_weights(v, PARAMS)
    w_h = target_weights(v, dict(PARAMS, hold_days=10))
    w_z = target_weights(v, dict(PARAMS, z_threshold=1.0))
    assert not np.array_equal(base, w_h, equal_nan=True)
    assert not np.array_equal(base, w_z, equal_nan=True)
    # longer hold keeps the position at least as many rows
    assert (np.abs(w_h).sum(axis=1) > 0).sum() >= (np.abs(base).sum(axis=1) > 0).sum()


def test_missing_inputs_raise():
    v = make_view(T=50)
    v.series.clear()
    with pytest.raises(KeyError):
        target_weights(v, PARAMS)


def test_hold_one_equals_state_rows():
    # with hold_days = 1 the book is on exactly where |z| >= threshold (the diagnostic's event rows)
    v = make_view(T=400, seed=4, tip_shock=(350, -0.03))
    y, x1, x2 = signal_inputs(v)
    s = states(residual_z(y, x1, x2), PARAMS["z_threshold"])
    w = target_weights(v, dict(PARAMS, hold_days=1))
    assert np.array_equal(np.sign(w[:, 0]), s)
    assert s[351] == 1.0
