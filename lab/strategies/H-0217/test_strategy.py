import numpy as np
import pytest

from lab.framework.data import DataView
from strategy import target_weights, PARAMS

NAMES = ("MUB", "TFI", "SHM", "IEI", "IEF", "TLH", "SHY")
T = 520
SHOCK = 400


def make_view(ief_ret, listed=None, tradable=None):
    N = len(NAMES)
    dates = np.arange(13150, 13150 + T).astype("datetime64[D]")
    ret_co = np.zeros((T, N))
    ret_oc = np.zeros((T, N))
    j = NAMES.index("IEF")
    ret_oc[:, j] = ief_ret
    ret_oc[0, :] = 0.0
    if listed is None:
        listed = np.ones((T, N), dtype=bool)
    if tradable is None:
        tradable = listed.copy()
    idx = np.cumprod(1.0 + ret_oc, axis=0) * 50.0
    close = np.where(listed, idx, np.nan)
    return DataView(
        dates=dates,
        instruments=NAMES,
        asset_class=tuple("us_etf" for _ in NAMES),
        ret_co=ret_co,
        ret_oc=ret_oc,
        tradable=tradable,
        listed=listed,
        delisting=np.zeros((T, N), dtype=bool),
        close=close,
        dollar_volume=np.where(listed, 1e8, np.nan),
        universe=None,
        extras={},
        series={},
        cash_ret=np.zeros(T),
    )


def alt_returns(shock_row=SHOCK, shock=-0.02):
    r = np.where(np.arange(T) % 2 == 0, 0.003, -0.003)
    if shock_row is not None:
        r[shock_row] = shock
    return r


def on_rows(W):
    return np.flatnonzero(np.abs(W).sum(axis=1) > 0)


def test_shock_turns_book_on_for_five_sessions_after_last_condition_day():
    W = target_weights(make_view(alt_returns()), PARAMS)
    # C holds on rows 400..404 (window contains the shock), book ON through 404 + 4 = 408
    assert list(on_rows(W)) == list(range(SHOCK, SHOCK + 9))
    row = W[SHOCK + 3]
    for m in ("MUB", "TFI", "SHM"):
        assert row[NAMES.index(m)] == pytest.approx(-0.5 / 3)
    assert row[NAMES.index("IEI")] == pytest.approx(0.25)
    assert row[NAMES.index("IEF")] == pytest.approx(0.25)
    assert row[NAMES.index("TLH")] == 0.0 and row[NAMES.index("SHY")] == 0.0
    assert np.all(np.abs(W).sum(axis=1) <= 1.0 + 1e-12)
    assert np.allclose(W.sum(axis=1), 0.0)


def test_no_shock_no_position():
    W = target_weights(make_view(alt_returns(shock_row=None)), PARAMS)
    assert np.all(W == 0.0)


def test_positive_shock_does_nothing():
    W = target_weights(make_view(alt_returns(shock=0.02)), PARAMS)
    assert np.all(W == 0.0)


def test_window_param_changes_duration():
    W = target_weights(make_view(alt_returns()), {"loss_threshold_z": 1.0, "signal_window_days": 3})
    assert list(on_rows(W)) == list(range(SHOCK, SHOCK + 7))


def test_threshold_param():
    W = target_weights(make_view(alt_returns()), {"loss_threshold_z": 6.0, "signal_window_days": 5})
    assert np.all(W == 0.0)


def test_min_200_returns_for_sigma():
    # shock at 210: sigma window ends at 205 and holds 205 valid returns -> signal
    W = target_weights(make_view(alt_returns(shock_row=210)), PARAMS)
    assert on_rows(W)[0] == 210
    # shock at 150: only 145 valid returns -> no signal
    W = target_weights(make_view(alt_returns(shock_row=150)), PARAMS)
    assert np.all(W == 0.0)


def test_late_listing_muni_excluded():
    listed = np.ones((T, len(NAMES)), dtype=bool)
    shm = NAMES.index("SHM")
    listed[: SHOCK + 4, shm] = False
    W = target_weights(make_view(alt_returns(), listed=listed), PARAMS)
    assert W[SHOCK + 2, shm] == 0.0
    assert W[SHOCK + 2, NAMES.index("MUB")] == pytest.approx(-0.25)
    assert W[SHOCK + 5, shm] == pytest.approx(-0.5 / 3)


def test_hedge_not_tradable_turns_book_off():
    listed = np.ones((T, len(NAMES)), dtype=bool)
    tradable = listed.copy()
    tradable[SHOCK + 2, NAMES.index("IEI")] = False
    W = target_weights(make_view(alt_returns(), listed=listed, tradable=tradable), PARAMS)
    assert np.all(W[SHOCK + 2] == 0.0)
    assert np.abs(W[SHOCK + 3]).sum() == pytest.approx(1.0)


def test_no_muni_available_book_off():
    listed = np.ones((T, len(NAMES)), dtype=bool)
    for m in ("MUB", "TFI", "SHM"):
        listed[:, NAMES.index(m)] = False
    W = target_weights(make_view(alt_returns(), listed=listed), PARAMS)
    assert np.all(W == 0.0)


def test_point_in_time_truncation():
    r = np.random.default_rng(1).normal(0, 0.004, T)
    W_full = target_weights(make_view(r), PARAMS)
    r2 = r.copy()
    r2[300:] = np.random.default_rng(2).normal(0, 0.01, T - 300)
    W_pert = target_weights(make_view(r2), PARAMS)
    assert np.array_equal(W_full[:300], W_pert[:300])

