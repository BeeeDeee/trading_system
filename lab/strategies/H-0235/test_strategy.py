import numpy as np
import pytest

from lab.framework.data import DataView
from strategy import PARAMS, target_weights

UNIV = ("EWZ", "ARGT", "TUR", "EIS", "RSX", "EPOL", "GREK", "EPU", "ASHR", "NORW", "EDEN", "KSA",
        "QAT", "UAE", "EGPT", "VNM", "EWG", "EWU", "EWQ", "EWC", "EWL", "EWN", "EWD", "EWP")
PEERS = ("EWG", "EWU", "EWQ", "EWC", "EWL", "EWN", "EWD", "EWP")
INSTR = UNIV + ("SPY",)
MICS = ("BVMF", "MISX", "XCSE", "XLIM", "XSHG")
T = 90


def make_view(spy_oc, flags=None, extra_mics=(), close_nan=None):
    N = len(INSTR)
    dates = np.arange(12000, 12000 + T).astype("datetime64[D]")
    ret_co = np.zeros((T, N))
    ret_oc = np.zeros((T, N))
    ret_oc[:, INSTR.index("SPY")] = spy_oc
    close = np.ones((T, N)) * 50.0
    if close_nan is not None:
        close[close_nan[0], INSTR.index(close_nan[1])] = np.nan
    series = {}
    for mic in MICS + tuple(extra_mics):
        series["exchange_holidays_row_1d." + mic + ".anchored"] = np.ones(T)
        series["exchange_holidays_row_1d." + mic + ".closed_next"] = np.zeros(T)
    for (mic, key, row), v in (flags or {}).items():
        series["exchange_holidays_row_1d." + mic + "." + key][row] = v
    return DataView(
        dates=dates, instruments=INSTR, asset_class=tuple("us_etf" for _ in INSTR),
        ret_co=ret_co, ret_oc=ret_oc, tradable=np.ones((T, N), dtype=bool),
        listed=np.ones((T, N), dtype=bool), delisting=np.zeros((T, N), dtype=bool),
        close=close, dollar_volume=np.ones((T, N)) * 1e7, universe=None,
        extras={}, series=series, cash_ret=np.zeros(T),
    )


def base_spy(big_row=70, big=0.05):
    r = np.where(np.arange(T) % 2 == 0, 0.001, -0.001).astype(float)
    r[big_row] = big
    return r


def closure(mic, start, n_closed):
    """home closed on rows start..start+n_closed-1 as seen from XNYS rows; reopens at start+n_closed."""
    f = {}
    for t in range(start, start + n_closed):
        f[(mic, "anchored", t)] = 0.0
    # closed_next(t)=1 when the next US session is still a home holiday
    for t in range(start, start + n_closed - 1):
        f[(mic, "closed_next", t)] = 1.0
    f[(mic, "closed_next", start - 1)] = 1.0
    return f


def col(name):
    return INSTR.index(name)


def test_single_event_entry_exit_on_reopen():
    dv = make_view(base_spy(), closure("BVMF", 70, 2))   # anchored 0 on 70,71; closed_next 1 on 69,70
    w = target_weights(dv, PARAMS)
    assert w.shape == (T, len(INSTR))
    assert np.allclose(w[:70], 0.0)
    for t in (70, 71):   # US up move -> short EWZ, long peers
        assert w[t, col("EWZ")] == pytest.approx(-0.5)
        for p in PEERS:
            assert w[t, col(p)] == pytest.approx(0.5 / 8)
        assert w[t, col("SPY")] == 0.0
    assert np.allclose(w[72:], 0.0)       # anchored(72)=1 -> exit at open of 73
    assert np.all(np.abs(w).sum(axis=1) <= 1.0 + 1e-12)


def test_down_move_side_and_not_closed_next():
    dv = make_view(base_spy(big=-0.05), closure("XSHG", 70, 2))
    w = target_weights(dv, PARAMS)
    assert w[70, col("ASHR")] == pytest.approx(0.5)
    assert w[70, col("EWG")] == pytest.approx(-0.5 / 8)
    # row 71: anchored 0 but closed_next 0 -> no new event; slot keeps running
    assert w[71, col("ASHR")] == pytest.approx(0.5)


def test_max_hold_and_refresh_does_not_extend():
    # long closure: anchored 0 for rows 70..76, closed_next 1 on 69..75, US move big every day
    spy = base_spy()
    spy[70:78] = 0.05
    dv = make_view(spy, closure("XSHG", 70, 7))
    w = target_weights(dv, dict(PARAMS, max_hold=2))
    a = w[:, col("ASHR")]
    assert a[70] == pytest.approx(-0.5) and a[71] == pytest.approx(-0.5)
    # max_hold 2: decision at row 72 closes the slot; the event on 72 is a new one and re-opens it
    assert a[72] == pytest.approx(-0.5)
    w5 = target_weights(dv, dict(PARAMS, max_hold=5))
    assert np.allclose(w5[70:75, col("ASHR")], -0.5)
    # closed-inside only while closed_next=1: events on 70..75; max_hold 5 -> slot 70..74, new slot 75, exit at 77 (anchored)
    assert w5[75, col("ASHR")] == pytest.approx(-0.5)
    assert w5[77, col("ASHR")] == 0.0


def test_max_hold_changes_output():
    dv = make_view(base_spy(), closure("BVMF", 70, 5))
    w1 = target_weights(dv, dict(PARAMS, max_hold=1))
    w3 = target_weights(dv, dict(PARAMS, max_hold=3))
    assert w1[70, col("EWZ")] == pytest.approx(-0.5)
    assert w1[71, col("EWZ")] == 0.0          # closed after one session held
    assert w3[72, col("EWZ")] == pytest.approx(-0.5)
    assert w3[73, col("EWZ")] == 0.0


def test_k_sigma_threshold():
    dv = make_view(base_spy(big=0.0015), closure("BVMF", 70, 2))
    # sigma ~ 0.001; 0.0015 >= 0.25 sigma but < 5 sigma
    assert target_weights(dv, dict(PARAMS, k_sigma=0.25))[70, col("EWZ")] < 0
    assert np.allclose(target_weights(dv, dict(PARAMS, k_sigma=5.0)), 0.0)


def test_two_slots_scaled():
    f = closure("BVMF", 70, 2)
    f.update(closure("XCSE", 70, 2))
    dv = make_view(base_spy(), f)
    w = target_weights(dv, PARAMS)
    assert w[70, col("EWZ")] == pytest.approx(-0.25)
    assert w[70, col("EDEN")] == pytest.approx(-0.25)
    assert w[70, col("EWU")] == pytest.approx(2 * 0.25 / 8)
    assert np.abs(w[70]).sum() == pytest.approx(1.0)


def test_missing_mic_never_marked_and_present_one_used():
    f = closure("XIST", 70, 2)
    dv = make_view(base_spy(), f, extra_mics=("XIST",))
    assert target_weights(dv, PARAMS)[70, col("TUR")] == pytest.approx(-0.5)
    dv2 = make_view(base_spy(), {})
    w2 = target_weights(dv2, PARAMS)
    assert np.allclose(w2[:, col("TUR")], 0.0)


def test_no_price_never_marked():
    dv = make_view(base_spy(), closure("BVMF", 70, 2), close_nan=(70, "EWZ"))
    assert np.allclose(target_weights(dv, PARAMS), 0.0)


def test_before_vol_window_no_event():
    dv = make_view(base_spy(big_row=30), closure("BVMF", 30, 2))
    assert np.allclose(target_weights(dv, PARAMS)[:62], 0.0)


def test_missing_required_series_raises():
    dv = make_view(base_spy(), {})
    del dv.series["exchange_holidays_row_1d.XSHG.anchored"]
    with pytest.raises(KeyError):
        target_weights(dv, PARAMS)


def test_nan_flags_never_mark():
    f = closure("BVMF", 70, 2)
    dv = make_view(base_spy(), f)
    dv.series["exchange_holidays_row_1d.BVMF.anchored"][70] = np.nan
    assert np.allclose(target_weights(dv, PARAMS), 0.0)
