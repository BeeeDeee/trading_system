import numpy as np
import pytest
from lab.framework.data import DataView

from strategy import target_weights, PARAMS

NAMES = ("IEI", "IEF", "TLT", "BIL", "SHV", "SHY")
T = 600
EV = 560          # event row; record_date on row t is 10000 + t (one record per row)
RD0 = 10000


def make_view(amt=None, nes=None, close=None, listed=None, rd=None, cum=None):
    N = len(NAMES)
    if amt is None:
        amt = np.ones(T)
    if nes is None:
        nes = np.full(T, 20.0)
        nes[EV] = 5.0
    if rd is None:
        rd = RD0 + np.arange(T, dtype=float)
    if cum is None:
        cum = np.cumsum(amt)
    if close is None:
        close = np.full((T, N), 100.0)
    if listed is None:
        listed = np.ones((T, N), dtype=bool)
    dates = np.arange(12000, 12000 + T).astype("datetime64[D]")
    return DataView(
        dates=dates,
        instruments=NAMES,
        asset_class=tuple("us_etf" for _ in NAMES),
        ret_co=np.zeros((T, N)),
        ret_oc=np.zeros((T, N)),
        tradable=listed.copy(),
        listed=listed,
        delisting=np.zeros((T, N), dtype=bool),
        close=close,
        dollar_volume=np.full((T, N), 1e8),
        universe=None,
        extras={},
        series={
            "dts_withheld_taxes_1d.record_date": rd,
            "dts_withheld_taxes_1d.withheld_cum": cum,
            "dts_withheld_taxes_1d.withheld": amt.astype(float),
            "macro_release_calendar_1d.next_empsit_sessions": nes,
        },
        cash_ret=np.zeros(T),
    )


def bonds(w):
    return w[:, :3]


def check_book(w, val, t=EV, cols=(0, 1, 2)):
    for c in range(6):
        exp = val if c in cols else 0.0
        assert np.allclose(w[t:t + 5, c], exp)
        assert np.allclose(w[t + 5:, c], 0.0)
        assert np.allclose(w[:t, c], 0.0)


def test_accelerating_withholding_shorts_bonds():
    amt = np.ones(T)
    amt[EV - 27:EV + 1] = 2.0     # recent 28 days doubled
    w = target_weights(make_view(amt=amt), PARAMS)
    check_book(w, -1 / 3)
    assert np.all(np.abs(w).sum(axis=1) <= 1 + 1e-12)


def test_decelerating_withholding_longs_bonds():
    amt = np.ones(T)
    amt[EV - 27:EV + 1] = 0.5
    w = target_weights(make_view(amt=amt), PARAMS)
    check_book(w, 1 / 3)


def test_zero_accel_no_trade():
    w = target_weights(make_view(), PARAMS)
    assert np.all(w == 0)


def test_only_on_empsit_minus_5():
    amt = np.ones(T)
    amt[EV - 27:EV + 1] = 2.0
    nes = np.full(T, 20.0)
    nes[EV] = 4.0
    nes[EV - 1] = 6.0
    w = target_weights(make_view(amt=amt, nes=nes), PARAMS)
    assert np.all(w == 0)


def test_peer_not_priced_no_trade():
    amt = np.ones(T)
    amt[EV - 27:EV + 1] = 2.0
    for p in (3, 4, 5):
        close = np.full((T, 6), 100.0)
        close[EV, p] = np.nan
        w = target_weights(make_view(amt=amt, close=close), PARAMS)
        assert np.all(w == 0)


def test_unlisted_bond_split_among_listed():
    amt = np.ones(T)
    amt[EV - 27:EV + 1] = 2.0
    listed = np.ones((T, 6), dtype=bool)
    listed[:EV + 1, 0] = False      # IEI not yet listed on t
    w = target_weights(make_view(amt=amt, listed=listed), PARAMS)
    check_book(w, -0.5, cols=(1, 2))


def test_insufficient_history_no_trade():
    # e - 364 - 28 - 84 = 10450 - 476 < first record 10000
    amt = np.ones(T)
    t = 450
    amt[t - 27:t + 1] = 2.0
    nes = np.full(T, 20.0)
    nes[t] = 5.0
    w = target_weights(make_view(amt=amt, nes=nes), PARAMS)
    assert np.all(w == 0)
    # with enough history (t = 480: 10480 - 476 >= 10000) it trades
    t = 480
    amt = np.ones(T)
    amt[t - 27:t + 1] = 2.0
    nes = np.full(T, 20.0)
    nes[t] = 5.0
    w = target_weights(make_view(amt=amt, nes=nes), PARAMS)
    check_book(w, -1 / 3, t=t)


def test_recent_days_changes_side():
    amt = np.ones(T)
    amt[EV - 27:EV - 20] = 2.0      # record dates in (e-28, e-21]
    w28 = target_weights(make_view(amt=amt), dict(PARAMS, recent_days=28))
    w21 = target_weights(make_view(amt=amt), dict(PARAMS, recent_days=21))
    check_book(w28, -1 / 3)          # in recent window: accel > 0
    check_book(w21, 1 / 3)           # in base window: accel < 0


def test_base_days_changes_output():
    amt = np.ones(T)
    amt[EV - 111:EV - 83] = 2.0     # record dates in (e-112, e-84]
    w84 = target_weights(make_view(amt=amt), dict(PARAMS, base_days=84))
    w56 = target_weights(make_view(amt=amt), dict(PARAMS, base_days=56))
    check_book(w84, 1 / 3)
    assert np.all(w56 == 0)


def test_carried_forward_and_batched_records():
    # records stamped 2 rows late, several records arriving on one row, carried forward
    amt = np.ones(T)
    amt[EV - 27:EV + 1] = 2.0
    cum_day = np.cumsum(amt)
    rd = np.full(T, np.nan)
    cum = np.full(T, np.nan)
    for t in range(2, T):
        d = t - 2
        if t % 7 == 3:              # nothing new on this row: carry previous
            d = t - 3
        rd[t] = RD0 + d
        cum[t] = cum_day[d]
    w = target_weights(make_view(amt=amt, rd=rd, cum=cum), PARAMS)
    # e on EV is EV-2: the recent window (e-28, e] holds 26 doubled days
    # and 2 normal ones, so accel > 0
    check_book(w, -1 / 3)


def test_point_in_time():
    amt = np.ones(T)
    amt[EV - 27:EV + 1] = 2.0
    w_full = target_weights(make_view(amt=amt), PARAMS)
    rng = np.random.default_rng(1)
    amt2 = amt.copy()
    amt2[EV + 1:] = rng.uniform(0.1, 5, T - EV - 1)
    nes2 = np.full(T, 20.0)
    nes2[EV] = 5.0
    nes2[EV + 1:] = rng.integers(1, 6, T - EV - 1)
    w2 = target_weights(make_view(amt=amt2, nes=nes2), PARAMS)
    assert np.array_equal(w_full[:EV + 1], w2[:EV + 1])


def test_missing_series_raises():
    v = make_view()
    del v.series["macro_release_calendar_1d.next_empsit_sessions"]
    with pytest.raises(KeyError):
        target_weights(v, PARAMS)
