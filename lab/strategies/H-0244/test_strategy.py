import numpy as np
import pytest

from lab.framework.data import DataView
from strategy import target_weights, PARAMS, compute_events

T, N = 400, 12
R = 10                      # release row of stocks 5 and 6
SIL, HEV, MILD = 5, 6, 7    # silent seller, heavy seller, habitual but neither
# calendar days, one session per day: event row = R + 364 - lead_days
EV5 = R + 364 - 5


def make_view(T=T, ea=None, sn=None, sv91=None, sv365=None, uni=None, ret_oc=None, drop=None):
    dates = np.arange(14000, 14000 + T).astype("datetime64[D]")
    if ret_oc is None:
        ret_oc = np.tile(0.001 * (np.arange(N) - 5.5), (T, 1))
    if ea is None:
        ea = np.zeros((T, N))
        ea[R, [SIL, HEV]] = 1.0
    if sn is None:
        sn = np.zeros((T, N))
        sn[:, SIL] = 2.0
        sn[320:, SIL] = 0.0
        sn[:, HEV] = 3.0
        sn[:, MILD] = 1.0
    if sv91 is None:
        sv91 = np.zeros((T, N))
        sv91[:, HEV] = 60.0
        sv91[:, MILD] = 10.0
        sv91[:, SIL] = np.where(sn[:, SIL] > 0, 20.0, 0.0)
    if sv365 is None:
        sv365 = np.full((T, N), 100.0)
    if uni is None:
        uni = np.ones((T, N), dtype=bool)
    extras = {
        "ea_reaction_day": ea.astype(np.float32),
        "ins_sell_n_91d": sn.astype(np.float32),
        "ins_sell_value_91d": sv91.astype(np.float32),
        "ins_sell_value_365d": sv365.astype(np.float32),
    }
    if drop:
        del extras[drop]
    ones = np.ones((T, N))
    return DataView(
        dates=dates,
        instruments=tuple("E%d" % j for j in range(N)),
        asset_class=tuple("us_equity" for _ in range(N)),
        ret_co=np.zeros((T, N)),
        ret_oc=np.asarray(ret_oc, dtype=float),
        tradable=np.ones((T, N), dtype=bool),
        listed=np.ones((T, N), dtype=bool),
        delisting=np.zeros((T, N), dtype=bool),
        close=ones.copy(),
        dollar_volume=ones.copy(),
        universe=uni,
        extras=extras,
        series={},
        cash_ret=np.zeros(T),
    )


def test_events_on_predicted_date():
    side = compute_events(make_view(), PARAMS)
    nz = np.argwhere(side != 0)
    assert sorted(map(tuple, nz)) == [(EV5, SIL), (EV5, HEV)]
    assert side[EV5, SIL] == 1.0 and side[EV5, HEV] == -1.0


def test_book_five_sessions_balanced():
    w = target_weights(make_view(), PARAMS)
    assert np.all(w[:EV5] == 0)
    for t in range(EV5, EV5 + 5):
        assert w[t, SIL] == pytest.approx(0.1) and w[t, HEV] == pytest.approx(-0.1)
        assert np.abs(np.delete(w[t], [SIL, HEV])).sum() == pytest.approx(0.0)
    assert np.all(w[EV5 + 5:] == 0)


def test_hedge_offsets_net():
    sn = np.zeros((T, N)); sn[:, SIL] = 2.0; sn[320:, SIL] = 0.0
    w = target_weights(make_view(sn=sn), PARAMS)
    row = w[EV5]
    assert row[SIL] == pytest.approx(0.1)
    others = np.delete(row, SIL)
    assert np.allclose(others, -0.1 / (N - 1))
    assert row.sum() == pytest.approx(0.0)


def test_lead_days_moves_event():
    side = compute_events(make_view(), dict(PARAMS, lead_days=3))
    assert set(np.nonzero(side.any(axis=1))[0]) == {R + 361}


def test_habit_quarters_matters():
    sn = None
    v = make_view()
    sn = np.asarray(v.extras["ins_sell_n_91d"], dtype=float).copy()
    sn[:130, HEV] = 0.0       # no sales at lag 4 (row EV5 - 252 = 117)
    v = make_view(sn=sn)
    s3 = compute_events(v, dict(PARAMS, habit_quarters=3))
    s4 = compute_events(v, dict(PARAMS, habit_quarters=4))
    assert s3[EV5, HEV] == -1.0 and s4[EV5, HEV] == 0.0
    assert s4[EV5, SIL] == 1.0


def test_recent_release_skips():
    ea = np.zeros((T, N)); ea[R, [SIL, HEV]] = 1.0; ea[EV5 - 20, SIL] = 1.0
    side = compute_events(make_view(ea=ea), PARAMS)
    assert side[EV5, SIL] == 0.0 and side[EV5, HEV] == -1.0
    ea[EV5 - 20, SIL] = 0.0; ea[EV5 - 21, SIL] = 1.0     # outside t-20..t: not skipped
    assert compute_events(make_view(ea=ea), PARAMS)[EV5, SIL] == 1.0


def test_nan_insider_skips():
    v = make_view()
    sv365 = np.full((T, N), 100.0); sv365[EV5, HEV] = np.nan
    assert compute_events(make_view(sv365=sv365), PARAMS)[EV5, HEV] == 0.0
    sn = np.asarray(v.extras["ins_sell_n_91d"], dtype=float).copy()
    sn[EV5 - 126, SIL] = np.nan
    assert compute_events(make_view(sn=sn), PARAMS)[EV5, SIL] == 0.0


def test_price_band():
    ret = np.tile(0.001 * (np.arange(N) - 5.5), (T, 1))
    ret[:, SIL] = 0.02        # top of the cross-section: outside the 20-80 band
    side = compute_events(make_view(ret_oc=ret), PARAMS)
    assert side[EV5, SIL] == 0.0 and side[EV5, HEV] == -1.0


def test_non_member_not_event_and_closed_on_exit():
    uni = np.ones((T, N), dtype=bool); uni[EV5, SIL] = False
    assert compute_events(make_view(uni=uni), PARAMS)[EV5, SIL] == 0.0
    uni = np.ones((T, N), dtype=bool); uni[EV5 + 2, HEV] = False
    w = target_weights(make_view(uni=uni), PARAMS)
    assert w[EV5 + 1, HEV] == pytest.approx(-0.1)
    assert w[EV5 + 2, HEV] == 0.0 and w[EV5 + 3, HEV] == 0.0 and w[EV5 + 4, HEV] == 0.0
    assert np.all(w[~uni] == 0)


def test_gross_cap():
    ea = np.zeros((T, N)); ea[R, :] = 1.0
    sn = np.full((T, N), 3.0); sv91 = np.full((T, N), 60.0)
    w = target_weights(make_view(ea=ea, sn=sn, sv91=sv91), PARAMS)
    assert np.all(np.abs(w).sum(axis=1) <= 1.0 + 1e-9)
    assert np.abs(w[EV5]).sum() > 0.99


def test_point_in_time_truncation():
    v = make_view()
    full = target_weights(v, PARAMS)
    for cut in (EV5 - 1, EV5, EV5 + 2):
        tv = make_view(T=cut + 1,
                       ea=np.asarray(v.extras["ea_reaction_day"])[:cut + 1],
                       sn=np.asarray(v.extras["ins_sell_n_91d"])[:cut + 1],
                       sv91=np.asarray(v.extras["ins_sell_value_91d"])[:cut + 1],
                       sv365=np.asarray(v.extras["ins_sell_value_365d"])[:cut + 1],
                       ret_oc=np.asarray(v.ret_oc)[:cut + 1],
                       uni=np.asarray(v.universe)[:cut + 1])
        assert np.allclose(target_weights(tv, PARAMS), full[:cut + 1])


def test_missing_input_raises():
    with pytest.raises(KeyError):
        target_weights(make_view(drop="ins_sell_value_365d"), PARAMS)
