import numpy as np
import pytest
from lab.framework.data import DataView
from strategy import target_weights, PARAMS, _growth_per_report, _release_states, MARKETS, DS

INSTR = ("SPY", "IEF", "TLT", "SHY", "SHV", "BIL")
SPY, IEF, TLT, SHY = 0, 1, 2, 3


def make_view(asof_by_market, oi_by_market, T):
    N = len(INSTR)
    days = (np.arange(2 * T + 10) + 12422).astype("datetime64[D]")
    dates = days[np.is_busday(days)][:T]
    series = {}
    for m in MARKETS:
        series[DS + "." + m + ".asof_date"] = np.asarray(asof_by_market[m], dtype=np.float64)
        series[DS + "." + m + ".open_interest"] = np.asarray(oi_by_market[m], dtype=np.float64)
    z = np.zeros((T, N))
    return DataView(
        dates=dates,
        instruments=INSTR,
        asset_class=tuple("us_etf" for _ in INSTR),
        ret_co=z.copy(),
        ret_oc=z.copy(),
        tradable=np.ones((T, N), dtype=bool),
        listed=np.ones((T, N), dtype=bool),
        delisting=np.zeros((T, N), dtype=bool),
        close=np.ones((T, N)),
        dollar_volume=np.ones((T, N)) * 1e8,
        universe=None,
        extras={},
        series=series,
        cash_ret=np.zeros(T),
    )


def weekly_reports(x_by_report, T=None, skip=None):
    """Release i on row 5*i+2, asof 10000+7*i, OI = exp(x). Carried forward like the loader."""
    n = len(x_by_report)
    if T is None:
        T = 5 * n + 5
    asof = np.full(T, np.nan)
    oi = np.full(T, np.nan)
    for i in range(n):
        r = 5 * i + 2
        asof[r:] = 10000 + 7 * i
        oi[r:] = np.exp(x_by_report[i])
    return asof, oi, T


def build(d_by_report, nan_markets_at=None):
    """Every market has the same log-OI increments d; optional {report: n_markets with NaN OI}."""
    x = np.cumsum(np.asarray(d_by_report, dtype=float))
    asof, oi, T = weekly_reports(x)
    a = {m: asof.copy() for m in MARKETS}
    o = {m: oi.copy() for m in MARKETS}
    if nan_markets_at:
        for rep, k in nan_markets_at.items():
            r = 5 * rep + 2
            for m in MARKETS[:k]:
                o[m][r:r + 5] = np.nan
    return make_view(a, o, T), T


def test_growth_matching_and_tolerance():
    A = np.array([0, 7, 14, 28, 35], dtype=float)
    O = np.exp(np.array([0.0, 1.0, 2.0, 3.0, 4.0]))
    g = _growth_per_report(A, O, 2)
    assert np.isnan(g[0])
    assert g[1] == pytest.approx(1.0)       # target -7 -> report 0 (7 days off, accepted)
    assert g[2] == pytest.approx(2.0)       # target 0 -> report 0
    assert g[3] == pytest.approx(1.0)       # target 14 -> report 2
    assert g[4] == pytest.approx(2.0)       # target 21: 14 and 28 tie -> earlier (14)
    A2 = np.array([0, 7, 14, 42, 49], dtype=float)
    g2 = _growth_per_report(A2, O, 1)
    assert np.isnan(g2[3])                  # target 35, nearest 14: 21 days off -> missing
    assert g2[4] == pytest.approx(1.0)      # target 42 exact
    g3 = _growth_per_report(A2, np.array([1.0, np.nan, 1.0, 1.0, 1.0]), 1)
    assert np.isnan(g3[2])                  # earlier OI missing -> missing, never filled


def test_states_and_book_by_hand():
    p = {"growth_weeks": 1, "history_weeks": 4}
    d = [0.0, 0.1, 0.2, 0.3, 0.5, -0.2, 0.25, 0.4]
    view, T = build(d)
    rel, state, G = _release_states(view, p)
    assert list(rel) == [5 * i + 2 for i in range(len(d))]
    assert np.isnan(G[0])
    np.testing.assert_allclose(G[1:], d[1:], atol=1e-9)
    # i=1..3 too little history (need 3 valid of 4)
    assert np.all(np.isnan(state[:4]))
    assert state[4] == 1.0      # 0.5 above 2/3 quantile of [.1,.2,.3]
    assert state[5] == -1.0     # -0.2 below 1/3 quantile of [.1,.2,.3,.5]
    assert state[6] == 0.0      # 0.25 between .2 and .3
    w = target_weights(view, p)
    assert w.shape == (T, len(INSTR))
    nonrel = np.ones(T, dtype=bool)
    nonrel[rel] = False
    assert np.all(np.isnan(w[nonrel]))
    for i, sleeve in [(0, IEF), (3, IEF), (4, SHY), (5, TLT), (6, IEF)]:
        row = w[rel[i]]
        assert row[SPY] == pytest.approx(0.6)
        assert row[sleeve] == pytest.approx(0.4)
        assert np.nansum(np.abs(row)) == pytest.approx(1.0)
        assert row[4] == 0 and row[5] == 0          # SHV, BIL never traded


def test_missing_state_keeps_previous():
    p = {"growth_weeks": 1, "history_weeks": 4}
    d = [0.0, 0.1, 0.2, 0.3, 0.5, -0.2, 0.0, 0.0]
    # report 6: 5 markets missing OI -> 7 valid < 8 -> G missing -> keep LOW (TLT)
    view, T = build(d, nan_markets_at={6: 5})
    rel, state, G = _release_states(view, p)
    assert np.isnan(G[6]) and np.isnan(state[6])
    w = target_weights(view, p)
    assert w[rel[6], TLT] == pytest.approx(0.4)
    # report 7: those 5 markets lack the earlier value -> still missing -> TLT
    assert np.isnan(G[7])
    assert w[rel[7], TLT] == pytest.approx(0.4)


def test_stale_market_is_skipped():
    p = {"growth_weeks": 1, "history_weeks": 4}
    x = np.cumsum([0.0, 0.1, 0.2, 0.3, 0.5])
    asof, oi, T = weekly_reports(x)
    a = {m: asof.copy() for m in MARKETS}
    o = {m: oi.copy() for m in MARKETS}
    # five markets miss report 4: their asof/OI stay at report 3
    for m in MARKETS[1:6]:
        a[m][22:] = a[m][17]
        o[m][22:] = o[m][17]
    view = make_view(a, o, T)
    rel, state, G = _release_states(view, p)
    assert len(rel) == 5
    assert np.isnan(G[4])          # only 7 markets current


def test_gold_release_drives_decision_days():
    x = np.cumsum([0.0, 0.1, 0.2])
    asof, oi, T = weekly_reports(x)
    a = {m: asof.copy() for m in MARKETS}
    o = {m: oi.copy() for m in MARKETS}
    a[MARKETS[1]][3] = 9999.0       # another market changing on a non-gold row is not a release
    view = make_view(a, o, T)
    rel, _, _ = _release_states(view, {"growth_weeks": 1, "history_weeks": 4})
    assert list(rel) == [2, 7, 12]


def test_missing_series_raises():
    view, T = build([0.0, 0.1, 0.2])
    del view.series[DS + "." + MARKETS[3] + ".open_interest"]
    with pytest.raises(KeyError):
        target_weights(view, PARAMS)


def random_view(n_rep=420, seed=0):
    rng = np.random.default_rng(seed)
    a = {}
    o = {}
    T = None
    for m in MARKETS:
        x = np.cumsum(rng.normal(0, 0.05, n_rep)) + 11.0
        asof, oi, T = weekly_reports(x)
        a[m] = asof
        o[m] = oi
    return make_view(a, o, T), T


def test_params_change_output_and_gross():
    view, T = random_view()
    base = target_weights(view, PARAMS)
    fin = np.isfinite(base).all(axis=1)
    assert fin.sum() == 420
    assert np.all(np.abs(base[fin]).sum(axis=1) <= 1.0 + 1e-12)
    assert np.all(base[fin] >= 0)
    for k, alt in [("growth_weeks", 26), ("history_weeks", 104)]:
        p = dict(PARAMS)
        p[k] = alt
        w = target_weights(view, p)
        assert not np.array_equal(np.nan_to_num(w, nan=-1), np.nan_to_num(base, nan=-1))


def test_point_in_time_truncation():
    view, T = random_view(seed=3)
    full = target_weights(view, PARAMS)
    cut = 1700
    series = {k: v[:cut].copy() for k, v in view.series.items()}
    short = DataView(
        dates=view.dates[:cut], instruments=view.instruments, asset_class=view.asset_class,
        ret_co=view.ret_co[:cut], ret_oc=view.ret_oc[:cut], tradable=view.tradable[:cut],
        listed=view.listed[:cut], delisting=view.delisting[:cut], close=view.close[:cut],
        dollar_volume=view.dollar_volume[:cut], universe=None, extras={}, series=series,
        cash_ret=view.cash_ret[:cut])
    w = target_weights(short, PARAMS)
    np.testing.assert_array_equal(np.nan_to_num(w, nan=-1), np.nan_to_num(full[:cut], nan=-1))

