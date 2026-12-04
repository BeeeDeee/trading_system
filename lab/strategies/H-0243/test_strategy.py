import numpy as np
import pytest

from lab.framework.data import DataView
from strategy import PARAMS, target_weights, select, sleeves

TICKERS = ("EWA", "EWC", "EWL", "EWG", "EWU", "EWJ", "EWD", "EWY", "EWW", "ENZL")
# ETF -> (FX key, inverted quote, yield key)
FX = {
    "EWA": ("DEXUSAL", False, "AU"), "ENZL": ("DEXUSNZ", False, "NZ"),
    "EWG": ("DEXUSEU", False, "DE"), "EWU": ("DEXUSUK", False, "GB"),
    "EWC": ("DEXCAUS", True, "CA"), "EWL": ("DEXSZUS", True, "CH"),
    "EWJ": ("DEXJPUS", True, "JP"), "EWD": ("DEXSDUS", True, "SE"),
    "EWY": ("DEXKOUS", True, "KR"), "EWW": ("DEXMXUS", True, "MX"),
}
# carry (local - US); high half = EWW, EWA, ENZL, EWY, EWU; low half = EWC, EWD, EWG, EWJ, EWL
CARRY = {"EWW": 7.0, "EWA": 5.0, "ENZL": 4.5, "EWY": 3.0, "EWU": 1.0,
         "EWC": 0.5, "EWD": -0.5, "EWG": -1.0, "EWJ": -1.5, "EWL": -2.0}
# log value level after JUMP (before: 0); cheap/rich high = EWW/EWY, low = EWD/EWG
LEVEL = {"EWW": -0.3, "EWA": 0.2, "ENZL": 0.1, "EWY": 0.25, "EWU": -0.1,
         "EWC": 0.05, "EWD": -0.2, "EWG": 0.3, "EWJ": 0.0, "EWL": 0.15}
# market betas (mean 1 over the ten)
BETA = {"EWA": 0.6, "EWC": 0.8, "EWL": 1.0, "EWG": 1.2, "EWU": 1.4,
        "EWJ": 0.7, "EWD": 0.9, "EWY": 1.1, "EWW": 1.3, "ENZL": 1.0}
T = 700
JUMP = 400
P1 = {"hold_months": 1, "lookback_years": 1}


def _dates(n):
    d = np.arange(10959, 10959 + 2 * n).astype("datetime64[D]")
    return d[np.is_busday(d)][:n]


def make_view(level=LEVEL, carry=CARRY, stale=(), unlisted_before=None, fx_nan=()):
    dates = _dates(T)
    N = len(TICKERS)
    rng = np.random.default_rng(1)
    m = rng.normal(0.0, 0.01, T)
    ret_oc = np.zeros((T, N))
    for j, s in enumerate(TICKERS):
        ret_oc[:, j] = BETA[s] * m
    ret_co = np.zeros((T, N))
    close = 100.0 * np.cumprod(1.0 + ret_oc, axis=0)
    listed = np.ones((T, N), dtype=bool)
    if unlisted_before:
        for s, r in unlisted_before.items():
            j = TICKERS.index(s)
            close[:r, j] = np.nan
            ret_oc[:r, j] = 0.0
            listed[:r, j] = False
    tradable = listed.copy()
    month = dates.astype("datetime64[M]").astype(np.int64)
    drift = 0.001 * (month - month[0])          # changes every month -> a new stamp each month
    series = {"fred_oecd_10y_yields_1d.US": 2.0 + drift}
    for s in TICKERS:
        key, inv, ykey = FX[s]
        lg = np.where(np.arange(T) >= JUMP, level[s], 0.0)
        raw = np.exp(-lg) if inv else np.exp(lg)
        if s in fx_nan:
            raw = np.full(T, np.nan)
        series["fred_macro." + key] = raw
        y = 2.0 + carry[s] + (0.0 if s in stale else drift)
        series["fred_oecd_10y_yields_1d." + ykey] = np.full(T, y) if s in stale else y
    return DataView(
        dates=dates, instruments=TICKERS, asset_class=tuple("us_etf" for _ in TICKERS),
        ret_co=ret_co, ret_oc=ret_oc, tradable=tradable, listed=listed,
        delisting=np.zeros((T, N), dtype=bool), close=close, dollar_volume=np.where(listed, 1e8, np.nan),
        universe=None, extras={}, series=series, cash_ret=np.zeros(T))


def month_starts(dates):
    m = dates.astype("datetime64[M]").astype(np.int64)
    return np.flatnonzero(np.r_[True, m[1:] != m[:-1]])


def first_start_after(dates, row):
    ms = month_starts(dates)
    return int(ms[ms >= row][0])


def expected_sleeve(longs, shorts, beta):
    inv = {s: 1.0 / beta[s] for s in longs + shorts}
    k = 1.0 / sum(inv.values())
    w = np.zeros(len(TICKERS))
    for s in longs:
        w[TICKERS.index(s)] = k * inv[s]
    for s in shorts:
        w[TICKERS.index(s)] = -k * inv[s]
    return w


def test_params_match_card():
    assert PARAMS == {"hold_months": 12, "lookback_years": 5}


def test_select_carry_halves_and_ties():
    carry = {"A": 3.0, "B": 3.0, "C": 2.0, "D": 1.0, "E": 0.0, "F": -1.0, "G": -2.0}
    value = {"A": 0.1, "B": -0.2, "C": 0.3, "D": 0.0, "E": -0.5, "F": 0.4, "G": 0.2}
    # n = 7 -> high = top 4 = A, B, C, D; low = E, F, G
    assert select(carry, value) == ("B", "C", "E", "F")
    # carry tie at the half boundary broken by ticker order: D and E tie, D goes to the high half
    carry2 = dict(carry, E=1.0)
    assert select(carry2, value) == ("B", "C", "E", "F")
    carry3 = {"A": 1.0, "B": 1.0, "C": 1.0, "D": 1.0, "E": 1.0, "F": 1.0, "G": 1.0, "H": 1.0}
    value3 = dict.fromkeys(carry3, 0.0)
    # all tied: high = A..D (cheap A, rich B, never the same ETF), low = E..H (cheap E, rich F)
    assert select(carry3, value3) == ("A", "B", "E", "F")
    assert select(dict(list(carry.items())[:6]), value) is None   # fewer than 7 eligible


def test_known_sleeve_weights_beta_neutral():
    v = make_view()
    w = target_weights(v, P1)
    t = first_start_after(v.dates, JUMP)
    exp = expected_sleeve(["EWW", "EWD"], ["EWY", "EWG"], BETA)
    np.testing.assert_allclose(w[t], exp, atol=1e-9)
    assert abs(np.abs(w[t]).sum() - 1.0) < 1e-9
    # equal beta-weighted exposure of the legs
    b = np.array([BETA[s] for s in TICKERS])
    assert abs(np.sum(w[t] * b)) < 1e-9
    # rows that are not first sessions of a month carry no decision
    ms = month_starts(v.dates)
    other = np.setdiff1d(np.arange(T), ms)
    assert np.all(np.isnan(w[other]))
    assert np.all(np.isfinite(w[ms]))
    assert np.nanmax(np.abs(w).sum(axis=1)) <= 1.0 + 1e-9


def test_no_sleeve_before_history():
    v = make_view()
    w = target_weights(v, P1)
    ms = month_starts(v.dates)
    # fewer than 252 return sessions / 227 fixings before row 252: flat
    early = ms[ms < 252]
    assert np.all(w[early] == 0.0)
    later = ms[ms >= 253]
    assert np.abs(w[later[0]]).sum() > 0.99


def test_fewer_than_seven_eligible_is_flat():
    v = make_view(fx_nan=("EWA", "EWC", "EWL", "EWG"))
    w = target_weights(v, PARAMS | {"lookback_years": 1})
    ms = month_starts(v.dates)
    assert np.all(w[ms] == 0.0)


def test_stale_yield_drops_country():
    v = make_view(stale=("EWY",))
    w = target_weights(v, P1)
    t = first_start_after(v.dates, JUMP)
    # EWY out: n = 9, high = EWW, EWA, ENZL, EWU, EWC -> cheap EWW, rich EWA; low cheap EWD, rich EWG
    j = TICKERS.index
    assert w[t, j("EWY")] == 0.0
    assert w[t, j("EWW")] > 0 and w[t, j("EWD")] > 0
    assert w[t, j("EWA")] < 0 and w[t, j("EWG")] < 0
    # within the first 6 months of its last stamp EWY is still eligible (n = 10, it is the rich high name)
    t_early = first_start_after(v.dates, 253)
    v2 = make_view(stale=("EWY",), level=dict(LEVEL))
    month = v2.dates.astype("datetime64[M]").astype(np.int64)
    assert month[t_early] - month[0] > 6     # row 0 stamp is already too old at the first sleeve
    assert w[t_early, j("EWY")] == 0.0


def test_late_listing_needs_252_return_sessions():
    level = dict(LEVEL, EWL=-0.5)            # EWL would be the cheapest of the low half
    v = make_view(level=level, unlisted_before={"EWL": 300})
    w = target_weights(v, P1)
    j = TICKERS.index
    t1 = first_start_after(v.dates, JUMP)
    assert t1 < 300 + 253
    assert w[t1, j("EWL")] == 0.0 and w[t1, j("EWD")] > 0
    t2 = first_start_after(v.dates, 300 + 253)
    assert w[t2, j("EWL")] > 0 and w[t2, j("EWD")] == 0.0


def test_overlapping_cohorts_average():
    v = make_view()
    w1 = target_weights(v, P1)
    w2 = target_weights(v, {"hold_months": 2, "lookback_years": 1})
    ms = month_starts(v.dates)
    t = first_start_after(v.dates, JUMP)
    k = int(np.flatnonzero(ms == t)[0])
    prev = ms[k - 1]
    assert not np.allclose(w1[t], w1[prev])              # selection changed at the jump
    np.testing.assert_allclose(w2[t], 0.5 * (w1[t] + w1[prev]), atol=1e-12)
    w12 = target_weights(v, {"hold_months": 12, "lookback_years": 1})
    assert not np.allclose(np.nan_to_num(w12), np.nan_to_num(w1))
    assert np.nanmax(np.abs(w12).sum(axis=1)) <= 1.0 + 1e-9
    # the first sleeve alone is fully invested
    first = ms[ms >= 253][0]
    assert abs(np.abs(w12[first]).sum() - 1.0) < 1e-9


def test_lookback_changes_output():
    v = make_view()
    a = target_weights(v, {"hold_months": 1, "lookback_years": 1})
    b = target_weights(v, {"hold_months": 1, "lookback_years": 2})
    ms = month_starts(v.dates)
    # 2 years = 504 rows need 454 fixings: no sleeve before row 453
    assert np.all(b[ms[ms < 453]] == 0.0)
    assert not np.allclose(np.nan_to_num(a), np.nan_to_num(b))


def test_untradable_gets_zero_and_share_goes_to_cash():
    v = make_view()
    t = first_start_after(v.dates, JUMP)
    base = target_weights(v, P1)
    v.tradable[t, TICKERS.index("EWW")] = False
    w = target_weights(v, P1)
    exp = base[t].copy()
    exp[TICKERS.index("EWW")] = 0.0
    np.testing.assert_allclose(w[t], exp, atol=1e-12)


def test_point_in_time_truncation():
    v = make_view()
    full = target_weights(v, PARAMS | {"lookback_years": 1})
    cut = 450
    vt = DataView(
        dates=v.dates[:cut], instruments=v.instruments, asset_class=v.asset_class,
        ret_co=v.ret_co[:cut], ret_oc=v.ret_oc[:cut], tradable=v.tradable[:cut], listed=v.listed[:cut],
        delisting=v.delisting[:cut], close=v.close[:cut], dollar_volume=v.dollar_volume[:cut],
        universe=None, extras={}, series={k: x[:cut] for k, x in v.series.items()}, cash_ret=v.cash_ret[:cut])
    part = target_weights(vt, PARAMS | {"lookback_years": 1})
    np.testing.assert_array_equal(np.isnan(part), np.isnan(full[:cut]))
    np.testing.assert_allclose(np.nan_to_num(part), np.nan_to_num(full[:cut]), atol=0)


def test_missing_series_raises():
    v = make_view()
    del v.series["fred_macro.DEXUSAL"]
    with pytest.raises(KeyError):
        target_weights(v, PARAMS)


def test_sleeves_hold_two_longs_two_shorts():
    v = make_view()
    sl = sleeves(v, P1)
    assert len(sl) > 0
    for _, _, w in sl:
        x = np.array(list(w.values()))
        assert len(x) == 4 and (x > 0).sum() == 2 and (x < 0).sum() == 2
        assert abs(np.abs(x).sum() - 1.0) < 1e-9
