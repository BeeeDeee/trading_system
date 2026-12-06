import dataclasses

import numpy as np
import pytest

from strategy import target_weights, PARAMS
from strategy import schedule, _legs, PRESSURE, RELEASE, FLAT


def _weekdays(start_day_number, n_days):
    # day numbers since the epoch: 10957 = first day of 2000 (no date strings)
    d = (np.arange(n_days) + start_day_number).astype("datetime64[D]")
    return d[np.is_busday(d)]


def _dom(d):
    return int((d - d.astype("datetime64[M]")).astype(int)) + 1


def _month(d):
    return int(d.astype("datetime64[M]").astype(int) % 12) + 1


def _acts(dates, act, code):
    return [(_month(d), _dom(d)) for d in dates[act == code]]


DATES_2000 = _weekdays(10957, 400)   # 2000-01 .. early 2001, weekdays only


def test_schedule_k4_year_2000():
    act = schedule(DATES_2000, 4)
    # Oct 31 2000 is a Tuesday, Dec 29 2000 the last weekday of December
    assert _acts(DATES_2000, act, PRESSURE) == [(10, 3), (10, 10), (10, 17), (10, 24),
                                               (12, 1), (12, 8), (12, 15), (12, 22)]
    assert _acts(DATES_2000, act, RELEASE) == [(10, 31), (11, 7), (11, 14), (11, 21),
                                              (12, 29), (1, 5), (1, 12), (1, 19)]
    assert _acts(DATES_2000, act, FLAT) == [(11, 28), (1, 26)]


def test_schedule_k5_conflict_rule():
    act = schedule(DATES_2000, 5)
    pres = _acts(DATES_2000, act, PRESSURE)
    rel = _acts(DATES_2000, act, RELEASE)
    flat = _acts(DATES_2000, act, FLAT)
    assert (11, 24) in pres            # first December pressure decision
    assert (11, 21) in rel             # October release before it kept
    assert (11, 28) not in rel         # October release after it dropped
    assert (12, 5) not in flat         # October flat replaced by the December book
    assert flat == [(2, 2)]            # December release ends 25 sessions after Dec 29


def test_schedule_holidays():
    d = DATES_2000
    keep = np.ones(len(d), dtype=bool)
    for i, x in enumerate(d):
        if (_month(x), _dom(x)) in ((10, 10), (11, 3)):
            keep[i] = False
    d2 = d[keep]
    act = schedule(d2, 4)
    pres = _acts(d2, act, PRESSURE)
    rel = _acts(d2, act, RELEASE)
    assert (10, 11) in pres and (10, 10) not in pres     # holiday target -> next session
    assert (11, 8) in rel and (11, 7) not in rel         # release counted in data sessions


def test_schedule_skips_deadline_before_data_start():
    d = _weekdays(10957 + 290, 200)   # starts mid-October 2000
    act = schedule(d, 4)
    assert act[0] == 0
    assert _acts(d, act, RELEASE)[0] == (12, 29)


def test_schedule_point_in_time():
    full = schedule(DATES_2000, 4)
    for cut in (50, 200, 210, 230, 260, 300):
        part = schedule(DATES_2000[:cut], 4)
        assert np.array_equal(part, full[:cut])


def _leg_inputs(T=260, seed=0):
    rng = np.random.default_rng(seed)
    N = 30
    m = rng.normal(0, 0.01, T)
    b = np.repeat([0.5, 1.0, 1.5], 10)
    drift = np.linspace(-0.001, 0.001, N)     # distinct: no ties in R12
    rng.shuffle(drift)
    r = b[None, :] * m[:, None] + drift[None, :]
    valid = np.ones((T, N), dtype=bool)
    listed = np.ones((T, N), dtype=bool)
    members = np.ones((T, N), dtype=bool)
    return r, valid, listed, members, b, drift


def _mkt(r, valid, members):
    mv = valid & members
    cnt = mv.sum(axis=1)
    ok = cnt > 0
    return np.where(ok, (r * mv).sum(axis=1) / np.maximum(cnt, 1), 0.0), ok


def test_legs_beta_matched():
    r, valid, listed, members, b, drift = _leg_inputs()
    mkt, ok = _mkt(r, valid, members)
    lo, hi = _legs(259, r, valid, mkt, ok, listed, members, 0.1)
    assert lo.sum() == 3 and hi.sum() == 3, (np.flatnonzero(lo), np.flatnonzero(hi), drift)
    for g in range(3):
        cols = np.arange(10 * g, 10 * g + 10)
        assert lo[cols[np.argmin(drift[cols])]]
        assert hi[cols[np.argmax(drift[cols])]]
    lo2, hi2 = _legs(259, r, valid, mkt, ok, listed, members, 0.2)
    assert lo2.sum() == 6 and hi2.sum() == 6


def test_legs_eligibility():
    r, valid, listed, members, b, drift = _leg_inputs()
    t = 259
    s0 = t - 251
    listed[: s0 + 1, 0] = False       # no 252 sessions of history
    valid[s0: s0 + 60, 1] = False     # only 192 valid returns
    members[t, 2] = False             # not a member at t
    mkt, ok = _mkt(r, valid, members)
    lo, hi = _legs(t, r, valid, mkt, ok, listed, members, 0.2)
    assert not (lo[:3] | hi[:3]).any()
    assert lo.sum() > 0 and hi.sum() > 0
    # before the lookback is full nothing is eligible
    lo, hi = _legs(250, r, valid, mkt, ok, listed, members, 0.2)
    assert not lo.any() and not hi.any()


def _synthetic():
    from lab.framework.data import synthetic
    data = synthetic()
    if data.universe is None:
        # the default synthetic market has no universe: every listed stock is a member
        data = dataclasses.replace(data, universe=np.asarray(data.listed, dtype=bool))
    return data


def test_weights_on_synthetic():
    data = _synthetic()
    w = target_weights(data, PARAMS)
    T, N = len(data.dates), len(data.instruments)
    assert w.shape == (T, N)
    act = schedule(data.dates, PARAMS["cohorts_per_phase"])
    dec = ~np.all(np.isnan(w), axis=1)
    assert np.array_equal(dec, act > 0)
    wd = np.nan_to_num(w[dec])
    assert np.all(np.abs(wd).sum(axis=1) <= 1.0 + 1e-9)
    invested = np.abs(wd).sum(axis=1) > 0
    assert invested.any()
    assert np.allclose(wd[invested].sum(axis=1), 0.0, atol=1e-9)
    assert np.allclose(np.clip(wd[invested], 0, None).sum(axis=1), 0.5)
    assert np.all(wd[act[dec] == FLAT] == 0.0)
    uni = np.asarray(data.universe, dtype=bool)
    assert np.all(np.nan_to_num(w)[~uni] == 0.0)


def test_pressure_long_winners_release_long_losers():
    data = _synthetic()
    w = np.nan_to_num(target_weights(data, PARAMS))
    act = schedule(data.dates, PARAMS["cohorts_per_phase"])
    members = np.asarray(data.universe, dtype=bool)
    listed = np.asarray(data.listed, dtype=bool)
    r = (1.0 + np.asarray(data.ret_co, dtype=np.float64)) * (1.0 + np.asarray(data.ret_oc, dtype=np.float64)) - 1.0
    valid = np.isfinite(r) & listed & np.asarray(data.tradable, dtype=bool)
    r = np.where(valid, r, 0.0)
    mkt, ok = _mkt(r, valid, members)
    n_checked = {PRESSURE: 0, RELEASE: 0}
    for t in np.flatnonzero((act == PRESSURE) | (act == RELEASE)):
        lo, hi = _legs(t, r, valid, mkt, ok, listed, members, PARAMS["leg_quantile"])
        if not lo.any():
            continue
        sgn = 1.0 if act[t] == PRESSURE else -1.0
        assert np.allclose(w[t, hi], sgn * 0.5 / hi.sum())
        assert np.allclose(w[t, lo], -sgn * 0.5 / lo.sum())
        assert np.all(w[t, ~(lo | hi)] == 0.0)
        n_checked[act[t]] += 1
    assert n_checked[PRESSURE] > 0 and n_checked[RELEASE] > 0


def test_params_change_output():
    data = _synthetic()
    base = target_weights(data, PARAMS)
    p = dict(PARAMS)
    p["leg_quantile"] = 0.2
    assert not np.array_equal(np.nan_to_num(base), np.nan_to_num(target_weights(data, p)))
    p = dict(PARAMS)
    p["cohorts_per_phase"] = 3
    w3 = target_weights(data, p)
    assert not np.array_equal(np.isnan(base), np.isnan(w3))


def test_deterministic():
    data = _synthetic()
    a = target_weights(data, PARAMS)
    b = target_weights(data, PARAMS)
    assert np.array_equal(np.nan_to_num(a, nan=-9), np.nan_to_num(b, nan=-9))
