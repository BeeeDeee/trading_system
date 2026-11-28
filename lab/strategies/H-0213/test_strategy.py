import numpy as np
import pytest
from lab.framework.data import DataView

from strategy import target_weights, PARAMS, CLASSES, signal

NAMES = ["SPY", "IEF"] + [a for a, _ in CLASSES if a != "SPY"] + [f for _, fs in CLASSES for f in fs]
T0 = 400


def make_view(T=T0, seed=1, drops=(), missing=(), late=None, noisy=False):
    """drops: (fund, row, total) a one-session fund-only drop on that row.
    missing: (name, row) a session without a price. late: (name, first_row) first price row.
    noisy=False: fund residual alternates +-0.1 % (|z| < 0.5, no event unless injected)."""
    rng = np.random.default_rng(seed)
    N = len(NAMES)
    days = np.arange(11000, 11000 + 2 * T).astype("datetime64[D]")
    days = days[np.is_busday(days)][:T]
    col = {n: i for i, n in enumerate(NAMES)}
    anchor = {}
    for a, fs in CLASSES:
        for f in fs:
            anchor[f] = a
    r = np.zeros((T, N))
    for n in NAMES:
        if n not in anchor:
            r[:, col[n]] = rng.normal(0.0, 0.01, T)
    alt = 0.001 * (1.0 - 2.0 * (np.arange(T) % 2))
    for f, a in anchor.items():
        resid = rng.normal(0.0, 0.005, T) if noisy else alt
        r[:, col[f]] = 0.8 * r[:, col[a]] + resid
    for f, last, total in drops:
        r[last, col[f]] += total
    close = 20.0 * np.cumprod(1.0 + r, axis=0)
    dv = np.full((T, N), 5e6)
    for n, row in missing:
        close[row, col[n]] = np.nan
        r[row, col[n]] = 0.0
        dv[row, col[n]] = np.nan
    listed = np.ones((T, N), dtype=bool)
    if late is not None:
        n, first = late
        close[:first, col[n]] = np.nan
        r[:first, col[n]] = 0.0
        dv[:first, col[n]] = np.nan
        listed[:first, col[n]] = False
    tradable = np.isfinite(close)
    ret_co = np.zeros((T, N))
    return DataView(
        dates=days, instruments=tuple(NAMES), asset_class=tuple("us_etf" for _ in NAMES),
        ret_co=ret_co, ret_oc=r, tradable=tradable, listed=listed,
        delisting=np.zeros((T, N), dtype=bool), close=close, dollar_volume=dv,
        universe=None, extras={}, series={}, cash_ret=np.zeros(T),
    )


def decision_rows(W):
    return np.flatnonzero(~np.isnan(W).all(axis=1))


def test_core_only_without_events():
    d = make_view()
    W = target_weights(d, PARAMS)
    rows = decision_rows(W)
    assert rows[0] == 0
    spy, ief = d.col("SPY"), d.col("IEF")
    for t in rows:
        assert W[t, spy] == pytest.approx(0.6) and W[t, ief] == pytest.approx(0.4)
        assert np.nansum(np.abs(W[t])) <= 1.0 + 1e-12
        assert (W[t] >= 0).all()


def test_event_slot_hold_and_exit():
    t_ev = 320
    d = make_view(drops=[("NEA", t_ev, -0.08)])
    z, ev, fcols = signal(d, PARAMS)
    k = list(fcols).index(d.col("NEA"))
    assert ev[t_ev, k]
    assert z[t_ev, k] <= -2.0
    W = target_weights(d, PARAMS)
    j, spy, ief = d.col("NEA"), d.col("SPY"), d.col("IEF")
    H = PARAMS["hold_days"]
    first = np.flatnonzero(ev[:, k])[0]
    assert first == t_ev
    assert np.flatnonzero(ev[:, k]).tolist() == [t_ev]      # cooldown blocks t_ev+1..t_ev+H
    assert W[first - 1, j] == 0.0 or np.isnan(W[first - 1, j])
    assert W[first, j] == pytest.approx(0.1)
    assert W[first, spy] == pytest.approx(0.54) and W[first, ief] == pytest.approx(0.36)
    # held rows (NaN = keep) until row first+H, where the slot is sold
    for t in range(first + 1, first + H):
        assert np.isnan(W[t, j]) or W[t, j] == pytest.approx(0.1)
    assert W[first + H, j] == 0.0
    assert W[first + H, spy] == pytest.approx(0.6)


def test_no_event_before_history_full():
    d = make_view(drops=[("NEA", 200, -0.10)])
    _, ev, _ = signal(d, PARAMS)
    assert not ev[:251].any()


def test_anchor_not_listed_blocks_class():
    d = make_view(drops=[("NEA", 320, -0.08)], late=("MUB", 150))
    _, ev, fcols = signal(d, PARAMS)
    k = list(fcols).index(d.col("NEA"))
    assert not ev[:150 + 251, k].any()


def test_missing_price_no_event_and_closes_slot():
    d = make_view(drops=[("NEA", 320, -0.08)], missing=[("NEA", 320)])
    _, ev, fcols = signal(d, PARAMS)
    k = list(fcols).index(d.col("NEA"))
    assert not ev[320, k]
    # held fund losing its price: slot closed on that row
    d2 = make_view(drops=[("NEA", 320, -0.08)], missing=[("NEA", 322)])
    _, ev2, _ = signal(d2, PARAMS)
    first = np.flatnonzero(ev2[:, k])[0]
    assert first < 322
    W = target_weights(d2, PARAMS)
    assert W[322, d2.col("NEA")] == 0.0
    assert W[322, d2.col("SPY")] == pytest.approx(0.6)


def test_cap_fills_most_negative_first():
    funds = ["NEA", "NAD", "NVG", "NZF", "VKQ", "BFK"]
    drops = [(f, 320, -0.06 - 0.01 * i) for i, f in enumerate(funds)]
    d = make_view(drops=drops)
    z, ev, fcols = signal(d, PARAMS)
    W = target_weights(d, PARAMS)
    rows = decision_rows(W)
    for t in rows:
        cef = W[t, fcols].sum()
        assert cef <= 0.4 + 1e-12
        assert np.nansum(W[t]) == pytest.approx(1.0)
    t = 320
    ks = [list(fcols).index(d.col(f)) for f in funds]
    if all(ev[t, k] for k in ks):
        held = [k for k in ks if W[t, fcols[k]] > 0]
        assert len(held) == 4
        zs = sorted(z[t, ks])
        assert all(z[t, k] <= zs[3] for k in held)


def test_cooldown_entries_only():
    d = make_view(drops=[("NEA", 320, -0.08), ("NEA", 323, -0.08)])
    _, ev, fcols = signal(d, PARAMS)
    k = list(fcols).index(d.col("NEA"))
    rows = np.flatnonzero(ev[:, k])
    assert (np.diff(rows) > PARAMS["hold_days"]).all()


def test_params_change_output():
    d = make_view(seed=3, T=600, noisy=True)
    base = target_weights(d, PARAMS)
    for name, val in (("hold_days", 7), ("lookback_days", 10), ("z_entry", 1.5)):
        p = dict(PARAMS)
        p[name] = val
        other = target_weights(d, p)
        assert not np.array_equal(np.nan_to_num(base, nan=-1), np.nan_to_num(other, nan=-1)), name


def test_point_in_time_truncation():
    d = make_view(seed=4, T=600, noisy=True)
    full = target_weights(d, PARAMS)
    z_full, _, _ = signal(d, PARAMS)
    cut = 450
    dc = DataView(
        dates=d.dates[:cut], instruments=d.instruments, asset_class=d.asset_class,
        ret_co=d.ret_co[:cut], ret_oc=d.ret_oc[:cut], tradable=d.tradable[:cut], listed=d.listed[:cut],
        delisting=d.delisting[:cut], close=d.close[:cut], dollar_volume=d.dollar_volume[:cut],
        universe=None, extras={}, series={}, cash_ret=d.cash_ret[:cut],
    )
    part = target_weights(dc, PARAMS)
    assert np.array_equal(np.nan_to_num(full[:cut], nan=-1), np.nan_to_num(part, nan=-1))
    z_part, _, _ = signal(dc, PARAMS)
    assert np.allclose(np.nan_to_num(z_full[:cut]), np.nan_to_num(z_part), rtol=0, atol=0)
