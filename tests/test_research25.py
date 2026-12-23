import numpy as np
import pytest

from qlab.research25 import engine, evaluate, features
from qlab.research25.data import HOUR_MS, crypto_calendar

COST = 1e-3


def bars_from(o, h, l, c, fund=None):
    o, h, l, c = (np.asarray(x, float) for x in (o, h, l, c))
    return o, h, l, c, (np.zeros(len(c)) if fund is None else np.asarray(fund, float))


def one(o, h, l, c, stop, atr, scheme, R=2.0, t_max=50, cost=COST, fund=None, e=1):
    o, h, l, c, f = bars_from(o, h, l, c, fund)
    pnl = np.zeros(len(c))
    net, gross, x, rsn, rk = engine.sim_trade(o, h, l, c, f, e, len(c), stop, atr, scheme, R, t_max, cost,
                                              pnl, True)
    assert net == pytest.approx(pnl.sum())
    return net, gross, x, rsn


# ------------------------------------------------------------------------------------------- engine

def test_stop_before_target_in_same_bar():
    # entry 100 (open bar 1), stop 98, target 104; bar 1 touches both -> stop
    net, gross, x, rsn = one([99, 100, 100], [99, 105, 101], [99, 97, 99], [99, 100, 100], 98, 1.0, 0)
    assert rsn == engine.R_STOP and x == 1
    assert gross == pytest.approx(-0.02)
    assert net == pytest.approx(-0.02 - COST - COST * 0.98)


def test_gap_through_stop_fills_at_open():
    net, gross, x, rsn = one([99, 100, 95], [99, 100.5, 96], [99, 99.5, 94], [99, 100, 95], 98, 1.0, 0)
    assert rsn == engine.R_STOP and x == 2
    assert gross == pytest.approx(-0.05)


def test_min_risk_floor_moves_stop_down():
    # stop 99.9 is 0.1 below entry, ATR 1 -> floored to 99.5; low 99.6 does not stop out
    net, gross, x, rsn = one([99, 100, 100], [99, 100.2, 100.2], [99, 99.6, 99.6], [99, 100, 100], 99.9, 1.0,
                             5, t_max=2)
    assert rsn == engine.R_TIME and x == 2


def test_third_partial_then_target():
    # entry 100, stop 97 (risk 3), R=3 -> first third at 103, target 109
    o = [99, 100, 102, 104, 108]
    h = [99, 101, 103.5, 105, 110]
    l = [99, 99.5, 101, 103, 107]
    c = [99, 100.5, 103, 104.5, 109.5]
    net, gross, x, rsn = one(o, h, l, c, 97, 1.0, 1, R=3.0)
    assert rsn == engine.R_TARGET and x == 4
    assert gross == pytest.approx((1 / 3) * 0.03 + (2 / 3) * 0.09)
    assert net == pytest.approx(gross - COST - COST * (1 / 3) * 1.03 - COST * (2 / 3) * 1.09)


def test_breakeven_after_first_third():
    # E2: after the 103 fill the stop moves to 100 from the next bar; bar 3 dips to 99.9 -> exit at 100
    o = [99, 100, 102, 102]
    h = [99, 101, 103.5, 102.5]
    l = [99, 99.5, 101, 99.9]
    c = [99, 100.5, 102, 100]
    net, gross, x, rsn = one(o, h, l, c, 97, 1.0, 2, R=3.0)
    assert rsn == engine.R_BE and x == 3
    assert gross == pytest.approx((1 / 3) * 0.03)
    # E1 keeps the original stop and stays in
    _, _, x1, rsn1 = one(o, h, l, c, 97, 1.0, 1, R=3.0)
    assert rsn1 == engine.R_END and x1 == 3


def test_half_trail():
    # E3: half at +1R (risk 2 -> 102), trail = max close - 2 ATR (ATR 1): closes 103, 106 -> stop 104
    o = [99, 100, 101, 104, 105]
    h = [99, 101, 103.5, 106.5, 105]
    l = [99, 99.5, 100.5, 103.5, 103]
    c = [99, 100.5, 103, 106, 104]
    net, gross, x, rsn = one(o, h, l, c, 98, 1.0, 3)
    assert rsn == engine.R_TRAIL and x == 4
    assert gross == pytest.approx(0.5 * 0.02 + 0.5 * 0.04)


def test_ladder_and_time_exit():
    o = [99, 100, 101, 102]
    h = [99, 101.5, 102.5, 102.6]
    l = [99, 99.5, 100.5, 101.5]
    c = [99, 101, 102, 102.5]
    # risk 1 (stop 99, ATR 1 -> floor 99.5 is above 99, so stop stays 99): legs at 101 and 102, third open
    net, gross, x, rsn = one(o, h, l, c, 99, 1.0, 4, t_max=3)
    assert rsn == engine.R_TIME and x == 3
    assert gross == pytest.approx((0.01 + 0.02 + 0.025) / 3)


def test_funding_on_held_fraction_from_second_bar():
    o, h, l, c = [99, 100, 100, 100], [99, 100.1, 100.1, 100.1], [99, 99.9, 99.9, 99.9], [99, 100, 100, 100]
    net, gross, x, rsn = one(o, h, l, c, 95, 1.0, 5, t_max=3, cost=0.0, fund=[0.01, 0.01, 0.001, 0.002])
    assert net == pytest.approx(-0.003)


def test_run_signals_blocks_while_in_position():
    n = 40
    c = np.full(n, 100.0)
    o, h, l = c.copy(), c + 0.1, c - 0.1
    sig = np.array([2, 5, 20])
    te, tx, net, *_ = engine.run_signals(o, h, l, c, np.zeros(n), sig, np.full(3, 90.0), np.ones(n), 5, 0.0,
                                         10, 0.0)
    assert list(te) == [3, 21]
    assert list(tx) == [12, 30]


def test_regime_pnl_matches_close_to_close():
    c = np.array([100, 101, 102, 103, 102, 101.0])
    o = c.copy()
    on = np.array([True, True, True, False, False, False])
    p, trips = engine.regime_pnl(o, c, np.zeros(6), on, np.ones(6, bool), 0.0)
    assert trips == 1
    assert np.prod(1 + p) == pytest.approx(o[4] / o[1])


# ------------------------------------------------------------------------------------------- features

def synthetic_crypto(n_hours=24 * 160, seed=0):
    rng = np.random.default_rng(seed)
    t_ms = (np.int64(1_600_000_000_000 // HOUR_MS) + np.arange(n_hours, dtype=np.int64)) * HOUR_MS
    t_ms -= t_ms[0] % (24 * HOUR_MS)
    r = rng.normal(0.0002, 0.01, n_hours) + 0.004 * np.sin(np.arange(n_hours) / 200)
    c = 100 * np.exp(np.cumsum(r))
    o = np.r_[100, c[:-1]] * (1 + rng.normal(0, 0.001, n_hours))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.003, n_hours)))
    l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.003, n_hours)))
    b = {"t_ms": t_ms, "o": o, "h": h, "l": l, "c": c, "real": rng.random(n_hours) > 0.01,
         "fund": np.zeros(n_hours)}
    b.update(crypto_calendar(t_ms))
    return b


def _all_signals(b):
    f = features.compute(b, 240)
    ok = np.ones(len(b["c"]), bool)
    out = {}
    for hk in features.H_KINDS:
        for ck in features.C_KINDS:
            for sk in features.S_KINDS:
                t, s = features.signals(f, b, hk, ck, sk, ok)
                out[(hk, ck, sk)] = (t, s)
    return out


def test_signals_are_point_in_time():
    b = synthetic_crypto()
    full = _all_signals(b)
    n_sig = sum(len(t) for t, _ in full.values())
    assert n_sig > 200
    rng = np.random.default_rng(1)
    # cuts on signal bars of every S kind (a one-bar leak only shows at the cut bar itself) plus fixed ones
    cuts = {24 * 70 + 5, 24 * 100 + 23}
    for sk in features.S_KINDS:
        sig = np.unique(np.concatenate([t for (hk, ck, s), (t, _) in full.items() if s == sk]))
        cuts |= set(rng.choice(sig[sig < len(b["c"]) - 2], 6, replace=False).tolist())
    for cut in sorted(cuts):
        trunc = _all_signals({k: v[:cut + 1] for k, v in b.items()})
        pert = {k: v.copy() for k, v in b.items()}
        for k in ("o", "h", "l", "c"):
            pert[k][cut + 1:] *= rng.uniform(0.8, 1.2, len(b["c"]) - cut - 1)
        pert["h"] = np.maximum.reduce([pert["o"], pert["h"], pert["c"]])
        pert["l"] = np.minimum.reduce([pert["o"], pert["l"], pert["c"]])
        pert["real"][cut + 1:] = rng.random(len(b["c"]) - cut - 1) > 0.5
        pert_sig = _all_signals(pert)
        for key, (t, s) in full.items():
            for other in (trunc[key], pert_sig[key]):
                m, mo = t <= cut, other[0] <= cut
                assert np.array_equal(t[m], other[0][mo]), (key, cut)
                assert np.allclose(s[m], other[1][mo]), (key, cut)


def test_htf_uses_only_complete_groups():
    b = synthetic_crypto()
    f = features.compute(b, 240)
    _, _, gc, gi, comp = features.groups(b["h_id"], b["h_last"], b["h"], b["l"], b["c"])
    hour = b["t_ms"] // HOUR_MS
    assert np.all(comp[hour % 24 == 23] == gi[hour % 24 == 23])
    assert np.all(comp[hour % 24 != 23] == gi[hour % 24 != 23] - 1)
    assert gc[gi[-1] - 1] == b["c"][np.flatnonzero(gi == gi[-1] - 1)[-1]]
    assert f.avail.any()


def test_build_crypto_aggregation(tmp_path, monkeypatch):
    from qlab.research25 import data
    monkeypatch.chdir(tmp_path)
    n15 = 4 * 48
    t0 = data.epoch_ms(data.CRYPTO_GRID_START) // 900_000
    rng = np.random.default_rng(0)
    c = 100 + np.cumsum(rng.normal(0, 0.1, n15))
    o, h, l = c - 0.05, c + 0.2, c - 0.2
    real = np.ones(n15, bool)
    real[5] = False
    fund = np.full(n15, np.nan)
    fund[32] = 0.0001
    p = data.crypto_15m_path("snap", "XUSDT")
    p.parent.mkdir(parents=True)
    np.savez(p, t0=t0, o=o, h=h, l=l, c=c, real=real, funding=fund)
    with np.load(data.build_crypto("snap", "XUSDT")) as z:
        assert len(z["c"]) == 48
        assert z["o"][0] == o[0] and z["c"][0] == c[3] and z["h"][2] == h[8:12].max()
        assert not z["real"][1] and z["real"][2]
        assert z["fund"][8] == 0.0001 and z["fund"].sum() == 0.0001


# ------------------------------------------------------------------------------------------- null

def test_random_null_preserves_cells_and_runs_inside_asset():
    from qlab.research25.data import CRYPTO
    bs = {s: synthetic_crypto(seed=i) for i, s in enumerate(CRYPTO.assets)}
    window = (np.datetime64(bs["BTCUSDT"]["date"][24 * 60], "D").astype(object),
              np.datetime64(bs["BTCUSDT"]["date"][-1], "D").astype(object))
    assets = evaluate.prepare(CRYPTO, bs, window)
    pools = evaluate.RandomPools(assets)
    v = evaluate.Variant("H1", "C2", "S4", "E0", 2.0)
    trades, _ = evaluate.run_trades(assets, v, 0.0, CRYPTO.t_max)
    pool, ucell, start, count = pools.pools("H1")
    # every pooled bar is a regime bar of its asset and in its cell
    for ai, a in enumerate(assets):
        m = (pool >= pools.offset[ai]) & (pool < pools.offset[ai] + len(a.bars["c"]))
        t = pool[m] - pools.offset[ai]
        assert a.feats.regime["H1"][t].all() and a.entry_ok[t].all()
    r = pools.null(v, trades, 0.0, CRYPTO.t_max, n_runs=20)
    r2 = pools.null(v, trades, 0.0, CRYPTO.t_max, n_runs=20)
    assert np.all(np.isfinite(r)) and np.array_equal(r, r2)
