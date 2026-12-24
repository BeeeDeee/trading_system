import numpy as np
import pytest

from qlab.research25 import engine, evaluate, features
from qlab.research25.data import HOUR_MS, crypto_calendar

COST = 1e-3


def bars_from(o, h, l, c, fund=None):
    o, h, l, c = (np.asarray(x, float) for x in (o, h, l, c))
    return o, h, l, c, (np.zeros(len(c)) if fund is None else np.asarray(fund, float))


def one(o, h, l, c, stop, atr, scheme, R=2.0, t_max=50, cost=COST, fund=None, e=1, xoff=None, fclose=None):
    o, h, l, c, f = bars_from(o, h, l, c, fund)
    pnl = np.zeros(len(c))
    xo = np.zeros(len(c), bool) if xoff is None else np.asarray(xoff, bool)
    fc = np.zeros(len(c), bool) if fclose is None else np.asarray(fclose, bool)
    net, gross, x, rsn, rk = engine.sim_trade(o, h, l, c, f, xo, fc, e, len(c), stop, atr, scheme, R, t_max,
                                              cost, pnl, True)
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


def test_regime_exit_at_next_open():
    # E6: regime off at close of bar 2 -> out at open of bar 3 (101), cost on entry and exit
    o, h, l, c = [99, 100, 100, 101, 104], [99, 100.5, 102, 101.5, 105], [99, 99.5, 99.5, 100.5, 103], \
        [99, 100, 101, 101, 104]
    net, gross, x, rsn = one(o, h, l, c, 95, 1.0, 6, xoff=[0, 0, 1, 0, 0])
    assert rsn == engine.R_REGIME and x == 3
    assert gross == pytest.approx(0.01)
    assert net == pytest.approx(0.01 - COST - COST * 1.01)
    # schemes without a regime exit ignore xoff
    net5, _, x5, rsn5 = one(o, h, l, c, 95, 1.0, 5, t_max=4, xoff=[0, 0, 1, 0, 0])
    assert rsn5 == engine.R_TIME and x5 == 4


def test_half_regime_takes_half_at_1r_then_regime_exit():
    # E8: risk 2 (stop 98), +1R = 102 hit in bar 1, rest out at open of bar 3 after regime off at close 2
    o, h, l, c = [99, 100, 101, 103, 103], [99, 102.5, 103, 103.5, 104], [99, 99.5, 100.5, 102.5, 102], \
        [99, 101, 103, 103, 103]
    net, gross, x, rsn = one(o, h, l, c, 98, 1.0, 8, cost=0.0, xoff=[0, 0, 1, 0, 0])
    assert rsn == engine.R_REGIME and x == 3
    assert gross == pytest.approx(0.5 * 0.02 + 0.5 * 0.03)


def test_trail3_uses_three_atr():
    # E7: atr 1, max close 106 at bar 2 -> stop 103 from bar 3; bar 3 low 102.9 -> out at 103
    o, h, l, c = [99, 100, 103, 105, 105], [99, 103.5, 106.5, 105.5, 106], [99, 99.5, 102.5, 102.9, 104], \
        [99, 103, 106, 105, 105]
    net, gross, x, rsn = one(o, h, l, c, 97, 1.0, 7, cost=0.0)
    assert rsn == engine.R_TRAIL and x == 3
    assert gross == pytest.approx(0.03)


def test_half_be_moves_stop_to_entry():
    # E10 R=3: risk 2, half at 102 in bar 1, stop of the rest -> 100 from bar 2, bar 2 low 99.8 -> out at 100
    o, h, l, c = [99, 100, 101, 100.5], [99, 102.2, 101.5, 101], [99, 99.5, 99.8, 100], [99, 101, 100.5, 100.5]
    net, gross, x, rsn = one(o, h, l, c, 98, 1.0, 10, R=3.0, cost=0.0)
    assert rsn == engine.R_BE and x == 2
    assert gross == pytest.approx(0.5 * 0.02)


def test_forced_close_at_bar_close():
    o, h, l, c = [99, 100, 100, 101, 104], [99, 100.5, 102, 101.5, 105], [99, 99.5, 99.5, 100.5, 103], \
        [99, 100, 101, 101, 104]
    net, gross, x, rsn = one(o, h, l, c, 95, 1.0, 7, fclose=[0, 0, 1, 0, 0])
    assert rsn == engine.R_FORCED and x == 2
    assert net == pytest.approx(0.01 - COST - COST * 1.01)


def test_eve_days_is_trading_day_before_release():
    from qlab.research25 import data
    days = np.array(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"], "datetime64[D]")
    earn = np.array(["2024-01-04", "2024-01-06", "2024-01-02"], "datetime64[D]")   # Sat -> Mon 8th
    assert data.eve_days(days, earn).tolist() == [False, True, False, True, False]


def test_grid_x_is_the_extension_only():
    assert len(evaluate.GRID) == 432
    assert len(evaluate.GRID_X) == 5 * 6 * 6 * 18 - 432
    assert not set(evaluate.GRID) & set(evaluate.GRID_X)
    assert len(evaluate.BY_KEY) == 5 * 6 * 6 * 18


def test_run_signals_blocks_while_in_position():
    n = 40
    c = np.full(n, 100.0)
    o, h, l = c.copy(), c + 0.1, c - 0.1
    sig = np.array([2, 5, 20])
    z = np.zeros(n, bool)
    te, tx, net, *_ = engine.run_signals(o, h, l, c, np.zeros(n), z, z, sig, np.full(3, 90.0), np.ones(n), 5,
                                         0.0, 10, 0.0)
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


def synthetic_rth(n_days=520, seed=0):
    """RTH bars on a weekday calendar with an early close every 37th day (weekly groups, 4- and 7-bar days)."""
    from qlab.research25 import data
    days = np.arange(np.datetime64("2019-01-02"), np.datetime64("2019-01-02") + np.timedelta64(2 * n_days, "D"))
    days = days[np.is_busday(days)][:n_days]
    cal = [{"date": str(d), "open": "09:30", "close": "13:00" if i % 37 == 5 else "16:00"}
           for i, d in enumerate(days)]
    sl = data.rth_slots(cal)
    n = len(sl["start"])
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0002, 0.006, n) + 0.002 * np.sin(np.arange(n) / 150)
    c = 100 * np.exp(np.cumsum(r))
    o = np.r_[100, c[:-1]] * (1 + rng.normal(0, 0.002, n))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.002, n)))
    l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.002, n)))
    b = {"t_ms": sl["start"], "o": o, "h": h, "l": l, "c": c, "real": rng.random(n) > 0.01, "fund": np.zeros(n),
         "date": sl["date"], "day_idx": sl["day_idx"], "week": sl["week"], "m_last": sl["m_last"],
         "h_last": sl["h_last"]}
    b.update(data.rth_calendar(b))
    return b


def _all_signals(b):
    f = features.compute(b, 240 if b["h_id"][0] > 10_000 else 140)
    ok = np.ones(len(b["c"]), bool)
    out = {}
    for hk in features.H_KINDS:
        for ck in features.C_KINDS:
            for sk in features.S_KINDS:
                t, s = features.signals(f, b, hk, ck, sk, ok)
                out[(hk, ck, sk)] = (t, s)
    return out


@pytest.mark.parametrize("kind", ["crypto", "rth"])
def test_signals_are_point_in_time(kind):
    b = synthetic_crypto() if kind == "crypto" else synthetic_rth()
    full = _all_signals(b)
    n_sig = sum(len(t) for t, _ in full.values())
    assert n_sig > 200
    rng = np.random.default_rng(1)
    # cuts on signal bars of every S kind (a one-bar leak only shows at the cut bar itself) plus fixed ones
    last = np.flatnonzero(b["h_last"])
    cuts = {24 * 70 + 5, int(last[len(last) // 2]), int(last[len(last) // 2]) - 1}
    for sk in features.S_KINDS:
        sig = np.unique(np.concatenate([t for (hk, ck, s), (t, _) in full.items() if s == sk]))
        cuts |= set(rng.choice(sig[sig < len(b["c"]) - 2], 6, replace=False).tolist())
    # a group treated as complete one bar early would leak the group's last bar: cut just before group ends
    allsig = np.unique(np.concatenate([t for t, _ in full.values()]))
    n = len(b["c"])
    for gid in ("m_id", "h_id"):                       # group ends from the ids, not from the flags under test
        end = np.flatnonzero(np.r_[b[gid][1:] != b[gid][:-1], True])
        pre = np.intersect1d(allsig, np.r_[end - 1, end - 2])
        cuts |= set(pre[pre < n - 2].tolist())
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


@pytest.mark.parametrize("kind", ["crypto", "rth"])
def test_last_flags_mark_group_ends(kind):
    b = synthetic_crypto() if kind == "crypto" else synthetic_rth()
    for gid, last in (("m_id", "m_last"), ("h_id", "h_last")):
        assert np.all(np.diff(b[gid]) >= 0)
        assert np.array_equal(b[last], np.r_[b[gid][1:] != b[gid][:-1], True]), (kind, last)


def test_htf_uses_only_complete_groups_rth():
    b = synthetic_rth()
    _, _, gc, gi, comp = features.groups(b["h_id"], b["h_last"], b["h"], b["l"], b["c"])
    assert np.all(comp[b["h_last"]] == gi[b["h_last"]]) and np.all(comp[~b["h_last"]] == gi[~b["h_last"]] - 1)
    wk = gi[-1] - 1                                                        # weekly close = last bar of the week
    assert gc[wk] == b["c"][np.flatnonzero(gi == wk)[-1]]
    assert features.compute(b, 140).avail.sum() > 1000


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


def test_regime_exit_variants_leave_after_regime_off():
    from qlab.research25.data import CRYPTO
    bs = {s: synthetic_crypto(seed=i) for i, s in enumerate(CRYPTO.assets)}
    window = (np.datetime64(bs["BTCUSDT"]["date"][24 * 60], "D").astype(object),
              np.datetime64(bs["BTCUSDT"]["date"][-1], "D").astype(object))
    assets = evaluate.prepare(CRYPTO, bs, window)
    pools = evaluate.RandomPools(assets)
    n_regime = 0
    for hk in ("H4", "H5"):
        v = evaluate.Variant(hk, "C5", "S6", "E6", 0.0)
        assert evaluate.hold(CRYPTO, v) == CRYPTO.t_long
        trades, _ = evaluate.run_trades(assets, v, 0.0, evaluate.hold(CRYPTO, v))
        for a, tr in zip(assets, trades):
            on = a.feats.regime[hk] & a.feats.avail
            assert on[tr["entry"] - 1].all()
            rg = tr["reason"] == engine.R_REGIME
            n_regime += int(rg.sum())
            assert (~on[tr["exit"][rg] - 1]).all()                      # regime off at the close before exit
            held = np.concatenate([np.arange(e, x - 1) for e, x in zip(tr["entry"][rg], tr["exit"][rg])]
                                  + [np.zeros(0, int)])
            assert on[held].all()                                        # and on at every earlier close
        r = pools.null(v, trades, 0.0, evaluate.hold(CRYPTO, v), n_runs=10)
        assert np.all(np.isfinite(r))
    assert n_regime > 5
    assert (features.compute(bs["BTCUSDT"], 240).regime["H4"] <= features.compute(bs["BTCUSDT"], 240).regime["H2"]).all()


# ------------------------------------------------------------------------------------------- RTH

def _ms(s):
    return int(np.datetime64(s, "ms").astype(np.int64))


def _rth_fixture():
    cal = [{"date": "2019-01-02", "open": "09:30", "close": "16:00"},      # EST (UTC-5)
           {"date": "2019-07-02", "open": "09:30", "close": "16:00"},      # EDT (UTC-4)
           {"date": "2019-07-03", "open": "09:30", "close": "13:00"},      # early close
           {"date": "2019-07-05", "open": "09:30", "close": "16:00"}]
    t, px = [], []

    def day(utc_open, n30, skip=()):
        a = _ms(utc_open)
        for k in range(-2, n30 + 2):                                       # one hour of extended session each side
            if k not in skip:
                t.append(a + k * 1_800_000)
                px.append(len(px) + 1.0)
    day("2019-01-02T14:30", 13)
    day("2019-07-02T13:30", 13, skip=(3,))                                 # 11:00 ET missing
    day("2019-07-03T13:30", 7)
    day("2019-07-05T13:30", 13, skip=(0, 1))                               # first hour missing
    p = np.array(px)
    raw = {"t_ms": np.array(t, np.int64), "o": p, "h": p + 0.5, "l": p - 0.5, "c": p + 0.25, "v": np.ones(len(p))}
    return cal, raw


def test_rth_aggregation_by_hand():
    from qlab.research25 import data
    cal, raw = _rth_fixture()
    s = data.rth_slots(cal)
    assert len(s["start"]) == 7 + 7 + 4 + 7
    assert s["start"][0] == _ms("2019-01-02T14:30") and s["end"][6] == _ms("2019-01-02T21:00")
    assert s["start"][7] == _ms("2019-07-02T13:30")
    assert s["end"][17] - s["start"][17] == 1_800_000 and s["end"][17] == _ms("2019-07-03T17:00")
    assert list(np.flatnonzero(s["m_last"])) == [6, 13, 17, 24]
    assert list(np.flatnonzero(s["h_last"])) == [6, 24]                    # Wed 2 Jan; Fri 5 Jul ends that week
    b = data.aggregate_rth(raw, s)
    # day 1: 30m prices 1..17 with 2 pre-market bars -> RTH 30m bars are px 3..15
    assert b["o"][0] == 3 and b["c"][0] == 4.25 and b["h"][0] == 4.5 and b["l"][0] == 2.5
    assert b["o"][6] == 15 and b["c"][6] == 15.25 and b["real"][:7].all()  # 15:30-16:00 is one 30m bar
    # day 2 (px 18..33, 11:00 missing): slot 10:30 has only the 10:30 bar
    assert not b["real"][8] and b["o"][8] == b["c"][8] - 0.25 and b["n30"][8] == 1
    # early close: 4 slots, the 13:00 after-hours bar is dropped
    assert b["n30"][14:18].tolist() == [2, 2, 2, 1]
    assert b["c"][17] == raw["c"][np.searchsorted(raw["t_ms"], _ms("2019-07-03T16:30"))]
    # day 4: empty first slot carries the previous close
    assert not b["real"][18] and b["n30"][18] == 0
    assert b["o"][18] == b["h"][18] == b["l"][18] == b["c"][18] == b["c"][17]


def test_blackout_days_window_and_weekend_filing():
    from qlab.research25 import data
    days = np.arange(np.datetime64("2020-01-06"), np.datetime64("2020-02-01"))
    days = days[np.is_busday(days)]
    bad = data.blackout_days(days, np.array(["2020-01-17", "2020-01-25"], "datetime64[D]"))   # Fri, Sat
    on = set(days[bad].astype(str))
    assert on >= {"2020-01-10", "2020-01-16", "2020-01-17", "2020-01-20"}
    assert "2020-01-09" not in on                                           # E-6 is allowed
    assert {"2020-01-27", "2020-01-28"} <= on and "2020-01-29" not in on   # Sat filing -> Mon 27 = E


def test_rth_load_shifts_blackout_to_fill_bar(tmp_path, monkeypatch):
    from qlab.research25 import alpaca, data
    monkeypatch.chdir(tmp_path)
    cal, raw = _rth_fixture()
    cal = cal + [{"date": f"2019-07-{d:02d}", "open": "09:30", "close": "16:00"} for d in range(8, 13)]
    monkeypatch.setattr(alpaca, "load_calendar", lambda snap: cal)
    monkeypatch.setattr(alpaca, "load_raw", lambda snap, sym: raw)
    data.build_rth("snap", "XX")
    earn = {"XX": np.array(["2019-07-11"], "datetime64[D]")}
    d = data._load_rth(data.STOCKS, "snap", "XX", None, earn)
    # days 2 Jan, 2 Jul, 3 Jul, 5 Jul, 8..12 Jul (no bars, carried); E = 11 Jul, E-5 = 3 Jul
    assert len(d["c"]) == 25 + 35 and not d["real"][25:].any()
    assert not d["blackout"][:13].any()
    assert d["blackout"][13]                                                # last bar of 2 Jul fills on 3 Jul
    assert d["blackout"][14:59].all() and not d["blackout"][59]            # last bar has no fill bar
    assert (d["m_id"] == d["day_id"]).all() and d["h_id"][0] != d["h_id"][7]
    assert np.flatnonzero(d["fclose"]).tolist() == [45]                    # last bar of 10 Jul, the day before E


# ------------------------------------------------------------------------------------------- layer 2

def test_evt_blocks_event_day_and_trading_day_before():
    from qlab.research25 import layer2
    days = np.array(["2019-07-01", "2019-07-02", "2019-07-03", "2019-07-05", "2019-07-08"], "datetime64[D]")
    bl = layer2.blocked_days(np.array(["2019-07-05"], "datetime64[D]"), days)   # NFP after the 4 Jul holiday
    assert set(bl.astype(str)) == {"2019-07-03", "2019-07-05"}
    t = np.array([_ms("2019-07-02T19:30"), _ms("2019-07-02T20:30"), _ms("2019-07-03T13:30"),
                  _ms("2019-07-08T13:30")], np.int64)
    blk = layer2.evt_block({"t_ms": t}, bl)
    assert blk.tolist() == [False, True, False, False]       # signal at 15:30 ET on 2 Jul fills on 3 Jul


@pytest.mark.parametrize("kind", ["crypto", "rth"])
def test_ml_features_are_point_in_time(kind):
    from qlab.research25 import layer2
    from qlab.research25.data import CRYPTO, ETF
    b = synthetic_crypto() if kind == "crypto" else synthetic_rth()
    book = CRYPTO if kind == "crypto" else ETF
    ev = np.arange(b["date"][0], b["date"][-1] + np.timedelta64(30, "D"), np.timedelta64(9, "D"))

    def mat(bb):
        f = features.compute(bb, book.sigma_window)
        ok = np.ones(len(bb["c"]), bool)
        a = evaluate.Asset("X", bb, f, ok, ok)
        stop = bb["c"] - 2 * f.atr
        return layer2.ml_matrix(a, book, "H1", ev, stop)

    full = mat(b)
    assert np.isfinite(full[-500:]).mean() > 0.9
    rng = np.random.default_rng(3)
    for cut in rng.choice(np.arange(1500, len(b["c"]) - 2), 6, replace=False):
        tr = mat({k: v[:cut + 1] for k, v in b.items()})
        assert np.allclose(full[:cut + 1], tr, equal_nan=True), cut


def test_ml_training_uses_only_resolved_trades(monkeypatch):
    import lightgbm
    from qlab.research25 import layer2
    from qlab.research25.data import CRYPTO
    b = synthetic_crypto(n_hours=24 * 900)
    b["t_ms"] = b["t_ms"] - b["t_ms"][0] + _ms("2019-01-01T00:00")
    b.update(crypto_calendar(b["t_ms"]))
    f = features.compute(b, 240)
    ok = np.r_[b["real"][:-1] & b["real"][1:], False]
    a = evaluate.Asset("X", b, f, ok, ok)
    v = evaluate.Variant("H1", "C3", "S1", "E5", 0.0)
    seen = []

    class Fake:
        def __init__(self, **kw):
            pass

        def fit(self, X, y):
            seen.append(len(y))
            return self

        def predict_proba(self, X):
            return np.column_stack([np.zeros(len(X)), np.ones(len(X))])

    monkeypatch.setattr(lightgbm, "LGBMClassifier", Fake)
    monkeypatch.setattr(layer2, "MIN_TRAIN", 5)
    masks, info = layer2.ml_masks([a], CRYPTO, v, np.array(["2030-01-01"], "datetime64[D]"))
    rule, _ = evaluate.run_trades([a], v, CRYPTO.cost, CRYPTO.t_max)
    yrs = b["date"].astype("datetime64[Y]").astype(int) + 1970
    sig, ex = rule[0]["entry"] - 1, rule[0]["exit"]
    for Y, d in info["years"].items():
        first = np.searchsorted(yrs, Y)
        assert d["train"] == int(((sig <= first - 1 - CRYPTO.t_max) & (ex < first)).sum())
    assert seen == [d["train"] for d in info["years"].values() if d["model"]]
    t, _ = features.signals(f, b, "H1", "C3", "S1", ok)
    assert not masks[0][t[yrs[t] < info["first_year"]]].any() and masks[0][t[yrs[t] >= info["first_year"]]].all()


def test_frozen_model_roundtrip_predicts_the_same(tmp_path):
    import lightgbm as lgb
    from qlab.research25 import layer2
    from qlab.research25.data import CRYPTO
    b = synthetic_crypto(n_hours=24 * 900)
    f = features.compute(b, 240)
    ok = np.r_[b["real"][:-1] & b["real"][1:], False]
    a = evaluate.Asset("X", b, f, ok, ok)
    v = evaluate.Variant("H1", "C1", "S4", "E5", 0.0)
    ev = np.array(["2030-01-01"], "datetime64[D]")
    model, base, n = layer2.train_final([a], CRYPTO, v, ev)
    assert n > 30 and 0 < base < 1
    p = tmp_path / "m.txt"
    model.booster_.save_model(str(p))
    t, stop = features.signals(f, b, "H1", "C1", "S4", ok)
    sf = np.full(len(b["c"]), np.nan)
    sf[t] = stop
    X = layer2.ml_matrix(a, CRYPTO, "H1", ev, sf)[t]
    assert np.allclose(model.predict_proba(X)[:, 1], lgb.Booster(model_file=str(p)).predict(X), atol=1e-12)
    m = layer2.masks_from_model([a], CRYPTO, v, ev, lgb.Booster(model_file=str(p)), base)[0]
    assert np.array_equal(np.flatnonzero(m), t[model.predict_proba(X)[:, 1] > base])
