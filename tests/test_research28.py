import json

import numpy as np
import pytest

from qlab.research28 import engine as G, evaluate as E, flow as F, setup as S, xs as X

VS = S.variants()
EVENT = [v for v in VS if v["family"] not in ("SLOW", "XS")]
DAYS = 110                                             # ABS needs ~68 days of warm-up


def market(days=DAYS, seed=0, lo=0):
    """Synthetic 5m symbol: fat-tailed returns, taker flow related to them, spot, OI and book columns."""
    r = np.random.default_rng(seed)
    n = days * 288
    ret = r.standard_t(4, n) * 0.0015
    c = 100 * np.exp(np.cumsum(ret))
    o = np.concatenate([[100.0], c[:-1]])
    h, l = np.maximum(o, c) * (1 + r.random(n) * 1e-3), np.minimum(o, c) * (1 - r.random(n) * 1e-3)
    ar = np.convolve(r.normal(0, 1, n), np.ones(24) / 5, "same")
    share = np.clip(0.48 + 25 * ret + 0.05 * ar + r.normal(0, 0.05, n), 0.02, 0.98)
    qv = np.exp(r.normal(12, 0.6, n))
    real = np.ones(n, bool)
    gap = r.random(n) < 0.002
    gap[0] = False
    for i in np.flatnonzero(gap):
        real[i], qv[i] = False, 0.0
        o[i] = h[i] = l[i] = c[i] = c[i - 1]
    f = np.zeros(n)
    f[::96] = r.normal(1e-4, 2e-4, len(f[::96]))
    walk = lambda s: np.convolve(r.normal(0, 1, n), np.ones(48) / 48, "same") * s
    return {"o": o, "h": h, "l": l, "c": c, "qv": qv, "tbq": qv * share, "funding": f, "real": real, "member": np.ones(n, bool),
            "sqv": qv * 0.5, "stbq": qv * 0.5 * np.clip(share + r.normal(0, 0.1, n), 0, 1), "oi": 1e5 * np.exp(np.cumsum(r.normal(0, 1e-3, n))),
            "b1": walk(0.5), "b2": walk(0.4), "dep1": 1e8 * np.exp(walk(1.0)), "lo": lo, "s0": 0}


BASE = market()
ARR = [k for k, x in BASE.items() if isinstance(x, np.ndarray)]


def test_variant_list():
    assert len(VS) == 66 and len({v["id"] for v in VS}) == 66
    assert sum(S.BLOCK[v["family"]] == "A" for v in VS) == 54


@pytest.fixture(scope="module")
def full():
    f, out = F.Feat(BASE), {}
    for v in EVENT:
        for tw in (False, True):
            out[v["id"], tw] = F.signals(f, v, tw)
    return out


def assert_features_pit(cut):
    """Every feature behind the signals, on a cut at an hour end: truncated future = full history, nan included."""
    f, g = F.Feat(BASE), F.Feat({k: x[:cut] if isinstance(x, np.ndarray) else x for k, x in BASE.items()})
    for v in EVENT:
        for tw in (False, True):
            a, b = F.signals(f, v, tw), F.signals(g, v, tw)
            if "stop" in a:
                full_stop = F.signals(f, v, tw)["stop"][:cut]
                np.testing.assert_allclose(full_stop, b["stop"], rtol=1e-9)
    for a, b in ((x.resid(h) for x in (f, g)) for h in (1, 4, 24)):
        np.testing.assert_allclose(a[:cut], b, rtol=1e-7, atol=1e-7)
    for n in (288, 864, 2880, 5760):
        for mx in (False, True):
            np.testing.assert_allclose(f.ext(n, mx)[:cut], g.ext(n, mx))
    assert set(f.m) == set(g.m) and len(f.m) > 40
    for k, x in f.m.items():
        for a, b in zip(x if isinstance(x, tuple) else (x,), g.m[k] if isinstance(x, tuple) else (g.m[k],)):
            np.testing.assert_allclose(np.asarray(a[:cut], float), np.asarray(b, float), rtol=1e-7, atol=1e-7, err_msg=str(k))


@pytest.mark.parametrize("cut", [80 * 288 + 12, 100 * 288 + 132])
def test_features_point_in_time(cut):
    assert cut % 12 == 0
    assert_features_pit(cut)


@pytest.mark.parametrize("name", ["imb", "ret", "atr", "resid", "ext"])
def test_point_in_time_check_catches_one_bar_look_ahead(monkeypatch, name):
    good, step = getattr(F.Feat, name), 12 if name == "atr" else 1
    monkeypatch.setattr(F.Feat, name, lambda self, *a: np.concatenate([good(self, *a)[step:], np.full(step, np.nan)]))
    with pytest.raises(AssertionError):
        assert_features_pit(90 * 288 + 12)


@pytest.mark.parametrize("cut", [90 * 288 + 131, 100 * 288 + 12])
def test_event_signals_point_in_time(full, cut):
    r = np.random.default_rng(1)
    pert = {k: x.copy() if isinstance(x, np.ndarray) else x for k, x in BASE.items()}
    for k in ARR:
        if pert[k].dtype == bool:
            continue
        pert[k][cut:] *= np.exp(r.normal(0.3, 0.5, len(pert[k]) - cut))
    trunc = {k: x[:cut] if isinstance(x, np.ndarray) else x for k, x in BASE.items()}
    fp, ft = F.Feat(pert), F.Feat(trunc)
    for (i, tw), ref in full.items():
        v = next(x for x in EVENT if x["id"] == i)
        for f in (fp, ft):
            got = F.signals(f, v, tw)
            for k in ref:
                a, b = ref[k][:cut], got[k][:cut]
                if k == "stop":
                    on = ref["sig"][:cut] != 0
                    np.testing.assert_allclose(a[on], b[on], rtol=1e-9, err_msg=i)
                else:
                    assert np.array_equal(a, b), (i, tw, k)
    wp, wf = F.vol_weight(pert)[:cut], F.vol_weight(BASE)[:cut]
    np.testing.assert_allclose(wp, wf, rtol=1e-9)


def test_event_variants_fire_both_sides(full):
    """Every rule is reachable, and long/short follow the declared sides."""
    fired = {}
    for (i, tw), sg in full.items():
        s = sg["sig"][30 * 288:]
        v = next(x for x in EVENT if x["id"] == i)
        if v["sides"] == "LONG":
            assert not (s < 0).any()
        fired.setdefault(v["family"], 0)
        fired[v["family"]] += int((s != 0).sum()) if not tw else 0
    assert all(fired.values()), fired


def test_mirror_symmetry():
    """Mirroring prices and flow flips FMOM/ABS/STACK/BRK signals (no hidden long or short bias)."""
    m = {k: x.copy() if isinstance(x, np.ndarray) else x for k, x in BASE.items()}
    m["o"], m["c"] = 1e4 / BASE["o"], 1e4 / BASE["c"]
    m["h"], m["l"] = 1e4 / BASE["l"], 1e4 / BASE["h"]
    m["tbq"] = BASE["qv"] - BASE["tbq"]
    a, b = F.Feat(BASE), F.Feat(m)
    for v in EVENT:
        if v["family"] in ("FMOM", "ABS", "STACK", "BRK", "DIV") and v["sides"] == "LS":
            x, y = F.signals(a, v)["sig"], F.signals(b, v)["sig"]
            assert (x == -y).mean() > 0.9999, v["id"]


def test_zscore_matches_loop():
    x = np.random.default_rng(3).normal(size=400)
    x[50:60] = np.nan
    z = F.zscore(x, 100)
    for k in (90, 150, 399):
        w = x[max(0, k - 100):k]
        w = w[np.isfinite(w)]
        assert z[k] == pytest.approx((x[k] - w.mean()) / w.std(), rel=1e-9)
    assert np.isnan(z[70])


def test_trade_by_hand():
    d = {k: (x[:1440].copy() if isinstance(x, np.ndarray) else x) for k, x in BASE.items()}
    d["real"][:] = True
    w = np.full(1440, 0.5)
    a = G.Asset(d, w)
    sig = np.zeros(1440, np.int8)
    sig[299], sig[310], sig[299 + 288 * 2] = -1, 1, 1             # the second one falls into the first position
    b = a.trades({"sig": sig}, 24)
    assert list(b["e"]) == [300, 876] and list(b["x"]) == [588, 1164]
    day = np.zeros(5)
    tr = a.pnl(b, day)
    o, f = d["o"], d["funding"]
    exp = -0.5 * (o[588] / o[300] - 1) + 0.5 * sum(f[j] * o[j] for j in range(301, 589)) / o[300] - G.COST * 0.5 * (1 + o[588] / o[300])
    assert tr[0] == pytest.approx(exp, rel=1e-9)
    assert day.sum() == pytest.approx(tr.sum(), rel=1e-9)
    assert day[0] == 0 and day[1] != 0
    late = a.trades({"sig": sig}, 24, delay=3)
    assert list(late["e"]) == [303, 879] and list(late["x"]) == [591, 1167]


def test_stop_has_priority_and_target():
    n = 600
    c = np.full(n, 100.0)
    d = {"o": c.copy(), "h": c + 0.1, "l": c - 0.1, "c": c.copy(), "real": np.ones(n, bool), "member": np.ones(n, bool), "funding": np.zeros(n), "s0": 0, "lo": 0}
    d["h"][50], d["l"][50] = 103, 98.5                            # both hit: the stop wins
    d["h"][320] = 103
    sig, stop = np.zeros(n, np.int8), np.full(n, 99.0)
    sig[40], sig[300] = 1, 1
    b = G.Asset(d, np.ones(n)).trades({"sig": sig, "stop": stop}, 24)
    assert list(b["why"]) == [1, 2] and list(b["px"]) == [99.0, 102.0] and list(b["x"]) == [50, 320]


def test_null_keeps_side_month_duration():
    data = {"A": market(120, 5), "B": market(120, 6)}
    st = E.Study.__new__(E.Study)
    d = data["A"]
    st.block, st.uni, st.n, st.s0, st.rows = "A", "MAJ", 2, 0, len(d["c"])
    st.a, st.f = {s: G.Asset(x, F.vol_weight(x)) for s, x in data.items()}, {s: F.Feat(x) for s, x in data.items()}
    st.days = np.datetime64("2020-01-01") + np.arange(120)
    st.months = st.days.astype("datetime64[M]").astype(int) - 600
    v = next(x for x in VS if x["id"] == "FMOM_02")
    b = st.books(v)
    ref = b["A"][0]
    r = G.random_book(st.a["A"], ref, st.months, st.a["A"].pool(st.months), 7, np.zeros(st.rows // 12 + 2, bool))
    assert np.array_equal(r["x"] - r["e"], ref["x"] - ref["e"]) and np.array_equal(r["s"], ref["s"])
    assert np.array_equal(st.months[r["e"] // 288], st.months[ref["e"] // 288])
    x = st.null(v, b, 40)
    assert np.isfinite(x).all() and x.std() > 0
    thr = st.twin_threshold(v, len(ref["e"]) + len(b["B"][0]["e"]))
    assert abs(st.count(v, True, thr) - len(ref["e"]) - len(b["B"][0]["e"])) <= 3


def test_slow_point_in_time_and_exit():
    d = market(260, 9)
    cut = 230
    p = {k: x.copy() if isinstance(x, np.ndarray) else x for k, x in d.items()}
    for k in ("c", "qv", "tbq"):
        p[k][cut * 288:] *= 1.7
    for v in VS:
        if v["family"] == "SLOW":
            for tw in (False, True):
                for a, b in zip(F.slow_states(d, v, tw), F.slow_states(p, v, tw)):
                    assert np.array_equal(a[:cut], b[:cut])
    st = np.array([0, 1, 1, -1, -1, 0, 0], np.int8)
    d7 = {k: (x[:7 * 288] if isinstance(x, np.ndarray) else x) for k, x in d.items()}
    d7["real"] = np.ones(7 * 288, bool)
    b = G.Asset(d7, np.ones(7 * 288)).trades(F.slow_signal(st, 7 * 288), None)
    assert list(b["e"] // 288) == [2, 4] and list(b["x"] // 288) == [4, 6] and list(b["s"]) == [1, -1]


def _xs_panel(T=300, N=24, seed=0):
    r = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(r.normal(0, 0.03, (T, N)), 0))
    q = np.exp(r.normal(15, 0.5, (T, N)))
    p = {"o": np.vstack([np.full(N, 100.0), c[:-1]]), "c": c, "qv": q, "tbq": q * np.clip(r.normal(0.49, 0.03, (T, N)), 0, 1), "fund": np.zeros((T, N))}
    p["c"][200:, 3] = np.nan
    p["o"][201:, 3] = np.nan
    syms = [f"S{i}" for i in range(N)]
    mem = {f"{y}-{m:02d}": syms[:20] for y in (2020,) for m in range(1, 13)}
    return E.finish_panel(p, syms, mem)


def test_xs_point_in_time_neutral_and_null():
    p = _xs_panel()
    q = {k: p[k].copy() for k in ("o", "c", "qv", "tbq", "fund")}
    for k in ("c", "qv", "tbq"):
        q[k][250:] *= np.random.default_rng(1).uniform(0.5, 2, q[k][250:].shape)
    q = E.finish_panel({k: q[k] for k in ("o", "c", "qv", "tbq", "fund")}, [f"S{i}" for i in range(24)], {f"2020-{m:02d}": [f"S{i}" for i in range(20)] for m in range(1, 13)})
    for v in [x for x in VS if x["family"] == "XS"]:
        a, b = X.scores(p, v), X.scores(q, v)
        np.testing.assert_allclose(a[:250], b[:250], rtol=1e-9)
        rl = X.scores(p, v, True)
        r, n = X.run(p, v, a, p["member"], 100, 300, ret_l=rl)
        r2, _ = X.run(q, v, b, q["member"], 100, 300, ret_l=X.scores(q, v, True))
        np.testing.assert_allclose(r[:149], r2[:149], rtol=1e-9, atol=1e-15)
        assert n > 5 and np.isfinite(r).all()
    v = next(x for x in VS if x["id"] == "XS_01")
    flat = {**p, "ret_oo": np.full_like(p["ret_oo"], 0.01)}       # a common move earns nothing before cost
    assert abs(X.run(flat, v, X.scores(p, v), p["member"], 100, 150, cost_mult=0.0)[0]).max() < 1e-3
    assert E.null_xs(p, v, X.scores(p, v), X.scores(p, v, True), 100, 300, 5).std() > 0


def test_block_boundaries():
    from datetime import date
    with pytest.raises(S.VaultError):
        S.check_dev("A", date(2020, 1, 1), date(2023, 1, 1))
    with pytest.raises(S.VaultError):
        S.check_dev("C", date(2024, 12, 1), date(2025, 6, 1))


def test_final_statistics():
    r = np.random.default_rng(0)
    m, lo, hi = E.week_ci(r.normal(0.5, 1, 400), np.repeat(np.arange(40), 10))
    assert lo < m < hi and lo > 0.3
    i = E.block_index(500, 200, 21, r)
    assert i.shape == (200, 500) and 0.93 < ((np.diff(i, axis=1) % 500) == 1).mean() < 0.97
    x = r.normal(0, 1, 1500)
    good, none = E.alpha(0.5 * x + r.normal(0.15, 1, 1500), x), E.alpha(0.5 * x + r.normal(-0.02, 1, 1500), x)
    assert good["p"] < 0.01 and abs(good["beta"] - 0.5) < 0.1 and none["p"] > 0.1
    assert E.mean_ci(x + 1)[1] > 0.9
    assert E.holm({"a": 0.001, "b": 0.03, "c": 0.02}) == pytest.approx({"a": 0.05 / 3, "c": 0.025, "b": 0.05})
    assert E.holm({"a": 0.001, "b": 0.03, "c": 0.026})["b"] == 0            # step-down stops at the first failure


def test_xs_contributions_sum_to_portfolio():
    p = _xs_panel()
    v = next(x for x in VS if x["id"] == "XS_02")
    con = np.zeros((190, 24))
    r, _ = X.run(p, v, X.scores(p, v), p["member"], 100, 290, contrib=con)
    np.testing.assert_allclose(con.sum(1)[:-1], r[:-1], atol=1e-15)


def test_final_loader_needs_open_vault():
    with pytest.raises(S.VaultError):
        S.load_final("A", "MAJ", "not-a-hash", "none")
