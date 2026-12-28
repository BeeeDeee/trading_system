import numpy as np

from qlab.research26 import evaluate as E26, sleeves as SL
from qlab.research27 import holdout as H


def _perturbed(b):
    base = b.stream

    def stream(name, variant="base"):
        s = base(name, variant)
        x = s.excess.copy()
        x[s.dates >= np.datetime64(H.HOLD_START)] += 0.05 * np.sin(np.arange((s.dates >= np.datetime64(H.HOLD_START)).sum()))
        return SL.Stream(s.name, s.dates, x, s.exposure)
    return E26.Bundle(b.us_dates, b.us_cash, b.spy, b.ief, b.btc, stream, b.spy_above)


def test_candidates():
    c = H.candidates()
    assert len(c) == 13 and len({x["id"] for x in c}) == 13


def test_select_rule():
    dev = {"a": {"sharpe": 2.0, "lo": -0.1, "best_stream_sharpe": 0.5},
           "b": {"sharpe": 1.5, "lo": 0.2, "best_stream_sharpe": 1.6},
           "c": {"sharpe": 1.2, "lo": 0.1, "best_stream_sharpe": 1.0},
           "d": {"sharpe": 1.1, "lo": 0.3, "best_stream_sharpe": 0.9}}
    assert H.select(dev) == "c"
    assert H.select({"a": dev["a"]}) is None


def test_selection_ignores_holdout_rows():
    b = E26.synthetic()
    o1 = H.run(b, reps=200, n_random=20)
    o2 = H.run(_perturbed(b), reps=200, n_random=20)
    assert o1["selected"] == o2["selected"]
    for k in o1["dev"]:
        assert np.isclose(o1["dev"][k]["sharpe"], o2["dev"][k]["sharpe"])
    assert not np.isclose(o1["holdout_sharpe_all"]["S4/EW"], o2["holdout_sharpe_all"]["S4/EW"])


# ------------------------------------------------------------------------------------------- part B (paper)
from datetime import date  # noqa: E402

from qlab.data.panel import Panel  # noqa: E402
from qlab.research19 import setup as S19  # noqa: E402
from qlab.research27 import paper as PP  # noqa: E402


def _panel(dates, n, seed, vol):
    rng = np.random.default_rng(seed)
    T = len(dates)
    co, oc = rng.normal(0.0002, vol / 2, (T, n)), rng.normal(0.0002, vol, (T, n))
    ones = np.ones((T, n), bool)
    close = 100 * np.cumprod((1 + co) * (1 + oc), axis=0)
    return Panel(dates, np.arange(n, dtype=np.int64), co, oc, ones, ones, np.zeros((T, n), bool), close,
                 close * 1e6), close * rng.uniform(1e7, 1e9, n)


def _inputs(seed=0):
    us = np.busday_offset(np.datetime64("2021-01-04"), np.arange(900), roll="forward")
    cd = np.arange(np.datetime64("2021-01-01"), np.datetime64("2021-01-01") + 1300)
    pe, _ = _panel(us, len(S19.ALL_ETF), seed, 0.01)
    syms = ["BTCUSDT"] + [f"C{i}USDT" for i in range(29)]
    pc, qv = _panel(cd, len(syms), seed + 1, 0.03)
    return PP.Inputs(pe, np.full(len(us), 1e-4), list(S19.ALL_ETF), pc, qv, syms, np.full(len(cd), 1e-4))


def _cut(inp, d):
    """Inputs whose rows after day d are perturbed (future data changes)."""
    def pert(p, dates):
        m = dates > np.datetime64(d)
        co = np.asarray(p.ret_co).copy()
        co[m] += 0.02
        return Panel(p.dates, p.assets, co, p.ret_oc, p.tradable, p.listed, p.delisting, p.close_u, p.dollar_volume)
    qv = inp.qv.copy()
    qv[inp.c_dates > np.datetime64(d)] *= 3
    return PP.Inputs(pert(inp.pe, inp.us_dates), inp.cash_e, inp.tick, pert(inp.pc, inp.c_dates), qv, inp.syms,
                     inp.tbill_c)


def test_paper_point_in_time():
    inp = _inputs()
    t0, d = date(2023, 3, 1), date(2023, 9, 29)
    x1, _, _, dt = PP.p3(inp, t0, t0, t0)
    x2, *_ = PP.p3(_cut(inp, d), t0, t0, t0)
    k = int(np.searchsorted(dt, np.datetime64(d), side="right"))
    assert k > 100 and np.allclose(x1[:k], x2[:k], atol=1e-15)
    assert not np.allclose(x1[k + 5:], x2[k + 5:])


def test_paper_end_follows_crypto():
    inp = _inputs()
    b = PP.us_end(inp)
    assert inp.us_dates[b - 1] <= inp.c_dates[-1] and (b == len(inp.us_dates) or inp.us_dates[b] > inp.c_dates[-1])
    x, X, cash, dates = PP.p3(inp, date(2023, 3, 1), date(2023, 3, 1), date(2023, 3, 1))
    assert dates[-1] == inp.us_dates[b - 1] and X.shape == (len(dates), 3)


def test_paper_no_position_before_t0():
    inp = _inputs()
    t0 = date(2023, 3, 1)
    s = PP.tf_c(inp, t0)
    assert s.dates[0] == np.datetime64(t0)
    x, X, *_ = PP.p3(inp, t0, t0, date(2023, 2, 1))
    pre = int(np.searchsorted(inp.us_dates[inp.us_dates >= np.datetime64("2023-02-01")], np.datetime64(t0)))
    assert np.all(X[:pre] == 0)


def test_paper_months_and_looks():
    assert PP.last_complete_month(date(2026, 12, 28)) == "2026-11"
    assert PP.last_complete_month(date(2027, 1, 5)) == "2026-11"
    assert PP.last_complete_month(date(2027, 1, 8)) == "2026-12"
    assert PP.month_end("2027-02") == date(2027, 2, 28)
    cal = np.busday_offset(np.datetime64("2026-12-29"), np.arange(600), roll="forward")
    lk = PP.look_dates(cal, date(2026, 12, 29))
    assert lk[0] == date(2027, 12, 28) and lk[1] == date(2028, 12, 28) and lk[2] is None
    assert PP.look_dates(cal[:200], date(2026, 12, 29))[0] is None


def test_paper_decide():
    h = {"n_days": 250, "sharpe_x1": 1.0, "sharpe_x1.5": 0.8, "up90": 2.0, "p": 0.01}
    assert PP.decide(1, h) == "potvrzeno"
    assert PP.decide(1, h | {"p": 0.03}) == "konzistentni_nepotvrzeno"
    assert PP.decide(1, h | {"p": 0.03, "sharpe_x1.5": -0.1}) == "neprukazne"
    assert PP.decide(1, h | {"up90": -0.01}) == "zamitnuto"
    assert PP.decide(3, h | {"p": 0.03, "sharpe_x1": -0.1, "sharpe_x1.5": -0.2}) == "zamitnuto"
    assert PP.decide(3, h | {"p": 0.03}) == "nepotvrzeno"
    assert PP.decide(2, h | {"n_days": 100}) == "malo_dat"
