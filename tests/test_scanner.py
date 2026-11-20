"""Pullback scanner (qlab.scanner): rule parity with research 19 H2 indicators, point in time, parsing, rendering."""

from datetime import datetime

import numpy as np

from qlab.research19.signals import rsi_wilder, sma
from qlab.scanner import fetch, render, rules


def _series(T=400, seed=1):
    rng = np.random.default_rng(seed)
    return np.cumprod(1 + rng.normal(0.0005, 0.015, T)) * 100


def test_indicators_match_research19():
    P = _series()
    ind = rules.indicators(P)
    v = np.ones((len(P), 1), bool)
    np.testing.assert_allclose(ind["rsi2"], rsi_wilder(P[:, None], v, 2)[:, 0], equal_nan=True)
    np.testing.assert_allclose(ind["sma200"], sma(P[:, None], v, 200)[:, 0], equal_nan=True)


def test_point_in_time():
    P = _series()
    full = rules.indicators(P)
    for t in (250, 320, 399):
        cut = rules.indicators(P[:t + 1])
        for k, v in cut.items():
            np.testing.assert_allclose(v[t], full[k][t], equal_nan=True, err_msg=k)
    # the rule book up to t does not depend on later prices
    a = rules.rule_book(rules.indicators(P[:301]))
    b = [x for x in rules.rule_book(full) if x["entry"] <= 300]
    assert [x["entry"] for x in a] == [x["entry"] for x in b]


def test_rule_book_entries_satisfy_rule_and_exits():
    P = _series(T=2000, seed=7)
    ind = rules.indicators(P)
    book = rules.rule_book(ind)
    assert book
    for x in book:
        e = x["entry"]
        assert ind["rsi2"][e] < 10 and P[e] > ind["sma200"][e]
        if x["exit"] is not None:
            assert 0 < x["exit"] - e <= rules.MAX_HOLD
            assert x["reason"] == "time" or P[x["exit"]] > ind["sma5"][x["exit"]]


def test_snapshot_event_today():
    P = np.r_[np.linspace(100, 200, 300), [195]]       # uptrend, then one down day -> RSI(2) ~ 6
    d = np.arange(len(P)).astype("datetime64[D]")
    s = rules.snapshot(d, P)
    assert s["uptrend"] and s["rsi2"] < 10 and s["event"] == "entry" and s["position"]["bars"] == 0
    s2 = rules.snapshot(np.r_[d, d[-1] + 1], np.r_[P, 190.0])     # a second down day: still in the signal, no new event
    assert s2["event"] is None and s2["position"]["bars"] == 1


def test_klines_drop_unfinished_candle():
    day = 86_400_000
    rows = [[i * day, "0", "0", "0", str(100 + i), "0", (i + 1) * day - 1] for i in range(3)]
    d, c = fetch.parse_klines(rows, now_ms=2 * day + 5)
    assert list(c) == [100.0, 101.0] and str(d[-1]) == "1970-01-02"


def test_live_yahoo_bar_dropped():
    d = np.array(["2026-11-19", "2026-11-20"], dtype="datetime64[D]")
    assert fetch.finished(d, datetime(2026, 11, 20, 10, 0, tzinfo=fetch.NY)) == 1
    assert fetch.finished(d, datetime(2026, 11, 20, 17, 0, tzinfo=fetch.NY)) == 2
    assert fetch.finished(d, datetime(2026, 11, 21, 9, 0, tzinfo=fetch.NY)) == 2


def test_page_renders_without_tier_a():
    d = np.arange(300).astype("datetime64[D]")
    ok = {"asset": "AAA", **rules.snapshot(d, _series(300))}
    scan = {"run_at": "x", "alerts": ["a<b"], "regime": {}, "tier_a": None, "tier_a_error": "boom",
            "watchlist": {"stocks": [ok, {"asset": "BBB", "error": "HTTP 404"}], "crypto": []}}
    html = render.page(scan)
    assert "a&lt;b" in html and "AAA" in html and "chyba dat" in html and "<script" not in html
