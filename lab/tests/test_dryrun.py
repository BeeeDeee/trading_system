"""`lab try`: the Builder's G0 on a synthetic market, without real data."""

import numpy as np
import pytest

from lab.framework import agents, dryrun, invocations

from .conftest import submit

MOMENTUM = '''
import numpy as np
from lab.framework.api import only_on, period_starts, total_return_index, trailing_return
PARAMS = {"lookback_days": 252, "top_n": 3}
def target_weights(data, params):
    mom = np.where(data.listed, trailing_return(total_return_index(data), params["lookback_days"], 21), np.nan)
    w = np.zeros(data.shape)
    for t in range(len(w)):
        ok = np.flatnonzero(np.isfinite(mom[t]))
        if len(ok) >= params["top_n"]:
            w[t, ok[np.argsort(-mom[t, ok])[: params["top_n"]]]] = 1.0 / params["top_n"]
    return only_on(period_starts(data.dates, "M"), w)
'''
PEEK = MOMENTUM.replace("total_return_index(data)", "np.roll(total_return_index(data), -30, axis=0)")
TEST = '''
from lab.framework.data import synthetic
from strategy import target_weights, PARAMS
def test_shape():
    v = synthetic().columns(["S00", "S01", "S02", "S03"])
    assert target_weights(v, dict(PARAMS, top_n=2)).shape == v.shape
'''


@pytest.fixture
def workspace(lab, card):
    hid = submit(lab, card)
    inv = invocations.start(lab, "builder", hid, task="implement")
    return inv.workspace


def write(ws, strategy, test=TEST):
    (ws / "strategy" / "strategy.py").write_text(strategy)
    if test is not None:
        (ws / "strategy" / "test_strategy.py").write_text(test)


def test_builder_workspace_has_gates(workspace):
    assert (workspace / "gates.yaml").exists() and (workspace / "card.yaml").exists()


def test_faithful_strategy_is_ready(workspace):
    write(workspace, MOMENTUM)
    ok, lines = dryrun.run(workspace)
    assert ok, "\n".join(lines)
    text = "\n".join(lines)
    assert "passed" in text and "grid neighbors: 8" in text and "one_way_turnover_per_year" in text
    assert "sharpe" not in text.lower() and "cagr" not in text.lower()   # no performance on any data


def test_lookahead_fails_on_synthetic_data(workspace):
    write(workspace, PEEK)
    ok, lines = dryrun.run(workspace)
    assert not ok and any("g0_lookahead" in x for x in lines)


def test_missing_tests_and_forbidden_test_imports(workspace):
    write(workspace, MOMENTUM, test=None)
    ok, lines = dryrun.run(workspace)
    assert not ok and any("none found" in x for x in lines)
    write(workspace, MOMENTUM, test="import os\ndef test_x():\n    assert os\n")
    ok, lines = dryrun.run(workspace)
    assert not ok and any("static rules" in x for x in lines)


def test_synthetic_view_follows_the_card(card):
    from lab.framework import catalog
    from lab.framework.paths import LAB_DIR
    cat = catalog.load(LAB_DIR / "data" / "catalog.yaml")
    v = dryrun.synthetic_view(card, cat, seed=1)
    assert list(v.instruments) == card["universe"]["instruments"]
    assert str(v.dates[-1]) == "2020-12-31" and np.is_busday(v.dates).all()
    assert (~v.listed).any()                       # a late listing


def test_etf_close_drops_on_quarterly_distributions_while_total_return_keeps_them(card):
    from lab.framework import catalog
    from lab.framework.paths import LAB_DIR
    cat = catalog.load(LAB_DIR / "data" / "catalog.yaml")
    v = dryrun.synthetic_view(card, cat, seed=1)
    j = 0
    r = (1 + v.ret_co[1:, j]) * (1 + v.ret_oc[1:, j]) - 1
    p = v.close[1:, j] / v.close[:-1, j] - 1
    gap = np.nan_to_num(r - p)
    assert (gap > 1e-3).sum() >= len(v.dates) // 63 - 2          # about one distribution a quarter
    assert (np.abs(gap) < 1e-9).mean() > 0.9                     # and none on the other days


def test_crypto_top_n_view_has_a_universe(card):
    from lab.framework import catalog
    from lab.framework.paths import LAB_DIR
    cat = catalog.load(LAB_DIR / "data" / "catalog.yaml")
    card = dict(card, asset_classes=["crypto_spot"], universe={"kind": "crypto_top_n", "n": 10},
                data_requirements=[{"dataset": "binance_spot_1d", "frequency": "1d", "period": ["2019-01-01", "2022-12-31"]}])
    v = dryrun.synthetic_view(card, cat, seed=1)
    assert v.universe is not None and v.universe.sum(axis=1).max() == 10
    assert v.delisting.any() and not np.is_busday(v.dates).all()


def test_event_flags_are_sparse_zero_one_in_the_synthetic_market(card):
    from lab.framework import catalog
    from lab.framework.paths import LAB_DIR
    cat = catalog.load(LAB_DIR / "data" / "catalog.yaml")
    cat["sec_8k_items"] = {**cat["sec_8k_item202"], "id": "sec_8k_items"}
    reqs = [{"dataset": "sharadar_sep", "frequency": "1d", "period": ["2005-01-03", "2020-12-31"]},
            {"dataset": "sec_8k_item202", "fields": ["ea_reaction_day"], "frequency": "event", "period": ["2005-01-03", "2020-12-31"]},
            {"dataset": "sec_8k_items", "fields": ["nonearn_8k_reaction_day"], "frequency": "event", "period": ["2005-01-03", "2020-12-31"]}]
    card = dict(card, asset_classes=["us_equity"], universe={"kind": "liq_n", "n": 30}, data_requirements=reqs)
    v = dryrun.synthetic_view(card, cat, seed=1)
    for f in ("ea_reaction_day", "nonearn_8k_reaction_day"):
        x = v.extras[f]
        assert set(np.unique(x[np.isfinite(x)])) == {0.0, 1.0}
        assert 0.003 < np.nanmean(x) < 0.03                    # sparse: a few events a year, not noise on 0-10


def test_builder_definition():
    s = agents.spec("builder")
    assert "try" in s.lab_verbs and "check" not in s.lab_verbs and "WebSearch" not in s.tools


def test_synthetic_market_cards_get_the_generator_with_its_series():
    import yaml
    from lab.framework.data import SYNTHETIC_DATASET
    from lab.framework.paths import LAB_DIR
    card = yaml.safe_load((LAB_DIR / "canaries" / "positive" / "card.yaml").read_text())
    v = dryrun.synthetic_view(card, {"synthetic_market": SYNTHETIC_DATASET}, seed=0)
    assert "signal" in v.series and str(v.dates[-1]) < SYNTHETIC_DATASET["holdout_from"]


def test_synthetic_views_for_stocks_and_perps(card):
    from lab.framework import catalog
    from lab.framework.paths import LAB_DIR
    cat = catalog.load(LAB_DIR / "data" / "catalog.yaml")
    stocks = dict(card, asset_classes=["us_equity"], universe={"kind": "liq_n", "n": 200},
                  data_requirements=[{"dataset": "sharadar_sep", "frequency": "1d"}])
    v = dryrun.synthetic_view(stocks, cat, seed=2)
    assert all(i.startswith("E") for i in v.instruments) and v.universe.sum(axis=1).max() == 40
    assert {"liq_rank", "alt_universe", "sp500_member"} <= set(v.extras) and v.delisting.sum() == 2
    perps = dict(card, asset_classes=["crypto_perp"], universe={"kind": "instruments", "instruments": ["BTCUSDT.P", "ETHUSDT.P", "SOLUSDT.P"]},
                 data_requirements=[{"dataset": "binance_perp_1d", "frequency": "1d"}])
    v = dryrun.synthetic_view(perps, cat, seed=2)
    assert {"funding", "funding_paid", "basis"} <= set(v.extras)


def test_synthetic_daily_perps_contain_instruments_named_by_the_strategy(card):
    # H-0081: a crypto_top_n card reads BTCUSDT.P as the market factor; the real view has it, lab try did not
    from lab.framework import catalog
    from lab.framework.paths import LAB_DIR
    cat = catalog.load(LAB_DIR / "data" / "catalog.yaml")
    top = dict(card, asset_classes=["crypto_perp"], universe={"kind": "crypto_top_n", "n": 20},
               data_requirements=[{"dataset": "binance_perp_1d", "frequency": "1d"}])
    src = 'BTC = "BTCUSDT.P"\n\n\ndef target_weights(data, params):\n    return data.ret_oc * 0 + data.col("ETHUSDT.P")\n'
    v = dryrun.synthetic_view(top, cat, seed=2, sources=(src,))
    assert {"BTCUSDT.P", "ETHUSDT.P"} <= set(v.instruments) and len(v.instruments) == 42
    assert "BTCUSDT.P" not in dryrun.synthetic_view(top, cat, seed=2).instruments
    assert v.extras["funding"].shape == v.shape                    # the named perps carry the perp extras too


def test_etf_core_next_to_a_stock_universe_is_inside_the_synthetic_universe(card):
    """H-0205: SPY named in data_requirements next to an sp500 universe. The real view (data.merge) gives a non-stock
    dataset universe = listed, so a weight on it passes G0; the synthetic one used to mark it outside on every row."""
    from lab.framework import catalog
    from lab.framework.paths import LAB_DIR
    cat = catalog.load(LAB_DIR / "data" / "catalog.yaml")
    both = dict(card, asset_classes=["us_equity", "us_etf"], universe={"kind": "sp500"},
                data_requirements=[{"dataset": "sharadar_sep", "frequency": "1d"},
                                   {"dataset": "sharadar_sfp", "frequency": "1d", "instruments": ["SPY"]}])
    v = dryrun.synthetic_view(both, cat, seed=2)
    spy, stocks = v.col("SPY"), [j for j, i in enumerate(v.instruments) if i.startswith("E")]
    assert (v.universe[:, spy] == v.listed[:, spy]).all() and v.universe[:, spy].mean() > 0.7
    assert v.universe[:, stocks].sum(axis=1).max() == 40            # the stock universe itself is unchanged


def test_stock_card_gets_the_signal_only_pair_of_a_per_instrument_series(card):
    """H-0277: a stock card reading BTCUSDT session returns had no series at all in lab try (no crypto instrument of
    its own), so a strategy that fails loudly on a missing series could not pass."""
    from lab.framework import catalog
    from lab.framework.paths import LAB_DIR
    cat = catalog.load(LAB_DIR / "data" / "catalog.yaml")
    c = dict(card, asset_classes=["us_equity"], universe={"kind": "liq_n", "n": 500},
             data_requirements=[{"dataset": "sharadar_sep", "frequency": "1d", "period": ["2017-03-01", "2020-12-31"]},
                                {"dataset": "binance_1h_features", "frequency": "1d", "instruments": ["BTCUSDT"],
                                 "fields": ["ret_asia"]}])
    v = dryrun.synthetic_view(c, cat, seed=3)
    assert {f"binance_1h_features.BTCUSDT.{f}" for f in ("ret_asia", "ret_europe", "ret_us")} <= set(v.series)
    assert np.isfinite(v.series["binance_1h_features.BTCUSDT.ret_asia"]).mean() > 0.8
