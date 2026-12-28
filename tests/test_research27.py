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
