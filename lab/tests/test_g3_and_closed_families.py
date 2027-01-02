"""G3 against a risky benchmark (paired test), trial units per branch, and the limit on mined-out families."""

import json

import numpy as np
import pytest

from lab.framework import briefs, invocations, metrics
from lab.framework.blackboard import LabError
from lab.framework.invocations import check_card, stage
from lab.framework.states import S
from lab.framework.tick import tick

from .conftest import submit

T = 12 * 252


def books(rng, rho, excess, bench=0.45):
    z, e = rng.normal(size=T), rng.normal(size=T)
    return (rho * z + (1 - rho ** 2) ** 0.5 * e + (bench + excess) / 252 ** 0.5) * 0.01, (z + bench / 252 ** 0.5) * 0.01


def rate(rho, excess, runs=40, n_trials=12):
    rng = np.random.default_rng(3)
    w = metrics.recency_weights(np.datetime64("2005-01-01") + np.arange(T), 5)
    v = 1 / metrics.effective_n(w, T)
    return np.mean([metrics.deflated_sharpe_diff(*books(rng, rho, excess), n_trials, v, w, n_boot=150)["dsr"] >= 0.95
                    for _ in range(runs)])


def test_paired_g3_sees_a_real_edge_of_a_benchmark_like_book_and_no_false_one():
    assert rate(0.97, 0.45) >= 0.7          # the old test (absolute Sharpe, fixed benchmark) passed none of these
    assert rate(0.97, 0.0) <= 0.05
    assert rate(0.5, 0.0) <= 0.05


def test_paired_g3_hurdle_grows_with_trials_and_their_dispersion_and_refuses_the_benchmark_itself():
    r, b = books(np.random.default_rng(1), 0.95, 0.4)
    f = lambda n, k: metrics.deflated_sharpe_diff(r, b, n, k / T, n_boot=200)  # noqa: E731
    assert f(10, 1)["dsr"] > f(200, 1)["dsr"] and f(10, 1)["dsr"] > f(10, 4)["dsr"]
    same = metrics.deflated_sharpe_diff(b, b, 10, 1 / T, n_boot=50)
    assert same["dsr"] == 0.0 and same["sharpe_diff"] == 0.0


def add_trial(lab, hid, sharpe, gate_run=1):
    lab.con.execute("INSERT INTO trials (family, hypothesis_id, version, run_id, config_sha256, sharpe, n_obs, ts) "
                    "VALUES ('sector-momentum', ?, 1, ?, 'x', ?, 100, 'now')", (hid, gate_run, sharpe))


def variant(card, i, **kw):
    return dict(card, title=f"Variant {i} of an idea", signal={**card["signal"], "description": f"{i} " * 60}, **kw)


def test_trial_sharpes_are_not_mixed_across_bar_sizes(lab, card):
    ids = []
    for i, tf in enumerate(["1d", "15m", "5m"]):
        c = variant(card, i)
        c["signal"] = {**c["signal"], "timeframes": [tf]}
        ids.append(lab.create_hypothesis(c, "human"))
    for hid, s in zip(ids, (0.05, 0.004, 0.002)):
        add_trial(lab, hid, s)
    assert lab.family_trials("sector-momentum") == 3                        # every trial still counts in N
    assert lab.family_trial_sharpes("sector-momentum") == [0.05]
    assert lab.family_trial_sharpes("sector-momentum", "15m") == pytest.approx([0.004, 0.002 * 3 ** 0.5])
    assert lab.family_trial_sharpes("sector-momentum", "5m") == pytest.approx([0.004 / 3 ** 0.5, 0.002])


@pytest.fixture
def mined(lab, card):
    """Two tested hypotheses and a limit of two: sector-momentum is closed."""
    (lab.paths.lab / "budget.yaml").write_text("max_tested_per_family: 2\n")
    for i in range(2):
        hid = submit(lab, variant(card, i))
        assert briefs.closed_families(lab) == []
        run = lab.con.execute("INSERT INTO runs (hypothesis_id, version, gate, evaluator, code_sha256, started_at, status) "
                              "VALUES (?, 1, 'G1', 'stub', 'x', 'now', 'done')", (hid,)).lastrowid
        lab.con.execute("INSERT INTO gate_results (run_id, hypothesis_id, version, gate, passed, metrics_json, "
                        "thresholds_sha256, evaluator, ts) VALUES (?, ?, 1, 'G1', 0, '{}', 'x', 'stub', 'now')", (run, hid))
    return lab


def test_a_closed_family_is_named_in_the_brief_and_refused_before_sending(mined, card, tmp_path, monkeypatch):
    assert [(c["family"], c["tested"]) for c in briefs.closed_families(mined)] == [("sector-momentum", 2)]
    assert "sector-momentum" in briefs.next_task(mined)
    q = tmp_path / "queue.yaml"
    q.write_text("- {id: Q-1, title: t, text: x}\n")
    monkeypatch.setattr(briefs, "OWNER_QUEUE", q)
    ws = invocations.start(mined, "scout", None, task="propose").workspace
    new = variant(card, 7)
    (ws / "c.yaml").write_text(json.dumps(new))
    assert any("closed" in e for e in check_card(ws, "c.yaml")[0])
    with pytest.raises(LabError, match="closed"):
        stage(ws, "NEW_HYPOTHESIS", "system", None, {"card": new})
    with pytest.raises(LabError, match="closed"):                           # an invented queue id opens nothing
        stage(ws, "NEW_HYPOTHESIS", "system", None, {"card": dict(new, notes="owner_seed: Q-9")})
    assert stage(ws, "NEW_HYPOTHESIS", "system", None, {"card": dict(new, notes="owner_seed: Q-1")}) == 1
    assert stage(ws, "NEW_HYPOTHESIS", "system", None, {"card": dict(new, family="something-new")}) == 2


def test_the_tick_parks_a_scout_card_of_a_closed_family_but_not_the_owners(mined, card):
    hid = submit(mined, variant(card, 8), actor="scout")
    h = mined.hypothesis(hid)
    assert h["status"] == S.PARKED and h["reject_code"] == "family_closed"
    assert mined.hypothesis(submit(mined, variant(card, 9)))["status"] == S.DATA_READY       # owner's own card
    other = submit(mined, variant(card, 10, family="other-family"), actor="scout")
    assert mined.hypothesis(other)["status"] == S.DATA_READY


def test_no_limit_without_the_key(lab):
    assert briefs.closed_families(lab) == [] and "Closed families" not in briefs.next_task(lab)
