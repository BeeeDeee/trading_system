"""Wild Scout cards: how often they are asked for, what the mark demands, and the comparison with classic cards."""

import json

import pytest

from lab.framework import briefs, invocations, report
from lab.framework.blackboard import LabError
from lab.framework.invocations import check_card, stage

from .conftest import submit


def variant(card, i, **kw):
    return dict(card, title=f"Idea number {i}", family=f"family-{i}",
                signal={**card["signal"], "description": f"{i} " * 60}, **kw)


@pytest.fixture
def wlab(lab):
    (lab.paths.lab / "budget.yaml").write_text("wild_share: 0.4\n")
    return lab


def g1(lab, hid, passed, metrics):
    run = lab.con.execute("INSERT INTO runs (hypothesis_id, version, gate, evaluator, code_sha256, started_at, status) "
                          "VALUES (?, 1, 'G1', 'stub', 'x', 'now', 'done')", (hid,)).lastrowid
    lab.con.execute("INSERT INTO gate_results (run_id, hypothesis_id, version, gate, passed, metrics_json, thresholds_sha256, "
                    "evaluator, ts) VALUES (?, ?, 1, 'G1', ?, ?, 'x', 'stub', 'now')", (run, hid, passed, json.dumps(metrics)))


def test_two_of_every_five_proposals_are_wild_and_the_owner_queue_still_goes_first(wlab, card, tmp_path):
    turns = []
    for i in range(10):
        turns.append(briefs.wild_turn(wlab))
        assert ("WILD card" in briefs.next_task(wlab)) == turns[-1]
        submit(wlab, variant(card, i))
    assert turns == [False, False, True, False, True] * 2
    submit(wlab, variant(card, 10))
    submit(wlab, variant(card, 11))
    q = tmp_path / "q.yaml"
    q.write_text("- {id: Q-1, title: t, text: x}\n")
    assert briefs.wild_turn(wlab) and "OWNER QUEUE" in briefs.next_task(wlab, q)


def test_no_wild_cards_without_the_key_and_never_scalping(lab):
    assert not briefs.wild_turn(lab) and briefs.choose(lab)["horizon"] == "scalp"
    assert briefs.choose(lab, scalp=False)["horizon"] != "scalp"


def test_the_mark_demands_no_literature_an_event_and_a_payer(wlab, card, tmp_path):
    ws = invocations.start(wlab, "scout", None, task="propose").workspace
    base = {k: v for k, v in variant(card, 1, notes=briefs.WILD_MARK + "\nwhy").items() if k not in ("references", "mechanism_test")}
    good = dict(base, mechanism_test={"event": "A fund must sell on a known day because of its mandate.",
                                      "primary_horizon_days": 5})
    cited = dict(good, references=[{"cite": "A. Author (2001), A paper", "year": 2001}])
    (ws / "c.yaml").write_text(json.dumps(good))
    assert not [e for e in check_card(ws, "c.yaml")[0] if "wild" in e]
    for bad, word in ((base, "mechanism_test"), (cited, "literature")):
        (ws / "c.yaml").write_text(json.dumps(bad))
        assert any("wild" in e and word in e for e in check_card(ws, "c.yaml")[0])
        with pytest.raises(LabError, match=word):
            stage(ws, "NEW_HYPOTHESIS", "system", None, {"card": bad})
    assert stage(ws, "NEW_HYPOTHESIS", "system", None, {"card": good}) == 1
    assert briefs.wild_problems(dict(cited, notes="classic card")) == []


def test_wild_and_classic_cards_are_compared_from_the_first_wild_one(wlab, card):
    submit(wlab, variant(card, 1), actor="scout")
    assert report.wild_vs_classic(wlab) == {}
    a = submit(wlab, variant(card, 2, notes=briefs.WILD_MARK), actor="scout")
    b = submit(wlab, variant(card, 3), actor="scout")
    submit(wlab, variant(card, 4))                                            # the owner's card is in neither group
    g1(wlab, a, 0, {"mechanism": {}})
    g1(wlab, b, 0, {"mechanism": {}, "strategy_not_run": True})
    r = report.wild_vs_classic(wlab)
    assert r["wild"] == {"cards": 1, "tested": 1, "mechanism_tested": 1, "mechanism_passed": 1, "g1_passed": 0}
    assert r["classic"] == {"cards": 1, "tested": 1, "mechanism_tested": 1, "mechanism_passed": 0, "g1_passed": 0}
