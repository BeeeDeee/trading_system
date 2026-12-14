"""Librarian lessons: qualitative only, rendered for the Scout, one open case per decided hypothesis."""

import json

import pytest

from lab.framework import agents, invocations, lessons
from lab.framework.invocations import stage
from lab.framework.states import S
from lab.framework.tick import tick

from .conftest import Evaluator, submit

LESSON = {"family": "sector-momentum", "mechanism_class": "behavioral", "instruments": "SPDR sector ETFs",
          "outcome": "rejected at G1: did not beat the 60/40 benchmark",
          "lesson": "Twelve-month sector momentum did not add anything over a static stock/bond mix in this period.",
          "avoid": "Another lookback of the same ranking."}


def rejected(lab, card):
    hid = submit(lab, card)
    lab.transition(hid, S.REJECTED, "human", "test", reason_code="g1_sharpe_excess")
    return hid


def send(lab, hid, payload):
    inv = invocations.start(lab, "librarian", None, task="lessons")
    stage(inv.workspace, "LESSON", "system", hid, payload)
    assert invocations.finish(lab, inv.id) == "applied"
    tick(lab, None)


def test_lesson_is_rendered_and_the_case_closes(lab, card):
    hid = rejected(lab, card)
    assert [c["id"] for c in agents.cases(lab)] == [hid]
    send(lab, hid, LESSON)
    text = lessons.path(lab).read_text()
    assert hid in text and "static stock/bond mix" in text
    assert agents.cases(lab) == []
    inv = invocations.start(lab, "scout", None, task="propose")
    assert "static stock/bond mix" in (inv.workspace / "lessons.md").read_text()


@pytest.mark.parametrize("text", ["Sharpe was 0.73 against 0.37.", "It lost 31 % in 2018.",
                                  "Costs at x2 killed it.", "The bound was -0.06 only."])
def test_numbers_from_results_are_refused(lab, card, text):
    hid = rejected(lab, card)
    send(lab, hid, dict(LESSON, lesson=text + " More words to pass the minimum length."))
    assert not lessons.path(lab).exists()
    (q,) = [m for m in lab.inbox("librarian") if m["type"] == "QUESTION"]
    assert "qualitative" in json.loads(q["payload_json"])["question"]


def test_years_and_ids_are_fine_and_only_decided_hypotheses_get_lessons(lab, card):
    open_hid = submit(lab, card)
    send(lab, open_hid, LESSON)
    assert not lessons.path(lab).exists()          # still DATA_READY: refused
    hid = rejected(lab, dict(card, title="Another sector rotation idea for the test"))
    send(lab, hid, dict(LESSON, lesson="Like H-0001, it depended on the 2008 bond rally rather than on sectors."))
    assert "2008 bond rally" in lessons.path(lab).read_text()


def test_wrong_family_is_refused(lab, card):
    hid = rejected(lab, card)
    send(lab, hid, dict(LESSON, family="something-else"))
    assert not lessons.path(lab).exists()


def test_librarian_definition_and_workspace(lab, card):
    rejected(lab, card)
    s = agents.spec("librarian")
    assert s.lab_verbs == ("send", "inbox", "context") and "WebSearch" not in s.tools
    inv = invocations.start(lab, "librarian", None, task="lessons")
    cases = json.loads((inv.workspace / "cases.json").read_text())
    assert cases and "gate_results" in cases[0] and (inv.workspace / "lessons.md").exists()


def test_scout_brief_targets_the_least_explored_cell(lab, card):
    from lab.framework import briefs
    first = briefs.choose(lab)
    assert first == {"horizon": "scalp", "group": "crypto", "multi_timeframe": False, "ml": False}
    assert "SCALPING" in briefs.text(first) and "binance_perp_15m" in briefs.text(first)
    crypto = dict(card, asset_classes=["crypto_spot"], holding_period={"typical_days": 0.2, "rebalance": "daily"})
    submit(lab, crypto)
    assert briefs.choose(lab)["horizon"] == "short"                      # the scalping cell is now explored once
    submit(lab, dict(crypto, holding_period={"typical_days": 2, "rebalance": "daily"}, title="another"))
    b = briefs.choose(lab)
    assert (b["horizon"], b["group"]) not in (("short", "crypto"), ("scalp", "crypto")) and b["multi_timeframe"]
    assert "Combine timeframes" in briefs.text(b)


def test_scalping_cell_is_crypto_only_and_counts_double(lab):
    from lab.framework import briefs
    assert briefs.SCALP_WEIGHT == 2.0
    seen = set()
    for _ in range(3):
        b = briefs.choose(lab)
        seen.add((b["horizon"], b["group"]))
    assert all(g == "crypto" for h, g in seen if h == "scalp")


def test_owner_queue_goes_first_and_is_consumed_by_a_card_that_cites_it(lab, card, tmp_path):
    from lab.framework import briefs
    q = tmp_path / "queue.yaml"
    q.write_text("- {id: Q-1, title: first, text: idea one}\n- {id: Q-2, title: second, text: idea two, skip: true}\n"
                 "- {id: Q-3, title: third, text: idea three}\n")
    assert "OWNER QUEUE item Q-1" in briefs.next_task(lab, q) and "owner_seed: Q-1" in briefs.next_task(lab, q)
    submit(lab, dict(card, notes="owner_seed: Q-1\nrest of the notes"))
    assert "OWNER QUEUE item Q-3" in briefs.next_task(lab, q)                 # Q-2 is skipped
    submit(lab, dict(card, title="another", notes="owner_seed: Q-3"))
    assert briefs.next_task(lab, q) == briefs.text(briefs.choose(lab))       # empty queue: the diversity brief
    assert briefs.owner_seed(lab, tmp_path / "missing.yaml") is None


def test_owner_queue_entry_waits_for_its_dataset(lab, tmp_path):
    from lab.framework import briefs, catalog
    q = tmp_path / "queue.yaml"
    q.write_text("- {id: Q-1, title: first, text: idea one, needs_dataset: nothing_yet}\n"
                 "- {id: Q-2, title: second, text: idea two}\n")
    assert briefs.owner_seed(lab, q)["id"] == "Q-2"
    present = next(iter(catalog.load(lab.paths.catalog)))
    q.write_text("- {id: Q-1, title: first, text: idea one, needs_dataset: %s}\n" % present)
    assert briefs.owner_seed(lab, q)["id"] == "Q-1"
