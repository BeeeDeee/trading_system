"""Mechanism test (event study with placebo): planted effects pass, noise rarely does, point-in-time."""

import numpy as np
import pytest
import yaml

from lab.framework import diagnostic
from lab.framework.data import perturb_after, synthetic
from lab.framework.evaluator import _integrity_events, load_events
from lab.framework.paths import LAB_DIR

TH = yaml.safe_load((LAB_DIR / "gates.yaml").read_text())["G1"]["mechanism"]
EDGE = [f"S0{i}" for i in range(5)]


@pytest.fixture(scope="module")
def view():
    return synthetic()


def planted(view):
    mask = np.zeros(view.shape, dtype=bool)
    side = np.ones(view.shape)
    on = view.series["signal"] > 0
    for a in EDGE:
        j = view.instruments.index(a)
        mask[:, j] = True
        side[:, j] = np.where(on, 1.0, -1.0)
    return mask, side


def test_forward_return_is_next_open_to_close_of_h(view):
    F, valid = diagnostic.forward_returns(view, 1)
    t, j = 100, 3
    assert np.isclose(F[t, j], view.ret_oc[t + 1, j]) and valid[t, j] and not valid[-1, j]
    F3, _ = diagnostic.forward_returns(view, 3)
    expect = (1 + view.ret_oc[t + 1, j]) * np.prod([(1 + view.ret_co[t + k, j]) * (1 + view.ret_oc[t + k, j])
                                                    for k in (2, 3)]) - 1
    assert np.isclose(F3[t, j], expect)


def test_planted_effect_is_found_and_the_side_matters(view):
    mask, side = planted(view)
    st = diagnostic.event_study(view, mask, side, 1, placebo_runs=100)
    assert st["mean_abnormal"] > 0.002 and st["placebo_percentile"] >= 0.99
    checks = diagnostic.evaluate(st, TH)
    assert all(c["pass"] for k, c in checks.items() if k != "mechanism_costs"), checks
    wrong = diagnostic.event_study(view, mask, -side, 1, placebo_runs=100)
    assert wrong["mean_abnormal"] < 0 and not diagnostic.evaluate(wrong, TH)["mechanism_abnormal_return"]["pass"]


def test_random_events_pass_at_most_a_few_times(view):
    passed = 0
    for seed in range(20):
        mask = np.random.default_rng(seed).random(view.shape) < 0.02
        st = diagnostic.event_study(view, mask, None, 1, placebo_runs=100, seed=seed)
        passed += all(c["pass"] for c in diagnostic.evaluate(st, TH).values())
    assert passed <= 3


def test_too_few_events_fail(view):
    mask = np.zeros(view.shape, dtype=bool)
    mask[1000:1010, 0] = True
    st = diagnostic.event_study(view, mask, None, 1, placebo_runs=20)
    assert not diagnostic.evaluate(st, TH)["mechanism_events"]["pass"]


def test_events_on_too_few_dates_report_the_real_count_and_fail_on_dates(view):
    mask = np.zeros(view.shape, dtype=bool)
    mask[1000:1010, : view.shape[1] // 2] = True                # many events, ten dates (H-0157: 173 on 18); half unmarked as controls
    st = diagnostic.event_study(view, mask, None, 1, placebo_runs=20)
    c = diagnostic.evaluate(st, {**TH, "min_events": 100})
    assert c["mechanism_events"]["value"] == st["n_events"] >= 100
    assert c["mechanism_events"]["pass"] and not c["mechanism_event_dates"]["pass"]
    assert c["mechanism_event_dates"]["value"] == st["n_event_dates"]


def test_placebo_is_a_time_shift_not_a_reshuffle(view):
    """Events clustered in one sub-period must not look special just because that period was good."""
    mask = np.zeros(view.shape, dtype=bool)
    mask[2000:2600, 5] = True                     # one asset, one 600-day stretch: no link to the next-day return
    st = diagnostic.event_study(view, mask, None, 1, placebo_runs=150, seed=3)
    assert st["placebo_percentile"] < 0.99


def write(tmp_path, body):
    d = tmp_path / f"d{abs(hash(body))}"
    d.mkdir(exist_ok=True)
    p = d / "diagnostic.py"
    p.write_text(body)
    return p


def test_g0_for_diagnostics_catches_peeking(view, tmp_path):
    sv = view.slice(2500)
    good = write(tmp_path, "import numpy as np\n\ndef events(data, params):\n"
                           "    r = data.ret_oc\n    return r < np.roll(r, 1, axis=0) * 0.0 - 0.01, None\n")
    peek = write(tmp_path, "import numpy as np\n\ndef events(data, params):\n"
                           "    return np.roll(data.ret_oc, -1, axis=0) > 0.01, None\n")
    th = {"leakage_cut_days": 12}
    assert _integrity_events(good, sv, {}, th, {"problems": []}, 60).passed
    out = _integrity_events(peek, sv, {}, th, {"problems": []}, 60)
    assert not out.passed and out.reason_code == "g0_lookahead"


def test_load_events_validates_shape_and_side(view, tmp_path):
    sv = view.slice(300)
    bad_shape = write(tmp_path, "import numpy as np\n\ndef events(data, params):\n    return np.zeros((3, 3), bool), None\n")
    with pytest.raises(ValueError, match="shape"):
        load_events(bad_shape, sv, {})
    bad_side = write(tmp_path, "import numpy as np\n\ndef events(data, params):\n"
                               "    return np.ones(data.shape, bool), np.full(data.shape, 2.0)\n")
    with pytest.raises(ValueError, match="side"):
        load_events(bad_side, sv, {})


def test_events_without_enough_unmarked_peers_are_counted_and_fail_loudly(view):
    """H-0038 / H-0041: marking (almost) the whole universe on an event date leaves no control, the event study
    used to drop those events silently and report zero events."""
    N = view.shape[1]
    mask = np.zeros(view.shape, dtype=bool)
    mask[200:260, : N - 2] = True                      # only 2 unmarked instruments on every event date
    st = diagnostic.event_study(view, mask, None, 1, placebo_runs=5)
    assert st["n_events"] == 0 and st["n_events_no_controls"] > 0
    checks = diagnostic.evaluate(st, TH)
    assert not checks["mechanism_controls"]["pass"] and next(iter(checks)) == "mechanism_controls"
    ctl = diagnostic.event_controls(view, mask)
    assert ctl["events"] > 0 and ctl["with_controls"] == 0 and ctl["min_controls"] == 3
    mask2 = np.zeros(view.shape, dtype=bool)
    mask2[200:260, :4] = True                           # plenty of controls
    st2 = diagnostic.event_study(view, mask2, None, 1, placebo_runs=5)
    assert st2["n_events_no_controls"] == 0 and diagnostic.evaluate(st2, TH)["mechanism_controls"]["pass"]


def test_concentration_shows_a_pass_carried_by_a_few_crowded_dates():
    counts = np.array([2, 3, 30, 4, 25, 1, 0, 5], dtype=float)
    sums = np.array([0.0, -0.001, 0.6, 0.0, 0.5, 0.0, 0.0, -0.002])       # two crowded days carry the sum
    c = diagnostic.concentration(sums, counts)
    assert np.isclose(c["top_dates_share"], 1.0 + 0.003 / 1.097, atol=0.01) or c["top_dates_share"] > 0.99
    assert c["n_events_uncrowded"] == 15 and c["mean_abnormal_uncrowded"] < 0
    dm = sums[counts > 0] / counts[counts > 0]
    assert np.isclose(c["date_weighted_mean_abnormal"], dm.mean())
    assert diagnostic.concentration(np.zeros(3), np.zeros(3)) == {}
    assert diagnostic.concentration(-np.ones(3), np.ones(3))["top_dates_share"] is None


def test_event_study_reports_the_descriptive_concentration_numbers(view):
    mask, side = planted(view)
    st = diagnostic.event_study(view, mask, side, 1, placebo_runs=20, cost_rate=np.full(view.shape, 0.0005))
    for k in ("date_weighted_mean_abnormal", "top_dates_share", "mean_abnormal_uncrowded", "n_events_uncrowded",
              "latest_block_cost_ratio"):
        assert k in st
    assert st["n_events_uncrowded"] == st["n_events"]            # five events a date: never crowded
    assert np.isclose(st["date_weighted_mean_abnormal"], st["mean_abnormal"])   # same count on every date
    assert set(diagnostic.evaluate(st, TH)) == {"mechanism_controls", "mechanism_events", "mechanism_event_dates",
                                                 "mechanism_abnormal_return", "mechanism_placebo_percentile",
                                                 "mechanism_blocks", "mechanism_costs"}   # no new gate
