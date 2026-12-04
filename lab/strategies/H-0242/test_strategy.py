import math

import numpy as np
import pytest

from strategy import target_weights, PARAMS
from strategy import (anchored_mcap, build_book, daily_log_growth, decision_rows,
                      ffill_1d, rolling_vol, tranche_sets)

EPOCH_2000 = 10957  # days since 1970-01-01 of 2000-01-01 (a Saturday)


def weekdays(n_days):
    d = (np.arange(n_days) + EPOCH_2000).astype("datetime64[D]")
    return d[np.is_busday(d)]


def day_numbers(d):
    return d.astype(np.int64) - EPOCH_2000


def test_params_match_card():
    assert PARAMS == {"n_estimators": 100, "top": 0.2}
    assert callable(target_weights)


def test_decision_rows_last_weekday_of_month():
    d = weekdays(91)  # Jan-Mar 2000
    rows = decision_rows(d)
    # row 0 (Mon 3 Jan) starts the book; then Mon 31 Jan, Tue 29 Feb, Fri 31 Mar
    assert list(day_numbers(d[rows])) == [2, 30, 59, 90]


def test_decision_rows_holiday_on_last_weekday_falls_to_next_session():
    d = weekdays(91)
    d = d[day_numbers(d) != 30]  # 31 Jan not a session
    rows = decision_rows(d)
    # no decision on Fri 28 Jan; January's decision is taken at Tue 1 Feb
    assert list(day_numbers(d[rows])) == [2, 31, 59, 90]


def test_decision_rows_point_in_time():
    d = weekdays(91)
    full = decision_rows(d)
    for cut in (10, 21, 40, 41, 60):
        part = decision_rows(d[:cut])
        assert list(part) == [r for r in full if r < cut]


def test_anchored_mcap_by_hand():
    mc = np.array([np.nan, 100, 100, 100, 120, 120, np.nan, 120])[:, None]
    rco = np.zeros((8, 1))
    roc = np.array([0.5, 0.1, 0.1, 0.0, 0.5, 0.0, 0.0, 0.2])[:, None]
    out = anchored_mcap(mc, daily_log_growth(rco, roc))[:, 0]
    assert math.isnan(out[0])
    assert out[1] == pytest.approx(110.0)       # first usable session's return included
    assert out[2] == pytest.approx(121.0)
    assert out[3] == pytest.approx(121.0)
    assert out[4] == pytest.approx(180.0)       # re-anchored on the new value
    assert out[5] == pytest.approx(180.0)
    assert math.isnan(out[6])                   # missing field: missing feature
    assert out[7] == pytest.approx(144.0)       # re-anchored after the gap


def test_anchored_mcap_ignores_future_rows():
    rng = np.random.default_rng(1)
    mc = np.repeat(rng.uniform(1, 2, 6), 5)[:, None] * np.ones((1, 3))
    logg = rng.normal(0, 0.02, (30, 3))
    full = anchored_mcap(mc, logg)
    part = anchored_mcap(mc[:17], logg[:17])
    np.testing.assert_allclose(full[:17], part)


def test_rolling_vol_by_hand():
    r = np.array([0.01, -0.01, 0.02, 0.0, 0.03, -0.02])[:, None]
    valid = np.ones_like(r, dtype=bool)
    valid[2, 0] = False
    out = rolling_vol(r, valid, 4, 3)[:, 0]
    assert np.isnan(out[:3]).all()              # fewer than 3 valid returns
    assert out[3] == pytest.approx(np.std([0.01, -0.01, 0.0], ddof=1))
    assert out[4] == pytest.approx(np.std([-0.01, 0.0, 0.03], ddof=1))
    assert out[5] == pytest.approx(np.std([0.0, 0.03, -0.02], ddof=1))


def test_ffill_keeps_leading_nan():
    out = ffill_1d(np.array([np.nan, 1.0, np.nan, 2.0, np.nan]))
    assert np.isnan(out[0])
    assert list(out[1:]) == [1.0, 1.0, 2.0, 2.0]


def test_book_equal_weight_before_scores_and_tranche_average():
    T, N = 12, 4
    ok = np.ones((T, N), dtype=bool)
    ok[:, 3] = False
    ok[0:3, 3] = True                           # name 3 is a member only on rows 0-2
    drows = np.array([0, 3, 6, 9])
    sets = np.zeros((4, N), dtype=bool)
    sets[1, [0]] = True                         # first score tranche at row 3
    sets[2, [1, 2]] = True                      # second at row 6
    # decision 3 has an empty tranche (fewer than MIN_NAMES)
    W = build_book(T, N, drows, sets, ok)
    np.testing.assert_allclose(W[0], [0.25] * 4)        # no score yet: members equal-weighted
    np.testing.assert_allclose(W[3], [1, 0, 0, 0])
    np.testing.assert_allclose(W[6], [0.5, 0.25, 0.25, 0])
    np.testing.assert_allclose(W[9], [0.5, 0.25, 0.25, 0])  # empty tranche: available ones averaged
    assert np.allclose(W.sum(axis=1), 1.0)
    assert (W >= 0).all()


def test_book_drops_leaver_and_rescales_its_tranche():
    T, N = 9, 4
    ok = np.ones((T, N), dtype=bool)
    ok[4:, 1] = False                           # name 1 leaves the universe at row 4
    ok[6, 2] = False                            # name 2 is out for one row: dropped for good
    drows = np.array([0, 2])
    sets = np.zeros((2, N), dtype=bool)
    sets[0, [0, 1]] = True
    sets[1, [1, 2, 3]] = True
    W = build_book(T, N, drows, sets, ok)
    np.testing.assert_allclose(W[1], [0.5, 0.5, 0, 0])
    np.testing.assert_allclose(W[2], [0.25, 0.25 + 1 / 6, 1 / 6, 1 / 6])
    np.testing.assert_allclose(W[4], [0.5, 0, 0.25, 0.25])
    np.testing.assert_allclose(W[6], [0.5, 0, 0, 0.5])
    np.testing.assert_allclose(W[8], [0.5, 0, 0, 0.5])


def test_book_tranche_expires_after_three_decisions():
    T, N = 10, 3
    ok = np.ones((T, N), dtype=bool)
    drows = np.array([0, 2, 4, 6, 8])
    sets = np.zeros((5, N), dtype=bool)
    sets[0, 0] = True
    sets[1, 1] = True
    sets[2, 2] = True
    sets[3, 2] = True
    sets[4, 2] = True
    W = build_book(T, N, drows, sets, ok)
    np.testing.assert_allclose(W[4], [1 / 3, 1 / 3, 1 / 3])
    np.testing.assert_allclose(W[6], [0, 1 / 3, 2 / 3])   # tranche of row 0 expired
    np.testing.assert_allclose(W[8], [0, 0, 1])


def test_top_param_changes_tranche_size():
    rng = np.random.default_rng(0)
    T, N = 3, 200
    score = rng.normal(size=(T, N))
    score[:, 150:] = np.nan                     # 150 scored members
    uni = np.ones((T, N), dtype=bool)
    drows = np.array([0, 2])
    s2 = tranche_sets(score, uni, drows, 0.2)
    s1 = tranche_sets(score, uni, drows, 0.1)
    assert s2[0].sum() > s1[0].sum() > 0
    assert not s2[:, 150:].any()
    top_names = np.argsort(-score[0, :150])[: s1[0].sum()]
    assert s1[0, top_names].all()


def test_too_few_scored_members_gives_empty_tranche():
    rng = np.random.default_rng(0)
    score = rng.normal(size=(2, 60))
    score[:, 40:] = np.nan                      # 40 < 50 scored
    sets = tranche_sets(score, np.ones((2, 60), dtype=bool), np.array([0, 1]), 0.2)
    assert not sets.any()
