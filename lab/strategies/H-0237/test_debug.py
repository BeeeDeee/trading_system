"""Placeholder (debug file emptied; the real tests are in test_strategy.py)."""
from strategy import PARAMS


def test_params_are_the_card_primary_values():
    assert PARAMS == {"lookback_days": 63, "z_entry": 0.5}
