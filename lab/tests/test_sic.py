"""sec_sic_codes: the SIC code of each stock from the Sharadar tickers and actions, point in time."""
from datetime import date
from types import SimpleNamespace

import numpy as np
import polars as pl

from lab.framework import attached


def _src(tmp_path):
    tick = pl.DataFrame({
        "table": ["SEP"] * 5 + ["SFP"], "permaticker": [1, 2, 3, 4, 5, 6], "ticker": ["AAA", "BBB", "CCC", "DDD", "AAA", "ETF"],
        "siccode": [3000, 2000, None, 7000, 1000, 6000],
        "firstpricedate": [date(2000, 1, 3), date(2000, 1, 3), date(2000, 1, 3), date(2000, 1, 3), date(2020, 1, 2), date(2000, 1, 3)],
        "lastpricedate": [date(2019, 12, 31), date(2026, 1, 1), date(2026, 1, 1), date(2026, 1, 1), date(2026, 1, 1), date(2026, 1, 1)]})
    act = pl.DataFrame({
        "date": [date(2010, 1, 5), date(2010, 1, 5), date(2015, 1, 6), date(2015, 1, 6), date(2022, 1, 4), date(2022, 1, 4)],
        "action": ["sicchangefrom", "sicchangeto", "sicchangefrom", "sicchangeto", "sicchangefrom", "sicchangeto"],
        "ticker": ["BBB", "BBB", "BBB", "BBB", "AAA", "AAA"], "value": [1000.0, 1500.0, 1500.0, 2000.0, 1000.0, 1100.0]})
    tick.write_parquet(tmp_path / "tickers.parquet")
    act.write_parquet(tmp_path / "actions.parquet")
    dates = np.array(["2005-01-03", "2010-01-05", "2010-01-06", "2016-01-04", "2022-01-04", "2022-01-05"], dtype="datetime64[D]")
    return SimpleNamespace(instruments=("E1", "E2", "E3", "E4", "E5"), dates=dates, shape=(6, 5))


def test_sic_is_point_in_time_from_the_recorded_changes(tmp_path):
    out = attached.sic_matrix(_src(tmp_path), tmp_path)
    assert out[:, 1].tolist() == [1000.0, 1000.0, 1500.0, 2000.0, 2000.0, 2000.0]     # usable from the row after the change
    assert out[:, 0].tolist() == [3000.0] * 6                                          # no change: the current code
    assert np.isnan(out[:, 2]).all()                                                    # no code at all
    assert out[:, 3].tolist() == [7000.0] * 6


def test_a_reused_ticker_does_not_take_the_change_of_the_other_company(tmp_path):
    out = attached.sic_matrix(_src(tmp_path), tmp_path)
    # AAA (permaticker 1) ended 2019; the 2022 change of AAA belongs to permaticker 5 (first price 2020)
    assert out[:, 0].tolist() == [3000.0] * 6
    assert out[4, 4] == 1000.0 and out[5, 4] == 1100.0 and out[0, 4] == 1000.0


def test_sic_entry_and_attach(tmp_path):
    e = attached.catalog_entry_sic(["1998-01-02", "2026-09-25"])
    assert e["id"] == "sec_sic_codes" and e["loader"] == "sep_attached" and e["range"] == ["1998-01-02", "2026-09-25"]
    view = _src(tmp_path)
    view = SimpleNamespace(**vars(view), extras={})
    from dataclasses import dataclass
    import dataclasses

    @dataclass
    class V:
        instruments: tuple
        dates: np.ndarray
        shape: tuple
        extras: dict
    got = attached.attach(V(view.instruments, view.dates, view.shape, {}), "sec_sic_codes", ["sic_code"], tmp_path)
    assert got.extras["sic_code"].shape == (6, 5) and got.extras["sic_code"][2, 1] == 1500.0
