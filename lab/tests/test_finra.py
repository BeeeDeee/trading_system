"""FINRA Reg SHO daily short volume: parsing, resumable fetching, symbol mapping and the next-session matrix."""

from datetime import date

import numpy as np
import polars as pl
import pytest

from lab.framework import attached, catalog, finra

D = lambda s: np.datetime64(s, "D")  # noqa: E731
OLD = b"Date|Symbol|ShortVolume|TotalVolume|Market\n20090803|BRK.B|10|100|Q\n20090803|AA|5|20|Q\n2\n"
NEW = (b"Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n"
       b"20200102|BRK/B|10.5|1|100.5|B,Q,N\n1\n")


def test_parse_reads_columns_by_name_and_skips_the_trailer():
    assert finra.parse(OLD) == [("BRK.B", 10.0, 100.0), ("AA", 5.0, 20.0)]
    assert finra.parse(NEW) == [("BRK.B", 10.5, 100.5)]
    with pytest.raises(finra.FinraError):
        finra.parse(b"<html>blocked</html>\n")
    assert finra.parse(OLD.split(b"\n", 1)[1]) == finra.parse(OLD)       # no header line: the first row is data


def test_one_unreadable_file_leaves_its_day_out(tmp_path):
    days = [date(2020, 1, 2), date(2020, 1, 3)]
    get = lambda url: b"<html>oops</html>\n" if "0102" in url else NEW  # noqa: E731
    assert finra.fetch_all(get, days, tmp_path) == [date(2020, 1, 2)]
    assert [f.name for f in tmp_path.glob("*.parquet")] == ["2020-01-03.parquet"]


def test_fetch_day_sums_facilities_and_needs_both_exchanges():
    served = {"FNSQshvol20090803.txt": OLD, "FNYXshvol20090803.txt": OLD}        # no ADF file that day
    get = lambda url: served.get(url.rsplit("/", 1)[1])  # noqa: E731
    assert finra.fetch_day(get, date(2009, 8, 3))["BRK.B"] == [20.0, 200.0]
    del served["FNYXshvol20090803.txt"]
    assert finra.fetch_day(get, date(2009, 8, 3)) is None
    assert finra.day_files(date(2018, 8, 1)) == (("CNMSshvol20180801.txt",), ())


def test_fetch_all_resumes_and_stops_on_a_block(tmp_path):
    calls = []

    def get(url):
        calls.append(url)
        return NEW
    days = [date(2020, 1, 2), date(2020, 1, 3)]
    assert finra.fetch_all(get, days, tmp_path) == []
    assert finra.fetch_all(get, days, tmp_path) == [] and len(calls) == 2
    blocked = [date(2020, 2, d) for d in (3, 4, 5, 6, 7)]
    with pytest.raises(finra.FinraError, match="in a row"):
        finra.fetch_all(lambda url: None, blocked, tmp_path)


def test_symbols_follow_ticker_changes_and_delisted_suffixes():
    tickers = pl.DataFrame({"table": ["SEP", "SEP", "SEP"], "ticker": ["META", "ABC1", "ABC"], "permaticker": [1, 2, 3],
                            "firstpricedate": [date(2012, 5, 18), date(2009, 1, 2), date(2015, 1, 2)],
                            "lastpricedate": [date(2026, 9, 25), date(2012, 12, 31), date(2026, 9, 25)]})
    actions = pl.DataFrame({"date": [date(2022, 6, 9)] * 2, "action": ["tickerchangefrom", "tickerchangeto"],
                            "ticker": ["META", "META"], "contraticker": ["FB", "META"]})
    iv = finra.symbol_intervals(tickers, actions)
    vol = pl.DataFrame({"symbol": ["FB", "META", "FB", "ABC", "ABC"],
                        "date": [date(2022, 6, 8), date(2022, 6, 9), date(2022, 6, 10), date(2010, 3, 1),
                                 date(2020, 3, 2)],
                        "short": [1.0, 2.0, 3.0, 4.0, 5.0], "total": [10.0] * 5})
    got = {(r[0], r[1]): r[2] for r in finra.match(vol, iv).iter_rows()}
    # FB after the change belongs to nobody; ABC is the delisted stock in 2010 and its successor in 2020
    assert got == {(1, date(2022, 6, 8)): 1.0, (1, date(2022, 6, 9)): 2.0, (2, date(2010, 3, 1)): 4.0,
                   (3, date(2020, 3, 2)): 5.0}


def test_value_lands_on_the_next_session_only():
    dates = np.array(["2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09"], dtype="datetime64[D]")
    m = attached.next_session_matrix(np.array([0, 0]), np.array([D("2024-01-05"), D("2024-01-09")]),
                                     np.array([7.0, 8.0]), dates, 1)
    assert m[2, 0] == 7.0 and np.isnan(m[[0, 1, 3], 0]).all()          # Friday -> Monday; the last day is not yet seen


def test_fields_and_catalog_entry(tmp_path):
    assert attached.field_problem(finra.DATASET, "finra_short_volume") is None
    assert attached.field_problem(finra.DATASET, "finra_exempt_volume")
    rep = {"first_day": "2009-08-03", "last_day": "2026-09-25", "fetched": "2026-12-14", "rows": 10, "stocks": 2,
           "sessions_without_files": [], "coverage_top_liquid": {"2010": 0.98}}
    assert catalog.entry_errors(finra.catalog_entry(rep)) == []


def test_dryrun_generates_the_volumes():
    from lab.framework import dryrun
    entry = lambda i, cls: {"id": i, "asset_class": cls, "range": ["2009-08-03", "2026-09-25"],  # noqa: E731
                            "holdout_from": "2021-01-01"}
    report = {"first_day": "2009-08-03", "last_day": "2026-09-25", "fetched": "2026-12-14", "rows": 1, "stocks": 1,
              "sessions_without_files": [], "coverage_top_liquid": {"2010": 1.0}}
    cat = {"sharadar_sep": entry("sharadar_sep", "us_equity"), finra.DATASET: finra.catalog_entry(report)}
    card = {"universe": {"kind": "liq_n", "n": 50}, "data_requirements": [
        {"dataset": "sharadar_sep", "fields": ["ret_co", "ret_oc"]},
        {"dataset": finra.DATASET, "fields": ["finra_short_volume", "finra_total_volume"]}]}
    view = dryrun.synthetic_view(card, cat, seed=1)
    s, v = view.extras["finra_short_volume"], view.extras["finra_total_volume"]
    seen = np.isfinite(v)                                  # NaN before the data starts and where not listed
    assert s.shape == view.shape and seen.any() and (np.isfinite(s) == seen).all() and (s[seen] <= v[seen]).all()


def test_fred_gets_the_default_agent(monkeypatch):
    import io
    import urllib.request

    from lab.framework import ingest
    seen = []
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout: seen.append(req) or io.BytesIO(b"x"))
    http = ingest.Http()
    http.get("https://fred.stlouisfed.org/graph/fredgraph.csv", {"id": "ICNSA"})
    http.get("https://cdn.finra.org/equity/regsho/daily/x.txt")
    assert [r.get_header("User-agent") for r in seen] == [None, "research-lab-ingest/1"]
