"""Stock-attached datasets: SF1 fundamentals, insider filings (Form 4) and 13F holdings as daily (T, N) matrices
on the `sharadar_sep` stock columns (`data.extras[...]`), built point-in-time from the filing dates.

A card lists the dataset next to `sharadar_sep` with the `fields` it wants (at most FIELD_CAP in total, because
every field is a float32 matrix of about 70 MB and this machine has 3.9 GB):

    sf1_{art|arq}_{column}        SEC fundamentals as reported (ART trailing twelve months, ARQ quarter), e.g.
                                  sf1_art_roe, sf1_art_netinc, sf1_arq_revenue. Usable from the day after the
                                  filing date; a later filing of an older period never overrides a newer one;
                                  stale after MAX_AGE_SF1 days.
    ins_{buy|sell}_{value|n}_{91d|182d|365d}
                                  open-market insider purchases (code P) or sales (S) filed in the trailing
                                  window: USD value, or number of transactions (a row = one transaction, not one
                                  person). Usable from the day after the filing; NaN before the data starts
                                  (2008) plus one window, 0 where nobody filed.
    f13_{io|d_io|d_holders|d_breadth|putcall}
                                  institutional ownership (value held / market cap), its quarterly change, the
                                  change in the log number of holders, in breadth (holders / filers), and the
                                  put-call imbalance. A quarter ending D is usable from D + 46 days.

    nonearn_8k_reaction_day       (dataset sec_8k_items, SEC EDGAR, from 2004-08) the same flag with the same reaction
                                  session rule for the primary form 8-Ks that carry news other than an earnings
                                  release: at least one item outside {2.02, 5.07, 9.01} and no item 2.02. Several
                                  8-Ks on one session count once. An earnings release filed under 7.01/8.01 only is
                                  counted here (contamination): condition on ea_reaction_day as well.

    finra_short_volume, finra_total_volume
                                  (dataset finra_regsho_shvol_1d, FINRA Reg SHO daily files, from 2009-08) short-sale
                                  and total volume (shares) of the off-exchange trades of one day, published after its
                                  close: on the row of the NEXT session. NaN where the stock has no row.
    nonreliance_402_reaction_day, nt_filing_reaction_day
                                  (dataset sec_accounting_flags) the same reaction-session flag for the primary
                                  8-Ks that list item 4.02 (non-reliance on issued financials) and for the form
                                  NT 10-K / NT 10-Q late-filing notices (primary only), from 2004-08.
    preclosure_8k_day             (dataset sec_8k_preclosure) the nonearn_8k_reaction_day filings that were accepted
                                  after the 16:00 ET close before a weekend or market holiday, or on a non-session
                                  day: 1 on the reaction session (the next session). Filings accepted during a
                                  session are excluded.
    prosp424_reaction_day         (dataset sec_424b_offerings) the same flag for form 424B4, 424B5 and 424B7
                                  prospectuses (debt takedowns and resales included).

    conv_8k_reaction_day          (dataset sec_8k_convertible) the same flag for the primary 8-Ks whose item list has 3.02
                                  and at least one of 2.03 or 1.01 and neither 2.01 nor 2.02 (a convertible-note or
                                  other private placement; the filing is marked, not the instrument).
    f425_reaction_day             (dataset sec_425_filings) the same flag for form 425 filings (business-combination
                                  communications of the acquirer and of the target alike).
    sic_code                      (dataset sec_sic_codes) the 4-digit SIC industry code of the stock as float, point in
                                  time: Sharadar records each change (1998 onward), the new code counts from the row
                                  after the change date; NaN where unknown.

    ea_reaction_day               (dataset sec_8k_item202, SEC EDGAR, from 2004-08) 1 on the reaction session of
                                  each primary form 8-K that lists Item 2.02 (earnings release): the first XNYS
                                  session whose 16:00 ET close is at or after the EDGAR acceptance time (a filing
                                  accepted after 16:00 ET maps to the next session). Known at the close of that
                                  session, not before. 0 on other sessions, NaN before the company's first EDGAR
                                  filing. Amendments (8-K/A) are dropped. Early-close days (13:00 ET) are treated
                                  as 16:00: a filing between 13:00 and 16:00 on such a day maps to that day.

Ids are the stocks of the SEP view (`E<permaticker>`); tickers are mapped through the SEP ticker table (a
reused ticker can mix two companies in old data: a known bias).
"""

import re
from datetime import timedelta
from pathlib import Path

from datetime import date

import numpy as np

FIELD_CAP = 6
MAX_AGE_SF1 = 400
MAX_AGE_F13 = 120 + 46
INSIDER_WINDOWS = {"91d": 91, "182d": 182, "365d": 365}
F13_FIELDS = ("io", "d_io", "d_holders", "d_breadth", "putcall")
SF1_COLUMNS = (
    "accoci assets assetsavg assetsc assetsnc assetturnover bvps capex cashneq cor consolinc currentratio de debt "
    "debtc debtnc deferredrev depamor deposits divyield dps ebit ebitda ebitdamargin ebt eps epsdil equity "
    "equityavg ev evebit evebitda fcf fcfps gp grossmargin intangibles intexp invcap invcapavg inventory "
    "investments investmentsc investmentsnc liabilities liabilitiesc liabilitiesnc marketcap ncf ncfbus ncfcommon "
    "ncfdebt ncfdiv ncff ncfi ncfinv ncfo ncfx netinc netinccmn netincdis netincnci netmargin opex opinc payables "
    "payoutratio pb pe pe1 ppnenet prefdivis price ps ps1 receivables retearn revenue rnd roa roe roic ros sbcomp "
    "sgna sharesbas shareswa shareswadil sps tangibles taxassets taxexp taxliabilities tbvps workingcapital").split()
EVENT_DATASETS = ("sec_8k_item202", "sec_8k_items", "sec_accounting_flags", "sec_8k_preclosure", "sec_424b_offerings",
                  "sec_8k_convertible", "sec_425_filings")
FINRA = "finra_regsho_shvol_1d"
SIC = "sec_sic_codes"
DATASETS = ("sharadar_sf1", "sharadar_insiders", "sharadar_13f", "sec_8k_item202", "sec_8k_items",
            "sec_accounting_flags", "sec_8k_preclosure", "sec_424b_offerings", "sec_8k_convertible", "sec_425_filings",
            "finra_regsho_shvol_1d", "sec_sic_codes")
GRAMMAR = {
    "sharadar_sf1": "sf1_<art|arq>_<column>, e.g. sf1_art_roe (columns: " + ", ".join(SF1_COLUMNS[:12]) + ", ...)",
    "sharadar_insiders": "ins_<buy|sell>_<value|n>_<91d|182d|365d>, e.g. ins_buy_value_91d",
    "sharadar_13f": "f13_<" + "|".join(F13_FIELDS) + ">, e.g. f13_io",
    "sec_8k_item202": "ea_reaction_day (1 on the reaction session of an earnings-release 8-K, 0 otherwise)",
    "sec_8k_items": "nonearn_8k_reaction_day (1 on the reaction session of a non-earnings 8-K, 0 otherwise)",
    "sec_accounting_flags": "nonreliance_402_reaction_day (8-K item 4.02) or nt_filing_reaction_day (NT 10-K / NT 10-Q)",
    "sec_8k_preclosure": "preclosure_8k_day (a non-earnings 8-K accepted before a weekend or market closure)",
    "sec_424b_offerings": "prosp424_reaction_day (a 424B4, 424B5 or 424B7 prospectus)",
    "finra_regsho_shvol_1d": "finra_short_volume or finra_total_volume (FINRA off-exchange volumes of the previous session)",
    "sec_8k_convertible": "conv_8k_reaction_day (a primary 8-K with Item 3.02 and 2.03 or 1.01, without 2.01 and 2.02)",
    "sec_425_filings": "f425_reaction_day (a form 425 business-combination communication)",
    "sec_sic_codes": "sic_code (4-digit SIC code of the stock, point in time)",
}
_PATTERN = {
    "sharadar_sf1": re.compile(r"^sf1_(art|arq)_(\w+)$"),
    "sharadar_insiders": re.compile(r"^ins_(buy|sell)_(value|n)_(91d|182d|365d)$"),
    "sharadar_13f": re.compile(r"^f13_(\w+)$"),
    "sec_8k_item202": re.compile(r"^(ea_reaction_day)$"),
    "sec_8k_items": re.compile(r"^(nonearn_8k_reaction_day)$"),
    "sec_accounting_flags": re.compile(r"^(nonreliance_402_reaction_day|nt_filing_reaction_day)$"),
    "sec_8k_preclosure": re.compile(r"^(preclosure_8k_day)$"),
    "sec_424b_offerings": re.compile(r"^(prosp424_reaction_day)$"),
    "finra_regsho_shvol_1d": re.compile(r"^finra_(short|total)_volume$"),
    "sec_8k_convertible": re.compile(r"^(conv_8k_reaction_day)$"),
    "sec_425_filings": re.compile(r"^(f425_reaction_day)$"),
    "sec_sic_codes": re.compile(r"^(sic_code)$"),
}
# attached event flag -> (LAB_HOME/data directory, filter of that directory's filings.parquet)
EVENT_FILES = {
    "ea_reaction_day": ("sec_8k_item202", None),
    "nonearn_8k_reaction_day": ("sec_8k_items", None),
    "preclosure_8k_day": ("sec_8k_items", "preclosure"),
    "nonreliance_402_reaction_day": ("sec_accounting_flags", "nonreliance_402"),
    "nt_filing_reaction_day": ("sec_accounting_flags", "nt"),
    "prosp424_reaction_day": ("sec_424b_offerings", None),
    "conv_8k_reaction_day": ("sec_8k_items", "convertible"),
    "f425_reaction_day": ("sec_425_filings", None),
}


def field_problem(dataset: str, field: str) -> str | None:
    m = _PATTERN[dataset].match(field)
    ok = bool(m) and (dataset != "sharadar_sf1" or m.group(2) in SF1_COLUMNS) \
        and (dataset != "sharadar_13f" or m.group(1) in F13_FIELDS)
    return None if ok else f"{field!r} is not a field of {dataset}; form: {GRAMMAR[dataset]}"


def requirement_problems(card: dict, catalog_entries: dict) -> list[str]:
    """Card-level problems of attached datasets (fields missing or invalid, too many, no stock universe)."""
    out, total = [], 0
    reqs = [r for r in card.get("data_requirements", []) if catalog_entries.get(r["dataset"], {}).get("loader") == "sep_attached"]
    if reqs and not any(r["dataset"] == "sharadar_sep" for r in card["data_requirements"]):
        out.append("sharadar_sf1 / sharadar_insiders / sharadar_13f / the sec_* event datasets attach to sharadar_sep: add it as a requirement "
                   "(universe kind liq_n or sp500)")
    for r in reqs:
        fields = r.get("fields") or []
        if not fields:
            out.append(f"{r['dataset']}: list the fields you need; form: {GRAMMAR[r['dataset']]}")
        out += [p for f in fields if (p := field_problem(r["dataset"], f))]
        total += len(fields)
    if total > FIELD_CAP:
        out.append(f"at most {FIELD_CAP} attached fields per card (RAM: 70 MB each), the card asks for {total}")
    return out


# ---------------------------------------------------------------------------- point-in-time building blocks

def asof_matrix(cols: np.ndarray, filed: np.ndarray, period: np.ndarray, value: np.ndarray, dates: np.ndarray,
                n_cols: int, max_age_days: int) -> np.ndarray:
    """(T, N) float32: for each column the value of the filing with the latest period among the filings with
    filing date < the row's date (visible from the next trading row), NaN when stale or unknown.
    A filing of an older period that arrives later (a correction) does not override a newer period."""
    T = len(dates)
    out = np.full((T, n_cols), np.nan, dtype=np.float32)
    ok = np.isfinite(value)
    cols, filed, period, value = cols[ok], filed[ok], period[ok], value[ok]
    order = np.lexsort((period, filed, cols))
    cols, filed, period, value = cols[order], filed[order], period[order], value[order]
    start = np.searchsorted(dates, filed, side="right")                    # first row with date > filing date
    stale = np.searchsorted(dates, filed + np.timedelta64(max_age_days, "D"), side="right")
    bounds = np.flatnonzero(np.r_[True, cols[1:] != cols[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        c, newest, keep = int(cols[a]), None, []
        for k in range(a, b):
            if newest is None or period[k] >= newest:
                newest = period[k]
                keep.append(k)
        for i, k in enumerate(keep):
            end = start[keep[i + 1]] if i + 1 < len(keep) else T
            end = min(end, stale[k])
            if start[k] < end:
                out[start[k]:end, c] = value[k]
    return out


def window_sum_matrix(cols: np.ndarray, filed: np.ndarray, value: np.ndarray, dates: np.ndarray, n_cols: int,
                      window_days: int, first_known: np.datetime64) -> np.ndarray:
    """(T, N) float32: sum of `value` of the events filed in the trailing `window_days` (events usable from the
    row after their filing date); 0 where nothing was filed; NaN before `first_known` (data start + window)."""
    T = len(dates)
    use = np.searchsorted(dates, filed, side="right")                      # first row that may see the event
    lo = np.searchsorted(dates, dates - np.timedelta64(window_days, "D"), side="right")
    out = np.empty((T, n_cols), dtype=np.float32)
    keep = use < T
    for a in range(0, n_cols, 400):                                        # column blocks keep float64 temporaries small
        b = min(a + 400, n_cols)
        sel = keep & (cols >= a) & (cols < b)
        daily = np.zeros((T + 1, b - a))
        np.add.at(daily, (use[sel] + 1, cols[sel] - a), value[sel])
        csum = np.cumsum(daily, axis=0)                                    # csum[t + 1] = events usable up to row t
        out[:, a:b] = (csum[np.arange(T) + 1] - csum[lo]).astype(np.float32)
    out[dates < first_known] = np.nan
    return out


def preclosure_mask(day: np.ndarray, after_close: np.ndarray, dates: np.ndarray) -> np.ndarray:
    """True for the filings accepted before a market closure: on a calendar day that is not a session, or after the
    16:00 ET close of a session whose next session is more than one calendar day later (weekend or holiday).
    A filing accepted during a session (before the close) is never one. `dates` are the sessions."""
    is_session = np.isin(day, dates)
    nxt = np.searchsorted(dates, day, side="right")
    gap = np.full(day.shape, 1, dtype=np.int64)
    ok = nxt < len(dates)
    gap[ok] = (dates[nxt[ok]] - day[ok]).astype(np.int64)
    return ~is_session | (is_session & after_close & (gap > 1))


def next_session_matrix(cols: np.ndarray, day: np.ndarray, value: np.ndarray, dates: np.ndarray,
                        n_cols: int) -> np.ndarray:
    """(T, N) float32: the value of day d on the first session strictly after d (published after d's close);
    NaN where nothing was published."""
    T = len(dates)
    out = np.full((T, n_cols), np.nan, dtype=np.float32)
    idx = np.searchsorted(dates, day, side="right")
    keep = (idx < T) & (day >= dates[0])
    out[idx[keep], cols[keep]] = value[keep]
    return out


def _attach_finra(view, home: Path, fields: list[str]) -> dict:
    import polars as pl

    f = home / "data" / FINRA / "volumes.parquet"
    if not f.exists():
        raise FileNotFoundError(f"{f} is missing: run `lab finra-fetch` first")
    col_of = {int(n[1:]): j for j, n in enumerate(view.instruments) if n.startswith("E")}
    v = pl.read_parquet(f).filter(pl.col("permaticker").is_in(list(col_of)))
    cols = np.array([col_of[p] for p in v["permaticker"].to_list()], dtype=np.int64)
    day = v["date"].to_numpy().astype("datetime64[D]")
    return {name: next_session_matrix(cols, day, v[name.split("_")[1]].to_numpy(), view.dates, view.shape[1])
            for name in fields}


def reaction_matrix(cols: np.ndarray, day: np.ndarray, after_close: np.ndarray, first: np.ndarray,
                    dates: np.ndarray) -> np.ndarray:
    """(T, N) float32 event flags. `day` = the New York calendar date of each filing's acceptance, `after_close` =
    accepted after 16:00 ET, `first[j]` = the first date EDGAR lists a filing of column j (NaT: unknown).
    The reaction session is the first session on or after `day`, or strictly after it when `after_close`.
    1 there, 0 elsewhere, NaN on sessions before `first`."""
    T, N = len(dates), len(first)
    out = np.zeros((T, N), dtype=np.float32)
    idx = np.where(after_close, np.searchsorted(dates, day, side="right"), np.searchsorted(dates, day, side="left"))
    keep = (idx < T) & (day >= dates[0])      # a filing before the first row is not an event on the first row
    out[idx[keep], cols[keep]] = 1.0
    unknown = np.isnat(first)[None, :] | (dates[:, None] < first[None, :])
    out[unknown] = np.nan
    return out


def _attach_8k(view, home: Path, flag: str = "ea_reaction_day"):
    """The (T, N) event flag `flag` (EVENT_FILES) from the filings under LAB_HOME/data (see edgar.py), mapped
    permaticker -> CIK."""
    import polars as pl

    from lab.framework import edgar
    dataset, kind = EVENT_FILES[flag]
    d = home / "data" / dataset
    if not (d / "filings.parquet").exists():
        raise FileNotFoundError(f"{d}/filings.parquet is missing: run `lab edgar-fetch` first")
    col_of = {int(n[1:]): j for j, n in enumerate(view.instruments) if n.startswith("E")}
    from lab.framework import data as data_mod
    cik = edgar.cik_map(data_mod.DATA_ROOT / "parquet" / data_mod.SHARADAR)
    pairs = [(c, col_of[p]) for p, c in cik.items() if p in col_of]
    cc = pl.DataFrame({"cik": [a for a, _ in pairs], "col": [b for _, b in pairs]},
                      schema={"cik": pl.Int64, "col": pl.Int64})
    first = np.full(view.shape[1], np.datetime64("NaT"), dtype="datetime64[D]")
    f = pl.read_parquet(d / "first.parquet").join(cc, on="cik")
    first[f["col"].to_numpy()] = f["first"].to_numpy().astype("datetime64[D]")
    ev = pl.read_parquet(d / "filings.parquet")
    if dataset in ("sec_8k_items", "sec_accounting_flags"):
        # before the August 2004 reform the item numbers mean something else (5, 7, 12)
        ev = ev.filter(pl.col("filed") >= date(2004, 8, 23))
    if kind in ("nonreliance_402", "nt"):
        ev = ev.filter(pl.col("kind") == kind)
    if kind == "convertible":
        ev = ev.filter(edgar.convertible_items(pl.col("items")))
    ev = (ev
          .with_columns(pl.col("accepted").str.to_datetime(time_zone="UTC").dt.convert_time_zone("America/New_York")
                        .alias("et")).join(cc, on="cik"))
    et = pl.col("et")
    after = (et.dt.hour() > 16) | ((et.dt.hour() == 16) & ((et.dt.minute() > 0) | (et.dt.second() > 0)))
    # until 2002 EDGAR gives no time of day, only midnight: the filing may be from after the close, so next session
    after = after | ((et.dt.hour() == 0) & (et.dt.minute() == 0) & (et.dt.second() == 0))
    ev = ev.with_columns(et.dt.date().alias("day"), after.alias("after"))
    if kind == "preclosure":
        ev = ev.filter(pl.Series(preclosure_mask(ev["day"].to_numpy().astype("datetime64[D]"),
                                                 ev["after"].to_numpy(), view.dates)))
    return reaction_matrix(ev["col"].to_numpy(), ev["day"].to_numpy().astype("datetime64[D]"),
                           ev["after"].to_numpy(), first, view.dates)


def sic_matrix(view, src: Path) -> np.ndarray:
    """(T, N) float32 SIC code per stock and row from the Sharadar tickers (current code) and actions (`sicchangefrom`
    / `sicchangeto`, 1998 onward): before the first recorded change the old code, after each change (usable from the
    row after its date) the new one; a stock with no recorded change keeps its current code on every row; NaN where
    Sharadar has no code. An action row is assigned to the stock that held the ticker at that date."""
    import polars as pl
    col_of = {int(n[1:]): j for j, n in enumerate(view.instruments) if n.startswith("E")}
    t = (pl.read_parquet(src / "tickers.parquet").filter(pl.col("table") == "SEP")
         .select("ticker", pl.col("permaticker").cast(pl.Int64), pl.col("siccode").cast(pl.Float64),
                 "firstpricedate", "lastpricedate")
         .filter(pl.col("permaticker").is_in(list(col_of))))
    T, N = len(view.dates), view.shape[1]
    out = np.full((T, N), np.nan, dtype=np.float32)
    cur = np.full(N, np.nan, dtype=np.float32)
    perm_col = {p: col_of[p] for p in t["permaticker"].to_list()}
    for p, v in zip(t["permaticker"].to_list(), t["siccode"].to_list()):
        if v is not None:
            cur[perm_col[p]] = v
    out[:] = cur[None, :]
    a = (pl.read_parquet(src / "actions.parquet").filter(pl.col("action").is_in(["sicchangefrom", "sicchangeto"]))
         .select("date", "action", "ticker", pl.col("value").cast(pl.Float64)).join(t, on="ticker")
         .filter((pl.col("date") >= pl.col("firstpricedate") - pl.duration(days=90))
                 & (pl.col("date") <= pl.col("lastpricedate") + pl.duration(days=90))))
    for p, g in a.group_by("permaticker"):
        c = perm_col[p[0]]
        to = g.filter(pl.col("action") == "sicchangeto").sort("date")
        frm = g.filter(pl.col("action") == "sicchangefrom").sort("date")
        if to.height == 0:
            continue
        days = to["date"].to_numpy().astype("datetime64[D]")
        idx = np.searchsorted(view.dates, days, side="right")                # first row after the change date
        first = idx[0]
        out[:first, c] = frm["value"][0] if frm.height else np.nan             # before the first change: the old code
        for k in range(len(idx)):
            out[idx[k]:(idx[k + 1] if k + 1 < len(idx) else T), c] = to["value"][k]
    return out


def catalog_entry_sic(sep_range: list[str]) -> dict:
    return {
        "id": SIC, "loader": "sep_attached", "attaches_to": "sharadar_sep", "asset_class": "alt",
        "instruments": "SIC industry code of each stock (Sharadar tickers.siccode and the sicchangefrom / sicchangeto "
                       "actions), as the field sic_code on the stocks of sharadar_sep",
        "frequency": "1d", "range": list(sep_range), "clock": "us_close",
        "source": "Sharadar TICKERS and ACTIONS tables, already on disk (the SEC code as Sharadar records it)",
        "location": "LAB_DATA_ROOT/parquet (derived on attach, nothing stored)",
        "quality": "siccode known for 99.3 % of the SEP stocks (delisted ones included); 2,929 recorded code changes",
        "holdout_from": "2021-01-01", "cost_model": None, "forward_source": None,
        "known_biases": [
            "Point in time only as far as Sharadar recorded the changes (sicchangeto / sicchangefrom, 1998 onward): "
            "before a stock's first recorded change the old code, after each change the new one from the next row. A "
            "change Sharadar never recorded is missing, so a stock can be grouped by a later code than the one it had.",
            "A stock with no recorded change gets its current code on every row. For about 1.4 % of the stocks with a "
            "change the last recorded code differs from the current one in the tickers table; the recorded chain wins.",
            "Four-digit SIC codes (the EDGAR assignment, not an economic classification): many firms sit in broad or "
            "odd codes (6770 blank check, 6199 finance NEC). NaN where Sharadar has no code (about 0.7 % of the stocks).",
            "An action row is assigned to the stock that held the ticker on that date (price range of the SEP row plus "
            "90 days); a reused ticker can in rare cases mix two companies.",
        ],
    }


# ---------------------------------------------------------------------------- loaders from the Sharadar parquet files

def _ticker_cols(src: Path, instruments: tuple[str, ...]):
    import polars as pl
    col_of = {int(n[1:]): j for j, n in enumerate(instruments) if n.startswith("E")}
    tick = (pl.read_parquet(src / "tickers.parquet").filter(pl.col("table") == "SEP")
            .select("ticker", pl.col("permaticker").cast(pl.Int64)).unique("ticker"))
    tick = tick.filter(pl.col("permaticker").is_in(list(col_of)))
    return tick.with_columns(col=pl.Series([col_of[p] for p in tick["permaticker"].to_list()], dtype=pl.Int64)
                             ).select("ticker", "col")


def attach(view, dataset: str, fields: list[str], src: Path, home: Path | None = None):
    """Add the requested fields of an attached dataset to `view.extras` (view = the SEP view)."""
    from dataclasses import replace

    import polars as pl
    for f in fields:
        if (p := field_problem(dataset, f)):
            raise NotImplementedError(p)
    if dataset == SIC:
        return replace(view, extras={**view.extras, "sic_code": sic_matrix(view, src)})
    if dataset == FINRA:
        if home is None:
            raise ValueError(f"{dataset} lives in LAB_HOME: pass home")
        return replace(view, extras={**view.extras, **_attach_finra(view, home, fields)})
    if dataset in EVENT_DATASETS:
        if home is None:
            raise ValueError(f"{dataset} lives in LAB_HOME: pass home")
        return replace(view, extras={**view.extras, **{f: _attach_8k(view, home, f) for f in fields}})
    tick = _ticker_cols(src, view.instruments)
    dates, N = view.dates, view.shape[1]
    extras = dict(view.extras)
    if dataset == "sharadar_sf1":
        for dim in ("art", "arq"):
            want = [(f, m.group(2)) for f in fields if (m := _PATTERN[dataset].match(f)) and m.group(1) == dim]
            if not want:
                continue
            df = (pl.scan_parquet(src / "fundamentals.parquet").filter(pl.col("dimension") == dim.upper())
                  .select("ticker", pl.col("calendardate").alias("period"), pl.col("date").alias("filed"),
                          *sorted({c for _, c in want})).collect().join(tick, on="ticker"))
            for f, c in want:
                d = df.select("col", "filed", "period", pl.col(c).cast(pl.Float64).alias("v")).drop_nulls()
                extras[f] = asof_matrix(d["col"].to_numpy(), d["filed"].to_numpy().astype("datetime64[D]"),
                                        d["period"].to_numpy().astype("datetime64[D]"), d["v"].to_numpy(),
                                        dates, N, MAX_AGE_SF1)
    elif dataset == "sharadar_insiders":
        ev = (pl.scan_parquet(src / "insiders.parquet").filter(pl.col("transactioncode").is_in(["P", "S"]))
              .select("ticker", pl.col("date").alias("filed"), "transactioncode",
                      pl.coalesce(pl.col("transactionvalue"),
                                  pl.col("transactionshares") * pl.col("transactionpricepershare"))
                      .cast(pl.Float64).abs().alias("value")).collect().join(tick, on="ticker"))
        first = np.datetime64(ev["filed"].min(), "D")
        for f in fields:
            side, what, w = _PATTERN[dataset].match(f).groups()
            e = ev.filter(pl.col("transactioncode") == ("P" if side == "buy" else "S"))
            val = e["value"].fill_null(0.0).to_numpy() if what == "value" else np.ones(e.height)
            extras[f] = window_sum_matrix(e["col"].to_numpy(), e["filed"].to_numpy().astype("datetime64[D]"), val,
                                          dates, N, INSIDER_WINDOWS[w], first + np.timedelta64(INSIDER_WINDOWS[w], "D"))
    else:
        from qlab.research11.features import flow_table
        t = flow_table(src, tick)
        for f in fields:
            c = _PATTERN[dataset].match(f).group(1)
            d = t.select("col", "filed", pl.col(c).cast(pl.Float64).alias("v")).drop_nulls()
            # `filed` is quarter end + 45 days: usable from the 46th day; the quarter end is the period
            period = d["filed"].to_numpy().astype("datetime64[D]") - np.timedelta64(45, "D")
            extras[f] = asof_matrix(d["col"].to_numpy(), d["filed"].to_numpy().astype("datetime64[D]"), period,
                                    d["v"].to_numpy(), dates, N, MAX_AGE_F13)
    return replace(view, extras=extras)
