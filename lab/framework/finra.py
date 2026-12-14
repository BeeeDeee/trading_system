"""FINRA Reg SHO daily short sale volume (dataset finra_regsho_shvol_1d): per stock and day the short-sale volume and
the total volume of the trades reported to FINRA facilities (off-exchange), from 2009-08-03.

Framework-owned, not an Archivist fetcher: the history is about 9,000 files (2-3 GB), far above the 500 requests and
200 MB of `ingest`, and the symbol mapping needs the Sharadar tickers and actions tables.

    day_files(day)           the files of one session: the consolidated CNMS file from 2018-08, before that the two
                             exchange trade reporting facilities (FNSQ, FNYX) and, when served, the ADF (FNRA)
    fetch_day / fetch_all    sum by symbol; resumable (one small parquet per session in LAB_HOME/cache/finra)
    symbol_intervals(...)    which symbol each SEP stock traded under, by date (FINRA uses the symbol of the day,
                             Sharadar files the whole history under the current one)
    build(...)               LAB_HOME/data/finra_regsho_shvol_1d/volumes.parquet (permaticker, date, short, total)
                             and report.json (counts and coverage only)

The matrices `finra_short_volume` and `finra_total_volume` (attached.py) are built from volumes.parquet.
"""

import json
import time
from datetime import date, timedelta
from pathlib import Path

from lab.framework import edgar

DATASET = "finra_regsho_shvol_1d"
BASE = "https://cdn.finra.org/equity/regsho/daily/"
FIRST_DAY = date(2009, 8, 3)
CNMS_FROM = date(2018, 8, 1)           # earlier CNMS files are not served (403)
COLUMNS = {5: ["Date", "Symbol", "ShortVolume", "TotalVolume", "Market"],          # for a file without a header line
           6: ["Date", "Symbol", "ShortVolume", "ShortExemptVolume", "TotalVolume", "Market"]}
REQUIRED_OLD, OPTIONAL_OLD = ("FNSQ", "FNYX"), ("FNRA",)        # FORF is OTC equities only: not read
RATE_PER_S = 5
MAX_MISSING_IN_A_ROW = 5               # the CDN answers 403 both for a missing file and when it blocks us
TOP_LIQUID = 500                       # the coverage check: share of the 500 most traded stocks with a FINRA row


class FinraError(RuntimeError):
    pass


def symbol(s: str) -> str:
    """One spelling for class shares: FINRA wrote BRK.B first and BRK/B later, Sharadar BRK.B."""
    return s.strip().upper().replace("/", ".").replace("-", ".")


def parse(body: bytes) -> list[tuple[str, float, float]]:
    """[(symbol, short volume, total volume)] of one daily file; columns by header name, the trailer (row count)
    and empty lines are skipped. A file may lack the header line (FNSQ 2010-11-22): then the usual column order."""
    lines = body.decode("latin-1").splitlines()
    if not lines:
        raise FinraError("empty file")
    head, rows = lines[0].split("|"), lines[1:]
    if len(head[0]) == 8 and head[0].isdigit() and len(head) in COLUMNS:
        head, rows = COLUMNS[len(head)], lines
    try:
        i, s, t = (head.index(c) for c in ("Symbol", "ShortVolume", "TotalVolume"))
    except ValueError:
        raise FinraError(f"unexpected header: {lines[0][:100]}") from None
    out = []
    for line in rows:
        cells = line.split("|")
        if len(cells) == len(head):
            out.append((symbol(cells[i]), float(cells[s]), float(cells[t])))
    return out


def day_files(day: date) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(required, optional) file names of one session."""
    name = lambda f: f"{f}shvol{day:%Y%m%d}.txt"  # noqa: E731
    if day >= CNMS_FROM:
        return (name("CNMS"),), ()
    return tuple(map(name, REQUIRED_OLD)), tuple(map(name, OPTIONAL_OLD))


def fetch_day(get, day: date) -> dict[str, list[float]] | None:
    """symbol -> [short, total] summed over the day's files; None when a required file is not served."""
    required, optional = day_files(day)
    out: dict[str, list[float]] = {}
    for name in required + optional:
        body = get(BASE + name)
        if body is None:
            if name in required:
                return None
            continue
        for sym, short, total in parse(body):
            v = out.setdefault(sym, [0.0, 0.0])
            v[0] += short
            v[1] += total
    return out


def fetch_all(get, days: list[date], cache: Path, progress=None) -> list[date]:
    """Every session not yet in `cache`, returns the sessions without readable files (they are fetched again by the
    next run). Several in a row mean a block or a moved source, not holes in the history: stop instead of leaving a
    silent gap."""
    import polars as pl
    cache.mkdir(parents=True, exist_ok=True)
    missing, streak = [], 0
    for k, day in enumerate(days):
        f = cache / f"{day}.parquet"
        if not f.exists():
            try:
                got = fetch_day(get, day)
            except (FinraError, ValueError) as e:       # one malformed file must not end an hour-long run
                print(f"{day}: unreadable, left out ({e})", flush=True)
                got = None
            if got is None:
                missing.append(day)
                streak += 1
                if streak >= MAX_MISSING_IN_A_ROW:
                    raise FinraError(f"{streak} sessions in a row without files up to {day}: blocked or moved? "
                                     f"Run again later (finished days are cached)")
                continue
            tmp = f.with_suffix(".tmp")
            pl.DataFrame({"symbol": list(got), "short": [v[0] for v in got.values()],
                          "total": [v[1] for v in got.values()]},
                         schema={"symbol": pl.String, "short": pl.Float64, "total": pl.Float64}).write_parquet(tmp)
            tmp.rename(f)
        streak = 0
        if progress and (k + 1) % 250 == 0:
            progress(k + 1, len(days))
    return missing


def symbol_intervals(tickers, actions):
    """(permaticker, symbol, start, end): the symbol each SEP stock traded under, from its ticker changes. A change
    dated D (tickerchangefrom = old symbol, tickerchangeto = new one) takes effect on D. Sharadar appends digits to
    the ticker of a delisted stock whose symbol was reused: they are stripped."""
    import polars as pl
    sep = tickers.filter(pl.col("table") == "SEP").select("ticker", "permaticker", "firstpricedate",
                                                          "lastpricedate")
    ch = actions.filter(pl.col("action").is_in(["tickerchangefrom", "tickerchangeto"])
                        & pl.col("contraticker").is_not_null())
    changes: dict[str, dict[date, dict[str, str]]] = {}
    for d, action, ticker, other in ch.select("date", "action", "ticker", "contraticker").iter_rows():
        changes.setdefault(ticker, {}).setdefault(d, {})[action] = other
    plain = lambda s: symbol(s).rstrip("0123456789")  # noqa: E731
    rows = []
    for ticker, perma, first, last in sep.iter_rows():
        if first is None or last is None:
            continue
        by_day = sorted(changes.get(ticker, {}).items())
        start = first
        for k, (d, c) in enumerate(by_day):
            old = c.get("tickerchangefrom") or (by_day[k - 1][1].get("tickerchangeto") if k else None)
            if old and start <= d - timedelta(days=1):
                rows.append((perma, plain(old), start, min(d - timedelta(days=1), last)))
            start = max(d, start)
        final = (by_day[-1][1].get("tickerchangeto") if by_day else None) or ticker
        if start <= last:
            rows.append((perma, plain(final), start, last))
    return pl.DataFrame(rows, schema={"permaticker": pl.Int64, "symbol": pl.String, "start": pl.Date, "end": pl.Date},
                        orient="row")


def match(volumes, intervals):
    """(permaticker, date, short, total) from (symbol, date, short, total): the stock that traded under the symbol
    on that day. A symbol two stocks claim on the same day is dropped."""
    import polars as pl
    j = (volumes.join(intervals, on="symbol")
         .filter((pl.col("date") >= pl.col("start")) & (pl.col("date") <= pl.col("end"))))
    j = j.filter(pl.len().over("symbol", "date") == 1)
    return (j.group_by("permaticker", "date").agg(pl.col("short").sum(), pl.col("total").sum())
            .sort("date", "permaticker"))


def coverage(src: Path, intervals, matched) -> dict[str, float]:
    """Per year, the share of (stock, day) among the TOP_LIQUID most traded stocks of the day that have a FINRA
    row: the check of the symbol mapping."""
    import polars as pl
    perma = (pl.read_parquet(src / "tickers.parquet", columns=["table", "ticker", "permaticker"])
             .filter(pl.col("table") == "SEP").select("ticker", "permaticker"))
    out = {}
    for year in matched["date"].dt.year().unique().sort().to_list():       # a year at a time keeps memory small
        hits = matched.filter(pl.col("date").dt.year() == year).select("permaticker", "date", pl.lit(1).alias("hit"))
        px = (pl.scan_parquet(src / "stocks.parquet")
              .filter(pl.col("date").is_between(date(year, 1, 1), date(year, 12, 31)))
              .select("ticker", "date", (pl.col("close") * pl.col("volume")).alias("dv"))
              .join(hits.select("date").unique().lazy(), on="date").drop_nulls("dv")
              .filter(pl.col("dv").rank("ordinal", descending=True).over("date") <= TOP_LIQUID).collect())
        px = px.join(perma, on="ticker").join(hits, on=["permaticker", "date"], how="left")
        out[str(year)] = round(float(px["hit"].fill_null(0).mean()), 4)
    return out


def build(home: Path, src: Path, client=None, limit: int | None = None, progress=None) -> dict:
    """Fetch every session of the SEP snapshot from FIRST_DAY, map the symbols and write the dataset."""
    import polars as pl
    client = client or edgar.Client("research-lab-ingest/1", rate=RATE_PER_S, missing=(403, 404))
    days = (pl.scan_parquet(src / "stocks.parquet").select("date").filter(pl.col("date") >= FIRST_DAY).unique()
            .collect()["date"].sort().to_list())[:limit]
    t0 = time.monotonic()
    cache = home / "cache" / "finra"
    missing = fetch_all(client.get, days, cache, progress)
    intervals = symbol_intervals(pl.read_parquet(src / "tickers.parquet"), pl.read_parquet(src / "actions.parquet"))
    parts = []
    for year in sorted({d.year for d in days}):                     # a year at a time keeps memory small
        have = [(d, cache / f"{d}.parquet") for d in days if d.year == year]
        frames = [pl.read_parquet(f).with_columns(pl.lit(d).alias("date")) for d, f in have if f.exists()]
        if frames:
            parts.append(match(pl.concat(frames), intervals))
    if not parts:
        raise FinraError("no files fetched")
    vol = pl.concat(parts)
    out = home / "data" / DATASET
    out.mkdir(parents=True, exist_ok=True)
    vol.write_parquet(out / "volumes.parquet")
    report = {"sessions": len(days), "sessions_without_files": [str(d) for d in missing], "rows": vol.height,
              "stocks": vol["permaticker"].n_unique(), "first_day": str(vol["date"].min()),
              "last_day": str(vol["date"].max()), "coverage_top_liquid": coverage(src, intervals, vol),
              "requests_this_run": getattr(client, "n", None), "seconds": round(time.monotonic() - t0, 1),
              "fetched": str(date.today())}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report


def catalog_entry(report: dict) -> dict:
    worst = min(report["coverage_top_liquid"].values())
    return {
        "id": DATASET, "loader": "sep_attached", "attaches_to": "sharadar_sep", "asset_class": "alt",
        "instruments": "daily short-sale volume and total volume of the trades reported to FINRA facilities, as "
                       "finra_short_volume and finra_total_volume on the stocks of sharadar_sep",
        "frequency": "1d", "range": [report["first_day"], report["last_day"]], "clock": "us_close",
        "source": "FINRA Regulation SHO daily short sale volume files (cdn.finra.org, free, public, no key), "
                  "fetched by the framework; symbols mapped with the Sharadar tickers and actions tables",
        "location": f"LAB_HOME/data/{DATASET}",
        "quality": f"lab finra-fetch {report['fetched']}: {report['rows']} stock-days of {report['stocks']} stocks, "
                   f"{len(report['sessions_without_files'])} sessions without files; lowest yearly coverage of the "
                   f"{TOP_LIQUID} most traded stocks {worst:.3f}",
        "holdout_from": "2021-01-01", "cost_model": None, "forward_source": None,
        "known_biases": [
            "Clock: the files are published about 18:00 ET, after the close, so the volumes of day d are on the row of "
            "the NEXT session: a decision after the close of t sees FINRA data through t-1. NaN where the stock has no "
            "row. A period that uses the flags must start at the first row, 2009-08-04.",
            "Off-exchange trades only (FINRA trade reporting facilities): total volume is a part of the consolidated "
            "volume, and short marks include market makers and wholesalers selling short from inventory to fill buy "
            "orders, not only directional shorts.",
            "Coverage changes: before 2018-08 the sum of the Nasdaq and NYSE trade reporting facility files (plus the "
            "ADF file when served), from 2018-08 the consolidated NMS file. Raw shares, not split-adjusted.",
            "Symbols are those of the day, mapped through Sharadar ticker changes; a change the actions table misses "
            "or a reused symbol can drop or mix a stock, so delisted and renamed firms may be under-covered.",
        ],
    }
