"""Research 25: macro event calendar (FOMC statement, CPI, Employment Situation) for the EVT layer (prereg §7).

Reuses the parsers of the Research Lab fetcher (`research_lab/lab/data/sources/macro_release_calendar_1d.py`,
loaded read-only by path) and writes the raw event dates to `docs/research25/data/events.json`.

    uv run python scripts/r25_events.py [path/to/macro_release_calendar_1d.py]
"""

import datetime
import importlib.util
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

src = Path(sys.argv[1] if len(sys.argv) > 1 else
           "../research_lab/lab/data/sources/macro_release_calendar_1d.py").resolve()
spec = importlib.util.spec_from_file_location("lab_macro", src)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def get(url, params=None):
    if params:
        url += "?" + urllib.parse.urlencode(params)
    # ALFRED drops the custom agent and federalreserve.gov refuses the default urllib one (2026-12-24)
    hdr = {} if "stlouisfed.org" in url else {"User-Agent": "qlab-research/1.0"}
    req = urllib.request.Request(url, headers=hdr)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(5)


Y0, Y1 = 2015, 2026
cpi = [d for d in M._alfred_dates(get, 10) if Y0 <= d.year <= Y1]
emp = [d for d in M._alfred_dates(get, 50) if Y0 <= d.year <= Y1]


def one_per_month(dates, keep_last):
    """ALFRED release dates include revision-only vintages (CPI seasonal factors a few days before the January
    CPI in February; Employment Situation benchmark/seasonal revisions after the release). Keep one date per
    month: the later for CPI, the earlier for NFP. Returns (kept, dropped)."""
    by = {}
    for d in dates:
        by.setdefault((d.year, d.month), []).append(d)
    kept = [max(v) if keep_last else min(v) for v in by.values()]
    return sorted(kept), sorted(set(dates) - set(kept))


cpi, cpi_drop = one_per_month(cpi, keep_last=True)
emp, emp_drop = one_per_month(emp, keep_last=False)
fomc = set()
for y in range(Y0, 2021):
    fomc |= M._fomc_historical(get, y)
fomc |= M._fomc_recent(get)
fomc = sorted(d for d in fomc if Y0 <= d.year <= Y1)
M._check_counts(cpi, "cpi", 9, 14, Y0, 2024)
M._check_counts(emp, "empsit", 9, 14, Y0, 2024)
M._check_counts(fomc, "fomc", 7, 8, Y0, 2026)
out = {"generated": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
       "sources": {"cpi": "ALFRED release dates, rid 10 (alfred.stlouisfed.org/release/downloaddates)",
                   "nfp": "ALFRED release dates, rid 50 Employment Situation",
                   "fomc": "federalreserve.gov fomchistorical<year>.htm (to 2020), fomccalendars.htm (2021+); "
                           "scheduled meetings only, statement day = last meeting day"},
       "caveats": "Realized release dates, not vintage schedules: postponed releases (2025 shutdown) sit on the "
                  "late date. Unscheduled FOMC actions (2020-03-03, 2020-03-15) are not included.",
       "dropped_revision_dates": {"cpi": [d.isoformat() for d in cpi_drop], "nfp": [d.isoformat() for d in emp_drop]},
       "parser": str(src.relative_to(Path.cwd().parent)) if src.is_relative_to(Path.cwd().parent) else str(src),
       "events": {"cpi": [d.isoformat() for d in cpi], "nfp": [d.isoformat() for d in emp],
                  "fomc": [d.isoformat() for d in fomc]}}
p = Path("docs/research25/data/events.json")
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(json.dumps(out, indent=1))
print({k: len(v) for k, v in out["events"].items()}, "->", p)
for k, v in out["events"].items():
    print(k, v[:2], "...", v[-3:])
