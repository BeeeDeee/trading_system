"""Research 28: daily `metrics` (open interest) and `bookDepth` archives of the M5 perps (prereg §3).

    uv run python scripts/r28_download.py            # idempotent; every zip is checked against its CHECKSUM

Raw zips go to data/raw/binance_r28/<kind>/<SYM>/. A 404 is recorded as a missing day in manifest.json.
"""

import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw/binance_r28"
BASE = "https://data.binance.vision/data/futures/um/daily"
SYMS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT")
START = {"metrics": date(2021, 12, 1), "bookDepth": date(2023, 1, 1)}
END = date(2026, 9, 30)


def get(url: str) -> bytes | None:
    for i in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2 ** i)
        except OSError:
            time.sleep(2 ** i)
    raise RuntimeError(url)


def one(job: tuple[str, str, date]) -> tuple[str, str]:
    kind, s, d = job
    name = f"{s}-{kind}-{d}.zip"
    f = RAW / kind / s / name
    if f.exists():
        return "have", name
    url = f"{BASE}/{kind}/{s}/{name}"
    try:
        z = get(url)
        if z is None:
            return "missing", name
        c = get(url + ".CHECKSUM")
    except RuntimeError:
        return "error", name
    if c is not None and hashlib.sha256(z).hexdigest() != c.decode().split()[0]:
        return "error", name
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".part")
    tmp.write_bytes(z)
    tmp.rename(f)
    return "new", name


if __name__ == "__main__":
    jobs = [(k, s, START[k] + timedelta(i)) for k in ("metrics", "bookDepth") for s in SYMS
            for i in range((END - START[k]).days + 1)]
    out: dict[str, list[str]] = {}
    with ThreadPoolExecutor(16) as ex:
        for n, (st, name) in enumerate(ex.map(one, jobs)):
            out.setdefault(st, []).append(name)
            if n % 1000 == 0:
                print(n, len(jobs), {k: len(v) for k, v in out.items()}, flush=True)
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / "manifest.json").write_text(json.dumps({"counts": {k: len(v) for k, v in out.items()},
                                                   "missing": out.get("missing", []), "errors": out.get("error", [])}, indent=1))
    print({k: len(v) for k, v in out.items()})
    sys.exit(1 if out.get("error") else 0)
