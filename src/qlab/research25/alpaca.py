"""Alpaca market data download for the ETF and STOCKS books (prereg §3, §13).

30-minute SIP bars with `adjustment=all` and the trading calendar (session open/close per day, early
closes included). Keys come from `~/.config/alpaca/env` (`APCA_API_KEY_ID=...`, `APCA_API_SECRET_KEY=...`),
never from the repository. Raw downloads go to `data/raw/alpaca/<snapshot>/` and are not committed.
"""

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

import numpy as np

DATA_URL = "https://data.alpaca.markets/v2/stocks/bars"
CALENDAR_URL = "https://paper-api.alpaca.markets/v2/calendar"
KEY_FILE = Path.home() / ".config" / "alpaca" / "env"
MIN_INTERVAL = 60 / 190          # stay below the 200 calls/min limit


def load_keys(path: Path = KEY_FILE) -> dict[str, str]:
    keys = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            keys[k.strip().removeprefix("export ").strip()] = v.strip().strip("'\"")
    missing = {"APCA_API_KEY_ID", "APCA_API_SECRET_KEY"} - keys.keys()
    if missing:
        raise RuntimeError(f"{path}: missing {sorted(missing)}")
    return keys


class Client:
    def __init__(self, keys: dict[str, str] | None = None):
        k = keys or load_keys()
        self.headers = {"APCA-API-KEY-ID": k["APCA_API_KEY_ID"], "APCA-API-SECRET-KEY": k["APCA_API_SECRET_KEY"],
                        "Accept": "application/json"}
        self._last = 0.0
        self.calls = 0

    def get(self, url: str, params: dict) -> object:
        q = url + "?" + urllib.parse.urlencode(params)
        for attempt in range(6):
            wait = self._last + MIN_INTERVAL - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            self.calls += 1
            try:
                with urllib.request.urlopen(urllib.request.Request(q, headers=self.headers), timeout=60) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504) and attempt < 5:
                    time.sleep(2 ** attempt * 2)
                    continue
                raise RuntimeError(f"HTTP {e.code} for {url} {params.get('symbols', '')}") from None
            except (urllib.error.URLError, TimeoutError):
                if attempt < 5:
                    time.sleep(2 ** attempt * 2)
                    continue
                raise
        raise AssertionError("unreachable")

    def bars_30min(self, sym: str, start: date, end: date) -> dict[str, np.ndarray]:
        """All 30-minute bars of `sym` with start in [start, end) (UTC dates), all sessions."""
        rows, token = [], None
        while True:
            p = {"symbols": sym, "timeframe": "30Min", "start": f"{start}T00:00:00Z", "end": f"{end}T00:00:00Z",
                 "adjustment": "all", "feed": "sip", "limit": 10000, "sort": "asc"}
            if token:
                p["page_token"] = token
            js = self.get(DATA_URL, p)
            rows += js.get("bars", {}).get(sym, []) or []
            token = js.get("next_page_token")
            if not token:
                break
        t = np.array([np.datetime64(r["t"].replace("Z", ""), "ms").astype(np.int64) for r in rows], np.int64)
        out = {"t_ms": t}
        for k in ("o", "h", "l", "c", "v", "vw"):
            out[k] = np.array([r[k] for r in rows], float)
        out["n"] = np.array([r["n"] for r in rows], np.int64)
        return out

    def calendar(self, start: date, end: date) -> list[dict]:
        return self.get(CALENDAR_URL, {"start": str(start), "end": str(end)})


def raw_dir(snapshot: str) -> Path:
    return Path("data/raw/alpaca") / snapshot


def save_raw(snapshot: str, sym: str, bars: dict[str, np.ndarray]) -> Path:
    p = raw_dir(snapshot) / "bars30" / f"{sym}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, **bars)
    return p


def load_raw(snapshot: str, sym: str) -> dict[str, np.ndarray]:
    with np.load(raw_dir(snapshot) / "bars30" / f"{sym}.npz") as z:
        return {k: z[k] for k in z.files}


def load_calendar(snapshot: str) -> list[dict]:
    return json.loads((raw_dir(snapshot) / "calendar.json").read_text())
