"""Price data for the watchlist: Yahoo (stocks/ETFs, total return from close + dividends) and Binance spot (crypto)."""

import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from qlab.research20 import data as D

NY = ZoneInfo("America/New_York")
WATCHLIST = Path("config/scanner_watchlist.toml")


def load_watchlist(path: Path = WATCHLIST) -> dict[str, list[str]]:
    w = tomllib.loads(path.read_text()) if path.exists() else {}
    return {"stocks": [str(x).upper() for x in w.get("stocks", [])], "crypto": [str(x).upper() for x in w.get("crypto", [])]}


def stock_series(ticker: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(dates, total-return index, split-adjusted close) from 2 years of Yahoo daily bars; dividends reinvested on
    the ex-date."""
    p = D.parse_yahoo(D.fetch_yahoo(ticker, "2y"))
    b = D.tr_bars(p)
    k = finished(b["dates"], datetime.now(NY))
    return b["dates"][:k], np.cumprod(1.0 + b["tr"])[:k], p["close"][:k]


def finished(dates: np.ndarray, now_ny: datetime) -> int:
    """Number of finished bars: today's New York bar counts only after 16:15 local time (Yahoo serves it live)."""
    today = np.datetime64(now_ny.date(), "D")
    live = len(dates) and dates[-1] == today and (now_ny.hour, now_ny.minute) < (16, 15)
    return len(dates) - 1 if live else len(dates)


def parse_klines(rows: list, now_ms: int) -> tuple[np.ndarray, np.ndarray]:
    """Binance 1d klines -> (UTC dates, close) of the finished candles only (close time < now)."""
    done = [r for r in rows if int(r[6]) < now_ms]
    dates = np.array([datetime.fromtimestamp(int(r[0]) / 1000, timezone.utc).date() for r in done], dtype="datetime64[D]")
    return dates, np.array([float(r[4]) for r in done])


def crypto_series(symbol: str, days: int = 400) -> tuple[np.ndarray, np.ndarray]:
    rows = D._get(f"https://api.binance.com/api/v3/klines?symbol={symbol}&interval=1d&limit={days}")
    if not isinstance(rows, list) or not rows:
        raise D.FetchError(f"{symbol}: Binance without rows")
    return parse_klines(rows, int(time.time() * 1000))
