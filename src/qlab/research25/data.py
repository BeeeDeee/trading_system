"""1h bars, books, stages, vault and registries of research 25 (prereg §3, §4).

One asset = a dict of equal-length arrays over its 1h bars (in time order, no gaps in the index for crypto,
RTH bars only for ETF/stocks):

- `t_ms` bar start (epoch ms, UTC), `date` the bar's trading date (UTC day for crypto, ET date for RTH books),
- `o, h, l, c` prices (missing crypto bars carry the previous close), `real` (a full bar exists),
- `fund` perp funding rate settled inside the bar (0 where none),
- `m_id, h_id, day_id` group ids of the M, H and "previous day" bars (non-decreasing),
- `m_last, h_last` the bar is the last 1h bar of its M / H group. These are calendar facts (known in advance),
  not price data, so they may look at the next bar's timestamp.

Bar t covers [t_ms, t_ms + 1h); its close is known at the end of the bar.
"""

import os
from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from qlab.validation.registry import TrialRegistry, current_commit
from qlab.validation.vault import Vault

HOUR_MS = 3_600_000
FINAL_ENV = "QLAB_R25_METHODOLOGY"


@dataclass(frozen=True)
class Book:
    name: str
    assets: tuple[str, ...]
    dev: tuple[date, date]
    holdout: tuple[date, date]
    halves: tuple[tuple[date, date], tuple[date, date]]
    periods_per_year: int
    cost: float                # per side, fraction of notional
    sigma_window: int          # C2 window in 1h bars
    t_max: int                 # max holding period in 1h bars
    t_long: int                # max holding period of the long exit schemes E6-E9 (prereg §14, extension X)
    earnings_blackout: bool = False

    @property
    def registry_path(self) -> Path:
        return Path(f"runs/registry/research25_{self.name.lower()}.sqlite")

    def vault(self) -> Vault:
        return Vault(self.dev[1], Path(f"runs/vault_r25/{self.name.lower()}/frozen.lock"),
                     Path(f"runs/vault_r25/{self.name.lower()}/vault.log"))

    def registry(self) -> TrialRegistry:
        return TrialRegistry(self.registry_path)


CRYPTO = Book("CRYPTO", ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "BNBUSDT"),
              dev=(date(2020, 1, 1), date(2023, 12, 31)), holdout=(date(2024, 1, 1), date(2026, 9, 30)),
              halves=((date(2024, 1, 1), date(2025, 4, 30)), (date(2025, 5, 1), date(2026, 9, 30))),
              periods_per_year=365, cost=7.5e-4, sigma_window=240, t_max=120, t_long=720)
ETF = Book("ETF", ("SPY", "QQQ", "IWM", "SMH", "GLD", "TLT", "XLE"),
           dev=(date(2016, 1, 4), date(2022, 12, 31)), holdout=(date(2023, 1, 3), date(2026, 9, 25)),
           halves=((date(2023, 1, 3), date(2024, 10, 31)), (date(2024, 11, 1), date(2026, 9, 25))),
           periods_per_year=252, cost=2e-4, sigma_window=140, t_max=35, t_long=140)
STOCKS = Book("STOCKS", ("NVDA", "TSLA", "AAPL", "MSFT", "META"),
              dev=ETF.dev, holdout=ETF.holdout, halves=ETF.halves,
              periods_per_year=252, cost=3e-4, sigma_window=140, t_max=35, t_long=140,
              earnings_blackout=True)
BOOKS = {b.name: b for b in (CRYPTO, ETF, STOCKS)}


def to_date(d: date) -> np.datetime64:
    return np.datetime64(d, "D")


def epoch_ms(d: date) -> int:
    return int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp()) * 1000


# ---------------------------------------------------------------------------------------------- crypto

CRYPTO_GRID_START = date(2020, 1, 1)
CRYPTO_GRID_END = date(2026, 9, 30)      # last 1h bar 23:00 UTC


def crypto_15m_path(snapshot: str, sym: str) -> Path:
    return Path("data/derived") / snapshot / "r15_15m" / "perp" / f"{sym}.npz"


def crypto_cache_path(snapshot: str, sym: str) -> Path:
    return Path("data/derived") / snapshot / "r25_1h" / f"{sym}.npz"


def crypto_calendar(t_ms: np.ndarray) -> dict[str, np.ndarray]:
    hour = t_ms // HOUR_MS
    return {"m_id": hour // 4, "h_id": hour // 24, "day_id": hour // 24,
            "m_last": hour % 4 == 3, "h_last": hour % 24 == 23,
            "date": (t_ms // 1000).astype("datetime64[s]").astype("datetime64[D]")}


def build_crypto(snapshot: str, sym: str) -> Path:
    """research 15 perp 15m panel -> 1h bars on the UTC grid [CRYPTO_GRID_START, CRYPTO_GRID_END]."""
    with np.load(crypto_15m_path(snapshot, sym)) as z:
        t0 = int(z["t0"])
        o, h, l, c, real, fund = (z[k] for k in ("o", "h", "l", "c", "real", "funding"))
    if t0 % 4:
        raise ValueError(f"{sym}: 15m panel does not start on a full hour")
    n = len(c) // 4
    o4, h4, l4, c4 = (x[:4 * n].reshape(n, 4) for x in (o, h, l, c))
    out = {"o": o4[:, 0].copy(), "h": h4.max(1), "l": l4.min(1), "c": c4[:, 3].copy(),
           "real": real[:4 * n].reshape(n, 4).all(1),
           "fund": np.nan_to_num(fund[:4 * n].reshape(n, 4)).sum(1)}
    t_ms = (t0 // 4 + np.arange(n, dtype=np.int64)) * HOUR_MS
    lo, hi = epoch_ms(CRYPTO_GRID_START), epoch_ms(CRYPTO_GRID_END) + 24 * HOUR_MS
    keep = (t_ms >= lo) & (t_ms < hi)
    keep &= np.cumsum(out["real"]) > 0                         # start at the first real bar (no NaN prices)
    out = {k: v[keep] for k, v in out.items()}
    if not all(np.isfinite(out[k]).all() for k in ("o", "h", "l", "c")):
        raise ValueError(f"{sym}: non-finite prices after the first real bar")
    out["t_ms"] = t_ms[keep]
    p = crypto_cache_path(snapshot, sym)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, **out)
    return p


def _load_crypto(snapshot: str, sym: str, end: date | None) -> dict[str, np.ndarray]:
    with np.load(crypto_cache_path(snapshot, sym)) as z:
        d = {k: z[k] for k in z.files}
    d.update(crypto_calendar(d["t_ms"]))
    if end is not None:                                        # the dev stage never sees later bars
        n = int((d["date"] <= to_date(end)).sum())
        d = {k: v[:n].copy() for k, v in d.items()}
    return d


# ---------------------------------------------------------------------------------------------- RTH (ETF, stocks)

RTH_START = date(2016, 1, 4)             # first SIP day on Alpaca
RTH_END = date(2026, 9, 25)              # last day of the ETF/STOCKS holdout (inclusive)
EARNINGS_SNAPSHOT = "sharadar_2026-09-25"
RTH_SNAPSHOT = "alpaca_2026-12-24"       # 30m SIP bars and the NYSE calendar (prereg §14, 2026-12-24)
ET = ZoneInfo("America/New_York")
HALF_MS = HOUR_MS // 2


def rth_cache_path(snapshot: str, sym: str) -> Path:
    return Path("data/derived") / snapshot / "r25_1h" / f"{sym}.npz"


def rth_slots(cal: list[dict]) -> dict[str, np.ndarray]:
    """1h RTH slots of every trading day in the calendar, anchored at the open: 9:30, 10:30, ... and a last
    shorter slot when the session does not end on the hour grid (15:30-16:00, or 12:30-13:00 on early closes).

    Returns slot start/end (epoch ms UTC), ET date, global day index, last slot of the day, last slot of the
    week (Monday-based week; the week ends on its last trading day)."""
    start, end, day, didx = [], [], [], []
    for i, row in enumerate(cal):
        d = date.fromisoformat(row["date"])
        if not RTH_START <= d <= RTH_END:
            continue
        op = datetime.combine(d, time.fromisoformat(row["open"]), ET)
        cl = datetime.combine(d, time.fromisoformat(row["close"]), ET)
        a, b = int(op.timestamp() * 1000), int(cl.timestamp() * 1000)
        if (b - a) % HALF_MS:
            raise ValueError(f"{d}: session is not a whole number of half hours")
        for s0 in range(a, b, HOUR_MS):
            start.append(s0)
            end.append(min(s0 + HOUR_MS, b))
            day.append(np.datetime64(d, "D"))
            didx.append(i)
    start, end = np.array(start, np.int64), np.array(end, np.int64)
    day, didx = np.array(day, "datetime64[D]"), np.array(didx, np.int64)
    last_day = np.r_[didx[1:] != didx[:-1], True]
    week = (day.astype(np.int64) + 3) // 7                     # 1970-01-01 was a Thursday -> Monday weeks
    last_week = np.r_[week[1:] != week[:-1], True]
    return {"start": start, "end": end, "date": day, "day_idx": didx, "m_last": last_day, "week": week,
            "h_last": last_week}


def aggregate_rth(raw: dict[str, np.ndarray], slots: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """30-minute bars -> 1h RTH bars. Bars outside the session are dropped. A slot is `real` when all of its
    30-minute bars exist; an empty slot carries the previous close (no entry in it, prereg §3)."""
    t = raw["t_ms"]
    if np.any(np.diff(t) <= 0):
        raise ValueError("30-minute bars are not strictly increasing")
    i = np.searchsorted(slots["start"], t, side="right") - 1
    inside = (i >= 0) & (t < slots["end"][np.maximum(i, 0)])
    i, t = i[inside], t[inside]
    o, h, l, c, v = (raw[k][inside] for k in ("o", "h", "l", "c", "v"))
    if np.any((t - slots["start"][i]) % HALF_MS):
        raise ValueError("30-minute bar off the half-hour grid")
    n = len(slots["start"])
    cnt = np.bincount(i, minlength=n)
    first = np.searchsorted(i, np.arange(n), side="left")
    last = np.searchsorted(i, np.arange(n), side="right") - 1
    has = cnt > 0
    out = {k: np.full(n, np.nan) for k in ("o", "h", "l", "c")}
    out["o"][has], out["c"][has] = o[first[has]], c[last[has]]
    hh, ll = np.full(n, -np.inf), np.full(n, np.inf)
    np.maximum.at(hh, i, h)
    np.minimum.at(ll, i, l)
    out["h"][has], out["l"][has] = hh[has], ll[has]
    out["v"] = np.bincount(i, weights=v, minlength=n)
    out["real"] = cnt == (slots["end"] - slots["start"]) // HALF_MS
    # carry the previous close into empty slots
    idx = np.where(has, np.arange(n), -1)
    np.maximum.accumulate(idx, out=idx)
    carry = ~has & (idx >= 0)
    for k in ("o", "h", "l", "c"):
        out[k][carry] = out["c"][idx[carry]]
    out["n30"] = cnt
    return out


def build_rth(snapshot: str, sym: str) -> Path:
    from qlab.research25 import alpaca
    slots = rth_slots(alpaca.load_calendar(snapshot))
    out = aggregate_rth(alpaca.load_raw(snapshot, sym), slots)
    keep = np.cumsum(out["real"]) > 0
    out = {k: v[keep] for k, v in out.items()}
    for k in ("start", "date", "day_idx", "m_last", "week", "h_last"):
        out[k] = slots[k][keep]
    if not all(np.isfinite(out[k]).all() for k in ("o", "h", "l", "c")):
        raise ValueError(f"{sym}: non-finite prices after the first real bar")
    out["t_ms"] = out.pop("start")
    out["fund"] = np.zeros(len(out["c"]))
    p = rth_cache_path(snapshot, sym)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, **out)
    return p


def earnings_days(tickers: tuple[str, ...], sharadar: str = EARNINGS_SNAPSHOT) -> dict[str, np.ndarray]:
    """8-K Item 2.02 filing dates (Sharadar event code 22) per ticker."""
    import polars as pl
    e = (pl.read_parquet(Path("data/parquet") / sharadar / "events.parquet")
         .filter(pl.col("ticker").is_in(list(tickers)) & pl.col("eventcodes").str.split("|").list.contains("22")))
    return {t: np.unique(e.filter(pl.col("ticker") == t)["date"].to_numpy().astype("datetime64[D]"))
            for t in tickers}


def blackout_days(trading_days: np.ndarray, earn: np.ndarray, before: int = 5, after: int = 1) -> np.ndarray:
    """Trading days with no new position: the `before` trading days before the release day E, E itself and the
    `after` trading days after it (prereg §6; E itself is included, see §14 2026-12-24). A filing on a
    non-trading day belongs to the next trading day."""
    bad = np.zeros(len(trading_days), bool)
    for k in np.searchsorted(trading_days, earn, side="left"):
        if k < len(trading_days):
            bad[max(0, k - before):k + after + 1] = True
    return bad


def eve_days(trading_days: np.ndarray, earn: np.ndarray) -> np.ndarray:
    """The trading day before each release day E: every position is closed at its last bar (prereg §14, X)."""
    bad = np.zeros(len(trading_days), bool)
    k = np.searchsorted(trading_days, earn, side="left")
    k = k[(k >= 1) & (k <= len(trading_days))] - 1
    bad[k] = True
    return bad


def rth_calendar(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {"m_id": d["day_idx"], "day_id": d["day_idx"], "h_id": d["week"],
            "m_last": d["m_last"], "h_last": d["h_last"]}


def _load_rth(book: Book, snapshot: str, sym: str, end: date | None,
              earn: dict[str, np.ndarray] | None) -> dict[str, np.ndarray]:
    with np.load(rth_cache_path(snapshot, sym)) as z:
        d = {k: z[k] for k in z.files}
    d.update(rth_calendar(d))
    if earn is not None:                                       # exchange calendar, not the asset's own days
        from qlab.research25 import alpaca
        days = np.array([r["date"] for r in alpaca.load_calendar(snapshot)], "datetime64[D]")
        bad_day = blackout_days(days, earn[sym])[np.searchsorted(days, d["date"])]
        d["blackout"] = np.r_[bad_day[1:], False]               # signal at t fills at t+1
        d["blackout_hold"] = d["blackout"]                      # B_HTF is flat over the same days
        d["fclose"] = eve_days(days, earn[sym])[np.searchsorted(days, d["date"])] & d["m_last"]
    if end is not None:
        n = int((d["date"] <= to_date(end)).sum())
        d = {k: v[:n].copy() for k, v in d.items()}
    return d


# ---------------------------------------------------------------------------------------------- loading

def _load(book: Book, snapshot: str, end: date | None) -> dict[str, dict[str, np.ndarray]]:
    if book is CRYPTO:
        return {s: _load_crypto(snapshot, s, end) for s in book.assets}
    earn = earnings_days(book.assets) if book.earnings_blackout else None
    return {s: _load_rth(book, snapshot, s, end, earn) for s in book.assets}


def load_dev(book: Book, snapshot: str) -> dict[str, dict[str, np.ndarray]]:
    v = book.vault()
    out = _load(book, snapshot, book.dev[1])
    for d in out.values():
        v.check_dev_only(d["date"])
    return out


def load_final(book: Book, snapshot: str) -> dict[str, dict[str, np.ndarray]]:
    book.vault().check_final_session(os.environ.get(FINAL_ENV, ""), snapshot, current_commit())
    return _load(book, snapshot, None)
