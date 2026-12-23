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
from datetime import date, datetime, timezone
from pathlib import Path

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
              periods_per_year=365, cost=7.5e-4, sigma_window=240, t_max=120)
ETF = Book("ETF", ("SPY", "QQQ", "IWM", "SMH", "GLD", "TLT", "XLE"),
           dev=(date(2016, 1, 4), date(2022, 12, 31)), holdout=(date(2023, 1, 3), date(2026, 9, 25)),
           halves=((date(2023, 1, 3), date(2024, 10, 31)), (date(2024, 11, 1), date(2026, 9, 25))),
           periods_per_year=252, cost=2e-4, sigma_window=140, t_max=35)
STOCKS = Book("STOCKS", ("NVDA", "TSLA", "AAPL", "MSFT", "META"),
              dev=ETF.dev, holdout=ETF.holdout, halves=ETF.halves,
              periods_per_year=252, cost=3e-4, sigma_window=140, t_max=35, earnings_blackout=True)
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


# ---------------------------------------------------------------------------------------------- loading

def load_dev(book: Book, snapshot: str) -> dict[str, dict[str, np.ndarray]]:
    if book is not CRYPTO:
        raise NotImplementedError("ETF/STOCKS bars need the Alpaca download (prereg §14, 2026-12-23)")
    v = book.vault()
    out = {s: _load_crypto(snapshot, s, book.dev[1]) for s in book.assets}
    for d in out.values():
        v.check_dev_only(d["date"])
    return out


def load_final(book: Book, snapshot: str) -> dict[str, dict[str, np.ndarray]]:
    book.vault().check_final_session(os.environ.get(FINAL_ENV, ""), snapshot, current_commit())
    if book is not CRYPTO:
        raise NotImplementedError
    return {s: _load_crypto(snapshot, s, None) for s in book.assets}
