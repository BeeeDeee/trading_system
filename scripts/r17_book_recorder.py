"""Phase B of docs/research17/SLIPPAGE_PLAN.md: raw recorder of the Binance USDT-M book for BTC and the LEAD followers.

Streams (routed URLs since 2026-04-23): `/public` bookTicker + depth20 (250 ms), `/market` aggTrade, per symbol.
Every message is stored untouched as one line `<local receive ms> <raw json>` in an hourly gzip file
`data/book17/raw/YYYY-MM-DD/HH.jsonl.gz`; connection events are lines `<ms> #CONNECT|#DISCONNECT <name>`.

Retention: hourly files older than RETENTION_H are deleted unless they lie within PROTECT_MIN minutes of a fill moment
(entry or exit) of a trade in the latest `forward_*.json` of research 17. The symbol set is BTC plus the followers of
the current and the next month (`data/raw/binance_forward17/members.json`); when it changes the process exits and
systemd restarts it.

  python scripts/r17_book_recorder.py            # run (systemd unit scripts/r17-book-recorder.service)
  python scripts/r17_book_recorder.py status     # what is recorded, size, gaps
"""

import asyncio
import gzip
import json
import logging
import signal
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/book17/raw"
MEMBERS = ROOT / "data/raw/binance_forward17/members.json"
RESULTS = ROOT / "docs/research17/results"
WS_PUBLIC, WS_MARKET = "wss://fstream.binance.com/public", "wss://fstream.binance.com/market"
RETENTION_H = 72
PROTECT_MIN = 20
ROTATE_S = 23 * 3600
IDLE_S = 30
HOUSEKEEP_S = 3600
log = logging.getLogger("book17")


def symbols(now: datetime) -> list[str]:
    mem = json.loads(MEMBERS.read_text())["members"]
    nxt = (now.replace(day=1) + timedelta(days=32)).strftime("%Y-%m")
    cur = now.strftime("%Y-%m")
    out = {"BTCUSDT"} | set(mem.get(nxt, []))
    # the membership of a month is published a few days into it; until then the latest known month is used
    out |= set(next((mem[m] for m in sorted(mem, reverse=True) if m <= cur and mem[m]), []))
    return sorted(out)


def streams(syms: list[str]) -> tuple[list[str], list[str]]:
    pub = [f"{s.lower()}@{k}" for s in syms for k in ("bookTicker", "depth20")]
    return pub, [f"{s.lower()}@aggTrade" for s in syms]


class HourlyWriter:
    """Append-only gzip lines, a new file per UTC hour; flushed every few seconds so a crash loses little."""

    def __init__(self) -> None:
        self.key, self.f, self.last_flush = None, None, time.monotonic()

    def write(self, line: str, now_ms: int) -> None:
        t = datetime.fromtimestamp(now_ms / 1000, timezone.utc)
        key = t.strftime("%Y-%m-%d/%H")
        if key != self.key:
            self.close()
            p = RAW / f"{key}.jsonl.gz"
            p.parent.mkdir(parents=True, exist_ok=True)
            self.f, self.key = gzip.open(p, "at", compresslevel=4), key
        self.f.write(line + "\n")
        if time.monotonic() - self.last_flush > 5:
            self.f.flush()
            self.last_flush = time.monotonic()

    def close(self) -> None:
        if self.f:
            self.f.close()
        self.f = self.key = None


def fill_moments() -> list[float]:
    """Entry and exit fill times (epoch s) of the trades in the latest forward result: close of the signal candle
    (entry label + 15 min) and 16 candles later."""
    files = sorted(RESULTS.glob("forward_2*.json"))
    if not files:
        return []
    out = []
    for tr in json.loads(files[-1].read_text()).get("trades", []):
        t = datetime.fromisoformat(tr["entry"]).replace(tzinfo=timezone.utc).timestamp() + 900
        out += [t, t + 16 * 900]
    return out


def housekeep(now: datetime) -> int:
    moments, removed = fill_moments(), 0
    cutoff = now - timedelta(hours=RETENTION_H)
    for p in sorted(RAW.glob("*/*.jsonl.gz")):
        h0 = datetime.strptime(f"{p.parent.name} {p.name[:2]}", "%Y-%m-%d %H").replace(tzinfo=timezone.utc)
        if h0 + timedelta(hours=1) > cutoff:
            continue
        lo, hi = h0.timestamp() - PROTECT_MIN * 60, h0.timestamp() + 3600 + PROTECT_MIN * 60
        if any(lo <= t <= hi for t in moments):
            continue
        p.unlink()
        removed += 1
    for d in RAW.glob("*"):
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()
    return removed


async def connection(name: str, base: str, names: list[str], writer: HourlyWriter, stop: asyncio.Event) -> None:
    import websockets
    backoff = 1.0
    url = f"{base}/stream?streams={'/'.join(names)}"
    while not stop.is_set():
        try:
            async with websockets.connect(url, open_timeout=15, ping_interval=20, ping_timeout=20,
                                          max_size=8 * 2**20, close_timeout=5) as ws:
                t0 = time.monotonic()
                writer.write(f"{int(time.time() * 1000)} #CONNECT {name}", int(time.time() * 1000))
                log.info("%s connected", name)
                backoff = 1.0
                while not stop.is_set() and time.monotonic() - t0 < ROTATE_S:
                    try:
                        raw = await asyncio.wait_for(ws.recv(), IDLE_S)
                    except asyncio.TimeoutError:
                        raise ConnectionError(f"no message for {IDLE_S}s")
                    ms = int(time.time() * 1000)
                    writer.write(f"{ms} {raw}", ms)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - every failure is a reconnect
            log.warning("%s: %s: %s", name, type(e).__name__, e)
        ms = int(time.time() * 1000)
        writer.write(f"{ms} #DISCONNECT {name}", ms)
        await asyncio.sleep(backoff)
        backoff = min(backoff * 2, 60)


async def main() -> None:
    syms = symbols(datetime.now(timezone.utc))
    pub, mkt = streams(syms)
    log.info("recording %d symbols: %s", len(syms), ",".join(syms))
    stop, writer = asyncio.Event(), HourlyWriter()
    loop = asyncio.get_running_loop()
    for sg in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sg, stop.set)
    tasks = [asyncio.create_task(connection("public", WS_PUBLIC, pub, writer, stop)),
             asyncio.create_task(connection("market", WS_MARKET, mkt, writer, stop))]
    last = time.monotonic()
    try:
        while not stop.is_set():
            await asyncio.sleep(5)
            if time.monotonic() - last >= HOUSEKEEP_S:
                last = time.monotonic()
                n = housekeep(datetime.now(timezone.utc))
                log.info("housekeeping: %d files removed", n)
                if symbols(datetime.now(timezone.utc)) != syms:
                    log.info("symbol set changed, restarting")
                    break
    finally:
        stop.set()
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        writer.close()


def status() -> None:
    files = sorted(RAW.glob("*/*.jsonl.gz"))
    size = sum(p.stat().st_size for p in files)
    print(f"{len(files)} hourly files, {size / 1e6:.0f} MB, {files[0].parent.name}/{files[0].name[:2]} .. "
          f"{files[-1].parent.name}/{files[-1].name[:2]}" if files else "no data")
    for p in files[-3:]:
        n = {"book": 0, "depth": 0, "trade": 0, "events": 0}
        try:                                                     # the file of the running hour has no gzip trailer yet
            with gzip.open(p, "rt") as f:
                for ln in f:
                    if "#C" in ln[:20] or "#D" in ln[:20]:
                        n["events"] += 1
                    elif "bookTicker" in ln[:60]:
                        n["book"] += 1
                    elif "depth" in ln[:60]:
                        n["depth"] += 1
                    elif "aggTrade" in ln[:60]:
                        n["trade"] += 1
        except EOFError:
            pass
        print(p.parent.name, p.name, f"{p.stat().st_size / 1e6:.1f} MB", n)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "status":
        status()
    else:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
        asyncio.run(main())
