"""Phase B of docs/research17/SLIPPAGE_PLAN.md: skluz from the recorded book (scripts/r17_book_recorder.py).

At a moment T (close of a candle) a market order of Q USDT submitted at T + L seconds walks the last depth20 snapshot
that was received at or before the submission. Cost is reported against two references:
  vs_ref  the paper price: last aggTrade price at or before T (what the backtest fills at)  -> slippage + drift
  vs_mid  the mid of the last bookTicker at the submission                                    -> spread + impact only
A size that the 20 levels cannot absorb is censored (reported as a share), never extrapolated.

Moments: `event` = entry/exit fills of the trades in the latest docs/research17/results/forward_*.json (fill = entry
label + 15 min; exit 16 candles later), `control` = candle boundaries of the followers without a trade of theirs.

  python scripts/r17_book_measure.py            # measures new moments, appends to runs/r17_book_measured.jsonl,
                                                # writes docs/research17/results/slippage_book.json (all moments so far)
"""

import bisect
import gzip
import json
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/book17/raw"
RESULTS = ROOT / "docs/research17/results"
OUT = RESULTS / "slippage_book.json"
STORE = ROOT / "runs/r17_book_measured.jsonl"      # every measured moment, kept after the raw hours are pruned
LATENCY_S = (0, 1, 3, 10)
SIZES = (1_000, 10_000, 100_000)
PRE_S, POST_S = 60, max(LATENCY_S) + 2           # window of raw messages kept per moment
SIDE = {"entry": "buy", "exit": "sell", "control": "buy"}
FEE_TAKER_BPS, PAPER_BPS = 5.0, 10.0


def load_members() -> list[str]:
    return sorted({s for v in json.loads((ROOT / "data/raw/binance_forward17/members.json").read_text())["members"].values()
                   for s in v})


def event_moments() -> list[dict]:
    files = sorted(RESULTS.glob("forward_2*.json"))
    out = []
    for tr in (json.loads(files[-1].read_text()).get("trades", []) if files else []):
        t = datetime.fromisoformat(tr["entry"]).replace(tzinfo=timezone.utc).timestamp() + 900
        out += [{"kind": "entry", "sym": tr["sym"], "t": t}, {"kind": "exit", "sym": tr["sym"], "t": t + 16 * 900}]
    return out


def control_moments(files: list[Path], syms: list[str], taken: set[tuple[str, float]]) -> list[dict]:
    out = []
    for p in files:
        h0 = datetime.strptime(f"{p.parent.name} {p.name[:2]}", "%Y-%m-%d %H").replace(tzinfo=timezone.utc).timestamp()
        for k in range(4):
            t = h0 + 900 * k
            out += [{"kind": "control", "sym": s, "t": t} for s in syms if (s, t) not in taken]
    return out


def read_lines(p: Path):
    """Lines of an hourly file; the running hour has no gzip trailer, so a premature end is not an error."""
    try:
        with gzip.open(p, "rt") as f:
            yield from f
    except (EOFError, OSError):
        return


def collect(files: list[Path], moments: list[dict]) -> None:
    """One pass over the files in time order: every moment collects the raw messages of its own window."""
    by_sym = defaultdict(list)
    for m in moments:
        m.update(trade=(None, None), book=[], depth=[])         # trade = (time, price) of the last aggTrade <= T
        by_sym[m["sym"]].append(m)
    starts = {}
    for s, ms in by_sym.items():
        ms.sort(key=lambda m: m["t"])
        starts[s] = [m["t"] * 1000 - PRE_S * 1000 for m in ms]
    for p in files:
        for ln in read_lines(p):
            sp = ln.find(" ")
            if sp < 0 or ln[sp + 1] != "{":
                continue
            ms = int(ln[:sp])
            a = ln.find('"stream":"', sp) + 10
            b = ln.find("@", a)
            sym = ln[a:b].upper()
            if sym not in starts:
                continue
            i = bisect.bisect_right(starts[sym], ms) - 1
            if i < 0:
                continue
            m = by_sym[sym][i]
            if ms > m["t"] * 1000 + POST_S * 1000:
                continue
            d = json.loads(ln[sp + 1:])["data"]
            kind = d["e"]
            if kind == "aggTrade":
                if d["T"] <= m["t"] * 1000 and (m["trade"][0] is None or d["T"] >= m["trade"][0]):
                    m["trade"] = (d["T"], float(d["p"]))
            elif kind == "bookTicker":
                m["book"].append((ms, float(d["b"]), float(d["a"])))
            elif kind == "depthUpdate":
                m["depth"].append((ms, [(float(x), float(y)) for x, y in d["b"]], [(float(x), float(y)) for x, y in d["a"]]))


def walk(levels: list[tuple[float, float]], quote: float) -> float | None:
    """VWAP of a market order of `quote` USDT over (price, qty) levels, None if the levels hold less."""
    spent, base = 0.0, 0.0
    for px, qty in levels:
        take = min(px * qty, quote - spent)
        spent += take
        base += take / px
        if spent >= quote - 1e-9:
            return spent / base
    return None


def measure(m: dict) -> dict:
    T, buy = m["t"] * 1000, SIDE[m["kind"]] == "buy"
    out = {k: m[k] for k in ("kind", "sym", "t")}
    if m["trade"][0] is None or T - m["trade"][0] > PRE_S * 1000 or not m["depth"] or not m["book"]:
        return {**out, "skip": "no_data"}
    ref = m["trade"][1]
    for L in LATENCY_S:
        S = T + L * 1000
        dep = [d for d in m["depth"] if d[0] <= S]
        bt = [b for b in m["book"] if b[0] <= S]
        if not dep or not bt or S - dep[-1][0] > 2000:
            out[f"L{L}"] = None                                   # no fresh snapshot (recorder gap)
            continue
        _, bids, asks = dep[-1]
        mid = (bt[-1][1] + bt[-1][2]) / 2
        side = sorted(asks) if buy else sorted(bids, reverse=True)
        sgn = 1 if buy else -1
        row = {"spread_bps": (bt[-1][2] - bt[-1][1]) / mid * 1e4,
               "depth_quote": sum(p * q for p, q in side)}
        for Q in SIZES:
            v = walk(side, Q)
            row[f"vs_ref_Q{Q}"] = None if v is None else sgn * (v / ref - 1) * 1e4
            row[f"vs_mid_Q{Q}"] = None if v is None else sgn * (v / mid - 1) * 1e4
        out[f"L{L}"] = row
    return out


def pct(x: list[float], p: float) -> float | None:
    return round(float(np.percentile(x, p)), 2) if x else None


def summarize(rows: list[dict], L: int) -> dict:
    sub = [r[f"L{L}"] for r in rows if r.get(f"L{L}")]
    out = {"n": len(sub), "spread_bps_median": pct([r["spread_bps"] for r in sub], 50),
           "depth_quote_median": pct([r["depth_quote"] for r in sub], 50)}
    for Q in SIZES:
        for ref in ("vs_ref", "vs_mid"):
            v = [r[f"{ref}_Q{Q}"] for r in sub if r[f"{ref}_Q{Q}"] is not None]
            out[f"{ref}_Q{Q}"] = {"median": pct(v, 50), "p75": pct(v, 75), "p90": pct(v, 90),
                                  "censored": round(1 - len(v) / len(sub), 3) if sub else None}
    return out


def hour_of(p: Path) -> float:
    return datetime.strptime(f"{p.parent.name} {p.name[:2]}", "%Y-%m-%d %H").replace(tzinfo=timezone.utc).timestamp()


def main() -> None:
    files = sorted(RAW.glob("*/*.jsonl.gz"))
    if not files:
        sys.exit("no recorded data")
    t_lo, t_hi = hour_of(files[0]), min(hour_of(files[-1]) + 3600, datetime.now(timezone.utc).timestamp())
    done = {}
    if STORE.exists():
        for ln in STORE.read_text().splitlines():
            r = json.loads(ln)
            done[(r["kind"], r["sym"], r["t"])] = r
    ev = [m for m in event_moments() if t_lo + PRE_S <= m["t"] <= t_hi - POST_S]
    taken = {(m["sym"], m["t"]) for m in event_moments()}
    followers = [s for s in load_members() if s != "BTCUSDT"]
    ctl = [m for m in control_moments(files, followers, taken) if t_lo + PRE_S <= m["t"] <= t_hi - POST_S]
    moments = [m for m in ev + ctl if (m["kind"], m["sym"], m["t"]) not in done]
    use = [p for p in files if any(hour_of(p) - POST_S <= m["t"] <= hour_of(p) + 3600 + PRE_S for m in moments)]
    collect(use, moments)
    new = [measure(m) for m in moments]
    with STORE.open("a") as f:
        for r in new:
            if "skip" not in r:
                f.write(json.dumps(r) + "\n")
                done[(r["kind"], r["sym"], r["t"])] = r
    print(f"{len(moments)} new moments, {sum('skip' not in r for r in new)} measured")
    rows = sorted(done.values(), key=lambda r: r["t"])
    ev = [r for r in rows if r["kind"] != "control"]
    ok = rows
    res = {"created_at": datetime.now(timezone.utc).isoformat(),
           "measured_range": [datetime.fromtimestamp(rows[0]["t"], timezone.utc).isoformat() if rows else None,
                              datetime.fromtimestamp(rows[-1]["t"], timezone.utc).isoformat() if rows else None],
           "measured": len(ok),
           "events_measured": {k: sum(1 for m in ev if m["kind"] == k) for k in ("entry", "exit")},
           "assumptions": {"taker_fee_bps": FEE_TAKER_BPS, "paper_bps_per_side": PAPER_BPS,
                           "method": "market order walks the last depth20 snapshot received at or before T+L; censored if 20 levels are not enough"},
           "by_kind": {k: {f"L{L}": summarize([r for r in ok if r["kind"] == k], L) for L in LATENCY_S}
                       for k in ("entry", "exit", "control")},
           "events": ev}
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("measured_range", "measured", "events_measured")}, indent=1))
    for k, v in res["by_kind"].items():
        s = v["L3"]
        print(k, "n", s["n"], "spread", s["spread_bps_median"], {q: (s[f"vs_ref_Q{q}"]["median"], s[f"vs_ref_Q{q}"]["p75"],
                                                                      s[f"vs_ref_Q{q}"]["censored"]) for q in SIZES})


if __name__ == "__main__":
    main()
