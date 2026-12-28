"""Phase A of docs/research17/SLIPPAGE_PLAN.md: tape-based cost estimate of the LEAD fills on the history 2024+.

For every V01_base trade since 2024 (runs/r17_variants_history.json) the daily aggTrades ZIP of data.binance.vision is
streamed (one symbol-day at a time, deleted after use) and, at the paper fill moment (close of the signal candle) and
at the exit, a market order of Q USDT submitted L seconds later is replayed against the aggressive flow of the
opposite side. A control window 3 h before the entry (same symbol, same day, no signal) gives the unconditional cost.

  uv run python scripts/r17_slippage_hist.py run [workers]   # resumable, caches in runs/r17_slippage_cache/
  uv run python scripts/r17_slippage_hist.py report          # writes docs/research17/results/slippage_hist.json

Cost is slippage vs the paper reference (last trade before the fill moment) WITHOUT exchange fees; the report adds
the assumed taker fee separately. The estimate is a tape walk: it sees executed flow, not the resting book.
"""

import io
import json
import sys
import urllib.error
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import polars as pl

HIST = Path("runs/r17_variants_history.json")
CACHE = Path("runs/r17_slippage_cache")
OUT = Path("docs/research17/results/slippage_hist.json")
URL = "https://data.binance.vision/data/futures/um/daily/aggTrades/{s}/{s}-aggTrades-{d}.zip"
FROM = datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp()
LATENCY_S = (0, 1, 3, 10)
SIZES = (0, 1_000, 10_000, 100_000)       # USDT; 0 = first aggressive trade after submission
HORIZON_S = 10                             # the order must be filled by this much flow after submission (longer = drift, not impact)
REF_MAX_AGE_S = 60                         # no reference trade this recent = illiquid, window skipped
CONTROL_OFFSET_S = 3 * 3600
FEE_TAKER_BPS = 5.0                        # Binance USDT-M regular taker rate; BNB discount 4.5
PAPER_BPS = 10.0
FILLS = ("entry", "exit")


def trade_windows() -> dict[tuple[str, str], list[dict]]:
    """{(symbol, UTC day): windows}; one window = a moment, a kind (entry/exit/control) and a side."""
    d = json.loads(HIST.read_text())
    out = defaultdict(list)
    for tr in d["variants"]["V01_base"]["trades"]:
        k, sym = tr[0], d["symbols"][tr[1]]
        t_in, t_out = (k + 1) * 900, (k + 17) * 900          # close of the signal candle, close 16 candles later
        if t_in < FROM:
            continue
        for kind, t, side in (("entry", t_in, "buy"), ("exit", t_out, "sell"), ("control", t_in - CONTROL_OFFSET_S, "buy")):
            day = datetime.fromtimestamp(t, timezone.utc).date().isoformat()
            if kind == "control" and day != datetime.fromtimestamp(t_in, timezone.utc).date().isoformat():
                continue                                      # stay inside the file that the entry needs anyway
            out[(sym, day)].append({"kind": kind, "t": t, "side": side, "event": t_in, "ret": tr[2]})
    return out


def load_day(sym: str, day: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    req = urllib.request.Request(URL.format(s=sym, d=day))
    try:
        blob = urllib.request.urlopen(req, timeout=120).read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        raw = z.read(z.namelist()[0])
    df = pl.read_csv(io.BytesIO(raw), columns=["price", "quantity", "transact_time", "is_buyer_maker"])
    t = df["transact_time"].to_numpy()
    o = np.argsort(t, kind="stable")
    return t[o] / 1000.0, df["price"].to_numpy()[o], df["quantity"].to_numpy()[o], df["is_buyer_maker"].to_numpy()[o]


def measure(tape, w: dict) -> dict:
    ts, p, q, m = tape
    T, buy = float(w["t"]), w["side"] == "buy"
    i0 = np.searchsorted(ts, T, side="left")                  # first trade at or after T
    if i0 == 0 or T - ts[i0 - 1] > REF_MAX_AGE_S:
        return {**w, "skip": "no_reference"}
    ref = float(p[i0 - 1])
    res = {**w, "ref": ref}
    lo, hi = np.searchsorted(ts, T - 30), np.searchsorted(ts, T + 30)
    res["n_trades_30s"] = int(np.searchsorted(ts, T + 30) - i0)
    res["quote_30s"] = float((p[i0:np.searchsorted(ts, T + 30)] * q[i0:np.searchsorted(ts, T + 30)]).sum())
    # spread proxy: price step between consecutive trades of opposite aggressor within 1 s, around the moment
    pp, mm, tt = p[lo:hi], m[lo:hi], ts[lo:hi]
    if len(pp) > 2:
        flip = (mm[1:] != mm[:-1]) & (tt[1:] - tt[:-1] <= 1.0)
        step = np.where(mm[1:], pp[:-1] - pp[1:], pp[1:] - pp[:-1])[flip]   # ask-hit price minus bid-hit price
        step = step[step > 0]
        res["spread_bps"] = float(np.median(step / ref * 1e4)) if len(step) else None
    else:
        res["spread_bps"] = None
    for L in LATENCY_S:
        a = np.searchsorted(ts, T + L, side="left")
        b = np.searchsorted(ts, T + L + HORIZON_S, side="left")
        last = p[a - 1] if a > 0 else ref
        res[f"drift_L{L}"] = float((last / ref - 1) * (1 if buy else -1) * 1e4)
        side_mask = ~m[a:b] if buy else m[a:b]                  # aggressive buys hit asks, aggressive sells hit bids
        pa, qa = p[a:b][side_mask], q[a:b][side_mask]
        quote = np.cumsum(pa * qa)
        for Q in SIZES:
            key = f"cost_L{L}_Q{Q}"
            if len(pa) == 0 or (Q > 0 and quote[-1] < Q):
                res[key] = None                                 # censored: not enough opposite flow within the horizon
                continue
            if Q == 0:
                vwap = float(pa[0])
            else:
                n = int(np.searchsorted(quote, Q))              # trade at which the cumulative quote reaches Q
                spent = np.append(pa[:n] * qa[:n], Q - (quote[n - 1] if n else 0.0))
                vwap = float(Q / np.sum(spent / pa[:n + 1]))        # base units bought for Q USDT
            res[key] = float((vwap / ref - 1) * (1 if buy else -1) * 1e4)
    return res


def run_day(job) -> tuple[str, int, str]:
    (sym, day), wins = job
    f = CACHE / f"{sym}_{day}.json"
    if f.exists():
        return f.name, len(wins), "cached"
    try:
        tape = load_day(sym, day)
    except Exception as e:                                       # network trouble: leave uncached, retried next run
        return f.name, len(wins), f"error {type(e).__name__}: {e}"
    rows = [{"skip": "no_file", **w} for w in wins] if tape is None else [measure(tape, w) for w in wins]
    f.write_text(json.dumps({"symbol": sym, "day": day, "rows": rows}))
    return f.name, len(wins), "ok" if tape is not None else "no file"


def run(workers: int) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    jobs = sorted(trade_windows().items())
    print(f"{len(jobs)} symbol-days", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(run_day, jobs), 1):
            print(i, *r, flush=True)


def q(x, p) -> float | None:
    x = [v for v in x if v is not None]
    return round(float(np.percentile(x, p)), 2) if x else None


def block(rows: list[dict], L: int) -> dict:
    out = {"n": len(rows)}
    for Q in SIZES:
        v = [r.get(f"cost_L{L}_Q{Q}") for r in rows]
        done = [x for x in v if x is not None]
        out[f"Q{Q}"] = {"n_filled": len(done), "censored": round(1 - len(done) / len(v), 3) if v else None,
                        "median": q(done, 50), "p75": q(done, 75), "p90": q(done, 90), "mean": round(float(np.mean(done)), 2) if done else None}
    out["drift_median"] = q([r.get(f"drift_L{L}") for r in rows], 50)
    return out


def event_bootstrap(rows: list[dict], key: str, n: int = 2000, seed: int = 0) -> list[float] | None:
    by = defaultdict(list)
    for r in rows:
        if r.get(key) is not None:
            by[(r["event"])].append(r[key])
    ev = list(by.values())
    if len(ev) < 5:
        return None
    rng = np.random.default_rng(seed)
    med = [np.median(np.concatenate([ev[i] for i in rng.integers(0, len(ev), len(ev))])) for _ in range(n)]
    return [round(float(np.percentile(med, p)), 2) for p in (5, 50, 95)]


def report() -> None:
    rows = []
    for f in sorted(CACHE.glob("*.json")):
        d = json.loads(f.read_text())
        rows += [{**r, "symbol": d["symbol"], "day": d["day"]} for r in d["rows"]]
    ok = [r for r in rows if "skip" not in r]
    skipped = defaultdict(int)
    for r in rows:
        if "skip" in r:
            skipped[(r["kind"], r["skip"])] += 1
    res = {"created_at": datetime.now(timezone.utc).isoformat(), "windows": len(rows), "measured": len(ok),
           "skipped": {f"{k}:{s}": n for (k, s), n in skipped.items()},
           "assumptions": {"taker_fee_bps": FEE_TAKER_BPS, "paper_bps_per_side": PAPER_BPS,
                           "method": "tape walk of aggressive flow after submission, cost vs last trade before the fill moment, no fees",
                           "horizon_s": HORIZON_S},
           "by_kind": {}, "by_year": {}, "by_symbol": {}, "bootstrap_events": {}}
    for kind in ("entry", "exit", "control"):
        sub = [r for r in ok if r["kind"] == kind]
        res["by_kind"][kind] = {f"L{L}": block(sub, L) for L in LATENCY_S} | {
            "spread_bps_median": q([r["spread_bps"] for r in sub], 50),
            "quote_30s_median": q([r["quote_30s"] for r in sub], 50)}
        for key in ("cost_L0_Q1000", "cost_L3_Q1000", "cost_L3_Q10000"):
            res["bootstrap_events"][f"{kind}:{key}"] = event_bootstrap(sub, key)
    for y in (2024, 2025, 2026):
        sub = [r for r in ok if r["kind"] == "entry" and r["day"].startswith(str(y))]
        res["by_year"][y] = {f"L{L}": block(sub, L) for L in (3,)}
    syms = defaultdict(list)
    for r in ok:
        if r["kind"] in FILLS:
            syms[r["symbol"]].append(r)
    for s, sub in sorted(syms.items(), key=lambda kv: -len(kv[1])):
        if len(sub) >= 8:
            res["by_symbol"][s] = {"n": len(sub), **{k: v for k, v in block(sub, 3).items() if k in ("Q1000", "Q10000")},
                                   "spread_bps_median": q([r["spread_bps"] for r in sub], 50)}
    # round trip: entry + exit of the same trade, fees added, compared with the paper assumption
    trips = defaultdict(dict)
    for r in ok:
        if r["kind"] in FILLS:
            trips[(r["symbol"], r["event"])][r["kind"]] = r
    for L, Q in ((3, 1000), (3, 10000), (3, 100000)):
        v = [t["entry"][f"cost_L{L}_Q{Q}"] + t["exit"][f"cost_L{L}_Q{Q}"] for t in trips.values()
             if len(t) == 2 and t["entry"].get(f"cost_L{L}_Q{Q}") is not None and t["exit"].get(f"cost_L{L}_Q{Q}") is not None]
        res.setdefault("round_trip", {})[f"L{L}_Q{Q}"] = {
            "n": len(v), "slippage_bps_median": q(v, 50), "slippage_bps_p75": q(v, 75),
            "total_with_fees_bps_median": round(q(v, 50) + 2 * FEE_TAKER_BPS, 2) if v else None,
            "paper_assumption_bps": 2 * PAPER_BPS}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("windows", "measured", "skipped", "round_trip")}, indent=1))


if __name__ == "__main__":
    {"run": lambda: run(int(sys.argv[2]) if len(sys.argv) > 2 else 2), "report": report}[sys.argv[1]]()
