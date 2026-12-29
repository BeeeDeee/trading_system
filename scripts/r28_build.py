"""Research 28: derived data and the data gate (prereg §3, §4). Reads volumes, candles, OI and depth; no signal or return.

    uv run python scripts/r28_build.py base      # members.json, daily panel, spot BTC/ETH 5m
    uv run python scripts/r28_build.py extra     # open interest and book depth on the 5m grid (after r28_download.py)
    uv run python scripts/r28_build.py gate      # docs/research28/results/data_gate.json (+ DATA_AUDIT.md)
"""

import io
import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl

from qlab.research15 import universe as uni
from qlab.research28 import setup as S

RAW = S.ROOT / "data/raw" / S.SNAP
X = S.ROOT / "data/raw/binance_r28"
END = date(2026, 9, 30)
D = (END - S.GRID0).days + 1
N5 = D * 288
T0 = 1_577_836_800_000
NOT_CRYPTO = {"PAXGUSDT", "XAUTUSDT"}


def read(f: Path) -> pl.DataFrame:
    with zipfile.ZipFile(f) as z:
        raw = z.read(z.namelist()[0])
    head = not raw[:1].isdigit()
    return pl.read_csv(io.BytesIO(raw), has_header=head, infer_schema_length=2000)


def klines(d: Path) -> np.ndarray:
    a = [read(f).to_numpy().astype(float) for f in sorted(d.glob("*.zip"))]
    a = np.vstack([x[:, :11] for x in a]) if a else np.zeros((0, 11))
    a[:, 0] = np.where(a[:, 0] > 1e14, a[:, 0] / 1000, a[:, 0])
    _, i = np.unique(a[:, 0], return_index=True)
    return a[i]


def one_day(s: str):
    a = klines(RAW / "perp_1d" / s)
    a = a[(a[:, 1] > 0) & (a[:, 4] > 0)]
    fund = np.zeros(D)
    for f in sorted((RAW / "funding" / s).glob("*.zip")):
        z = read(f)
        t, r = z.to_numpy()[:, 0].astype(float), z.to_numpy()[:, 2].astype(float)
        i = np.ceil((np.round(t / 1000) * 1000 - T0) / 86_400_000).astype(int) - 1     # settlement in (open d, open d+1]
        g = (i >= 0) & (i < D)
        np.add.at(fund, i[g], r[g])
    return s, ((a[:, 0] - T0) // 86_400_000).astype(int), a, fund


def base() -> None:
    S.R28.mkdir(parents=True, exist_ok=True)
    (S.DOCS / "results").mkdir(parents=True, exist_ok=True)
    allp = sorted(p.name for p in (RAW / "perp_1d").iterdir())
    spots = {p.name for p in (RAW / "spot_1d").iterdir()}
    from qlab.research8.data import spot_pair
    good = [p for p in allp if p not in NOT_CRYPTO and spot_pair(p, spots) is not None]
    with ProcessPoolExecutor(3) as ex:
        res = list(ex.map(one_day, good, chunksize=8))
    M = {k: np.full((D, len(good)), np.nan) for k in ("o", "c", "qv", "tbq")}
    F, vol = np.zeros((D, len(good))), {}
    for j, (s, i, a, f) in enumerate(res):
        g = (i >= 0) & (i < D)
        for k, col in (("o", 1), ("c", 4), ("qv", 7), ("tbq", 10)):
            M[k][i[g], j] = a[g, col]
        F[:, j] = f
        vol[s] = (i + (S.GRID0 - date(1970, 1, 1)).days, a[:, 7])
    np.savez(S.R28 / "perp_1d.npz", symbols=np.array(good), fund=F, **M)
    months = [date(y, m, 1) for y in range(2020, 2027) for m in range(1, 13) if (2020, 3) <= (y, m) <= (2026, 9)]
    mem = uni.monthly_members(vol, months, top_n=20)
    (S.DOCS / "members.json").write_text(json.dumps({
        "rule": "top 20 by quote volume of the 30 days before the month, >= 60 days of history (T10 = first 10)",
        "excluded_no_spot_pair_or_not_crypto": sorted(set(allp) - set(good)), "members": mem}, indent=0))
    print("perps", len(allp), "eligible", len(good), "months", len(mem))
    for s in S.MAJ:
        a = klines(RAW / "spot_5m" / s)
        i = ((a[:, 0] - T0) // 300_000).astype(int)
        g = (i >= 0) & (i < N5)
        out = np.zeros((N5, 2))
        out[i[g]] = a[g][:, [7, 10]]
        np.save(S.R28 / f"spot_{s}.npy", out)
        print("spot", s, int((out[:, 0] > 0).sum()))


def _oi(s: str) -> None:
    out = np.full((N5, 1), np.nan)
    for f in sorted((X / "metrics" / s).glob("*.zip")):
        z = read(f)
        t = z["create_time"].str.to_datetime().dt.epoch("ms").to_numpy()
        i = (t - T0) // 300_000                            # create_time = period start, value known at its end
        v = z["sum_open_interest"].cast(pl.Float64).to_numpy()
        g = (i >= 0) & (i < N5) & (v > 0)
        out[i[g], 0] = v[g]
    np.save(S.R28 / f"oi_{s}.npy", out)


def _book_days(fs: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    I, V = [], []
    for f in fs:
        z = (read(f).select(pl.col("timestamp"), pl.col("percentage").cast(pl.Float64), pl.col("notional").cast(pl.Float64))
             .filter(pl.col("percentage").abs().is_in([1.0, 2.0]))
             .with_columns(pl.col("timestamp").str.to_datetime().dt.epoch("ms")))
        w = z.group_by("timestamp").agg(*[pl.col("notional").filter(pl.col("percentage") == p).first().alias(n)
                                          for p, n in ((-1.0, "b1"), (1.0, "a1"), (-2.0, "b2"), (2.0, "a2"))]).drop_nulls()
        w = (w.with_columns(((pl.col("timestamp") - T0) // 300_000).alias("i"),
                            ((pl.col("b1") - pl.col("a1")) / (pl.col("b1") + pl.col("a1"))).alias("x1"),
                            ((pl.col("b2") - pl.col("a2")) / (pl.col("b2") + pl.col("a2"))).alias("x2"),
                            (pl.col("b1") + pl.col("a1")).alias("dep"))
             .group_by("i").agg(pl.col("x1").mean(), pl.col("x2").mean(), pl.col("dep").mean()))
        I.append(w["i"].to_numpy())
        V.append(w.select("x1", "x2", "dep").to_numpy())
    return np.concatenate(I), np.vstack(V)


def extra() -> None:
    # spawn: polars threads started in this process would deadlock forked workers
    with ProcessPoolExecutor(3, mp_context=get_context("spawn")) as ex:
        list(ex.map(_oi, S.M5))
        for s in S.M5:
            fs = sorted((X / "bookDepth" / s).glob("*.zip"))
            out = np.full((N5, 3), np.nan)
            for i, v in ex.map(_book_days, [fs[k:k + 60] for k in range(0, len(fs), 60)]):
                g = (i >= 0) & (i < N5)
                out[i[g]] = v[g]
            np.save(S.R28 / f"book_{s}.npy", out)
            print("book", s, len(fs), f"{np.isfinite(out[S.row(date(2023, 1, 1)):, 0]).mean():.4f}", flush=True)


def gate() -> None:
    syms = json.loads((S.PANEL5 / "meta.json").read_text())["symbols"]
    mm = {k: np.load(S.PANEL5 / f"{k}.npy", mmap_mode="r") for k in ("qv", "tbq", "real")}
    z = np.load(S.R28 / "perp_1d.npz")
    ds, mem = list(z["symbols"]), S.members(10)
    mon = np.array([(S.GRID0 + timedelta(d)).strftime("%Y-%m") for d in range(D)])
    bad, miss, over, diff, n_days = [], {}, 0, [], 0
    for s in sorted({x for v in mem.values() for x in v} | set(S.M5)):
        j = syms.index(s)
        q, b, r = (np.array(mm[k][:, j]).reshape(D, 288) for k in ("qv", "tbq", "real"))
        over += int((b > q * (1 + 1e-5)).sum())
        d1, d5 = z["qv"][:, ds.index(s)], q.astype(float).sum(1)
        t1, t5 = z["tbq"][:, ds.index(s)], b.astype(float).sum(1)
        g = np.isfinite(d1) & (d1 > 0) & (t1 > 0) & (r.sum(1) == 288)
        n_days += int(g.sum())
        rel = np.maximum(np.abs(d5[g] / d1[g] - 1), np.abs(t5[g] / t1[g] - 1))
        diff += [(s, str(S.GRID0 + timedelta(int(k))), float(x)) for k, x in zip(np.flatnonzero(g)[rel > 1e-3], rel[rel > 1e-3])]
        for m in sorted(set(mon)):
            if s in mem.get(m, ()) or (s in S.M5 and m >= "2021-12"):
                x = 1 - r[mon == m].mean()
                miss[f"{s} {m}"] = round(float(x), 5)
                if x > 0.05:
                    bad.append([s, m])
    kinds = {}
    for kind, frm in (("oi", "2021-12"), ("book", "2023-01"), ("spot", "2020-01")):
        kinds[kind] = {}
        for s in (S.MAJ if kind == "spot" else S.M5):
            f = S.R28 / f"{kind}_{s}.npy"
            if not f.exists():
                continue
            a = np.load(f, mmap_mode="r")[:, 0]
            have = (np.isfinite(a) & (a != 0)).reshape(D, 288)
            x = {m: round(float(1 - have[mon == m].mean()), 4) for m in sorted(set(mon)) if m >= frm}
            kinds[kind][s] = {"mean_missing": round(float(np.mean(list(x.values()))), 4),
                              "months_over_5pct": {m: v for m, v in x.items() if v > 0.05}}
    out = {"bad_symbol_months": bad, "taker_over_volume_rows": over, "full_days_compared": n_days,
           "days_5m_vs_1d_over_0.1pct": len(diff), "largest_5m_vs_1d": sorted(diff, key=lambda x: -x[2])[:10],
           "worst_missing_candles": dict(sorted(miss.items(), key=lambda x: -x[1])[:10]), "extra": kinds}
    (S.DOCS / "results/data_gate.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"base": base, "extra": extra, "gate": gate}[sys.argv[1]]()
