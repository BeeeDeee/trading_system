"""Research 25, post-hoc P1 (prereg §14, 2026-12-25): the rules without the HTF filter (H0) on the consumed holdout.

Descriptive only: the holdout was opened once for the verdict (all candidates rejected); this reads it again
outside the logged final session, and every read is appended to runs/vault_r25/<book>/posthoc.log.

    uv run python scripts/r25_posthoc.py [--smoke]
"""

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from qlab.research16.engine import holm
from qlab.research25 import engine, evaluate as EV, features
from qlab.research25.data import BOOKS, _load, load_dev
from qlab.validation.registry import TrialRegistry, current_commit

SMOKE = "--smoke" in sys.argv
OUT = Path("runs/scratch/r25_posthoc/posthoc_h0.json" if SMOKE else "docs/research25/results/posthoc_h0.json")
N_RUNS = 50 if SMOKE else EV.N_RANDOM
cands = json.loads(Path("docs/research25/candidates.json").read_text())
STEP_A = {"CRYPTO": ["H0_C2_S1_E6"], "ETF": ["H0_C1_S6_E6", "H0_C3_S2_E6"], "STOCKS": ["H0_C6_S4_E7"]}
GRID_H0 = tuple(EV.Variant("H0", c, s, e, R) for c in features.C_KINDS for s in features.S_KINDS
                for e, R in engine.EXIT_SCHEMES)
if SMOKE:
    GRID_H0 = tuple(v for v in GRID_H0 if v.c in ("C1", "C6") and v.s in ("S4", "S6") and v.e in ("E0", "E6", "E7"))
H0 = {v.key: v for v in GRID_H0}
for keys in STEP_A.values():
    for k in keys:
        assert SMOKE or k in H0, k


def with_h0(assets: list) -> list:
    """H0 = no HTF condition: regime always on; `avail` still gates signals, so the sample starts as for H1-H5."""
    for a in assets:
        a.feats.regime["H0"] = np.ones(a.feats.n, bool)
    return assets


def week_block_ci(net: np.ndarray, week: np.ndarray, n_boot: int = 2000, seed: int = 0):
    """90 % interval of the mean net trade, weeks of entry resampled (as in r25_final, prereg §10.1)."""
    u, inv = np.unique(week, return_inverse=True)
    sums, cnts = np.bincount(inv, weights=net), np.bincount(inv)
    pick = np.random.default_rng(seed).integers(0, len(u), (n_boot, len(u)))
    means = sums[pick].sum(1) / cnts[pick].sum(1)
    return float(net.mean()), float(np.quantile(means, 0.05)), float(np.quantile(means, 0.95))


def stage(book, data, window):
    assets = with_h0(EV.prepare(book, data, window))
    days = EV.calendar(assets, book, window)
    return assets, days, EV.RandomPools(assets)


def grid(book, assets, days, pools, t0, tag):
    rows, noh = [], {}
    for i, v in enumerate(GRID_H0):
        rows.append(EV.evaluate_variant(assets, book, days, pools, v, N_RUNS, noh))
        if (i + 1) % 72 == 0:
            print(f"[{time.time() - t0:5.0f}s] {book.name} {tag} {i + 1}/{len(GRID_H0)}", flush=True)
    for r in rows:
        r.pop("nohtf", None)                                  # H0 without the filter is its own B_NOHTF
    return rows


def criteria(book, assets, days, pools, v, hold_sharpe, half_windows):
    row = EV.evaluate_variant(assets, book, days, pools, v, N_RUNS, {})
    trades, pnls = EV.run_trades(assets, v, book.cost, EV.hold(book, v))
    r = EV.daily(pnls, assets, days)
    net = np.concatenate([t["net"] for t in trades])
    week = np.concatenate([(a.bars["date"][t["entry"]].astype(np.int64) + 3) // 7 for a, t in zip(assets, trades)])
    mean, lo, hi = week_block_ci(net, week) if len(net) else (float("nan"),) * 3
    halves = {}
    for i, (h0, h1) in enumerate(half_windows):
        m = (days >= np.datetime64(h0)) & (days <= np.datetime64(h1))
        halves[f"half{i + 1}"] = EV.metrics(r[m], book.periods_per_year)["sharpe"]
    pa = {k: x["mean_trade"] for k, x in row["per_asset"].items()}
    need = int(np.ceil(0.6 * len(book.assets)))
    n_pos = sum(1 for x in pa.values() if x is not None and x > 0)
    yrs = days.astype("datetime64[Y]").astype(int) + 1970
    crit = {"1_sharpe_and_ci": {"sharpe": row["sharpe"], "mean_trade_ci90": [mean, lo, hi],
                                "pass": bool(row["sharpe"] > 0 and lo > 0)},
            "2_sharpe_gt_hold": {"sharpe": row["sharpe"], "hold": hold_sharpe, "pass": bool(row["sharpe"] > hold_sharpe)},
            "3_rnd_holm": {"p": row.get("rnd_p", 1.0)},
            "5_cost_x2": {"sharpe": row["sharpe_cost2"], "pass": bool(row["sharpe_cost2"] > 0)},
            "6_halves": {**halves, "pass": bool(all(x > 0 for x in halves.values()))},
            "7_assets_positive": {"mean_trade": pa, "positive": n_pos, "need": need, "pass": bool(n_pos >= need)}}
    return {"key": v.key, "criteria": crit,
            "stats": {k: row.get(k) for k in ("trades", "sharpe", "sharpe_cost2", "cagr", "max_dd", "mean_trade",
                                               "median_trade", "win_rate", "mean_R", "mean_hold_bars", "rnd_p",
                                               "rnd_median", "reasons")},
            "by_year": {int(y): EV.metrics(r[yrs == y], book.periods_per_year)["sharpe"] for y in np.unique(yrs)}}


def paired(h0_rows, other_rows):
    """H0 vs H1-H5 with the same C, S, E, R: share where H0 is better, median differences (≥ 100 trades both)."""
    h0 = {(r["c"], r["s"], r["e"], r["R"]): r for r in h0_rows}
    out = {}
    for hk in features.H_KINDS:
        d_s, d_m = [], []
        for r in other_rows:
            if r["h"] != hk:
                continue
            v = EV.BY_KEY[r["key"]]
            q = h0.get((v.c, v.s, v.e, v.R))
            if q is None or r["trades"] < 100 or q["trades"] < 100:
                continue
            d_s.append(q["sharpe"] - r["sharpe"])
            d_m.append(q["mean_trade"] - r["mean_trade"])
        d_s, d_m = np.array(d_s), np.array(d_m)
        out[hk] = {"n": len(d_s), "h0_sharpe_better": float((d_s > 0).mean()) if len(d_s) else None,
                   "median_d_sharpe": float(np.median(d_s)) if len(d_s) else None,
                   "h0_mean_better": float((d_m > 0).mean()) if len(d_m) else None,
                   "median_d_mean": float(np.median(d_m)) if len(d_m) else None}
    return out


def main():
    t0 = time.time()
    commit = current_commit()
    out = {"commit": commit, "n_runs": N_RUNS, "books": {}}
    pa, pb = {}, {}
    fin = json.loads(Path("docs/research25/results/final.json").read_text())
    for b, book in BOOKS.items():
        snap = cands["snapshots"][b]
        reg = TrialRegistry(Path("runs/scratch/r25_posthoc/registry.sqlite")) if SMOKE else book.registry()
        cfg = {"study": "research25", "stage": "posthoc_P1_H0", "book": b, "snapshot": snap,
               "variants": [v.key for v in GRID_H0]}
        if not reg.has(cfg):
            reg.record("candidates", cfg, n_configs=len(GRID_H0), note="r25 post-hoc P1: no HTF filter (H0)")
        # dev
        dev_a, dev_d, dev_p = stage(book, load_dev(book, snap), book.dev)
        dev_rows = grid(book, dev_a, dev_d, dev_p, t0, "dev")
        dev_hold = EV.hold_benchmark(dev_a, book, dev_d)["sharpe"]
        ok = [r for r in dev_rows if r["sharpe"] > 0 and r["trades"] >= 100 and r["mean_trade"] > 0
              and r.get("rnd_p", 1) <= 0.10 and r["sharpe"] > dev_hold]
        pick = max(ok, key=lambda r: r["sharpe"])["key"] if ok else None
        dev_all = [r for f in (f"dev_{b.lower()}.json", f"dev_x_{b.lower()}.json")
                   for r in json.loads(Path(f"docs/research25/results/{f}").read_text())["variants"]]
        # holdout (consumed; logged read outside the final session)
        log = Path(f"runs/vault_r25/{b.lower()}/posthoc.log")
        with log.open("a") as f:
            f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "snapshot_id": snap, "commit": commit,
                                "purpose": "post-hoc P1 H0 (prereg §14 2026-12-25), descriptive"
                                           + (", smoke run" if SMOKE else "")}) + "\n")
        ho_a, ho_d, ho_p = stage(book, _load(book, snap, None), book.holdout)
        ho_rows = grid(book, ho_a, ho_d, ho_p, t0, "holdout")
        ho_hold = EV.hold_benchmark(ho_a, book, ho_d)["sharpe"]
        ho_htf = {k: x["sharpe"] for k, x in EV.htf_benchmarks(ho_a, book, ho_d, book.cost).items()}
        res = {"dev": {"hold": dev_hold, "n_gate": len(ok), "pick": pick,
                       "rows": [{k: r.get(k) for k in ("key", "trades", "sharpe", "mean_trade", "rnd_p")} for r in dev_rows]},
               "holdout": {"hold": ho_hold, "htf": ho_htf,
                           "rows": [{k: r.get(k) for k in ("key", "trades", "sharpe", "sharpe_cost2", "mean_trade",
                                                           "win_rate", "rnd_p")} for r in ho_rows]},
               "paired_dev": paired(dev_rows, dev_all),
               "paired_holdout": paired(ho_rows, [{**r, "h": EV.BY_KEY[r["key"]].h} for r in fin["robust"][b]["grid"]]),
               "step_a": {}, "step_b": None}
        for k in STEP_A[b]:
            if k in H0:
                res["step_a"][k] = criteria(book, ho_a, ho_d, ho_p, H0[k], ho_hold, book.halves)
                pa[f"{b}:{k}"] = res["step_a"][k]["criteria"]["3_rnd_holm"]["p"]
        if pick:
            res["step_b"] = criteria(book, ho_a, ho_d, ho_p, H0[pick], ho_hold, book.halves)
            res["step_b"]["dev"] = next(r for r in dev_rows if r["key"] == pick)["sharpe"]
            pb[f"{b}:{pick}"] = res["step_b"]["criteria"]["3_rnd_holm"]["p"]
        out["books"][b] = res
        print(f"[{time.time() - t0:5.0f}s] {b}: dev gate {len(ok)}/{len(GRID_H0)}, pick {pick}, "
              f"holdout hold {ho_hold:.2f}", flush=True)
    for fam, pv, step in (("A", pa, "step_a"), ("B", pb, "step_b")):
        hl = holm(pv) if pv else {}
        out[f"holm_{fam}"] = hl
        for cid, h in hl.items():
            b, k = cid.split(":")
            x = out["books"][b][step][k] if step == "step_a" else out["books"][b][step]
            x["criteria"]["3_rnd_holm"] |= h
            x["n_pass"] = int(sum(c["pass"] for c in x["criteria"].values()))
            x["all_pass"] = x["n_pass"] == len(x["criteria"])
    out["seconds"] = round(time.time() - t0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, default=float))
    print("written", OUT)


if __name__ == "__main__":
    main()
