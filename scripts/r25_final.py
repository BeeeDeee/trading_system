"""Research 25, the one holdout evaluation (prereg §9.6, §10, §11).

Candidates come from docs/research25/candidates.json (committed with CANDIDATES.md). `freeze` trains the frozen
ML models on the dev stage, hashes the methodology (files + models) and locks the vault of every book with a
candidate. `run` opens those vaults once and evaluates the candidates on the holdout.

    uv run python scripts/r25_final.py freeze
    QLAB_R25_METHODOLOGY=<hash> uv run python scripts/r25_final.py run
"""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from qlab.research16.engine import holm
from qlab.research25 import alpaca, engine, evaluate as EV, layer2
from qlab.research25.data import BOOKS, FINAL_ENV, load_dev, load_final
from qlab.validation.registry import current_commit
from qlab.validation.stats import deflated_sharpe

CAND = Path("docs/research25/candidates.json")
FILES = ["docs/research25/PREREGISTRATION.md", "docs/research25/CANDIDATES.md", str(CAND),
         "docs/research25/data/events.json", "scripts/r25_final.py",
         *sorted(str(f) for f in Path("src/qlab/research25").glob("*.py")),
         *sorted(str(f) for f in Path("docs/research25/results").glob("dev_*.json")),
         *sorted(str(f) for f in Path("docs/research25/results").glob("layer2_*.json"))]
cands = json.loads(CAND.read_text())
books = [b for b in BOOKS if cands["books"].get(b)]
if not books:
    raise SystemExit("no book has a candidate: the holdout is not opened (prereg §9.5)")
by_key = EV.BY_KEY


def model_path(book: str, cid: str) -> Path:
    return Path(f"runs/vault_r25/{book.lower()}/{cid}.lgb.txt")


def methodology_hash() -> str:
    h = hashlib.sha256()
    paths = FILES + [str(model_path(b, c["id"])) for b in books for c in cands["books"][b] if has_model(c)]
    for f in paths:
        h.update(f.encode() + b"\0" + Path(f).read_bytes() + b"\0")
    return h.hexdigest()


def week_block_ci(net: np.ndarray, week: np.ndarray, n_boot: int = 2000, seed: int = 0):
    """90 % interval of the mean net trade: weeks of entry resampled with replacement (prereg §10.1)."""
    u, inv = np.unique(week, return_inverse=True)
    sums, cnts = np.bincount(inv, weights=net), np.bincount(inv)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(u), (n_boot, len(u)))
    means = sums[pick].sum(1) / cnts[pick].sum(1)
    return float(net.mean()), float(np.quantile(means, 0.05)), float(np.quantile(means, 0.95))


def has_model(c: dict) -> bool:
    return c["layer"] in ("ML", "EVT+ML")


def with_evt(assets: list, events: np.ndarray) -> list:
    tdays = np.array([r["date"] for r in alpaca.load_calendar(cands["calendar_snapshot"])], "datetime64[D]")
    bl = layer2.blocked_days(events, tdays)
    return [EV.Asset(a.name, a.bars, a.feats, a.entry_ok & ~layer2.evt_block(a.bars, bl), a.in_window)
            for a in assets]


def candidate(book, b: str, assets: list, c: dict, events: np.ndarray):
    """Assets (EVT: entries blocked) and signal masks (ML: frozen model) of one candidate."""
    import lightgbm as lgb
    v = by_key[c["key"]]
    use = with_evt(assets, events) if c["layer"] in ("EVT", "EVT+ML") else assets
    if has_model(c):
        p = model_path(b, c["id"])
        base = json.loads(p.with_suffix(".json").read_text())["base_rate"]
        return use, layer2.masks_from_model(use, book, v, events, lgb.Booster(model_file=str(p)), base)
    return use, None


action = sys.argv[1] if len(sys.argv) > 1 else ""
if action == "freeze":
    events = layer2.load_events()
    for b in books:
        book = BOOKS[b]
        for c in cands["books"][b]:
            if not has_model(c):
                continue
            data = load_dev(book, cands["snapshots"][b])
            assets = EV.prepare(book, data, book.dev)
            assets = with_evt(assets, events) if c["layer"] == "EVT+ML" else assets
            model, base, n = layer2.train_final(assets, book, by_key[c["key"]], events)
            p = model_path(b, c["id"])
            p.parent.mkdir(parents=True, exist_ok=True)
            model.booster_.save_model(str(p))
            p.with_suffix(".json").write_text(json.dumps({"base_rate": base, "train": n}))
            print(f"{b} {c['id']}: model on {n} dev trades, base rate {base:.4f} -> {p}")
    mh = methodology_hash()
    for b in books:
        BOOKS[b].vault().freeze(mh)
    print(f"frozen {books}: {mh}")
    sys.exit(0)
if action != "run":
    raise SystemExit(__doc__)

mh = os.environ.get(FINAL_ENV, "")
if mh != methodology_hash():
    raise SystemExit("methodology changed since freeze (or env var missing)")
t0 = time.time()
events = layer2.load_events()
for b in books:
    BOOKS[b].vault().open_final(mh, cands["snapshots"][b], current_commit())
    BOOKS[b].registry().record("methodology_eval", {"study": "research25", "stage": "final", "hash": mh},
                               note="r25 one-time holdout")

res, pvals = {}, {}
for b in books:
    book = BOOKS[b]
    data = load_final(book, cands["snapshots"][b])
    assets = EV.prepare(book, data, book.holdout)
    days = EV.calendar(assets, book, book.holdout)
    pools = EV.RandomPools(assets)
    htf = EV.htf_benchmarks(assets, book, days, book.cost)
    # per-period Sharpe variance over every dev rule variant of the book (grid v1.0 and grid X)
    dev_sr = [r["sharpe"] for f in (f"dev_{b.lower()}.json", f"dev_x_{b.lower()}.json")
              if Path(f"docs/research25/results/{f}").exists()
              for r in json.loads(Path(f"docs/research25/results/{f}").read_text())["variants"]]
    n_reg = book.registry().total_configs()
    for c in cands["books"][b]:
        v = by_key[c["key"]]
        use, masks = candidate(book, b, assets, c, events)
        pools_c = pools if use is assets else EV.RandomPools(use)
        row = EV.evaluate_variant(use, book, days, pools_c, v, sig_masks=masks)
        trades, pnls = EV.run_trades(use, v, book.cost, EV.hold(book, v), sig_masks=masks)
        r = EV.daily(pnls, use, days)
        net = np.concatenate([t["net"] for t in trades])
        week = np.concatenate([(a.bars["date"][t["entry"]].astype(np.int64) + 3) // 7 for a, t in zip(use, trades)])
        mean, lo, hi = week_block_ci(net, week) if len(net) else (float("nan"),) * 3
        halves = {}
        for i, (h0, h1) in enumerate(book.halves):
            m = (days >= np.datetime64(h0)) & (days <= np.datetime64(h1))
            halves[f"half{i + 1}"] = EV.metrics(r[m], book.periods_per_year)["sharpe"]
        pa = {k: x["mean_trade"] for k, x in row["per_asset"].items()}
        need = int(np.ceil(0.6 * len(book.assets)))
        n_pos = sum(1 for x in pa.values() if x is not None and x > 0)
        cid = f"{b}:{c['id']}"
        pvals[cid] = row.get("rnd_p", 1.0)
        crit = {"1_sharpe_and_ci": {"sharpe": row["sharpe"], "mean_trade_ci90": [mean, lo, hi],
                                    "pass": bool(row["sharpe"] > 0 and lo > 0)},
                "2_sharpe_gt_htf": {"sharpe": row["sharpe"], "htf": htf[v.h]["sharpe"],
                                    "pass": bool(row["sharpe"] > htf[v.h]["sharpe"])},
                "3_rnd_holm": {"p": pvals[cid]},
                "4_mean_gt_nohtf": {"mean": row["mean_trade"], "nohtf": row["nohtf"]["mean_trade"],
                                    "pass": bool(row["mean_trade"] > row["nohtf"]["mean_trade"])},
                "5_cost_x2": {"sharpe": row["sharpe_cost2"], "pass": bool(row["sharpe_cost2"] > 0)},
                "6_halves": {**halves, "pass": bool(all(x > 0 for x in halves.values()))},
                "7_assets_positive": {"mean_trade": pa, "positive": n_pos, "need": need,
                                      "pass": bool(n_pos >= need)}}
        sr_var = float(np.var(dev_sr, ddof=1)) / book.periods_per_year
        res[cid] = {"book": b, **c, "criteria": crit, "stats": row, "htf": htf,
                    "dsr": deflated_sharpe(r, n_reg, sr_var), "n_registered": n_reg}
        print(f"[{time.time() - t0:5.0f}s] {cid} {c['key']}+{c['layer']} sharpe={row['sharpe']:.2f} "
              f"htf={htf[v.h]['sharpe']:.2f} p={pvals[cid]:.3f}", flush=True)

hl = holm(pvals)
for cid, x in res.items():
    x["criteria"]["3_rnd_holm"] |= hl[cid]
    x["n_pass"] = int(sum(cr["pass"] for cr in x["criteria"].values()))
    x["verdict"] = "paper_candidate" if x["n_pass"] == 7 else "rejected"

# robustness (prereg §11, descriptive): the whole grid on the holdout, one-bar delay, gross, breakdowns
robust = {}
for b in books:
    book = BOOKS[b]
    data = load_final(book, cands["snapshots"][b])
    grid = EV.evaluate_grid(book, data, book.holdout, EV.GRID + EV.GRID_X, n_runs=100)
    assets = EV.prepare(book, data, book.holdout)
    days = EV.calendar(assets, book, book.holdout)
    rb = {"grid": [{k: r[k] for k in ("key", "trades", "sharpe", "mean_trade", "rnd_p")} for r in grid["variants"]],
          "htf": grid["htf"], "hold": grid["hold"], "candidates": {}}
    for c in cands["books"][b]:
        v = by_key[c["key"]]
        use, masks = candidate(book, b, assets, c, events)
        tr, pn = EV.run_trades(use, v, book.cost, EV.hold(book, v), sig_masks=masks)
        _, pd1 = EV.run_trades(use, v, book.cost, EV.hold(book, v), sig_masks=masks, delay=1)
        _, pg = EV.run_trades(use, v, 0.0, EV.hold(book, v), sig_masks=masks)
        r = EV.daily(pn, use, days)
        yrs = days.astype("datetime64[Y]").astype(int) + 1970
        entries = list(zip(use, tr))
        hour = np.concatenate([layer2.et_hour(a.bars["t_ms"][t["entry"]]) if b != "CRYPTO"
                               else (a.bars["t_ms"][t["entry"]] % (24 * 3_600_000)) / 3_600_000 for a, t in entries])
        net = np.concatenate([t["net"] for _, t in entries])
        rsn = np.concatenate([t["reason"] for _, t in entries])
        vol = np.concatenate([(a.feats.atr / a.bars["c"])[t["entry"] - 1] for a, t in entries])
        terc = np.quantile(vol, [1 / 3, 2 / 3]) if len(vol) else [0, 0]
        rb["candidates"][c["id"]] = {
            "delay1_sharpe": EV.metrics(EV.daily(pd1, use, days), book.periods_per_year)["sharpe"],
            "gross_sharpe": EV.metrics(EV.daily(pg, use, days), book.periods_per_year)["sharpe"],
            "by_year": {int(y): EV.metrics(r[yrs == y], book.periods_per_year)["sharpe"] for y in np.unique(yrs)},
            "by_hour": {float(h): float(net[hour == h].mean()) for h in np.unique(hour)},
            "by_exit": {name: float(net[rsn == code].mean()) if (rsn == code).any() else None for name, code in
                        (("stop", engine.R_STOP), ("target", engine.R_TARGET), ("time", engine.R_TIME),
                         ("trail", engine.R_TRAIL), ("breakeven", engine.R_BE), ("end", engine.R_END),
                         ("regime", engine.R_REGIME), ("forced", engine.R_FORCED))},
            "by_vol_tercile": [float(net[m].mean()) if m.any() else None for m in
                               (vol <= terc[0], (vol > terc[0]) & (vol <= terc[1]), vol > terc[1])]}
    robust[b] = rb

out = {"commit": current_commit(), "methodology_hash": mh, "candidates": res, "holm": hl, "robust": robust,
       "seconds": round(time.time() - t0)}
Path("docs/research25/results/final.json").write_text(json.dumps(out, indent=1, default=float))
print(json.dumps({k: {"verdict": x["verdict"], "n_pass": x["n_pass"]} for k, x in res.items()}, indent=1))
