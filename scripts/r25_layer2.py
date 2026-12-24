"""Research 25, layer 2 on the development stage (prereg §7, §9 step 3).

The 5 best grid configurations by dev Sharpe (>= 100 trades) each get EVT and ML: 10 trials, registered before
computing. EVT is evaluated on the whole dev window. ML is scored from the year after the first year with rule
trades; the rule itself and B_HTF are recomputed on that same period for the comparison.

    uv run python scripts/r25_layer2.py CRYPTO
    uv run python scripts/r25_layer2.py CRYPTO --grid=X    # extension X: top 5 of grid X, + EVT, ML, EVT+ML
Output: docs/research25/results/layer2_<book>.json (layer2_x_<book>.json)
"""

import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

from qlab.research25 import alpaca, evaluate as EV, layer2
from qlab.research25.data import BOOKS, RTH_SNAPSHOT, load_dev

TOP = 5
book = BOOKS[sys.argv[1]]
grid_x = "--grid=X" in sys.argv
sfx = "x_" if grid_x else ""
LAYERS = ("EVT", "ML", "EVT+ML") if grid_x else ("EVT", "ML")
dev = json.loads(Path(f"docs/research25/results/dev_{sfx}{book.name.lower()}.json").read_text())
snapshot = dev["snapshot"]
ranked = sorted((r for r in dev["variants"] if r["trades"] >= 100), key=lambda r: -r["sharpe"])[:TOP]
by_key = EV.BY_KEY
top = [by_key[r["key"]] for r in ranked]

reg = book.registry()
events_file = layer2.EVENTS.read_bytes()
cfg = {"study": "research25", "book": book.name, "stage": "dev", "prereg": "v1.0", "layer": 2,
       "base": [v.key for v in top], "variants": [f"{v.key}+{x}" for v in top for x in LAYERS],
       "lgb": layer2.LGB_PARAMS, "features": list(layer2.FEATURES)}
if grid_x:
    cfg.update(extension="X", prereg_row="§14 2026-12-24 rozšíření X")
if reg.has(cfg):
    reason = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--reason=")), None)
    if not reason:
        sys.exit("layer 2 already registered: a rerun needs --reason=... (prereg §14)")
    reg.record("other", {**cfg, "rerun": reason}, n_configs=0, note=f"r25 layer2 rerun: {reason}")
else:
    reg.record("filter_change", cfg, n_configs=len(cfg["variants"]),
               note=f"r25 layer2 {'X ' if grid_x else ''}{book.name}")

t0 = time.time()
data = load_dev(book, snapshot)
events = layer2.load_events()
assets = EV.prepare(book, data, book.dev)
days = EV.calendar(assets, book, book.dev)

# ------------------------------------------------------------------ EVT: same window, entries blocked
# NYSE trading days come from the Alpaca calendar of the RTH snapshot (calendar facts, no prices)
cal_snap = RTH_SNAPSHOT
tdays = np.array([r["date"] for r in alpaca.load_calendar(cal_snap)], "datetime64[D]")
blocked = layer2.blocked_days(events, tdays)
def with_evt(xs):
    return [EV.Asset(a.name, a.bars, a.feats, a.entry_ok & ~layer2.evt_block(a.bars, blocked), a.in_window)
            for a in xs]


evt_assets = with_evt(assets)
evt_pools = EV.RandomPools(evt_assets)
noh_evt: dict = {}
rows = []
for v, base in zip(top, ranked):
    r = EV.evaluate_variant(evt_assets, book, days, evt_pools, v, noh=noh_evt)
    r.update(key=f"{v.key}+EVT", base=v.key, layer="EVT", window=dev["window"],
             base_sharpe=base["sharpe"], base_trades=base["trades"], gate=EV.dev_gate(r, dev["htf"]))
    r["pass"] = all(r["gate"].values())
    rows.append(r)
    print(f"[{time.time() - t0:5.0f}s] {r['key']:28s} n={r['trades']:5d} sharpe={r['sharpe']:5.2f} "
          f"(rule {base['sharpe']:5.2f}) rnd_p={r.get('rnd_p', float('nan')):.3f} pass={r['pass']}", flush=True)

# ------------------------------------------------------------------ ML: scored from the second trade year
ml_windows = {}
ml_layers = [x for x in LAYERS if "ML" in x]
for v, base in zip(top, ranked):
    for layer in ml_layers:
        evt = layer == "EVT+ML"
        masks, info = layer2.ml_masks(evt_assets if evt else assets, book, v, events)
        if info["first_year"] is None:
            continue
        win = (max(date(info["first_year"], 1, 1), book.dev[0]), book.dev[1], evt)
        if win not in ml_windows:
            wa = EV.prepare(book, data, win[:2])
            wa = with_evt(wa) if evt else wa
            wd = EV.calendar(wa, book, win[:2])
            ml_windows[win] = (wa, wd, EV.RandomPools(wa), {}, EV.htf_benchmarks(wa, book, wd, book.cost))
        wa, wd, wp, wnoh, whtf = ml_windows[win]
        rule = EV.evaluate_variant(wa, book, wd, wp, v, noh=wnoh)
        r = EV.evaluate_variant(wa, book, wd, wp, v, noh=wnoh, sig_masks=masks)
        r.update(key=f"{v.key}+{layer}", base=v.key, layer=layer, window=[str(win[0]), str(win[1])], ml=info,
                 rule_same_period={k: rule[k] for k in ("trades", "sharpe", "mean_trade", "cagr", "max_dd", "rnd_p")},
                 htf_same_period={k: x["sharpe"] for k, x in whtf.items()}, gate=EV.dev_gate(r, whtf))
        r["pass"] = all(r["gate"].values())
        rows.append(r)
        print(f"[{time.time() - t0:5.0f}s] {r['key']:28s} n={r['trades']:5d} sharpe={r['sharpe']:5.2f} "
              f"(rule same period {rule['sharpe']:5.2f}, B_HTF {whtf[v.h]['sharpe']:5.2f}) "
              f"rnd_p={r.get('rnd_p', float('nan')):.3f} kept={sum(y['kept'] for y in info['years'].values())}/"
              f"{sum(y['signals'] for y in info['years'].values())} pass={r['pass']}", flush=True)

out = {"book": book.name, "snapshot": snapshot, "stage": "dev", "top": [v.key for v in top],
       "events_sha256": __import__("hashlib").sha256(events_file).hexdigest(), "calendar_snapshot": cal_snap,
       "htf": dev["htf"], "rows": rows, "seconds": round(time.time() - t0), "n_registered": reg.total_configs()}
p = Path(f"docs/research25/results/layer2_{sfx}{book.name.lower()}.json")
p.write_text(json.dumps(out, indent=1, default=float))
print("passed:", [r["key"] for r in rows if r["pass"]], "->", p)
