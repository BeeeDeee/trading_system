"""Research 25, development stage of one book (prereg §9 steps 1-2). The grid is registered before computing.

    uv run python scripts/r25_dev.py CRYPTO binance_2026-10-03
    uv run python scripts/r25_dev.py CRYPTO binance_2026-10-03 --smoke   # 6 variants, 50 random runs,
                                                                          # scratch registry and output
    uv run python scripts/r25_dev.py ETF alpaca_2026-12-24 --grid=X      # extension X (prereg §14 2026-12-24)
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from qlab.research25 import evaluate as EV
from qlab.research25.data import BOOKS, load_dev
from qlab.validation.registry import TrialRegistry

book = BOOKS[sys.argv[1]]
snapshot = sys.argv[2]
smoke = "--smoke" in sys.argv
grid_x = "--grid=X" in sys.argv
variants = EV.GRID_X if grid_x else EV.GRID
suffix = "x_" if grid_x else ""
n_runs = EV.N_RANDOM
if smoke:
    variants = tuple(v for v in variants if v.c in ("C2", "C5") and v.s in ("S1", "S4", "S6") and v.h in ("H1", "H5")
                     and (v.e, v.R) in (("E0", 2.0), ("E1", 2.0), ("E5", 0.0), ("E6", 0.0), ("E7", 0.0),
                                        ("E10", 3.0)))
    n_runs = 50
    reg = TrialRegistry(Path("runs/scratch/r25/registry.sqlite"))
    out_path = Path(f"runs/scratch/r25/dev_{suffix}{book.name.lower()}.json")
else:
    reg = book.registry()
    out_path = Path(f"docs/research25/results/dev_{suffix}{book.name.lower()}.json")

cfg = {"study": "research25", "book": book.name, "stage": "dev", "prereg": "v1.0",
       "variants": [v.key for v in variants]}
if grid_x:
    cfg.update(extension="X", prereg_row="§14 2026-12-24 rozšíření X", t_long=book.t_long)
if reg.has(cfg):
    reason = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--reason=")), None)
    if not reason:
        sys.exit("grid already registered: a rerun needs --reason=... (prereg §14)")
    reg.record("other", {**cfg, "rerun": reason}, n_configs=0, note=f"r25 dev rerun: {reason}")
else:
    reg.record("candidates", cfg, n_configs=len(variants),
               note=f"r25 dev grid {'X ' if grid_x else ''}{book.name}")

t0 = time.time()
data = load_dev(book, snapshot)


def progress(i, v, row):
    if i % 72 == 71 or smoke:
        print(f"[{time.time() - t0:7.0f}s] {i + 1:4d}/{len(variants)} {v.key:22s} n={row['trades']:5d} "
              f"sharpe={row['sharpe']:6.2f} mean={row['mean_trade'] * 1e4:7.1f}bp "
              f"rnd_p={row.get('rnd_p', float('nan')):.3f} nohtf={row['nohtf']['mean_trade'] * 1e4:6.1f}bp",
              flush=True)


res = EV.evaluate_grid(book, data, book.dev, variants, n_runs, progress)
res.update({"grid": "X" if grid_x else "v1.0", "snapshot": snapshot, "stage": "dev", "n_random": n_runs, "seconds": round(time.time() - t0),
            "n_registered": reg.total_configs(), "smoke": smoke,
            "sr_var": float(np.var([r["sharpe"] for r in res["variants"]], ddof=1)) if len(variants) > 1 else 0.0})
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(res, indent=1, default=float))
print("HTF:", {k: round(v["sharpe"], 2) for k, v in res["htf"].items()}, "HOLD:", round(res["hold"]["sharpe"], 2))
print("written", out_path, f"in {res['seconds']} s")
