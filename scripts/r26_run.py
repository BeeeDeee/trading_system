"""Research 26 harness (docs/research26/PREREGISTRATION.md §8).

Usage:
  python scripts/r26_run.py smoke                  # synthetic streams, no registry, output runs/scratch/research26_smoke.json
  python scripts/r26_run.py parity                 # base streams vs the published research 17/19 stream metrics only
  python scripts/r26_run.py freeze                 # register every configuration, write docs/research26/run_lock.json
  python scripts/r26_run.py full [--rerun "<reason>"]   # the single evaluation on the real data
"""

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from qlab.research17.forward import rule_hash
from qlab.research26 import evaluate as E, sleeves as SL
from qlab.validation.registry import TrialRegistry, current_commit

REGISTRY = Path("runs/registry/research26.sqlite")
LOCK = Path("docs/research26/run_lock.json")
RESULTS = Path("docs/research26/results")
RULE_FILES = sorted(str(p) for p in Path("src/qlab/research26").glob("*.py")) + [
    "docs/research26/PREREGISTRATION.md", "scripts/r26_run.py"]


def _json(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def dump(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=_json, allow_nan=True))


def clean_rule_files() -> bool:
    return not subprocess.run(["git", "status", "--porcelain", "--", *RULE_FILES], capture_output=True, text=True,
                              check=True).stdout.strip()


def real_bundle() -> tuple[E.Bundle, SL.Builder]:
    b = SL.Builder()
    c = b.ctx
    spy_tr = np.cumprod(1.0 + np.nan_to_num(c.r_spy))
    sma = np.convolve(spy_tr, np.ones(200) / 200, mode="full")[:len(spy_tr)]
    above = np.zeros(len(spy_tr), bool)
    above[199:] = spy_tr[199:] > sma[199:]
    return E.Bundle(b.us_dates, b.us_cash, np.nan_to_num(c.r_spy), np.nan_to_num(c.r_ief), b.btc_hold(), b.stream,
                    above), b


def register(reg: TrialRegistry) -> int:
    for e in E.plan():
        reg.record("candidates", {"study": "research26", **e}, 1, note=f"research26 {e['id']}")
    for s in SL.plan_sleeves():
        reg.record("other", {"study": "research26", "kind": "stream", **s}, 1,
                   note=f"research26 stream {s['stream']}/{s['variant']}")
    return len(E.plan())


action = sys.argv[1] if len(sys.argv) > 1 else ""
if action == "smoke":
    t0 = time.time()
    out = E.evaluate(E.synthetic(), reps=500, n_random=200, n_future=500)
    dump(out, Path("runs/scratch/research26_smoke.json"))
    print(f"smoke ok in {time.time() - t0:.1f}s (synthetic numbers are meaningless)")
    print({p: v["n_pass"] for p, v in out["primary"].items()}, len(out["configs"]), "configs")
    sys.exit(0)

if action == "parity":
    # Only stream-level numbers that research 17/19 already published; no combination is computed.
    b = SL.Builder()
    c = b.ctx
    he = c.he
    tf_e = b.tf_e()
    mr = b.mr_e()
    from qlab.research19 import evaluate as EV19
    from qlab.research15.evaluate import stats
    print("TF_E  sharpe (r19 H1b 0.7651):", EV19.sharpe_ann(tf_e.excess, 252))
    print("MR_E  sharpe (r19 H2 0.4909):", EV19.sharpe_ann(mr.excess, 252))
    tf_c = b.tf_c()
    tb = np.asarray(c.d.tbill_c)[c.hc]
    print("TF_C  sharpe vs T-bill, 365 (r19 H1a/tbill 0.8644):", EV19.sharpe_ann(tf_c.excess + tb, 365, tb))
    ev = b.ev_c()
    print("EV_C  sharpe (r17 P 0.8022):", stats(ev.excess)["sharpe"])
    sys.exit(0)

if action == "freeze":
    if LOCK.exists():
        raise SystemExit(f"{LOCK} already exists")
    if not clean_rule_files():
        raise SystemExit("rule files have uncommitted changes: commit them before the freeze")
    reg = TrialRegistry(REGISTRY)
    if reg.total_configs():
        raise SystemExit(f"{REGISTRY} is not empty")
    n = register(reg)
    dump({"rule_hash": rule_hash(RULE_FILES), "files": RULE_FILES, "commit": current_commit(), "n_counted": n,
          "n_streams": len(SL.plan_sleeves()), "frozen_at": datetime.now(timezone.utc).isoformat()}, LOCK)
    print(f"frozen {n} counted configurations, rule_hash {json.loads(LOCK.read_text())['rule_hash']}")
    sys.exit(0)

if action == "full":
    rerun = sys.argv[sys.argv.index("--rerun") + 1] if "--rerun" in sys.argv else None
    if not LOCK.exists():
        raise SystemExit("not frozen: run `freeze` first")
    lock = json.loads(LOCK.read_text())
    if lock["rule_hash"] != rule_hash(lock["files"]) or lock["files"] != RULE_FILES:
        raise SystemExit("rule files changed since the freeze")
    if not clean_rule_files():
        raise SystemExit("rule files have uncommitted changes")
    dest = RESULTS / "full.json"
    if dest.exists() and not rerun:
        raise SystemExit(f"{dest} exists: the evaluation is run once (use --rerun '<reason>' after a crash)")
    reg = TrialRegistry(REGISTRY)
    if rerun:
        reg.record("other", {"study": "research26", "rerun": rerun, "lock": lock["rule_hash"]}, 0,
                   note=f"research26 rerun: {rerun}")
        print("rerun logged in the registry; add a row to PREREGISTRATION.md §10")
    t0 = time.time()
    bundle, _ = real_bundle()
    out = E.evaluate(bundle)
    prov = {"commit": current_commit(), "rule_hash": lock["rule_hash"], "lock_commit": lock["commit"],
            "created_at": datetime.now(timezone.utc).isoformat(), "seconds": round(time.time() - t0, 1),
            "snapshots": {"sharadar": "sharadar_2026-09-25", "binance": SL.BINANCE}}
    dump({**out, "provenance": prov}, dest)
    print(json.dumps({p: {"verdict": v["verdict"], "n_pass": v["n_pass"]} for p, v in out["primary"].items()}, indent=1))
    print(f"done in {time.time() - t0:.0f}s")
    sys.exit(0)

raise SystemExit(__doc__)
