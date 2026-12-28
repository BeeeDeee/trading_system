"""Research 27 part A (docs/research27/PREREGISTRATION.md).

    uv run python scripts/r27_holdout.py freeze   # register the 13 candidates, write docs/research27/run_lock.json
    uv run python scripts/r27_holdout.py run      # the single evaluation (dev selection + holdout)
"""

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from qlab.research17.forward import rule_hash
from qlab.research27 import holdout as H
from qlab.validation.registry import TrialRegistry, current_commit

REGISTRY = Path("runs/registry/research27.sqlite")
LOCK = Path("docs/research27/run_lock.json")
DEST = Path("docs/research27/results/holdout.json")
RULE_FILES = sorted(str(p) for p in Path("src/qlab/research27").glob("*.py")) + sorted(
    str(p) for p in Path("src/qlab/research26").glob("*.py")) + ["docs/research27/PREREGISTRATION.md",
                                                                 "scripts/r27_holdout.py"]


def _json(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def dump(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=_json, allow_nan=True))


def clean() -> bool:
    return not subprocess.run(["git", "status", "--porcelain", "--", *RULE_FILES], capture_output=True, text=True,
                              check=True).stdout.strip()


action = sys.argv[1] if len(sys.argv) > 1 else ""
if action == "freeze":
    if LOCK.exists():
        raise SystemExit(f"{LOCK} exists")
    if not clean():
        raise SystemExit("commit the rule files first")
    reg = TrialRegistry(REGISTRY)
    if reg.total_configs():
        raise SystemExit(f"{REGISTRY} is not empty")
    for c in H.candidates():
        reg.record("candidates", {"study": "research27A", **c}, 1, note=f"research27A {c['id']}")
    dump({"rule_hash": rule_hash(RULE_FILES), "files": RULE_FILES, "commit": current_commit(),
          "n_candidates": len(H.candidates()), "frozen_at": datetime.now(timezone.utc).isoformat()}, LOCK)
    print("frozen", json.loads(LOCK.read_text())["rule_hash"])
    sys.exit(0)

if action == "run":
    lock = json.loads(LOCK.read_text())
    if lock["rule_hash"] != rule_hash(lock["files"]) or not clean():
        raise SystemExit("rule files changed since the freeze")
    if DEST.exists():
        raise SystemExit(f"{DEST} exists: one run only")
    t0 = time.time()
    out = H.run(H.real_bundle())
    out["provenance"] = {"commit": current_commit(), "rule_hash": lock["rule_hash"], "lock_commit": lock["commit"],
                         "created_at": datetime.now(timezone.utc).isoformat(), "seconds": round(time.time() - t0, 1)}
    dump(out, DEST)
    print(json.dumps({"selected": out["selected"], "verdict": out["verdict"]}, default=_json))
    sys.exit(0)

raise SystemExit(__doc__)
