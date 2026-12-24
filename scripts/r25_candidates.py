"""Research 25: holdout candidates by the rule of prereg §9.5 over grid v1.0, grid X and both layer-2 runs.

Per book at most 2: the best pure rule configuration (dev Sharpe) that passes the dev gate, and the best layer-2
variant that passes the gate and beats its own base on the same period (EVT: the rule on the whole dev window,
ML and EVT+ML: the rule, or the EVT rule, on the ML window).

    uv run python scripts/r25_candidates.py            # prints the selection
    uv run python scripts/r25_candidates.py --write    # writes docs/research25/candidates.json
"""

import json
import sys
from pathlib import Path

from qlab.research25 import evaluate as EV
from qlab.research25.data import BOOKS, RTH_SNAPSHOT

RES = Path("docs/research25/results")
ID = {None: "R", "EVT": "EVT", "ML": "ML", "EVT+ML": "EVTML"}


def load(name: str) -> dict | None:
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def select(b: str) -> tuple[list[dict], dict]:
    lo = b.lower()
    dev, devx = load(f"dev_{lo}.json"), load(f"dev_x_{lo}.json")
    htf = (devx or dev)["htf"]
    rule = [(r, "v1.0") for r in dev["variants"]] + [(r, "X") for r in (devx or {}).get("variants", [])]
    passed = [(r, g) for r, g in rule if all(EV.dev_gate(r, htf).values())]
    l2 = [x for f in (f"layer2_{lo}.json", f"layer2_x_{lo}.json") if load(f) for x in load(f)["rows"]]

    def base_of(x):
        return x["rule_same_period"]["sharpe"] if "rule_same_period" in x else x["base_sharpe"]

    l2_ok = [x for x in l2 if x["pass"] and x["sharpe"] > base_of(x)]
    out = []
    if passed:
        r, g = max(passed, key=lambda z: z[0]["sharpe"])
        out.append({"id": f"{b}-R", "key": r["key"], "layer": None, "grid": g, "dev_sharpe": r["sharpe"]})
    if l2_ok:
        x = max(l2_ok, key=lambda z: z["sharpe"])
        out.append({"id": f"{b}-{ID[x['layer']]}", "key": x["base"], "layer": x["layer"],
                    "grid": "X" if any(x["base"] == r["key"] for r, g in rule if g == "X") else "v1.0",
                    "dev_sharpe": x["sharpe"], "dev_window": x["window"], "base_sharpe": base_of(x)})
    summary = {"rule_variants": len(rule), "rule_passed": len(passed),
               "rule_passed_keys": sorted((r["key"] for r, _ in passed), key=lambda k: k),
               "layer2_rows": len(l2), "layer2_passed_and_better": [x["key"] for x in l2_ok],
               "htf": {k: v["sharpe"] for k, v in htf.items()}, "hold": dev["hold"]["sharpe"]}
    return out, summary


if __name__ == "__main__":
    books, info = {}, {}
    for b in BOOKS:
        books[b], info[b] = select(b)
    print(json.dumps({"candidates": books, "summary": info}, indent=1, default=float))
    if "--write" in sys.argv:
        snaps = {b: load(f"dev_{b.lower()}.json")["snapshot"] for b in BOOKS}
        doc = {"prereg": "v1.0, §9.5 + §14 2026-12-24 (rozšíření X)", "snapshots": snaps,
               "calendar_snapshot": RTH_SNAPSHOT,
               "books": {b: [{k: c[k] for k in ("id", "key", "layer")} for c in cs] for b, cs in books.items()}}
        Path("docs/research25/candidates.json").write_text(json.dumps(doc, indent=1) + "\n")
        print("written docs/research25/candidates.json")
