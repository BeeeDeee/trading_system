"""Research 27 part B: paper test of P3 = TF_E + MR_E + TF_C, EW (docs/research27/PAPER.md).

    uv run python scripts/r27_paper.py gate      # data gate §3.3 (before v1.0) -> results/paper_gate.json
    uv run python scripts/r27_paper.py freeze    # once: lock the rule files, register N = 1 (commit paper_lock.json)
    uv run python scripts/r27_paper.py status    # fetch crypto archives, descriptive metrics (never a decision)
    uv run python scripts/r27_paper.py final     # the pre-registered decision, only at the dates of §6

ETF days come from the research 20 cron (`scripts/r20_download.sh`); crypto archives are fetched here.
"""

import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from qlab.data.panel import load_panel
from qlab.research17.forward import rule_hash
from qlab.research19 import crypto_trend as CT, setup as S19
from qlab.research27 import paper as P
from qlab.validation.registry import TrialRegistry, current_commit

RULE_FILES = sorted(str(q) for q in Path("src/qlab/research26").glob("*.py")) + sorted(
    str(q) for q in Path("src/qlab/research19").glob("*.py")) + [
    "src/qlab/research27/paper.py", "src/qlab/research9/panel.py", "src/qlab/research9/data.py",
    "src/qlab/research8/download.py", "src/qlab/research8/panel.py", "src/qlab/research20/forward.py",
    "src/qlab/research20/evaluate.py", "src/qlab/engine/vector.py", "src/qlab/research5/sim.py",
    "docs/research27/PAPER.md", "scripts/r27_paper.py"]
action = sys.argv[1] if len(sys.argv) > 1 else ""
dump = lambda o: json.dumps(o, indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))  # noqa: E731
GATE_END = date(2026, 8, 31)


def check_lock() -> dict:
    if not P.LOCK.exists():
        raise SystemExit("rule files are not frozen: run `freeze` first")
    lock = json.loads(P.LOCK.read_text())
    if lock["rule_hash"] != rule_hash(lock["files"]):
        raise SystemExit("rule files changed since the freeze (paper_lock.json); see PAPER.md §12")
    return lock


def gate() -> dict:
    out = {}
    man = json.loads((P.RAW / "manifest.json").read_text())
    out["download"] = {k: man[k] for k in ("last_month", "created_at", "files")} | {"errors": len(man["errors"]),
                                                                                   "symbols": len(man["symbols"])}
    # 1. panel identical to panel_r9 on its symbols
    ref, ref_ex = load_panel(S19.crypto_panel_dir())
    ref_syms = (S19.crypto_panel_dir() / "symbols.txt").read_text().split()
    pc, ex, syms = P.crypto_panel(GATE_END, symbols=ref_syms)
    same = {"symbols": syms == ref_syms, "dates": bool(np.array_equal(pc.dates, ref.dates))}
    for f in ("ret_co", "ret_oc", "tradable", "listed", "delisting", "close_u", "dollar_volume"):
        same[f] = bool(np.array_equal(np.asarray(getattr(pc, f)), np.asarray(getattr(ref, f)), equal_nan=True))
    for k in ref_ex:
        same["extra_" + k] = bool(np.array_equal(np.asarray(ex[k]), np.asarray(ref_ex[k]), equal_nan=True))
    pa, exa, sa = P.crypto_panel(GATE_END)
    extra_syms = sorted(set(sa) - set(ref_syms))
    in_top = []
    if extra_syms:
        mem = CT.monthly_members(pa, np.asarray(exa["qv"]), S19.CRYPTO_TOP_N, S19.CRYPTO_MIN_AGE, CT.excluded_mask(sa))
        in_top = [s for s in extra_syms if mem[:, sa.index(s)].any()]
    out["1_panel"] = {"equal": same, "extra_symbols": extra_syms, "extra_in_top20": in_top,
                      "pass": all(same.values()) and not in_top}
    # 2. replay of research 26 streams and part A no_EV_C/EW
    from qlab.research26 import sleeves as SL
    from qlab.research27 import holdout as H
    inp = P.load_inputs(GATE_END)
    b = SL.Builder()
    ref_s = {n: b.stream(n) for n in P.NAMES}
    fns = {"TF_E": P.tf_e, "MR_E": P.mr_e, "TF_C": P.tf_c}
    S, rep = [], {}
    for n in P.NAMES:
        r = ref_s[n]
        s = fns[n](inp, r.dates[0].astype(object))
        k = len(r.dates)
        ok = bool(np.array_equal(s.dates[:k], r.dates))
        rep[n] = {"dates": ok, "max_abs_diff": float(np.abs(s.excess[:k] - r.excess).max()) if ok else None}
        S.append(s)
    first = H.E26.WINDOWS["S4"][0]
    end = int(np.searchsorted(inp.us_dates, np.datetime64(GATE_END, "D"), side="right"))
    X, cash, dates = P.matrix(inp, S, first, end)
    x, _ = P.CB.mix(X, cash, dates, P.CB.ew(3))
    ev = H.E26.Evaluator(H.real_bundle())
    xr, *_ , dr, _ = H.series(ev, {"id": "no_EV_C/EW", "names": ["TF_E", "MR_E", "TF_C"], "scheme": "EW"})
    okd = bool(np.array_equal(dates, dr))
    _, hmask = H.masks(dr)
    rep["no_EV_C/EW"] = {"dates": okd, "max_abs_diff": float(np.abs(x - xr).max()) if okd else None,
                         "holdout_sharpe": H.sharpe(x[hmask]) if okd else None}
    out["2_replay"] = rep | {"pass": all(v["dates"] and v["max_abs_diff"] is not None and v["max_abs_diff"] <= 1e-12
                                         for v in rep.values())}
    # 3. ETF forward fresh
    last = inp.us_dates[-1]
    lag = int(np.busday_count(last, np.datetime64(date.today(), "D")))
    out["3_etf_forward"] = {"last_day": str(last), "busdays_old": lag, "pass": lag <= 5}
    out["pass"] = all(out[k]["pass"] for k in ("1_panel", "2_replay", "3_etf_forward"))
    return out


prov = {"commit": current_commit(), "created_at": datetime.now(timezone.utc).isoformat()}
P.RESULTS.mkdir(parents=True, exist_ok=True)
if action == "gate":
    out = gate() | prov
    (P.RESULTS / "paper_gate.json").write_text(dump(out))
    print(dump({k: v for k, v in out.items()}))
    sys.exit(0 if out["pass"] else 1)
if action == "freeze":
    if P.LOCK.exists():
        raise SystemExit(f"{P.LOCK} already exists")
    P.LOCK.write_text(json.dumps({"rule_hash": rule_hash(RULE_FILES), "files": RULE_FILES, "commit": current_commit(),
                                  "frozen_at": datetime.now(timezone.utc).isoformat()}, indent=1))
    TrialRegistry(P.REGISTRY).record("candidates", {"study": "research27", "part": "B", "hypotheses": ["F3_P3_EW"]},
                                     n_configs=1, note="r27 part B paper: P3 = TF_E + MR_E + TF_C, EW (post hoc of part A)")
    print(f"frozen: {json.loads(P.LOCK.read_text())['rule_hash']}")
    sys.exit(0)
if action not in ("status", "final"):
    raise SystemExit(__doc__)
lock = check_lock()
prov["rule_hash"] = lock["rule_hash"]
m = P.last_complete_month(date.today())
man = P.fetch(m)
if man["errors"]:
    raise SystemExit(f"download errors: {len(man['errors'])}; rerun later")
inp = P.load_inputs(P.month_end(m))
if action == "status":
    out = P.metrics(inp) | prov | {"note": "descriptive; the decision is made only by `final`"}
    dest = P.RESULTS / f"paper_status_{out['asof']}.json"
else:
    done = sorted(P.RESULTS.glob("paper_decision_*.json"))
    look = len(done) + 1
    if look > len(P.LOOKS_MONTHS):
        raise SystemExit("all decisions were made")
    prev = json.loads(done[-1].read_text())["state"] if done else None
    if prev in ("zamitnuto", "potvrzeno"):
        raise SystemExit(f"the test is closed ({prev})")
    cal = inp.us_dates[:P.us_end(inp)]
    look_day = P.look_dates(inp.us_dates)[look - 1]
    if look_day is None or np.datetime64(look_day, "D") > cal[-1]:
        raise SystemExit(f"decision {look} needs complete data to {look_day}; data end {cal[-1] if len(cal) else None}")
    end = int(np.searchsorted(inp.us_dates, np.datetime64(look_day, "D"), side="right"))
    out = P.metrics(inp, end)
    out |= {"look": look, "look_day": str(look_day), "state": P.decide(look, out)} | prov
    dest = P.RESULTS / f"paper_decision_{look}.json"
    if dest.exists():
        raise SystemExit(f"{dest} exists: the decision is made once")
dest.write_text(dump(out))
print(dest)
print(dump({k: out.get(k) for k in ("asof", "n_days", "sharpe_x1", "sharpe_x1.5", "p", "up90", "state", "benchmarks")}))
