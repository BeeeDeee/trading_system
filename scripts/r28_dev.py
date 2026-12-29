"""Research 28, development stage of one block (prereg §7-8): every variant, the price twins, P_f and the gate.

    uv run python scripts/r28_dev.py A|B|C      # writes docs/research28/results/dev_<block>.json

Variants are recorded in the registry before anything is computed.
Blocks B and C refuse to run until the picks of block A are committed (prereg §7).
"""

import json
import subprocess
import sys
import time
from multiprocessing import get_context

import numpy as np

from qlab.research28 import evaluate as E, setup as S
from qlab.validation.stats import pbo_cscv, spa_pvalue

ST: dict = {}
NCPU = 3


def fam_job(ids: list[str]):
    st = ST["event"]
    vs = {v["id"]: v for v in S.variants()}
    out = []
    for i in ids:
        t = time.time()
        row, _, day, tday = E.run_variant(st[vs[i]["universe"]], vs[i])
        print(f"{i:9s} n={row['n']:5d} SR={row['sharpe']:6.2f} x2={row['sharpe_x2']:6.2f} gross={row['sharpe_gross']:6.2f} "
              f"twin={row['twin']['sharpe']:6.2f} ({time.time() - t:.0f}s)", flush=True)
        out.append((row, day, tday))
    return out


def null_job(a):
    vid, seed0, n = a
    v = next(x for x in S.variants() if x["id"] == vid)
    if v["family"] == "XS":
        p, s, e, sc, r = ST["xs"]
        return np.array([E.ann(E.X.run(p, v, sc[vid], p["member"], s, e, ret_l=r[vid],
                                       key=np.random.default_rng(seed0 + i).random(p["c"].shape[1]))[0]) for i in range(n)])
    st = ST["event"][v["universe"]]
    return st.null(v, {} if v["family"] == "SLOW" else st.books(v), n, seed0)


def main(block: str) -> None:
    vs = S.variants(block)
    if block != "A":
        f = "docs/research28/results/dev_A.json"
        if not subprocess.run(["git", "-C", str(S.ROOT), "ls-files", f], capture_output=True, text=True).stdout.strip() or \
                subprocess.run(["git", "-C", str(S.ROOT), "diff", "--quiet", "HEAD", "--", f]).returncode:
            raise SystemExit("commit dev_A.json first (prereg §7)")
    reg = S.registry()
    for v in vs:
        reg.record("candidates", v, note=f"r28 dev {block} {v['id']}")
    ev = [v for v in vs if v["family"] != "XS"]
    ST["event"] = {}
    for u in sorted({v["universe"] for v in ev}):
        data = S.load_5m(block, u)
        for kind, fam in (("spot", "SPOT"), ("oi", "FLOI"), ("book", "OBI")):
            if any(v["family"] == fam and v["universe"] == u for v in ev):
                S.attach(block, data, kind)
        ST["event"][u] = E.Study(block, u, data)
        print("loaded", u, len(data), flush=True)
    ctx = get_context("fork")
    groups = {}
    for v in ev:
        groups.setdefault((v["family"], v["universe"]), []).append(v["id"])
    with ctx.Pool(NCPU, maxtasksperchild=1) as pool:
        res = [x for r in pool.imap_unordered(fam_job, sorted(groups.values(), key=len, reverse=True), chunksize=1) for x in r]
    rows = {r["id"]: r for r, _, _ in res}
    daily = {r["id"]: d for r, d, _ in res}
    twins = {r["id"]: d for r, _, d in res}
    if any(v["family"] == "XS" for v in vs):
        p, s, e = E.daily_panel(block)
        x = E.run_xs(p, [v for v in vs if v["family"] == "XS"], s, e)
        for i, (row, d, td, *_) in x.items():
            rows[i], daily[i], twins[i] = row, d, td
            print(f"{i:9s} n={row['n']:5d} SR={row['sharpe']:6.2f} x2={row['sharpe_x2']:6.2f} gross={row['sharpe_gross']:6.2f} "
                  f"twin={row['twin']['sharpe']:6.2f}", flush=True)
        ST["xs"] = (p, s, e, {i: a[3] for i, a in x.items()}, {i: a[4] for i, a in x.items()})
    fams = {}
    for f in dict.fromkeys(v["family"] for v in vs):
        fv = [v for v in vs if v["family"] == f]
        fr = [rows[v["id"]] for v in fv]
        pick = E.select(fr, fv)
        if pick is None:
            fams[f] = {"P": None, "gate": {"pass": False}, "reason": "no variant with enough trades"}
            continue
        k = E.N_RND // 20
        with ctx.Pool(NCPU) as pool:
            rnd = np.concatenate(pool.map(null_job, [(pick, i * k, k) for i in range(20)], chunksize=1))
        prnd = float((1 + (rnd >= rows[pick]["sharpe"]).sum()) / (1 + len(rnd)))
        fams[f] = {"P": pick, "sharpe": rows[pick]["sharpe"], "B_RND": {"p": prnd, "median": float(np.median(rnd)),
                   "p95": float(np.quantile(rnd, 0.95)), "n": len(rnd)}, "gate": E.gate(rows[pick], fr, prnd)}
        print(f, json.dumps(fams[f]), flush=True)
    ids = [v["id"] for v in vs]
    R = np.column_stack([daily[i] for i in ids])
    out = {"block": block, "period": [str(x) for x in S.DEV[block]], "variants": [rows[i] for i in ids], "families": fams,
           "passed_gate": [f for f, x in fams.items() if x["gate"]["pass"]],
           "spa_p_all": spa_pvalue(R, n_boot=1000), "pbo": pbo_cscv(R)[0],
           "var_sr_daily": float(np.var([R[:, i].mean() / R[:, i].std(ddof=1) for i in range(R.shape[1])], ddof=1))}
    (S.DOCS / f"results/dev_{block}.json").write_text(json.dumps(out, indent=1, default=float))
    S.RUNS.mkdir(parents=True, exist_ok=True)
    np.savez(S.RUNS / f"dev_{block}.npz", ids=ids, daily=R, twin=np.column_stack([twins[i] for i in ids]))
    print({k: out[k] for k in ("passed_gate", "spa_p_all", "pbo")})


if __name__ == "__main__":
    main(sys.argv[1])
