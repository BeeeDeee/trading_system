"""Research 28, one-time holdout of the five picks (prereg §7-10).

    uv run python scripts/r28_final.py rehearse     # the same code on the DEVELOPMENT windows; must reproduce dev_*.json
    uv run python scripts/r28_final.py freeze       # writes docs/research28/run_lock.json and freezes the three vaults
    uv run python scripts/r28_final.py run          # opens the vaults once -> results/final.json, then the §10 report-only part
"""

import hashlib
import json
import sys

import numpy as np

from qlab.research28 import evaluate as E, setup as S
from qlab.validation.registry import current_commit
from qlab.validation.stats import deflated_sharpe

LOCK = S.DOCS / "run_lock.json"
CODE = ["src/qlab/research28/" + f for f in ("setup.py", "flow.py", "engine.py", "xs.py", "evaluate.py")] + ["scripts/r28_final.py"]
DOCS = ["docs/research28/" + f for f in ("variants.json", "members.json", "results/data_gate.json", "results/dev_A.json",
                                         "results/dev_B.json", "results/dev_C.json")]
N_OTHER = 80                                                # earlier trials on this idea space (prereg §10): 46 + 1 + 30 + 3


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def methodology() -> tuple[str, dict]:
    data = sorted(S.R28.glob("*.np[yz]")) + [S.PANEL5 / f"{k}.npy" for k in ("o", "h", "l", "c", "qv", "tbq", "funding", "real")]
    files = {f: sha(S.ROOT / f) for f in CODE + DOCS} | {str(f.relative_to(S.ROOT)): sha(f) for f in data}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(), files


def picks() -> tuple[dict, dict, float]:
    dev = {b: json.loads((S.DOCS / f"results/dev_{b}.json").read_text()) for b in "ABC"}
    rows = {r["id"]: r for d in dev.values() for r in d["variants"]}
    ids = [d["families"][f]["P"] for d in dev.values() for f in d["passed_gate"]]
    return {v["id"]: v for v in S.variants() if v["id"] in ids}, rows, {b: d["var_sr_daily"] for b, d in dev.items()}


def study(block: str, uni: str, loader, vs: list[dict]) -> E.Study:
    data = loader(block, uni)
    for kind, fam in (("spot", "SPOT"), ("oi", "FLOI"), ("book", "OBI")):
        if any(v["family"] == fam for v in vs):
            S.attach(block, data, kind)
    return E.Study(block, uni, data)


def measure_all(loader, panel, half: dict, n_rnd: int) -> dict:
    P, dev, _ = picks()
    out = {}
    for i, v in P.items():
        b = S.BLOCK[v["family"]]
        h = np.datetime64(half[b])
        out[i] = E.measure_xs(*panel()[:1], v, *panel()[1:], h, n_rnd) if v["family"] == "XS" else \
            E.measure_event(study(b, v["universe"], loader, [v]), v, dev[i]["twin"]["thr"], h, n_rnd)
        print(i, {k: x for k, x in out[i].items() if k[0] != "_"}, flush=True)
    return out


def verdict(m: dict) -> dict:
    P, _, var = picks()
    th = E.holm({i: x["p_rnd"] for i, x in m.items()})
    out = {}
    for i, x in m.items():
        c = E.criteria(P[i], x, th[i])
        n = len(S.variants())
        out[i] = {k: y for k, y in x.items() if k[0] != "_"} | {
            "holm_threshold": th[i], "criteria": c, "passed": int(sum(c.values())), "pass_all": bool(all(c.values())),
            "dsr": {str(k): deflated_sharpe(x["_day"], k, var[S.BLOCK[P[i]["family"]]]) for k in (n, n + N_OTHER)}}
    return out


def rehearse() -> None:
    half = {b: a + (z - a) / 2 for b, (a, z) in S.DEV.items()}
    m = measure_all(S.load_5m, E.daily_panel, half, 50)
    _, dev, _ = picks()
    for i, x in m.items():
        for k in ("sharpe", "sharpe_x2", "sharpe_delay", "n"):
            assert abs(x[k] - dev[i][k]) < 1e-9, (i, k, x[k], dev[i][k])
        assert abs(x["twin"]["sharpe"] - dev[i]["twin"]["sharpe"]) < 1e-9, i
    print({i: (x["passed"], x["criteria"]) for i, x in verdict(m).items()})
    rows, _ = report_only(S.load_5m, E.daily_panel)
    assert len(rows) == 66
    for i, r in rows.items():
        assert r["n"] == dev[i]["n"] and abs(r["sharpe"] - dev[i]["sharpe"]) < 1e-9 and abs(r["sharpe_x2"] - dev[i]["sharpe_x2"]) < 1e-9, i
        assert abs(r["twin_sharpe"] - dev[i]["twin"]["sharpe"]) < 1e-9, i
    print("rehearsal reproduces development")


def freeze() -> None:
    h, files = methodology()
    LOCK.write_text(json.dumps({"methodology": h, "picks": list(picks()[0]), "files": files}, indent=1))
    for b in "ABC":
        S.vault(b).freeze(h)
    print("frozen", h)


def report_only(loader, panel) -> tuple[dict, dict]:
    """All 66 variants on the holdout with the development twin thresholds; symbols in chunks to bound memory."""
    _, dev, _ = picks()
    rows, daily = {}, {}
    for b in "ABC":
        for u in ("T10", "MAJ", "M5"):
            vs = [v for v in S.variants(b) if v["universe"] == u]
            if not vs:
                continue
            data = loader(b, u)
            for kind, fam in (("spot", "SPOT"), ("oi", "FLOI"), ("book", "OBI")):
                if any(v["family"] == fam for v in vs):
                    S.attach(b, data, kind)
            names, acc = sorted(data), {v["id"]: [0, 0, 0, 0, [], []] for v in vs}
            for c in range(0, len(names), 20):
                st = E.Study(b, u, {s: data.pop(s) for s in names[c:c + 20]})
                for v in sorted(vs, key=lambda v: v["family"]):
                    bk = st.books(v)
                    a = acc[v["id"]]
                    d1, tr = st.daily(bk)
                    d0, g = st.daily(bk, 0.0)
                    a[0], a[1], a[2] = a[0] + d1, a[1] + st.daily(bk, 2 * E.G.COST)[0], a[2] + d0
                    a[3] = a[3] + st.daily(st.books(v, True, dev[v["id"]]["twin"]["thr"]))[0]
                    a[4] += list(tr.values())
                    a[5] += [(x["w"].sum(), g[s].sum() / len(bk[s])) for s in bk for x in bk[s]]
                days = st.days
                del st
            for i, a in acc.items():
                t, w = np.concatenate(a[4]), sum(x[0] for x in a[5])
                rows[i] = E.summary(a[0], days, t) | {"sharpe_x2": E.ann(a[1]), "sharpe_gross": E.ann(a[2]), "twin_sharpe": E.ann(a[3]),
                                                      "gross_bps_notional": float(sum(x[1] for x in a[5]) / w * 1e4) if w else None}
                daily[i] = a[0]
            print("report", b, u, flush=True)
    p, s, e = panel()
    for i, (r, d, *_) in E.run_xs(p, [v for v in S.variants() if v["family"] == "XS"], s, e).items():
        rows[i], daily[i] = {k: r[k] for k in ("sharpe", "ann_ret", "ann_vol", "max_dd", "by_year", "n", "sharpe_x2", "sharpe_gross")} | {"twin_sharpe": r["twin"]["sharpe"]}, d
    return rows, daily


def run() -> None:
    import subprocess
    h, _ = methodology()
    lock = json.loads(LOCK.read_text())["methodology"]
    if h != lock:
        raise SystemExit("files differ from run_lock.json")
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *CODE, *DOCS, str(LOCK)], cwd=S.ROOT).returncode:
        raise SystemExit("commit the code and the lock first")
    c = current_commit()
    for b in "ABC":
        v = S.vault(b)
        if any(x["snapshot_id"] == S.SNAP for x in v.log()):
            v.check_final_session(h, S.SNAP, c)
            print("re-entering the logged session of block", b)
        else:
            v.open_final(h, S.SNAP, c)
    loader = lambda b, u: S.load_final(b, u, h, c)
    panel = lambda: E.daily_panel_final(h, c)
    m = measure_all(loader, panel, S.HALF2, E.N_RND)
    res = verdict(m)
    out = {"commit": c, "methodology": h, "periods": {b: [str(x) for x in S.HOLDOUT[b]] for b in "ABC"}, "picks": res,
           "passed": [i for i, x in res.items() if x["pass_all"]]}
    f = S.DOCS / "results/final.json"
    f.write_text(json.dumps(out, indent=1, default=float))
    print("PASSED:", out["passed"], {i: (x["passed"], [k for k, y in x["criteria"].items() if not y]) for i, x in res.items()}, flush=True)
    S.RUNS.mkdir(parents=True, exist_ok=True)
    np.savez(S.RUNS / "final_picks.npz", **{i: x["_day"] for i, x in m.items()})
    rows, daily = report_only(loader, panel)
    for i, x in m.items():
        assert abs(rows[i]["sharpe"] - x["sharpe"]) < 1e-9, i
    z = np.load(S.PANEL5 / "c.npy", mmap_mode="r")
    sy = json.loads((S.PANEL5 / "meta.json").read_text())["symbols"]
    px = np.array(z[287::288][:, [sy.index(s) for s in S.MAJ]], float)
    r = (px[1:] / px[:-1] - 1).mean(1)
    hold = {b: E.ann(r[(a - S.GRID0).days - 1:(e - S.GRID0).days]) for b, (a, e) in S.HOLDOUT.items()}
    (S.DOCS / "results/final_all.json").write_text(json.dumps({"variants": rows, "hold_btc_eth_sharpe": hold}, indent=1, default=float))
    np.savez(S.RUNS / "final_all.npz", **daily)
    print("hold", hold)


if __name__ == "__main__":
    {"rehearse": rehearse, "freeze": freeze, "run": run}[sys.argv[1]]()
