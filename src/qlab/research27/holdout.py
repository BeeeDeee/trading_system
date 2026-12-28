"""Research 27 part A: selection on dev, evaluation on holdout (docs/research27/PREREGISTRATION.md §3-§6).

Every candidate runs continuously over the S4 window of research 26 (weights use past rows only), dev and holdout
are slices of that one series. Selection reads dev rows only (`select`), so changing holdout rows cannot change C*.
"""

from datetime import date

import numpy as np

from qlab.research19 import evaluate as EV
from qlab.research26 import combine as CB, evaluate as E26, sleeves as SL
from qlab.validation.stats import deflated_sharpe

SEED = 27
DEV_END = date(2023, 6, 30)
HOLD_START = date(2023, 7, 1)
ANN, BLOCK = 252, 21
ALL = ("TF_E", "MR_E", "TF_C", "EV_C")


def candidates() -> list[dict]:
    out = [{"id": f"S4/{k}", "names": list(ALL), "scheme": k} for k in ("EW", "IV", "ERC", "VT10", "VT6")]
    for drop in ALL:
        rest = [n for n in ALL if n != drop]
        out += [{"id": f"no_{drop}/{k}", "names": rest, "scheme": k} for k in ("EW", "ERC")]
    return out


def real_bundle() -> E26.Bundle:
    """Same bundle as scripts/r26_run.py (research 26 data and code)."""
    b = SL.Builder()
    c = b.ctx
    spy_tr = np.cumprod(1.0 + np.nan_to_num(c.r_spy))
    sma = np.convolve(spy_tr, np.ones(200) / 200, mode="full")[:len(spy_tr)]
    above = np.zeros(len(spy_tr), bool)
    above[199:] = spy_tr[199:] > sma[199:]
    return E26.Bundle(b.us_dates, b.us_cash, np.nan_to_num(c.r_spy), np.nan_to_num(c.r_ief), b.btc_hold(), b.stream,
                      above)


def series(ev: E26.Evaluator, cand: dict, cost2x: bool = False):
    names = cand["names"]
    swap = {n: "cost2x" for n in names} if cost2x else None
    X, cash, dates, sl = ev.matrix("S4", swap=swap, names=names)
    x, info = ev.combo(cand["scheme"], X, cash, dates, sl, cost_bps=(2 if cost2x else 1) * CB.COST_BPS, names=names)
    return x, X, cash, dates, info


def masks(dates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return dates <= np.datetime64(DEV_END), dates >= np.datetime64(HOLD_START)


def sharpe(x) -> float:
    return EV.sharpe_ann(x, ANN)


def ci(x, reps):
    return EV.ci_sharpe(x, ANN, BLOCK, 0.0, reps=reps, seed=SEED)


def select(dev: dict) -> str | None:
    """dev: id -> {sharpe, lo, best_stream_sharpe}. Highest dev Sharpe among candidates that pass the dev gate."""
    ok = [k for k, v in dev.items() if v["lo"] > 0 and v["sharpe"] > v["best_stream_sharpe"]]
    return max(ok, key=lambda k: dev[k]["sharpe"]) if ok else None


def holdout_block(ev, cand, x, X, cash, dates, reps, n_random, rng) -> dict:
    d, h = masks(dates)
    xc, *_ = series(ev, cand, cost2x=True)
    s, lo, hi = ci(x[h], reps)
    st = {n: sharpe(X[h, i]) for i, n in enumerate(cand["names"])}
    C = np.corrcoef(X[h].T)
    iu = np.triu_indices(len(cand["names"]), 1)
    dd_dev, dd_h = E26.maxdd(x[d], cash[d]), E26.maxdd(x[h], cash[h])
    s_dev = sharpe(x[d])
    # 60/40 scaled to the holdout volatility of the candidate
    b = ev.b
    sl = E26.span(b.us_dates, E26.WINDOWS["S4"])
    X6 = np.column_stack([b.spy[sl] - cash, b.ief[sl] - cash])
    x6, _ = CB.mix(X6, cash, dates, CB.static([0.6, 0.4]))
    m = x[h].std(ddof=1) / x6[h].std(ddof=1)
    x6m = m * x6[h] - max(m - 1.0, 0.0) * CB.SPREAD / ANN
    W = rng.dirichlet(np.ones(len(cand["names"])), size=n_random)
    rnd = np.array([sharpe(CB.mix(X, cash, dates, CB.static(w))[0][h]) for w in W])
    crit = {
        "1_ci": {"value": [s, lo, hi], "pass": lo > 0},
        "2_costs": {"x1": s, "x2": sharpe(xc[h]), "pass": s > 0 and sharpe(xc[h]) > 0},
        "3_decay": {"dev": s_dev, "holdout": s, "ratio": s / s_dev if s_dev else None, "pass": s >= 0.5 * s_dev},
        "4_diversification": {"holdout": s, "streams": st, "pass": s > max(st.values())},
        "5_drawdown": {"dev": dd_dev, "holdout": dd_h, "pass": dd_h <= 2 * dd_dev},
        "6_correlation": {"mean": float(C[iu].mean()), "pass": float(C[iu].mean()) < 0.3},
    }
    return {"criteria": crit, "n_pass": int(sum(v["pass"] for v in crit.values())),
            "full": all(v["pass"] for v in crit.values()),
            "paper_gate": all(crit[k]["pass"] for k in ("2_costs", "4_diversification", "5_drawdown", "6_correlation")),
            "stream_dev_sharpes": {n: sharpe(X[d, i]) for i, n in enumerate(cand["names"])},
            "corr_holdout": C, "yearly_excess": E26.yearly(x, dates),
            "holdout_desc": E26.describe(x[h], cash[h], dates[h]), "dev_desc": E26.describe(x[d], cash[d], dates[d]),
            "vs_6040_vol_matched": {"sharpe_6040": sharpe(x6m), "desc_6040": E26.describe(x6m, cash[h], dates[h]),
                                    "diff": EV.paired_ci(x[h], x6m, ANN, BLOCK, reps=reps, seed=SEED)},
            "random_weights_holdout": {"p5": float(np.percentile(rnd, 5)), "median": float(np.median(rnd)),
                                       "share_below": float((rnd < s).mean())}}


def run(b: E26.Bundle, reps: int = 10_000, n_random: int = 2000) -> dict:
    E26.REPS = reps
    ev = E26.Evaluator(b)
    rng = np.random.default_rng(SEED)
    cands = {c["id"]: c for c in candidates()}
    store, dev, hold_sharpe = {}, {}, {}
    for k, c in cands.items():
        x, X, cash, dates, info = series(ev, c)
        store[k] = (x, X, cash, dates)
        d, h = masks(dates)
        s, lo, hi = ci(x[d], reps)
        dev[k] = {"sharpe": s, "lo": lo, "hi": hi, "best_stream_sharpe": max(sharpe(X[d, i]) for i in range(X.shape[1])),
                  "maxdd": E26.maxdd(x[d], cash[d])}
        hold_sharpe[k] = sharpe(x[h])
    star = select(dev)
    var = float(np.var([EV.sharpe_ann(store[k][0][masks(store[k][3])[0]], 1.0) for k in cands], ddof=1))
    out = {"split": {"dev": ["2020-05-01", str(DEV_END)], "holdout": [str(HOLD_START), "2026-08-31"]},
           "dev": dev, "selected": star, "holdout_sharpe_all": hold_sharpe}
    rank = sorted(hold_sharpe, key=hold_sharpe.get, reverse=True)
    for label, k in (("C_star", star), ("P1", "S4/ERC")):
        if k is None:
            continue
        x, X, cash, dates = store[k]
        d, _ = masks(dates)
        out[label] = {"id": k, "holdout_rank": rank.index(k) + 1,
                      "dsr_dev_N13": float(deflated_sharpe(x[d], len(cands), var)),
                      **holdout_block(ev, cands[k], x, X, cash, dates, reps, n_random, rng)}
    out["verdict"] = ("selection failed" if star is None else
                      "pass" if out["C_star"]["full"] else "paper gate" if out["C_star"]["paper_gate"] else "fail")
    return out
