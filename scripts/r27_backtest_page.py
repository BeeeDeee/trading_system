"""Research 27 part B: static subpage with the P3 description and backtest analysis (/paper/backtest.html).

    uv run python scripts/r27_backtest_page.py [--out /srv/paper27/site] [--render]   # --render: cached numbers

History only (2020-05 -> 2026-08, the known data of parts A and research 26); reads nothing after T0 and changes
nothing in the paper test. The history does not change, so the page is generated once, not daily. Writes the numbers
to docs/research27/results/p3_backtest.json and fails if they do not reproduce the published part A values.
"""

import argparse
import html
import json
from dataclasses import replace
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from qlab.research19 import etf_trend as ET, evaluate as EV, rsi2 as R2, setup as S19
from qlab.research26 import combine as CB, evaluate as E26, sleeves as SL
from qlab.research27 import holdout as H

SERIES = Path("runs/r27/p3_backtest_series.json")          # cache for --render (git-ignored)
TEMPLATE = Path(__file__).with_name("r27_backtest_page.html")
OUT = Path("docs/research27/results/p3_backtest.json")
ANN, NAMES = 252, ("TF_E", "MR_E", "TF_C")
S3 = (date(2019, 1, 2), date(2026, 8, 31))                 # longer window that includes the 2020 crash


def streams(b: SL.Builder, mult: float) -> dict:
    return {"TF_E": b.tf_e(replace(ET.Config(), cost_mult=mult)), "MR_E": b.mr_e(replace(R2.Config(), cost_mult=mult)),
            "TF_C": b.tf_c(replace(SL.TF_C_BASE, cost_mult=mult))}


def dd_path(x, cash):
    v = np.cumprod(1 + x + cash)
    return v / np.maximum(np.maximum.accumulate(v), 1.0) - 1


def monthly(x, dates):
    m = dates.astype("datetime64[M]")
    return {str(k): float(np.prod(1 + x[m == k]) - 1) for k in np.unique(m)}


def stats(x, cash, dates) -> dict:
    d = E26.describe(x, cash, dates)
    mo = np.array(list(monthly(x, dates).values()))
    p = dd_path(x, cash)
    i = int(p.argmin())
    peak = int(np.flatnonzero(p[:i + 1] == 0)[-1]) if (p[:i + 1] == 0).any() else 0
    after = np.flatnonzero(p[i:] == 0)
    return {k: d[k] for k in ("sharpe", "vol", "maxdd", "cagr", "excess_cagr", "yearly_excess")} | {
        "worst_month": float(mo.min()), "best_month": float(mo.max()), "pos_months": float((mo > 0).mean()),
        "dd_from": str(dates[peak]), "dd_low": str(dates[i]), "dd_end": str(dates[i + after[0]]) if len(after) else None,
        "worst_day": float(x.min())}


def compute() -> tuple[dict, dict]:
    b = SL.Builder()
    c = b.ctx
    ud, uc = b.us_dates, b.us_cash
    spy, ief = np.nan_to_num(c.r_spy), np.nan_to_num(c.r_ief)
    runs = {m: streams(b, m) for m in (1.0, 1.5, 2.0)}

    def p3(window, mult=1.0):
        sl = E26.span(ud, window)
        X = np.column_stack([SL.to_us(runs[mult][n], ud)[sl] for n in NAMES])
        x, _ = CB.mix(X, uc[sl], ud[sl], CB.ew(3), CB.COST_BPS * mult)
        return x, X, uc[sl], ud[sl], sl

    x, X, cash, dates, sl = p3(E26.WINDOWS["S4"])
    dev, hold = H.masks(dates)
    pub = json.loads(Path("docs/research27/results/holdout.json").read_text())
    assert abs(H.sharpe(x[dev]) - pub["dev"]["no_EV_C/EW"]["sharpe"]) < 1e-9
    assert abs(H.sharpe(x[hold]) - pub["holdout_sharpe_all"]["no_EV_C/EW"]) < 1e-9

    X6 = np.column_stack([spy[sl] - cash, ief[sl] - cash])
    x6, _ = CB.mix(X6, cash, dates, CB.static([0.6, 0.4]))
    k = x.std(ddof=1) / x6.std(ddof=1)
    x6m = k * x6 - max(k - 1, 0) * CB.SPREAD / ANN
    btc = SL.to_us(b.btc_hold(), ud)[sl]
    S = {"P3": x, "TF_E": X[:, 0], "MR_E": X[:, 1], "TF_C": X[:, 2], "60/40 (stejná vol.)": x6m, "60/40": x6,
         "SPY": X6[:, 0], "BTC": btc}
    iu = np.triu_indices(3, 1)
    stress = (spy[sl] < -0.02) | (btc + cash < -0.05)
    roll = np.array([H.sharpe(x[t - ANN:t]) for t in range(ANN, len(x) + 1)])
    rng = np.random.default_rng(27)
    rnd = np.array([H.sharpe(CB.mix(X, cash, dates, CB.static(w))[0]) for w in rng.dirichlet(np.ones(3), size=2000)])
    xl, Xl, cl, dl, _ = p3(S3)
    _, lo, hi = EV.ci_sharpe(x, ANN, 21, 0.0, reps=10_000, seed=27)
    _, hlo, hhi = EV.ci_sharpe(x[hold], ANN, 21, 0.0, reps=10_000, seed=27)
    _, dlo, dhi = EV.ci_sharpe(x[dev], ANN, 21, 0.0, reps=10_000, seed=27)
    rb = c.rsi(R2.Config())[0]
    out = {
        "window": [str(dates[0]), str(dates[-1])], "n_days": len(x), "k6040": float(k),
        "stats": {n: stats(v, cash, dates) for n, v in S.items()},
        "ci": {"full": [H.sharpe(x), lo, hi], "dev": [H.sharpe(x[dev]), dlo, dhi], "holdout": [H.sharpe(x[hold]), hlo, hhi]},
        "split": {n: [H.sharpe(v[dev]), H.sharpe(v[hold])] for n, v in S.items()},
        "vs_6040m": EV.paired_ci(x, x6m, ANN, 21, reps=10_000, seed=27),
        "vs_mr_e": EV.paired_ci(x, X[:, 1], ANN, 21, reps=10_000, seed=27),
        "costs": {str(m): {"sharpe": H.sharpe(v[0]), "holdout": H.sharpe(v[0][hold]), "excess_cagr": E26.describe(v[0], cash, dates)["excess_cagr"]}
                  for m in (1.0, 1.5, 2.0) for v in [p3(E26.WINDOWS["S4"], m)]},
        "corr": {"all": np.corrcoef(X.T).tolist(), "stress": np.corrcoef(X[stress].T).tolist(), "n_stress": int(stress.sum()),
                 "mean": float(np.corrcoef(X.T)[iu].mean()), "mean_stress": float(np.corrcoef(X[stress].T)[iu].mean()),
                 "to_spy": {n: float(np.corrcoef(v, X6[:, 0])[0, 1]) for n, v in S.items()},
                 "to_btc": {n: float(np.corrcoef(v, btc)[0, 1]) for n, v in S.items()}},
        "contribution": {n: float(X[:, i].mean() * ANN / 3) for i, n in enumerate(NAMES)},
        "risk_share": {n: float(np.cov(X[:, i] / 3, X.mean(1))[0, 1] / X.mean(1).var(ddof=1)) for i, n in enumerate(NAMES)},
        "leave_one_out": {n: H.sharpe(CB.mix(np.delete(X, i, 1), cash, dates, CB.ew(2))[0]) for i, n in enumerate(NAMES)},
        "random_weights": {"p5": float(np.percentile(rnd, 5)), "median": float(np.median(rnd)), "share_below": float((rnd < H.sharpe(x)).mean())},
        "haircut": H.sharpe(x - 0.5 * x.mean()),
        "rolling": {"min": float(roll.min()), "max": float(roll.max()), "neg_share": float((roll < 0).mean())},
        "exposure": {n: float(np.mean(s.exposure[(s.dates >= dates[0]) & (s.dates <= dates[-1])])) for n, s in runs[1.0].items()},
        "own_history": {n: {"from": str(s.dates[0]), "to": str(s.dates[-1]),
                            "sharpe": EV.sharpe_ann(s.excess, 365 if n == "TF_C" else ANN)} for n, s in runs[1.0].items()},
        "since_2019": {"from": str(dl[0]), "stats": stats(xl, cl, dl), "streams": {n: H.sharpe(Xl[:, i]) for i, n in enumerate(NAMES)}},
        "monthly": monthly(x, dates),
    }
    tr = rb.trades.filter(rb.trades["entry_day"].is_between(sl.start, sl.stop - 1))   # panel rows
    out["mr_e_trades"] = {"n": len(tr), "per_year": len(tr) / (len(x) / ANN), "win": float((tr["net_ret"] > 0).mean()),
                          "mean_net": float(tr["net_ret"].mean()), "held": float(tr["held"].mean())}
    ser = {"d": [str(d) for d in dates], "cum": {n: ((np.cumprod(1 + v) - 1) * 100).round(3).tolist() for n, v in S.items()},
           "dd": {n: (dd_path(v, cash) * 100).round(3).tolist() for n, v in S.items()},
           "roll": [None] * (ANN - 1) + roll.round(3).tolist()}
    return out, ser


# ------------------------------------------------------------------------------------------------- page
def num(v, d=2, sign=False):
    return "–" if v is None else f"{v:{'+' if sign else ''}.{d}f}".replace(".", ",").replace("-", "−")


def pct(v, d=1, sign=False):
    return num(100 * v, d, sign) + " %"


def table(head, rows, bold=()):
    b = lambda i, r: ' class="hl"' if r[0] in bold else ""  # noqa: E731
    return ('<div class="wide"><table><thead><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>" +
            "".join(f"<tr{b(i, r)}>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for i, r in enumerate(rows)) +
            "</tbody></table></div>")


def heatmap(m: dict, yearly: dict) -> str:
    """Months x years; colour strength = |return| / 3.5 %, blue gain, red loss, value always printed."""
    head = ["Rok", *"I II III IV V VI VII VIII IX X XI XII".split(), "Celý rok"]
    rows = []
    for y in sorted({k[:4] for k in m}):
        tds = ""
        for mo in range(1, 13):
            v = m.get(f"{y}-{mo:02d}")
            a = 0 if v is None else min(abs(v) / 0.035, 1) * 55
            tds += "<td></td>" if v is None else (f'<td style="background:color-mix(in srgb,var(--{"pos" if v > 0 else "neg"}) '
                                                  f'{a:.0f}%,var(--surface-1))">{num(100 * v, 1, True)}</td>')
        rows.append(f"<tr><td>{y}</td>{tds}<td><b>{num(100 * yearly[y], 1, True)}</b></td></tr>")
    return ('<div class="wide"><table class="heat"><thead><tr>' + "".join(f"<th>{h}</th>" for h in head) +
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")


def render(o: dict, s: dict, out: Path) -> None:
    S, ci = o["stats"], o["ci"]
    p, m6 = S["P3"], S["60/40 (stejná vol.)"]
    order = ["P3", "TF_E", "MR_E", "TF_C", "60/40 (stejná vol.)", "60/40", "SPY", "BTC"]
    band = lambda c: f"{num(c[0])} [{num(c[1])}; {num(c[2])}]"  # noqa: E731
    kpis = [(num(p["sharpe"]), f"Sharpe (90% interval {num(ci['full'][1])} až {num(ci['full'][2])})"),
            (pct(p["excess_cagr"]), "výnos nad T-bill ročně"), (pct(p["cagr"]), "celkový výnos ročně vč. T-billu"),
            (pct(p["vol"]), "volatilita ročně"), (pct(p["maxdd"]), "největší propad"), (pct(p["pos_months"], 0), "ziskových měsíců")]
    C, St = o["corr"]["all"], o["corr"]["stress"]
    f = {
        "kpis": "".join(f'<div class="card kpi"><div class="v">{v}</div><div class="l">{html.escape(l)}</div></div>' for v, l in kpis),
        "t_main": table(["", "Sharpe", "Nad T-bill p. a.", "Celkem p. a.", "Volatilita", "Max. propad", "Nejhorší měsíc", "Ziskové měsíce"],
                        [[n, num(S[n]["sharpe"]), pct(S[n]["excess_cagr"]), pct(S[n]["cagr"]), pct(S[n]["vol"]), pct(S[n]["maxdd"]),
                          pct(S[n]["worst_month"]), pct(S[n]["pos_months"], 0)] for n in order], ("P3",)),
        "t_split": table(["Sharpe", "Vývoj 2020-05 až 2023-06", "Holdout 2023-07 až 2026-08"],
                         [[n, num(o["split"][n][0]), num(o["split"][n][1])] for n in order if n != "60/40"], ("P3",)),
        "ci_dev": band(ci["dev"]), "ci_hold": band(ci["holdout"]),
        "t_streams": table(["", "Podíl na výnosu", "Podíl na riziku", "Průměrně investováno", "Sharpe P3 bez něj", "Sharpe na vlastní delší historii"],
                           [[n, pct(o["contribution"][n] / sum(o["contribution"].values()), 0), pct(o["risk_share"][n], 0), pct(o["exposure"][n], 0),
                             num(o["leave_one_out"][n]), f"{num(o['own_history'][n]['sharpe'])} (od {o['own_history'][n]['from'][:4]})"] for n in NAMES]),
        "t_corr": table(["Dvojice", "Všechny dny", f"Dny stresu ({o['corr']['n_stress']})"],
                        [[f"{NAMES[i]} a {NAMES[j]}", num(C[i][j]), num(St[i][j])] for i, j in ((0, 1), (0, 2), (1, 2))] +
                        [["Průměr", num(o["corr"]["mean"]), num(o["corr"]["mean_stress"])]], ("Průměr",)),
        "t_cost": table(["Náklady", "Sharpe celé období", "Sharpe holdout", "Nad T-bill p. a."],
                        [[f"×{k}".replace(".0", "").replace(".", ","), num(v["sharpe"]), num(v["holdout"]), pct(v["excess_cagr"])] for k, v in o["costs"].items()]),
        "heat": heatmap(o["monthly"], p["yearly_excess"]),
        "corr_spy": num(o["corr"]["to_spy"]["P3"]), "corr_btc": num(o["corr"]["to_btc"]["P3"]),
        "d60": f"{num(o['vs_6040m'][0], 2, True)} [{num(o['vs_6040m'][1], 2, True)}; {num(o['vs_6040m'][2], 2, True)}]",
        "dmr": f"{num(o['vs_mr_e'][0], 2, True)} [{num(o['vs_mr_e'][1], 2, True)}; {num(o['vs_mr_e'][2], 2, True)}]",
        "dd60": pct(m6["maxdd"]), "ex60": pct(m6["excess_cagr"]), "ex": pct(p["excess_cagr"]),
        "dd": pct(p["maxdd"]), "dd_when": f"{p['dd_from']} až {p['dd_low']}", "dd_end": p["dd_end"],
        "haircut": num(o["haircut"]), "rnd_med": num(o["random_weights"]["median"]), "rnd_share": pct(o["random_weights"]["share_below"], 0),
        "roll_min": num(o["rolling"]["min"]), "roll_max": num(o["rolling"]["max"]), "roll_neg": pct(o["rolling"]["neg_share"], 0),
        "l_sh": num(o["since_2019"]["stats"]["sharpe"]), "l_dd": pct(o["since_2019"]["stats"]["maxdd"]),
        "tr_n": f"{o['mr_e_trades']['per_year']:.0f}", "tr_win": pct(o["mr_e_trades"]["win"], 0), "tr_mean": pct(o["mr_e_trades"]["mean_net"], 2),
        "tr_held": num(o["mr_e_trades"]["held"], 1), "generated": f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M}",
        "data": json.dumps(s, ensure_ascii=False, separators=(",", ":")),
    }
    page = TEMPLATE.read_text()
    for k, v in f.items():
        assert "{{" + k + "}}" in page, k
        page = page.replace("{{" + k + "}}", v)
    assert "{{" not in page
    out.mkdir(parents=True, exist_ok=True)
    (out / ".backtest.html.tmp").write_text(page)
    (out / ".backtest.html.tmp").replace(out / "backtest.html")
    print(out / "backtest.html", len(page) // 1024, "kB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/r27/site")
    ap.add_argument("--render", action="store_true")
    a = ap.parse_args()
    if not a.render:
        o, s = compute()
        OUT.write_text(json.dumps(o, indent=1, default=float, ensure_ascii=False) + "\n")
        SERIES.write_text(json.dumps(s))
    render(json.loads(OUT.read_text()), json.loads(SERIES.read_text()), Path(a.out))
