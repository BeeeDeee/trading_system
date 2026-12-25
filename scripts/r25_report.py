"""Research 25: static dashboard page /mtf/ from the dev results (prereg §12).

    uv run python scripts/r25_report.py [--out runs/r25/site]

Reads docs/research25/results/dev_<book>.json (and the snapshot recorded in it), recomputes equity curves and trade lists of the top variants on
the dev data and writes one self-contained index.html (no external scripts) plus status.json.

The holdout tab reads docs/research25/results/final.json and holdout_series.json (equity curves and trades of the
candidates on the holdout). holdout_series.json is written once, inside the logged final session:

    QLAB_R25_METHODOLOGY=<hash> uv run python scripts/r25_report.py --holdout-series
"""

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from qlab.research25 import alpaca, engine, evaluate as EV, features, layer2
from qlab.research25.data import BOOKS, CRYPTO, ET, load_dev, load_final

FINAL = Path("docs/research25/results/final.json")
SERIES = Path("docs/research25/results/holdout_series.json")

N_TOP = 8
REASONS = {engine.R_STOP: "stop", engine.R_TARGET: "cíl", engine.R_TIME: "čas", engine.R_TRAIL: "trailing",
           engine.R_BE: "breakeven", engine.R_END: "konec dat", engine.R_REGIME: "konec režimu",
           engine.R_FORCED: "před earnings"}


gate = EV.dev_gate


def local_ms(ms: int, rth: bool) -> int:
    """Timestamps for display: UTC for crypto, New York wall clock for the RTH books."""
    if not rth:
        return ms
    off = datetime.fromtimestamp(ms / 1000, ET).utcoffset()
    return ms + int(off.total_seconds() * 1000)


def write_atomic(p: Path, text: str) -> None:
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, p)                      # works over files of another owner in a directory we own


def book_payload(book) -> dict | None:
    p = Path(f"docs/research25/results/dev_{book.name.lower()}.json")
    if not p.exists():
        return None
    res = json.loads(p.read_text())
    px = Path(f"docs/research25/results/dev_x_{book.name.lower()}.json")
    resx = json.loads(px.read_text()) if px.exists() else None
    htf = resx["htf"] if resx else res["htf"]                      # grid X adds B_HTF(H4), B_HTF(H5)
    htf_cost2 = resx["htf_cost2"] if resx else res["htf_cost2"]
    rows = []
    for grid, src in (("v1.0", res), ("X", resx)):
        for r in (src or {}).get("variants", []):
            g = gate(r, htf)
            rows.append({k: r.get(k) for k in ("key", "h", "c", "s", "e", "R", "trades", "sharpe", "sharpe_cost2",
                                               "cagr", "max_dd", "mean_trade", "median_trade", "win_rate", "mean_R",
                                               "mean_hold_bars", "rnd_p", "rnd_p95", "rnd_median")}
                        | {"nohtf": r["nohtf"]["mean_trade"], "gate": g, "pass": all(g.values()), "grid": grid,
                           "per_asset": r["per_asset"], "reasons": r["reasons"]})
    top = [r["key"] for r in sorted(rows, key=lambda r: -r["sharpe"])[:N_TOP]]
    cp = Path("docs/research25/candidates.json")
    cands = json.loads(cp.read_text())["books"].get(book.name, []) if cp.exists() else []
    top += [c["key"] for c in cands if c["key"] not in top]          # candidates' rules are always selectable
    for r in rows:                                                    # keep the page small: details only for top
        if r["key"] not in top:
            del r["per_asset"], r["reasons"]
        r["gate"] = [k for k, ok in r["gate"].items() if not ok]      # failed gate points only

    data = load_dev(book, res["snapshot"])
    rth = book is not CRYPTO
    assets = EV.prepare(book, data, book.dev)
    days = EV.calendar(assets, book, book.dev)
    step = 7 if book.periods_per_year == 365 else 5
    idx = np.r_[np.arange(0, len(days), step), len(days) - 1] if len(days) else np.array([], int)
    idx = np.unique(idx)
    eq = lambda r: np.round(np.cumprod(1 + r)[idx], 5).tolist()  # noqa: E731
    series, trades = {}, {}
    by_key = EV.BY_KEY
    for k in top:
        v = by_key[k]
        tr, pnls = EV.run_trades(assets, v, book.cost, EV.hold(book, v))
        series[k] = eq(EV.daily(pnls, assets, days))
        lst = []
        for a, t in zip(assets, tr):
            tms = a.bars["t_ms"]
            for e, x, net, rk, rs in zip(t["entry"], t["exit"], t["net"], t["risk"], t["reason"]):
                lst.append([a.name, local_ms(int(tms[e]), rth), local_ms(int(tms[x]), rth), round(float(net), 6), round(float(net / rk), 3),
                            REASONS[int(rs)]])
        lst.sort(key=lambda z: z[1])
        trades[k] = lst
    for hk in features.H_KINDS:
        pnls, _ = EV.htf_pnls(assets, hk, book.cost)
        series[f"B_HTF_{hk}"] = eq(EV.daily(pnls, assets, days))
    pnls = [np.r_[0.0, a.bars["c"][1:] / a.bars["c"][:-1] - 1] for a in assets]
    series["B_HOLD"] = eq(EV.daily(pnls, assets, days))

    exits = []
    for e, R in engine.EXIT_SCHEMES:
        g = [r for r in rows if r["e"] == e and r["R"] == R and r["trades"]]
        if not g:
            continue
        exits.append({"e": e, "R": R, "n": len(g),
                      "strategy": float(np.median([r["mean_trade"] for r in g])),
                      "random": float(np.median([r["rnd_median"] for r in g])),
                      "win": float(np.median([r["win_rate"] for r in g])),
                      "sharpe": float(np.median([r["sharpe"] for r in g]))})
    for r in rows:                                                    # fields the page does not show
        for k in ("median_trade", "mean_hold_bars", "rnd_p95", "rnd_median"):
            r.pop(k, None)
    l2 = []
    lps = [Path(f"docs/research25/results/layer2_{sfx}{book.name.lower()}.json") for sfx in ("", "x_")]
    for x in (x for lp in lps if lp.exists() for x in json.loads(lp.read_text())["rows"]):
        same = x.get("rule_same_period", {}).get("sharpe", x.get("base_sharpe"))
        hs = x.get("htf_same_period", {k: v["sharpe"] for k, v in htf.items()})[x["h"]]
        l2.append({"key": x["key"], "layer": x["layer"], "window": x["window"], "trades": x["trades"],
                   "sharpe": x["sharpe"], "base": same, "htf": hs, "rnd_p": x.get("rnd_p"),
                   "mean_trade": x["mean_trade"], "nohtf": x["nohtf"]["mean_trade"], "pass": x["pass"],
                   "fail": [k for k, ok in x["gate"].items() if not ok]})
    return {"book": book.name, "assets": list(book.assets), "window": res["window"], "days": res["days"],
            "holdout": holdout_payload(book.name, rows),
            "layer2": l2, "candidates": cands,
            "n_random": res["n_random"], "snapshot": res["snapshot"],
            "n_registered": book.registry().total_configs(),
            "tz": "ET" if rth else "UTC", "cost_bps": book.cost * 1e4, "t_max": book.t_max, "t_long": book.t_long,
            "htf": htf, "htf_cost2": htf_cost2,
            "hold": res["hold"], "variants": rows, "top": top, "dates": [str(days[i]) for i in idx],
            "series": series, "trades": trades, "exits": exits}


def holdout_series() -> None:
    """Equity curves and trades of the candidates, B_HTF and B_HOLD on the holdout (needs the open final session)."""
    import lightgbm as lgb
    fin = json.loads(FINAL.read_text())
    cands = json.loads(Path("docs/research25/candidates.json").read_text())
    events = layer2.load_events()
    tdays = np.array([r["date"] for r in alpaca.load_calendar(cands["calendar_snapshot"])], "datetime64[D]")
    bl = layer2.blocked_days(events, tdays)
    out = {"methodology_hash": fin["methodology_hash"], "books": {}}
    for b, cl in cands["books"].items():
        if not cl:
            continue
        book = BOOKS[b]
        rth = book is not CRYPTO
        assets = EV.prepare(book, load_final(book, cands["snapshots"][b]), book.holdout)
        days = EV.calendar(assets, book, book.holdout)
        step = 7 if book.periods_per_year == 365 else 5
        idx = np.unique(np.r_[np.arange(0, len(days), step), len(days) - 1])
        eq = lambda r: np.round(np.cumprod(1 + r)[idx], 5).tolist()  # noqa: E731
        series, trades = {}, {}
        for c in cl:
            v = EV.BY_KEY[c["key"]]
            use = ([EV.Asset(a.name, a.bars, a.feats, a.entry_ok & ~layer2.evt_block(a.bars, bl), a.in_window)
                    for a in assets] if c["layer"] in ("EVT", "EVT+ML") else assets)
            masks = None
            if c["layer"] in ("ML", "EVT+ML"):
                mp = Path(f"runs/vault_r25/{b.lower()}/{c['id']}.lgb.txt")
                base = json.loads(mp.with_suffix(".json").read_text())["base_rate"]
                masks = layer2.masks_from_model(use, book, v, events, lgb.Booster(model_file=str(mp)), base)
            tr, pnls = EV.run_trades(use, v, book.cost, EV.hold(book, v), sig_masks=masks)
            series[c["id"]] = eq(EV.daily(pnls, use, days))
            lst = []
            for a, t in zip(use, tr):
                tms = a.bars["t_ms"]
                for e, x, net, rk, rs in zip(t["entry"], t["exit"], t["net"], t["risk"], t["reason"]):
                    lst.append([a.name, local_ms(int(tms[e]), rth), local_ms(int(tms[x]), rth), round(float(net), 6),
                                round(float(net / rk), 3), REASONS[int(rs)]])
            lst.sort(key=lambda z: z[1])
            trades[c["id"]] = lst
        for hk in sorted({EV.BY_KEY[c["key"]].h for c in cl}):
            pnls, _ = EV.htf_pnls(assets, hk, book.cost)
            series[f"B_HTF_{hk}"] = eq(EV.daily(pnls, assets, days))
        pnls = [np.r_[0.0, a.bars["c"][1:] / a.bars["c"][:-1] - 1] for a in assets]
        series["B_HOLD"] = eq(EV.daily(pnls, assets, days))
        out["books"][b] = {"dates": [str(days[i]) for i in idx], "series": series, "trades": trades}
        print(b, "holdout series", list(series))
    SERIES.write_text(json.dumps(_round(out), separators=(",", ":")))


def holdout_payload(name: str, dev_rows: list) -> dict | None:
    """Verdict, criteria and robustness of the one holdout evaluation (prereg §10, §11)."""
    if not FINAL.exists():
        return None
    fin = json.loads(FINAL.read_text())
    cs = [x for x in fin["candidates"].values() if x["book"] == name]
    if not cs:
        return None
    rb = fin["robust"][name]
    ser = json.loads(SERIES.read_text())["books"].get(name) if SERIES.exists() else None
    dev = {r["key"]: r["sharpe"] for r in dev_rows}
    grid = []
    for r in rb["grid"]:
        v = EV.BY_KEY[r["key"]]
        grid.append({"key": r["key"], "h": v.h, "c": v.c, "s": v.s, "e": v.e, "R": v.R, "trades": r["trades"],
                     "sharpe": r["sharpe"], "mean_trade": r["mean_trade"], "rnd_p": r["rnd_p"], "nohtf": None,
                     "pass": False, "dev": dev.get(r["key"])})
    cand = []
    for x in cs:
        st = x["stats"]
        cand.append({"id": x["id"], "key": x["key"], "layer": x["layer"], "verdict": x["verdict"], "n_pass": x["n_pass"],
                     "criteria": x["criteria"], "dsr": x["dsr"], "n_registered": x["n_registered"],
                     "stats": {k: st.get(k) for k in ("trades", "sharpe", "sharpe_cost2", "cagr", "max_dd",
                                                       "mean_trade", "win_rate", "mean_R")},
                     "robust": rb["candidates"][x["id"]]})
    ok = [g for g in grid if g["dev"] is not None and g["trades"] >= 100 and np.isfinite(g["sharpe"])]
    rk = lambda a: np.argsort(np.argsort(np.asarray(a, float)))  # noqa: E731
    rho = float(np.corrcoef(rk([g["dev"] for g in ok]), rk([g["sharpe"] for g in ok]))[0, 1]) if len(ok) > 2 else None
    grid = [[g["key"], g["trades"], g["sharpe"], g["mean_trade"], g["rnd_p"]] for g in grid]   # compact rows
    return {"window": [str(d) for d in BOOKS[name].holdout], "rank_corr": rho, "n_rank": len(ok), "halves": [list(map(str, h)) for h in BOOKS[name].halves],
            "methodology_hash": fin["methodology_hash"], "commit": fin["commit"],
            "candidates": cand, "htf": {k: v["sharpe"] for k, v in rb["htf"].items()}, "hold": rb["hold"]["sharpe"],
            "grid": grid, "series": ser}


def _round(x):
    if isinstance(x, float):
        return float(f"{x:.5g}") if np.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _round(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_round(v) for v in x]
    return x


GATE_KEYS = ["sharpe>0", "obchodů>=100", "průměr>0", "Sharpe>B_HTF", "B_RND p<=0,10", "průměr>B_NOHTF"]


def main():
    if "--holdout-series" in sys.argv:
        holdout_series()
        return
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("runs/r25/site")
    payload = {"generated": datetime.now(timezone.utc).isoformat(timespec="minutes"), "books": {},
               "gate_keys": GATE_KEYS}
    for name, book in BOOKS.items():
        b = book_payload(book)
        payload["books"][name] = b
        if b:
            print(name, "variants", len(b["variants"]), "passed", sum(r["pass"] for r in b["variants"]))
    out.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(_round(payload), separators=(",", ":"), default=float).replace("</", "<\\/")
    html = TEMPLATE.replace("__DATA__", blob)
    write_atomic(out / "index.html", html)
    status = {"generated": payload["generated"],
              "books": {k: (None if v is None else {"variants": len(v["variants"]),
                                                    "passed": sum(r["pass"] for r in v["variants"])})
                        for k, v in payload["books"].items()}}
    write_atomic(out / "status.json", json.dumps(status))
    print("written", out / "index.html", f"{len(html) / 1e6:.1f} MB")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="cs">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Výzkum 25 – MTF counter-trend</title>
<style>
.viz-root{color-scheme:light;--surface-1:#ffffff;--page:#f9f9f9;--text-primary:#191919;--text-secondary:#666666;
 --grid:#e7e7e7;--axis:#c2c2c2;--border:rgba(11,11,11,.10);--series-1:#257de0;--series-2:#f47230;--series-3:#00b894;--series-4:#f2a600;
 --good:#0aac23;--good-text:#006c10;--critical:#dc3c3d;--mid:#efefef;--neg:#1757ac;--pos:#c8302f;--wash:rgba(37,125,224,.08)}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-1:#191919;
 --page:#0b0b0b;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);
 --series-1:#338ced;--series-2:#e76624;--series-3:#00a888;--series-4:#d28e05;--good-text:#53c556;--mid:#383838;--wash:rgba(51,140,237,.14)}}
*{box-sizing:border-box}
body{margin:0;font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
.viz-root{background:var(--page);color:var(--text-primary);min-height:100vh;padding:16px 20px 40px}
h1{font-size:20px;margin:0 0 2px}h2{font-size:16px;margin:28px 0 8px}h3{font-size:14px;margin:16px 0 6px}
.sub{color:var(--text-secondary);font-size:13px}
.tabs{display:flex;gap:4px;margin:14px 0 6px;border-bottom:1px solid var(--border);flex-wrap:wrap}
.tabs button{font:inherit;background:none;border:0;padding:8px 12px;color:var(--text-secondary);cursor:pointer;border-bottom:2px solid transparent}
.tabs button[aria-selected="true"]{color:var(--text-primary);border-bottom-color:var(--series-1);font-weight:600}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:8px;padding:14px 16px;margin:10px 0}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px}
.kpi .v{font-size:24px;font-weight:600}.kpi .l{color:var(--text-secondary);font-size:12px}
.verdict{display:flex;gap:10px;align-items:flex-start}
.badge{display:inline-flex;align-items:center;gap:4px;font-weight:600;white-space:nowrap}
.badge.ok{color:var(--good-text)}.badge.no{color:var(--critical)}
.controls{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:6px 0 10px}
select,input[type=checkbox]{font:inherit}
select{background:var(--surface-1);color:var(--text-primary);border:1px solid var(--border);border-radius:6px;padding:4px 6px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:4px 8px;text-align:right;border-bottom:1px solid var(--grid);white-space:nowrap}
th{color:var(--text-secondary);font-weight:600;font-size:12px;cursor:pointer;position:sticky;top:0;background:var(--surface-1)}
td:first-child,th:first-child{text-align:left}
tr:hover td{background:var(--wash)}
.scroll{max-height:520px;overflow:auto}
.chart{position:relative}
.tip{position:absolute;pointer-events:none;background:var(--surface-1);border:1px solid var(--border);border-radius:6px;
 padding:6px 8px;font-size:12px;box-shadow:0 2px 8px rgba(0,0,0,.12);display:none;z-index:5;white-space:nowrap}
.tip b{font-variant-numeric:tabular-nums}
.key{display:inline-block;width:14px;height:2px;vertical-align:middle;margin-right:6px}
.legend{display:flex;gap:16px;flex-wrap:wrap;color:var(--text-secondary);font-size:12px;margin:4px 0}
.hm td{text-align:center;padding:0;border:2px solid var(--surface-1)}
.hm td div{padding:7px 4px;border-radius:4px;font-variant-numeric:tabular-nums}
.hm th{cursor:default}
.note{color:var(--text-secondary);font-size:12.5px;max-width:980px}
.empty{color:var(--text-secondary);padding:30px 0}
.neg{color:var(--critical)}
details summary{cursor:pointer;color:var(--text-secondary)}
</style>
</head>
<body>
<div class="viz-root">
<h1>Výzkum 25 – MTF counter-trend</h1>
<div class="sub">Long proti poklesu na 1h, když vyšší timeframy ukazují nahoru · pre-registrace v1.0 (2026-12-23) ·
vygenerováno <span id="gen"></span> UTC</div>
<div class="tabs" role="tablist" id="stageTabs">
 <button role="tab" data-stage="dev" aria-selected="true">Backtest – vývoj</button>
 <button role="tab" data-stage="holdout" aria-selected="false">Backtest – holdout</button>
 <button role="tab" data-stage="paper" aria-selected="false">Paper</button>
</div>
<div class="controls" id="bookCtl"><label>Kniha <select id="book"></select></label></div>
<div id="stage-dev"></div>
<div id="stage-holdout" hidden></div>
<div id="stage-paper" hidden><div class="card empty">Paper test se nespouští: holdout (otevřený jednou 2026-12-25) zamítl
všech 5 kandidátů, nejbližší STOCKS-R splnil 6 ze 7 kritérií. Paper by vyžadoval kladný verdikt a novou pre-registraci
(rozhodnutí vlastníka 2026-12-23).</div></div>
</div>
<script type="application/json" id="data">__DATA__</script>
<script>
(function(){
"use strict";
var D = JSON.parse(document.getElementById("data").textContent);
document.getElementById("gen").textContent = D.generated.replace("T"," ").replace("+00:00","");
var $ = function(id){return document.getElementById(id);};
function el(tag, attrs, kids){var e=document.createElement(tag); if(attrs) for(var k in attrs){ if(k==="text") e.textContent=attrs[k]; else if(k==="cls") e.className=attrs[k]; else e.setAttribute(k,attrs[k]); }
 (kids||[]).forEach(function(c){ if(c!=null) e.appendChild(typeof c==="string"?document.createTextNode(c):c); }); return e;}
var SVGNS="http://www.w3.org/2000/svg";
function sv(tag, attrs){var e=document.createElementNS(SVGNS,tag); for(var k in attrs) e.setAttribute(k,attrs[k]); return e;}
function pct(x,d){ if(x==null||isNaN(x)) return "–"; return (x*100).toFixed(d==null?1:d).replace(".",",")+" %"; }
function bp(x){ if(x==null||isNaN(x)) return "–"; return (x*1e4).toFixed(1).replace(".",",")+" bp"; }
function num(x,d){ if(x==null||isNaN(x)) return "–"; return x.toFixed(d==null?2:d).replace(".",","); }
var H={H1:"SMA50",H2:"EMA20>50",H3:"MOM20",H4:"STRICT",H5:"jen H (SMA50)"},
    C={C1:"1h EMA20<50",C2:"šok z≤−1,5",C3:"RSI14<30",C4:"RSI2<10",C5:"propad 3 ATR",C6:"3 nižší close"},
    S={S1:"NOW",S2:"PIVOT",S3:"PDL",S4:"REV",S5:"HAMMER",S6:"RECLAIM EMA20"},
    E={E0:"FULL",E1:"THIRD",E2:"THIRD_BE",E3:"HALF_TRAIL",E4:"LADDER",E5:"TIME",E6:"REGIME",E7:"TRAIL3",E8:"HALF_REGIME",E9:"HALF_TRAIL_LONG",E10:"HALF_BE"};
function hasR(e){ return e==="E0"||e==="E1"||e==="E2"||e==="E10"; }
function sk(r){ return r.e+(hasR(r.e)?"_R"+r.R:""); }
var css=getComputedStyle(document.querySelector(".viz-root"));
function cv(n){return css.getPropertyValue(n).trim();}

// --- stage tabs
document.querySelectorAll("#stageTabs button").forEach(function(b){ b.addEventListener("click", function(){
  document.querySelectorAll("#stageTabs button").forEach(function(x){x.setAttribute("aria-selected", x===b?"true":"false");});
  ["dev","holdout","paper"].forEach(function(s){ $("stage-"+s).hidden = s!==b.dataset.stage; });
});});

var sel=$("book");
Object.keys(D.books).forEach(function(k){ var o=el("option",{value:k,text:k+(D.books[k]?"":" (čeká na data)")}); sel.appendChild(o); });
sel.addEventListener("change", function(){ render(sel.value); renderHoldout(sel.value); });

function render(name){
  var root=$("stage-dev"); root.textContent="";
  var B=D.books[name];
  if(!B){ root.appendChild(el("div",{cls:"card empty",text:"Kniha "+name+" zatím nemá data. ETF a akcie potřebují 1h bary z Alpaca (klíč vlastníka), viz pre-registrace §14."})); return; }
  var V=B.variants, passed=V.filter(function(r){return r.pass;});
  var best=V.slice().sort(function(a,b){return b.sharpe-a.sharpe;})[0];
  var htfBest=Math.max.apply(null,Object.keys(B.htf).map(function(k){return B.htf[k].sharpe;}));
  // KPIs
  var k=el("div",{cls:"kpis"});
  function kpi(v,l){ return el("div",{cls:"card kpi"},[el("div",{cls:"v",text:v}),el("div",{cls:"l",text:l})]); }
  k.appendChild(kpi(String(V.length),"variant na vývoji ("+B.window[0]+" → "+B.window[1]+")"));
  k.appendChild(kpi(passed.length+" z "+V.length,"prošlo vývojovou bránou (§9.5)"));
  k.appendChild(kpi(num(best.sharpe),"nejlepší Sharpe varianty ("+best.key+")"));
  k.appendChild(kpi(num(htfBest),"B_HTF Sharpe (long po celou dobu trendu, nejlepší H)"));
  k.appendChild(kpi(num(B.hold.sharpe),"B_HOLD Sharpe (rovné váhy, držení)"));
  root.appendChild(k);
  var C=B.candidates||[], ok=C.length>0;
  root.appendChild(el("div",{cls:"card verdict"},[
    el("span",{cls:"badge "+(ok?"ok":"no"),text:(ok?"✓ ":"✗ ")+(ok?C.length+(C.length===1?" kandidát":" kandidáti")+" pro holdout":"Žádný kandidát")}),
    el("span",{cls:"note",text: ok? "Kandidáti podle §9.5 (CANDIDATES.md): "+C.map(function(c){return c.id+" "+c.key+(c.layer?" + "+c.layer:"");}).join(", ")+". Výsledek holdoutu je v záložce Backtest – holdout (verdikt podle §10)." :
      "Žádná varianta pravidla ani druhé vrstvy nesplnila všechny body brány. Kniha "+name+" holdout neotevře. Rozpad podle bodů brány je v tabulce níže."})]));
  // gate breakdown
  var gk=D.gate_keys, gt=el("table"), tr=el("tr");
  gt.appendChild(el("thead",null,[tr]));
  tr.appendChild(el("th",{text:"Bod brány"})); tr.appendChild(el("th",{text:"Variant splňuje"}));
  var tb=el("tbody"); gt.appendChild(tb);
  gk.forEach(function(g){ var n=V.filter(function(r){return r.gate.indexOf(g)<0;}).length;
    tb.appendChild(el("tr",null,[el("td",{text:g}),el("td",{text:n+" z "+V.length})])); });
  root.appendChild(el("h2",{text:"Vývojová brána"}));
  root.appendChild(el("div",{cls:"card"},[gt, el("p",{cls:"note",text:"B_HTF Sharpe podle H: "+Object.keys(B.htf).map(function(h){return h+" "+H[h]+" "+num(B.htf[h].sharpe)+" (náklady ×2 "+num(B.htf_cost2[h])+", expozice "+pct(B.htf[h].exposure,0)+")";}).join(" · ")+
     ". Náhodná nula B_RND: "+B.n_random+" běhů, vstup ve stejném aktivu a měsíci v režimu H, stejné riziko v ATR a stejný výstup. Náklady "+num(B.cost_bps,1)+" bps/stranu"+(name==="CRYPTO"?" + funding":"")+(name==="STOCKS"?". Earnings blackout: žádný vstup 5 obchodních dní před 8-K 2.02, v den výsledků a den po nich (platí i pro B_HTF a B_RND)":"")+", max. držení "+B.t_max+" svíček 1h ("+B.t_long+" u E6–E9"+(name==="STOCKS"?", výstup nejpozději za close dne před earnings":"")+"). Registrováno pokusů: "+B.n_registered+"."})]));

  // layer 2
  if((B.layer2||[]).length){
    root.appendChild(el("h2",{text:"Druhá vrstva: kalendář událostí (EVT) a meta-labeling (ML)"}));
    var lt=el("table"), lh=el("tr");
    ["Varianta","Období","Obchodů","Sharpe","Pravidlo (stejné období)","B_HTF(H)","B_RND p","Průměr","B_NOHTF","Brána"].forEach(function(x){lh.appendChild(el("th",{text:x}));});
    lt.appendChild(el("thead",null,[lh])); var lb=el("tbody"); lt.appendChild(lb);
    B.layer2.forEach(function(r){ var cells=[r.key, r.window[0].slice(0,4)+"–"+r.window[1].slice(0,4), String(r.trades), num(r.sharpe), num(r.base), num(r.htf), num(r.rnd_p,3), bp(r.mean_trade), bp(r.nohtf), r.pass?"✓ ano":"✗ ne"];
      var row=el("tr"); cells.forEach(function(c,i){ var td=el("td",{text:c}); if(i===9){ td.className="badge "+(r.pass?"ok":"no"); if(!r.pass) td.title="Nesplněno: "+r.fail.join(", "); } row.appendChild(td); }); lb.appendChild(row); });
    root.appendChild(el("div",{cls:"card"},[lt, el("p",{cls:"note",text:"Mřížka v1.0: 5 nejlepších konfigurací podle vývojového Sharpe (≥ 100 obchodů), každá s EVT (bez vstupu v den FOMC, CPI, NFP a obchodní den před ním) a s ML (LightGBM, roční přetrénování, purge = držení varianty). Rozšíření X: 5 nejlepších nových konfigurací, každá s EVT, ML a EVT+ML (ML trénované na obchodech pravidla s EVT). ML se hodnotí od roku po prvním roce s obchody pravidla a srovnává se s pravidlem (u EVT+ML s pravidlem s EVT) a B_HTF na stejném období."})]));
  }

  // equity
  root.appendChild(el("h2",{text:"Equity: varianta vs B_HTF vs B_HOLD"}));
  var card=el("div",{cls:"card"}); root.appendChild(card);
  var vs=el("select"); B.top.forEach(function(kk){ vs.appendChild(el("option",{value:kk,text:kk})); });
  card.appendChild(el("div",{cls:"controls"},[el("label",null,["Varianta (8 nejlepších podle Sharpe a pravidla kandidátů) ",vs])]));
  var chart=el("div",{cls:"chart"}); card.appendChild(chart);
  var legend=el("div",{cls:"legend"}); card.appendChild(legend);
  function drawEq(){ var kk=vs.value, h=kk.split("_")[0];
    equity(chart, legend, B.dates, [{name:kk,v:B.series[kk],c:"--series-1"},{name:"B_HTF "+h,v:B.series["B_HTF_"+h],c:"--series-2"},{name:"B_HOLD",v:B.series.B_HOLD,c:"--series-3"}]);
    trades(kk); }
  vs.addEventListener("change", drawEq);

  // heatmap
  root.appendChild(el("h2",{text:"Sharpe podle režimu, protipohybu a spouště"}));
  var hc=el("div",{cls:"card"}); root.appendChild(hc);
  var es=el("select"); var schemes=[]; V.forEach(function(r){var s=sk(r); if(schemes.indexOf(s)<0) schemes.push(s);});
  schemes.sort(function(a,b){ var x=parseInt(a.slice(1)), y=parseInt(b.slice(1)); return x-y || (a<b?-1:a>b?1:0); });
  schemes.forEach(function(s){ es.appendChild(el("option",{value:s,text:s.replace(/^E\d+/,function(m){return m+" "+E[m];})})); });
  hc.appendChild(el("div",{cls:"controls"},[el("label",null,["Výstup ",es])]));
  var hm=el("div",{cls:"chart"}); hc.appendChild(hm);
  hc.appendChild(el("p",{cls:"note",text:"Barva: modrá = záporný Sharpe, červená = kladný, šedá ≈ 0 (divergentní škála, ±1,5). Hodnota je v buňce; hover ukáže počet obchodů, průměrný obchod a B_RND p."}));
  function drawHm(){ heat(hm, V, es.value); }
  es.addEventListener("change", drawHm);

  // exits
  root.appendChild(el("h2",{text:"Schémata výstupu: strategie vs náhodné vstupy"}));
  var et=el("table"), eh=el("tr");
  ["Výstup","Variant","Medián průměrného obchodu","Medián B_RND","Rozdíl","Medián win rate","Medián Sharpe"].forEach(function(t){eh.appendChild(el("th",{text:t}));});
  et.appendChild(el("thead",null,[eh])); var eb=el("tbody"); et.appendChild(eb);
  B.exits.forEach(function(x){ var d=x.strategy-x.random;
    eb.appendChild(el("tr",null,[el("td",{text:x.e+" "+E[x.e]+(hasR(x.e)?" R="+String(x.R).replace(".",","):"")}),el("td",{text:String(x.n)}),
      el("td",{text:bp(x.strategy)}),el("td",{text:bp(x.random)}),el("td",{text:(d>=0?"+":"")+bp(d)}),el("td",{text:pct(x.win,0)}),el("td",{text:num(x.sharpe)})])); });
  root.appendChild(el("div",{cls:"card"},[et, el("p",{cls:"note",text:"Rozdíl strategie − B_RND ukazuje, co přidává vstup. Hodnota B_RND sama ukazuje, co dělá schéma výstupu na náhodných vstupech ve stejném režimu: částečný výběr zisku edge nevytváří, jen mění rozdělení (vyšší win rate, menší průměrná výhra)."})]));

  // variant table
  root.appendChild(el("h2",{text:"Všechny varianty"}));
  var tc=el("div",{cls:"card"}); root.appendChild(tc);
  var f={}, ctl=el("div",{cls:"controls"});
  [["h",H],["c",C],["s",S],["e",E]].forEach(function(p){ var s=el("select"); s.appendChild(el("option",{value:"",text:p[0].toUpperCase()+": vše"}));
    Object.keys(p[1]).forEach(function(kk){ s.appendChild(el("option",{value:kk,text:kk+" "+p[1][kk]})); }); f[p[0]]=s; ctl.appendChild(s); s.addEventListener("change", drawTable); });
  var onlyPass=el("input",{type:"checkbox"}); onlyPass.addEventListener("change", drawTable);
  ctl.appendChild(el("label",null,[onlyPass," jen prošlé bránou"]));
  tc.appendChild(ctl);
  var cols=[["key","Varianta"],["grid","Mřížka"],["trades","Obchodů"],["sharpe","Sharpe"],["sharpe_cost2","Sharpe ×2"],["cagr","CAGR"],["max_dd","Max. propad"],
    ["mean_trade","Průměr obchodu"],["mean_R","Průměr R"],["win_rate","Win rate"],["rnd_p","B_RND p"],["nohtf","B_NOHTF"],["pass","Brána"]];
  var sortK="sharpe", sortD=-1, wrap=el("div",{cls:"scroll"}); tc.appendChild(wrap);
  function fmt(k,r){ var x=r[k]; if(k==="key"||k==="grid") return x; if(k==="trades") return String(x); if(k==="cagr"||k==="max_dd"||k==="win_rate") return pct(x);
    if(k==="mean_trade"||k==="nohtf") return bp(x); if(k==="rnd_p") return num(x,3); if(k==="pass") return x?"✓ ano":"✗ ne"; return num(x); }
  var LIMIT=300, shown={n:0};
  function drawTable(){ wrap.textContent=""; shown.n=0; var t=el("table"), hr=el("tr");
    cols.forEach(function(c){ var th=el("th",{text:c[1]+(sortK===c[0]?(sortD<0?" ↓":" ↑"):"")}); th.addEventListener("click",function(){ if(sortK===c[0]) sortD=-sortD; else {sortK=c[0]; sortD=-1;} drawTable(); }); hr.appendChild(th); });
    t.appendChild(el("thead",null,[hr])); var b=el("tbody"); t.appendChild(b);
    V.filter(function(r){ return (!f.h.value||r.h===f.h.value)&&(!f.c.value||r.c===f.c.value)&&(!f.s.value||r.s===f.s.value)&&(!f.e.value||r.e===f.e.value)&&(!onlyPass.checked||r.pass); })
     .sort(function(a,b){ var x=a[sortK], y=b[sortK]; if(typeof x==="string") return sortD*(x<y?-1:x>y?1:0); return sortD*((x==null?-1e9:x)-(y==null?-1e9:y)); })
     .filter(function(r,i,arr){ if(i===0) shown.n=arr.length; return i<LIMIT; })
     .forEach(function(r){ var row=el("tr"); cols.forEach(function(c){ var td=el("td",{text:fmt(c[0],r)});
        if(c[0]==="pass") td.className="badge "+(r.pass?"ok":"no");
        if(c[0]==="pass"&&!r.pass){ td.title="Nesplněno: "+r.gate.join(", "); }
        row.appendChild(td); }); b.appendChild(row); });
    wrap.appendChild(t);
    if(shown.n>LIMIT) wrap.appendChild(el("p",{cls:"note",text:"Zobrazeno prvních "+LIMIT+" z "+shown.n+" podle zvoleného řazení; zúžit jde filtry nahoře."})); }

  // trades
  root.appendChild(el("h2",{text:"Obchody vybrané varianty"}));
  var tdiv=el("div",{cls:"card"}); root.appendChild(tdiv);
  function trades(kk){ tdiv.textContent=""; var L=B.trades[kk]||[]; var r=V.filter(function(x){return x.key===kk;})[0];
    var pa=Object.keys(r.per_asset).map(function(a){ var q=r.per_asset[a]; return a.replace("USDT","")+" "+q.trades+" / "+bp(q.mean_trade); }).join(" · ");
    tdiv.appendChild(el("p",{cls:"note",text:kk+": "+L.length+" obchodů. Podle aktiva (počet / průměr): "+pa+". Výstupy: "+Object.keys(r.reasons).filter(function(x){return r.reasons[x];}).map(function(x){return x+" "+r.reasons[x];}).join(", ")+"."}));
    var d=el("details"); d.appendChild(el("summary",{text:"Seznam obchodů ("+L.length+")"}));
    var t=el("table"), hr=el("tr"); ["Aktivum","Vstup ("+B.tz+")","Výstup ("+B.tz+")","Čistě","R","Důvod výstupu"].forEach(function(x){hr.appendChild(el("th",{text:x}));});
    t.appendChild(el("thead",null,[hr])); var b=el("tbody"); t.appendChild(b);
    L.forEach(function(z){ var iso=function(ms){return new Date(ms).toISOString().slice(0,16).replace("T"," ");};
      var td=el("td",{text:pct(z[3],2)}); if(z[3]<0) td.className="neg";
      b.appendChild(el("tr",null,[el("td",{text:z[0]}),el("td",{text:iso(z[1])}),el("td",{text:iso(z[2])}),td,el("td",{text:num(z[4])}),el("td",{text:z[5]})])); });
    var sc=el("div",{cls:"scroll"},[t]); d.appendChild(sc); tdiv.appendChild(d); }

  drawEq(); drawHm(); drawTable();
}


var CRIT=[["1_sharpe_and_ci","1. Sharpe > 0 a 90% CI průměru > 0"],["2_sharpe_gt_htf","2. Sharpe > B_HTF(H)"],["3_rnd_holm","3. B_RND p ≤ Holm"],
  ["4_mean_gt_nohtf","4. průměr > B_NOHTF"],["5_cost_x2","5. Sharpe > 0 při nákladech ×2"],["6_halves","6. Sharpe > 0 v obou podúsecích"],["7_assets_positive","7. průměr > 0 na ≥ 60 % aktiv"]];
function critText(k,c){
  if(k==="1_sharpe_and_ci") return num(c.sharpe)+" · "+bp(c.mean_trade_ci90[0])+" ["+bp(c.mean_trade_ci90[1])+", "+bp(c.mean_trade_ci90[2])+"]";
  if(k==="2_sharpe_gt_htf") return num(c.sharpe)+" vs "+num(c.htf);
  if(k==="3_rnd_holm") return "p "+num(c.p,3)+" vs "+num(c.threshold,4);
  if(k==="4_mean_gt_nohtf") return bp(c.mean)+" vs "+bp(c.nohtf);
  if(k==="5_cost_x2") return num(c.sharpe);
  if(k==="6_halves") return num(c.half1)+" / "+num(c.half2);
  if(k==="7_assets_positive") return c.positive+" z "+Object.keys(c.mean_trade).length+" (potřeba "+c.need+")";
  return ""; }
function renderHoldout(name){
  var root=$("stage-holdout"); root.textContent="";
  var B=D.books[name], O=B&&B.holdout;
  if(!O){ root.appendChild(el("div",{cls:"card empty",text:"Kniha "+name+" nemá výsledek holdoutu."})); return; }
  var C=O.candidates, np_=C.filter(function(c){return c.verdict==="paper_candidate";}).length;
  var bestN=Math.max.apply(null,C.map(function(c){return c.n_pass;}));
  root.appendChild(el("div",{cls:"card verdict"},[
    el("span",{cls:"badge "+(np_?"ok":"no"),text:np_?"✓ "+np_+" kandidát na paper":"✗ Zamítnuto"}),
    el("span",{cls:"note",text:"Holdout "+O.window[0]+" → "+O.window[1]+" otevřen jednou (metodika "+O.methodology_hash.slice(0,12)+"…, commit "+O.commit.slice(0,9)+"). "+
      (np_?"":"Žádný kandidát knihy nesplnil všech 7 kritérií §10 (nejvíc "+bestN+" ze 7). ")+"Verdikt pre-registrace: kandidát na paper jen při 7 ze 7."})]));
  var k=el("div",{cls:"kpis"});
  function kpi(v,l){ return el("div",{cls:"card kpi"},[el("div",{cls:"v",text:v}),el("div",{cls:"l",text:l})]); }
  C.forEach(function(c){ k.appendChild(kpi(num(c.stats.sharpe),c.id+" Sharpe na holdoutu ("+c.n_pass+" ze 7)")); });
  var hs=Object.keys(O.htf).map(function(h){return O.htf[h];});
  k.appendChild(kpi(num(Math.max.apply(null,hs)),"nejlepší B_HTF Sharpe na holdoutu"));
  k.appendChild(kpi(num(O.hold),"B_HOLD Sharpe na holdoutu"));
  root.appendChild(k);

  root.appendChild(el("h2",{text:"Kritéria holdoutu (§10)"}));
  var t=el("table"), hr=el("tr"); hr.appendChild(el("th",{text:"Kritérium"}));
  C.forEach(function(c){ hr.appendChild(el("th",{text:c.id+" · "+c.key+(c.layer?" + "+c.layer:"")})); });
  t.appendChild(el("thead",null,[hr])); var tb=el("tbody"); t.appendChild(tb);
  CRIT.forEach(function(ck){ var row=el("tr"); row.appendChild(el("td",{text:ck[1]}));
    C.forEach(function(c){ var x=c.criteria[ck[0]]; row.appendChild(el("td",null,[el("span",{cls:"badge "+(x.pass?"ok":"no"),text:(x.pass?"✓ ":"✗ ")}),critText(ck[0],x)])); });
    tb.appendChild(row); });
  var vr=el("tr"); vr.appendChild(el("td",{text:"Verdikt"}));
  C.forEach(function(c){ vr.appendChild(el("td",null,[el("span",{cls:"badge "+(c.verdict==="paper_candidate"?"ok":"no"),text:(c.verdict==="paper_candidate"?"✓ paper":"✗ zamítnuto")+" ("+c.n_pass+"/7)"})])); });
  tb.appendChild(vr);
  root.appendChild(el("div",{cls:"card"},[el("div",{cls:"scroll"},[t]),el("p",{cls:"note",text:"Holmova korekce přes všech "+Object.keys(D.books).reduce(function(n,b){return n+((D.books[b]&&D.books[b].holdout)?D.books[b].holdout.candidates.length:0);},0)+
    " kandidátů všech knih (α = 0,05). CI: týdenní blokový bootstrap průměrného čistého obchodu (2000, seed 0). B_HTF podle H na holdoutu: "+Object.keys(O.htf).map(function(h){return h+" "+num(O.htf[h]);}).join(" · ")+"."})]));

  root.appendChild(el("h2",{text:"Statistiky a robustnost kandidátů (popisně, §11)"}));
  var st=el("table"), sh=el("tr");
  ["Kandidát","Obchodů","Sharpe","Sharpe ×2","CAGR","Max. propad","Průměr","Win rate","DSR","Plnění o svíčku později","Hrubě","Sharpe po letech"].forEach(function(x){sh.appendChild(el("th",{text:x}));});
  st.appendChild(el("thead",null,[sh])); var sb=el("tbody"); st.appendChild(sb);
  C.forEach(function(c){ var s=c.stats, r=c.robust;
    var yrs=Object.keys(r.by_year).map(function(y){return y+" "+num(r.by_year[y]);}).join(" · ");
    sb.appendChild(el("tr",null,[c.id,String(s.trades),num(s.sharpe),num(s.sharpe_cost2),pct(s.cagr),pct(s.max_dd),bp(s.mean_trade),pct(s.win_rate,0),num(c.dsr,3),num(r.delay1_sharpe),num(r.gross_sharpe),yrs].map(function(x){return el("td",{text:x});}))); });
  var ex=C.map(function(c){ var r=c.robust; return c.id+": výstupy "+Object.keys(r.by_exit).filter(function(x){return r.by_exit[x]!=null;}).map(function(x){return x+" "+bp(r.by_exit[x]);}).join(", ")+
    "; tercily volatility "+r.by_vol_tercile.map(bp).join(" / ")+"; aktiva "+Object.keys(c.criteria["7_assets_positive"].mean_trade).map(function(a){return a.replace("USDT","")+" "+bp(c.criteria["7_assets_positive"].mean_trade[a]);}).join(", "); }).join(". ");
  root.appendChild(el("div",{cls:"card"},[el("div",{cls:"scroll"},[st]),el("p",{cls:"note",text:"DSR s N = "+C[0].n_registered+" pokusů registru knihy. "+ex+"."})]));

  if(O.series){
    root.appendChild(el("h2",{text:"Equity na holdoutu: kandidáti vs B_HTF vs B_HOLD"}));
    var card=el("div",{cls:"card"}); root.appendChild(card);
    var ch=el("div",{cls:"chart"}), lg=el("div",{cls:"legend"}); card.appendChild(ch); card.appendChild(lg);
    var cols=["--series-1","--series-4"], S=[];
    C.forEach(function(c,i){ S.push({name:c.id,v:O.series.series[c.id],c:cols[i]}); });
    Object.keys(O.series.series).filter(function(x){return x.indexOf("B_HTF_")===0;}).forEach(function(x){ S.push({name:x.replace("B_HTF_","B_HTF "),v:O.series.series[x],c:"--series-2"}); });
    S.push({name:"B_HOLD",v:O.series.series.B_HOLD,c:"--series-3"});
    equity(ch, lg, O.series.dates, S);
    card.appendChild(el("p",{cls:"note",text:"Logaritmická osa, denní čisté výnosy knihy (rovné riziko na obchod podle §6). B_HOLD = rovné váhy aktiv knihy po celý holdout."}));
  }

  root.appendChild(el("h2",{text:"Celá mřížka na holdoutu (popisně)"}));
  var hc=el("div",{cls:"card"}); root.appendChild(hc);
  var G=O.grid.map(function(z){ var p=z[0].split("_"); return {key:z[0],h:p[0],c:p[1],s:p[2],e:p[3],R:p[4]?parseFloat(p[4].slice(1)):null,trades:z[1],sharpe:z[2],mean_trade:z[3],rnd_p:z[4],nohtf:null,pass:false}; });
  var es=el("select"), schemes=[]; G.forEach(function(r){var s=sk(r); if(schemes.indexOf(s)<0) schemes.push(s);});
  schemes.sort(function(a,b){ var x=parseInt(a.slice(1)), y=parseInt(b.slice(1)); return x-y || (a<b?-1:a>b?1:0); });
  schemes.forEach(function(s){ es.appendChild(el("option",{value:s,text:s.replace(/^E\d+/,function(m){return m+" "+E[m];})})); });
  var cs=C.map(function(c){return c.key;});
  es.value=sk(G.filter(function(r){return r.key===cs[0];})[0]||G[0]);
  hc.appendChild(el("div",{cls:"controls"},[el("label",null,["Výstup ",es])]));
  var hm=el("div",{cls:"chart"}); hc.appendChild(hm);
  var n100=G.filter(function(r){return r.trades>=100;});
  var beatH=n100.filter(function(r){return r.sharpe>O.htf[r.h];}).length, beatHold=n100.filter(function(r){return r.sharpe>O.hold;}).length;
  hc.appendChild(el("p",{cls:"note",text:G.length+" konfigurací, 100 náhodných běhů B_RND. S ≥ 100 obchody: "+n100.length+"; Sharpe nad vlastním B_HTF(H) má "+beatH+", nad B_HOLD "+beatHold+
    ". Pořadová korelace Sharpe vývoj → holdout (Spearman, "+O.n_rank+" variant): "+num(O.rank_corr)+". Barvy jako na vývoji (±1,5). Mřížka slouží jen k popisu, verdikt nemění (§11)."}));
  function drawHm(){ heat(hm, G, es.value); } es.addEventListener("change", drawHm); drawHm();

  if(O.series){
    root.appendChild(el("h2",{text:"Obchody kandidátů na holdoutu"}));
    C.forEach(function(c){ var L=O.series.trades[c.id]||[];
      var d=el("details"); d.appendChild(el("summary",{text:c.id+" – "+L.length+" obchodů"}));
      var t=el("table"), hr=el("tr"); ["Aktivum","Vstup ("+B.tz+")","Výstup ("+B.tz+")","Čistě","R","Důvod výstupu"].forEach(function(x){hr.appendChild(el("th",{text:x}));});
      t.appendChild(el("thead",null,[hr])); var b=el("tbody"); t.appendChild(b);
      L.forEach(function(z){ var iso=function(ms){return new Date(ms).toISOString().slice(0,16).replace("T"," ");};
        var td=el("td",{text:pct(z[3],2)}); if(z[3]<0) td.className="neg";
        b.appendChild(el("tr",null,[el("td",{text:z[0]}),el("td",{text:iso(z[1])}),el("td",{text:iso(z[2])}),td,el("td",{text:num(z[4])}),el("td",{text:z[5]})])); });
      d.appendChild(el("div",{cls:"scroll"},[t])); root.appendChild(el("div",{cls:"card"},[d])); });
  }
}

// ---- equity line chart (log scale, one axis, crosshair tooltip, end labels)
function equity(box, legend, dates, S){
  box.textContent=""; legend.textContent="";
  var W=Math.max(box.clientWidth||900, 360), Hh=320, m={l:52,r:120,t:10,b:26};
  var all=[]; S.forEach(function(s){ all=all.concat(s.v); });
  var lo=Math.log(Math.min.apply(null,all)), hi=Math.log(Math.max.apply(null,all)); if(hi-lo<1e-6){hi+=.1;lo-=.1;}
  var pad=(hi-lo)*.05; lo-=pad; hi+=pad;
  var x=function(i){return m.l+(W-m.l-m.r)*i/(dates.length-1);}, y=function(v){return m.t+(Hh-m.t-m.b)*(1-(Math.log(v)-lo)/(hi-lo));};
  var svg=sv("svg",{width:W,height:Hh,viewBox:"0 0 "+W+" "+Hh,role:"img","aria-label":"Equity křivky"});
  var ticks=[0.25,0.5,0.75,1,1.5,2,3,4,6,8,12,16].filter(function(t){return Math.log(t)>=lo&&Math.log(t)<=hi;});
  ticks.forEach(function(t){ svg.appendChild(sv("line",{x1:m.l,x2:W-m.r,y1:y(t),y2:y(t),stroke:cv(t===1?"--axis":"--grid"),"stroke-width":1}));
    var tx=sv("text",{x:m.l-6,y:y(t)+4,"text-anchor":"end","font-size":11,fill:cv("--text-secondary")}); tx.textContent=String(t).replace(".",",")+"×"; svg.appendChild(tx); });
  var years={}; dates.forEach(function(d,i){ var yr=d.slice(0,4); if(!(yr in years)) years[yr]=i; });
  Object.keys(years).forEach(function(yr){ var tx=sv("text",{x:x(years[yr]),y:Hh-8,"font-size":11,fill:cv("--text-secondary")}); tx.textContent=yr; svg.appendChild(tx); });
  var ends=[];
  S.forEach(function(s){ var d=s.v.map(function(v,i){return (i?"L":"M")+x(i).toFixed(1)+","+y(v).toFixed(1);}).join("");
    svg.appendChild(sv("path",{d:d,fill:"none",stroke:cv(s.c),"stroke-width":2,"stroke-linejoin":"round"}));
    ends.push({y:y(s.v[s.v.length-1]),s:s}); });
  ends.sort(function(a,b){return a.y-b.y;}); for(var i=1;i<ends.length;i++) if(ends[i].y-ends[i-1].y<14) ends[i].y=ends[i-1].y+14;
  ends.forEach(function(e){ var tx=sv("text",{x:W-m.r+6,y:e.y+4,"font-size":11,fill:cv("--text-primary")}); tx.textContent=e.s.name.length>16?e.s.name.slice(0,16)+"…":e.s.name; svg.appendChild(tx); });
  var cross=sv("line",{y1:m.t,y2:Hh-m.b,stroke:cv("--axis"),"stroke-width":1,visibility:"hidden"}); svg.appendChild(cross);
  var hit=sv("rect",{x:m.l,y:m.t,width:W-m.l-m.r,height:Hh-m.t-m.b,fill:"transparent"}); svg.appendChild(hit);
  box.appendChild(svg);
  var tip=el("div",{cls:"tip"}); box.appendChild(tip);
  function move(ev){ var r=svg.getBoundingClientRect(), px=ev.clientX-r.left; var i=Math.round((px-m.l)/(W-m.l-m.r)*(dates.length-1)); i=Math.max(0,Math.min(dates.length-1,i));
    cross.setAttribute("x1",x(i)); cross.setAttribute("x2",x(i)); cross.setAttribute("visibility","visible");
    tip.textContent=""; tip.appendChild(el("div",{cls:"sub",text:dates[i]}));
    S.forEach(function(s){ var k=el("span",{cls:"key"}); k.style.background=cv(s.c); tip.appendChild(el("div",null,[k,el("b",{text:num(s.v[i],2).replace(",",",")+"×"})," ",s.name])); });
    tip.style.display="block"; var tx=x(i)+12; if(tx>W-200) tx=x(i)-200; tip.style.left=tx+"px"; tip.style.top="12px"; }
  hit.addEventListener("pointermove", move); hit.addEventListener("pointerleave", function(){ tip.style.display="none"; cross.setAttribute("visibility","hidden"); });
  S.forEach(function(s){ var k=el("span",{cls:"key"}); k.style.background=cv(s.c); legend.appendChild(el("span",null,[k,s.name+"  "+num(s.v[s.v.length-1],2)+"×"])); });
}

// ---- heatmap rows H×C, columns S, diverging color
function mix(a,b,t){ var pa=[1,3,5].map(function(i){return parseInt(a.substr(i,2),16);}), pb=[1,3,5].map(function(i){return parseInt(b.substr(i,2),16);});
  return "rgb("+pa.map(function(v,i){return Math.round(v+(pb[i]-v)*t);}).join(",")+")"; }
function lum(rgb){ var p=rgb.match(/\d+/g).map(Number).map(function(v){v/=255; return v<=.03928?v/12.92:Math.pow((v+.055)/1.055,2.4);}); return .2126*p[0]+.7152*p[1]+.0722*p[2]; }
function heat(box, V, scheme){
  box.textContent="";
  var t=el("table",{cls:"hm"}), hr=el("tr"); hr.appendChild(el("th",{text:"Režim H · protipohyb C"}));
  Object.keys(S).forEach(function(s){ hr.appendChild(el("th",{text:s+" "+S[s]})); }); t.appendChild(el("thead",null,[hr]));
  var b=el("tbody"); t.appendChild(b); var tip=el("div",{cls:"tip"});
  Object.keys(H).forEach(function(h){ Object.keys(C).forEach(function(c){ var row=el("tr"); row.appendChild(el("td",{text:h+" "+H[h]+" · "+c+" "+C[c]}));
    Object.keys(S).forEach(function(s){ var r=V.filter(function(q){ return q.h===h&&q.c===c&&q.s===s&&sk(q)===scheme; })[0];
      var v=r?r.sharpe:NaN, tt=Math.max(-1,Math.min(1,v/1.5)); var col=tt<0?mix(cv("--mid"),cv("--neg"),-tt):mix(cv("--mid"),cv("--pos"),tt);
      var dv=el("div",{text:num(v),tabindex:"0"}); dv.style.background=col; dv.style.color=lum(col)<.25?"#ffffff":cv("--text-primary");
      if(r&&r.pass) dv.textContent+=" ✓";
      function show(ev){ tip.textContent=""; tip.appendChild(el("div",null,[el("b",{text:"Sharpe "+num(v)})," ",r.key]));
        tip.appendChild(el("div",{text:r.trades+" obchodů · průměr "+bp(r.mean_trade)+" · B_RND p "+num(r.rnd_p,3)+" · B_NOHTF "+bp(r.nohtf)}));
        tip.style.display="block"; var bb=box.getBoundingClientRect(), cb=dv.getBoundingClientRect(); tip.style.left=Math.min(cb.left-bb.left, bb.width-330)+"px"; tip.style.top=(cb.bottom-bb.top+4)+"px"; }
      dv.addEventListener("pointerenter", show); dv.addEventListener("focus", show);
      dv.addEventListener("pointerleave", function(){tip.style.display="none";}); dv.addEventListener("blur", function(){tip.style.display="none";});
      row.appendChild(el("td",null,[dv])); }); b.appendChild(row); }); });
  box.appendChild(t); box.appendChild(tip);
}

sel.value = Object.keys(D.books).filter(function(k){return D.books[k];})[0] || "CRYPTO";
render(sel.value); renderHoldout(sel.value);
window.addEventListener("resize", function(){ clearTimeout(window.__r); window.__r=setTimeout(function(){ render(sel.value); renderHoldout(sel.value); }, 200); });
})();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
