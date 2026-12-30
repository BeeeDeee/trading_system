"""Research 27 part B: static dashboard page of the P3 paper test (portal tab "Paper P3", route /paper/).

    uv run python scripts/r27_report.py [--out /srv/paper27/site]

Descriptive only (PAPER.md §6: reports never stop, extend or change the test; decisions come from
`r27_paper.py final`). Fetches the crypto archives only when a new complete month is due. Writes index.html
(self-contained, no external scripts) and status.json (portal warning banner).
"""

import argparse
import html
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from qlab.research17.forward import rule_hash
from qlab.research26 import combine as CB, evaluate as E26
from qlab.research27 import paper as P

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="runs/r27/site")
ap.add_argument("--no-fetch", action="store_true")
a = ap.parse_args()
now = datetime.now(timezone.utc)
alerts: list[str] = []

lock = json.loads(P.LOCK.read_text())
if lock["rule_hash"] != rule_hash(lock["files"]):
    alerts.append("zamčené soubory se změnily od zámku (paper_lock.json)")

# ---------------------------------------------------------------------------------------------- data
due = P.last_complete_month(now.date())
man_f = P.RAW / "manifest.json"
man = json.loads(man_f.read_text()) if man_f.exists() else {"last_month": "", "errors": []}
if not a.no_fetch and (man["last_month"] < due or man["errors"]):
    try:
        man = P.fetch(due, workers=8)
    except Exception as e:  # noqa: BLE001 - reported on the page and in the banner
        alerts.append(f"stažení krypto archivů selhalo: {type(e).__name__}: {str(e)[:150]}")
if man["errors"]:
    alerts.append(f"krypto archivy: {len(man['errors'])} chyb stažení, panel se nestaví z neúplných dat")
    inp = None
else:
    inp = P.load_inputs(P.month_end(man["last_month"]))

t0 = np.datetime64(P.T0, "D")
looks = P.look_dates(np.busday_offset(t0, np.arange(800), roll="forward"))  # nominal calendar, display only
decisions = {int(f.stem.split("_")[-1]): json.loads(f.read_text()) for f in sorted(P.RESULTS.glob("paper_decision_*.json"))}

etf_ok = inp is not None and inp.us_dates[-1] >= t0
cry_ok = inp is not None and inp.c_dates[-1] >= t0
if inp is not None:
    lag = int(np.busday_count(inp.us_dates[-1], np.datetime64(now.date(), "D")))
    if lag > 5:
        alerts.append(f"ETF data stojí od {inp.us_dates[-1]} ({lag} prac. dnů; cron výzkumu 20 r20_download.sh)")
    c_need = np.datetime64(P.month_end(due), "D")
    if inp.c_dates[-1] < c_need:
        alerts.append(f"krypto data jen do {inp.c_dates[-1]}, mají být do {c_need}")

series, kpi, streams_tab, corr = {}, None, [], None


def cum(x):
    return (np.cumprod(1.0 + np.asarray(x, float)) - 1.0) * 100


if etf_ok:
    s_e = [P.tf_e(inp, P.T0), P.mr_e(inp, P.T0)]
    if cry_ok:
        s_e.append(P.tf_c(inp, P.T0))
    for s in s_e:
        series[s.name] = {"d": [str(d) for d in s.dates], "v": cum(s.excess).round(4).tolist()}
    if cry_ok and P.us_end(inp) > int(np.searchsorted(inp.us_dates, t0)):
        m = P.metrics(inp)
        x, X, cash, dates = P.p3(inp, P.T0, P.T0, P.T0)
        a0 = int(np.searchsorted(inp.us_dates, t0))
        b0 = a0 + len(x)
        tr = lambda tk: ((1 + np.asarray(inp.pe.ret_co[a0:b0, inp.tick.index(tk)])) *  # noqa: E731
                         (1 + np.asarray(inp.pe.ret_oc[a0:b0, inp.tick.index(tk)])) - 1) - cash
        x6, _ = CB.mix(np.column_stack([tr("SPY"), tr("IEF")]), cash, dates, CB.static([0.6, 0.4]))
        k = x.std(ddof=1) / x6.std(ddof=1) if len(x) > 2 and x6.std() > 0 else 1.0
        x6m = k * x6 - max(k - 1, 0) * CB.SPREAD / P.ANN
        ds = [str(d) for d in dates]
        series["P3"] = {"d": ds, "v": cum(x).round(4).tolist()}
        series["60/40 (stejná vol.)"] = {"d": ds, "v": cum(x6m).round(4).tolist()}
        dd = float(-E26.maxdd(x, cash)) if len(x) > 1 else 0.0
        kpi = {"n": len(x), "asof": ds[-1], "sh": m.get("sharpe_x1"), "lo": m.get("lo90"), "hi": m.get("up90"),
               "sh15": m.get("sharpe_x1.5"), "p": m.get("p"), "ex": float(np.prod(1 + x) - 1), "dd": abs(dd),
               "corr": (m.get("corr") or {}).get("mean"), "bm": m.get("benchmarks") or {}}
        streams_tab = [(n, v["sharpe"], v["total_excess"], v["maxdd"]) for n, v in (m.get("streams") or {}).items()]
        if m.get("alarm_drawdown"):
            alerts.append(f"propad P3 {abs(dd):.1%} > 6,7 % (2× historie) – jen upozornění, test běží dál")

# ---------------------------------------------------------------------------------------------- page
f2 = lambda v: "–" if v is None or not np.isfinite(v) else f"{v:.2f}".replace(".", ",").replace("-", "−")  # noqa: E731
pc = lambda v, d=1: "–" if v is None or not np.isfinite(v) else f"{100 * v:.{d}f} %".replace(".", ",").replace("-", "−")  # noqa: E731
esc = html.escape
STATE = {"malo_dat": "málo dat", "zamitnuto": "zamítnuto", "potvrzeno": "potvrzeno", "nepotvrzeno": "nepotvrzeno",
         "konzistentni_nepotvrzeno": "konzistentní, nepotvrzeno", "neprukazne": "neprůkazné"}

if not etf_ok:
    state_line = f"Test startuje <b>{P.T0}</b>. První ETF den se objeví po close {P.T0}; krypto data za leden vyjdou " \
                 f"začátkem února, teprve pak se počítá kombinace P3."
elif not cry_ok or kpi is None:
    state_line = (f"ETF proudy běží od {P.T0} (data do {inp.us_dates[-1]}). Kombinace P3 čeká na první úplný krypto "
                  f"měsíc (měsíční archivy Binance vycházejí ~7 dní po konci měsíce; teď do {inp.c_dates[-1]}).")
else:
    state_line = (f"P3 vyhodnocená do <b>{kpi['asof']}</b> ({kpi['n']} US obchodních dnů od {P.T0}). ETF data do "
                  f"{inp.us_dates[-1]}, krypto do {inp.c_dates[-1]} (měsíčně).")

kp = ""
if kpi:
    items = [(f2(kpi["sh"]), "Sharpe ×1 (anualizovaný)"), (f"[{f2(kpi['lo'])}; {f2(kpi['hi'])}]", "90% interval (bootstrap)"),
             (f2(kpi["sh15"]), "Sharpe při nákladech ×1,5"), (pc(kpi["ex"], 2), "přebytek nad T-billem celkem"),
             (pc(kpi["dd"]), "max. propad"), (f2(kpi["corr"]), "průměrná korelace proudů")]
    kp = '<div class="kpis">' + "".join(f'<div class="card kpi"><div class="v">{v}</div><div class="l">{esc(l)}</div></div>'
                                        for v, l in items) + "</div>"
    if kpi["n"] < P.MIN_DAYS:
        kp += f'<p class="note">Jen {kpi["n"]} dní: čísla jsou šum. Rozhodnutí potřebuje aspoň {P.MIN_DAYS} dní; interval je zatím velmi široký.</p>'

rows = []
for i, ld in enumerate(looks, 1):
    d = decisions.get(i)
    st = STATE.get(d["state"], d["state"]) if d else "čeká"
    rows.append(f"<tr><td>{i}. rozhodnutí ({P.LOOKS_MONTHS[i - 1]} měs.)</td><td>{ld or '–'}</td><td>{esc(st)}</td>"
                f"<td>{f2(d['sharpe_x1']) if d else ''}</td><td>{format(d['p'], '.4f') if d else ''}</td></tr>")
dec_html = ('<table><thead><tr><th>Rozhodnutí</th><th>Den (nominálně)</th><th>Stav</th><th>Sharpe ×1</th><th>p</th>'
            '</tr></thead><tbody>' + "".join(rows) + "</tbody></table>")

st_html = ""
if streams_tab:
    st_html = ('<table><thead><tr><th>Proud</th><th>Sharpe</th><th>Přebytek</th><th>Max. propad</th></tr></thead><tbody>' +
               "".join(f"<tr><td>{n}</td><td>{f2(s)}</td><td>{pc(e, 2)}</td><td>{pc(dd)}</td></tr>" for n, s, e, dd in streams_tab)
               + "</tbody></table>")
    bm = kpi["bm"]
    st_html += ('<h3>Srovnání (Sharpe přebytku, stejné dny)</h3><table><tbody>' +
                "".join(f"<tr><td>{esc(k)}</td><td>{f2(v)}</td></tr>" for k, v in bm.items()) + "</tbody></table>")

alert_html = "".join(f'<div class="card" style="border-color:var(--critical)"><span class="badge no">⚠</span> {esc(m)}</div>'
                     for m in alerts)
data_js = json.dumps(series, ensure_ascii=False)

page = f"""<!DOCTYPE html>
<html lang="cs">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Výzkum 27 – paper P3</title>
<style>
.viz-root{{color-scheme:light;--surface-1:#ffffff;--page:#f9f9f9;--text-primary:#191919;--text-secondary:#666666;
 --grid:#e7e7e7;--axis:#c2c2c2;--border:rgba(11,11,11,.10);--series-1:#257de0;--series-2:#f47230;--series-3:#00b894;--series-4:#f2a600;
 --good-text:#006c10;--critical:#dc3c3d;--wash:rgba(37,125,224,.08)}}
@media (prefers-color-scheme:dark){{:root:where(:not([data-theme="light"])) .viz-root{{color-scheme:dark;--surface-1:#191919;
 --page:#0b0b0b;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);
 --series-1:#338ced;--series-2:#e76624;--series-3:#00a888;--series-4:#d28e05;--good-text:#53c556;--wash:rgba(51,140,237,.14)}}}}
*{{box-sizing:border-box}}
body{{margin:0;font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}}
.viz-root{{background:var(--page);color:var(--text-primary);min-height:100vh;padding:16px 20px 40px}}
h1{{font-size:20px;margin:0 0 2px}}h2{{font-size:16px;margin:28px 0 8px}}h3{{font-size:14px;margin:16px 0 6px}}
.sub{{color:var(--text-secondary);font-size:13px}}
.card{{background:var(--surface-1);border:1px solid var(--border);border-radius:8px;padding:14px 16px;margin:10px 0}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px}}
.kpi .v{{font-size:24px;font-weight:600;font-variant-numeric:tabular-nums}}.kpi .l{{color:var(--text-secondary);font-size:12px}}
.badge{{font-weight:600}}.badge.no{{color:var(--critical)}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
th,td{{padding:4px 8px;text-align:right;border-bottom:1px solid var(--grid);white-space:nowrap}}
th{{color:var(--text-secondary);font-weight:600;font-size:12px}}
td:first-child,th:first-child{{text-align:left}}
tr:hover td{{background:var(--wash)}}
.chart{{position:relative}}
.tip{{position:absolute;pointer-events:none;background:var(--surface-1);border:1px solid var(--border);border-radius:6px;
 padding:6px 8px;font-size:12px;box-shadow:0 2px 8px rgba(0,0,0,.12);display:none;z-index:5;white-space:nowrap}}
.key{{display:inline-block;width:14px;height:2px;vertical-align:middle;margin-right:6px}}
.legend{{display:flex;gap:16px;flex-wrap:wrap;color:var(--text-secondary);font-size:12px;margin:4px 0}}
.note{{color:var(--text-secondary);font-size:12.5px;max-width:980px}}
.empty{{color:var(--text-secondary);padding:24px 0}}
details summary{{cursor:pointer;color:var(--text-secondary)}}
.scroll{{max-height:360px;overflow:auto}}
</style>
</head>
<body>
<div class="viz-root">
<nav style="display:flex;gap:16px;margin:0 0 12px"><b style="border-bottom:2px solid var(--series-1)">Průběh testu</b><a href="backtest.html" style="color:var(--series-1)">O strategii a backtest</a></nav>
<h1>Výzkum 27 B – paper test P3</h1>
<div class="sub">P3 = ETF trend (TF_E) + RSI(2) na ETF (MR_E) + krypto trend (TF_C), rovné váhy 1/3, měsíční přepočet, bez páky.
Start <b>{P.T0}</b>. Pravidla zamčená ({lock['rule_hash'][:12]}…), pre-registrace <code>docs/research27/PAPER.md</code>.
Aktualizováno {now:%Y-%m-%d %H:%M} UTC.</div>
{alert_html}
<div class="card">{state_line}</div>
<p class="note"><b>Jen popisně.</b> Stránka nic nerozhoduje ani nemění; o testu rozhodují jen tři předem dané termíny (tabulka níže,
<code>r27_paper.py final</code>). Kombinace byla vybraná post hoc (část A, holdout 1,23); realistické očekávání je Sharpe ≈ 0,6
a statistické potvrzení je i po 36 měsících nepravděpodobné.</p>
{kp}
<h2>Kumulativní přebytek nad T-billem od startu</h2>
<div class="card"><div id="leg1" class="legend"></div><div class="chart" id="c1"></div>
<details><summary>Tabulka hodnot</summary><div class="scroll" id="t1"></div></details></div>
<h2>Proudy zvlášť</h2>
<div class="card"><div id="leg2" class="legend"></div><div class="chart" id="c2"></div>{st_html}</div>
<h2>Rozhodnutí</h2>
<div class="card">{dec_html}
<p class="note">Zamítnuto: horní mez 90% intervalu Sharpe ≤ 0 (nebo bodový Sharpe ≤ 0 při 3. rozhodnutí). Potvrzeno: p &lt; 0,0167
a Sharpe &gt; 0 i při nákladech ×1,5. Minimum {P.MIN_DAYS} US obchodních dnů. Rozhoduje se, až data dosáhnou dne rozhodnutí
(krypto ~ týden po konci měsíce).</p></div>
</div>
<script>
const DATA = {data_js};
const css = n => getComputedStyle(document.querySelector('.viz-root')).getPropertyValue(n).trim();
function fmt(v){{ return (v>=0?'+':'−') + Math.abs(v).toFixed(2).replace('.', ',') + ' %'; }}
function chart(el, legEl, names, colors, tableEl){{
  const box = document.getElementById(el), leg = document.getElementById(legEl);
  const S = names.filter(n => DATA[n] && DATA[n].d.length);
  if (!S.length) {{ box.innerHTML = '<div class="empty">Zatím žádná data od startu.</div>'; return; }}
  leg.innerHTML = S.length > 1 ? S.map((n,i) => `<span><span class="key" style="background:${{css(colors[names.indexOf(n)])}}"></span>${{n}}</span>`).join('') : '';
  const all = [...new Set(S.flatMap(n => DATA[n].d))].sort();
  const W = box.clientWidth || 900, H = 300, m = {{l:52, r:200, t:12, b:28}};
  const vals = S.flatMap(n => DATA[n].v).concat([0]);
  let lo = Math.min(...vals), hi = Math.max(...vals); if (hi - lo < 0.5) {{ hi += 0.25; lo -= 0.25; }}
  const X = d => m.l + (all.length < 2 ? 0 : all.indexOf(d) / (all.length - 1)) * (W - m.l - m.r);
  const Y = v => m.t + (hi - v) / (hi - lo) * (H - m.t - m.b);
  const step = (hi - lo) / 4;
  let g = '';
  for (let i = 0; i <= 4; i++) {{ const v = lo + i * step, y = Y(v);
    g += `<line x1="${{m.l}}" x2="${{W - m.r}}" y1="${{y}}" y2="${{y}}" stroke="${{css('--grid')}}"/>` +
         `<text x="${{m.l - 6}}" y="${{y + 4}}" text-anchor="end" font-size="11" fill="${{css('--text-secondary')}}">${{v.toFixed(1).replace('.', ',')}} %</text>`; }}
  g += `<line x1="${{m.l}}" x2="${{W - m.r}}" y1="${{Y(0)}}" y2="${{Y(0)}}" stroke="${{css('--axis')}}"/>`;
  [0, Math.floor((all.length - 1) / 2), all.length - 1].forEach(i => {{ if (all[i]) g += `<text x="${{X(all[i])}}" y="${{H - 8}}" text-anchor="middle" font-size="11" fill="${{css('--text-secondary')}}">${{all[i]}}</text>`; }});
  const ends = [];
  S.forEach(n => {{ const c = css(colors[names.indexOf(n)]), s = DATA[n];
    const pts = s.d.map((d, i) => `${{X(d).toFixed(1)}},${{Y(s.v[i]).toFixed(1)}}`).join(' ');
    g += s.d.length > 1 ? `<polyline fill="none" stroke="${{c}}" stroke-width="2" stroke-linejoin="round" points="${{pts}}"/>`
                        : `<circle cx="${{X(s.d[0])}}" cy="${{Y(s.v[0])}}" r="4" fill="${{c}}"/>`;
    ends.push({{n, y: Y(s.v[s.v.length - 1]), x: X(s.d[s.d.length - 1]), v: s.v[s.v.length - 1]}}); }});
  ends.sort((a, b) => a.y - b.y); for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i-1].y < 14) ends[i].y = ends[i-1].y + 14;
  ends.forEach(e => g += `<text x="${{e.x + 6}}" y="${{e.y + 4}}" font-size="11" fill="${{css('--text-primary')}}">${{e.n}} ${{fmt(e.v)}}</text>`);
  box.innerHTML = `<svg width="${{W}}" height="${{H}}" role="img" aria-label="Kumulativní přebytek">${{g}}<line id="${{el}}x" y1="${{m.t}}" y2="${{H - m.b}}" stroke="${{css('--axis')}}" visibility="hidden"/><rect x="${{m.l}}" y="0" width="${{W - m.l - m.r}}" height="${{H}}" fill="transparent"/></svg><div class="tip"></div>`;
  const svg = box.querySelector('svg'), tip = box.querySelector('.tip'), cx = document.getElementById(el + 'x');
  svg.addEventListener('mousemove', ev => {{ const r = svg.getBoundingClientRect(), px = ev.clientX - r.left;
    const i = Math.max(0, Math.min(all.length - 1, Math.round((px - m.l) / (W - m.l - m.r) * (all.length - 1)))), d = all[i];
    cx.setAttribute('x1', X(d)); cx.setAttribute('x2', X(d)); cx.setAttribute('visibility', 'visible');
    tip.innerHTML = `<div>${{d}}</div>` + S.map(n => {{ const k = DATA[n].d.indexOf(d); return k < 0 ? '' :
      `<div><span class="key" style="background:${{css(colors[names.indexOf(n)])}}"></span>${{n}}: <b>${{fmt(DATA[n].v[k])}}</b></div>`; }}).join('');
    tip.style.display = 'block'; tip.style.left = Math.min(px + 14, W - 200) + 'px'; tip.style.top = '10px'; }});
  svg.addEventListener('mouseleave', () => {{ tip.style.display = 'none'; cx.setAttribute('visibility', 'hidden'); }});
  if (tableEl) document.getElementById(tableEl).innerHTML = '<table><thead><tr><th>Den</th>' + S.map(n => `<th>${{n}}</th>`).join('') +
    '</tr></thead><tbody>' + all.slice().reverse().map(d => '<tr><td>' + d + '</td>' + S.map(n => {{ const k = DATA[n].d.indexOf(d);
    return '<td>' + (k < 0 ? '' : fmt(DATA[n].v[k])) + '</td>'; }}).join('') + '</tr>').join('') + '</tbody></table>';
}}
function draw(){{
  chart('c1', 'leg1', ['P3', '60/40 (stejná vol.)'], ['--series-1', '--series-2'], 't1');
  chart('c2', 'leg2', ['TF_E', 'MR_E', 'TF_C'], ['--series-1', '--series-2', '--series-3'], null);
}}
draw(); let rt; addEventListener('resize', () => {{ clearTimeout(rt); rt = setTimeout(draw, 150); }});
</script>
</body>
</html>
"""

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
(out / ".index.html.tmp").write_text(page)
(out / ".index.html.tmp").replace(out / "index.html")
status = {"title": "Paper P3 (výzkum 27)", "last_run": now.isoformat(), "stale_days": 3, "alerts": alerts}
(out / "status.json").write_text(json.dumps(status, ensure_ascii=False, indent=1))
print(f"{out}/index.html  alerts: {len(alerts)}")
for m_ in alerts:
    print(" -", m_)
sys.exit(0)
