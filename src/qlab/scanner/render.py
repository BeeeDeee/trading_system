"""Static HTML page of a scan (no JavaScript; works under the portal CSP)."""

from html import escape

CSS = """
:root{--bg:#fbfbfa;--fg:#1d1d1b;--mut:#6b6b66;--line:#e3e2de;--card:#fff;--ok:#1f7a4d;--bad:#b3412e;--warn:#9a6a00;--acc:#2f5fb3;--chip:#eef1f6}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#161615;--fg:#e8e6e1;--mut:#9a988f;--line:#2e2d2a;--card:#1e1e1c;--ok:#5cc28f;--bad:#e7806c;--warn:#d9a640;--acc:#86a9ec;--chip:#262a31}}
:root[data-theme="dark"]{--bg:#161615;--fg:#e8e6e1;--mut:#9a988f;--line:#2e2d2a;--card:#1e1e1c;--ok:#5cc28f;--bad:#e7806c;--warn:#d9a640;--acc:#86a9ec;--chip:#262a31}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1100px;margin:0 auto;padding:20px 16px 48px}h1{font-size:20px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 8px}
.mut{color:var(--mut)}.ok{color:var(--ok)}.bad{color:var(--bad)}.warn{color:var(--warn)}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px;margin:8px 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:8px}.tile b{display:block;font-size:18px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}
th{font-weight:600;color:var(--mut);font-size:12px}.chip{display:inline-block;padding:1px 7px;border-radius:9px;background:var(--chip);font-size:12px}
.tag{font-size:11px;text-transform:uppercase;letter-spacing:.04em;padding:2px 6px;border-radius:4px;border:1px solid currentColor}
"""


def pct(x, d=1):
    return "–" if x is None else f"{x * 100:+.{d}f} %"


def num(x, d=1):
    return "–" if x is None else f"{x:.{d}f}"


def _table(head: list[str], rows: list[list[str]]) -> str:
    h = "".join(f"<th>{escape(x)}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) or \
        f'<tr><td colspan="{len(head)}" class="mut">nic</td></tr>'
    return f'<div class="scroll"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def _event(s: dict) -> str:
    if s.get("error"):
        return '<span class="bad">chyba dat</span>'
    if s["event"] == "entry":
        return '<span class="chip ok">nový signál</span>'
    if s["event"] == "exit":
        return '<span class="chip">výstup dnes</span>'
    if s["position"]:
        return f'v signálu {s["position"]["bars"]} d'
    return ""


def _f2_signal(x: dict, a: dict) -> str:
    held = {p["ticker"] for p in a["f2_open"]}
    if x["ticker"] in held:
        return "drží se"
    if not (x["rsi2"] < 10 and x["dist_sma200"] > 0):
        return ""
    full = a["f2_slots"]["used"] >= a["f2_slots"]["max"]
    return '<span class="mut">ano, ale plno (4/4)</span>' if full else "<b>ano</b>"


def _watch_rows(items: list[dict]) -> list[list[str]]:
    rows = []
    for s in items:
        if s.get("error"):
            rows.append([escape(s["asset"]), *(["–"] * 8), _event(s)])
            continue
        trend = '<span class="ok">nad</span>' if s["uptrend"] else '<span class="bad">pod</span>'
        rsi = num(s["rsi2"])
        if s["rsi2"] is not None and s["rsi2"] < 10:
            rsi = f"<b>{rsi}</b>"
        rows.append([escape(s["asset"]), num(s["P_close"], 2), trend, pct(s["dist_sma200"]), rsi, num(s["rsi14"], 0),
                     pct(s["ret5"]), num(s["dd20_vol"]), pct(s["mom12_1"], 0), _event(s)])
    return rows


def page(scan: dict) -> str:
    a, reg, w = scan.get("tier_a"), scan["regime"], scan["watchlist"]
    parts = [f"<h1>Pullback scanner</h1><div class='mut'>Běh {escape(scan['run_at'])} · nástroj pro rozhodování, "
             "ne strategie s ověřeným edge · pravidla: docs/scanner/README.md</div>"]
    if scan["alerts"]:
        parts.append("<div class='card warn'>" + "<br>".join(escape(x) for x in scan["alerts"]) + "</div>")

    tiles = []
    if a:
        tiles.append(f"<div class='card tile'><span class='mut'>SPY vs SMA200</span><b class='{'ok' if a['spy_above_sma200'] else 'bad'}'>"
                     f"{pct(a['spy_dist_sma200'])}</b><span class='mut'>k {escape(a['asof'])}</span></div>")
    if reg.get("btc"):
        b = reg["btc"]
        cls = "ok" if b["uptrend"] else "bad"
        tiles.append(f"<div class='card tile'><span class='mut'>BTC vs SMA200</span><b class='{cls}'>{pct(b['dist_sma200'])}</b>"
                     f"<span class='mut'>30 d: {pct(b['ret30'])}{' · pozor, pod −20 %' if b['ret30'] is not None and b['ret30'] < -0.2 else ''}</span></div>")
    if a:
        tiles.append(f"<div class='card tile'><span class='mut'>F2 pozice</span><b>{a['f2_slots']['used']} / {a['f2_slots']['max']}</b>"
                     f"<span class='mut'>F1 investováno {a['f1_invested'] * 100:.0f} %</span></div>")
    parts.append("<div class='tiles'>" + "".join(tiles) + "</div>")

    parts.append("<h2>A · ETF pravidla z forward testu (výzkum 20) <span class='tag ok'>prošlo backtestem, běží forward</span></h2>")
    if not a:
        parts.append(f"<div class='card bad'>Panel výzkumu 20 se nepodařilo sestavit: {escape(scan.get('tier_a_error', ''))}</div>")
    else:
        parts.append("<div class='mut'>F2 = RSI(2) &lt; 10 nad SMA200 na 13 indexových/sektorových ETF, max. 4 pozice, výstup "
                     "nad SMA5 nebo po 10 dnech. Paper test plní na close; ručně realisticky na open dalšího dne "
                     "(varianta r1, ve výzkumu 19 odolná).</div>")
        ent, ext = a["f2_entered_today"], a["f2_exited_today"]
        parts.append(f"<div class='card'><b>Dnes ({escape(a['asof'])}):</b> vstupy {escape(', '.join(ent) or '–')} · "
                     f"výstupy {escape(', '.join(ext) or '–')}</div>")
        parts.append(_table(["Otevřené F2", "Od", "Dní", "RSI(2)", "vs SMA200", "Nad SMA5 (výstup)"],
                            [[escape(x["ticker"]), escape(x["entry_date"]), str(x["bars"]), num(x["rsi2"]),
                              pct(x["dist_sma200"]), "ano" if x["above_sma5"] else "ne"] for x in a["f2_open"]]))
        parts.append(_table(["ETF (F2 koš)", "RSI(2)", "vs SMA200", "Signál"],
                            [[escape(x["ticker"]), num(x["rsi2"]), pct(x["dist_sma200"]),
                              _f2_signal(x, a)] for x in a["rsi_universe"]]))
        parts.append("<h2>F1 · ETF trend (Donchian 50–250, inverzní volatilita)</h2>")
        parts.append(_table(["ETF", "Ensemble", "Cílová váha", "Změna"],
                            [[escape(x["ticker"]), num(x["ensemble"], 2), f"{x['weight'] * 100:.1f} %",
                              pct(x["weight"] - x["weight_prev"]) if abs(x["weight"] - x["weight_prev"]) > 0.0005 else ""]
                             for x in a["f1"]]))

    head = ["Aktivum", "Close", "SMA200", "vs SMA200", "RSI(2)", "RSI(14)", "5 d", "Pokles/σ", "Mom 12-1", "Pravidlo"]
    parts.append("<h2>B · Watchlist <span class='tag warn'>bez ověřeného edge</span></h2><div class='mut'>Stejné pravidlo jako F2, "
                 "ale na aktivech, kde ve výzkumech neprošlo (akcie: výzkum 21 pod SPY; krypto: výzkum 14 – edge je v trendu, ne v "
                 "dipu). Bez limitu pozic. Signály se logují pro pozdější forward vyhodnocení. Pokles/σ = pokles od 20denního "
                 "maxima v jednotkách denní volatility.</div>")
    parts.append("<h2 style='font-size:14px'>Akcie</h2>" + _table(head, _watch_rows(w["stocks"])))
    parts.append("<h2 style='font-size:14px'>Krypto (denní svíčky UTC)</h2>" + _table(head, _watch_rows(w["crypto"])))
    return ("<!doctype html><html lang='cs'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>Pullback scanner</title><style>{CSS}</style></head><body><main>{''.join(parts)}</main></body></html>")
