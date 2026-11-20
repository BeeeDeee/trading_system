# Pullback scanner (nástroj, ne výzkum)

Denní přehled „pullback v uptrendu“ pro ruční rozhodování. **Neregistruje pokusy, nemění pravidla žádného výzkumu a
nic netvrdí o edge.** Vznikl 2026-11-20 jako varianta 2 z diskuse o systému „kupuj dip, drž týdny“: výzkumy 1, 5–7, 11,
13, 14 a 21 ukázaly, že nákup dipů na jednotlivých akciích a kryptu po nákladech nepřekonává držení; jediné pravidlo,
které prošlo, je RSI(2) na indexových ETF (výzkum 19 H2, forward ve výzkumu 20).

## Co ukazuje

| Vrstva | Aktiva | Pravidlo | Důvěra |
|---|---|---|---|
| **A – F2** | 13 indexových/sektorových ETF výzkumu 20 | RSI(2) < 10 nad SMA200, max. 4 pozice, výstup nad SMA5 nebo po 10 dnech | prošlo backtestem (post hoc), běží forward |
| **A – F1** | 16 ETF výzkumu 20 | Donchian ensemble 50–250, inverzní volatilita | prošlo backtestem (post hoc), běží forward |
| **B – watchlist** | `config/scanner_watchlist.toml` (akcie z Yahoo, krypto z Binance spot) | stejné pravidlo jako F2, bez limitu pozic | **bez edge**: akcie výzkum 21 (Sharpe 0,38 vs SPY 0,53), krypto výzkum 14 |

Vrstva A volá jen pro čtení zmrazený kód výzkumů 19 a 20 (`qlab.research20.forward.build_panel`, `run_f2`,
`etf_trend`), takže ukazuje přesně stav paper knihy forward testu: otevřené pozice, dnešní vstupy a výstupy, cílové
váhy F1. **Výkonnost forward testu se tu záměrně neukazuje** (rozhodnutí patří `scripts/r20_forward.py final`).
Paper test plní na close; ručně je realistické plnění na open dalšího dne (varianta r1 ve výzkumu 19 prošla).

Kontext režimu: SPY vs SMA200, BTC vs SMA200 a 30denní výnos BTC (pod −20 % škodí téměř všem krypto variantám, výzkum 17).

## Signální log = levný forward test watchlistu

Každý nový vstup/výstup (A i B) se zapíše do `runs/scanner/signals.jsonl` (datum, aktivum, close, RSI(2), vzdálenost
od SMA200). Po ~6–12 měsících jde z logu spočítat, jestli vrstva B na čistých datech dělá něco jiného, než říkaly
backtesty. Takový výpočet by byl nový výzkum s pre-registrací, ne ladění scanneru.

## Provoz

```bash
uv run python scripts/scan_daily.py --no-alert     # ruční běh (výstup runs/scanner/<datum>.json, site/index.html)
scripts/scan_daily.sh                              # cron, denně 00:20 UTC (po stažení výzkumu 20 ve 23:15 UTC a po uzavření UTC svíčky)
uv run pytest tests/test_scanner.py
```

- Volitelné `~/.config/scanner/env`: `NTFY_TOPIC=…` (push při novém signálu), `SCANNER_SITE=/srv/scanner/site`.
- Web: `/home/kapo/ccode/portal/install_scan.sh` (sudo) vytvoří `/srv/scanner/site`, přidá `/scan/` do Caddy a záložku
  „Scanner“ do portálu na https://denking.dev, a zkopíruje ntfy téma z crypto bota.
- Neukončená data: dnešní Yahoo svíčka se bere až po 16:15 New York, krypto jen uzavřené denní svíčky UTC.
- Chybějící den v datech výzkumu 20 → vrstva A ukazuje poslední kompletní den a po 4 dnech varování.

## Co tu záměrně není

Žádné fundamenty (výzkum 11: nepřidaly nic proti cenám; Sharadar skončil), žádná LLM vrstva nad zprávami (výzkum 21,
verdikt a), žádné skóre „důvěry“ – kalibrované skóre by potřebovalo ověřený edge, který na akciích a kryptu není.
