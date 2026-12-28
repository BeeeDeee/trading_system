# LEAD – plán měření skluzu (verze 0.1, 2026-10-31)

Cíl: zjistit, kolik by stálo **skutečné plnění** pravidla LEAD (R17 primární, R18 H1/H2) a zda je reálný náklad pod
hranicí, kde edge přežije. Paper test (FORWARD.md §7) používá 10 bps na stranu a skluz neměří.

Plán je **mimo** předregistrovaná rozhodnutí R17/R18: nic z něj nemění pravidla, zámky ani kritéria. Je to samostatná
studie s vlastním rozhodnutím (§5).

## 1. Co a proti čemu se měří

Obchod pravidla: long altcoinu (perp, člen měsíce) za close svíčky *k* po skoku BTC, výstup za close *k*+16 (4 h).
Paper cena vstupu a výstupu je **close 15m svíčky** (`delay 0`).

Náklad jedné strany (v bps) se rozloží na:

| Složka | Jak se měří |
|---|---|
| poplatek | fakturovaný (taker; maker jen pokud ho pravidlo dovolí, viz fáze C) |
| půl-spreadu | bid/ask v okamžiku signálu |
| dopad (impact) | průchod knihou pro cílovou velikost |
| drift za latenci | cena fillu − close svíčky *k*; čas od close svíčky po odeslání ordru |
| funding | skutečný funding za 4 h (už je v paper simulaci) |

Referenční cena = close svíčky *k*, tedy stejná jako paper. Skluz = (fill − reference) · směr − poplatek, za stranu.
Souhrn: medián a 75. percentil na stranu, zvlášť pro vstup (po skoku BTC) a výstup (po 4 h).

## 2. Fáze

### Fáze A – historický odhad z veřejných dat (hned, 0 Kč, ~1 den práce)

Ověřeno 2026-10-31: na `data.binance.vision` jsou pro perpy `aggTrades` (od 2024) a `bookDepth` (hloubka v pásmech
±1–5 %). `bookTicker` historicky **není**.

- Pro všechny historické události LEAD od 2024 (v `runs/r17_variants_history.json`, `trades`) stáhnout `aggTrades`
  okolí signálu (−5 min … +10 s a okolí výstupu).
- Z obchodů odhadnout: spread (rozptyl bid/ask podle `is_buyer_maker`), cenový drift za 1–10 s po close svíčky,
  dopad pro velikosti 1 k / 10 k / 100 k USDT jako cenu průchodu zaznamenaným tokem + `bookDepth`.
- Výstup: tabulka `bps na stranu` podle symbolu a velikosti, zvlášť „po události" a „v klidu". Hrubá dolní mez, protože
  aggTrades ukazují jen provedené objemy, ne knihu.

### Fáze B – vlastní záznam knihy a tiků (pasivní, od teď)

Cíl: vlastní data přesně z okamžiků signálů forwardu.

- Služba (např. v `/srv`, vedle `lead-forward`) zapisuje pro BTC a 10 followerů: `depth20@100ms` + `aggTrade` +
  `bookTicker` z Binance futures WebSocketu. Plné rozlišení se drží ±15 min kolem každého signálu (signál zná
  `r17_forward_weekly`), mimo to jen 1s snímky.
- Velikost uložených dat odhadnout po 24 h provozu (zatím neznámo) a podle toho nastavit retenci.
- Při každém signálu forwardu ukládat: `t_close(k)`, nejlepší bid/ask, kniha do 5 úrovní, odhad ceny fillu pro
  velikosti 1 k / 10 k / 100 k USDT. Výsledek: skutečná „papírová" cena fillu u každého obchodu forwardu.
- Navíc: 60 minut před a po každém z followerů i **bez** signálu (kontrolní vzorek náhodných časů) kvůli rozdílu
  „po skoku BTC" vs „normální čas".

### Fáze C – malé živé ordery (volitelná, až po fázi A/B a rozhodnutí vlastníka)

- Subúčet, izolovaná marže, pevná velikost (např. 50–100 USDT na ordr, výrazně pod hloubkou knihy), API klíč jen
  `trade` bez výběru.
- Při každém signálu forwardu skutečný `MARKET` (nebo IOC limit s malým odsazením) ordr a po 4 h opačný. Zaznamenat
  čas odeslání, ack, fill, cenu.
- Měří latenci a skutečný poplatek (včetně BNB slevy, VIP úrovně), ne dopad velkých velikostí. Dopad velkých
  velikostí zůstává z fáze B.
- Maker varianta (limit u protistrany a vstup bez fillu) se zkouší jen jako popisná, protože nevyplnění vstupu mění
  rozdělení obchodů.

## 3. Latence signálu

Z historie: vstup o 1 svíčku později dává Sharpe 0,61 proti 0,80, takže důležitá je i **doba od close svíčky po
odeslání ordru**.

- Změřit v produkci: čas dokončení stahování svíčky / výpočtu signálu / odeslání ordru. Cíl < 5 s od close.
- Současný cron běží 2× denně v 12:30 a 14:30 UTC a hodnotí zpětně. Pro živé ordery (fáze C) je potřeba událostní
  služba, která hlídá BTC 15m close v reálném čase.

## 4. Metriky a velikosti

- Velikosti pro odhad: 1 k, 10 k, 100 k USDT na obchod. Při 10 rukávech a 0,1 vahy to odpovídá portfoliu 10 k / 100 k /
  1 M USDT.
- Souhrn podle symbolu (LSK, HYPE, BNB … mají velmi různou likviditu) a podle poloviny dne UTC (události kolem 14:15
  UTC, tedy po otevření US trhu).
- Interval spolehlivosti: bootstrap podle událostí, ne podle obchodů.

## 5. Rozhodovací pravidlo (navrženo předem, ke schválení)

Hranice vychází z historie V01: Sharpe 0,80 při 10 bps, 0,43 při 15 bps, 0,06 při 20 bps na stranu.

| Medián nákladu na stranu při cílové velikosti | Závěr |
|---|---|
| ≤ 10 bps | paper předpoklad drží, pokračovat |
| 10–15 bps | okrajové, jen menší velikost / jen likvidní followeři |
| > 15 bps | edge na této velikosti nepřežije, projekt uzavřít jako paper-only |

Počítá se vždy **zvlášť po události** (podmíněně na skok BTC), ne v klidu.

## 6. Pořadí a termíny

1. **Dnes–zítra:** fáze A (skript `scripts/r17_slippage_hist.py`, výstup `docs/research17/results/slippage_hist.json`).
2. **Do ~týdne:** fáze B – záznamník knihy na serveru, 24h test objemu dat.
3. **Do konce listopadu:** první čísla z B vedle fáze A. Rozhodnutí vlastníka, zda jít do fáze C.
4. **Fáze C:** nejdřív po 1. rozhodnutí, že A+B vycházejí pod 15 bps. Jinak nemá smysl platit za živé ordery.

## 7. Co potřebuji od vlastníka

- Souhlas s pravidlem v §5 (nebo jiné hranice).
- Zda je fáze C vůbec v úvahách, a pokud ano: subúčet, limit kapitálu, API klíč (jen `trade`).
- Kde má záznamník běžet (stávající server vedle `lead-forward`, nebo nový VPS), a kolik místa na disku může zabrat.

## 8. Rizika

- Malý počet událostí (~6 měsíčně): proto je těžiště v A/B s kontrolním vzorkem, ne ve fázi C.
- Historie 2024+ je kratší než backtest (2020–), a likvidita altcoinů se v čase mění.
- Fill ve fázi C proběhne jen na pozicích, které zrovna vznikly, takže odhad pro velkou velikost z něj nevyjde.

## 9. Výsledek fáze A (2026-10-31)

Skript `scripts/r17_slippage_hist.py`, výstup `docs/research17/results/slippage_hist.json`. 768 obchodů V01_base od
2024-01 (399 událostí, 787 symbol-dnů aggTrades), 2 156 měřených oken (72 přeskočeno: chybí soubor nebo reference).
Metoda: odeslání tržního ordru o L sekund po close signální svíčky a průchod agresivním tokem protistrany
(horizont 10 s); referencí je poslední obchod před okamžikem (jako paper). Poplatek se přičítá zvlášť (5 bps taker).

| Medián skluzu na stranu (bps), L = 3 s | vstup po skoku BTC | výstup po 4 h | kontrola (bez signálu) |
|---|---|---|---|
| Q = 1 k USDT | 0,5 (p75 3,1) | 0,0 (p75 1,8) | 0,0 (p75 1,8) |
| Q = 10 k USDT | 0,9 (p75 3,5) | −0,2 (p75 2,3) | 0,0 (p75 2,4) |
| Q = 100 k USDT | 2,2 (p75 7,0), **71 % censored** | 0,4 (p75 4,4), 86 % censored | 1,9 (p75 7,0), 80 % censored |

- **Spread** (medián) ≈ 0,45 bps, v klidu i po události. Průměrné množství obchodů v 30 s po signálu je ~294 k USDT
  (v klidu ~160 k).
- **Událost drahá není.** Vstup po skoku BTC stojí medián o ~0,5 bps víc než v klidu, ocas je mírně širší. Zpoždění
  10 s místo 0 s přidá medián +1 bps u vstupu (drift ceny, ne dopad).
- **Zaokrouhleně na obchod (vstup + výstup, L = 3 s):** skluz medián 0,3 bps (p75 3,9) pro 1 k a 0,2 bps (p75 4,8)
  pro 10 k. S poplatky 2 × 5 bps je to ~10,3 bps proti **20 bps v paper předpokladu**. Pro tyto velikosti je
  předpoklad tedy konzervativní, a to o ~10 bps na obchod.
- Podle roku se medián nehýbe (1k: 0,45 / 1,2 / 0,0 bps v letech 2024 / 2025 / 2026), rozptyl je ale velký.

### Omezení (důležité)

- **Optimistická metoda.** Tape walk vidí jen provedené obchody. Pokud kniha byla tenčí než tok, který přišel,
  nevidí to. Pro Q = 100 k je 58–86 % oken censored (za 10 s se nevyměnilo 100 k protistrany), takže hodnoty
  z vyplněných oken jsou vychýlené k likvidním chvílím. **Q = 100 k z fáze A nelze brát jako odhad.**
- **Historický vzorek jsou převážně likvidní mince** (BNB, XRP, DOGE, SUI, SOL, …). Forward drží i tenčí členy
  (LSK, HYPE, UNI, ZEC) a tam je čísla třeba ověřit fází B.
- Medián skrývá ocas. P75 3–7 bps a P90 viz JSON; ocas je to, co by se v reálu platilo v několika obchodech.
- Latence 0 s je nedosažitelná, relevantní jsou L = 1–3 s. Do 3 s se medián drifta pohybuje kolem 0,2 bps, do 10 s
  kolem 1 bps.

### Co z toho plyne pro rozhodnutí (§5)

Při malých velikostech (do 10 k na obchod, tedy portfolio do ~100 k USDT) vychází náklad pod hranicí 10 bps/stranu
s rezervou. To je **nutná, ne postačující podmínka**: fáze B (vlastní kniha) musí potvrdit hlavně tenčí followery a
velikost 100 k, kde fáze A selhává.

## 10. Fáze B: stav (2026-11-01)

- Záznamník `scripts/r17_book_recorder.py` běží jako systemd služba `r17-book-recorder` (unit
  `scripts/r17-book-recorder.service`, venv `~/.local/share/book17-venv`) od 2026-11-01 ~20:57 UTC. Data v
  `data/book17/raw/`, retence 72 h; okna ±20 min kolem plnění obchodů z posledního `forward_*.json` se nemažou.
  `python scripts/r17_book_recorder.py status` ukáže velikost a počty zpráv.
- Analyzátor `scripts/r17_book_measure.py` → `docs/research17/results/slippage_book.json`. Tržní ordr o Q USDT odeslaný
  v T + L s se projde posledním snímkem `depth20` přijatým do odeslání (20 úrovní; co se do nich nevejde, je censored,
  nikdy se neextrapoluje). Náklad se uvádí vůči paper ceně (poslední aggTrade ≤ T: skluz + drift) a vůči mid
  (`bookTicker`: spread + dopad). Okamžiky: vstupy a výstupy obchodů forwardu, kontrolní okamžiky = hranice 15m svíček
  followerů bez vlastního obchodu.
- Smoke test na ~1 h dat (10 kontrolních okamžiků, žádná událost): spread 0,9 bps, vs_mid 0,5 bps pro 1 k a 10 k,
  1,5 bps pro 100 k (30 % censored). Vzorek je příliš malý na závěry, ověřuje jen, že měření funguje.
- Události se do měření dostanou až poté, co forward vyrobí `forward_<datum>.json` s obchodem po startu záznamu.
  Při ~6 událostech měsíčně je prvních několik měsíců vzorek událostí malý, proto je těžiště v kontrolních okamžicích a
  v porovnání se spreadem/hloubkou těsně po skoku BTC.

### Automatické měření (2026-11-01)

- Cron: `30 15 * * * scripts/r17_book_measure.sh`, tedy hodinu po druhém běhu forwardu (14:30 UTC). Wrapper drží `flock`
  (`runs/r17_book_measure.lock`), běží s `nice` a loguje do `runs/r17_book_measure.log`.
- Záznam se maže po 72 h, proto analyzátor ukládá každý změřený okamžik do `runs/r17_book_measured.jsonl` (klíč
  druh, symbol, čas) a při dalším běhu už změřené přeskočí. `slippage_book.json` se skládá z celého úložiště, nejen z
  posledních tří dnů.
- Měří se jen okamžiky starší než 12 s (okno po signálu), aby se neuložil neúplný vzorek. Okamžiky bez dat (před
  startem záznamu, mezera v záznamu) se přeskočí a při dalším běhu se zkusí znovu; do úložiště se nezapisují.
- Mimo cron zůstává rozhodnutí podle §5. Souhrnné číslo `slippage_book.json` se zatím nikam nepropisuje (dashboard,
  alert), kontroluje se ručně.
