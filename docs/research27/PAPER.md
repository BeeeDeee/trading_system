# Výzkum 27, část B – paper (forward) test kombinace P3 bez LEAD (pre-registrace)

Verze 1.0 · 2026-12-28 · Stav: **platí** (zámek `docs/research27/paper_lock.json`). **`T0` = 2026-12-29.**
Změny = řádek v §12 s důvodem, **před** dalším vyhodnocením.
Verze 0.1 (forward P1 se čtyřmi proudy vč. LEAD, váhy ERC) se **ruší**: část A (`REPORT_A.md`) nesplnila bránu
pro paper. Tato verze testuje jinou, post hoc zvolenou kombinaci a říká to otevřeně (§2).

## 1. Otázka

**F3 – P3 forward.** Vydělá portfolio **P3** = tři proudy **TF_E, MR_E, TF_C** s **rovnými vahami (EW, 1/3)**,
měsíční přepočet, bez páky, se zmrazenými pravidly z výzkumů 19 a 26, na datech po `T0` kladný přebytek nad
T-billem, i při nákladech ×1,5?

Vedlejší (jen hlášení): drží se nízká korelace proudů a nízký propad; přidává P3 něco proti 60/40 se stejnou
volatilitou a proti samotnému MR_E?

## 2. Poctivá omezení předem

- **P3 je vybraná podle holdoutu.** V části A byla `no_EV_C/EW` nejlepší ze 13 kandidátů na holdoutu
  (Sharpe 1,23), ale na devu byla mezi posledními (1,13 proti 1,80 u vítěze devu). Kombinace je tedy výsledek
  pohledu na všechna známá data; **historie ji nedokazuje** a hodnotí se jen data po `T0`.
- Ve prospěch P3 mluví jen to, že je stabilní v obou polovinách (dev 1,13 s dolní mezí 90% CI 0,25, holdout 1,23) a že vynechaný
  proud (LEAD) se na holdoutu prokazatelně rozpadl (1,63 → −0,26). Proti ní: proudy samy prošly ve výzkumu 19 na
  stejných datech; MR_E sám měl na holdoutu 1,10, takže diverzifikace přidala málo.
- **Realistické očekávání:** haircut 0,5× → **Sharpe ≈ 0,6**. Síla testu je malá (§8): při 0,6 je potvrzení do
  36 měsíců nepravděpodobné (7–15 %). Test je hlavně **screen na selhání** a sběr čistých dat.
- **Překryv s výzkumem 20:** TF_E = F1 a MR_E = F2 se už forwardují samostatně od 2026-11-03. Výzkum 27 B je
  samostatná hypotéza o kombinaci; rozhodnutí výzkumu 20 se jí netýkají a naopak.
- **Data mezi 2026-09 a `T0`** se nehodnotí (průběžné reporty výzkumu 20 jsme viděli). Slouží jen k rozběhu
  indikátorů.
- **Proveditelnost:** MR_E plní na close (MOC), krypto trend na open dalšího dne UTC. Paper je horní mez.

## 3. Data

### 3.1 ETF (TF_E, MR_E)
Denní snapshoty výzkumu 20 (`data/raw/yahoo_forward20/<datum>/`, cron 23:15 UTC), panel přes
`qlab.research20.forward.build_panel` beze změny (napojení na `panel_r19_etf`, den zamrzlý při prvním výskytu,
konec u prvního chybějícího dne). Hotovost FRED DTB3 (`research20.forward.fred_cash`).
**Závislost:** cron výzkumu 20 musí běžet do konce tohoto testu (§6, přibližně 2029-12), tj. déle než forward
výzkumu 20 (2029-11). Konec výzkumu 20 se proto nesmí spojit s vypnutím cronu.

### 3.2 Krypto spot denní (TF_C)
- Zdroj: `data.binance.vision`, **měsíční** archivy `spot/monthly/klines/<pár>/1d` pro všechny páry USDT podle
  výpisu S3 (vč. delistovaných), filtr `research9.data.tradable_spot`, ověření sha256 proti `.CHECKSUM` –
  přesně jako `scripts/r9_download.py` (`research8.download.fetch_many`). Surová data do
  `data/raw/binance_spot27/` (git-ignorováno), manifest s chybami; běh s chybou se nevyhodnocuje.
- Měsíční archiv vychází po skončení měsíce, takže TF_C je k dispozici **do konce posledního úplného měsíce**.
  Stahuje se na vyžádání při `status` a `final` (archivy jsou trvalé, cron netřeba). Den se nikdy nemění: soubor
  jednou stažený a ověřený se už nepřepisuje.
- Panel: `research9.panel.build` od `PANEL_START` do konce posledního úplného měsíce se stejnými filtry sloupců
  jako `scripts/r9_build_panel.py`. Výpočet je bezstavový, vždy celá historie.
- Hotovost: `research8.panel.tbill_daily` (365denní kalendář) z FRED DTB3 sešitého ze souboru snapshotu
  `binance_2026-10-03` a ze snapshotů výzkumu 20 (novější soubor vyhrává).

### 3.3 Brána kvality dat (před commitem 1.0)
1. **Panel:** z nového stažení postavený panel oříznutý k 2026-08-31 se na symbolech `panel_r9` **rovná bitově**
   `panel_r9` (všechny matice vč. `extra_open`, `extra_qv`, NaN na stejných místech). Nové symboly s daty
   do 2026-08-31 se vypíšou; povolené jsou jen bez jediného obchodovatelného dne v top 20 kterýkoli měsíc.
2. **Replay:** forwardový kód (§4) spuštěný se startem v historii reprodukuje řady výzkumu 26 (TF_E, MR_E, TF_C
   na kalendáři 2020-05-01 → 2026-08-31) a kombinaci `no_EV_C/EW` části A **do 1e-12** (tj. holdout Sharpe 1,23).
3. **ETF forward:** `build_panel` doběhne a poslední den je nejvýš 5 US obchodních dnů starý.

Nesplnění → stop a dotaz vlastníkovi, nic se neladí. Výsledek do `docs/research27/results/paper_gate.json`.

## 4. Pravidla (beze změny po commitu)

- **Proudy:** TF_E = `research19.etf_trend.Config()`, MR_E = `research19.rsi2.Config()`,
  TF_C = `research19.crypto_trend.Config(tbill_cash=True)` (= `research26.sleeves.TF_C_BASE`), každý se svými
  náklady (ETF podle výzkumu 19, krypto `research9.panel.cost_rate` podle 30denního objemu).
- **Kombinace:** `research26.combine.mix` se schématem `ew(3)`, reset po close prvního US obchodního dne měsíce,
  náklad 3 bps × |Δ vah|, krypto dny skládané na US obchodní dny (`research26.sleeves.to_us`: US den d dostane
  krypto dny v (d_prev, d]). Žádná páka, žádné overlaye, žádné vypínání proudů.
- **Kód:** `qlab.research26`, `qlab.research19`, `qlab.research9.panel`, `qlab.research20.forward`,
  `qlab.engine.vector`, `qlab.research5.sim` a nový `qlab.research27.paper` pod zámkem (§11).

## 5. Portfolio

1. **NAV 1 na `T0`, žádné pozice na začátku.** TF_E: první rozhodnutí na close posledního US dne před `T0`, plnění na
   open `T0`. MR_E: první rozhodnutí na close `T0`. TF_C: první rozhodnutí na close (UTC) dne před `T0`, plnění na
   open `T0` (00:00 UTC). Indikátory a krypto univerzum z historie před `T0`.
2. Váhy 1/3 na každém resetu; mezi resety drift. Denní výnos P3 = T-bill + mix přebytků (výzkum 26).
3. **Konec vyhodnocované řady** = poslední US obchodní den d, pro který jsou ETF data úplná a krypto data pokrývají
   všechny kalendářní dny ≤ d.
4. Proud, který **nejde spočítat** (zánik zdroje dat), se nahradí hotovostí (přebytek 0) od prvního dne bez dat;
   zapíše se do §12. Proud, který „nevychází“, se nemění.

## 6. Období

| Fáze | Období |
|---|---|
| Začátek | **`T0` = první US obchodní den po commitu verze 1.0** |
| Rozběh | historie do `T0`, nehodnotí se |
| Rozhodnutí 1 / 2 / 3 | poslední US obchodní den před 12., 24. a 36. výročím `T0`; vyhodnocení, jakmile jsou data úplná do toho dne (krypto ~ první týden dalšího měsíce) |

Průběžné reporty (`status`) se smějí generovat kdykoli, ale nic nezastavují, neprodlužují ani nemění.

## 7. Kritéria a rozhodnutí

**Statistika:** Sharpe denního přebytku P3 nad T-billem, US obchodní dny `T0` → den rozhodnutí, × √252.
**p-hodnota:** stacionární bootstrap dnů, 10 000 vzorků, `mean_block = 21`, seed 0, jednostranně
`p = (1 + #{Sharpe vzorku ≤ 0}) / 10 001`, horní mez 90% intervalu = 95. percentil (`research20.evaluate`).
**Náklady:** ×1 (primární), ×1,5 (laťka: `cost_mult = 1,5` u všech tří proudů a 4,5 bps přesunu), ×2 jen hlášení.
**Minimum dat:** 240 US obchodních dnů, jinak „málo dat“ a pokračuje.

Stavy (jen při rozhodnutích):
1. **Zamítnuto**, právě když horní mez 90% intervalu Sharpe při ×1 ≤ 0, **nebo** při 3. rozhodnutí bodový Sharpe
   při ×1 ≤ 0. Test se uzavírá.
2. **Potvrzeno**, právě když a) Sharpe při ×1,5 > 0, b) Sharpe při ×1 > 0, c) p < **0,0167** (= 0,05 / 3,
   Bonferroni přes rozhodnutí; stejně jako výzkum 20).
3. **Konzistentní, nepotvrzeno**: a) a b), ale ne c). Pokračuje.
4. **Neprůkazné** v ostatních případech. Pokračuje.

Po 3. rozhodnutí se z 3 a 4 stává **nepotvrzeno**. Laťka a)+b) sama není test (při nulovém edge ji splní zhruba
polovina běhů).

## 8. Síla testu (normální aproximace, SE Sharpe ≈ 1/√roky, předem)

| Pravdivý Sharpe | α | 12 měs. | 24 měs. | 36 měs. |
|---|---|---|---|---|
| 1,23 (holdout, horní odhad) | 0,0167 | 18 % | 35 % | 50 % |
| 0,62 (haircut 0,5×) | 0,0167 | 7 % | 11 % | 15 % |
| 0 | 0,0167 | 1,7 % | 1,7 % | 1,7 % |

Zamítnutí přes CI při pravdivém 0: ~5 % na rozhodnutí; bodové pravidlo po 36 měsících při pravdivém 0,62 zamítne
omylem ~13 %.

## 9. Jen hlášení (nerozhoduje)

- Každý proud zvlášť (Sharpe, přebytek, propad) a jeho podíl na riziku; korelace proudů (historie část A:
  holdout ~0,1–0,2).
- Max. propad P3; **alarm** (jen upozornění): propad > 6,7 % (2× historický max. 3,33 % z devu části A).
- Varianty se stejnými daty: P3 s ERC, P3 s náklady ×2, P1-like s EV_C se **nepočítá** (EV_C není součástí).
- Srovnání: 60/40 (SPY/IEF, měsíčně), 60/40 stažené na volatilitu P3, SPY, BTC, samotný MR_E.

## 10. Co znamená výsledek

- **Potvrzeno:** teprve pak dokument o reálném provedení (MOC, správa tří knih, malý kapitál). Žádná živá alokace
  před tím.
- **Konzistentní / neprůkazné / nepotvrzeno:** nic se nenasazuje; data slouží další pre-registraci.
- **Zamítnuto:** zápis do README, kombinace se uzavírá.

## 11. Implementace

1. `qlab.research27.paper`: stažení a panel TF_C (§3.2), ETF panel (§3.1), tři forwardové řady od `T0`, mix,
   metriky a stavy (§7).
2. `scripts/r27_paper.py gate | freeze | status | final` podle vzoru `r20_forward.py`; `final` odmítne běžet mimo
   termíny §6 a podruhé pro stejné rozhodnutí.
3. **Testy:** start v historii = řady výzkumu 26 (replay); bod v čase (změna dat po dni d nemění řadu do d);
   konec řady podle §5.3; stavy §7 na syntetických vstupech.
4. `freeze`: otisk souborů (`research27/paper.py`, `research26/*.py`, `research19/*.py`, `research9/panel.py`,
   `research9/data.py`, `research8/download.py`, `research20/forward.py`, `research20/evaluate.py`,
   `engine/vector.py`, `research5/sim.py`, tento soubor, `scripts/r27_paper.py`) do
   `docs/research27/paper_lock.json`; registr `runs/registry/research27.sqlite`, N = 1 (post hoc výběr z 13
   kandidátů části A se uvádí v reportu).

## 12. Log rozhodnutí

| Datum | Změna |
|---|---|
| 2026-12-28 | Verze 0.1 (P1 se 4 proudy, ERC) zrušena po nesplnění brány části A. |
| 2026-12-28 | Verze 0.2: P3 = TF_E + MR_E + TF_C, EW, na pokyn vlastníka („připrav paper bez LEAD“). Spočteno jen §8 (normální aproximace). |
| 2026-12-28 | Brána §3.3 splněna (`results/paper_gate.json`): nový panel k 2026-08-31 bitově = `panel_r9` (722 párů, 0 chyb, žádný nový symbol), replay TF_E/MR_E/TF_C rozdíl 0, `no_EV_C/EW` 4e-16 (holdout 1,2265), ETF data do 2026-12-24. Technická kontrola pipeline na datech 2026-10 → 2026-11 jen tvary a NaN, žádná statistika. Oprava před 1.0: `look_dates` vrací None, dokud kalendář nedosáhne dne rozhodnutí (jinak by šlo rozhodnout na neúplných datech). |
| 2026-12-28 | Verze 1.0, zámek a registr (N = 1). `T0` = 2026-12-29. |
