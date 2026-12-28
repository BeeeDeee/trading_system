# Výzkum 27, část B – forward (paper) test portfolia z výzkumu 26 (návrh pre-registrace)

Verze 0.1 · 2026-12-28 · Stav: **návrh; spouští se jen po splnění brány části A (`PREREGISTRATION.md` §6), pak schválení vlastníkem** (body **[R]** = rozhodnutí autora návrhu).
Po commitu verze 1.0 platí: změny = řádek v §12 s důvodem, **před** dalším vyhodnocením. Do commitu 1.0 se
nestahují nová krypto data pro TF_C a na datech po 2026-09-30 se nepočítá nic kromě brány kvality dat (§3.4).
Navazuje na `docs/research26/REPORT.md` (P1 prošla 8 z 8 kritérií) a na forwardy výzkumů 17, 18 a 20.

## 1. Otázka

**F – P1 forward.** Vydělá portfolio P1 (čtyři proudy TF_E, MR_E, TF_C, EV_C, váhy ERC, měsíční přepočet, bez páky)
se zmrazenými pravidly z výzkumu 26 na datech po `T0` kladný přebytek nad T-billem, i při nákladech ×1,5?

Vedlejší (jen hlášení): drží se v kombinaci nízká korelace proudů (historicky 0,17) a nízký propad (3,2 %)?

## 2. Poctivá omezení předem

- **Výběrové zkreslení dvojí:** proudy prošly ve výzkumech 17 a 19 na stejných datech a P1 byla jediná ze dvou
  primárních kombinací výzkumu 26, která prošla. Historický Sharpe 1,16 je horní odhad. Realistické očekávání je
  haircut 0,5×: **Sharpe ≈ 0,58, přebytek ≈ 2 % p. a.** Výzkum 26 navíc ukázal slábnutí (třetiny 2,17 / 0,57 / 0,52),
  takže i 0,5 je v pořádku.
- **Síla testu je malá** (§8). Statistické potvrzení je při realistickém edge do 36 měsíců nepravděpodobné (6–13 %).
  Test je hlavně **screen na selhání** a sběr čistých dat. Nejpravděpodobnější výsledek je „nepotvrzeno“.
- **Překryv s jinými forwardy:** tři ze čtyř proudů se už testují samostatně (TF_E = výzkum 20 F1, MR_E = F2,
  EV_C = výzkum 17; EV_C s filtrem BTC > MA200 = výzkum 18 H2). Výzkum 27 je **samostatná hypotéza o kombinaci**,
  rozhodnutí o proudech se ho netýkají a naopak. Selže-li proud ve svém forwardu, z P1 se **nevyřazuje** (§5.4).
- **Data mezi 2026-09-30 a `T0` jsou kontaminovaná pro EV_C, TF_E a MR_E:** průběžné reporty forwardů 17, 18 a 20
  jsem já i vlastník viděli. Proto se hodnotí jen od `T0`. Starší data slouží jen jako rozběh indikátorů a k odhadu vah.
- **TF_C nemá forward a nemá zdroj dat.** Panel `panel_r9` končí 2026-08-31. Nový sběr denních spotových dat
  Binance (§3.2) je nové riziko implementace, proto brána kvality dat (§3.4).
- **Proveditelnost:** EV_C vstupuje 15 minut po skoku BTC na 10 altcoinů, MR_E plní na close (MOC). Paper je horní mez.
  Výzkum 17 měří reálný skluz (`r17_book_measure`), výsledky se jen hlásí (§9).
- **Konec forwardu výzkumu 17 je 2027-03-31**, P1 potřebuje EV_C dál. Sběr 15m dat se musí prodloužit (§11).

## 3. Data

### 3.1 ETF (TF_E, MR_E)
Denní surové snapshoty výzkumu 20 (`data/raw/yahoo_forward20/<datum>/`, cron 23:15 UTC), sestavení TR a panelu přes
`qlab.research20.forward.build_panel` beze změny (napojení na `panel_r19_etf`, doplnění z Nasdaqu, §3.2–3.4 výzkumu
20). Hotovost FRED DTB3.

### 3.2 Krypto spot denní (TF_C) – nový sběr
- Zdroj: `data.binance.vision` denní klines `1d` pro **všechny spotové páry USDT** (měsíční archivy + denní soubory
  pro aktuální měsíc), seznam párů a stav z `exchangeInfo`; doplnění chybějícího dne přes REST `/api/v3/klines`
  (stejný postup jako `research17.forward.fetch_days`). Surové soubory s sha256 do `data/raw/binance_spot1d27/`
  (git-ignorováno). Stahování denně cronem po 01:00 UTC, bez výpočtu.
- Panel: `panel_r9` (do 2026-08-31) prodloužený o nové dny se **stejnými poli a definicemi** (`close`, TR, `listed`,
  `tradable`, `extra qv` = quote volume) jako `research9.panel`; páry nové od 2026-09 se přidají jako sloupce.
  Výpočet je bezstavový, vždy celá historie od začátku panelu.
- **Delisting:** pár, který přestal obchodovat, se vyplatí na posledním close; stáří a top 20 přesně jako
  `research19.crypto_trend` (podmínka stáří 365 dní, vyloučená nekrypto aktiva `EXCLUDED_NONCRYPTO`).
- Hotovost: T-bill DTB3 (stejně jako TF_C ve výzkumu 26).

### 3.3 Krypto 15m (EV_C)
Sběr výzkumu 17 (`data/raw/binance_forward17/`, perp 15m, BTC spot 15m, funding, měsíční členové top 10), panely přes
`research17.forward.load_panels`, pravidlo `V01_base` přes `research17` beze změny.

### 3.4 Brána kvality dat (před commitem 1.0, jen TF_C)
Na překryvu 2025-09-01 → 2026-08-31 se nový sběr (§3.2) porovná s `panel_r9` pro **všechny páry**, které byly v tom
roce aspoň jeden den v top 20. Požadavky **[R]**, převzaté z výzkumu 20: denní close-to-close výnos medián |rozdíl|
≤ 1 bp, 99. percentil ≤ 10 bps, shodná množina dnů; `qv` medián relativního rozdílu ≤ 1 %; měsíční top 20 ze
sloupce `qv` shodné ve **všech** 12 měsících. **Kontrola výsledků:** `crypto_trend.run_panel` na prodlouženém panelu
oříznutém k 2026-08-31 reprodukuje výnosy TF_C z výzkumu 26 (do 1e-12). Nesplnění → stop a dotaz vlastníkovi, nic se
neladí tolerancemi. Výsledek do `docs/research27/results/data_gate.json`.

## 4. Pravidla (beze změny po commitu)

- **Proudy** doslova podle `docs/research26/PREREGISTRATION.md` §3: TF_E = `research19.etf_trend.Config()`,
  MR_E = `research19.rsi2.Config()`, TF_C = `research19.crypto_trend.Config(tbill_cash=True)`, EV_C =
  `research17.variants.SPECS[0]` (`V01_base`, 10 bps na stranu, váha rukávu 0,1, top 10).
- **Kombinace** = `research26.combine.mix` se schématem `erc()` (kovariance 252 dní, smrštění korelací 50 %, IV při
  < 126 dnech), přepočet po close prvního US obchodního dne měsíce, náklad 3 bps × |Δ vah|, krypto dny skládané do
  US obchodních dnů (`research26.sleeves.to_us`). Žádná páka, žádné overlaye.
- **Kód je tentýž:** `qlab.research26`, `qlab.research19`, `qlab.research17`, `qlab.research20.forward`,
  `qlab.engine.vector`, `qlab.research5.sim` pod zámkem (§11). Nový kód jen pro sběr dat TF_C, sešití řad
  a vyhodnocení.

## 5. Portfolio

1. **NAV 1 na `T0`, žádné pozice na začátku.** Každý proud běží od `T0` jako ve svém forwardu: TF_E a TF_C první
   rozhodnutí na close posledního dne před `T0`, MR_E na close `T0`, EV_C od 00:00 UTC dne `T0` (σ z dat před `T0`).
2. **Odhad vah** **[R]**: kovariance z posledních 252 US dnů sešité řady, kde sešitá řada = historické přebytky proudů
   z výzkumu 26 (US kalendář, dny, kdy existují všechny čtyři: 2020-05-01 → 2026-08-31) a za nimi forwardové přebytky
   od `T0`. Dny mezi 2026-09-01 a `T0` se **vynechávají** (nehodnocený rozběh). První váhy na `T0` jsou tedy ERC
   z posledních 252 dní historie výzkumu 26; s každým měsícem forwardu se okno posouvá do nových dat.
3. Mezi přepočty váhy driftují; denní výnos portfolia = T-bill + mix přebytků proudů (jako výzkum 26).
4. **Proud, který ve svém forwardu selže, zůstává v P1** (pravidla P1 se nemění podle výsledků jiných testů). Proud,
   který **nejde spočítat** (zdroj dat zanikne, burza zruší trh), se nahradí hotovostí (přebytek 0) od prvního dne bez
   dat a váhy se dál počítají se zbylými proudy; zapíše se do §12.

## 6. Období

| Fáze | Období |
|---|---|
| Začátek | **`T0` = první US obchodní den po commitu verze 1.0** (krypto proudy od 00:00 UTC téhož dne) |
| Rozběh | historie do `T0`, nehodnotí se |
| Rozhodnutí 1 / 2 / 3 | konce 12., 24. a 36. měsíce od `T0` (poslední US obchodní den před výročím) |

Průběžné reporty se smějí generovat kdykoli, ale nic nezastavují, neprodlužují ani nemění.

## 7. Kritéria a rozhodnutí

**Statistika:** Sharpe denního přebytku P1 nad T-billem, US obchodní dny od `T0`, × √252.
**p-hodnota:** stacionární bootstrap dnů, 10 000 vzorků, `mean_block = 21`, seed 0, jednostranně
`p = (1 + #{Sharpe vzorku ≤ 0}) / 10 001`. 90% interval z téhož bootstrapu.
**Náklady:** ×1 (primární, náklady proudů podle výzkumů 17/19 a 3 bps přesunu), ×1,5 (laťka: všechny vnitřní náklady
proudů × 1,5 a přesun 4,5 bps), ×2 jen hlášení.
**Minimum dat:** 240 US obchodních dnů od `T0`, jinak „málo dat“ a pokračuje.

Stavy (jen při rozhodnutích):
1. **Zamítnuto**, právě když horní mez 90% intervalu Sharpe při ×1 ≤ 0, **nebo** při 3. rozhodnutí bodový Sharpe
   při ×1 ≤ 0. Test se uzavírá.
2. **Potvrzeno**, právě když a) Sharpe při ×1,5 > 0, b) Sharpe při ×1 > 0, c) p < **0,0167** (= 0,05 / 3 rozhodnutí,
   Bonferroni) **[R]**. Jedna hypotéza, Holm není potřeba.
3. **Konzistentní, nepotvrzeno**, platí-li a) a b), ale ne c). Pokračuje.
4. **Neprůkazné** v ostatních případech. Pokračuje.

Po 3. rozhodnutí se z 3 a 4 stává **nepotvrzeno** (další pokus = nová pre-registrace). Laťka a)+b) sama není test:
při nulovém edge ji splní zhruba polovina běhů.

## 8. Síla testu (normální aproximace, SE Sharpe ≈ 1/√roky, předem)

| Pravdivý Sharpe | α | 12 měs. | 24 měs. | 36 měs. |
|---|---|---|---|---|
| 1,16 (historie) | 0,0167 | 17 % | 31 % | 45 % |
| 0,58 (haircut) | 0,0167 | 6 % | 10 % | 13 % |
| 1,16 | 0,05 (bez Bonferroniho) | 31 % | 50 % | 64 % |
| 0,58 | 0,05 | 14 % | 20 % | 26 % |

Pravděpodobnost zamítnutí (stav 1) při pravdivém Sharpe 0: 5 % na rozhodnutí přes CI, při 3. rozhodnutí bodově 50 %;
při −0,5: 13 / 17 / 22 % přes CI, bodově po 36 měsících 81 %. Při pravdivém 0,58 zamítne bodové pravidlo po 36 měsících
omylem v 16 % případů.
**Otázka pro vlastníka:** stačí tento účel (screen na selhání), nebo laxnější α = 0,05 na rozhodnutí (síla ~26 % při
haircutu, celková chyba prvního druhu až ~12 %)?

## 9. Jen hlášení (nerozhoduje)

- Každý proud zvlášť (Sharpe, přebytek, propad) a jeho příspěvek k riziku; váhy v čase.
- Korelace proudů (celková, ve stresu SPY < −2 % nebo BTC < −5 %) proti historii 0,17 / 0,05.
- Max. propad P1 proti historickému 3,2 % a bootstrapu výzkumu 26 (P(propad > 5 % za rok) = 2,7 %); **alarm**
  (jen upozornění, nic nemění): propad > 6,4 % (2× historie).
- Varianty se stejnými daty: EW, náklady ×2, P1 s EV_C s filtrem BTC > MA200 (výzkum 18 H2).
- Srovnání: 60/40 (SPY/IEF, měsíčně), 60/40 stažené na volatilitu P1, SPY, BTC.
- Proveditelnost: změřený skluz vstupů EV_C (výzkum 17, `r17_book_measure`) přepočtený na dopad na P1; podíl dní
  doplněných z Nasdaqu/REST; chybějící dny.

## 10. Co znamená výsledek

- **Potvrzeno:** teprve pak dokument o reálném provedení (skluz, MOC, správa 4 knih) a o malém kapitálu. Žádná živá
  alokace před tím.
- **Konzistentní / neprůkazné / nepotvrzeno:** nic se nenasazuje; data slouží další pre-registraci.
- **Zamítnuto:** zápis do README, kombinace se uzavírá.

## 11. Implementace a postup

1. Schválení bodů [R] a otázky §8 vlastníkem.
2. `qlab.research27.data` (sběr §3.2, prodloužení `panel_r9`), `scripts/r27_download.py|.sh` (cron), brána §3.4 →
   `results/data_gate.json`. Teprve po splnění brány commit verze 1.0 (→ `T0`).
3. `qlab.research27.forward`: sestavení čtyř forwardových přebytkových řad od `T0` (ETF přes `research20.forward`
   s `t0` = `T0`, EV_C přes `research17.forward` s ohledem na konec jeho okna, TF_C přes prodloužený panel), sešití
   s historií (§5.2), mix přes `research26.combine`. `evaluate` (bootstrap, stavy §7).
   `scripts/r27_forward.py freeze | status | final` podle vzoru `r20_forward.py`.
4. **Prodloužení sběru EV_C za 2027-03-31:** cron `r17_forward_weekly.sh` běží dál; výzkum 27 čte data i po konci
   okna výzkumu 17 (bez změny zamčených souborů výzkumu 17; čtení přes vlastní funkci v `research27`).
5. **Testy:** regrese – forwardová pipeline na historických datech oříznutých k libovolnému dni reprodukuje P1
   výzkumu 26 do toho dne (do 1e-12); bod v čase celé pipeline (vč. vah); sešití vynechá rozběh; náhrada zaniklého
   proudu hotovostí; `final` odmítne běžet mimo termíny §6.
6. `freeze`: otisk souborů (`research27/*.py`, `research26/*.py`, `research19/*.py`, `research17/*.py`,
   `research20/forward.py`, `engine/vector.py`, `research5/sim.py`, tento soubor, skripty) do
   `docs/research27/forward_lock.json`; registr `runs/registry/research27.sqlite`, N = 1 (kumulativně ETF+krypto
   kombinace 15 + 1).
7. Záložka na portálu (popisné reporty) jen na přání vlastníka.

## 12. Log rozhodnutí

| Datum | Změna |
|---|---|
| 2026-12-28 | Verze 0.1, návrh. Počítalo se jen pro §8 (síla testu, normální aproximace). Na datech po 2026-09-30 se nic nepočítalo, nová data pro TF_C se nestahovala. |
