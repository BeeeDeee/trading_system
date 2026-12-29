# Výzkum 28 – Volume imbalance a order flow v kryptu (pre-registrace)

Verze **1.0** · 2026-12-29 · Stav: **uzavřeno, zamítnuto** (`REPORT.md`).
Po commitu verze 1.0 platí: každá změna = nový pokus v registru a řádek v §14.
Strojově čitelný seznam variant: `variants.json` (tabulky v §5 jsou z něj generované).

## 1. Otázka

Nese nerovnováha mezi agresivními nákupy a prodeji (taker flow), případně nerovnováha knihy, informaci
o výnosu na **4 hodiny až týdny** dopředu, která

1. přežije taker náklady 15 bps na kolo,
2. porazí náhodné vstupy se stejnou expozicí a
3. **přidá něco nad samotnou cenu**, tedy porazí stejné pravidlo, ve kterém je tok nahrazen výnosem?

Bod 3 je hlavní. Taker tok silně koreluje s výnosem téže svíčky (arena5m: Spearman 0,59), takže „order flow
strategie“ může být jen převlečené momentum nebo reversal.

Pojem „volume imbalance“ zde znamená nerovnováhu agresivního objemu (delta), ne mezeru mezi těly svíček
z terminologie ICT. Ta v nepřetržitém trhu prakticky neexistuje, protože open ≈ předchozí close.

## 2. Co už víme (a proč je návrh takový, jaký je)

| Zdroj | Zjištění | Důsledek zde |
|---|---|---|
| arena5m, 90 dní 2026 | taker delta nepredikuje výnos ≥ 1 h (IC ≈ 0); absorpce vyšla **obráceně** (−19 ± 9 bps / 4 h) | ABS má i obrácené varianty |
| arena5m, `obi` | kniha ±1 %: uvnitř vzorku hrubě +19 až +27 bps, mimo vzorek (2025 a 1–7/2026) jen +1 až +3 bps (v00, v02) proti nákladům 10 bps | OBI má delší držení, očekávání nízké |
| lab H-0035 | odraz po likvidační kaskádě existuje, ale zpoždění o svíčku ho zhruba půlí a náklady ×2 ho smažou | kaskády se netestují znovu |
| lab H-0063 | průraz s taker objemem: zpoždění o 15 min obrátí znaménko | BRK drží 1–7 dní, rozhoduje se na 5m datech |
| lab H-0089 | absorpce jako extrémní jev: příliš málo událostí, nic se nezměřilo | ABS je spojité reziduum, počty ověřeny v §9 |
| výzkumy 15, 16, 23 | držení pod ~1 den na 15 bps za kolo prodělává | jen 2 varianty drží 4 h |

**Apriorní očekávání:** většina rodin neprojde už vývojovou bránou. Realistický výsledek je 0, nanejvýš 1 rodina
přes holdout. Nejvíc šancí dávám pomalým rodinám (SLOW, XS) a SPOT.

## 3. Data

| Sada | Obsah | Stav | Použití |
|---|---|---|---|
| `lab_intraday_5m` | 107 perpů, 5m OHLC, objem, **taker buy objem**, funding, 2020-01 → 2026-09 | máme | FMOM, ABS, DIV, STACK, BRK |
| `perp_1d` raw | všechny perpy Binance, denně, vč. taker buy objemu | máme, nutno sestavit panel | SLOW, XS |
| `spot_5m` raw | BTC a ETH spot, 5m, vč. taker buy objemu | máme | SPOT |
| `metrics` | open interest po 5 min, 5 symbolů; BTC od 2020-09, ostatní až od 2021-12 | stáhnout, ~0,1 GB | FLOI |
| `bookDepth` | kumulativní hloubka v pásmech ±1 až ±5 %, snímek à ~30 s, od 2023-01-01 | stáhnout, ~3,2 GB | OBI |

Nepoužívá se: `aggTrades` (až 1,4 GB na měsíc a symbol, takže skutečný footprint po cenových hladinách v1 netestuje)
a likvidace (archiv vrací 404).

**Datová brána před vývojem:** podíl chybějících svíček a snímků po měsících, taker buy ≤ objem, součet 5m = 1d
na překryvu (tolerance 0,1 %), časové razítko `metrics` (začátek periody) a `bookDepth` (okamžik snímku) ověřené
testem bodu v čase. Měsíc symbolu s > 5 % chybějících dat se vyřadí.

## 4. Definice (vše jen z dat uzavřených do konce svíčky *k*)

- **Delta** `δ = 2·takerBuy − objem` (USDT). **Nerovnováha** `I_L = Σδ / Σobjem` za posledních *L*, v intervalu [−1, 1].
- **`z(x)`** = (x − průměr) / sm. odchylka za předchozích 30 dní bez aktuální svíčky, nutno ≥ 75 % platných.
  Odečtení průměru je nutné: delta perpů je dlouhodobě záporná a bez něj je DIV z 83–90 % short (§9).
- **Rozhodnutí** na konci každé celé hodiny UTC; STACK po každé 5m svíčce; SLOW a XS denně v 00:00 UTC.
- **Univerza:** `MAJ` = BTC, ETH. `M5` = BTC, ETH, SOL, XRP, DOGE. `T10` / `T20` = 10 / 20 perpů s největším
  objemem za 30 dní před začátkem měsíce (bez výhledu dopředu; `T20` z denních dat všech perpů, stáří ≥ 60 dní;
  bez stablecoinů, indexů a nekrypto podkladů, seznam vyřazených se zapíše před vývojem).

## 5. Rodiny a varianty (N = 66)

Pravidla jsou popsaná pro long; short je zrcadlový. „Událostí na vývoji“ jsou počty z §9 bez pohledu na výnosy.

### 5.1 FMOM: pokračování silného toku
Mechanismus: velké příkazy se dělí na části, takže jednostranný tok trvá. Long, když `z(I_L) ≥` práh.

| ID | Univerzum | Parametry a směr | Strany | Držení | Událostí na vývoji |
|---|---|---|---|---|---|
| `FMOM_01` | T10 | L = 1 h, z ≥ 2,5 | long i short | 4 h | 3 701 |
| `FMOM_02` | T10 | L = 4 h, z ≥ 2 | long i short | 24 h | 3 630 |
| `FMOM_03` | T10 | L = 4 h, z ≥ 3 | long i short | 24 h | 768 |
| `FMOM_04` | T10 | L = 4 h, z ≥ 2 | long i short | 72 h | 1 927 |
| `FMOM_05` | T10 | L = 24 h, z ≥ 2 | long i short | 24 h | 1 636 |
| `FMOM_06` | T10 | L = 24 h, z ≥ 2 | long i short | 72 h | 1 135 |
| `FMOM_07` | MAJ | L = 4 h, z ≥ 2 | long i short | 24 h | 702 |
| `FMOM_08` | T10 | L = 4 h, z ≥ 2 | jen long | 24 h | 1 964 |

### 5.2 ABS: absorpce (tok, který cenou nepohnul)
Mechanismus: agresor naráží na velkou pasivní stranu. `z(r_L)` se regresí za 30 dní bez konstanty očistí o
`z(I_L)`, reziduum se znovu standardizuje. Událost: `|z(I_L)| ≥ 1` a reziduum jde proti toku aspoň o práh. Základ
obchoduje s pasivní stranou, dvě varianty obráceně (náznak z areny).

| ID | Univerzum | Parametry a směr | Strany | Držení | Událostí na vývoji |
|---|---|---|---|---|---|
| `ABS_01` | T10 | L = 1 h, reziduum ≥ 1,5; s pasivní stranou | long i short | 24 h | 1 197 |
| `ABS_02` | T10 | L = 4 h, reziduum ≥ 1,5; s pasivní stranou | long i short | 24 h | 1 135 |
| `ABS_03` | T10 | L = 4 h, reziduum ≥ 1,5; s pasivní stranou | long i short | 72 h | 819 |
| `ABS_04` | T10 | L = 4 h, reziduum ≥ 2; s pasivní stranou | long i short | 24 h | 364 |
| `ABS_05` | T10 | L = 24 h, reziduum ≥ 1,5; s pasivní stranou | long i short | 72 h | 460 |
| `ABS_06` | MAJ | L = 4 h, reziduum ≥ 1,5; s pasivní stranou | long i short | 24 h | 257 |
| `ABS_07` | T10 | L = 4 h, reziduum ≥ 1,5; **obráceně**, s agresorem | long i short | 24 h | 1 135 |
| `ABS_08` | T10 | L = 24 h, reziduum ≥ 1,5; **obráceně**, s agresorem | long i short | 72 h | 460 |

### 5.3 DIV: divergence ceny a CVD
Mechanismus: nové maximum bez nových agresivních kupců je slabé. CVD = kumulativní delta po odečtení 30denního
průměru nerovnováhy. Short: close je nové *N*-hodinové maximum, předchozí maximum je aspoň *N*/6 staré a CVD je
teď níž než u něj. Long zrcadlově na minimu. ATR = 14 × 1h.

| ID | Univerzum | Parametry a směr | Strany | Držení | Událostí na vývoji |
|---|---|---|---|---|---|
| `DIV_01` | T10 | N = 24 h | long i short | 24 h | 1 820 |
| `DIV_02` | T10 | N = 72 h | long i short | 24 h | 979 |
| `DIV_03` | T10 | N = 72 h | long i short | 72 h | 784 |
| `DIV_04` | T10 | N = 168 h | long i short | 72 h | 541 |
| `DIV_05` | T10 | N = 72 h | jen long | 72 h | 333 |
| `DIV_06` | T10 | N = 72 h; stop za extrémem + 0,5 ATR, cíl 2R | long i short | 72 h | 784 |

### 5.4 STACK: nerovnováhy naskládané za sebou
Časová obdoba „stacked imbalances“ z footprintu. *m* po sobě jdoucích 5m svíček má `z(I_5m)` stejným směrem
aspoň na prahu, objem nad denním průměrem (log) a cena se za ně pohnula stejným směrem.

| ID | Univerzum | Parametry a směr | Strany | Držení | Událostí na vývoji |
|---|---|---|---|---|---|
| `STACK_01` | T10 | m = 3 svíčky v řadě, z ≥ 1 | long i short | 4 h | 4 915 |
| `STACK_02` | T10 | m = 3 svíčky v řadě, z ≥ 1 | long i short | 24 h | 3 128 |
| `STACK_03` | T10 | m = 4 svíčky v řadě, z ≥ 1 | long i short | 24 h | 767 |
| `STACK_04` | T10 | m = 6 svíček v řadě, z ≥ 0,5 | long i short | 24 h | 522 |
| `STACK_05` | T10 | m = 3 svíčky v řadě, z ≥ 1,5 | long i short | 24 h | 572 |
| `STACK_06` | T10 | m = 3 svíčky v řadě, z ≥ 1; **proti** (vyčerpání) | long i short | 24 h | 3 128 |

### 5.5 BRK: průraz potvrzený tokem
Mechanismus: průraz s agresivním objemem má pokračovat, bez něj se vrátit. Close nad maximem closů za *N*
a podmínka na `z(I_4h)`.

| ID | Univerzum | Parametry a směr | Strany | Držení | Událostí na vývoji |
|---|---|---|---|---|---|
| `BRK_01` | T10 | 24 h, tok z ≥ 1 | long i short | 24 h | 2 767 |
| `BRK_02` | T10 | 72 h, tok z ≥ 1 | long i short | 72 h | 1 158 |
| `BRK_03` | T10 | 72 h, tok z ≥ 2 | long i short | 72 h | 495 |
| `BRK_04` | T10 | 20 dní, tok z ≥ 1 | long i short | 7 dní | 287 |
| `BRK_05` | T10 | 20 dní, tok z ≥ 1; výstup opačný 10denní kanál (max 30 dní) | long i short | kanál | – |
| `BRK_06` | T10 | 72 h **bez** potvrzení tokem (z ≤ 0) → proti průrazu | long i short | 24 h | 302 |

### 5.6 SLOW: pomalý trend toku
Mechanismus: vícedenní akumulace. `F_L` = `I_L` standardizované za 180 dní (min. 90). Vstup při `F ≥ 0,5`, výstup
při průchodu nulou.

| ID | Univerzum | Parametry a směr | Strany | Držení | Událostí na vývoji |
|---|---|---|---|---|---|
| `SLOW_01` | T10 | L = 3 dny | long i short | dokud signál trvá | – |
| `SLOW_02` | T10 | L = 7 dní | long i short | dokud signál trvá | – |
| `SLOW_03` | T10 | L = 14 dní | long i short | dokud signál trvá | – |
| `SLOW_04` | T10 | L = 7 dní | jen long | dokud signál trvá | – |
| `SLOW_05` | T10 | L = 7 dní, jen když souhlasí cena vs. SMA 20 dní | long i short | dokud signál trvá | – |
| `SLOW_06` | T10 | průměr signálů L = 3/7/14/28 dní | long i short | dokud signál trvá | – |

### 5.7 XS: průřez, dolarově neutrální
Mechanismus: relativní tok mezi coiny, bez sázky na trh. Seřadit T20 podle `I_L` mínus vlastní 180denní průměr
(min. 60), long 5 nejvyšších, short 5 nejnižších. „Očištěný“ = reziduum denní průřezové regrese na výnos za stejné *L*.

| ID | Univerzum | Parametry a směr | Strany | Držení | Událostí na vývoji |
|---|---|---|---|---|---|
| `XS_01` | T20 | L = 1 den | long i short | denně | – |
| `XS_02` | T20 | L = 3 dny | long i short | á 3 dny | – |
| `XS_03` | T20 | L = 7 dní | long i short | týdně | – |
| `XS_04` | T20 | L = 28 dní | long i short | týdně | – |
| `XS_05` | T20 | L = 1 den, **obráceně** | long i short | denně | – |
| `XS_06` | T20 | L = 7 dní, **obráceně** | long i short | týdně | – |
| `XS_07` | T20 | L = 7 dní, tok očištěný o výnos | long i short | týdně | – |
| `XS_08` | T20 | L = 7 dní, tok očištěný o výnos, **obráceně** | long i short | týdně | – |

### 5.8 SPOT: spot proti perpu
Mechanismus: spotový nákup je skutečná poptávka, perpový je páka. Signál `z(I_L^spot − I_L^perp)`, obchoduje se perp.

| ID | Univerzum | Parametry a směr | Strany | Držení | Událostí na vývoji |
|---|---|---|---|---|---|
| `SPOT_01` | MAJ | L = 4 h, rozdíl z ≥ 2 | long i short | 24 h | 722 |
| `SPOT_02` | MAJ | L = 24 h, rozdíl z ≥ 1,5 | long i short | 24 h | 646 |
| `SPOT_03` | MAJ | L = 24 h, rozdíl z ≥ 1,5 | long i short | 72 h | 366 |
| `SPOT_04` | MAJ | L = 72 h, rozdíl z ≥ 1 | long i short | 72 h | 416 |
| `SPOT_05` | MAJ | L = 24 h, rozdíl z ≥ 1,5 | jen long | 72 h | – |
| `SPOT_06` | MAJ | L = 24 h, perp z ≥ 1 a spot z ≤ 0 → **proti** perpu | long i short | 72 h | 248 |

### 5.9 FLOI: tok × open interest
Mechanismus: tok s růstem OI jsou nové pozice (pokračuje), s poklesem OI zavírání a likvidace (vrací se).
`z(ΔOI_L)` z OI v kontraktech.

| ID | Univerzum | Parametry a směr | Strany | Držení | Událostí na vývoji |
|---|---|---|---|---|---|
| `FLOI_01` | M5 | L = 4 h, tok ≥ 1,5 a OI roste ≥ 1 (nové pozice) | long i short | 24 h | – |
| `FLOI_02` | M5 | L = 24 h, tok ≥ 1,5 a OI roste ≥ 1 (nové pozice) | long i short | 72 h | – |
| `FLOI_03` | M5 | L = 4 h, tok ≥ 1,5 a OI klesá ≤ −1 (zavírání, likvidace) → **proti** | long i short | 24 h | – |
| `FLOI_04` | M5 | L = 24 h, tok ≥ 1,5 a OI klesá ≤ −1 → **proti** | long i short | 72 h | – |
| `FLOI_05` | M5 | L = 24 h, tok ≥ 1, OI roste ≥ 1, ale cena se nepohnula ve směru toku → **proti** (uvěznění) | long i short | 72 h | – |

### 5.10 OBI: nerovnováha a hloubka knihy
`B = (bid − ask) / (bid + ask)` z notionalu v pásmu, průměr snímků za *L*, z-skóre za 30 dní. Bez pásma ±0,2 %
(archiv ho má až od 2026-01-15).

| ID | Univerzum | Parametry a směr | Strany | Držení | Událostí na vývoji |
|---|---|---|---|---|---|
| `OBI_01` | M5 | pásmo ±1 %, průměr 1 h, z ≥ 2,5 | long i short | 24 h | – |
| `OBI_02` | M5 | pásmo ±1 %, průměr 4 h, z ≥ 2 | long i short | 24 h | – |
| `OBI_03` | M5 | pásmo ±1 %, průměr 24 h, z ≥ 1,5 | long i short | 72 h | – |
| `OBI_04` | M5 | pásmo ±2 %, průměr 24 h, z ≥ 1,5 | long i short | 72 h | – |
| `OBI_05` | M5 | pásmo ±1 %, 4 h, z ≥ 2 a tok 4 h souhlasí (z ≥ 0) | long i short | 24 h | – |
| `OBI_06` | M5 | pásmo ±1 %, 4 h, z ≥ 1,5 a tok 4 h jde proti (z ≤ −1): kniha absorbuje | long i short | 24 h | – |
| `OBI_07` | M5 | hloubka ±1 % vyschla (z ≤ −2) a tok 4 h má z ≥ 1 → s tokem | long i short | 24 h | – |

## 6. Obchod a náklady

- **Plnění** za open následující 5m svíčky. SLOW a XS za open dne po rozhodnutí.
- **Pozice** = 1/*n* kapitálu na symbol × `min(1; 40 % / roční volatilita za 30 dní)`, bez páky. Důvod: sm. odchylka
  24h obchodu klesne z 8,8 % na 2,2 % (§9), jinak by výsledek určilo pár altcoinů roku 2021. Pozice se během
  držení nemění. XS: stejná váha nohou, hrubá expozice 100 %.
- Nejvýš jedna pozice na symbol a variantu, signály během držení se ignorují. Kdo vypadne z univerza, dojede.
- **Náklady na stranu:** 7,5 bps (taker 5 + skluz 2,5), pořadí 11–20 v XS 10 bps. Zátěž ×2. Funding skutečný.
  Změřený skluz výzkumu 17 je do 10 tis. USDT medián 1–2,5 bps, takže 2,5 bps je realistické, ne konzervativní.
- **Maker plnění se nesimuluje.** Z OHLC nelze poctivě poznat, zda by limitka byla ve frontě na řadě.

## 7. Období a pořadí

| Blok | Rodiny | Vývoj | Holdout | Půlky holdoutu |
|---|---|---|---|---|
| A | FMOM, ABS, DIV, STACK, BRK, SLOW, XS, SPOT (54 variant) | 2020-07-01 → 2022-12-31 | **2023-01-01 → 2026-09-30** | do 2024-10 / od 2024-11 |
| B | FLOI (5) | 2022-01-01 → 2023-12-31 | **2024-01-01 → 2026-09-30** | do 2025-04 / od 2025-05 |
| C | OBI (7) | 2025-01-01 → 2026-09-30 | **2023-02-01 → 2024-12-31** | 2023 / 2024 |

- Blok C má holdout **před** vývojem záměrně: roky 2025–2026 už viděla arena, 2023–2024 nikdo.
- Vývoj B a C se časově kryje s holdoutem A. Proto pevné pořadí: vývoj A → commit vybraných pravidel → vývoj B a C →
  commit → jeden společný zámek → všechny holdouty najednou.
- **Čistota holdoutu:** ceny 2022–2026 už viděly výzkumy 13–27, taker tok v 2023+ jen arena (5 symbolů, 2025–2026).
  Holdout je tedy čistší než obvykle, ale ne slepý. Potvrdit může jen forward.

## 8. Kontroly a kritéria

**Kontroly**
- `B_RND` (1000 běhů): stejný symbol, strana, měsíc, počet obchodů, délky držení i velikost pozice podle volatility,
  náhodná hodina vstupu. SLOW: náhodný kruhový posun signálu o ≥ 30 dní. XS: náhodné přiřazení toku coinům, pevné
  po celý běh (zachová obrat).
- `B_PRICE` (**cenové dvojče**): totéž pravidlo, kde `I_L` nahradí výnos za stejné okno; práh se na vývoji nastaví na
  stejný počet událostí a pak se nemění. ABS: sám výnos ve směru rezidua. DIV a BRK: extrém bez podmínky na tok.
  SPOT: výnos perpu. FLOI: znaménko ceny místo toku. OBI: opačné znaménko minulého výnosu; OBI_07 výnos s jeho směrem.
- Pro srovnání: 50/50 BTC/ETH držení.

**Výběr v rodině:** P_f = nejvyšší vývojový Sharpe mezi variantami s ≥ 100 obchody (`MAJ` a `M5` ≥ 60; SLOW ≥ 60;
XS ≥ 50 rebalancí). Shoda → první ID.

**Vývojová brána (všechny body):**
1. Sharpe > 0 i při nákladech ×2,
2. p proti `B_RND` < 0,05,
3. Sharpe vyšší než cenové dvojče,
4. aspoň polovina variant rodiny **se stejným směrem** má Sharpe > 0 (ne osamělý vrchol).

Neprojde-li v bloku nikdo, jeho holdout se neotevírá. *k* = počet rodin, které prošly, přes všechny bloky.

**Holdout (každé P_f musí splnit všech 7):**

| # | Kritérium |
|---|---|
| 1 | Sharpe > 0 a dolní mez 90% intervalu průměrného čistého obchodu > 0 (bootstrap po týdnech, 10 000; u SLOW a XS denní výnos portfolia, blok 21) |
| 2 | p proti `B_RND` ≤ Holmova hranice přes *k* rodin, hladina 0,05 |
| 3 | Sharpe > 0 při nákladech ×2 |
| 4 | Sharpe > 0 při zpoždění plnění: 15 min (rodiny z 5m dat), 1 h (SLOW), 1 den (XS) |
| 5 | Sharpe > 0 v obou půlkách holdoutu |
| 6 | **Přidaná hodnota toku:** alfa z regrese denních výnosů P_f na cenové dvojče > 0, jednostranné p < 0,10 (blokový bootstrap) |
| 7 | Šířka: Sharpe > 0 i po vynechání nejlepšího symbolu; u `MAJ` průměrný obchod > 0 na BTC i ETH |

## 9. Proveditelnost a síla testu (spočteno předem)

`scripts/r28_feasibility.py` a `r28_feasibility_2.py` spočítaly na vývoji bloku A **jen počty událostí** a
nepodmíněnou volatilitu výnosů. Výnosy po signálech se nečetly. Na základě počtů jsem upravil tři věci: odečtení
průměru delty u DIV a STACK, prahy STACK na z-skóre a práh rezidua ABS 1,5 jako základ (2,0 dávalo na MAJ jen
73 obchodů). BRK_05, SLOW, XS, SPOT_05, FLOI a OBI předem spočítané nejsou; DIV_06 může mít o něco víc událostí.

Pravděpodobnost, že holdout splní samotné kritérium 1 v podobě „dolní mez Sharpe > 0“:

| Pravdivý čistý Sharpe | A (3,75 roku) | B (2,75 roku) | C (1,9 roku) |
|---|---|---|---|
| 0,5 | 25 % | 21 % | 17 % |
| 1,0 | 61 % | 51 % | 40 % |
| 1,5 | 90 % | 80 % | 67 % |

Ostatní kritéria sílu dál sníží. **Slabý, ale skutečný edge (Sharpe ~0,5) tento test nejspíš zamítne.** Zamítnutí
proto znamená „není dost silný na taker obchodování“, ne „tok nenese žádnou informaci“.

## 10. Jen hlášení (nerozhoduje)

Všech 66 variant na holdoutu (až po vyhodnocení §8), roky, long a short zvlášť, hrubý průměr obchodu proti nákladům,
break-even náklady, výnos po 1/4/24/72 h od signálu, SPA přes 54 variant bloku A, PBO, DSR s N = 66 i kumulativně se
46 pokusy výzkumů 15–16, 1 pokusem výzkumu 17, 30 variantami areny a 3 kartami labu. Projdou-li ≥ 2 rodiny: jejich rovnovážná kombinace
a korelace se třemi proudy P3 (výzkum 27).

## 11. Co znamená výsledek

- **Nesplní cokoli z §8:** rodina zamítnuta, žádné dolaďování prahů na stejných datech.
- **Splní vše:** kandidát na forward paper test s novou pre-registrací a novým T0. Žádné živé nasazení.
- **Projde vše kromě kritéria 6:** je to cenová strategie, order flow nepřidává nic. Zapsat a neoznačovat jako order flow.

## 12. Postup

1. Schválení vlastníkem → verze 1.0 → commit.
2. Stažení `metrics` a `bookDepth`, denní panel s taker objemem, datová brána.
3. Kód `qlab.research28` (`data`, `flow`, `families`, `null`, `evaluate`) nad enginem výzkumu 16. Testy: bod v čase pro
   každou z 66 variant (oříznutí a perturbace budoucnosti), ruční přepočet obchodu na rodinu, dvojče, kontext nuly.
4. Commit kódu. Registr `runs/registry/research28.sqlite`: všech 66 variant zapsat před výpočtem.
5. Vývoj A → commit výběru → vývoj B a C → commit → `freeze` → jednorázový holdout přes trezor `runs/vault_r28/`.
6. `REPORT.md`, řádek v README, verdikt do §14.

## 13. Hlavní rizika

- **Vícenásobné testování:** 66 variant; tlumí ho výběr jen jedné na rodinu, Holm a DSR.
- **Vývoj obsahuje býčí rok 2021 i pád 2022.** Longy a shorty se proto hlásí zvlášť.
- **Jedna burza.** Tok na Binance není celý trh a jeho podíl se v čase mění; z-skóre za 30 dní to tlumí jen zčásti.
- **Bod v čase u knihy a OI:** archivní razítka mohou být pozdější než to, co bylo dostupné živě.

## 14. Log rozhodnutí

| Datum | Změna |
|---|---|
| 2026-12-29 | Verze 0.1, návrh. Předem spočítány jen počty událostí a nepodmíněná volatilita na vývoji bloku A (§9). |
| 2026-12-29 | Verze 1.0 schválena vlastníkem beze změn. Vlastník zároveň schválil stažení dat a vývojovou část; holdout vyžaduje jeho další souhlas. |
| 2026-12-29 | Upřesnění implementace (rozhodnuto při psaní kódu, před jakýmkoli výpočtem signálů na skutečných datech; pravidla §4–8 se nemění): (a) T10 i T20 používají pravidlo univerza z výzkumu 15 (objem 30 dní před měsícem, ≥ 60 dní historie, jen perpy se spotovým párem na Binance; `members.json` obsahuje i seznam vyřazených). (b) Výnosy rukávů se sčítají, neskládají; pozice coinu, který vypadl z T10, dojede, takže rukávů může být krátce víc než 10. (c) Obchod otevřený na konci období se uzavře posledním close. (d) DIV_06: stop se měří od nejvyššího high (nejnižšího low) za *N* h včetně aktuální svíčky, ve stejné svíčce má stop přednost, cíl i stop na 5m datech. (e) SLOW_06 = čtyři dílčí knihy po ¼ váhy. SLOW_05 drží jen dny, kdy se stav a cena shodují. (f) B_RND: 50 pokusů o vstup bez překryvu, pak se překryv povolí, aby zůstala stejná expozice. (g) Dvojče FLOI ponechává podmínku na OI, dvojče OBI_05/06 podmínku na tok, OBI_07 podmínku na hloubku. (h) Dvojče XS_07/08 řadí podle prostého výnosu. (i) V kritériu 4 brány je u směru s jedinou variantou v rodině (STACK_06, BRK_06, SPOT_06, OBI_07) podmínka splněná automaticky; hlásí se `n_same_direction`. |
| 2026-12-29 | Datová brána bloku A: vyřazeno 12 symbolů-měsíců s > 5 % chybějících svíček (únor a duben 2022). Taker buy nikdy nepřekročí objem. Součet 5m proti 1d se liší o > 0,1 % u 172 ze 143 559 dnů (hlavně 2020-01, 2023-08-16, 2025-01-29); nechává se, 5m data jsou úplná a rozdíl je v archivu. |
| 2026-12-29 | **Vývoj A** (`results/dev_A.json`, commit kódu `965434a50`, 1000 běhů B_RND). Bránou prošly **FMOM** (`FMOM_07`, Sharpe 1,26, ×2 náklady 0,64, dvojče 0,56, p = 0,001), **ABS** (`ABS_08`, 0,39 / 0,24, dvojče −0,76, p = 0,012) a **XS** (`XS_02`, 1,18 / 0,82, dvojče 0,34, p = 0,005). Neprošly: DIV (Sharpe 0,01, ×2 náklady −0,07), STACK (0,02, ×2 náklady −0,42, p = 0,20), BRK (1,37, p = 1,00), SLOW (0,90, dvojče 0,92), SPOT (0,10, ×2 náklady −0,10, p = 0,77). SPA přes 54 variant p = 0,27, PBO 21 %: blok jako celek není odlišitelný od náhody. `FMOM_07` a `XS_02` přepočítány nezávislou implementací, shoda 10⁻¹⁵. |
| 2026-12-29 | **Nález k B_RND (po výsledku, nic nemění):** párování na stejný kalendářní měsíc dává náhodným vstupům zpětnou znalost u pravidel, která následují vícedenní pohyb. Vědět, že v měsíci nastal průraz vzhůru, znamená moci vstoupit náhodně před ním. U BRK proto vychází medián náhodných běhů 1,33 (BRK_02), 2,57 (BRK_04) a 2,60 (BRK_05, kontrola na 200 bězích). Test je tak pro BRK přísnější, než měl být. Pravidlo bylo stanoveno předem, BRK zůstává zamítnutá; její cenové dvojče (1,09–1,24) navíc ukazuje, že jde hlavně o cenový průraz, ne o tok. |
| 2026-12-29 | Datová brána B a C (před výpočtem signálů): `metrics` chybí 0,1 % svíček, `bookDepth` ~1 %, 17 dní knihy v archivu chybí. Kniha má v 2023-01 a 2023-02 > 5 % mezer (14 a 12 %), takže podle §3 únor 2023 z holdoutu C vypadne; vývoje se to netýká. Razítko OI: změna OI koreluje nejsilněji s objemem **předchozí** svíčky, hodnota je tedy stav v čase `create_time`. Kód ji používá až na konci svíčky, která v tom čase začíná, tedy o 5 min později, než by musel (konzervativní, bez pohledu dopředu); nemění se. Blok C nemá data před 2025-01-01, první signály proto vznikají po rozběhu z-skóre koncem ledna 2025. |
| 2026-12-29 | **Vývoj B a C** (`results/dev_B.json`, `dev_C.json`, commit `eab3908ba`). **FLOI** prošla (`FLOI_01`, Sharpe 1,19, ×2 náklady 0,56, dvojče −0,17, p = 0,007). **OBI** prošla (`OBI_04`, 1,16 / 0,79, dvojče −0,14, p = 0,026), kritérium 4 brány přesně na hraně (3 ze 6 variant). SPA 0,13 a 0,23, PBO 72 % (FLOI, jen 5 variant) a 30 %. **Do holdoutu postupuje *k* = 5:** `FMOM_07`, `ABS_08`, `XS_02`, `FLOI_01`, `OBI_04`; Holmovy hranice 0,010 / 0,0125 / 0,0167 / 0,025 / 0,05. Zámek a holdout čekají na souhlas vlastníka. |
| 2026-12-29 | Vlastník schválil zámek a jednorázové otevření holdoutu. Upřesnění před zámkem (žádná holdoutová data nečtena): interval kritéria 1 převzorkovává celé týdny vstupů; alfa kritéria 6 = konstanta regrese, p = podíl bootstrapových alf ≤ 0 (blok 21, 10 000); „nejlepší symbol“ kritéria 7 = nejvyšší součet čistého P&L; Holm postupuje od nejmenšího p a po prvním neúspěchu končí; prahy dvojčat zůstávají z vývoje; únor 2023 v bloku C bez obchodů, dny se počítají jako nulové. `r28_final.py rehearse` na vývojových datech reprodukoval všech 66 variant (Sharpe, ×2 náklady, dvojčata, počty) s tolerancí 10⁻⁹. |
| 2026-12-29 | **Holdout** (jednou, commit `13b90f2bc`, otisk `42ca8103…`, `results/final.json`, `final_all.json`): FMOM_07 0 ze 7, ABS_08 0, XS_02 2, FLOI_01 1, OBI_04 0. **Zamítnuto, všech 10 rodin.** Forward test se nespouští (§11). |
