# Výzkum 25 – MTF counter-trend (long proti poklesu na 1h v trendu vyšších TF): výsledek

Pre-registrace: [PREREGISTRATION.md](PREREGISTRATION.md) (v1.0 2026-12-23 a rozšíření X v §14), kandidáti:
[CANDIDATES.md](CANDIDATES.md), výsledky: `results/` (`dev_*.json`, `dev_x_*.json`, `layer2_*.json`,
`layer2_x_*.json`, `final.json`, `holdout_series.json`), dashboard: denking.dev/mtf/.

## Verdikt

**Zamítnuto. Žádný z 5 kandidátů nesplnil všech 7 kritérií holdoutu (§10). Paper test se nespouští.**

Holdout se otevřel jednou 2026-12-25 pro všechny tři knihy. Metodika `71caf5dbdfcb…` byla zmrazená na
commitu 5e7b46521, zmrazené ML modely jsou v `runs/vault_r25/`.

| Kandidát | Konfigurace | Vývoj Sharpe | Holdout Sharpe | B_HTF(H) | B_HOLD | Splněno | Neprošlo |
|---|---|---|---|---|---|---|---|
| CRYPTO-EVTML | `H3_C2_S1_E6` + EVT + ML | 2,06 | **−0,10** | 0,53 | 0,77 | 1/7 | 1, 2, 3, 4, 5, 6 |
| ETF-R | `H5_C1_S6_E6` | 0,98 | 1,02 | 1,35 | 1,62 | 5/7 | 2, 4 |
| ETF-EVT | `H5_C3_S2_E6` + EVT | 1,11 | 0,59 | 1,35 | 1,62 | 3/7 | 1, 2, 4, 7 |
| **STOCKS-R** | `H2_C6_S4_E7` | 1,09 | **1,35** | 1,21 | 1,72 | **6/7** | **4** |
| STOCKS-EVTML | `H2_C6_S4_E7` + EVT + ML | 1,35 | 0,76 | 1,21 | 1,72 | 3/7 | 1, 2, 3, 4 |

Kritérium 4 (průměrný obchod > B_NOHTF) neprošel **žádný** kandidát. B_NOHTF je stejný vstup a výstup bez
podmínky vyšších TF. Na holdoutu tak filtr vyšších TF průměrný obchod nezvyšuje, ale snižuje:

| Kandidát | Průměr | B_NOHTF |
|---|---|---|
| STOCKS-R | 56,7 bp | 69,1 bp |
| ETF-R | 62,8 bp | 65,8 bp |
| STOCKS-EVTML | 39,1 bp | 60,5 bp |
| ETF-EVT | 25,1 bp | 28,9 bp |
| CRYPTO-EVTML | −6,8 bp | 7,2 bp |

Právě filtr vyšších TF je přitom jádro hypotézy. Na vývoji filtr pomáhal (to byla podmínka brány), na
holdoutu ne.

DSR (N = 3 265 pokusů v registru každé knihy) vyšel: STOCKS-R 0,62, ETF-R 0,43, STOCKS-EVTML 0,20,
ETF-EVT 0,15 a CRYPTO-EVTML ≈ 0. Kumulativní DSR za krypto s výzkumy 14–17 a 23 jsem nepočítal, protože
při záporném Sharpe je také ≈ 0.

## Výsledky podrobně

**STOCKS-R** (`H2_C6_S4_E7`: EMA20 > EMA50 na 1d i 1w, tři nižší 1h close po sobě, vstup na
reversal svíčce, trailing stop 3 ATR, nejdéle 140 svíček) byl nejblíž:
- 474 obchodů, CAGR 14,9 %, max. propad 8,9 %, Sharpe při nákladech ×2 1,20.
- 90% CI průměru je 23–94 bp. B_RND p = 0,002 je pod Holmovou hranicí 0,0167.
- Kladný byl v obou podúsecích (1,18 / 1,53) a na všech 5 akciích. TSLA 131 bp a NVDA 81 bp vedou,
  META 16 bp je nejslabší.
- Rozpad podle let: 2023 1,37, 2024 1,94, 2025 1,58, **2026 −0,49**.
- Neprošel jen kritériem 4: tytéž vstupy bez filtru vyšších TF vydělaly víc. Navíc prohrál s pouhým
  držením (B_HOLD 1,72, equity 5,2× proti 1,7×). To kritériem není, ale je to podstatné.

**ETF-R** (týdenní SMA50, 1h EMA20 < EMA50, návrat nad EMA20, držení po dobu režimu):
- Sharpe 1,02 je kladný se CI nad nulou, při nákladech ×2 0,95, kladný na 6 ze 7 ETF (TLT −28 bp).
- Neprošel kritériem 2 (B_HTF(H5) 1,35) a kritériem 4.
- Prohrál i s B_HOLD (1,62). Žádná z 3 100 konfigurací mřížky ETF se ≥ 100 obchody nepřekonala na
  holdoutu B_HOLD.

**Kandidáti s ML** jsou na holdoutu horší než jejich vlastní pravidlo bez ML:
- STOCKS-EVTML: 0,76 proti 1,35 u STOCKS-R. Model vyřadil polovinu obchodů (240 ze 474) a sebral hlavně
  ty dobré (TSLA záporná).
- CRYPTO-EVTML: −0,10 proti 2,06 na vývoji. Jeho pravidlo bez EVT a ML má na holdoutu 0,14.
  Vývojový výsledek stál na býčím roce 2021 a 174 obchodech. Hrubě (bez nákladů) je Sharpe 0,12,
  s plněním o svíčku později −0,50.
- Meta-labeling tak na vývoji pomohl jen v 9 ze 30 případů a na holdoutu ani v jednom ze 2. Shoduje
  se to s výzkumy 16–17.
- EVT samotný naopak svůj základ na holdoutu zlepšil: ETF-EVT 0,59 proti 0,42 u `H5_C3_S2_E6` bez EVT.
  I tak zůstal pod B_HTF i pod ETF-R.

**Celá mřížka na holdoutu** (popisně, §11, 3 240 konfigurací na knihu, 100 běhů B_RND). Pořadí se z vývoje
přeneslo docela věrně: pořadová korelace Sharpe vývoj → holdout je CRYPTO 0,73, ETF 0,41 a STOCKS 0,59.
Medián Sharpe 5 % nejlepších z vývoje byl na holdoutu CRYPTO 0,09, ETF 0,63 a STOCKS 1,16, celá mřížka
−1,17 / 0,27 / 0,39.

Přeneslo se ale hlavně to, kolik času strategie stráví v trhu, ne kvalita vstupu. Medián Sharpe na holdoutu
podle výstupu:

| Kniha | Krátké výstupy (E0–E4, E10) | Výstupy s dlouhým držením (E5–E8) |
|---|---|---|
| ETF | −0,00 až 0,33 | 0,49–0,57 |
| STOCKS | 0,07–0,42 | 0,75–0,97 |
| CRYPTO | −1,62 až −1,15 | −0,67 až 0,06 |

E9 (půlka a trailing s delším držením) má 0,12 (ETF), 0,42 (STOCKS) a −1,37 (CRYPTO), tedy jako krátké výstupy.

Sharpe nad vlastním B_HTF(H) má na holdoutu:

| Kniha | Variant nad B_HTF(H) | Variant nad B_HOLD |
|---|---|---|
| CRYPTO | 4 z 3 015 | 17 |
| ETF | 34 z 3 100 | 0 |
| STOCKS | 160 z 2 808 | 1 |

## Co z toho plyne

1. **Část „vyšší TF ukazují nahoru“ nic nepřidává.** Na holdoutu v ní neprošel žádný kandidát. Co na
   akciích a ETF vydělává, je koupit krátkodobý pokles a držet. Filtr trendu to zhoršuje, protože vyřazuje
   vstupy, které se v býčím trhu 2023–2025 vyplatily stejně.
2. **Proti držení to neobstojí.** V knihách ETF a STOCKS vede B_HOLD, a to proti kandidátům i proti
   prakticky celé mřížce. Strategie je v trhu jen část času, takže v rostoucím trhu musí prohrávat
   na výnosu. Na Sharpe by vyhrát mohla, ale ani to se nestalo.
3. **Na krypto hypotéza nefunguje.** Na vývoji neprošla bránou žádná ze 3 240 konfigurací. Jediný
   kandidát s ML na holdoutu ztrácí a medián mřížky je −1,17. To odpovídá výzkumům 14–17 a 23:
   jednoduché intradenní vstupy na krypto po nákladech 7,5 bp nefungují.
4. **ML edge nevytváří a EVT ho nezachrání.** ML na holdoutu ubírá v obou případech. EVT jeden základ
   zlepšil (0,42 → 0,59), ale z pravidla pod B_HTF kandidáta neudělal.
5. **STOCKS-R s 6 ze 7 není téměř úspěch.** Kritérium 4 je přesně test hypotézy a to selhalo. Paper
   test „koupit 3 nižší hodinové close na NVDA/TSLA a trailovat“ by navíc testoval něco jiného, než
   tvrdí hypotéza, a 5 megacap akcií je silně zatížených survivorship (výběr vlastníka 2026-12-23).

## Co to neříká

- Neříká, že nákup hodinového poklesu na akciích nemá edge. B_NOHTF (stejné vstupy bez filtru) je na
  holdoutu STOCKS kladný a vyšší než u kandidátů. Na to je ale potřeba nová hypotéza s novým holdoutem:
  2023–2026 je teď spotřebované a jediné čisté ověření je forward test na nových datech.
- Neříká nic o variantách se zprávami (newslog), protože ty byly plánované až pro paper.

## Průběh a odchylky

- 2026-12-23: pre-registrace v1.0; krypto jako první (klíč Alpaca ještě nebyl).
- 2026-12-24: vývoj všech knih na 432 variantách a druhá vrstva. Rozšíření X (2 808 nových variant
  a 15 variant druhé vrstvy na knihu) bylo na požadavek vlastníka pre-registrováno před výpočtem.
- Při X jsem opravil chybu, kdy kontrolní náhodný obchod na STOCKS mohl přes zkrácený den držet přes
  earnings. Kandidáty to neovlivnilo, viz §14.
- Výběr kandidátů dělal skript `r25_candidates.py` podle §9.5. Před ostrým zmrazením jsem celou cestu
  zmrazení a vyhodnocení vyzkoušel na vývojových datech se zkušebním trezorem a registrem.
- 2026-12-25: zmrazení a jedno otevření holdoutu se souhlasem vlastníka. Běh doběhl napoprvé,
  bez opakování.
- Equity a obchody kandidátů na holdoutu pro dashboard (`holdout_series.json`) jsem spočítal v téže
  zalogované relaci (stejný commit a hash) skriptem `r25_report.py --holdout-series`. Výběr ani verdikt
  to nemění.

## Post-hoc P1: bez filtru vyšších TF (2026-12-25, na spotřebovaném holdoutu)

Vlastník chtěl po verdiktu ověřit stopu „hodinový pokles na akciích bez filtru vyšších TF“ přímo na holdoutu.
Protokol byl zapsán do §14 před výpočtem (commit 8767e48bb), skript `scripts/r25_posthoc.py` (commit
bd6051017), výsledky v `results/posthoc_h0.json`. Holdout už nebyl čistý: agregáty B_NOHTF pěti kandidátů
byly známé z verdiktu. Je to proto jen popis, ne test. Každé čtení holdoutu je zapsané v
`runs/vault_r25/<kniha>/posthoc.log`.

**H0** = stejná pravidla bez podmínky vyšších TF (648 variant na knihu). Hlavní benchmark je B_HOLD, protože
B_HTF bez režimu nemá smysl. B_RND je náhodný vstup kdykoli ve stejném aktivu a měsíci (500 běhů).

**Krok A (pravidla kandidátů bez filtru, bez výběru):**

| Pravidlo | Vývoj Sharpe | Holdout Sharpe | B_HOLD | Průměr / B_RND medián | p | CAGR / max. propad | Splněno |
|---|---|---|---|---|---|---|---|
| `H0_C6_S4_E7` (STOCKS) | 0,89 | **1,58** | 1,72 | 69,1 / 20,4 bp | 0,002 | 31 % / 16 % | 5/6, neprošlo jen B_HOLD |
| `H0_C1_S6_E6` (ETF) | 0,59 | 1,13 | 1,62 | 65,9 / 1,3 bp | 0,002 | 12 % / 15 % | 5/6, neprošlo jen B_HOLD |
| `H0_C3_S2_E6` (ETF) | 0,78 | 0,65 | 1,62 | 26,2 / −18,6 bp | 0,002 | 4,6 % / 7,7 % | 4/6 |
| `H0_C2_S1_E6` (CRYPTO) | 1,22 | 0,24 | 0,77 | 25,7 / −43,8 bp | 0,056 | −1,3 % / 74 % | 2/6 |

**Krok B (nejlepší H0 podle vývoje, po vývojové bráně se Sharpe > B_HOLD):**
- CRYPTO: bránou neprošla žádná varianta.
- ETF `H0_C6_S6_E0_R3` (3 nižší close, návrat nad EMA20, stop a cíl 3R): Sharpe 1,34 na holdoutu, 4/6. Neprošel
  B_HOLD (1,62) a Holmem (p 0,032 při hranici 0,025).
- STOCKS `H0_C6_S6_E2_R3`: 1,34, 4/6. Neprošel B_HOLD (1,72) a Holmem (p 0,054). V roce 2026 má −0,62.

**Krok C (párově H0 proti H1–H5 se stejnými C, S, E):**
- Na vývoji bylo vypnutí filtru zhruba neutrální: H0 měl vyšší Sharpe v 37–76 % párů u ETF a v 44–62 % u akcií.
- Na holdoutu vyhrál H0 v 82–91 % párů u ETF a v 76–96 % u akcií, s mediánem rozdílu Sharpe +0,2 až +0,5.
- U krypta filtr na Sharpe spíš pomáhal na obou úsecích (H0 lepší ve 13–35 % párů na vývoji a 19–49 % na holdoutu).
- V celé H0 mřížce holdoutu překonalo B_HOLD 0 ze 648 variant ETF a 16 ze 630 akciových.

**Co z toho plyne:**
1. **Načasování vstupu tam něco je.** Nákup po 3 nižších hodinových close na akciích a ETF vydělává
   na obchod výrazně víc než náhodný vstup ve stejném měsíci se stejným výstupem, a to na vývoji
   i na holdoutu (p 0,002 v obou). STOCKS: 69 proti 20 bp, ETF: 66 proti 1 bp.
2. **Strategie se z toho neudělá, protože prohrává s držením.** Ani jedno pravidlo nepřekonalo B_HOLD,
   na vývoji ani na holdoutu. Na holdoutu je to blízko (1,58 proti 1,72), na vývoji ne (0,89 proti
   1,01). Strategie vydělává částí času v trhu a v býčím trhu 2023–2026 tak prohraje s pouhým
   držením stejného koše.
3. **Filtr vyšších TF na holdoutu škodí, protože ubírá čas v trhu.** Na vývoji (2016–2022, víc
   medvědích úseků) byl neutrální. Je to spíš vlastnost býčího holdoutu než důkaz, že filtr je
   obecně škodlivý.
4. **Co by mělo smysl testovat dál:** jestli načasování přidá hodnotu *k držení*, například jako
   overlay (držet koš a přikupovat na hodinových poklesech). To je otázka „překoná B_HOLD při stejné
   expozici“, ne „vydělá samostatně“. Byla by to nová hypotéza a bez čistých dat ji lze ověřit jen
   forward testem. U NVDA a TSLA navíc zůstává výrazný survivorship bias.
