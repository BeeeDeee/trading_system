# Výzkum 26 – portfolio slabých nekorelovaných edge (trend + mean reversion + událost): výsledek

2026-12-28 · pre-registrace v1.0.1 (commit `f52445caa`, oprava počtu `7de20db01`), kód `7de20db01`, zámek `f28edbbff`
(otisk `8b1a7736…`), jeden plný běh 123 s. Výsledky `results/full.json`.
**Žádný čistý holdout:** proudy jsou vybrané proto, že na stejných datech prošly ve výzkumech 17 a 19. Měří se
diverzifikace a robustnost kombinace, ne existence edge.

## Verdikt

| Hypotéza | Kritérií | Verdikt |
|---|---|---|
| **P1** – 4 proudy (TF_E, MR_E, TF_C, EV_C), ERC, 2020-05 → 2026-08 | **8 z 8** | **projde → kandidát na forward (výzkum 27)** |
| **P2** – ETF trend + ETF RSI(2), ERC, 2007-07 → 2026-09 | 6 z 8 | **neprojde** (nediverzifikuje: Sharpe 0,66 < samotný trend 0,77; korelace 0,39) |

**Co to znamená prakticky:** kombinace čtyř různých zdrojů výnosu je výrazně stabilnější než každý proud (Sharpe 1,16,
propad 3,2 %), ale je to **nízkovýnosové portfolio** (přebytek nad T-billem 4,0 % p. a., celkem 7,2 % p. a. při
volatilitě 3,5 %). Na užitečný výnos potřebuje páku a ta za T-bill + 1 % edge z velké části sní (VT10: Sharpe 0,78).
Rozdíl vůči 60/40 není významný. Klasická dvojice „trend + mean reversion“ na ETF nefunguje, protože oba proudy
sedí na akciovém riziku a v krizích (2020) ztrácejí současně.

## Proudy a korelace (okno P1)

| Proud | Sharpe | Volatilita | Max. propad | Přebytek p. a. |
|---|---|---|---|---|
| TF_E – ETF trend (výzkum 19 H1b) | 0,66 | 3,0 % | 2,2 % | 1,9 % |
| MR_E – RSI(2) na ETF (výzkum 19 H2) | 0,90 | 7,9 % | 7,6 % | 7,0 % |
| TF_C – krypto trend (výzkum 19 H1a, T-bill) | 0,84 | 7,3 % | 7,6 % | 6,1 % |
| EV_C – LEAD altcoiny (výzkum 17) | 0,80 | 9,5 % | 11,1 % | 7,5 % |

Kontrola shody: všechny čtyři proudy reprodukují publikované Sharpe přesně (0,7651 / 0,4909 / 0,8644 / 0,8022 na svých
oknech).

Korelace denních přebytků: průměr párů **0,17**, ve 126 dnech stresu (SPY < −2 % nebo BTC < −5 %) **0,05**, klouzavě
0,03–0,23. Jediný výrazný pár je **TF_E–MR_E 0,42** (ve stresu 0,51). TF_C–EV_C 0,21, ve stresu −0,01.
**Ale:** denní korelace podceňuje společný režim. V roce 2022 ztratily oba krypto proudy současně (TF_C −6,3 %,
EV_C −10,8 %), kombinace −3,5 %.

## P1 – kritéria

| Kritérium | Hodnota | |
|---|---|---|
| 1. 90% CI Sharpe > 0 | 1,16 [0,49; 1,80] | ✓ |
| 2. Diverzifikace | 1,16 > nejlepší proud MR_E 0,90; propad 3,2 % < 7,6 / 7,6 / 11,1 % | ✓ |
| 3. Stabilita | třetiny 2,17 / 0,57 / 0,52; 5 ze 7 let kladných (71 %) | ✓ (těsně) |
| 4. Náklady ×2 | 0,73 | ✓ |
| 5. Leave-one-out | bez TF_E 1,23 · bez MR_E 1,02 · bez TF_C 1,03 · bez EV_C 1,10 | ✓ |
| 6. Náhodné váhy (2000 × Dirichlet) | p5 0,96, medián 1,18 | ✓ |
| 7. Parametry proudů (16 záměn) | min 1,08, medián 1,17 | ✓ |
| 8. Korelace | 0,17 / stres 0,05 | ✓ |

Popisně (nekriteriální, a tady je to podstatné):

- **Slábnutí v čase.** Sharpe 2,17 v první třetině (2020-05 → 2022-06, býčí krypto), pak 0,57 a 0,52. Roční přebytek:
  2020 +9,0 %, 2021 +11,1 %, **2022 −3,5 %**, 2023 +2,4 %, 2024 +4,6 %, **2025 0,0 %**, 2026 +2,5 %.
- **Haircut 50 %** (McLean–Pontiff) na každý proud: Sharpe 0,50, CI **[−0,20; 1,16]** – při polovičním edge, což je
  realistické očekávání, už kombinace není statisticky odlišitelná od nuly.
- **Rozdíl vůči nejlepšímu proudu** +0,27, CI [−0,40; +0,89]; diverzifikační zisk není prokázaný, jen bodově.
- **Vůči 60/40:** Sharpe 1,16 vs 0,67, rozdíl CI [−0,14; +1,08]. 60/40 stažené na stejnou volatilitu (3,5 %):
  CAGR 5,4 % vs 7,2 %, propad 6,5 % vs 3,2 %.
- **Páka nepomáhá:** VT10 (průměrná páka 2,7×) Sharpe 0,78, propad 13,8 %; VT6 0,73. Náklad výpůjčky 1 % p. a.
  z 1,7× = ~1,7 % ročně proti přebytku 4 %.
- **ERC nebylo nejlepší schéma:** EW 1,34, IV 1,22, ERC 1,16. ERC dává 47 % nejméně volatilnímu TF_E, které má v okně
  nejnižší Sharpe. Výběr EW ex post by byl overfitting; rozdíl je v rámci šumu (náhodné váhy: medián 1,18).
- DSR: N = 15: 0,95; N = 49 (s výzkumem 19): 0,91.
- Bootstrap jednoho roku: P(záporný rok) 15 %, P(propad > 5 %) 2,7 %, 5. percentil ročního přebytku −1,9 %.
- Nejsilnější záměna: EV_C s filtrem BTC > MA200 (výzkum 18 H2) 1,45 a lag 0 (výzkum 18 H1) 1,38 – obě pravidla už
  běží ve forwardu výzkumu 18, tady jde o post hoc pozorování.

## P2 – ETF trend + mean reversion (19 let)

| Kritérium | Hodnota | |
|---|---|---|
| 1. CI Sharpe | 0,66 [0,31; 1,03] | ✓ |
| 2. Diverzifikace | 0,66 **<** TF_E 0,77 | ✘ |
| 3. Stabilita | třetiny 0,59 / 0,50 / 0,89; 70 % let kladných | ✓ |
| 4. Náklady ×2 | 0,57 | ✓ |
| 5. Leave-one-out | TF_E 0,77, MR_E 0,45 | ✓ |
| 6. Náhodné váhy | p5 0,46 | ✓ |
| 7. Parametry | min 0,61, medián 0,65 | ✓ |
| 8. Korelace | **0,39**, stres 0,37 (klouzavě až 0,65) | ✘ |

MR_E má horší Sharpe (0,45) a 5× větší propad (16,5 %) než TF_E a přidání jen ředí. Krize: 2008 TF_E +1,5 %, MR_E −5,3 %;
covid 2020 oba ztrácejí (−3,6 % a −7,1 %). Vůči 60/40 rozdíl +0,03 (CI [−0,34; +0,39]). Vlastní návrhy: **STACK**
(oba proudy na plném kapitálu) 0,60 při vol 9,7 % a propadu 16,9 %, **TILT** (režimový náklon podle SPY/SMA200)
0,56. Ani jeden nepřidá nic nad statickou kombinaci (shodně s výzkumem 10).

## Ostatní kombinace

| Kombinace | Sharpe | Vol | Propad | Přebytek p. a. |
|---|---|---|---|---|
| S4 EW / IV / ERC | 1,34 / 1,22 / 1,16 | 4,3 / 3,5 / 3,5 % | 4,6 / 3,6 / 3,2 % | 5,8 / 4,3 / 4,0 % |
| S4 VT10 / VT6 | 0,78 / 0,73 | 9,1 / 6,3 % | 13,8 / 10,7 % | 6,9 / 4,5 % |
| SC krypto TF + LEAD, EW / ERC | 1,04 / 1,04 | 6,6 / 6,4 % | 8,6 / 7,7 % | 6,9 / 6,7 % – poslední třetina **−0,08 / −0,12** |
| S3 (replika H4) EW / ERC | 1,05 / 1,05 | 4,3 / 3,5 % | 6,0 / 5,0 % | 4,5 / 3,7 % |
| SE EW / IV / VT10 | 0,61 / 0,66 / 0,45 | | 8,6 / 6,6 / 20,5 % | |

Krypto dvojice (SC) samotná v poslední třetině (2024–26) nevydělává; P1 drží ETF část.

## Co z toho plyne

1. **Nejlepší kombinace je napříč třídami aktiv a horizonty, ne „trend + MR“ na stejném trhu.** Čtyři proudy
   s různými zdroji výnosu dávají Sharpe nad každým proudem a robustně vůči vahám, parametrům i vypuštění proudu.
2. **TF + MR na ETF nediverzifikuje** (korelace 0,4, v krizích spolu). Pokud ETF, tak samotný trend.
3. **Výnos je malý a slábne.** Polovina Sharpe pochází z let 2020–22. Po haircutu 50 % je CI přes nulu.
4. **Páka za retailové financování edge ničí.** Smysl to má jen bez páky jako nízkovolatilní složka, nebo s velmi
   levnou pákou (futures).
5. **Pozor na režim krypta:** oba krypto proudy padly v roce 2022 současně, i když denně skoro nekorelují.

## Návrh dalšího kroku (neimplementováno)

Výzkum 27 = forward (paper) test P1 bez nového ladění, ERC, měsíční přepočet. Tři ze čtyř proudů už se forwardově
sledují (TF_E a MR_E ve výzkumu 20, EV_C ve výzkumu 17/18); chybí paper kniha TF_C. Laťka: Sharpe > 0 a přebytek > 0
po 12 měsících, s vědomím, že 12 měsíců má sílu jen na odhalení hrubého selhání.

## Omezení

Výběr proudů podle minulého úspěchu (selection bias); P1 má jen 6,3 roku; krypto dny skládané do US dnů; EV_C
s kolaterálem úročeným T-billem (předpoklad); náklady přesunu mezi proudy aproximované; survivorship v ETF koši
(výzkum 19). Konzolový výpis na konci běhu spadl (np.int64 v `json.dumps`) až po zápisu `full.json`, který je úplný
a ověřený; rerun nebyl potřeba (§10).
