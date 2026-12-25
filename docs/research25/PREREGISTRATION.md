# Výzkum 25 – MTF counter-trend: long proti poklesu na 1h, když vyšší timeframy ukazují nahoru (pre-registrace)

Verze 1.0 · 2026-12-23 · Stav: **schváleno vlastníkem 2026-12-23, nic nespočítáno**. Po commitu verze 1.0 platí: každá změna = řádek
v §14 s důvodem a každá nová konfigurace = nový pokus v registru, zapsaný **před** výpočtem.
Navazuje na výzkumy 14 (MTF pullback BTC/ETH 1h, zamítnuto), 15, 16 (pullback rodina, zamítnuto) a 19 H2
(RSI(2) na ETF denně, prošlo in-sample).

## 1. Otázka

Když dva vyšší timeframy (**M**, **H**) ukazují nahoru a nejnižší (**L** = 1 h) jde dolů, vstoupit long
u supportu nebo po obratu na L a vybrat zisk podle jednoho z několika schémat výstupu (včetně částečného výběru).

**Má některá varianta po nákladech vyšší Sharpe než prostý long po celou dobu trendu vyšších timeframů (B_HTF),
průměrný obchod nad 95. percentilem náhodných vstupů ve stejném režimu se stejnou geometrií výstupu (B_RND)
a nad stejným vstupem bez filtru vyššího trendu (B_NOHTF)?**

Kontroly jsou závazné (rozhodnutí vlastníka 2026-12-23): výzkum 14 ukázal, že u téže myšlenky na BTC/ETH byl
celý edge ve vyšším trendu (B_HTF Sharpe 0,74 vs strategie 0,18) a 1h načasování nepřidalo nic.

## 2. Poctivá omezení předem

- **Apriorní očekávání:** u krypta negativní (výzkum 14 je skoro tatáž hypotéza, výzkumy 15/16 zamítnuty).
  U ETF otevřené: denní verze (výzkum 19 H2, RSI(2) nad SMA200) prošla in-sample, 1h verze na ETF nebyla
  testována nikdy. U jednotlivých akcií spíš negativní (mean reversion na akciích zamítly výzkumy 5 a 21).
- **Vývoj je explorace bez omezení** (rozhodnutí vlastníka): stovky variant, přidávání nových variant během
  vývoje je dovoleno. Každá jde do registru, takže N roste a DSR to započítá. Rozhoduje jen holdout.
- **Holdout není neviděný.** Krypto 2024–2026 použily výzkumy 14–17, 23 a Lab (výzkum 14 dokonce velmi
  podobné pravidlo). ETF a akcie 2023–2026 použily na denních datech výzkumy 1–22. Na 1h datech ETF a akcií
  nebylo počítáno nic. Holdout je „první aplikace těchto přesných pravidel“, ne čistý test. Kladný verdikt =
  kandidát na paper forward test (samostatná pre-registrace), ne důkaz.
- **Survivorship.** Krypto i akcie jsou vybrané podle dnešní známosti (SOL, NVDA, TSLA, META…). Absolutní
  výnosy jsou proto nadsazené. Kontroly B_HTF/B_RND/B_NOHTF běží na týchž aktivech, takže relativní srovnání
  je zkreslené méně; i tak to omezuje závěr.
- **Částečný výběr zisku edge nevytváří**, jen mění rozdělení výsledků. Vliv schématu výstupu se proto měří
  i na náhodných vstupech (§9), aby se oddělil od vstupu.
- **Zprávy:** deterministický kalendář makro událostí (FOMC, CPI, NFP) a earnings se backtestuje (§7).
  LLM sentiment ze zpráv (newslog) jde ověřit jen forward a do tohoto výzkumu nepatří; přijde až do paper
  testu, pokud se na něj dojde (rozhodnutí vlastníka: paper až po kladném holdoutu).
- **Jen long** (rozhodnutí vlastníka).

## 3. Univerzum a timeframy

Tři **knihy**, každá se vyhodnocuje samostatně (vlastní výběr, vlastní kritéria):

| Kniha | Aktiva | L / M / H | Data |
|---|---|---|---|
| **CRYPTO** | BTC, ETH, SOL, XRP, BNB (USDⓈ-M perpy) | 1h / 4h / 1d (UTC) | `binance_2026-10-03`, `perp_15m` převzorkováno na 1h, funding z `funding/` |
| **ETF** | SPY, QQQ, IWM, SMH, GLD, TLT, XLE | 1h / 1d / 1w | Alpaca Basic, SIP, `adjustment=all`, 30min bary → 1h RTH |
| **STOCKS** | NVDA, TSLA, AAPL, MSFT, META | 1h / 1d / 1w | jako ETF; earnings data z panelu `extra_earn8k` (Sharadar 8-K 2.02) |

- **1h RTH bary (ETF, akcie):** jen 9:30–16:00 ET, kotva 9:30: šest hodinových svíček 9:30–15:30 a poslední
  půlhodinová 15:30–16:00 (7 svíček denně). Mimo seanci se neobchoduje; výnos přes noc je v open první svíčky.
  Denní svíčka = agregace RTH svíček dne, týdenní = agregace týdne (končí posledním obchodním dnem týdne).
- **Krypto:** 4h a 1d svíčky zarovnané na UTC (00, 04, …), převzorkované z 1h.
- **Point-in-time:** v 1h svíčce *t* se používají jen **uzavřené** svíčky M a H (poslední M/H svíčka, která
  skončila nejpozději s koncem *t*). Rozestavěná M/H svíčka se nepoužívá.
- Chybějící 1h svíčka: close se přenese, v ní se nevstupuje.

## 4. Etapy

| Kniha | Vývoj | Holdout | Podúseky holdoutu |
|---|---|---|---|
| CRYPTO | 2020-01-01 → 2023-12-31 | 2024-01-01 → 2026-09-30 | 2024-01..2025-04 / 2025-05..2026-09 |
| ETF, STOCKS | 2016-01-04 → 2022-12-31 | 2023-01-03 → 2026-09-25 | 2023-01..2024-10 / 2024-11..2026-09 |

Rozběh indikátorů se bere z dat před začátkem etapy (signál jen při plně definovaných indikátorech). Aktivum
vstupuje do knihy, když má definované všechny indikátory (SOL od ~2020-11, ETF a akcie efektivně od ~2017-01
kvůli týdenní SMA50). Holdout chrání trezor `runs/vault_r25/` (hranice pro každou knihu, zámek metodiky,
jedno otevření). Konec 2026-09 je kvůli earnings datům (Sharadar končí 2026-09-25) a snapshotu Binance.

## 5. Pravidla (vše z dat uzavřených do konce 1h svíčky *t*; rozhodnutí po close *t*)

**Společné konstanty (pevné, mimo mřížku).** `ATR` = průměr true range 14 posledních 1h svíček. `buf = 0,25·ATR`.
Minimální riziko `0,5·ATR` (bližší stop se posune na `vstup − 0,5·ATR`). Okno připravenosti `K = 6` svíček.
Max. doba držení `T_max`: CRYPTO 120 svíček (5 dní), ETF/STOCKS 35 svíček (5 obchodních dní).

**Režim vyššího trendu H (musí platit na M i na H současně):**

| Kód | Pravidlo |
|---|---|
| `H1 SMA` | close > SMA(50) |
| `H2 EMA` | EMA(20) > EMA(50) |
| `H3 MOM` | close / close[−20] − 1 > 0 |

**Protipohyb na L (1h), C:**

| Kód | Pravidlo |
|---|---|
| `C1 TREND` | EMA(20) < EMA(50) na 1h |
| `C2 SHOCK` | `z = ln(c_t / c_{t−6}) / (σ·√6) ≤ −1,5`, σ = sm. odchylka 1h log výnosů za posledních 240 (CRYPTO) / 140 (ETF, STOCKS ≈ 20 dní) svíček |
| `C3 RSI` | RSI(14) na 1h < 30 |

**Připravenost (armed)** v *t*: H platí v *t* a C platilo v některé z posledních K svíček (včetně *t*).

**Spoušť S a stop (support):**

| Kód | Spoušť v *t* (při armed) | Stop |
|---|---|---|
| `S1 NOW` | první svíčka, kdy C začne platit (C[t] a ne C[t−1]) | `close_t − 2·ATR` |
| `S2 PIVOT` | support = poslední potvrzené 1h swing low (fraktál 3 svíčky z každé strany, potvrzení 3 svíčky po něm) pod close; `low_t ≤ support + 0,1·ATR` a `close_t > support` | `min(low_t, support) − buf` |
| `S3 PDL` | support = low předchozího dne (CRYPTO UTC den, ETF/STOCKS RTH den); stejný dotyk a návrat jako S2 | `min(low_t, support) − buf` |
| `S4 REV` | `close_t > high_{t−1}` (první obrat na 1h) | `min(low_{t−5..t}) − buf` |

**Výstup E** (`risk = vstup − stop`, cíl `= vstup + R·risk`, R ∈ {1,5; 2; 3}):

| Kód | Pravidlo | Variant |
|---|---|---|
| `E0 FULL` | celá pozice na cíli nebo stopu | 3 (R) |
| `E1 THIRD` | 1/3 ven na `vstup + (R/3)·risk` (první třetina cesty k cíli), zbytek na cíli / původním stopu | 3 (R) |
| `E2 THIRD_BE` | jako E1, po prvním výběru se stop zbytku posune na vstupní cenu | 3 (R) |
| `E3 HALF_TRAIL` | 1/2 ven na +1R, zbytek bez cíle s trailing stopem `max close od vstupu − 2·ATR_vstup` (nikdy pod původním stopem) | 1 |
| `E4 LADDER` | 1/3 na +1R, 1/3 na +2R, 1/3 na +3R, původní stop pro zbytek | 1 |
| `E5 TIME` | bez cíle, jen původní stop a výstup za close po T_max (kontrola schémat) | 1 |

Všechna schémata navíc končí nejpozději za close svíčky T_max po vstupu.

**Mřížka:** 3 H × 3 C × 4 S × 12 E = **432 konfigurací na knihu** (1 296 celkem). Další varianty přidané během
vývoje se zapisují do registru dané knihy.

## 6. Obchod

- Plnění za **open svíčky *t*+1** (u ETF/akcií po poslední svíčce dne = open dalšího dne, včetně gapu).
- Stop a cíle se hlídají od svíčky vstupu. Ve stejné svíčce má **stop přednost** před cílem i částečným výběrem.
  Gap přes stop se plní za open. Cíl/částečný výběr = limit: plní se za svou cenu, nebo za open, pokud je open za
  ním. Trailing stop a posun na breakeven platí od další svíčky.
- Signál se zahodí, pokud stop leží nad plněním. Na aktivum a variantu nejvýš jedna pozice; signály během pozice
  se ignorují.
- **STOCKS:** povinně se nevstupuje v posledních 5 obchodních dnech před earnings (8-K 2.02) ani v den po nich,
  takže žádný obchod nedrží přes výsledky. Platí ve všech variantách i kontrolách knihy STOCKS.
- **Velikost:** každé aktivum je rukáv s 1/N kapitálu knihy; pozice = 100 % rukávu (bez páky), částečné výstupy
  zmenšují expozici. Volná hotovost nenese nic. Denní výnos knihy = průměr denních výnosů rukávů. Sharpe =
  denní výnosy × √365 (CRYPTO) / √252 (ETF, STOCKS).
- **Náklady na stranu, z nominálu každého plnění (včetně částečných):** CRYPTO 7,5 bps (taker 5 + skluz 2,5)
  + skutečný funding přes vypořádání během držení; ETF 2 bps; STOCKS 3 bps. Zátěž ×2.

## 7. Druhá vrstva: kalendář událostí a ML (jen na vybraných variantách)

Po výpočtu mřížky na vývoji se pro každou knihu vezme **5 nejlepších konfigurací** podle vývojového Sharpe
(mezi těmi, které mají ≥ 100 obchodů) a ke každé se přidají dvě varianty (10 pokusů na knihu, zapsané před
výpočtem):

- **`EVT` – kalendář událostí.** Nevstupuje se v den zveřejnění FOMC statementu, CPI a NFP ani v obchodní den
  před ním (data podle ET). Otevřené pozice běží dál. Zdroj: historické kalendáře Fedu a BLS, uložené jako
  `docs/research25/data/events.json` (commit před výpočtem, s odkazy na zdroj).
- **`ML` – meta-labeling.** Pravidlo generuje obchody, LightGBM (pevné hyperparametry: 200 stromů, hloubka 3,
  learning rate 0,05, min. 20 vzorků v listu) predikuje `P(čistý výsledek obchodu > 0)`. Obchod se vezme, když
  `p >` podíl kladných obchodů v trénovacích datech. Featury (všechny k close *t*): vzdálenost close od SMA50
  na M a H v ATR, sklon EMA50 na M a H, z-skóre 6 a 24 svíček na L, RSI(14) na L, ATR/close, vzdálenost
  k supportu v ATR, risk v ATR, hodina dne, den v týdnu, dní do nejbližší události z `events.json`, výnos B_HTF
  aktiva za posledních 20 dní. Vývoj: rozšiřující se okno s ročním přetrénováním, purge = T_max; první rok
  vývoje slouží jen k tréninku (vývojové metriky ML varianty se počítají od druhého roku a srovnávají se
  s pravidlem na stejném období). Pro holdout se model natrénuje na celém vývoji a zmrazí.

## 8. Kontroly a benchmarky

- **B_HTF(H):** long v každém aktivu, kdykoli platí režim H (vstup open *t*+1 po prvním splnění, výstup open
  *t*+1 po prvním nesplnění), stejné rukávy, náklady a u STOCKS stejný earnings filtr. Jeden pro každé H.
- **B_RND (500 běhů, seed 0..499):** pro každý obchod varianty náhodná vstupní svíčka **téhož aktiva ve
  stejném kalendářním měsíci**, ve které platí H, se stejným rizikem v násobcích ATR a stejným schématem
  výstupu. Náhodné obchody se navzájem neblokují (poučení z výzkumu 23). Statistika = průměrný čistý obchod
  (% nominálu). `p = (1 + #{běhy ≥ varianta}) / 501`.
- **B_NOHTF:** stejné C, S a E bez podmínky H. Statistika = průměrný čistý obchod.
- **B_HOLD:** rovné váhy buy & hold aktiv knihy (popisně).

## 9. Vývoj (explorace)

1. Spočítat celou mřížku (§5) pro všechny tři knihy na vývojových datech, s kontrolami pro každou variantu.
2. **Vliv výstupu odděleně:** pro každé schéma E průměrný čistý obchod na B_RND vstupech (bez vlivu spouště).
   Ukazuje, jestli částečný výběr sám něco přidává.
3. Druhá vrstva (§7).
4. Vlastník smí během vývoje přidávat varianty (zápis do registru před výpočtem).
5. **Výběr kandidátů pro holdout:** pro každou knihu nejvýš **2 kandidáti**: nejlepší čistě pravidlová
   konfigurace a nejlepší varianta druhé vrstvy, pokud je lepší než její základ. Kandidát musí na vývoji splnit
   **bránu**: Sharpe > 0, ≥ 100 obchodů, průměrný čistý obchod > 0, Sharpe > B_HTF(H), B_RND p ≤ 0,10,
   průměrný obchod > B_NOHTF. Kniha bez kandidáta holdout neotevře.
6. Seznam kandidátů a jejich přesná pravidla se zapíšou do `docs/research25/CANDIDATES.md`, commitnou a zamknou
   (otisk metodiky v trezoru) **před** otevřením holdoutu.

## 10. Kritéria holdoutu (pro každého kandidáta)

1. Sharpe > 0 a 90% interval průměrného čistého obchodu (týdenní blokový bootstrap, 2000, seed 0) celý nad 0.
2. Sharpe > Sharpe B_HTF(H) na holdoutu.
3. B_RND p ≤ Holmova hranice (α = 0,05 přes všechny kandidáty všech knih, nejvýš 6).
4. Průměrný čistý obchod > B_NOHTF.
5. Sharpe > 0 při nákladech ×2.
6. Sharpe > 0 v obou podúsecích holdoutu.
7. Průměrný čistý obchod > 0 alespoň na 60 % aktiv knihy (CRYPTO a STOCKS ≥ 3 z 5, ETF ≥ 5 ze 7).

**Verdikt:** splní všech 7 → **kandidát na paper forward test** (samostatná pre-registrace; tam přibudou i
varianty se zprávami z newslogu). Jinak zamítnuto. DSR s N podle registru knihy (a kumulativně za krypto
s výzkumy 14–17, 23) se reportuje, verdikt nemění.

## 11. Robustnost (popisně, verdikt nemění)

Všechny konfigurace na holdoutu po otevření (heatmapy H × C × S), plnění o svíčku později, hrubé výsledky,
rozpad podle roku, aktiva, hodiny vstupu, typu výstupu (stop / cíl / částečně / čas) a podle režimu volatility
(tercily ATR/close).

## 12. Dashboard

Statická stránka `/mtf/` na portálu (denking.dev, generuje `scripts/r25_report.py`, instalace skriptem
`portal/install_mtf.sh` se sudo vlastníkem):

- **Backtest – vývoj:** tabulka všech variant podle knihy (Sharpe, CAGR, max. propad, obchody, win rate,
  průměrný obchod v % a v R, B_HTF, B_RND p, B_NOHTF, DSR), heatmapy H × C × S, srovnání schémat výstupu
  (strategie vs náhodné vstupy), equity křivky nejlepších variant proti B_HTF a B_HOLD, seznam obchodů.
- **Backtest – holdout:** po jediném otevření, kritéria §10.
- **Paper:** záložka připravená jako prázdná, plní se až po kladném verdiktu a nové pre-registraci.

## 13. Implementace

- `src/qlab/research25/`: `alpaca` (stahování 30min barů, stránkování, limit 200 volání/min), `bars`
  (RTH 1h, převzorkování M/H, krypto 15m → 1h), `features` (H, C, S, ATR, swing low), `engine` (event-driven
  1h simulátor s částečnými výstupy, breakeven a trailing stopem), `nulls` (B_HTF, B_RND, B_NOHTF), `layer2`
  (EVT, ML), `evaluate`, `report`.
- Skripty: `r25_download_alpaca.py`, `r25_build.py`, `r25_dev.py`, `r25_layer2.py`, `r25_final.py freeze|run`,
  `r25_report.py`.
- Testy `tests/test_research25.py`: point-in-time všech signálů (oříznutí budoucnosti nemění minulé signály,
  rozestavěná M/H svíčka se nepoužívá), engine na ručních scénářích (stop před cílem ve stejné svíčce, gap přes
  stop, částečný výběr, breakeven, trailing, náklady na každé plnění), nula zachovává počty, aktiva, měsíce
  a riziko v ATR, RTH agregace na ručně spočítaném dni.
- Registry `runs/registry/research25_{crypto,etf,stocks}.sqlite`. Klíč Alpaca v `~/.config/alpaca/env`
  (mimo repozitář).
- Audit dat `docs/research25/DATA_AUDIT.md` (mezery, duplicity, OHLC konzistence, porovnání denních close
  z Alpaca s Sharadar SEP na vývoji).

## 14. Změny po verzi 1.0

| Datum | Změna | Důvod |
|---|---|---|
| 2026-12-23 | Pořadí prací: kniha CRYPTO se implementuje a počítá jako první, ETF a STOCKS po dodání klíče Alpaca. Pravidla beze změny. | Klíč Alpaca zatím neexistuje (vlastník zakládá účet). Knihy se vyhodnocují samostatně (§3), takže pořadí výběr neovlivní. Holmova hranice §10 se počítá až přes kandidáty všech knih, holdout se proto otevře najednou pro všechny knihy. |
| 2026-12-23 | **CRYPTO vývoj (§9 kroky 1–2): 0 ze 432 variant prošlo bránou.** Rozhodla podmínka Sharpe > B_HTF: nejlepší varianta `H3_C2_S1_E5` 1,16, B_HTF 1,45–1,56 (H3/H1), B_HOLD 1,36. Sharpe > 0 má 71 variant, B_RND p ≤ 0,10 má 52 (hlavně spoušť S1 se stopem a cílem, p 0,002–0,008), průměr > B_NOHTF 130. Schémata výstupu: na náhodných vstupech dávají E0–E4 −17 až −24 bp na obchod, E5 (jen čas) +17 bp, a rozdíl strategie − náhoda je u částečných výběrů stejný nebo horší než u celé pozice. | `results/dev_crypto.json` (commit kódu 3c4e10694, 79 s, 500 náhodných běhů). Před registrací mřížky proběhl smoke běh 6 variant téže mřížky (H1_C2_S1/S4 × E0_R2/E1_R2/E5) se scratch registrem; viděl vývojová data, všech 6 je v registrované mřížce, takže N se nemění. Druhá vrstva (§7) a výběr kandidátů zbývají; EVT čeká na data (ALFRED `downloaddates` z tohoto serveru 2026-12-23 neodpovídá). |
| 2026-12-24 | **Upřesnění dat ETF a STOCKS (před výpočtem obou knih):** (1) seance podle kalendáře Alpaca (`/v2/calendar`); zkrácený den (13 dní na vývoji, konec 13:00) má 4 svíčky 9:30, 10:30, 11:30 a půlhodinovou 12:30–13:00, after-hours bary se zahazují; (2) 1h svíčka je `real`, jen když existují obě její 30min svíčky (u poslední půlhodinové jedna), jinak se v ní nevstupuje, prázdná svíčka přenáší close; (3) týden = kalendářní týden od pondělí, týdenní svíčka končí posledním obchodním dnem týdne; (4) earnings blackout blokuje plnění (open *t*+1) v obchodních dnech E−5 … E+1 včetně dne E (8-K podaný v neobchodní den patří k dalšímu obchodnímu dni); B_HTF je ve stejných dnech bez pozice a B_RND losuje jen z povolených svíček; (5) snapshot `alpaca_2026-12-24`: SIP, `adjustment=all`, 30min bary 2016-01-04 … 2026-09-25. | Pre-registrace tyto detaily neurčila. Bod (4): text „ani v den po nich, takže žádný obchod nedrží přes výsledky“ vyžaduje zablokovat i den E, protože vstup v den E by držel přes výsledky vyhlášené po close. Známé omezení: neplánované 8-K 2.02 (např. NVDA 2019-01-28, předběžné výsledky) nejsou předem známé, blackout tedy u nich vidí dopředu; týká se stejně všech variant i kontrol knihy STOCKS. |
| 2026-12-24 | **Upřesnění druhé vrstvy (§7) před jejím výpočtem:** (1) `events.json` z ALFRED (rid 10 CPI, rid 50 NFP) a federalreserve.gov; ALFRED vrací i data čistě revizních vintage (sezónní faktory CPI v únoru, benchmarkové revize NFP), v měsíci se dvěma daty zůstává u CPI pozdější a u NFP dřívější datum, vyřazená data jsou v souboru (8 CPI, 3 NFP); (2) EVT blokuje plnění (open *t*+1), jehož datum v New Yorku je den události nebo obchodní den NYSE před ním, u CRYPTO stejně (kalendář NYSE z `alpaca_2026-12-24`); B_RND u EVT losuje jen z povolených svíček, B_HTF je beze změny; (3) ML featury: vzdálenost od SMA50 = (close − SMA50 uzavřených M/H svíček)/ATR, sklon EMA50 = EMA50 poslední uzavřené M/H svíčky / předchozí − 1, z-skóre = log výnos za 6 / 24 svíček / (σ·√k) se σ z C2, vzdálenost k supportu = (close − pivot support S2)/ATR pro všechny spouště, risk = max((close − stop)/ATR, 0,5), hodina = UTC (CRYPTO) / New York (RTH), dny do nejbližší budoucí události (kalendářní), výnos B_HTF za posledních 20 dní = součet P&L B_HTF(H) za 480 / 140 svíček; (4) „první rok vývoje“ = první kalendářní rok, ve kterém má pravidlo obchody (u ETF a STOCKS kvůli rozběhu týdenní SMA50 až 2017); trénink pro rok Y = obchody pravidla se signálem nejméně T_max svíček před první svíčkou Y a výstupem před ní; (5) má-li trénink méně než 50 obchodů nebo jen jednu třídu, bere se v daném roce každý signál; (6) LightGBM navíc `random_state=0, deterministic=True, n_jobs=1` kvůli reprodukovatelnosti. | Pre-registrace tyto detaily neurčila. Body (1)–(6) jsou zapsané dřív, než se druhá vrstva spočítala (commit s kódem `layer2`). |
| 2026-12-24 | **ETF a STOCKS vývoj (§9 kroky 1–2) a druhá vrstva všech knih (krok 3).** ETF: bránou prošly 3 ze 432 (`H3_C1_S4_E3` 0,58, `H3_C2_S4_E5` 0,56, `H3_C2_S4_E3` 0,53; B_HTF H1/H2/H3 0,61/0,82/0,52, B_HOLD 0,77), všechny přes slabý B_HTF(H3). STOCKS: 0 ze 432, rozhodla opět podmínka Sharpe > B_HTF (nejlepší `H1_C1_S3_E5` 0,60, B_HTF 0,69–0,87, B_HOLD 1,01). Druhá vrstva: CRYPTO 0/10, STOCKS 0/10, ETF 4/10 (`H3_C1_S4_E3+EVT` 0,78, `H3_C2_S4_E5+EVT` 0,72, `H2_C1_S4_E3+ML` 0,97 proti pravidlu 0,74 a B_HTF(H2) 0,88 na 2017–2022, `H3_C1_S4_E3+ML` 0,56). Kandidáti podle §9.5 jsou v `CANDIDATES.md`: ETF-R `H3_C1_S4_E3` a ETF-ML `H2_C1_S4_E3+ML`. CRYPTO a STOCKS holdout neotevřou. | `results/dev_etf.json`, `dev_stocks.json`, `layer2_{crypto,etf,stocks}.json` (commit kódu fe4580923). U ML ETF je rok 2017 bez modelu (trénink prázdný po purge, §14 bod 5), vývojový Sharpe ML je proto směs pravidla (2017) a modelu (2018–2022). Před otevřením holdoutu proběhl suchý běh `r25_final.py` na vývojových datech (scratch trezor a registr, holdout nahrazen obdobím 2020–2022); ověřil jen kód, výběr neovlivnil. |
| 2026-12-24 | **Rozšíření mřížky „X“ (§9.4, požadavek vlastníka před zmrazením; nic z toho není spočítané).** Nové kódy, všechno ostatní podle §5–§8: **H4 STRICT** = H1 ∧ H2 ∧ H3 na M i H; **H5 HONLY** = H1 jen na H (1d krypto / 1w ETF a akcie), M se nepoužívá (test předpokladu „tři timeframy“). **C4 RSI2** = RSI(2) na 1h < 10; **C5 DD** = `close_t ≤ max(close_{t−23..t}) − 3·ATR_t`; **C6 DOWN3** = `c_t < c_{t−1} < c_{t−2} < c_{t−3}`. **S5 HAMMER** = `h_t > l_t` a `(c_t − l_t)/(h_t − l_t) ≥ 0,6`, stop `l_t − buf`; **S6 RECLAIM** = `c_t > EMA20_t` a `c_{t−1} ≤ EMA20_{t−1}` na 1h, stop `min(low_{t−5..t}) − buf`. Výstupy s dlouhým držením `T_long` = 720 svíček CRYPTO (30 dní) / 140 ETF a STOCKS (20 obchodních dní): **E6 REGIME** = bez cíle, původní stop, výstup za open *t*+1 po close *t*, ve kterém režim H přestal platit (jako B_HTF); **E7 TRAIL3** = celá pozice s trailing stopem `max close od vstupu − 3·ATR_signálu` (nikdy pod původním stopem); **E8 HALF_REGIME** = 1/2 na +1R, zbytek jako E6; **E9 HALF_TRAIL_LONG** = E3 s `T_long`. Další částečný výběr s `T_max`: **E10 HALF_BE** = 1/2 na +1R, pak stop zbytku na vstupní cenu, zbytek na cíli R ∈ {2; 3}. Mřížka X = všechny kombinace 5 H × 6 C × 6 S × 18 výstupů = 3 240 na knihu **bez** 432 původních, tj. **2 808 nových pokusů na knihu**, zapsaných do registru před výpočtem. Kontroly: B_HTF(H4), B_HTF(H5) jako v §8; B_RND losuje ze svíček s režimem téhož H a u E6/E8 používá týž výstup podle režimu; **B_NOHTF u E6/E8 výstup podle režimu nemá** (vstupy mimo režim by se zavřely hned další svíčku), končí jen stopem, částečným výběrem nebo `T_long`. STOCKS: kvůli `T_long` se každá pozice (ve všech variantách i kontrolách) zavře nejpozději za close poslední svíčky obchodního dne před dnem E; u původních výstupů s `T_max` 35 svíček to nikdy nenastane (vstup nejdřív v E−6), jejich výsledky se nemění. **Druhá vrstva X:** 5 nejlepších nových konfigurací knihy podle vývojového Sharpe (≥ 100 obchodů), každá + EVT, + ML a + EVT+ML (ML trénované na obchodech pravidla s EVT), 15 pokusů na knihu; purge ML = držení varianty (`T_max` nebo `T_long`). **Výběr kandidátů (§9.5) se počítá přes původní i rozšířenou mřížku a obě druhé vrstvy**, stále nejvýš 2 na knihu a Holm přes nejvýš 6. Současné `CANDIDATES.md` se po výpočtu přepíše. | Vlastník chce před zmrazením víc variant (§9.4 to dovoluje). Poctivě: část nápadů už vidí výsledky vývoje (E6/E8 vychází z toho, že na vývoji vyhrává prosté držení trendu B_HTF; H5 z otázky, jestli prostřední timeframe něco přidává). N v registru vzroste z 442 na ~3 265 na knihu, DSR to započítá; nejlepší vývojová varianta bude o to víc přeučená a rozhoduje jen holdout. |
| 2026-12-24 | **Oprava předchozího řádku (vynucený výstup STOCKS) a smoke běh X.** Tvrzení „u původních výstupů s `T_max` to nikdy nenastane“ neplatí úplně: když je mezi E−6 a E−2 zkrácený obchodní den (Štědrý den), drží obchod s vstupem pozdě v den E−6 35 svíček až do open dne E. V regresním přepočtu původní mřížky (všech 432 variant, 500 běhů) se proto nezměnil žádný obchod pravidla ani B_HTF v žádné knize. Změnilo se jen B_RND p u 10 variant STOCKS o +0,002 (jeden z 500 náhodných běhů obsahoval takový obchod TSLA 2020-12-23 nebo AAPL 2018-12-21), žádná nepřekročila hranici 0,10, takže brána zůstává 0/432. Uložené `dev_stocks.json` se nepřepočítává. Holdout a mřížka X běží s opraveným kódem, který §6 („žádný obchod nedrží přes výsledky“) dodržuje i v tomto případě. Smoke běh X: 66 variant mřížky X (H1/H5 × C2/C5 × S1/S4/S6 × E0_R2/E1_R2/E5/E6/E7/E10_R3) se scratch registrem, 50 běhů na knihu, viděl vývojová data; všech 66 je v registrované mřížce X, takže N se nemění. | Regresní kontrola po změně engine (`sim_trade` s `xoff`/`fclose`). |
| 2026-12-24 | **Výsledky rozšíření X (vývoj a druhá vrstva X) a noví kandidáti.** Bránou prošlo: CRYPTO 0/2 808 (nejlepší `H4_C4_S1_E6` 1,64, B_HTF(H4) 1,73, B_HTF H1–H5 1,45–1,73), ETF 76/2 808 (B_HTF H4 0,43, H5 0,97), STOCKS 58/2 808 (B_HTF H4 0,65, H5 0,99, B_HOLD 1,01). Druhá vrstva X: CRYPTO 2/15, ETF 4/15, STOCKS 4/15. Výběr podle §9.5 přes obě mřížky a obě druhé vrstvy (skript `r25_candidates.py`): CRYPTO-EVTML `H3_C2_S1_E6+EVT+ML` 2,06 (2021–2023), ETF-R `H5_C1_S6_E6` 0,98, ETF-EVT `H5_C3_S2_E6+EVT` 1,11, STOCKS-R `H2_C6_S4_E7` 1,09, STOCKS-EVTML `H2_C6_S4_E7+EVT+ML` 1,35 (2017–2022). Dosavadní kandidáti ETF `H3_C1_S4_E3` a `H2_C1_S4_E3+ML` tím vypadli; `CANDIDATES.md` a `candidates.json` jsou přepsané. Holm přes 5 kandidátů. | `results/dev_x_{crypto,etf,stocks}.json`, `layer2_x_*.json` (commit kódu d32ca7164, 500 náhodných běhů). Před zápisem kandidátů proběhl suchý běh `r25_final.py` na vývojových datech se scratch trezorem, registrem a cestou k modelům (holdout nahrazen roky 2020–2022, u krypta 2022–2023); ověřil cestu EVT+ML a počty trénovacích obchodů modelů, výběr neovlivnil. Skutečný trezor `runs/vault_r25/` neexistuje, nic není zmrazené. |
| 2026-12-25 | **Verdikt holdoutu (§10): zamítnuto, 0 z 5 kandidátů.** Se souhlasem vlastníka byla metodika zmrazena (`scripts/r25_final.py freeze`, hash `71caf5dbdfcb1e053ffb1a37940541fd348a0dc89b6f5c7f55df646f8c54bb6b`, commit 5e7b46521, ML modely CRYPTO-EVTML na 436 a STOCKS-EVTML na 646 vývojových obchodech). Holdout všech tří knih byl otevřen jednou (`run`, bez opakování). CRYPTO-EVTML Sharpe −0,10 (1/7). ETF-R 1,02 vs B_HTF(H5) 1,35 (5/7, neprošla 2 a 4). ETF-EVT 0,59 (3/7). STOCKS-R 1,35 vs B_HTF(H2) 1,21 (6/7, neprošla jen 4: průměr 56,7 bp vs B_NOHTF 69,1 bp). STOCKS-EVTML 0,76 (3/7). Kritérium 4 neprošel žádný kandidát. B_HOLD na holdoutu: CRYPTO 0,77, ETF 1,62, STOCKS 1,72. DSR (N = 3 265): STOCKS-R 0,62, ETF-R 0,43, ostatní ≤ 0,20. Paper test se nespouští. Equity a obchody kandidátů pro dashboard (`holdout_series.json`) spočítány ve stejné zalogované relaci (`r25_report.py --holdout-series`). Podrobně `REPORT.md`, `results/final.json`. | Pre-registrace §10 (verdikt jen při 7 ze 7). |
| 2026-12-25 | **Post-hoc P1 „bez filtru vyšších TF“ na spotřebovaném holdoutu (požadavek vlastníka po verdiktu; nic z toho není spočítané).** Verdikt výzkumu 25 to nemění. Holdout už viděl agregáty B_NOHTF 5 kandidátů (např. STOCKS-R bez filtru 69 bp), takže výsledek je jen popisný; potvrdit ho může jen forward test. Varianty: **H0** = žádná podmínka vyšších TF (jen `avail`, stejný začátek vzorku jako H1–H5) × C1–C6 × S1–S6 × 18 výstupů = 648 na knihu, všechny tři knihy, náklady a blackout podle §6. E6/E8 bez režimu nemají výstup režimem (jako B_NOHTF). Kontroly: B_RND bez režimu (500 běhů, vstup kdykoli ve stejném aktivu a měsíci se stejným rizikem v ATR a výstupem), **B_HOLD jako hlavní benchmark** (B_HTF bez režimu nedává smysl; B_HTF H1–H5 se reportuje). **Krok A (bez výběru, pevně dané):** pravidla 4 kandidátů bez filtru a bez EVT/ML: `H0_C2_S1_E6` (CRYPTO), `H0_C1_S6_E6`, `H0_C3_S2_E6` (ETF), `H0_C6_S4_E7` (STOCKS). Kritéria jako §10, jen bod 2 je Sharpe > B_HOLD a bod 4 je nahrazen popisem rozdílu proti verzi s filtrem: (1) Sharpe > 0 a 90% CI průměru > 0, (2) Sharpe > B_HOLD, (3) B_RND p ≤ Holm přes 4, (5) Sharpe > 0 při nákladech ×2, (6) oba podúseky > 0, (7) průměr > 0 na ≥ 60 % aktiv. **Krok B (výběr na vývoji):** v každé knize nejlepší H0 varianta podle vývojového Sharpe, která na vývoji splní Sharpe > 0, ≥ 100 obchodů, průměr > 0, B_RND p ≤ 0,10 a Sharpe > B_HOLD; na holdoutu stejná kritéria jako krok A, Holm přes kandidáty kroku B. **Krok C (popisně):** párové srovnání H0 proti H1–H5 se stejným C, S, E na vývoji i holdoutu (podíl, kdy H0 má vyšší Sharpe a vyšší průměr). Konfigurace se zapíšou do registru knihy (N roste o 648). Data holdoutu se načtou mimo zalogovanou relaci (`_load` bez `check_final_session`, trezor už je spotřebovaný); každé čtení se zapíše do `runs/vault_r25/<kniha>/posthoc.log`. Skript `scripts/r25_posthoc.py`, výstup `results/posthoc_h0.json`. | Vlastník chce vědět, jestli hodinový pokles na akciích bez filtru obstojí na holdoutu. |
| 2026-12-25 | **Výsledek post-hoc P1 (popisně, verdikt výzkumu beze změny).** Krok A: `H0_C6_S4_E7` (STOCKS) holdout Sharpe 1,58 vs B_HOLD 1,72, průměr 69,1 bp vs B_RND medián 20,4 bp (p 0,002), CAGR 31 %, max. propad 16 %, 5/6 (neprošel jen B_HOLD; na vývoji 0,89 vs 1,01). `H0_C1_S6_E6` (ETF) 1,13 vs 1,62, 5/6. `H0_C3_S2_E6` 0,65, 4/6. `H0_C2_S1_E6` (CRYPTO) 0,24, 2/6. Krok B: CRYPTO 0 variant prošlo vývojovou bránou; ETF `H0_C6_S6_E0_R3` 1,34 (4/6, B_HOLD a Holm); STOCKS `H0_C6_S6_E2_R3` 1,34 (4/6, B_HOLD a Holm). Krok C: na holdoutu má H0 vyšší Sharpe než H1–H5 v 76–96 % párů (ETF, STOCKS), na vývoji ve 37–76 %. B_HOLD na holdoutu překonalo 0/648 H0 variant ETF a 16/630 STOCKS. Závěr: načasování vstupu proti náhodnému vstupu je robustní (vývoj i holdout), samostatná strategie ale s držením nevyhrává ani v jednom úseku. Podrobně `REPORT.md`. | Popis výsledku post-hoc P1. |
