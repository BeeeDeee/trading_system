# strategy_backtester_2026_sep

Lokální výzkumný framework pro poctivé vyhodnocení systematických long-only strategií na denních
datech amerických akcií a ETF (Sharadar, snapshot 2026-09-25).

**Stav: projekt uzavřen (2026-09-27), výzkumy 8–11 doplněny 2026-10-03, výzkumy 13–17 2026-10-04 až 2026-10-14.** Čtrnáct uzavřených pre-registrovaných výzkumů (výzkumy 12 a 17 čekají na forward test), dvanáct negativních výsledků
a jedna sada praktických závěrů pro pasivní portfolio.

## Závěr v jedné větě

Žádná z testovaných aktivních strategií po nákladech a pod poctivou validací nepřekonala
jednoduché pasivní portfolio; u pasivního portfolia na většině pravidel prakticky nezáleží –
rozhoduje zvolený podíl akcií, nízké náklady a disciplína.

## Výsledky

| Výzkum | Otázka | Výsledek |
|---|---|---|
| **1 – výběr akcií** | Překoná ansámbl strategií nad likvidními US akciemi (momentum, trend, breakout, reversal, low-vol, režim trhu; 3 027 kandidátů, walk-forward výběr) pasivní investici? | **Ne.** Ve vývoji (2005–2019) low-vol ansámbl Sharpe 0,93 vs. SPY 0,49, ale na předem uzamčeném holdoutu **2020–2026 CAGR 2,4 % vs. SPY 15,5 %**, Sharpe 0,01. Hypotéza zamítnuta. |
| **2 – třídy aktiv** | Překoná alokace přes 9 ETF (inverzní volatilita + trendový filtr na každé třídě) portfolio 60/40? | **Ne.** 2010–2026 Sharpe 0,52 vs. 0,85, rozdíl statisticky významně záporný; robustní na náklady, záměnu ETF i délku trendu. |
| **3 – pasivní pravidla** | Záleží na frekvenci rebalance, podílu akcií, zahraničních akciích, typu dluhopisů, zlatu? | Rebalance, typ dluhopisů a zahraničí: **bez významného rozdílu**. Podíl akcií: věc rizikové preference. Zlato 5–10 %: **významně vyšší Sharpe** (+0,04–0,07), s výhradou mimořádného období pro zlato. |
| **4 – aktivace rodin** | Dokáže meta-vrstva (režimy, momentum strategií, LightGBM, ridge) nad 87 strategiemi z 25 rodin poznat, kterou rodinu kdy aktivovat, a překonat trh i držení všech rodin najednou? | **Ne.** 2006–2026 primární LightGBM Sharpe 0,52 vs SPY 0,56 (CAGR 13,5 % vs 11,1 %, ale propad 73 %); veškerý náskok jen v 2020–2026, 2006–2019 výrazně pod SPY. Rank IC 0,034, k překonání trhu by bylo potřeba ~0,05, k „výraznému“ ~0,12. Oracle top-5 má Sharpe 3,4, ale tento potenciál je nepředvídatelný. |
| **5 – STR-TF** | Vydělává krátkodobý reversal s trendovým filtrem (z-skóre poklesu vůči volatilitě, vstup na open, výstup nad SMA) po nákladech? | **Ne.** Vývoj 1999–2014 Sharpe 1,02, ale DSR 0,52 (N = 993) a výběr je izolovaná špička; validace 2015–2019 **Sharpe 0,32**, 53 % zisku z let 1999–2002. Zamítnuto 4 ze 7 kritérií. |
| **6 – STR-TF při vysokém VIX** | Vydělává reversal, pokud se vstupuje jen při VIX > 25 (Nagel 2012)? | **Ne jako strategie** (DSR 0,0006, CAGR 3 %, investováno 9 % času). **Efekt ale vypadá reálně:** brána obrací čistý výnos na obchod z −2 na +54 bps, stabilně ve všech podúsecích 2003–2026 a rostoucí s prahem. Výzkum 7 ale ukázal, že jde hlavně o odraz celého trhu po vysokém VIX. |
| **7 – SPY + VIX rukáv** | Překoná SPY portfolio, které při VIX > 25 přesune část kapitálu do reversal pozic? | **Ne.** 2003–2026 Sharpe 0,686 vs. SPY 0,685, aktivní výnos +0,25 % p. a. při tracking erroru 6 %, při nákladech ×2 −1,3 p. b. p. a. Zisk rukávu ve výzkumu 6 byl odraz trhu po vysokém VIX, ne výběr akcií. 0 ze 4 kritérií. |
| **8 – funding carry (krypto)** | Vydělává delta-neutrální long spot + short perp na Binance po nákladech víc než T-bill (2023–2026, pre-registrováno, jednou otevřený holdout)? | **Ne.** Ve vývoji 2020–2022 +12 % nad T-bill (Sharpe 8), na holdoutu **+0,7 % (BTC+ETH vždy) a +0,3 % (s filtrem)**, 90% interval obsahuje 0, od 2024-07 záporné. Funding se po nástupu Etheny zmenšil k úrovni T-billu (2/3 kapitálu je nominál). Rotace altcoinů neprošla ani vývojem. |
| **9 – trend a momentum (krypto)** | Zlepší trendový filtr BTC + ETH Sharpe proti držení? Překoná týdenní momentum altcoinů rovné váhy likvidního univerza (2022–2026)? | **Ne.** Vybraný filtr (SMA20) Sharpe 0,36 vs 0,34, CI obsahuje 0. Všech 8 filtrů ale snížilo propad (30–48 % vs 68 %), to je jen popisné. Altcoiny 2022–2026: rovné váhy top 20 −45 % ročně, žádné momentum nemělo kladný CAGR. |
| **10 – doplňující se strategie** | Najdou se dvě strategie, které se doplňují (jedna i short), a vyplatí se je kombinovat nebo přepínat? Akcie (dvojice z 87 rukávů, SPY + trend long/short na ETF, jen ≤ 2019) a krypto (trend se shortem přes perp). | **Ne.** Long-only akciové dvojice v krizi korelují ≥ +0,53, doplňují se jen akcie a dluhopisy (= 60/40). Oracle přepínač Sharpe 1,70 vs statická 0,54, naivní přepínače zachytí ~1–2 %. Trend long/short na ETF vydělal v roce 2008, 2010–2019 ztrácel; verze bez shortu lepší. Krypto: ΔSharpe +0,21, CI [−0,31; +0,75], DSR 0,02; efekt shortu mění znaménko mezi vývojem a holdoutem. |
| **11 – ML z fundamentů a toků** | Vybere LightGBM z fundamentů, insiderů a změn držení 13F měsíčně 50 akcií LIQ1000 lépe než SPY, rovné váhy a stejný model jen z cen? | **Ne (0 ze 6).** 2020-01 → 2026-08 Sharpe 0,57 vs SPY 0,82 (CI rozdílu [−0,67; +0,12]), pod EW i pod modelem jen z cen (0,72). Rank IC ~0,025 (t ≈ 2), obrat 15× ročně. Fundamenty a 13F nepřidaly nic proti cenám. |
| **13 – Smart Zones (krypto)** | Vydělává nákup likvidních kryptoměn v discount zóně swingového rozpětí (indikátor „Smart Zones“ z TradingView; stop pod swing low, výstup na equilibriu) víc než rovné váhy, BTC HOLD a náhodné vstupy? | **Ne (0 ze 6).** Holdout 2022-01 → 2026-08 Sharpe −0,92 (CAGR −67 %) vs rovné váhy −0,42, BTC 0,48; **horší než všech 500 náhodných vstupů** (medián −0,32). Selhal už ve vývoji a všech 24 variant. Nákup v discount zóně v kryptu chytá padající coiny; i stop na přesné úrovni dává CAGR −30 %. |
| **14 – MTF pullback (krypto 1h)** | Vydělává na BTC/ETH vstup proti silnému 1h pohybu ve směru týdenního a denního trendu ("buy the dip in uptrend") po nákladech a fundingu víc než náhodné vstupy ve stejném trendovém režimu? | **Ne (2 ze 6).** Holdout 2022-01 → 2026-08 Sharpe 0,18 (CAGR +1,6 %) vs náhodné vstupy ve stejném režimu medián 0,13, p95 0,59; při nákladech ×2 záporné, 2024–26 záporné. Edge je ve vyšším trendu samotném (trvale long při W+D nahoru: Sharpe 0,74), 1h pullback nepřidává nic. Čistá 1h mean reversion bez filtru: CAGR −42 %. |
| **15 – MTF 4h/1h/15m (krypto)** | Vydělává na BTC/ETH vstup ve směru 4h trendu po průrazu struktury na 1h a potvrzení na 15m (stop za strukturou, cíl v R) po nákladech a fundingu víc než náhodné vstupy ve stejném 4h režimu a přidávají 4h filtr i 15m potvrzení něco navíc? | **Ne (4 ze 6).** Holdout 2022-01 → 2026-09 P (`BRK`, N = 48, long, cíl 3R) Sharpe 0,43 (CAGR +5,2 %, propad 23 %) nad 99 % náhodných vstupů (p95 0,17) a nad variantami bez 15m (0,37) i bez 4h (−0,03), ale 90% CI průměrného obchodu [−0,09; +0,40] % zahrnuje 0 a při nákladech ×2 je Sharpe −0,01 (plnění o 15 min později 0,22). Short (`LS`) i liquidity sweep (`SWP`) prodělávají ve všech variantách. |
| **16 – Dávka 1: 8 intradenních rodin (krypto, 15m)** | Má některá z osmi jednoduchých rodin (ORB, squeeze, šok, funding, CME gap, pullback, lead-lag BTC→ETH, range) na BTC/ETH edge po nákladech nad náhodnými vstupy se stejnou stranou a kontextem, robustní na náklady ×2 a plnění o svíčku později? | **Ne (0 z 8).** Vývojovou bránou prošly ORB, FUND a LEAD (všechny jen long). Holdout: ORB 0 ze 6 (Sharpe −0,88), FUND 5 ze 6 (0,47) a LEAD 5 ze 6 (0,72, všechny roky kladné, 81 obchodů); oba padly na 90% CI průměrného obchodu (dolní mez −0,11 % a −0,006 %). Rodiny s držením do 2 dní ztrácejí všude. |
| **17 – LEAD na altcoinech (krypto, 15m)** | Funguje beze změny pravidlo `LEAD_K3_LONG` z výzkumu 16 (long po skoku BTC ≥ 3σ, když altcoin zaostává, 4 h) na měsíčním top 10 altcoinů (2020-05 → 2026-09) po nákladech 10 bps nad náhodným načasováním událostí? | **Ano, 6 ze 6 → kandidát na forward test.** Sharpe 0,80 (CAGR +7,4 %, propad 14,8 %), 2260 obchodů v 946 událostech, p nuly 0,001, 90% CI průměrného obchodu po událostech [+0,06; +0,36] %. Tenké marže: při nákladech ×2 Sharpe 0,06, podúsek 2023–26 0,26, roky 2022/25/26 záporné; K = 2 (−0,14) i short (−0,57) prodělávají. Forward do 2027-03-31. |
| **19 – trend, RSI(2), overlaye (ETF a krypto)** | Mají literární pravidla (Donchian ensemble na kryptu a koši ETF, RSI(2) na indexových ETF, overlaye TOM, vol targeting, crash filtr) a jejich kombinace edge po nákladech, bez ladění parametrů? | **2 ze 7 hypotéz prošly všemi kritérii: H1b (ETF trend, Sharpe 0,77, 2008 +2,9 % vs −17,7 % u 60/40, propad 4,5 %, CAGR jen 3,6 %) a H2 (RSI(2), průměrný obchod +0,27 %, nad p95 náhodných vstupů, odolné vůči nákladům ×2 i plnění na open) → kandidáti na forward.** Krypto H1a neprošlo (Sharpe 0,90 < BTC hold 0,96, alfa t = 1,0), overlaye žádný efekt, kombinace H4 Sharpe 0,85 vs 60/40 0,73 (CI rozdílu zahrnuje 0), ale propad 6 % vs 21 %. Bez čistého holdoutu, všechna data už viděná. |
| **21 – MR na akciích + proxy filtr šum/informace** | Zlepší filtry „informačního“ poklesu (okno výsledků, objem > 3×, gap z < −2, idiosynkratický pohyb vůči sektoru, kombinace) nákup RSI(2) < 10 nad SMA200 na likvidních akciích, tj. má smysl stavět nad mean reversion LLM vrstvu nad zprávami? | **Ne (verdikt a, žádný filtr neprošel).** Základ S0 Sharpe 0,38 vs SPY 0,53 (náhodné vstupy ve stejném režimu 0,00). V, G, E nelze posoudit (blokují < 15 % obchodů), I a C 2 z 5. Jediný náznak V (objem > 3×): spread +0,29 % s CI nad nulou, ale při nákladech ×2 záporné – stejně jako všechny filtry (ověřeno, reálný vliv nákladů, ne chyba). LLM klasifikátor se nestaví. Bez čistého holdoutu. |
| **22 – evoluční hledání strategií (akcie)** | Najde typovaný GP s NSGA-II nad malou gramatikou (týdenní top-decil 100 jmen z top 1000 podle likvidity) strategii, která po nákladech a korekci na vícenásobné testování přežije validaci a je lepší než stejně drahé náhodné hledání a nuly na zamíchaných datech? Dva zrcadlové běhy (A: dev 1999–2014, B: dev 2006–2019), 10 seedů, 50 nul, 312 595 náhodných stromů. | **Ne (negativní podle pre-registrace).** G1 prošla v obou bězích (0,265 vs 0,245; 0,348 vs 0,241), ale nejlepší nula dosáhla 0,688, takže dev f1 nic nedokazuje. Na validaci G2 v A selhala (GA −0,075 vs náhodné +0,045), v B prošla (+0,221 vs −0,010), G3 selhala v obou (0 ze 3 reprezentantů), DNA se nereplikovala. Pozdní validace neotevřena, nic se nenasazuje. |
| **23 – VWAP Wave (krypto, 5m)** | Vydělávají čtyři setupy z letáku „VWAP Wave“ (Drysdale; průraz a pullback na pásmo, fade okrajů value area, návrat do value, odraz od VWAP; session VWAP ± 1σ, převedeno na pevná pravidla) na BTC/ETH 5m po nákladech 7,5 bps/stranu víc než náhodné vstupy téhož dne se stejnou stranou a geometrií stopu/cíle? | **Ne, zamítnuto už na vývoji 2020–2022 (0 ze 4 setupů, holdout neotevřen).** Všech 20 variant ztrácí 7–21 bp na obchod. Fade/návrat/odraz (S2–S4) prodělávají už před náklady. Jen pokračování průrazu (S1) má hrubě +3 až +8 bp, ale skoro celé v longu na ETH v býčím 2020–21 a slábnoucí v roce 2022. Test na ES (náklady ~1–2 bp) čeká na data. |
| **25 – MTF counter-trend (krypto, ETF, akcie; 1h)** | Vydělává long proti poklesu na 1h, když vyšší timeframy (4h/1d na krypto, 1d/1w na ETF a akciích) ukazují nahoru, se vstupem na podpoře nebo reversalu a s částečnými výstupy, víc než trend vyšších TF (B_HTF), stejné vstupy bez filtru (B_NOHTF) a náhodné vstupy ve stejném režimu? 3 knihy (5 krypto perpů, 7 ETF, 5 akcií), 3 240 variant na knihu plus EVT a ML vrstva, jeden holdout (krypto 2024-01 → 2026-09, ETF/akcie 2023-01 → 2026-09). | **Ne (zamítnuto, 0 z 5 kandidátů, paper se nespouští).** Krypto neprošlo ani vývojem (0/3 240), kandidát s ML má na holdoutu Sharpe −0,10. Nejblíž STOCKS-R (3 nižší 1h close v trendu, trailing 3 ATR): Sharpe 1,35 vs B_HTF 1,21, 6 ze 7 kritérií, ale stejné vstupy **bez** filtru vyšších TF vydělaly víc (57 vs 69 bp) a B_HOLD měl 1,72. Kritérium B_NOHTF neprošel žádný kandidát: filtr vyšších TF, tedy jádro hypotézy, na holdoutu nepomáhá. ETF-R 1,02 vs B_HTF 1,35. ML na holdoutu ubírá. Post-hoc bez filtru (spotřebovaný holdout, jen popis): vstup po 3 nižších 1h close porazí náhodné vstupy (69 vs 20 bp, p 0,002), ale ne držení (Sharpe 1,58 vs B_HOLD 1,72). |
| **26 – portfolio slabých nekorelovaných edge** | Dá kombinace čtyř už změřených proudů (ETF trend H1b, RSI(2) na ETF H2, krypto trend H1a, LEAD altcoiny) portfolio robustnější než každý proud zvlášť? P1 = 4 proudy ERC (2020-05 → 2026-08), P2 = ETF trend + RSI(2) ERC (2007–2026); 15 kombinací, náklady ×2, leave-one-out, náhodné váhy, 16 záměn parametrů. | **P1 ano (8 z 8) → kandidát na forward, P2 ne (6 z 8).** P1 Sharpe 1,16 [0,49; 1,80] vs nejlepší proud 0,90, propad 3,2 %, korelace 0,17 (ve stresu 0,05), robustní na váhy (p5 0,96) i parametry (min 1,08). Ale přebytek jen 4 % p. a., Sharpe slábne (třetiny 2,17 / 0,57 / 0,52), po haircutu 50 % CI [−0,20; 1,16], vůči 60/40 nevýznamné, páka za T-bill + 1 % ho sníží na 0,78. TF + MR na ETF nediverzifikuje (korelace 0,39, Sharpe 0,66 < trend 0,77). Bez čistého holdoutu. |
| **27 – dev/holdout portfolia z výzkumu 26** | Kdyby se kombinace proudů vybírala jen z dat 2020-05 → 2023-06, vydělá a diverzifikuje na 2023-07 → 2026-08? (13 kandidátů; holdout není slepý, výzkum 26 viděl celé okno.) | **Ne (3 z 6, brána k paperu neprošla, paper se nespouští).** Dev vybral S4/EW (1,80), holdout 0,84 [−0,04; 1,71], horší než MR_E samotný (1,10) a stejný jako 60/40 při stejné volatilitě (0,85). LEAD se na holdoutu rozpadl (1,63 → −0,26). Riziko drží (propad 2,4 %, korelace 0,17). **Část B (paper):** post hoc kombinace bez LEAD (TF_E + MR_E + TF_C, EW; holdout 1,23) běží jako forward od `T0` = 2026-12-29, rozhodnutí po 12/24/36 měsících ([PAPER.md](docs/research27/PAPER.md)). |
| **28 – volume imbalance a order flow (krypto perpy)** | Nese nerovnováha taker toku, open interest nebo kniha informaci na 4 h až týdny, která přežije 15 bps na kolo, porazí náhodné vstupy a přidá něco nad samotnou cenu? (66 variant v 10 rodinách) | **Ne.** Vývojem prošlo 5 rodin, holdoutem žádná (nejvýš 2 ze 7 kritérií). Sharpe vývoj → holdout: tok BTC/ETH 1,26 → −0,04, průřez 1,18 → 0,32, tok + OI 1,19 → 0,10, kniha ±2 % 1,16 → −2,65, absorpce 0,39 → −0,60. Hrubý výnos toku je zhruba velký jako náklady a nerovnováha knihy mezi obdobími otočila znaménko ([report](docs/research28/REPORT.md)). |
Podrobně: [výzkum 1](docs/FINAL_REPORT.md) · [výzkum 2](docs/research2/REPORT.md) ·
[výzkum 3](docs/research3/REPORT.md) · [výzkum 4](docs/research4/REPORT.md) · [výzkum 5](docs/research5/REPORT.md) · [výzkum 6](docs/research6/REPORT.md) · [výzkum 7](docs/research7/REPORT.md) · [výzkum 8](docs/research8/REPORT.md) · [výzkum 9](docs/research9/REPORT.md) · [výzkum 10](docs/research10/REPORT.md) · [výzkum 11](docs/research11/REPORT.md) · [výzkum 13](docs/research13/REPORT.md) · [výzkum 14](docs/research14/REPORT.md) · [výzkum 15](docs/research15/REPORT.md) · [výzkum 16](docs/research16/REPORT.md) · [výzkum 17](docs/research17/REPORT.md) · [výzkum 19](docs/research19/REPORT.md) · [výzkum 21](docs/research21/REPORT.md) · [výzkum 22](docs/research22/REPORT.md) · [výzkum 23](docs/research23/REPORT.md) · [výzkum 25](docs/research25/REPORT.md) · [výzkum 26](docs/research26/REPORT.md) · [výzkum 27](docs/research27/REPORT_A.md) · [výzkum 28](docs/research28/REPORT.md).

**Nástroj:** denní [pullback scanner](docs/scanner/README.md) (stav paper knih výzkumu 20 + watchlist bez ověřeného edge, záložka Scanner na portálu).

## Co jsme se naučili

1. **Vývojové výsledky přeceňují.** Low-vol ansámbl prošel všemi branami (DSR 0,999, CI vůči
   benchmarku > 0) a přesto na holdoutu selhal. Statistika počítá jen formální pokusy, ne volbu
   rodin strategií podle známé literatury ani to, že období 2000–2019 jim přálo.
2. **Robustnostní testy varují dřív.** Slabší výsledek na univerzu S&P 500 byl první signál.
3. **Časování trhu podle zpožděných signálů (volatilita, klouzavé průměry) škodí při rychlých
   odrazech** (březen–červen 2020) a v klidných býčích letech.
4. **Náklady rozhodují:** krátkodobé strategie (reversal, breakout, týdenní rebalance) po nákladech
   ztrácely prakticky vše.
5. **Pasivní 60/40 bylo v letech 2010–2026 mimořádně silné** – laťka, kterou je těžké překonat.
6. **Pre-registrace a trezor fungují:** holdout zůstal čistý do posledního běhu a negativní výsledek
   je proto důvěryhodný.

## Framework

Znovupoužitelný, otestovaný (`uv run pytest`, 124 testů), běží na stroji s 8 GB RAM.

| Oblast | Modul | Co umí |
|---|---|---|
| Data | `qlab.data` | Sharadar → normalizované bars (total return, delistingy s protihodnotou akvizic, SPAC, třídy akcií), syntetický trh se známou pravdou |
| Univerza | `qlab.universe` | LIQ-N podle likvidity k datu, S&P 500 k datu |
| Enginy | `qlab.engine` | vektorový (rychlý screening) a ledger (USD, příkazy, poplatky); shoda 10⁻¹⁵ |
| Strategie | `qlab.strategies` | 6 rodin akciových strategií, multi-asset alokace, mřížky, rozvrhy bez nahlížení do budoucnosti |
| Výběr | `qlab.selection` | tvrdé filtry, robustní skóre podle okolí, korelační deduplikace, `select()` |
| Validace | `qlab.validation` | test úniku budoucnosti, walk-forward, PSR/DSR, PBO, bootstrap, SPA, registr pokusů, trezor na holdout |

Klíčové skripty:

```
scripts/download_sharadar.sh                      # stažení snapshotu (vyžaduje předplatné)
uv run python scripts/raw_to_parquet.py data/raw/sharadar_<datum>
uv run python scripts/build_bars.py data/parquet/sharadar_<datum>
uv run python scripts/audit_sharadar.py sharadar_<datum>
uv run python scripts/build_universe.py sharadar_<datum>
uv run python scripts/build_panel.py sharadar_<datum>
uv run python scripts/run_grid.py sharadar_<datum>          # výzkum 1: mřížka kandidátů
uv run python scripts/run_wfo.py sharadar_<datum> <grid>    # výzkum 1: walk-forward
uv run python scripts/final_evaluation.py sharadar_<datum>  # jednorázový holdout přes trezor
uv run python scripts/r2_build_panel.py sharadar_<datum>    # výzkum 2–3: panel ETF
uv run python scripts/r2_evaluate.py sharadar_<datum>
uv run python scripts/r3_evaluate.py sharadar_<datum>
uv run python scripts/r4_build_panel.py sharadar_<datum>  # výzkum 4: panel akcie + 24 ETF
uv run python scripts/r4_sleeves.py sharadar_<datum>      # výzkum 4: 87 rukávů
uv run python scripts/r4_evaluate.py sharadar_<datum>     # výzkum 4: meta-vrstva, statistika
uv run python scripts/r5_build_panel.py sharadar_<datum>  # výzkum 5: panel STR-TF
uv run python scripts/r5_grid.py sharadar_<datum>         # výzkum 5: mřížka 972 konfigurací
uv run python scripts/r5_evaluate.py sharadar_<datum>     # výzkum 5: výběr, robustnost, kritéria
uv run python scripts/r5_final.py sharadar_<datum> validation|late
uv run python scripts/r6_evaluate.py sharadar_<datum>     # výzkum 6: reversal při vysokém VIX
uv run python scripts/r7_evaluate.py sharadar_<datum>     # výzkum 7: jádro SPY + VIX rukáv
uv run python scripts/r8_download.py binance_<datum>      # výzkum 8: Binance perp/spot/funding/mark (data.binance.vision)
uv run python scripts/r8_build_panel.py binance_<datum>   # výzkum 8: panel + T-bill (FRED)
uv run python scripts/r8_audit.py binance_<datum>         # výzkum 8: audit dat
uv run python scripts/r8_dev.py binance_<datum>           # výzkum 8: 17 kandidátů na vývoji
uv run python scripts/r8_final.py binance_<datum> freeze|run   # výzkum 8: jednorázový holdout
uv run python scripts/r9_download.py binance_<datum>      # výzkum 9: všechny spotové páry USDT
uv run python scripts/r9_build_panel.py binance_<datum>   # výzkum 9: panel + audit
uv run python scripts/r9_dev.py binance_<datum>           # výzkum 9: 26 kandidátů na vývoji
uv run python scripts/r9_final.py binance_<datum> freeze|run   # výzkum 9: jednorázový holdout
uv run python scripts/r10_pairs.py sharadar_<datum> [posthoc2004]  # výzkum 10 A: dvojice rukávů (≤ 2019)
uv run python scripts/r10_tsmom.py sharadar_<datum>       # výzkum 10 B: SPY + TSMOM long/short (≤ 2019)
uv run python scripts/r10_crypto_dev.py binance_<datum>   # výzkum 10 C: krypto long/short, vývoj
uv run python scripts/r10_crypto_final.py binance_<datum> freeze|run   # výzkum 10 C: jednorázový holdout
uv run python scripts/r11_dev.py sharadar_<datum>         # výzkum 11: ML z fundamentů/insiderů/13F, vývoj 2010–2019
uv run python scripts/r11_final.py sharadar_<datum> freeze|run   # výzkum 11: jednorázové finále 2020–2026
uv run python scripts/r13_build_panel.py binance_<datum>  # výzkum 13: panel výzkumu 9 + high/low
uv run python scripts/r13_dev.py binance_<datum>          # výzkum 13: 24 kandidátů Smart Zones na vývoji
uv run python scripts/r13_final.py binance_<datum> freeze|run   # výzkum 13: jednorázový holdout
```

## Kdyby se projekt otevíral znovu

- **Holdout 2020–2026 je spotřebovaný** pro všechny tři výzkumy. Novou hypotézu lze poctivě
  ověřit jen forward testem na datech po 2026-09-25 (framework to umí; data ETF jsou volně
  dostupná, akcie vyžadují obnovu předplatného Sharadaru).
- Nevyužitá data: fundamenty `SF1` (point-in-time), insideři, institucionální držby.
- Začít pre-registrací v `docs/`, commitnout před prvním výpočtem, vést registr pokusů.

## Dokumentace

- Výzkum 1: [specifikace](docs/PROJECT_SPECIFICATION.md), [revize původní spec](docs/SPEC_REVIEW.md),
  [data](docs/DATA_FINDINGS.md), [audit dat](docs/audit/sharadar_2026-09-25.md),
  fáze [0](docs/PHASE0_PLAN.md) · [1](docs/PHASE1_REPORT.md) · [2](docs/PHASE2_REPORT.md) ·
  [3](docs/PHASE3_REPORT.md) · [finální holdout](docs/FINAL_REPORT.md) ·
  [záznam trezoru a výsledky](docs/final/), [zmrazená konfigurace](configs/frozen_defaults.yaml)
- Výzkum 2: [pre-registrace](docs/research2/PREREGISTRATION.md), [audit ETF](docs/research2/DATA_AUDIT.md),
  [report](docs/research2/REPORT.md), [výsledky](docs/research2/results/)
- Výzkum 3: [pre-registrace](docs/research3/PREREGISTRATION.md), [report](docs/research3/REPORT.md),
  [výsledky](docs/research3/results/)
- Výzkum 4: [pre-registrace](docs/research4/PREREGISTRATION.md), [report](docs/research4/REPORT.md),
  [výsledky](docs/research4/results/)
- Výzkum 5: [pre-registrace](docs/research5/PREREGISTRATION.md), [report](docs/research5/REPORT.md),
  [výsledky](docs/research5/results/)
- Výzkum 6: [pre-registrace](docs/research6/PREREGISTRATION.md), [report](docs/research6/REPORT.md),
  [výsledky](docs/research6/results/)
- Výzkum 7: [pre-registrace](docs/research7/PREREGISTRATION.md), [report](docs/research7/REPORT.md),
  [výsledky](docs/research7/results/)
- Archiv: [původní specifikace v1](docs/archive/PROJECT_SPECIFICATION_v1.md)

## Data

Data nejsou v gitu. Snapshot `sharadar_2026-09-25` (raw zipy, Parquet, odvozená data) leží na
serveru v `data/`; API klíč mimo repozitář v `~/.config/sharadar/api_key`.
