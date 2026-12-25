# Výzkum 25 – kandidáti pro holdout (§9.5 přes mřížku v1.0 i rozšíření X)

> **Výsledek holdoutu (2026-12-25): všech 5 kandidátů zamítnuto** (nejvíc STOCKS-R 6 ze 7, neprošlo B_NOHTF).
> Viz [REPORT.md](REPORT.md).

Strojově čitelně v `candidates.json`, vybráno skriptem `scripts/r25_candidates.py` podle §9.5 a §14
(2026-12-24, rozšíření X). V každé knize nejlepší čistě pravidlová konfigurace, která splnila vývojovou
bránu, a nejlepší varianta druhé vrstvy, která splnila bránu a je lepší než svůj základ na stejném období.
Výběr běží přes původní mřížku (432 variant a 10 variant druhé vrstvy) i přes rozšíření X (2 808 variant
a 15 variant druhé vrstvy). V registru každé knihy je 3 265 pokusů.

| Kniha | Kandidát | Konfigurace | Vývoj: Sharpe | B_HTF(H) | B_RND p | Obchodů | Průměr / B_NOHTF | CAGR / max. propad |
|---|---|---|---|---|---|---|---|---|
| CRYPTO | **CRYPTO-EVTML** | `H3_C2_S1_E6` + EVT + ML | 2,06 (2021–2023) | 1,44 (H3, stejné období) | 0,010 | 174 | 424 / 266 bp | 59 % / 9,5 % |
| ETF | **ETF-R** | `H5_C1_S6_E6` | 0,98 | 0,97 (H5) | 0,002 | 469 | 66,7 / 43,3 bp | 6,4 % / 7,0 % |
| ETF | **ETF-EVT** | `H5_C3_S2_E6` + EVT | 1,11 | 0,97 (H5) | 0,002 | 457 | 59,6 / 45,2 bp | 5,6 % / 7,9 % |
| STOCKS | **STOCKS-R** | `H2_C6_S4_E7` | 1,09 | 0,75 (H2) | 0,002 | 720 | 64,3 / 50,7 bp | 13,3 % / 17,0 % |
| STOCKS | **STOCKS-EVTML** | `H2_C6_S4_E7` + EVT + ML | 1,35 (2017–2022) | 0,80 (H2, stejné období) | 0,010 | 461 | 85,3 / 53,8 bp | 13,5 % / 11,2 % |

Dosavadní kandidáti ETF-R `H3_C1_S4_E3` (0,58) a ETF-ML `H2_C1_S4_E3+ML` (0,97) vypadli: stejné pravidlo
výběru přes rozšířenou mřížku vybralo jiné. Holmova hranice (§10.3) se počítá přes 5 kandidátů:
0,010, 0,0125, 0,0167, 0,025 a 0,05.

## Přesná pravidla

Společné (§5, §6, §14): ATR(14) na 1h, `buf = 0,25·ATR`, okno připravenosti 6 svíček (protipohyb C platil
v některé z posledních 6 svíček včetně *t*), plnění za open *t*+1, stop má ve svíčce přednost, minimální
riziko 0,5·ATR, na aktivum nejvýš jedna pozice, rukávy 1/N kapitálu knihy. Výstupy E6 a E7 mají
max. držení `T_long`: 720 svíček u CRYPTO, 140 u ETF a STOCKS.

**ETF** (1h RTH svíčky 9:30–16:00 ET, M = den, H = týden, náklady 2 bps na stranu, SPY, QQQ, IWM, SMH, GLD, TLT, XLE)

- **ETF-R `H5_C1_S6_E6`**
  - Režim H5: close poslední uzavřené týdenní svíčky > SMA(50) týdenních close (denní timeframe se nepoužívá).
  - Protipohyb C1: 1h EMA20 < EMA50.
  - Spoušť S6 RECLAIM: `c_t > EMA20_t` a `c_{t−1} ≤ EMA20_{t−1}` na 1h; stop = min(low posledních 6 svíček) − buf.
  - Výstup E6 REGIME: bez cíle, původní stop. Výstup za open *t*+1 po close *t*, kdy režim H5 přestal platit,
    nejpozději za close 140. svíčky.
- **ETF-EVT `H5_C3_S2_E6` + EVT**
  - Režim H5 a výstup E6 jako u ETF-R.
  - Protipohyb C3: RSI(14) na 1h < 30.
  - Spoušť S2 PIVOT: support = poslední potvrzené 1h swing low pod close (fraktál 3 + 3 svíčky);
    `low_t ≤ support + 0,1·ATR` a `close_t > support`; stop = min(low_t, support) − buf.
  - Filtr EVT: žádné plnění v den FOMC statementu, CPI nebo NFP a v obchodní den NYSE před ním (data podle
    New Yorku, `events.json`).

**STOCKS** (jako ETF, náklady 3 bps, NVDA, TSLA, AAPL, MSFT, META; earnings blackout: žádné plnění v obchodních
dnech E−5 … E+1; každá pozice se zavře nejpozději za close poslední svíčky obchodního dne před E)

- **STOCKS-R `H2_C6_S4_E7`**
  - Režim H2: EMA20 > EMA50 na denních i týdenních svíčkách (uzavřených).
  - Protipohyb C6: tři nižší 1h close po sobě (`c_t < c_{t−1} < c_{t−2} < c_{t−3}`).
  - Spoušť S4 REV: `close_t > high_{t−1}`; stop = min(low posledních 6 svíček) − buf.
  - Výstup E7 TRAIL3: celá pozice, trailing stop `max(původní stop, max close od vstupu − 3·ATR v době
    signálu)` platný od další svíčky, nejpozději za close 140. svíčky.
- **STOCKS-EVTML `H2_C6_S4_E7` + EVT + ML**
  - Pravidlo jako STOCKS-R, filtr EVT jako u ETF-EVT.
  - Filtr ML (LightGBM podle §7 a §14) je natrénovaný jednou na všech vyřešených obchodech pravidla s EVT
    z vývoje: 646 obchodů, podíl kladných 0,3638. Signál se vezme, když `p > 0,3638`.

**CRYPTO** (1h UTC svíčky perpů, M = 4h, H = 1d, náklady 7,5 bps na stranu + funding, BTC, ETH, SOL, XRP, BNB)

- **CRYPTO-EVTML `H3_C2_S1_E6` + EVT + ML**
  - Režim H3: `close / close[−20] − 1 > 0` na uzavřených 4h i denních svíčkách.
  - Protipohyb C2: `z = ln(c_t / c_{t−6}) / (σ·√6) ≤ −1,5`, σ z 240 1h svíček.
  - Spoušť S1 NOW: první svíčka, kdy C2 začne platit; stop = `close_t − 2·ATR`.
  - Výstup E6 REGIME: výstup za open *t*+1 po close *t*, kdy H3 přestal platit, nejpozději za close
    720. svíčky.
  - Filtr EVT podle data plnění v New Yorku a kalendáře NYSE.
  - Filtr ML je natrénovaný na 436 vyřešených obchodech pravidla s EVT z vývoje, podíl kladných 0,3922.

**Zmrazení modelů.** Oba modely se natrénují při zmrazení (`r25_final.py freeze`) do
`runs/vault_r25/<kniha>/<id>.lgb.txt` a jejich otisk je součástí otisku metodiky. Počty trénovacích obchodů
a podíly výše pocházejí ze suchého běhu zmrazení se scratch trezorem. Trénink je deterministický, takže
skutečné zmrazení musí dát totéž; skript je při zmrazení vypíše.

## Upozornění k výběru (bez vlivu na pravidla)

- **N vzrostlo 7,4×** (442 → 3 265 pokusů na knihu). Vybraný vývojový maximální Sharpe je proto víc
  přeučený než v první mřížce; DSR na holdoutu to započítá a rozhoduje jen holdout.
- **ETF-R prošel bránou o setinu:** 0,98 proti B_HTF(H5) 0,97. Má 32 % výherních obchodů a průměrně drží
  65 svíček (≈ 9 dní). Výstup podle režimu nastal jen 15krát, zbytek jsou stopy (301) a čas (152).
  Fakticky jde o „koupit pokles v týdenním trendu a držet až 20 dní“.
- **Oba kandidáti ETF i oba kandidáti STOCKS sdílejí základ** (H5 s výstupem E6, resp. totéž pravidlo
  `H2_C6_S4_E7`). Jejich výsledky na holdoutu nebudou nezávislé.
- **STOCKS táhnou NVDA a TSLA** (průměrný obchod 120 a 170 bp proti 21–36 bp u AAPL, MSFT a META).
  Jde o akcie vybrané podle dnešní známosti (survivorship, §2).
- **CRYPTO-EVTML stojí na 174 obchodech za 3 roky** s rokem 2021 (býčí trh) v okně. ETH má záporný průměrný
  obchod. ML pro rok 2021 měl jen 93 trénovacích obchodů. Pravidlo samo (`H3_C2_S1_E6`, 1,56 na celém
  vývoji) bránou neprošlo, protože nemá vyšší průměrný obchod než B_NOHTF.
- **ML nepomáhá konzistentně.** V rozšíření X překonala varianta ML nebo EVT+ML pravidlo na stejném období
  jen v 9 z 30 případů (ETF 2/10, STOCKS 3/10, CRYPTO 4/10). Vybraní kandidáti ML jsou nejlepší z nich,
  typický projev šťastného výběru. EVT zlepšil svůj základ ve 3 z 15 případů (všechny v ETF). Rok 2017
  u STOCKS-EVTML neměl trénovací data a podle §14 (bod 5) se v něm bral každý signál.
- **Opakující se vzor:** výstup s dlouhým držením (E6, E7) vyhrává ve všech knihách. Na vývoji to dává
  smysl, protože v rostoucím období pomáhá všechno, co drží déle. Holdout ETF a STOCKS (2023–2026) je také
  převážně rostoucí, takže kritérium Sharpe > B_HTF(H) je tu důležitější než samotný kladný Sharpe.
