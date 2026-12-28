# Výzkum 26 – portfolio slabých nekorelovaných edge: trend + mean reversion + událost (pre-registrace)

Verze 1.0 · 2026-12-28 · Stav: commitnuta před jakýmkoli výpočtem.
Po commitu platí: změny = řádek v §10 s důvodem, **před** během. Jeden plný běh; rerun jen s důvodem v registru.
Zadání vlastníka (2026-12-28): z dosavadních výzkumů vybrat 2–4 strategie s nekorelovaným (i slabým) edge, složit je
a otestovat robustnost kombinace, klidně ve více variantách a parametrech, včetně vlastních kombinací (trend + MR).

## 1. Otázka

Dá kombinace čtyř už změřených proudů s odlišným zdrojem výnosu portfolio, které je **robustnější než kterýkoli
proud sám** (vyšší Sharpe, menší propad, nezávislé na jednom proudu, na vahách a na parametrech proudů), a přežije
to náklady ×2, vypuštění libovolného proudu a náhodné váhy?

Hlavní hypotézy (soudí se kritérii §7):

- **P1 – čtyři proudy, ERC.** TF_E + MR_E + TF_C + EV_C (§3), váhy podle stejného příspěvku k riziku, měsíčně,
  bez páky, 2020-05-01 → 2026-08-31.
- **P2 – ETF trend + ETF mean reversion, ERC.** TF_E + MR_E, 2007-07-02 → 2026-09-25 (19 let včetně 2008).
  Toto je přímá odpověď na „trend following + mean reversion“ a jediná kombinace s dlouhou historií.

## 2. Poctivá omezení předem

- **Žádný čistý holdout.** Všechny čtyři proudy byly vybrány proto, že v minulých výzkumech na stejných datech
  prošly nebo skoro prošly (H1b, H2 a H1a z výzkumu 19, LEAD z výzkumu 17). Výběr proudů je tedy podmíněn
  výsledkem. Výzkum měří **diverzifikaci a robustnost kombinace**, ne existenci edge. Jediný důkaz edge je forward.
- **Překryv s výzkumem 19 H4** (TF_C + TF_E + MR_E po 1/3: Sharpe 0,85, propad 6 %, CI rozdílu vůči 60/40
  [−0,43; +0,63], neprošla). Nové je: čtvrtý proud jiného typu (událostní intraday LEAD), rizikové váhy, páka
  na cílovou volatilitu, 19letá dvojice TF+MR a systematická robustnost. Kombinace S3 = H4 se počítá jako kontrola
  shody s výzkumem 19.
- **Očekávání (předem):** korelace TF_E–MR_E je ~0,4 (výzkum 19), takže P2 diverzifikuje méně, než by název sliboval.
  P1 má jen 6,3 roku a čekám široké CI. Čekám, že kombinace nepřekoná 60/40 při stejné volatilitě s významností.
  Krypto proudy (TF_C, EV_C) mají slabé roky 2022 a 2025, takže mohou selhat současně.
- **Zjednodušení:** kombinace pracují s denními výnosovými řadami proudů (vnitřní náklady proudů jsou v řadách),
  přesun kapitálu mezi proudy stojí 3 bps × |Δ vah|; krypto dny se skládají do US obchodních dnů (víkend do pondělí);
  EV_C je perp proud, jehož kolaterál beru jako úročený T-billem (jeho denní výnos = přebytečný výnos).
  Páka: výpůjčka za T-bill + 100 bps p. a. z části nad 1.

## 3. Proudy (pravidla beze změny z dřívějších výzkumů)

Každý proud je řada **přebytečného výnosu** nad T-billem na svém kalendáři.

| Kód | Typ | Pravidlo | Zdroj | Období |
|---|---|---|---|---|
| TF_E | trend, ETF | Donchian ensemble 50–250 na 16 ETF, vol cíl 10 %, pásmo 20 % (`research19.etf_trend.Config()`) | výzkum 19 H1b | 2007-07 → 2026-09 |
| MR_E | mean reversion, ETF | RSI(2) < 10 nad SMA200, 13 ETF, výstup nad SMA5, max 10 dní, 4 sloty (`research19.rsi2.Config()`) | výzkum 19 H2 | 1999-11 → 2026-09 |
| TF_C | trend, krypto | Donchian ensemble 5–360, top 20 spot, vol cíl 25 % (`research19.crypto_trend.Config(tbill_cash=True)`) | výzkum 19 H1a | 2019-01 → 2026-08 |
| EV_C | událost, krypto 15m | long altcoin 4 h po skoku BTC ≥ 3σ, když altcoin zaostal (< 0,5×), top 10 perpů, 10 bps/stranu (`research17.variants` `V01_base`) | výzkum 17 LEAD | 2020-05 → 2026-09 |

TF_C se počítá s T-billem na hotovosti (citlivost z výzkumu 19), aby všechny proudy měly stejnou hotovost; přebytek
= výnos − T-bill. U ETF proudů je T-bill `cash_ret` panelu. Zdroje výnosu: TF_E = trend napříč třídami aktiv,
MR_E = krátkodobý odraz akciových indexů, TF_C = trend krypta, EV_C = mikrostrukturní dohánění altcoinů.

## 4. Kombinace (všechny se registrují předem; N = 15 počítaných)

Množiny proudů: **S4** = {TF_E, MR_E, TF_C, EV_C} (2020-05-01 → 2026-08-31), **SE** = {TF_E, MR_E}
(2007-07-02 → 2026-09-25), **SC** = {TF_C, EV_C} (2020-05-01 → 2026-08-31), **S3** = {TF_C, TF_E, MR_E}
(2019-01-02 → 2026-08-31, replika H4). Vše na US obchodních dnech.

Schémata vah (přepočet po close prvního obchodního dne měsíce, mezi tím drift; váhy jen z minulých dat):

- **EW** – rovné kapitálové váhy.
- **IV** – inverzní volatilita přebytečných výnosů za 126 dní (dokud není 63 dní historie: EW).
- **ERC** – stejný příspěvek k riziku z kovariance 252 dní, korelace smrštěné na 50 % k nule (dokud není 126 dní: IV).
- **VT10 / VT6** – ERC a pak páka L = min(3, cíl / σ̂), σ̂ = roční volatilita ERC portfolia za posledních 63 dní,
  měsíčně; cíl 10 % resp. 6 % p. a.; výpůjčka T-bill + 100 bps z (L − 1)⁺.
- **STACK** (vlastní návrh, jen SE) – oba ETF proudy na plném kapitálu najednou (využití hotovosti: MR_E je v trhu
  ~24 % času, TF_E má expozici ~45 %): přebytek = x_TF + x_MR, výpůjčka T-bill + 100 bps z denní hrubé expozice
  nad 1 (expozice z engine proudů).
- **TILT** (vlastní návrh, jen SE) – režimový náklon: když je SPY nad SMA200 v den přepočtu, 70 % MR_E / 30 % TF_E,
  jinak 20 % / 80 % (MR_E pod SMA200 stejně neobchoduje, TF_E nese krize). Testuje, jestli jednoduché přepínání
  přidá něco nad statické ERC (výzkum 10 čeká ne).

| Množina | Schémata | Počet |
|---|---|---|
| S4 | EW, IV, **ERC (P1)**, VT10, VT6 | 5 |
| SE | EW, IV, **ERC (P2)**, VT10, STACK, TILT | 6 |
| SC | EW, ERC | 2 |
| S3 | EW (replika H4), ERC | 2 |

## 5. Benchmarky a kontroly (nepočítají se do N)

60/40 SPY/IEF měsíčně, SPY, BTC hold (US kalendář), každý proud zvlášť, a **60/40 škálované na stejnou volatilitu**
jako testovaná kombinace (páka/hotovost se stejným financováním) – férové srovnání pro nízkovolatilní portfolia.

## 6. Robustnost (pro P1 a P2; popisná pro ostatní)

- **R1 náklady ×2:** všechny proudy s dvojnásobnými vnitřními náklady (TF_E/MR_E/TF_C `cost_mult=2`, EV_C 20 bps/stranu)
  a přesun kapitálu 6 bps.
- **R2 leave-one-out:** kombinace bez každého proudu zvlášť (stejné schéma).
- **R3 náhodné váhy:** 2000 vektorů Dirichlet(1), statické měsíčně resetované kapitálové váhy; rozdělení Sharpe.
- **R4 parametry proudů:** záměna vždy jednoho proudu za jeho variantu, ostatní beze změny:
  TF_E: bez pásma, vol cíl 15 %, 9 ETF; MR_E: plnění na open, výstup RSI > 70, jen 4 indexová ETF, 2 sloty;
  TF_C: jen BTC, top 10, plnění o den později, bez pásma; EV_C: K = 3,5, lag 0 (V05), držení 6 h, plnění o svíčku
  později (V26), filtr BTC > MA200 (výzkum 18 H2). Celkem 16 záměn pro S4 (SE jen 7).
- **R5 haircut:** od přebytečného výnosu každého proudu se odečte 50 % jeho průměru (McLean–Pontiff) a kombinace se
  přepočítá (popisně: Sharpe a dolní mez CI).
- **R6 podúseky:** třetiny období, kalendářní roky, krizová okna (2008, 2020-02-19 → 2020-04-30, 2022, květen 2021,
  listopad 2022).
- **R7 korelace:** celková, v dnech stresu (SPY < −2 % nebo BTC < −5 %), klouzavá 252denní (min a max).
- **R8 bootstrap budoucnosti:** stationary block bootstrap (blok 21) ročních cest: P(roční přebytek < 0),
  P(propad > 10 % za rok) – popisně.

## 7. Kritéria (P1 a P2 zvlášť; projde jen se všemi)

1. Sharpe přebytečných výnosů (ann. 252) – dolní mez 90% CI (stationary bootstrap, blok 21, 10 000 opakování) > 0.
2. Diverzifikace: Sharpe kombinace > Sharpe nejlepšího proudu ve stejném okně (bod) a max. propad < propad každého proudu
   s výjimkou nejméně volatilního.
3. Stabilita: Sharpe > 0 ve všech třech třetinách okna a ≥ 70 % kalendářních let s kladným přebytkem.
4. Náklady ×2 (R1): Sharpe > 0.
5. Leave-one-out (R2): Sharpe > 0 bez kteréhokoli proudu (u P2 = každý proud sám, tedy oba > 0).
6. Náhodné váhy (R3): 5. percentil Sharpe > 0.
7. Parametry proudů (R4): minimum Sharpe přes záměny > 0 a medián ≥ 0,75 × Sharpe primární kombinace.
8. Korelace (R7): průměrná párová korelace < 0,3 celkově a < 0,5 ve dnech stresu.

**Verdikt:** projde-li P1 nebo P2 všemi kritérii → kandidát na forward (paper) test s vlastní pre-registrací
(výzkum 27). Neprojde-li ani jedna → kombinace se jako strategie nenasazuje; zaznamenají se poznatky o korelacích.
Srovnání s 60/40 (i při stejné volatilitě) a DSR (N = 15; kumulativně N = 15 + 34 z výzkumu 19) jsou popisné,
nekriteriální – výzkum 19 ukázal, že na 6–7 letech je CI rozdílu vůči 60/40 příliš široké.

## 8. Výpočet a artefakty

`src/qlab/research26/` (proudy, kombinace, vyhodnocení), `scripts/r26_run.py smoke|freeze|full`, testy
`tests/test_research26.py` (rovnost proudů s výzkumy 17/19, ERC příspěvky, point-in-time vah). Výsledky
`docs/research26/results/full.json`, report `docs/research26/REPORT.md`, řádek README. Registr
`runs/registry/research26.sqlite`, všechny konfigurace zapsány před výpočtem. Seed 26.

## 9. Co výzkum nerozhodne

Jestli edge proudů trvá. To rozhodne jen forward (výzkum 18 už sleduje LEAD; výzkum 20 H1b a H2). Kombinace se
v případě úspěchu sleduje paper bez nového ladění.

## 10. Decision log

| Datum | Změna | Důvod |
|---|---|---|
| 2026-12-28 | v1.0 | zadání vlastníka; commit před výpočtem |
| 2026-12-28 | v1.0.1: §6 R4 „15 záměn“ → 16 (3 + 4 + 4 + 5) | početní chyba v textu, seznam variant beze změny; před během. Kontrola shody proudů (`r26_run.py parity`, jen čísla už publikovaná): TF_E 0,7651, MR_E 0,4909, TF_C/tbill 0,8644, EV_C 0,8022 = výzkumy 19 a 17 přesně |
| 2026-12-28 | běh `full` (commit `f28edbbff`, 123 s) | `full.json` zapsán celý; závěrečný konzolový `json.dumps` spadl na np.int64 (mimo výsledky), proto bez rerunu. **Verdikt: P1 8/8 → kandidát na forward, P2 6/8 → neprojde** (REPORT.md) |
