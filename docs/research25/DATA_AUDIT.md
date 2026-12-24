# Výzkum 25 – audit dat knih ETF a STOCKS

Snapshot `alpaca_2026-12-24`: Alpaca Market Data v2, `feed=sip`, `adjustment=all`, 30min bary všech seancí
2016-01-04 … 2026-09-25, kalendář NYSE z `/v2/calendar`. Stahování `scripts/r25_download_alpaca.py`,
1h RTH svíčky `scripts/r25_build.py`, audit `scripts/r25_audit.py` → `results/data_audit.json`.
**Audit čte jen vývojovou etapu (do 2022-12-31)**, holdout zůstává v trezoru.

## Kalendář a svíčky

- Vývoj: 1 762 obchodních dní, 12 295 hodinových slotů, z toho 13 zkrácených dní (konec 13:00, 4 sloty).
- Všech 12 symbolů má na vývoji všechny sloty (12 295 z 12 295), duplicitní ani nekonzistentní 30min bary
  (low > min(open, close), high < max(open, close), cena ≤ 0) nejsou žádné.
- Neúplné sloty (chybí jedna 30min svíčka, v nich se nevstupuje): QQQ, TLT, NVDA, TSLA, AAPL, MSFT, META po 1;
  prázdný slot (přenesený close): TSLA 1.
- Největší hodinové pohyby jsou skutečné události: 2020-03-16 (otevření po víkendu, circuit breaker) u ETF,
  XLE −17,4 % 2020-03-09 (ropná válka), META −27,3 % 2022-02-03 a −24,4 % 2022-10-27 (výsledky), NVDA +20,5 %
  2016-11-11 (výsledky).

## Porovnání s Sharadar (denní close → close, `closeadj` z tabulek SFP/SEP)

| Symbol | Společné dny | Korelace | Medián rozdílu | 99. percentil | Podíl dní > 50 bp |
|---|---|---|---|---|---|
| SPY | 1 762 | 0,9994 | 1,2 bp | 10,0 bp | 0,2 % |
| QQQ | 1 762 | 0,9994 | 1,9 bp | 17,6 bp | 0,1 % |
| IWM | 1 762 | 0,9993 | 1,9 bp | 16,5 bp | 0,2 % |
| SMH | 1 762 | 0,9985 | 3,8 bp | 45,3 bp | 0,9 % |
| GLD | 1 762 | 0,9996 | 1,2 bp | 6,8 bp | 0,0 % |
| TLT | 1 762 | 0,9993 | 1,7 bp | 12,5 bp | 0,0 % |
| XLE | 1 762 | 0,9993 | 3,3 bp | 22,2 bp | 0,2 % |
| NVDA | 1 762 | 0,9998 | 2,5 bp | 23,3 bp | 0,1 % |
| TSLA | 1 762 | 0,9990 | 2,9 bp | 21,9 bp | 0,5 % |
| AAPL | 1 762 | 0,9991 | 2,0 bp | 26,9 bp | 0,4 % |
| MSFT | 1 762 | 0,9992 | 2,0 bp | 22,7 bp | 0,1 % |
| META | 1 762 | 0,9998 | 1,5 bp | 18,6 bp | 0,2 % |

- Žádný den nechybí v jednom zdroji a nechybí ani v druhém. Kumulativní výnos za vývoj sedí do 0,5 p. b. kromě
  SPY (113,7 % vs 115,9 %) a XLE (95,2 % vs 97,0 %); rozdíl je v dividendové úpravě (Alpaca `adjustment=all` vs
  Sharadar `closeadj`) a na hodinovou strategii s držením do 5 dní nemá vliv.
- Největší denní rozdíly jsou dny s velkou závěrečnou aukcí: TSLA 2020-12-18 (zařazení do S&P 500, −4,4 %
  a zpět další den), AAPL 2018-06-29 (rekonstituce Russell), SMH a XLE na konci měsíce, březen 2020. Poslední
  RTH svíčka Alpaca končí posledním obchodem před 16:00, ne aukční cenou. Strategie plní na open svíček, takže
  rozdíl mění jen ocenění přes noc, ne ceny obchodů.

## Earnings (STOCKS)

8-K Item 2.02 ze Sharadar `events.parquet` (kód 22), na vývoji: NVDA 30, TSLA 59, AAPL 29, MSFT 28, META 28.
TSLA podává 8-K 2.02 i ke čtvrtletním dodávkám, proto má dvojnásobek. Blackout (§14, 2026-12-24) blokuje
plnění v 11–12 % svíček u NVDA, AAPL, MSFT a META a v 23 % u TSLA. Pravidlo je pevné z pre-registrace,
nemění se.
