# Výzkum 25 – kandidáti pro holdout (§9.5)

Strojově čitelně v `candidates.json`. Výběr podle §9.5: v každé knize nejlepší čistě pravidlová konfigurace,
která splnila vývojovou bránu, a nejlepší varianta druhé vrstvy, pokud splnila bránu a je lepší než její základ.

| Kniha | Kandidát | Konfigurace | Vývoj: Sharpe | B_HTF(H) | B_RND p | Obchodů | Průměr / B_NOHTF |
|---|---|---|---|---|---|---|---|
| CRYPTO | – | žádná varianta nesplnila bránu (0/432, druhá vrstva 0/10) | | | | | |
| ETF | **ETF-R** | `H3_C1_S4_E3` | 0,58 | 0,52 (H3) | 0,002 | 641 | 11,3 / 2,2 bp |
| ETF | **ETF-ML** | `H2_C1_S4_E3` + ML | 0,97 (2017–2022) | 0,88 (H2, stejné období) | 0,002 | 704 | 16,3 / 2,2 bp |
| STOCKS | – | žádná varianta nesplnila bránu (0/432, druhá vrstva 0/10) | | | | | |

## Přesná pravidla

Společné (§5, §6): 1h RTH svíčky 9:30–16:00 ET, M = den, H = týden (jen uzavřené svíčky), ATR(14) na 1h,
plnění za open *t*+1, stop má ve svíčce přednost, minimální riziko 0,5·ATR, max. držení 35 svíček,
náklady 2 bps na stranu z nominálu každého plnění, rukávy 1/7 kapitálu, aktiva SPY, QQQ, IWM, SMH, GLD, TLT, XLE.

**ETF-R `H3_C1_S4_E3`**
- Režim H3: 20periodové momentum > 0 na denních i na týdenních svíčkách (obojí uzavřené).
- Protipohyb C1: 1h EMA20 < EMA50 kdykoli v posledních 6 svíčkách (včetně *t*).
- Spoušť S4 REV: close *t* > high *t*−1; stop = min(low posledních 6 svíček) − 0,25·ATR.
- Výstup E3 HALF_TRAIL: polovina pozice ven na +1R (limit), na celé otevřené pozici trailing stop
  `max(původní stop, max close od vstupu − 2·ATR v době signálu)` platný od svíčky po vstupu, čas 35 svíček.

**ETF-ML `H2_C1_S4_E3` + ML**
- Režim H2: EMA20 > EMA50 na denních i týdenních svíčkách; C1, S4 a E3 jako výše.
- Filtr: LightGBM (200 stromů, hloubka 3, learning rate 0,05, min. 20 vzorků v listu, `random_state=0`,
  deterministický), featury podle §7 a §14 (2026-12-24). Pro holdout je model natrénovaný jednou na všech
  vyřešených obchodech pravidla z vývoje (957 obchodů, podíl kladných 0,4723) a zmrazený
  (`runs/vault_r25/etf/ETF-ML.lgb.txt`, otisk je součástí otisku metodiky). Signál se vezme, když
  `p > 0,4723`; přeskočený signál neblokuje pozici.

## Upozornění k výběru (bez vlivu na pravidla)

- **ETF-R prošel bránou o kousek.** Sharpe 0,58 je nad B_HTF(H3) 0,52, ale pod B_HTF(H2) 0,82 a pod B_HOLD
  0,77. Brána podle §9.5 srovnává s B_HTF stejného H. CAGR 1,5 % (rukávy 1/7 a nízká expozice), při nákladech
  ×2 Sharpe 0,37, IWM má záporný průměrný obchod.
- **Vývojový Sharpe ETF-ML je směs.** Hodnotí se od roku 2017, ale první obchody pravidla jsou z prosince 2016
  a purge je vyřadí. Rok 2017 proto neměl trénovací data a podle §14 (bod 5) se v něm bral každý signál, takže
  2017 je čisté pravidlo a model filtruje až 2018–2022. Postup je podle zápisu v §14 a nemění se.
- Varianty druhé vrstvy, které také prošly bránou: `H3_C1_S4_E3+EVT` 0,78, `H3_C2_S4_E5+EVT` 0,72 a
  `H3_C1_S4_E3+ML` 0,56 (ta není lepší než svůj základ 0,62). Vybraná je ta s nejvyšším vývojovým Sharpe.
- Holmova hranice (§10.3) se počítá přes tyto 2 kandidáty: 0,025 a 0,05.
