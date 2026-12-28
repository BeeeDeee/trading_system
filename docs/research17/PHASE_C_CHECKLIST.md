# LEAD – checklist fáze C (malé živé ordery)

Verze 0.1 · 2026-11-01 · Stav: **návrh ke schválení**. Navazuje na `SLIPPAGE_PLAN.md` §2 (fáze C).

Účel fáze C: **změřit latenci, skutečný poplatek a fill**, ne vydělat. Nic z ní nemění pravidla, zámky ani kritéria
R17 / R18. Výsledek z několika desítek obchodů nic neříká o edge a nesmí se jako takový číst.

## 0. Vstupní brána (nic dál, dokud není splněno)

- [ ] Fáze B má ≥ 4 týdny dat a `slippage_book.json` obsahuje události forwardu i kontrolní okamžiky.
- [ ] Medián nákladu na stranu po události ≤ 15 bps pro 10 k USDT i pro **tenké followery** (LSK, HYPE, UNI, ZEC).
- [ ] Pravidlo rozhodnutí z `SLIPPAGE_PLAN.md` §5 schváleno vlastníkem **před** čtením výsledků B.
- [ ] Vlastník si písemně potvrdil: fáze C je měření, ne obchodování.

## 1. Rozsah a limity (zapsat do `PHASE_C.md` před prvním ordrem)

| Parametr | Návrh |
|---|---|
| Pravidlo | jen `V01_base` / H2 (jedna živá řada); H1 a mixy zůstávají paper |
| Trh | Binance USDT-M perp, **subúčet**, izolovaná marže, páka 1× |
| Velikost ordru | 50–100 USDT, fixní, ≪ hloubka knihy |
| Strop kapitálu na subúčtu | částka, kterou lze celou ztratit (např. 300 USDT); nic nedoplňovat |
| Max souběžných pozic | 10 (jako paper), max 1 na symbol |
| Doba | do 20 vyplněných vstupů, nejdéle do 2027-03-31 |
| Ordery | `MARKET` vstup na signál, `MARKET` výstup po 16 svíčkách (4 h); žádný limit, žádný stop |

## 2. Účet a klíče

- [ ] Subúčet, izolovaná marže, vstup do pozice jen v USDT.
- [ ] API klíč: **jen Futures + Trade, bez Withdraw**, omezení na IP serveru.
- [ ] Klíč v `~/.config/binance/…` s právy 600, mimo git; nikdy v logu ani v JSON výstupu.
- [ ] Zapnuté 2FA na hlavním účtu; subúčet bez převodů do hlavního z API.
- [ ] Ověřit poplatek tarifu (taker, BNB sleva, VIP 0) – zaznamenat do `PHASE_C.md`.
- [ ] Nejdřív **Binance Futures testnet** se stejným kódem (1–2 týdny), až potom ostrý subúčet.

## 3. Událostní služba (nová, vedle `r17-book-recorder`)

Současný cron 2× denně nestačí; potřeba služba hlídající BTC 15m close v reálném čase.

- [ ] Systemd unit (vzor `scripts/r17-book-recorder.service`), restart on-failure, vlastní venv.
- [ ] WebSocket kline BTCUSDT spot 15m; signál se vyhodnotí při `x == true` (uzavřená svíčka).
- [ ] **Stejný kód signálu jako forward**: import z `qlab.research17` / `qlab.research18.rules`, žádná kopie logiky.
      σ z 672 svíček 15m, K = 3, `rA/rB < 0,5`, filtr BTC > MA200 (H2), členství měsíce z `forward_lock`/členství.
- [ ] Test: replay historických událostí → služba vygeneruje přesně stejné signály jako `run_spec` (shoda 1:1).
- [ ] Test point-in-time (`check_point_in_time`) na signálu služby.
- [ ] Idempotence: klientské `newClientOrderId` = `r17c-<symbol>-<t_close>-<in|out>`; restart služby nesmí poslat ordr dvakrát.
- [ ] Stav pozic na disku (SQLite/JSON) **a** rekonciliace s burzou při startu a každých 5 min; neshoda → alarm + stop.
- [ ] Cíl latence: close svíčky → odeslání ordru **< 5 s**; měřit a logovat každý krok (viz §5).
- [ ] Výstup po 16 svíčkách plánovaný z `t_close` vstupu, ne z času fillu; při výpadku služby vynutit zavření při startu.

## 4. Bezpečnostní pojistky (kill-switch)

- [ ] Globální vypínač (soubor `PHASE_C.STOP`): služba neotevírá nové pozice, otevřené zavře.
- [ ] Automatický stop při: ztráta subúčtu > 25 % počátečního kapitálu, 3 chybové ordery po sobě, rozdíl pozic burza vs. stav,
      zpoždění signálu > 30 s, chybějící data BTC > 1 svíčka, funding > 0,1 % / 8 h na symbolu.
- [ ] Odmítnout symbol mimo členy měsíce, s nulovou hloubkou, nebo s `status != TRADING`.
- [ ] Odmítnout ordr nad stropem velikosti (tvrdá kontrola v kódu, ne jen v konfiguraci).
- [ ] Notifikace přes ntfy (jako forward): signál, fill, výstup, chyba, stop.
- [ ] Ruční „zavři vše" skript (`reduceOnly` market) otestovaný na testnetu.

## 5. Co se zaznamenává (každý obchod, JSON v `data/phase_c/`, souhrn do `docs/research17/results/`)

- `t_close` svíčky, `t_signal` (výpočet hotov), `t_send`, `t_ack`, `t_fill`; latence po krocích.
- Paper cena (close svíčky k), referenční mid a best bid/ask z `bookTicker` v okamžiku odeslání, fill cena, množství.
- Skutečný poplatek (v USDT i bps), skutečný funding za 4 h.
- Skluz vs. paper v bps na stranu a rozklad: spread / drift za latenci / dopad.
- Totéž pro výstup. Zvlášť „po události" vs. kontrolní vzorek z fáze B.
- Při částečném fillu nebo odmítnutí ordru: důvod, kód chyby.

## 6. Vyhodnocení (jednou, předem dané)

- [ ] Medián a p75 nákladu na stranu (vstup, výstup), event bootstrap CI; zvlášť podle symbolu.
- [ ] Srovnání: fáze C vs. fáze B vs. fáze A vs. paper 10 bps.
- [ ] Rozhodnutí podle `SLIPPAGE_PLAN.md` §5: ≤ 10 pokračovat, 10–15 jen malé/likvidní, > 15 uzavřít jako paper-only.
- [ ] Výsledek **neříká nic o ziskovosti**; ta se rozhoduje jen forwardem R17/R18 (30 / 60 událostí).

## 7. Co fáze C výslovně nedělá

- Nezvyšuje velikost podle výsledku (žádné škálování z 20 obchodů).
- Neladí pravidlo, prahy ani výběr altcoinů.
- Nespouští H1, mixy BTC/H2 ani RV14/DD10 naživo.
- Nepřidává kapitál po ztrátě.

## 8. Otevřené otázky pro vlastníka

1. Strop kapitálu na subúčtu (návrh 300 USDT)?
2. Kde služba poběží (stávající server vedle `lead-forward`, nebo samostatný VPS s fixní IP)?
3. Testnet nejdřív (doporučeno), nebo rovnou ostrý subúčet s 50 USDT ordery?
4. Souhlas s pravidlem z `SLIPPAGE_PLAN.md` §5?

## Rozhodovací log

| Datum | Změna |
|---|---|
| 2026-11-01 | Návrh checklistu (v0.1). Neschváleno, nic se neprovádí. |
