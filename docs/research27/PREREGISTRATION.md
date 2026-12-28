# Výzkum 27, část A – dev/holdout na známých datech pro portfolio z výzkumu 26 (pre-registrace)

Verze 1.0 · 2026-12-28 · Stav: commitnuta před výpočtem. Změny = řádek v §8 s důvodem, **před** během. Jeden běh.
Zadání vlastníka (2026-12-28): „Je mi jedno, že jsme nějaká data viděli. Rozděl to na develop a holdout z dat, která
už známe. Když to bude OK, půjdeme na paper.“ Část B (paper) je návrh v `PAPER.md` a spouští se jen podle §6.

## 1. Otázka

Kdybychom portfolio z výzkumu 26 vybírali **jen z dat do poloviny okna**, vybrali bychom kombinaci, která ve druhé
polovině dál vydělává, diverzifikuje a drží riziko? A drží se ve druhé polovině i P1 (ERC), pevně zvolená ve výzkumu 26?

## 2. Poctivá omezení předem

- **Holdout není slepý.** Výzkum 26 spočítal všechny kombinace na celém okně 2020-05 → 2026-08 a třetiny P1 jsou známé
  (2,17 / 0,57 / 0,52). Holdout odpovídá zhruba poslední polovině, takže **čekám Sharpe kolem 0,5** a pád
  kritérií 1 a 3 (§5). Pravidla proudů navíc vznikla na datech, která holdout obsahují (výzkumy 16–19). Část A testuje
  **postup výběru** (výběr schématu a podmnožiny proudů jen z devu), ne existenci edge. Čistý je jen paper (část B).
- Vlastník to bere na vědomí (zadání výše).

## 3. Data a rozdělení

Proudy TF_E, MR_E, TF_C, EV_C přesně jako ve výzkumu 26 (`qlab.research26.sleeves`, stejná data a kód), US obchodní
dny, okno S4 2020-05-01 → 2026-08-31. Každá kombinace běží **od začátku okna souvisle** (váhy jen z minulých dat, viz
`research26.combine`), dev a holdout jsou výřezy téže řady:

- **Dev:** 2020-05-01 → 2023-06-30 (≈ 3,2 roku: býčí 2020–21, medvědí 2022).
- **Holdout:** 2023-07-01 → 2026-08-31 (≈ 3,2 roku).

## 4. Výběr na devu (jen z devových výnosů)

**Kandidáti (13):** S4 × {EW, IV, ERC, VT10, VT6} (výzkum 26 §4) a čtyři trojice (S4 bez jednoho proudu) × {EW, ERC}.
**Devová brána** (každý kandidát): dolní mez 90% CI Sharpe na devu > 0 (stationary bootstrap, blok 21, 10 000 opakování,
seed 27) a Sharpe na devu > Sharpe nejlepšího proudu té kombinace na devu.
**Výběr:** kandidát s nejvyšším devovým Sharpe mezi těmi, kdo prošli bránou = **C\***. Neprojde-li nikdo → konec,
verdikt „výběr selhal“, paper se nespouští.

## 5. Kritéria na holdoutu (C\* a zvlášť P1 = S4/ERC)

1. Dolní mez 90% CI Sharpe přebytku na holdoutu > 0.
2. Sharpe na holdoutu > 0 při nákladech ×1 **i** ×2 (výzkum 26 R1: vnitřní náklady proudů ×2, přesun 6 bps).
3. Sharpe na holdoutu ≥ 0,5 × Sharpe na devu (nejvýš poloviční úbytek).
4. Diverzifikace: Sharpe na holdoutu > Sharpe nejlepšího proudu té kombinace na holdoutu.
5. Max. propad na holdoutu ≤ 2 × max. propad na devu.
6. Průměrná párová korelace proudů na holdoutu < 0,3.

Popisně: rozdíl Sharpe vůči 60/40 staženému na stejnou volatilitu, roky, rozdělení Sharpe 2000 náhodných vah na
holdoutu, pořadí kandidátů na holdoutu (kolikátý by byl C\*), DSR při N = 13.

## 6. Verdikt a brána k paper testu

- **Projde celé:** C\* splní 1–6.
- **Brána k paperu** (praktická, slabší, stanovená předem): C\* splní **2, 4, 5 a 6**. Kritéria 1 a 3 jsou statistická
  a na 3 letech se slábnoucím edge čekám jejich pád; jejich pád paper nezastaví, ale zapíše se do reportu.
- Paper (část B, `PAPER.md`) testuje **C\***; je-li C\* ≠ P1, sleduje P1 popisně vedle. Neprojde-li brána → paper se
  nespouští, kombinace se uzavírá.

## 7. Artefakty

`src/qlab/research27/holdout.py`, `scripts/r27_holdout.py freeze|run`, test `tests/test_research27.py` (výřezy, výběr
na umělých datech, dev nečte holdout). Registr `runs/registry/research27.sqlite` (13 kandidátů zapsaných před výpočtem),
výsledky `docs/research27/results/holdout.json`, report `docs/research27/REPORT_A.md`.

## 8. Decision log

| Datum | Změna | Důvod |
|---|---|---|
| 2026-12-28 | v1.0 | zadání vlastníka; commit před výpočtem |
| 2026-12-28 | běh `run` | C\* = S4/EW, holdout 0,84, 3 z 6, **brána k paperu neprošla** (kritérium 4: MR_E samotný 1,10). Paper (část B) se nespouští. REPORT_A.md |
