# Výzkum 27, část A – dev/holdout na známých datech: výsledek

2026-12-28 · pre-registrace v1.0 (`697aa4363`), kód a zámek po ní, jeden běh. Výsledky `results/holdout.json`.
Holdout není slepý (výzkum 26 viděl celé okno, §2 pre-registrace). Testuje se postup výběru, ne existence edge.

## Verdikt

**Neprojde, ani brána k paperu (3 z 6 kritérií).** Na devu (2020-05 → 2023-06) vyhrál **S4/EW** (rovné váhy, 4 proudy):
Sharpe 1,80 [0,76; 2,76]. Na holdoutu (2023-07 → 2026-08) má **0,84** [−0,04; 1,71] a mezi 13 kandidáty je čtvrtý.
Podle §6 se **paper nespouští**.

| Kritérium (C\* = S4/EW) | Hodnota | |
|---|---|---|
| 1. CI Sharpe > 0 | 0,84 [−0,04; 1,71] | ✘ |
| 2. Náklady ×1 a ×2 > 0 | 0,84 / 0,31 | ✓ |
| 3. Úbytek ≤ 50 % | 1,80 → 0,84 (poměr 0,47) | ✘ (těsně) |
| 4. Diverzifikace | 0,84 < MR_E samotný 1,10 | ✘ |
| 5. Propad ≤ 2× dev | 2,4 % vs dev 4,6 % | ✓ |
| 6. Korelace < 0,3 | 0,17 | ✓ |

P1 (S4/ERC z výzkumu 26) dopadla stejně: holdout 0,72 [−0,13; 1,56], 3 z 6, sedmá z 13.

## Co se stalo

- **LEAD (EV_C) se na holdoutu rozpadl:** dev Sharpe 1,63 (nejlepší proud), holdout **−0,26**. Proud, který na devu
  nesl kombinaci, na holdoutu ubírá. Shoduje se s výzkumem 17 (roky 2022, 2025, 2026 záporné).
- Ostatní proudy na holdoutu: MR_E 1,10, TF_C 0,83, TF_E 0,43.
- **Vůči 60/40 stažené na stejnou volatilitu nic navíc:** 60/40 má na holdoutu Sharpe 0,85, rozdíl −0,01
  (CI [−0,94; +0,84]). CAGR 8,2 % vs 8,3 %.
- Riziko se drželo: propad 2,4 %, korelace proudů 0,17 (stejně jako na devu). Kombinace funguje jako tlumič rizika,
  ne jako zdroj výnosu nad pasivem.
- Náhodné váhy na holdoutu: medián 0,80, p5 0,08; EW je lepší než 55 % z nich – žádná zásluha vah.

## Post hoc (není důkaz)

Nejlepší kandidát na holdoutu je **bez EV_C** (TF_E + MR_E + TF_C, EW): 1,23. Vybrat ho teď by byl výběr podle
holdoutu. Pokud ho chceme sledovat, jedině jako novou hypotézu jen s forwardem (paper), bez nároku na historický důkaz.
Rozdíl dev → holdout u něj: 1,13 → 1,23 (jako jediný se nezhoršil).

## Závěr

Postup „vyber kombinaci na devu“ by vybral portfolio, které na holdoutu nepřekonalo ani nejlepší vlastní proud, ani
60/40 při stejném riziku. Edge kombinace z výzkumu 26 stál z velké části na LEAD v letech 2020–2022.
